/*
 * nvgpu_brokerd.c
 *
 * Lightweight Multi-Process RTX 5070 GPU Broker Daemon for macOS ARM64.
 *
 * - Owns the single booted NVGPUContext (GSP-RM, 12 GB GDDR7, 57-bit MMU v3,
 *   MSI-X listener, 65,536-slot semaphore pool, 1 GB DART-pinned shm GART slabs).
 * - Serves any number of simultaneous Vulkan client processes over AF_UNIX +
 *   SCM_RIGHTS with ZERO-COPY shared memory for semaphores and GART slabs.
 * - Tracks every client's channels/VRAM/GART/VAs/semaphores independently:
 *   even SIGKILL on a client cleans up cleanly with ZERO GSP reboot and ZERO
 *   Apple Silicon DART panics!
 */

#include "nvgpu_broker_proto.h"
#include "nvgpu_internal.h"
#include "nvgpu_vk.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

static volatile sig_atomic_t g_stop = 0;
static int                   g_listen_fd = -1;
static NVGPUContext         *g_ctx = NULL;

static pthread_mutex_t       g_clients_mtx  = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t        g_clients_cond = PTHREAD_COND_INITIALIZER;
static int                   g_active_clients = 0;
#define MAX_TRACKED_CLIENTS  128
static int                   g_client_socks[MAX_TRACKED_CLIENTS];
static uint32_t              g_va_slot_mask = 0; /* 14 x 64 GB reclaimed GPU VA windows in [64 GB .. 960 GB) */

static void active_client_register(int sock) {
    pthread_mutex_lock(&g_clients_mtx);
    for (int i = 0; i < MAX_TRACKED_CLIENTS; i++) {
        if (g_client_socks[i] <= 0) {
            g_client_socks[i] = sock;
            break;
        }
    }
    g_active_clients++;
    pthread_mutex_unlock(&g_clients_mtx);
}

static void active_client_unregister(int sock) {
    pthread_mutex_lock(&g_clients_mtx);
    for (int i = 0; i < MAX_TRACKED_CLIENTS; i++) {
        if (g_client_socks[i] == sock) {
            g_client_socks[i] = 0;
            break;
        }
    }
    g_active_clients--;
    if (g_active_clients == 0)
        pthread_cond_broadcast(&g_clients_cond);
    pthread_mutex_unlock(&g_clients_mtx);
}

static void on_sig(int sig) {
    (void)sig;
    g_stop = 1;
    if (g_listen_fd >= 0) {
        int fd = g_listen_fd;
        g_listen_fd = -1;
        close(fd);
    }
}

/* Per-client resource tracker for guaranteed crash-safe cleanup on EOF/SIGKILL */
typedef struct TrackedRange { uint64_t addr, size; } TrackedRange;
typedef struct TrackedChan  { uint32_t id; NVGPUVkChannel *ptr; } TrackedChan;

typedef struct ClientState {
    int             sock;
    uint32_t        client_id;
    int             va_slot;
    uint32_t        sent_slab_gen[128];

    TrackedChan    *chans;
    uint32_t        chan_cnt, chan_cap, next_chan_id;

    TrackedRange   *vrams;
    uint32_t        vram_cnt, vram_cap;

    TrackedRange   *garts;
    uint32_t        gart_cnt, gart_cap;

    TrackedRange   *bar1s;
    uint32_t        bar1_cnt, bar1_cap;

    TrackedRange   *vas;
    uint32_t        va_cnt, va_cap;

    uint32_t       *sems;
    uint32_t        sem_cnt, sem_cap;

    uint64_t       *ext_imports;
    uint32_t        ext_cnt, ext_cap;
} ClientState;

static void track_range_add(TrackedRange **arr, uint32_t *cnt, uint32_t *cap, uint64_t addr, uint64_t size) {
    if (*cnt >= *cap) {
        uint32_t nc = *cap ? *cap * 2U : 64U;
        TrackedRange *na = (TrackedRange *)realloc(*arr, (size_t)nc * sizeof(*na));
        if (!na) return;
        *arr = na; *cap = nc;
    }
    (*arr)[(*cnt)++] = (TrackedRange){ addr, size };
}

static void track_range_del(TrackedRange *arr, uint32_t *cnt, uint64_t addr) {
    for (uint32_t i = 0; i < *cnt; i++) {
        if (arr[i].addr == addr) {
            arr[i] = arr[--(*cnt)];
            return;
        }
    }
}

static void track_u32_add(uint32_t **arr, uint32_t *cnt, uint32_t *cap, uint32_t v) {
    if (*cnt >= *cap) {
        uint32_t nc = *cap ? *cap * 2U : 128U;
        uint32_t *na = (uint32_t *)realloc(*arr, (size_t)nc * sizeof(*na));
        if (!na) return;
        *arr = na; *cap = nc;
    }
    (*arr)[(*cnt)++] = v;
}

static void track_u32_del(uint32_t *arr, uint32_t *cnt, uint32_t v) {
    for (uint32_t i = 0; i < *cnt; i++) {
        if (arr[i] == v) { arr[i] = arr[--(*cnt)]; return; }
    }
}

static void track_u64_add(uint64_t **arr, uint32_t *cnt, uint32_t *cap, uint64_t v) {
    if (*cnt >= *cap) {
        uint32_t nc = *cap ? *cap * 2U : 32U;
        uint64_t *na = (uint64_t *)realloc(*arr, (size_t)nc * sizeof(*na));
        if (!na) return;
        *arr = na; *cap = nc;
    }
    (*arr)[(*cnt)++] = v;
}

static void track_u64_del(uint64_t *arr, uint32_t *cnt, uint64_t v) {
    for (uint32_t i = 0; i < *cnt; i++) {
        if (arr[i] == v) { arr[i] = arr[--(*cnt)]; return; }
    }
}

static NVGPUVkChannel *client_find_chan(ClientState *cs, uint32_t id) {
    for (uint32_t i = 0; i < cs->chan_cnt; i++) {
        if (cs->chans[i].id == id) return cs->chans[i].ptr;
    }
    return NULL;
}

static int make_token_fd(const NVGPUExtMemToken *tok) {
    char path[] = "/tmp/nvgpu_ext_XXXXXX";
    int fd = mkstemp(path);
    if (fd < 0) return -1;
    unlink(path);
    if (write(fd, tok, sizeof(*tok)) != (ssize_t)sizeof(*tok)) {
        close(fd);
        return -1;
    }
    lseek(fd, 0, SEEK_SET);
    return fd;
}

static int send_reply(int sock, uint32_t op, int32_t status,
                      const void *payload, uint32_t len, int pass_fd) {
    NVGPUBrokerHdr rh = {
        .magic       = NVGPU_BROKER_MAGIC,
        .op          = op,
        .payload_len = len,
        .status      = status,
    };
    return broker_send_msg(sock, &rh, payload, pass_fd);
}

static void client_cleanup(ClientState *cs) {
    if (cs->chan_cnt || cs->vram_cnt || cs->gart_cnt || cs->va_cnt || cs->sem_cnt || cs->ext_cnt) {
        fprintf(stderr, "[broker] Client #%u disconnected with live resources "
                        "(chans=%u vram=%u gart=%u va=%u sems=%u ext=%u) — cleaning up safely...\n",
                cs->client_id, cs->chan_cnt, cs->vram_cnt, cs->gart_cnt,
                cs->va_cnt, cs->sem_cnt, cs->ext_cnt);
    }
    /* 1. Sync & destroy surviving channels first so GPU stops accessing client buffers */
    for (uint32_t i = 0; i < cs->chan_cnt && !g_stop; i++) {
        if (cs->chans[i].ptr) nvgpu_vk_chan_destroy(g_ctx, cs->chans[i].ptr);
    }
    /* 2. Unmap surviving client VAs (do NOT push client util_vma_heap addresses
     *    into rm->va_free_list, which is reserved for <16 GB broker channel GPFIFOs!).
     *    Batch TLB invalidation once at the end instead of per-VA (avoids 20s stalls
     *    when a UE5 client disconnects with 10,000+ VA mappings). */
    for (uint32_t i = 0; i < cs->va_cnt && !g_stop; i++) {
        nvgpu_vk_va_unbind(g_ctx, cs->vas[i].addr, cs->vas[i].size, false, false);
    }
    if (cs->va_cnt > 0 && !g_stop) {
        nvgpu_vk_tlb_invalidate(g_ctx);
    }
    /* 3. Free surviving semaphores, VRAM, GART, and imported external refs */
    for (uint32_t i = 0; i < cs->sem_cnt && !g_stop; i++) {
        nvgpu_vk_sem_free(g_ctx, cs->sems[i]);
    }
    for (uint32_t i = 0; i < cs->vram_cnt && !g_stop; i++) {
        nvgpu_vk_free_vram(g_ctx, cs->vrams[i].addr, cs->vrams[i].size);
    }
    for (uint32_t i = 0; i < cs->gart_cnt && !g_stop; i++) {
        nvgpu_vk_free_gart(g_ctx, cs->garts[i].addr, cs->garts[i].size);
    }
    for (uint32_t i = 0; i < cs->bar1_cnt && !g_stop; i++) {
        nvgpu_vk_free_bar1(g_ctx, cs->bar1s[i].addr, cs->bar1s[i].size);
    }
    for (uint32_t i = 0; i < cs->ext_cnt && !g_stop; i++) {
        nvgpu_vk_broker_release_export(g_ctx, cs->ext_imports[i]);
    }

    int sock_to_unreg = cs->sock;
    if (cs->va_slot >= 0 && cs->va_slot < 14) {
        pthread_mutex_lock(&g_clients_mtx);
        g_va_slot_mask &= ~(1U << cs->va_slot);
        pthread_mutex_unlock(&g_clients_mtx);
    }
    free(cs->chans);
    free(cs->vrams);
    free(cs->garts);
    free(cs->bar1s);
    free(cs->vas);
    free(cs->sems);
    free(cs->ext_imports);
    close(cs->sock);
    free(cs);
    active_client_unregister(sock_to_unreg);
}

static void *client_thread_main(void *arg) {
    ClientState *cs = (ClientState *)arg;
    cs->next_chan_id = 1;

    uint8_t *payload = NULL;
    size_t   payload_cap = 0;

    while (!g_stop) {
        NVGPUBrokerHdr hdr;
        int recv_fd = -1;
        if (broker_recv_hdr(cs->sock, &hdr, &recv_fd) != 0) {
            if (recv_fd >= 0) close(recv_fd);
            break;
        }
        if (hdr.payload_len > (16U << 20)) {
            if (recv_fd >= 0) close(recv_fd);
            break;
        }
        if (hdr.payload_len > payload_cap) {
            uint8_t *np = (uint8_t *)realloc(payload, hdr.payload_len);
            if (!np) { if (recv_fd >= 0) close(recv_fd); break; }
            payload = np;
            payload_cap = hdr.payload_len;
        }
        if (hdr.payload_len > 0 && broker_read_all(cs->sock, payload, hdr.payload_len) != 0) {
            if (recv_fd >= 0) close(recv_fd);
            break;
        }

        switch (hdr.op) {
            case NVGPU_BOP_PING:
                send_reply(cs->sock, hdr.op, 0, NULL, 0, -1);
                break;

            case NVGPU_BOP_HELLO: {
                NVGPUBrokerHelloResp hr;
                memset(&hr, 0, sizeof(hr));
                nvgpu_vk_get_info(g_ctx, &hr.info);
                /* Partition [64 GB .. 960 GB) (< 1 TB 40-bit GPFIFO limit) into
                 * 14 isolated 64 GB per-client GPU VA windows (reclaimed on disconnect)
                 * so UE5/DX12 games get 56+ GB of GPU VA without cross-process collision. */
                if (cs->va_slot < 0) {
                    pthread_mutex_lock(&g_clients_mtx);
                    for (int sl = 0; sl < 14; sl++) {
                        if (!(g_va_slot_mask & (1U << sl))) {
                            g_va_slot_mask |= (1U << sl);
                            cs->va_slot = sl;
                            break;
                        }
                    }
                    pthread_mutex_unlock(&g_clients_mtx);
                }
                uint64_t slot = (uint64_t)((cs->va_slot >= 0) ? cs->va_slot : (int)((cs->client_id - 1U) % 14U));
                hr.info.client_va_base = (64ULL << 30) + slot * (64ULL << 30);
                hr.info.client_va_size = (64ULL << 30);
                int sem_fd = -1;
                if (nvgpu_vk_broker_get_sem_pool(g_ctx, &sem_fd, &hr.sem_pool_size, &hr.sem_pool_gpu_va) != 0 || sem_fd < 0) {
                    send_reply(cs->sock, hdr.op, -EIO, NULL, 0, -1);
                } else {
                    send_reply(cs->sock, hdr.op, 0, &hr, sizeof(hr), sem_fd);
                }
                break;
            }

            case NVGPU_BOP_GET_VRAM_USED: {
                uint64_t v = nvgpu_vk_get_vram_used(g_ctx);
                send_reply(cs->sock, hdr.op, 0, &v, sizeof(v), -1);
                break;
            }
            case NVGPU_BOP_GET_TIMESTAMP: {
                uint64_t v = nvgpu_vk_get_gpu_timestamp(g_ctx);
                send_reply(cs->sock, hdr.op, 0, &v, sizeof(v), -1);
                break;
            }
            case NVGPU_BOP_GET_IRQ_COUNT: {
                uint64_t v = nvgpu_vk_get_irq_count(g_ctx);
                send_reply(cs->sock, hdr.op, 0, &v, sizeof(v), -1);
                break;
            }

            case NVGPU_BOP_ALLOC_VRAM: {
                NVGPUBrokerAllocReq *req = (NVGPUBrokerAllocReq *)payload;
                uint64_t phys = 0;
                int rc = nvgpu_vk_alloc_vram(g_ctx, req->size, req->align, &phys);
                if (rc == 0) {
                    track_range_add(&cs->vrams, &cs->vram_cnt, &cs->vram_cap, phys, req->size);
                    send_reply(cs->sock, hdr.op, 0, &phys, sizeof(phys), -1);
                } else {
                    send_reply(cs->sock, hdr.op, -ENOMEM, NULL, 0, -1);
                }
                break;
            }
            case NVGPU_BOP_FREE_VRAM: {
                NVGPUBrokerFreeReq *req = (NVGPUBrokerFreeReq *)payload;
                nvgpu_vk_free_vram(g_ctx, req->addr, req->size);
                track_range_del(cs->vrams, &cs->vram_cnt, req->addr);
                send_reply(cs->sock, hdr.op, 0, NULL, 0, -1);
                break;
            }

            case NVGPU_BOP_ALLOC_GART: {
                NVGPUBrokerAllocReq *req = (NVGPUBrokerAllocReq *)payload;
                uint64_t iova = 0;
                void *cpu = NULL;
                if (nvgpu_vk_alloc_gart(g_ctx, req->size, req->align, &iova, &cpu) != 0) {
                    send_reply(cs->sock, hdr.op, -ENOMEM, NULL, 0, -1);
                    break;
                }
                NVGPUBrokerAllocGartResp resp;
                memset(&resp, 0, sizeof(resp));
                int slab_fd = -1;
                if (nvgpu_vk_broker_get_gart_slab(g_ctx, iova, req->size,
                                                  &resp.slab_id, &resp.slab_off, &resp.slab_size, &slab_fd) != 0 ||
                    slab_fd < 0) {
                    nvgpu_vk_free_gart(g_ctx, iova, req->size);
                    send_reply(cs->sock, hdr.op, -EIO, NULL, 0, -1);
                    break;
                }
                resp.iova = iova;
                int pass_fd = -1;
                uint32_t sgen = nvgpu_vk_broker_get_gart_slab_gen(g_ctx, resp.slab_id);
                if (resp.slab_id < 128U && cs->sent_slab_gen[resp.slab_id] != sgen) {
                    pass_fd = slab_fd;
                    resp.has_fd = 1U;
                    cs->sent_slab_gen[resp.slab_id] = sgen;
                }
                track_range_add(&cs->garts, &cs->gart_cnt, &cs->gart_cap, iova, req->size);
                send_reply(cs->sock, hdr.op, 0, &resp, sizeof(resp), pass_fd);
                break;
            }
            case NVGPU_BOP_FREE_GART: {
                NVGPUBrokerFreeReq *req = (NVGPUBrokerFreeReq *)payload;
                nvgpu_vk_free_gart(g_ctx, req->addr, req->size);
                track_range_del(cs->garts, &cs->gart_cnt, req->addr);
                send_reply(cs->sock, hdr.op, 0, NULL, 0, -1);
                break;
            }

            case NVGPU_BOP_VA_ALLOC: {
                NVGPUBrokerAllocReq *req = (NVGPUBrokerAllocReq *)payload;
                uint64_t va = 0;
                if (nvgpu_vk_va_alloc(g_ctx, req->size, req->align, req->fixed_va, (req->flags & 1U) != 0, &va) == 0) {
                    track_range_add(&cs->vas, &cs->va_cnt, &cs->va_cap, va, req->size);
                    send_reply(cs->sock, hdr.op, 0, &va, sizeof(va), -1);
                } else {
                    send_reply(cs->sock, hdr.op, -ENOMEM, NULL, 0, -1);
                }
                break;
            }
            case NVGPU_BOP_VA_FREE: {
                NVGPUBrokerFreeReq *req = (NVGPUBrokerFreeReq *)payload;
                nvgpu_vk_va_free(g_ctx, req->addr, req->size);
                track_range_del(cs->vas, &cs->va_cnt, req->addr);
                send_reply(cs->sock, hdr.op, 0, NULL, 0, -1);
                break;
            }
            case NVGPU_BOP_VA_BIND: {
                NVGPUBrokerVaBindReq *req = (NVGPUBrokerVaBindReq *)payload;
                int rc = nvgpu_vk_va_bind(g_ctx, req->gpu_va, req->phys_or_iova, req->size,
                                          req->is_gart != 0, req->pte_kind, req->invalidate_tlb != 0);
                if (rc == 0) track_range_add(&cs->vas, &cs->va_cnt, &cs->va_cap, req->gpu_va, req->size);
                send_reply(cs->sock, hdr.op, rc == 0 ? 0 : -EIO, NULL, 0, -1);
                break;
            }
            case NVGPU_BOP_VA_UNBIND: {
                NVGPUBrokerFreeReq *req = (NVGPUBrokerFreeReq *)payload;
                int rc = nvgpu_vk_va_unbind(g_ctx, req->addr, req->size,
                                            (req->flags & 1U) != 0, (req->flags & 2U) != 0);
                track_range_del(cs->vas, &cs->va_cnt, req->addr);
                send_reply(cs->sock, hdr.op, rc == 0 ? 0 : -EIO, NULL, 0, -1);
                break;
            }
            case NVGPU_BOP_TLB_INV: {
                int rc = nvgpu_vk_tlb_invalidate(g_ctx);
                send_reply(cs->sock, hdr.op, rc == 0 ? 0 : -EIO, NULL, 0, -1);
                break;
            }

            case NVGPU_BOP_SEM_ALLOC: {
                uint64_t init_v = *(uint64_t *)payload;
                NVGPUVkSem sem;
                if (nvgpu_vk_sem_alloc(g_ctx, init_v, &sem) == 0) {
                    track_u32_add(&cs->sems, &cs->sem_cnt, &cs->sem_cap, sem.id);
                    NVGPUBrokerSemAllocResp resp = { .id = sem.id, .gpu_va = sem.gpu_va };
                    send_reply(cs->sock, hdr.op, 0, &resp, sizeof(resp), -1);
                } else {
                    send_reply(cs->sock, hdr.op, -ENOMEM, NULL, 0, -1);
                }
                break;
            }
            case NVGPU_BOP_SEM_FREE: {
                uint32_t id = *(uint32_t *)payload;
                nvgpu_vk_sem_free(g_ctx, id);
                track_u32_del(cs->sems, &cs->sem_cnt, id);
                send_reply(cs->sock, hdr.op, 0, NULL, 0, -1);
                break;
            }
            case NVGPU_BOP_SEM_SIGNAL_CPU: {
                NVGPUVkSemOp *op = (NVGPUVkSemOp *)payload;
                nvgpu_vk_sem_signal_cpu(g_ctx, op->sem_id, op->value);
                send_reply(cs->sock, hdr.op, 0, NULL, 0, -1);
                break;
            }
            case NVGPU_BOP_SEM_WAIT: {
                NVGPUBrokerSemWaitReq *req = (NVGPUBrokerSemWaitReq *)payload;
                const uint32_t *ids  = (const uint32_t *)(payload + sizeof(*req));
                const uint64_t *vals = (const uint64_t *)(ids + req->count);
                int rc = nvgpu_vk_sem_wait(g_ctx, ids, vals, req->count, req->wait_any != 0, req->timeout_ns);
                send_reply(cs->sock, hdr.op, rc, NULL, 0, -1);
                break;
            }

            case NVGPU_BOP_CHAN_CREATE: {
                uint32_t mask = *(uint32_t *)payload;
                NVGPUVkChannel *ch = NULL;
                if (nvgpu_vk_chan_create(g_ctx, mask, &ch) == 0 && ch) {
                    uint32_t cid = cs->next_chan_id++;
                    if (cs->chan_cnt >= cs->chan_cap) {
                        uint32_t nc = cs->chan_cap ? cs->chan_cap * 2U : 16U;
                        TrackedChan *na = (TrackedChan *)realloc(cs->chans, (size_t)nc * sizeof(*na));
                        if (na) { cs->chans = na; cs->chan_cap = nc; }
                    }
                    if (cs->chan_cnt < cs->chan_cap) {
                        cs->chans[cs->chan_cnt++] = (TrackedChan){ cid, ch };
                    }
                    send_reply(cs->sock, hdr.op, 0, &cid, sizeof(cid), -1);
                } else {
                    send_reply(cs->sock, hdr.op, -ENOMEM, NULL, 0, -1);
                }
                break;
            }
            case NVGPU_BOP_CHAN_DESTROY: {
                uint32_t cid = *(uint32_t *)payload;
                for (uint32_t i = 0; i < cs->chan_cnt; i++) {
                    if (cs->chans[i].id == cid) {
                        nvgpu_vk_chan_destroy(g_ctx, cs->chans[i].ptr);
                        cs->chans[i] = cs->chans[--cs->chan_cnt];
                        break;
                    }
                }
                send_reply(cs->sock, hdr.op, 0, NULL, 0, -1);
                break;
            }
            case NVGPU_BOP_CHAN_SUBMIT:
            case NVGPU_BOP_CHAN_SUBMIT_ASYNC: {
                bool send_ack = (hdr.op == NVGPU_BOP_CHAN_SUBMIT);
                NVGPUBrokerChanSubmitReq *req = (NVGPUBrokerChanSubmitReq *)payload;
                NVGPUVkChannel *ch = client_find_chan(cs, req->chan_id);
                if (!ch) {
                    if (send_ack) send_reply(cs->sock, hdr.op, -EINVAL, NULL, 0, -1);
                    break;
                }
                const uint8_t *p = payload + sizeof(*req);
                const NVGPUVkSemOp *waits = req->wait_count ? (const NVGPUVkSemOp *)p : NULL;
                p += req->wait_count * sizeof(NVGPUVkSemOp);
                const NVGPUGpfifoEntry *execs = req->exec_count ? (const NVGPUGpfifoEntry *)p : NULL;
                p += req->exec_count * sizeof(NVGPUGpfifoEntry);
                const NVGPUVkSemOp *signals = req->signal_count ? (const NVGPUVkSemOp *)p : NULL;
                int rc = nvgpu_vk_chan_submit(g_ctx, ch, waits, req->wait_count,
                                              execs, req->exec_count, signals, req->signal_count);
                if (send_ack) send_reply(cs->sock, hdr.op, rc == 0 ? 0 : -EIO, NULL, 0, -1);
                break;
            }
            case NVGPU_BOP_BAR1_ALLOC: {
                static uint32_t s_bar1_log_cnt = 0;
                NVGPUBrokerAllocReq *req = (NVGPUBrokerAllocReq *)payload;
                NVGPUBrokerBar1AllocResp resp;
                memset(&resp, 0, sizeof(resp));
                uint64_t pa = 0, boff = 0;
                if (nvgpu_vk_alloc_bar1_ex(g_ctx, req->size, req->align, &pa, &boff, NULL) != 0) {
                    send_reply(cs->sock, hdr.op, -ENOMEM, NULL, 0, -1);
                } else {
                    track_range_add(&cs->bar1s, &cs->bar1_cnt, &cs->bar1_cap, pa, req->size);
                    uint32_t lc = __atomic_fetch_add(&s_bar1_log_cnt, 1U, __ATOMIC_RELAXED);
                    if (lc < 5U) {
                        fprintf(stderr, "[broker] BAR1_ALLOC #%u client=%u size=%llu align=%llu pa=0x%llx off=0x%llx\n",
                                lc, cs->client_id,
                                (unsigned long long)req->size, (unsigned long long)req->align,
                                (unsigned long long)pa, (unsigned long long)boff);
                    }
                    resp.vram_pa  = pa;
                    resp.bar1_off = boff;
                    resp.size     = req->size;
                    send_reply(cs->sock, hdr.op, 0, &resp, sizeof(resp), -1);
                }
                break;
            }
            case NVGPU_BOP_BAR1_FREE: {
                NVGPUBrokerFreeReq *req = (NVGPUBrokerFreeReq *)payload;
                track_range_del(cs->bar1s, &cs->bar1_cnt, req->addr);
                nvgpu_vk_free_bar1(g_ctx, req->addr, req->size);
                send_reply(cs->sock, hdr.op, 0, NULL, 0, -1);
                break;
            }
            case NVGPU_BOP_DISP_PROBE: {
                NVGPUDisplayInfo di;
                memset(&di, 0, sizeof(di));
                int rc = nvgpu_vk_disp_probe(g_ctx, &di);
                send_reply(cs->sock, hdr.op, rc == 0 ? 0 : -ENODEV, &di, sizeof(di), -1);
                break;
            }
            case NVGPU_BOP_DISP_SCANOUT: {
                NVGPUBrokerDispScanoutReq *req = (NVGPUBrokerDispScanoutReq *)payload;
                int rc = nvgpu_vk_disp_scanout(g_ctx, req->display_id, req->vram_pa,
                                               req->width, req->height, req->stride_bytes);
                send_reply(cs->sock, hdr.op, rc == 0 ? 0 : -EIO, NULL, 0, -1);
                break;
            }
            case NVGPU_BOP_DISP_SET_VRR: {
                NVGPUBrokerDispVrrReq *req = (NVGPUBrokerDispVrrReq *)payload;
                NVGPUDisplayVrrConfig cfg = {
                    .display_id     = req->display_id,
                    .enable         = req->enable != 0,
                    .min_refresh_hz = req->min_refresh_hz,
                    .max_refresh_hz = req->max_refresh_hz,
                };
                int rc = nvgpu_vk_disp_set_vrr(g_ctx, &cfg);
                send_reply(cs->sock, hdr.op, rc == 0 ? 0 : -ENODEV, NULL, 0, -1);
                break;
            }
            case NVGPU_BOP_DISP_SET_HDR_METADATA: {
                NVGPUBrokerDispHdrReq *req = (NVGPUBrokerDispHdrReq *)payload;
                NVGPUDisplayHdr10Metadata meta;
                memset(&meta, 0, sizeof(meta));
                meta.display_id        = req->display_id;
                meta.enable            = req->enable != 0;
                meta.eotf              = req->eotf;
                meta.bt2020            = req->bt2020 != 0;
                memcpy(meta.primaries_x, req->primaries_x, sizeof(meta.primaries_x));
                memcpy(meta.primaries_y, req->primaries_y, sizeof(meta.primaries_y));
                meta.white_x           = req->white_x;
                meta.white_y           = req->white_y;
                meta.max_mastering_lum = req->max_mastering_lum;
                meta.min_mastering_lum = req->min_mastering_lum;
                meta.max_cll           = req->max_cll;
                meta.max_fall          = req->max_fall;
                int rc = nvgpu_vk_disp_set_hdr10_metadata(g_ctx, &meta);
                send_reply(cs->sock, hdr.op, rc == 0 ? 0 : -ENODEV, NULL, 0, -1);
                break;
            }
            case NVGPU_BOP_CHAN_SYNC: {
                NVGPUBrokerChanSyncReq *req = (NVGPUBrokerChanSyncReq *)payload;
                NVGPUVkChannel *ch = client_find_chan(cs, req->chan_id);
                int rc = ch ? nvgpu_vk_chan_sync(g_ctx, ch, req->timeout_ms) : -1;
                send_reply(cs->sock, hdr.op, rc == 0 ? 0 : -ETIMEDOUT, NULL, 0, -1);
                break;
            }

            case NVGPU_BOP_MEM_EXPORT: {
                NVGPUBrokerMemExportReq *req = (NVGPUBrokerMemExportReq *)payload;
                NVGPUExtMemToken tok;
                memset(&tok, 0, sizeof(tok));
                tok.magic        = NVGPU_EXT_MEM_MAGIC;
                tok.phys_or_iova = req->phys_or_iova;
                tok.size         = req->size;
                tok.is_gart      = req->is_gart;
                tok.owner_pid    = (uint32_t)getpid();
                if (nvgpu_vk_broker_export_mem(g_ctx, req->phys_or_iova, req->size, req->is_gart != 0,
                                               &tok.export_id, &tok.slab_id, &tok.slab_off, &tok.slab_size) != 0) {
                    send_reply(cs->sock, hdr.op, -EINVAL, NULL, 0, -1);
                    break;
                }
                int tfd = make_token_fd(&tok);
                if (tfd < 0) {
                    nvgpu_vk_broker_release_export(g_ctx, tok.export_id);
                    send_reply(cs->sock, hdr.op, -EIO, NULL, 0, -1);
                    break;
                }
                send_reply(cs->sock, hdr.op, 0, NULL, 0, tfd);
                close(tfd);
                break;
            }
            case NVGPU_BOP_MEM_IMPORT: {
                if (recv_fd < 0) {
                    send_reply(cs->sock, hdr.op, -EINVAL, NULL, 0, -1);
                    break;
                }
                NVGPUExtMemToken tok;
                memset(&tok, 0, sizeof(tok));
                lseek(recv_fd, 0, SEEK_SET);
                ssize_t nr = read(recv_fd, &tok, sizeof(tok));
                close(recv_fd);
                recv_fd = -1;
                if (nr != (ssize_t)sizeof(tok) || tok.magic != NVGPU_EXT_MEM_MAGIC) {
                    send_reply(cs->sock, hdr.op, -EINVAL, NULL, 0, -1);
                    break;
                }
                NVGPUBrokerMemImportResp resp;
                memset(&resp, 0, sizeof(resp));
                bool is_gart = false;
                int slab_fd = -1;
                if (nvgpu_vk_broker_import_mem(g_ctx, tok.export_id, &resp.phys_or_iova, &resp.size,
                                               &is_gart, &resp.slab_id, &resp.slab_off, &resp.slab_size,
                                               &slab_fd) != 0) {
                    send_reply(cs->sock, hdr.op, -ENOENT, NULL, 0, -1);
                    break;
                }
                resp.export_id = tok.export_id;
                resp.is_gart   = is_gart ? 1U : 0U;
                int pass_fd = -1;
                uint32_t sgen = is_gart ? nvgpu_vk_broker_get_gart_slab_gen(g_ctx, resp.slab_id) : 0U;
                if (is_gart && resp.slab_id < 128U && cs->sent_slab_gen[resp.slab_id] != sgen) {
                    pass_fd = slab_fd;
                    resp.has_fd = 1U;
                    cs->sent_slab_gen[resp.slab_id] = sgen;
                }
                track_u64_add(&cs->ext_imports, &cs->ext_cnt, &cs->ext_cap, tok.export_id);
                send_reply(cs->sock, hdr.op, 0, &resp, sizeof(resp), pass_fd);
                break;
            }
            case NVGPU_BOP_MEM_RELEASE_EXT: {
                uint64_t eid = *(uint64_t *)payload;
                nvgpu_vk_broker_release_export(g_ctx, eid);
                track_u64_del(cs->ext_imports, &cs->ext_cnt, eid);
                send_reply(cs->sock, hdr.op, 0, NULL, 0, -1);
                break;
            }

            default:
                send_reply(cs->sock, hdr.op, -ENOSYS, NULL, 0, -1);
                break;
        }
        if (recv_fd >= 0) close(recv_fd);
    }

    free(payload);
    client_cleanup(cs);
    return NULL;
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);

    const char *sock_path = getenv("NVGPU_BROKER_SOCK");
    if (!sock_path || !sock_path[0]) sock_path = NVGPU_BROKER_DEFAULT_SOCK;
    const char *fw_dir = NULL;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--socket") == 0 && i + 1 < argc) sock_path = argv[++i];
        else if (strcmp(argv[i], "--fw-dir") == 0 && i + 1 < argc) fw_dir = argv[++i];
    }

    /* Broker always opens NVGPUDirect.kext directly as sole hardware owner */
    setenv("NVGPU_NO_BROKER", "1", 1);
    setenv("NVGPU_VK_NO_PERSIST", "1", 1);

    signal(SIGPIPE, SIG_IGN);
    signal(SIGINT,  on_sig);
    signal(SIGTERM, on_sig);

    printf("[broker] Booting RTX 5070 GSP-RM GPU broker daemon...\n");
    if (nvgpu_vk_open(fw_dir, &g_ctx) != 0) {
        fprintf(stderr, "[broker] FATAL: nvgpu_vk_open() failed!\n");
        return 1;
    }

    /* Install graceful shutdown handlers AFTER nvgpu_vk_open() so SIGTERM/SIGINT
     * perform clean GSP_SUSPEND (CPUCTL=0x2a0) instead of emergency FLR quiesce. */
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_sig;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT,  &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    unlink(sock_path);
    g_listen_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (g_listen_fd < 0) {
        perror("[broker] socket");
        nvgpu_vk_close(g_ctx);
        return 1;
    }
    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", sock_path);
    if (bind(g_listen_fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("[broker] bind");
        close(g_listen_fd);
        nvgpu_vk_close(g_ctx);
        return 1;
    }
    chmod(sock_path, 0666);
    if (listen(g_listen_fd, 32) != 0) {
        perror("[broker] listen");
        close(g_listen_fd);
        unlink(sock_path);
        nvgpu_vk_close(g_ctx);
        return 1;
    }

    printf("[broker] READY on %s (pid=%d) — multi-process zero-copy Vulkan sharing ACTIVE!\n",
           sock_path, (int)getpid());

    uint32_t next_client_id = 1;
    while (!g_stop) {
        int cfd = accept(g_listen_fd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        int one = 1;
        setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));

        ClientState *cs = (ClientState *)calloc(1, sizeof(*cs));
        if (!cs) { close(cfd); continue; }
        cs->sock      = cfd;
        cs->client_id = next_client_id++;
        cs->va_slot   = -1;
        active_client_register(cfd);
        pthread_t th;
        if (pthread_create(&th, NULL, client_thread_main, cs) == 0) {
            pthread_detach(th);
        } else {
            active_client_unregister(cfd);
            close(cfd);
            free(cs);
        }
    }

    printf("[broker] Shutting down cleanly (waiting for %d active client threads)...\n",
           g_active_clients);
    unlink(sock_path);
    if (g_listen_fd >= 0) close(g_listen_fd);

    pthread_mutex_lock(&g_clients_mtx);
    for (int i = 0; i < MAX_TRACKED_CLIENTS; i++) {
        if (g_client_socks[i] > 0)
            shutdown(g_client_socks[i], SHUT_RDWR);
    }
    struct timespec dl;
    clock_gettime(CLOCK_REALTIME, &dl);
    dl.tv_sec += 3;
    while (g_active_clients > 0) {
        if (pthread_cond_timedwait(&g_clients_cond, &g_clients_mtx, &dl) == ETIMEDOUT) {
            fprintf(stderr, "[broker] Warning: %d client thread(s) still blocked after 3s — proceeding with DART-safe GSP halt\n",
                    g_active_clients);
            break;
        }
    }
    pthread_mutex_unlock(&g_clients_mtx);

    printf("[broker] All client threads exited — performing DART-safe GSP halt...\n");
    nvgpu_vk_close(g_ctx);
    printf("[broker] Exited cleanly.\n");
    return 0;
}
