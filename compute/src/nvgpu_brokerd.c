/*
 * nvgpu_brokerd.c
 *
 * Lightweight Multi-Process RTX 5070 GPU Broker Daemon for macOS ARM64.
 *
 * - Owns the booted NVGPUContext, shared semaphore pool and pinned GART slabs.
 * - Grants bounded, disjoint GPU VA windows over AF_UNIX + SCM_RIGHTS.
 * - Drains every worker before destroying the hardware context.
 */

#include "nvgpu_broker_proto.h"
#include "nvgpu_internal.h"
#include "nvgpu_vk.h"

#include <errno.h>
#include <fcntl.h>
#include <os/os_sync_wait_on_address.h>
#include <pthread.h>
#ifdef __APPLE__
#include <pthread/qos.h>
#endif
#include <poll.h>
#include <sys/file.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "nvgpu_profile_writer.h"

static _Atomic sig_atomic_t  g_stop = 0;
static int                   g_listen_fd = -1;
static int                   g_sem_fd = -1;
static uint64_t              g_sem_size, g_sem_gpu_va;
static uint8_t              *g_sem_cpu;
static NVGPUContext         *g_ctx = NULL;

static pthread_mutex_t       g_clients_mtx  = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t        g_clients_cond = PTHREAD_COND_INITIALIZER;
static int                   g_active_clients = 0;
#define MAX_TRACKED_CLIENTS  128
static int                   g_client_socks[MAX_TRACKED_CLIENTS];
static uint32_t              g_va_slot_mask = 0; /* 14 x 64 GB reclaimed GPU VA windows in [64 GB .. 960 GB) */

static bool active_client_register(int sock) {
    pthread_mutex_lock(&g_clients_mtx);
    bool ok = !g_stop && g_active_clients < MAX_TRACKED_CLIENTS;
    if (ok) g_client_socks[g_active_clients++] = sock;
    pthread_mutex_unlock(&g_clients_mtx);
    return ok;
}

/* Last action of a worker. Retire descriptors under the same lock as
 * shutdown() to avoid signaling an unrelated client after fd reuse. */
static void active_client_unregister(int sock) {
    pthread_mutex_lock(&g_clients_mtx);
    for (int i = 0; i < g_active_clients; i++) {
        if (g_client_socks[i] == sock) {
            g_client_socks[i] = g_client_socks[--g_active_clients];
            close(sock);
            break;
        }
    }
    if (g_active_clients == 0)
        pthread_cond_broadcast(&g_clients_cond);
    pthread_mutex_unlock(&g_clients_mtx);
}

static void on_sig(int sig) {
    (void)sig;
    g_stop = 1;
}

/* A timeout is diagnostic only. Closing g_ctx with even one worker inside
 * RM can race DMA unmapping. Socket shutdown interrupts blocked reads/writes. */
static void drain_clients(void) {
    pthread_mutex_lock(&g_clients_mtx);
    printf("[broker] Draining %d client worker(s)...\n", g_active_clients);
    for (int i = 0; i < g_active_clients; i++)
        shutdown(g_client_socks[i], SHUT_RDWR);
    while (g_active_clients > 0) {
        struct timespec dl;
        clock_gettime(CLOCK_REALTIME, &dl);
        dl.tv_sec += 3;
        if (pthread_cond_timedwait(&g_clients_cond, &g_clients_mtx, &dl) == ETIMEDOUT)
            fprintf(stderr, "[broker] Still waiting for %d worker(s), retaining GPU context\n",
                    g_active_clients);
    }
    pthread_mutex_unlock(&g_clients_mtx);
}

/* Per-client resource tracker for guaranteed crash-safe cleanup on EOF/SIGKILL */
typedef struct TrackedRange { uint64_t addr, size; } TrackedRange;
typedef struct DeferredSubmit {
    struct DeferredSubmit *next;
    uint32_t wait_count;
    uint32_t exec_count;
    uint32_t signal_count;
    uint8_t  data[];
} DeferredSubmit;
typedef struct TrackedChan {
    uint32_t        id;
    NVGPUVkChannel *ptr;
    DeferredSubmit *def_head;
    DeferredSubmit *def_tail;
    uint32_t        def_cnt;
    uint64_t        blocked_since_ns;
} TrackedChan;

typedef struct ClientState {
    int             sock;
    uint32_t        client_id;
    int             va_slot;
    uint16_t        submit_errno;
    uint32_t        sent_slab_gen[128];

    TrackedChan    *chans;
    uint32_t        chan_cnt, chan_cap, next_chan_id;

    TrackedRange   *vrams;
    uint32_t        vram_cnt, vram_cap;

    TrackedRange   *garts;
    uint32_t        gart_cnt, gart_cap;

    TrackedRange   *bar1s;
    uint32_t        bar1_cnt, bar1_cap;

    TrackedRange   *allocs; /* RM reservations are distinct from PTE bindings. */
    uint32_t        alloc_cnt, alloc_cap;
    TrackedRange   *vas;
    uint32_t        va_cnt, va_cap;

    uint32_t       *sems;
    uint32_t        sem_cnt, sem_cap;

    uint64_t       *ext_imports;
    uint32_t        ext_cnt, ext_cap;

    pthread_mutex_t chan_mtx;
    bool            chan_mtx_init;
    pthread_mutex_t res_mtx;
    bool            res_mtx_init;

    /* Optional lock-free shared-memory submit ring (NVGPU_BOP_SUBMIT_RING_SETUP) */
    int             ring_fd;
    uint8_t        *ring_cpu;
    size_t          ring_size;
    pthread_t       submit_thread;
    bool            submit_thread_started;
    bool            ring_stop;
    pthread_mutex_t drain_mtx;
    pthread_cond_t  drain_cond;
    bool            drain_sync_init;
    uint32_t        ring_completed_pos;
    uint32_t        drain_waiters;
    uint32_t        deferred_total;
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

/* A bind can replace part of a sparse buffer, and a single unbind may
 * cover many binds. Keep the union of live PTE ranges in sorted order.
 * Reserve one extra slot before the MMU call for insertion or a split. */
static bool va_prepare(ClientState *cs, uint64_t addr, uint64_t size) {
    if (!size || size > UINT64_MAX - addr || cs->va_slot < 0) return false;
    uint64_t base = (cs->va_slot + 1ULL) * NVGPU_BROKER_VA_SIZE;
    bool owned = addr >= base && addr + size <= base + NVGPU_BROKER_VA_SIZE;
    for (uint32_t i = 0; !owned && i < cs->alloc_cnt; ++i) {
        TrackedRange r = cs->allocs[i];
        owned = addr >= r.addr && addr + size <= r.addr + r.size;
    }
    if (!owned) return false;
    if (cs->va_cnt == cs->va_cap) {
        uint32_t cap = cs->va_cap ? 2 * cs->va_cap : 64;
        if (cap <= cs->va_cap) return false;
        TrackedRange *ranges = realloc(cs->vas, cap * sizeof(*ranges));
        if (!ranges) return false;
        cs->vas = ranges;
        cs->va_cap = cap;
    }
    return true;
}

static void va_update(ClientState *cs, uint64_t addr, uint64_t size, bool bind) {
    TrackedRange *v = cs->vas;
    uint64_t end = addr + size;
    uint32_t lo = 0, hi = cs->va_cnt;
    while (lo < hi) {
        uint32_t m = lo + (hi - lo) / 2;
        if (v[m].addr + v[m].size <= addr) lo = m + 1;
        else hi = m;
    }
    uint32_t j = lo;
    while (j < cs->va_cnt && v[j].addr < end) ++j;
    if (!bind && lo == j) return;
    uint64_t left = lo < j && v[lo].addr < addr ? v[lo].addr : addr;
    uint64_t right = lo < j ? v[j-1].addr + v[j-1].size : end;
    if (right < end) right = end;
    uint32_t n = bind ? 1 : (left < addr) + (right > end);
    memmove(v + lo + n, v + j, (cs->va_cnt - j) * sizeof(*v));
    cs->va_cnt = cs->va_cnt - (j - lo) + n;
    if (bind) v[lo] = (TrackedRange){left, right - left};
    else {
        if (left < addr) v[lo++] = (TrackedRange){left, addr - left};
        if (right > end) v[lo] = (TrackedRange){end, right - end};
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

static bool track_u64_add(uint64_t **arr, uint32_t *cnt, uint32_t *cap, uint64_t v) {
    if (*cnt >= *cap) {
        uint32_t nc = *cap ? *cap * 2U : 32U;
        uint64_t *na = (uint64_t *)realloc(*arr, (size_t)nc * sizeof(*na));
        if (!na) return false;
        *arr = na; *cap = nc;
    }
    (*arr)[(*cnt)++] = v;
    return true;
}

static bool track_u64_del(uint64_t *arr, uint32_t *cnt, uint64_t v) {
    for (uint32_t i = 0; i < *cnt; i++) {
        if (arr[i] == v) { arr[i] = arr[--(*cnt)]; return true; }
    }
    return false;
}

static TrackedChan *client_find_tracked_chan(ClientState *cs, uint32_t id) {
    for (uint32_t i = 0; i < cs->chan_cnt; i++) {
        if (cs->chans[i].id == id) return &cs->chans[i];
    }
    return NULL;
}

static NVGPUVkChannel *client_find_chan(ClientState *cs, uint32_t id) {
    TrackedChan *tc = client_find_tracked_chan(cs, id);
    return tc ? tc->ptr : NULL;
}

static void chan_free_deferred(ClientState *cs, TrackedChan *tc) {
    if (!tc) return;
    DeferredSubmit *ds = tc->def_head;
    while (ds) {
        DeferredSubmit *next = ds->next;
        free(ds);
        ds = next;
    }
    if (tc->def_cnt > 0U)
        __atomic_sub_fetch(&cs->deferred_total, tc->def_cnt, __ATOMIC_RELEASE);
    tc->def_head = NULL;
    tc->def_tail = NULL;
    tc->def_cnt = 0U;
    tc->blocked_since_ns = 0ULL;
}

static int chan_enqueue_deferred(ClientState *cs, TrackedChan *tc,
                                 const NVGPUVkSemOp *waits, uint32_t wait_count,
                                 const NVGPUGpfifoEntry *execs, uint32_t exec_count,
                                 const NVGPUVkSemOp *signals, uint32_t signal_count) {
    if (!tc || tc->def_cnt >= 4096U) return -1;
    uint64_t wait_b = (uint64_t)wait_count * sizeof(NVGPUVkSemOp);
    uint64_t exec_b = (uint64_t)exec_count * sizeof(NVGPUGpfifoEntry);
    uint64_t sig_b  = (uint64_t)signal_count * sizeof(NVGPUVkSemOp);
    DeferredSubmit *ds = (DeferredSubmit *)malloc(sizeof(DeferredSubmit) + (size_t)(wait_b + exec_b + sig_b));
    if (!ds) return -1;
    ds->next = NULL;
    ds->wait_count = wait_count;
    ds->exec_count = exec_count;
    ds->signal_count = signal_count;
    uint8_t *dst = ds->data;
    if (wait_count)   { memcpy(dst, waits,   (size_t)wait_b); dst += wait_b; }
    if (exec_count)   { memcpy(dst, execs,   (size_t)exec_b); dst += exec_b; }
    if (signal_count) { memcpy(dst, signals, (size_t)sig_b);  }
    if (tc->def_tail) tc->def_tail->next = ds;
    else tc->def_head = ds;
    tc->def_tail = ds;
    tc->def_cnt++;
    uint32_t tot = __atomic_add_fetch(&cs->deferred_total, 1U, __ATOMIC_RELEASE);
    if (tc->blocked_since_ns == 0ULL)
        tc->blocked_since_ns = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    static int s_diag_metro = -1;
    if (s_diag_metro < 0) {
        const char *e = getenv("NVGPU_DIAG_METRO");
        s_diag_metro = (e && e[0] == '1') ? 1 : 0;
    }
    if (s_diag_metro && (tc->def_cnt == 1U || (tc->def_cnt % 100U) == 0U)) {
        fprintf(stderr, "[broker-defer] client=%u chan=%u queued=%u total_deferred=%u\n",
                cs->client_id, tc->id, tc->def_cnt, tot);
    }
    return 0;
}

static uint16_t *submit_status(int slot);

static void client_flush_deferred_submits(ClientState *cs, NVGPUSubmitRingHdr *hdr) {
    if (__atomic_load_n(&cs->deferred_total, __ATOMIC_ACQUIRE) == 0U ||
        __atomic_load_n(&cs->submit_errno, __ATOMIC_ACQUIRE) != 0U) {
        return;
    }
    pthread_mutex_lock(&cs->chan_mtx);
    for (uint32_t i = 0; i < cs->chan_cnt; i++) {
        TrackedChan *tc = &cs->chans[i];
        while (tc->def_head != NULL &&
               __atomic_load_n(&cs->submit_errno, __ATOMIC_ACQUIRE) == 0U) {
            DeferredSubmit *ds = tc->def_head;
            const uint8_t *p = ds->data;
            const NVGPUVkSemOp *waits = ds->wait_count ? (const NVGPUVkSemOp *)p : NULL;
            p += (size_t)ds->wait_count * sizeof(NVGPUVkSemOp);
            const NVGPUGpfifoEntry *execs = ds->exec_count ? (const NVGPUGpfifoEntry *)p : NULL;
            p += (size_t)ds->exec_count * sizeof(NVGPUGpfifoEntry);
            const NVGPUVkSemOp *signals = ds->signal_count ? (const NVGPUVkSemOp *)p : NULL;
            int rc = nvgpu_vk_chan_try_submit(g_ctx, tc->ptr, waits, ds->wait_count,
                                              execs, ds->exec_count, signals, ds->signal_count);
            if (rc == 0) {
                tc->def_head = ds->next;
                if (!tc->def_head) tc->def_tail = NULL;
                free(ds);
                tc->def_cnt--;
                __atomic_sub_fetch(&cs->deferred_total, 1U, __ATOMIC_RELEASE);
                tc->blocked_since_ns = 0ULL;
                __atomic_fetch_add(&hdr->total_submits, 1ULL, __ATOMIC_RELAXED);
                continue;
            }
            if (rc == EAGAIN) {
                uint64_t now = clock_gettime_nsec_np(CLOCK_MONOTONIC);
                if (tc->blocked_since_ns == 0ULL) {
                    tc->blocked_since_ns = now;
                } else if (now - tc->blocked_since_ns >= 5000000000ULL) {
                    fprintf(stderr, "[broker] Client #%u channel %u deferred GPFIFO full timeout (>5s, queued=%u), lease lost\n",
                            cs->client_id, tc->id, tc->def_cnt);
                    nvgpu_vk_chan_dump_timeout_diag(g_ctx, tc->ptr, ds->exec_count);
                    __atomic_store_n(&cs->submit_errno, EIO, __ATOMIC_RELEASE);
                    __atomic_store_n(submit_status(cs->va_slot), EIO, __ATOMIC_RELEASE);
                    chan_free_deferred(cs, tc);
                }
                break;
            }
            __atomic_store_n(&cs->submit_errno, EIO, __ATOMIC_RELEASE);
            __atomic_store_n(submit_status(cs->va_slot), EIO, __ATOMIC_RELEASE);
            fprintf(stderr, "[broker] Client #%u channel %u deferred submit failed (EIO), lease lost\n",
                    cs->client_id, tc->id);
            chan_free_deferred(cs, tc);
            break;
        }
    }
    pthread_mutex_unlock(&cs->chan_mtx);
}

static void client_drain_chan_deferred(ClientState *cs, uint32_t chan_id, uint32_t timeout_ms) {
    if (__atomic_load_n(&cs->deferred_total, __ATOMIC_ACQUIRE) == 0U) return;
    uint64_t dl = clock_gettime_nsec_np(CLOCK_MONOTONIC) + (uint64_t)timeout_ms * 1000000ULL;
    while (true) {
        pthread_mutex_lock(&cs->chan_mtx);
        TrackedChan *tc = client_find_tracked_chan(cs, chan_id);
        bool done = (!tc || tc->def_head == NULL ||
                     __atomic_load_n(&cs->submit_errno, __ATOMIC_ACQUIRE) != 0U ||
                     __atomic_load_n(&cs->ring_stop, __ATOMIC_ACQUIRE) || g_stop);
        pthread_mutex_unlock(&cs->chan_mtx);
        if (done) break;
        if (clock_gettime_nsec_np(CLOCK_MONOTONIC) >= dl) break;
        usleep(200);
    }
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

static uint16_t *submit_status(int slot);

static void client_drain_submit_ring(ClientState *cs) {
    if (!cs->submit_thread_started || !cs->ring_cpu) return;
    NVGPUSubmitRingHdr *hdr = (NVGPUSubmitRingHdr *)cs->ring_cpu;
    uint32_t target = __atomic_load_n(&hdr->write_pos, __ATOMIC_ACQUIRE);
    if ((int32_t)(__atomic_load_n(&cs->ring_completed_pos, __ATOMIC_ACQUIRE) - target) >= 0)
        return;

    pthread_mutex_lock(&cs->drain_mtx);
    __atomic_add_fetch(&cs->drain_waiters, 1U, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&hdr->consumer_sleeping, __ATOMIC_ACQUIRE)) {
        os_sync_wake_by_address_any(&hdr->write_pos, sizeof(uint32_t),
                                    OS_SYNC_WAKE_BY_ADDRESS_SHARED);
    }
    while ((int32_t)(__atomic_load_n(&cs->ring_completed_pos, __ATOMIC_ACQUIRE) - target) < 0 &&
           !__atomic_load_n(&cs->ring_stop, __ATOMIC_ACQUIRE) && !g_stop) {
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_nsec += 5000000L;
        if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
        pthread_cond_timedwait(&cs->drain_cond, &cs->drain_mtx, &ts);
    }
    __atomic_sub_fetch(&cs->drain_waiters, 1U, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&cs->drain_mtx);
}

static void client_stop_submit_ring(ClientState *cs) {
    if (cs->submit_thread_started) {
        NVGPUSubmitRingHdr *hdr = (NVGPUSubmitRingHdr *)cs->ring_cpu;
        __atomic_store_n(&cs->ring_stop, true, __ATOMIC_SEQ_CST);
        if (hdr) {
            __atomic_store_n(&hdr->consumer_closed, 1U, __ATOMIC_SEQ_CST);
            os_sync_wake_by_address_all(&hdr->write_pos, sizeof(uint32_t),
                                        OS_SYNC_WAKE_BY_ADDRESS_SHARED);
            os_sync_wake_by_address_all(&hdr->read_pos, sizeof(uint32_t),
                                        OS_SYNC_WAKE_BY_ADDRESS_SHARED);
        }
        pthread_join(cs->submit_thread, NULL);
        cs->submit_thread_started = false;
    }
    if (cs->drain_sync_init) {
        pthread_cond_destroy(&cs->drain_cond);
        pthread_mutex_destroy(&cs->drain_mtx);
        cs->drain_sync_init = false;
    }
    if (cs->ring_cpu && cs->ring_size) {
        munmap(cs->ring_cpu, cs->ring_size);
        cs->ring_cpu = NULL;
        cs->ring_size = 0;
    }
    if (cs->ring_fd >= 0) {
        close(cs->ring_fd);
        cs->ring_fd = -1;
    }
}

static inline void cs_res_lock(ClientState *cs) {
    if (cs->res_mtx_init) pthread_mutex_lock(&cs->res_mtx);
}

static inline void cs_res_unlock(ClientState *cs) {
    if (cs->res_mtx_init) pthread_mutex_unlock(&cs->res_mtx);
}

static void client_apply_ring_ctrl(ClientState *cs, const NVGPUSubmitRingRec *rec,
                                   const uint8_t *pay, uint32_t pay_len,
                                   NVGPUSubmitRingHdr *hdr) {
    int rc = 0;
    uint16_t err = 0;
    switch (rec->pad) {
    case NVGPU_RING_OP_VA_BIND: {
        if (pay_len != sizeof(NVGPUBrokerVaBindReq)) { err = EPROTO; rc = -1; break; }
        NVGPUBrokerVaBindReq req;
        memcpy(&req, pay, sizeof(req));
        cs_res_lock(cs);
        bool ok = va_prepare(cs, req.gpu_va, req.size);
        cs_res_unlock(cs);
        if (!ok) { err = EINVAL; rc = -1; break; }
        rc = nvgpu_vk_va_bind_mode(g_ctx, req.gpu_va, req.phys_or_iova, req.size,
                                   req.is_gart != 0, req.gart_cached,
                                   req.pte_kind, req.invalidate_tlb != 0);
        if (rc == 0) {
            cs_res_lock(cs);
            va_update(cs, req.gpu_va, req.size, true);
            cs_res_unlock(cs);
        } else {
            err = EIO;
        }
        break;
    }
    case NVGPU_RING_OP_VA_UNBIND: {
        if (pay_len != sizeof(NVGPUBrokerFreeReq)) { err = EPROTO; rc = -1; break; }
        NVGPUBrokerFreeReq req;
        memcpy(&req, pay, sizeof(req));
        cs_res_lock(cs);
        bool ok = va_prepare(cs, req.addr, req.size);
        cs_res_unlock(cs);
        if (!ok) { err = EINVAL; rc = -1; break; }
        rc = nvgpu_vk_va_unbind(g_ctx, req.addr, req.size,
                                (req.flags & 1U) != 0, (req.flags & 2U) != 0);
        if (rc == 0) {
            cs_res_lock(cs);
            va_update(cs, req.addr, req.size, (req.flags & 1U) != 0);
            cs_res_unlock(cs);
        } else {
            err = EIO;
        }
        break;
    }
    case NVGPU_RING_OP_TLB_INV:
        if (pay_len != 0U) { err = EPROTO; rc = -1; break; }
        rc = nvgpu_vk_tlb_invalidate(g_ctx);
        if (rc != 0) err = EIO;
        break;
    case NVGPU_RING_OP_FREE_VRAM: {
        if (pay_len != sizeof(NVGPUBrokerFreeReq)) { err = EPROTO; rc = -1; break; }
        NVGPUBrokerFreeReq req;
        memcpy(&req, pay, sizeof(req));
        nvgpu_vk_free_vram(g_ctx, req.addr, req.size);
        cs_res_lock(cs);
        track_range_del(cs->vrams, &cs->vram_cnt, req.addr);
        cs_res_unlock(cs);
        break;
    }
    case NVGPU_RING_OP_FREE_GART: {
        if (pay_len != sizeof(NVGPUBrokerFreeReq)) { err = EPROTO; rc = -1; break; }
        NVGPUBrokerFreeReq req;
        memcpy(&req, pay, sizeof(req));
        nvgpu_vk_free_gart(g_ctx, req.addr, req.size);
        cs_res_lock(cs);
        track_range_del(cs->garts, &cs->gart_cnt, req.addr);
        cs_res_unlock(cs);
        break;
    }
    case NVGPU_RING_OP_BAR1_FREE: {
        if (pay_len != sizeof(NVGPUBrokerFreeReq)) { err = EPROTO; rc = -1; break; }
        NVGPUBrokerFreeReq req;
        memcpy(&req, pay, sizeof(req));
        cs_res_lock(cs);
        track_range_del(cs->bar1s, &cs->bar1_cnt, req.addr);
        cs_res_unlock(cs);
        nvgpu_vk_free_bar1(g_ctx, req.addr, req.size);
        break;
    }
    default:
        err = EPROTO;
        rc = -1;
        break;
    }
    if (rc != 0) {
        __atomic_store_n(&cs->submit_errno, err ? err : EIO, __ATOMIC_RELEASE);
        __atomic_store_n(submit_status(cs->va_slot), err ? err : EIO, __ATOMIC_RELEASE);
        fprintf(stderr, "[broker] Client #%u ring ctrl op %u failed (%u), lease lost\n",
                cs->client_id, rec->pad, err ? err : EIO);
    } else {
        __atomic_fetch_add(&hdr->total_ctrl_ops, 1ULL, __ATOMIC_RELAXED);
    }
}

static void *submit_ring_thread_main(void *arg) {
    ClientState *cs = (ClientState *)arg;
    NVGPUSubmitRingHdr *hdr = (NVGPUSubmitRingHdr *)cs->ring_cpu;
    uint8_t *ring_data = cs->ring_cpu + NVGPU_SUBMIT_RING_HDR_BYTES;
    const uint32_t data_size = hdr->data_size;
    const uint32_t mask = data_size - 1U;

#ifdef __APPLE__
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif

    size_t scratch_cap = 4096U;
    uint8_t *scratch = (uint8_t *)malloc(scratch_cap);
    uint32_t rp = 0;

    while (!__atomic_load_n(&cs->ring_stop, __ATOMIC_ACQUIRE) && !g_stop) {
        uint32_t wp = __atomic_load_n(&hdr->write_pos, __ATOMIC_ACQUIRE);
        if (rp == wp) {
            client_flush_deferred_submits(cs, hdr);
            bool has_def = (__atomic_load_n(&cs->deferred_total, __ATOMIC_ACQUIRE) > 0U);
            if (!has_def) {
                /* Short 80 us spin window so back-to-back frame submits incur
                 * zero wakeup syscalls on both producer and consumer. */
                uint64_t spin_until = clock_gettime_nsec_np(CLOCK_MONOTONIC) + 80000ULL;
                while (rp == wp && !__atomic_load_n(&cs->ring_stop, __ATOMIC_ACQUIRE) && !g_stop) {
                    if (clock_gettime_nsec_np(CLOCK_MONOTONIC) >= spin_until)
                        break;
#if defined(__aarch64__)
                    __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
                    __asm__ volatile("pause" ::: "memory");
#endif
                    wp = __atomic_load_n(&hdr->write_pos, __ATOMIC_ACQUIRE);
                }
            }
            if (rp == wp) {
                /* Dekker handshake with producer's SEQ_CST write_pos store */
                __atomic_store_n(&hdr->consumer_sleeping, 1U, __ATOMIC_SEQ_CST);
                wp = __atomic_load_n(&hdr->write_pos, __ATOMIC_ACQUIRE);
                if (rp == wp && !__atomic_load_n(&cs->ring_stop, __ATOMIC_ACQUIRE) && !g_stop) {
                    uint64_t wait_ns = has_def ? 100000ULL : 2000000ULL;
                    os_sync_wait_on_address_with_timeout(
                        &hdr->write_pos, wp, sizeof(uint32_t),
                        OS_SYNC_WAIT_ON_ADDRESS_SHARED,
                        OS_CLOCK_MACH_ABSOLUTE_TIME, wait_ns);
                }
                __atomic_store_n(&hdr->consumer_sleeping, 0U, __ATOMIC_RELEASE);
                continue;
            }
        }

        while (rp != wp && !__atomic_load_n(&cs->ring_stop, __ATOMIC_ACQUIRE) && !g_stop) {
            uint32_t avail = wp - rp;
            if (avail > data_size || avail < sizeof(NVGPUSubmitRingRec)) {
                fprintf(stderr, "[broker] Client #%u submit ring EPROTO (reason=1 rp=%u wp=%u off=%u tail=%u avail=%u rec_bytes=%u)\n",
                        cs->client_id, rp, wp, rp & mask, data_size - (rp & mask), avail, 0U);
                __atomic_store_n(&cs->submit_errno, EPROTO, __ATOMIC_RELEASE);
                __atomic_store_n(submit_status(cs->va_slot), EPROTO, __ATOMIC_RELEASE);
                rp = wp;
                break;
            }

            uint32_t off = rp & mask;
            uint32_t tail_room = data_size - off;
            if (tail_room < sizeof(NVGPUSubmitRingRec)) {
                /* Producer publishes implicit short-tail padding together with
                 * the next record at offset 0; never consume a lone short tail. */
                if (avail < tail_room + sizeof(NVGPUSubmitRingRec)) {
                    fprintf(stderr, "[broker] Client #%u submit ring EPROTO (reason=2 rp=%u wp=%u off=%u tail=%u avail=%u rec_bytes=%u)\n",
                            cs->client_id, rp, wp, off, tail_room, avail, 0U);
                    __atomic_store_n(&cs->submit_errno, EPROTO, __ATOMIC_RELEASE);
                    __atomic_store_n(submit_status(cs->va_slot), EPROTO, __ATOMIC_RELEASE);
                    rp = wp;
                    break;
                }
                rp += tail_room;
                avail -= tail_room;
                off = 0U;
                tail_room = data_size;
            }

            NVGPUSubmitRingRec rec;
            memcpy(&rec, ring_data + off, sizeof(rec));
            if (rec.rec_bytes < sizeof(NVGPUSubmitRingRec) ||
                (rec.rec_bytes & 7U) != 0U ||
                rec.rec_bytes > tail_room ||
                rec.rec_bytes > avail) {
                fprintf(stderr, "[broker] Client #%u submit ring EPROTO (reason=3 rp=%u wp=%u off=%u tail=%u avail=%u rec_bytes=%u)\n",
                        cs->client_id, rp, wp, off, tail_room, avail, rec.rec_bytes);
                __atomic_store_n(&cs->submit_errno, EPROTO, __ATOMIC_RELEASE);
                __atomic_store_n(submit_status(cs->va_slot), EPROTO, __ATOMIC_RELEASE);
                rp = wp;
                break;
            }

            if (rec.chan_id == 0U && rec.pad != NVGPU_RING_OP_PAD &&
                __atomic_load_n(&cs->submit_errno, __ATOMIC_ACQUIRE) == 0U) {
                uint32_t pay_len = rec.wait_count;
                if (sizeof(NVGPUSubmitRingRec) + pay_len > rec.rec_bytes) {
                    __atomic_store_n(&cs->submit_errno, EPROTO, __ATOMIC_RELEASE);
                    __atomic_store_n(submit_status(cs->va_slot), EPROTO, __ATOMIC_RELEASE);
                } else {
                    client_apply_ring_ctrl(cs, &rec, ring_data + off + sizeof(NVGPUSubmitRingRec), pay_len, hdr);
                }
            } else if (rec.chan_id != 0U && __atomic_load_n(&cs->submit_errno, __ATOMIC_ACQUIRE) == 0U) {
                uint64_t wait_b = (uint64_t)rec.wait_count * sizeof(NVGPUVkSemOp);
                uint64_t exec_b = (uint64_t)rec.exec_count * sizeof(NVGPUGpfifoEntry);
                uint64_t sig_b  = (uint64_t)rec.signal_count * sizeof(NVGPUVkSemOp);
                uint64_t pay_b  = wait_b + exec_b + sig_b;
                if (rec.wait_count > 65536U || rec.exec_count > 65536U || rec.signal_count > 65536U ||
                    sizeof(NVGPUSubmitRingRec) + pay_b > rec.rec_bytes) {
                    fprintf(stderr, "[broker] Client #%u submit ring EPROTO (reason=4 rp=%u wp=%u off=%u tail=%u avail=%u rec_bytes=%u)\n",
                            cs->client_id, rp, wp, off, tail_room, avail, rec.rec_bytes);
                    __atomic_store_n(&cs->submit_errno, EPROTO, __ATOMIC_RELEASE);
                    __atomic_store_n(submit_status(cs->va_slot), EPROTO, __ATOMIC_RELEASE);
                } else {
                    if (pay_b > scratch_cap) {
                        uint8_t *ns = (uint8_t *)realloc(scratch, (size_t)pay_b);
                        if (ns) { scratch = ns; scratch_cap = (size_t)pay_b; }
                    }
                    if (pay_b > 0 && (!scratch || pay_b > scratch_cap)) {
                        __atomic_store_n(&cs->submit_errno, ENOMEM, __ATOMIC_RELEASE);
                        __atomic_store_n(submit_status(cs->va_slot), ENOMEM, __ATOMIC_RELEASE);
                    } else {
                        if (pay_b > 0)
                            memcpy(scratch, ring_data + off + sizeof(NVGPUSubmitRingRec), (size_t)pay_b);
                        const uint8_t *p = scratch;
                        const NVGPUVkSemOp *waits = rec.wait_count ? (const NVGPUVkSemOp *)p : NULL;
                        p += wait_b;
                        const NVGPUGpfifoEntry *execs = rec.exec_count ? (const NVGPUGpfifoEntry *)p : NULL;
                        p += exec_b;
                        const NVGPUVkSemOp *signals = rec.signal_count ? (const NVGPUVkSemOp *)p : NULL;

                        pthread_mutex_lock(&cs->chan_mtx);
                        TrackedChan *tc = client_find_tracked_chan(cs, rec.chan_id);
                        uint16_t err = 0;
                        if (!tc || !tc->ptr) {
                            err = EINVAL;
                        } else if (tc->def_head != NULL) {
                            if (chan_enqueue_deferred(cs, tc, waits, rec.wait_count,
                                                      execs, rec.exec_count,
                                                      signals, rec.signal_count) != 0) {
                                err = ENOMEM;
                            }
                        } else {
                            int rc = nvgpu_vk_chan_try_submit(g_ctx, tc->ptr, waits, rec.wait_count,
                                                              execs, rec.exec_count,
                                                              signals, rec.signal_count);
                            if (rc == 0) {
                                __atomic_fetch_add(&hdr->total_submits, 1ULL, __ATOMIC_RELAXED);
                            } else if (rc == EAGAIN) {
                                if (chan_enqueue_deferred(cs, tc, waits, rec.wait_count,
                                                          execs, rec.exec_count,
                                                          signals, rec.signal_count) != 0) {
                                    err = ENOMEM;
                                }
                            } else {
                                err = EIO;
                            }
                        }
                        pthread_mutex_unlock(&cs->chan_mtx);
                        if (err != 0) {
                            __atomic_store_n(&cs->submit_errno, err, __ATOMIC_RELEASE);
                            __atomic_store_n(submit_status(cs->va_slot), err, __ATOMIC_RELEASE);
                            fprintf(stderr, "[broker] Client #%u channel %u ring submit failed (%u), lease lost\n",
                                    cs->client_id, rec.chan_id, err);
                        }
                    }
                }
            }

            rp += rec.rec_bytes;
            __atomic_store_n(&hdr->read_pos, rp, __ATOMIC_SEQ_CST);
            if (__atomic_load_n(&hdr->producer_waiting, __ATOMIC_ACQUIRE)) {
                os_sync_wake_by_address_all(&hdr->read_pos, sizeof(uint32_t),
                                            OS_SYNC_WAKE_BY_ADDRESS_SHARED);
            }
            wp = __atomic_load_n(&hdr->write_pos, __ATOMIC_ACQUIRE);
        }

        client_flush_deferred_submits(cs, hdr);
        __atomic_store_n(&cs->ring_completed_pos, rp, __ATOMIC_SEQ_CST);
        if (__atomic_load_n(&cs->drain_waiters, __ATOMIC_ACQUIRE) > 0U) {
            pthread_mutex_lock(&cs->drain_mtx);
            pthread_cond_broadcast(&cs->drain_cond);
            pthread_mutex_unlock(&cs->drain_mtx);
        }
    }

    __atomic_store_n(&hdr->consumer_closed, 1U, __ATOMIC_SEQ_CST);
    __atomic_store_n(&cs->ring_completed_pos, rp, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&cs->drain_waiters, __ATOMIC_ACQUIRE) > 0U) {
        pthread_mutex_lock(&cs->drain_mtx);
        pthread_cond_broadcast(&cs->drain_cond);
        pthread_mutex_unlock(&cs->drain_mtx);
    }
    free(scratch);
    return NULL;
}

static int client_setup_submit_ring(ClientState *cs) {
    if (cs->ring_cpu != NULL) {
        NVGPUBrokerSubmitRingResp resp = {
            .total_size = (uint32_t)cs->ring_size,
            .hdr_size   = NVGPU_SUBMIT_RING_HDR_BYTES,
            .data_size  = NVGPU_SUBMIT_RING_DATA_SIZE,
        };
        return send_reply(cs->sock, NVGPU_BOP_SUBMIT_RING_SETUP, 0, &resp, sizeof(resp), cs->ring_fd);
    }

    char tmpl[] = "/tmp/nvgpu-sring-XXXXXX";
    int fd = mkstemp(tmpl);
    if (fd < 0)
        return send_reply(cs->sock, NVGPU_BOP_SUBMIT_RING_SETUP, -errno, NULL, 0, -1);
    unlink(tmpl);
    fcntl(fd, F_SETFD, FD_CLOEXEC);

    if (ftruncate(fd, (off_t)NVGPU_SUBMIT_RING_TOTAL_SIZE) != 0) {
        int err = errno;
        close(fd);
        return send_reply(cs->sock, NVGPU_BOP_SUBMIT_RING_SETUP, -err, NULL, 0, -1);
    }

    void *map = mmap(NULL, NVGPU_SUBMIT_RING_TOTAL_SIZE, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (map == MAP_FAILED) {
        int err = errno;
        close(fd);
        return send_reply(cs->sock, NVGPU_BOP_SUBMIT_RING_SETUP, -err, NULL, 0, -1);
    }

    memset(map, 0, NVGPU_SUBMIT_RING_HDR_BYTES);
    NVGPUSubmitRingHdr *hdr = (NVGPUSubmitRingHdr *)map;
    hdr->magic     = NVGPU_SUBMIT_RING_MAGIC;
    hdr->data_size = NVGPU_SUBMIT_RING_DATA_SIZE;

    if (pthread_mutex_init(&cs->drain_mtx, NULL) != 0) {
        munmap(map, NVGPU_SUBMIT_RING_TOTAL_SIZE);
        close(fd);
        return send_reply(cs->sock, NVGPU_BOP_SUBMIT_RING_SETUP, -ENOMEM, NULL, 0, -1);
    }
    if (pthread_cond_init(&cs->drain_cond, NULL) != 0) {
        pthread_mutex_destroy(&cs->drain_mtx);
        munmap(map, NVGPU_SUBMIT_RING_TOTAL_SIZE);
        close(fd);
        return send_reply(cs->sock, NVGPU_BOP_SUBMIT_RING_SETUP, -ENOMEM, NULL, 0, -1);
    }

    cs->ring_fd            = fd;
    cs->ring_cpu           = (uint8_t *)map;
    cs->ring_size          = NVGPU_SUBMIT_RING_TOTAL_SIZE;
    cs->ring_stop          = false;
    cs->ring_completed_pos = 0;
    cs->drain_waiters      = 0;
    cs->drain_sync_init    = true;

    if (pthread_create(&cs->submit_thread, NULL, submit_ring_thread_main, cs) != 0) {
        client_stop_submit_ring(cs);
        return send_reply(cs->sock, NVGPU_BOP_SUBMIT_RING_SETUP, -EAGAIN, NULL, 0, -1);
    }
    cs->submit_thread_started = true;

    NVGPUBrokerSubmitRingResp resp = {
        .total_size = NVGPU_SUBMIT_RING_TOTAL_SIZE,
        .hdr_size   = NVGPU_SUBMIT_RING_HDR_BYTES,
        .data_size  = NVGPU_SUBMIT_RING_DATA_SIZE,
    };
    return send_reply(cs->sock, NVGPU_BOP_SUBMIT_RING_SETUP, 0, &resp, sizeof(resp), cs->ring_fd);
}

static void client_cleanup(ClientState *cs) {
    client_stop_submit_ring(cs);
    if (cs->chan_mtx_init) {
        pthread_mutex_destroy(&cs->chan_mtx);
        cs->chan_mtx_init = false;
    }
    if (cs->res_mtx_init) {
        pthread_mutex_destroy(&cs->res_mtx);
        cs->res_mtx_init = false;
    }
    if (cs->chan_cnt || cs->vram_cnt || cs->gart_cnt || cs->va_cnt || cs->sem_cnt || cs->ext_cnt) {
        fprintf(stderr, "[broker] Client #%u disconnected with live resources "
                        "(chans=%u vram=%u gart=%u va=%u sems=%u ext=%u) — cleaning up safely...\n",
                cs->client_id, cs->chan_cnt, cs->vram_cnt, cs->gart_cnt,
                cs->va_cnt, cs->sem_cnt, cs->ext_cnt);
    }
    /* 1. Sync & destroy surviving channels first so GPU stops accessing client buffers */
    for (uint32_t i = 0; i < cs->chan_cnt; i++) {
        chan_free_deferred(cs, &cs->chans[i]);
    }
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
    for (uint32_t i = 0; i < cs->alloc_cnt && !g_stop; ++i)
        nvgpu_vk_va_free(g_ctx, cs->allocs[i].addr, cs->allocs[i].size);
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
    if (cs->va_slot >= 0 && cs->va_slot < (int)NVGPU_BROKER_VA_SLOTS) {
        pthread_mutex_lock(&g_clients_mtx);
        g_va_slot_mask &= ~(1U << cs->va_slot);
        pthread_mutex_unlock(&g_clients_mtx);
    }
    free(cs->chans);
    free(cs->vrams);
    free(cs->garts);
    free(cs->bar1s);
    free(cs->allocs);
    free(cs->vas);
    free(cs->sems);
    free(cs->ext_imports);
    free(cs);
    active_client_unregister(sock_to_unreg);
}

static uint16_t *submit_status(int slot) {
    return (uint16_t *)(g_sem_cpu + NVGPU_VK_SUBMIT_ERROR_OFFSET(slot));
}

static int client_hello(ClientState *cs, const NVGPUBrokerHelloReq *req) {
    if (!req || req->version != NVGPU_BROKER_PROTO_VER ||
        (req->required_caps & ~NVGPU_BROKER_CAPS))
        return send_reply(cs->sock, NVGPU_BOP_HELLO, -EPROTONOSUPPORT, NULL, 0, -1);
    NVGPUBrokerHelloResp hr = {
        .version = NVGPU_BROKER_PROTO_VER,
        .caps = NVGPU_BROKER_CAPS,
        .gart_used = __atomic_load_n((uint64_t *)(g_sem_cpu + NVGPU_VK_GART_USED_OFFSET), __ATOMIC_ACQUIRE),
        .gart_available = __atomic_load_n((uint64_t *)(g_sem_cpu + NVGPU_VK_GART_AVAILABLE_OFFSET), __ATOMIC_ACQUIRE),
    };
    if (nvgpu_vk_get_info(g_ctx, &hr.info) != 0)
        return send_reply(cs->sock, NVGPU_BOP_HELLO, -EIO, NULL, 0, -1);
    if (req->probe_only)
        return send_reply(cs->sock, NVGPU_BOP_HELLO, 0, &hr, sizeof(hr), -1);

    /* 14 disjoint 64 GiB windows below the 40-bit GPFIFO address limit.
     * Repeated HELLO on the same session must never acquire a second lease. */
    if (cs->va_slot < 0) {
        pthread_mutex_lock(&g_clients_mtx);
        for (uint32_t slot = 0; slot < NVGPU_BROKER_VA_SLOTS; slot++) {
            if (!(g_va_slot_mask & (1U << slot))) {
                g_va_slot_mask |= 1U << slot;
                cs->va_slot = (int)slot;
                __atomic_store_n(submit_status(cs->va_slot), 0, __ATOMIC_RELEASE);
                break;
            }
        }
        pthread_mutex_unlock(&g_clients_mtx);
        if (cs->va_slot < 0)
            return send_reply(cs->sock, NVGPU_BOP_HELLO, -ENOSPC, NULL, 0, -1);
    }
    hr.info.client_va_base = (cs->va_slot + 1ULL) * NVGPU_BROKER_VA_SIZE;
    hr.info.client_va_size = NVGPU_BROKER_VA_SIZE;
    hr.sem_pool_size = g_sem_size;
    hr.sem_pool_gpu_va = g_sem_gpu_va;
    return send_reply(cs->sock, NVGPU_BOP_HELLO, 0, &hr, sizeof(hr), g_sem_fd);
}

/* Validate the complete wire shape before interpreting a reusable buffer. */
static bool valid_payload(const NVGPUBrokerHdr *hdr, const uint8_t *data) {
    size_t len = hdr->payload_len;
    switch (hdr->op) {
    case NVGPU_BOP_HELLO: return !len || len == sizeof(NVGPUBrokerHelloReq);
    case NVGPU_BOP_GET_VRAM_USED:
    case NVGPU_BOP_GET_TIMESTAMP:
    case NVGPU_BOP_GET_IRQ_COUNT:
    case NVGPU_BOP_TLB_INV:
    case NVGPU_BOP_MEM_IMPORT:
    case NVGPU_BOP_PING:
    case NVGPU_BOP_DISP_PROBE:
    case NVGPU_BOP_SUBMIT_RING_SETUP: return !len;
    case NVGPU_BOP_ALLOC_VRAM:
    case NVGPU_BOP_ALLOC_GART:
    case NVGPU_BOP_VA_ALLOC:
    case NVGPU_BOP_BAR1_ALLOC: return len == sizeof(NVGPUBrokerAllocReq);
    case NVGPU_BOP_FREE_VRAM:
    case NVGPU_BOP_FREE_GART:
    case NVGPU_BOP_VA_FREE:
    case NVGPU_BOP_VA_UNBIND:
    case NVGPU_BOP_BAR1_FREE: return len == sizeof(NVGPUBrokerFreeReq);
    case NVGPU_BOP_VA_BIND: return len == sizeof(NVGPUBrokerVaBindReq);
    case NVGPU_BOP_MEM_RELEASE_EXT:
    case NVGPU_BOP_SEM_ALLOC: return len == sizeof(uint64_t);
    case NVGPU_BOP_SEM_FREE:
    case NVGPU_BOP_CHAN_CREATE:
    case NVGPU_BOP_CHAN_DESTROY: return len == sizeof(uint32_t);
    case NVGPU_BOP_SEM_SIGNAL_CPU: return len == sizeof(NVGPUVkSemOp);
    case NVGPU_BOP_CHAN_SYNC: return len == sizeof(NVGPUBrokerChanSyncReq);
    case NVGPU_BOP_MEM_EXPORT: return len == sizeof(NVGPUBrokerMemExportReq);
    case NVGPU_BOP_DISP_SCANOUT: return len == sizeof(NVGPUBrokerDispScanoutReq);
    case NVGPU_BOP_DISP_MODESET: return len == sizeof(NVGPUBrokerDispModesetReq);
    case NVGPU_BOP_DISP_FLIP: return len == sizeof(NVGPUBrokerDispFlipReq);
    case NVGPU_BOP_DISP_WAIT_FLIP: return len == sizeof(NVGPUBrokerDispWaitFlipReq);
    case NVGPU_BOP_DISP_SET_VRR: return len == sizeof(NVGPUBrokerDispVrrReq);
    case NVGPU_BOP_DISP_SET_HDR_METADATA: return len == sizeof(NVGPUBrokerDispHdrReq);
    case NVGPU_BOP_DISP_SET_CURSOR: return len == sizeof(NVGPUBrokerDispCursorReq);
    case NVGPU_BOP_CHAN_SUBMIT:
    case NVGPU_BOP_CHAN_SUBMIT_ASYNC: {
        const NVGPUBrokerChanSubmitReq *req = (const void *)data;
        return len >= sizeof(*req) && len == sizeof(*req)
            + req->wait_count * sizeof(NVGPUVkSemOp)
            + req->exec_count * sizeof(NVGPUGpfifoEntry)
            + req->signal_count * sizeof(NVGPUVkSemOp);
    }
    /* Version 3 semaphore waits are local, never blocking a broker worker. */
    default: return false;
    }
}

static void *client_thread_main(void *arg) {
    ClientState *cs = (ClientState *)arg;
    cs->next_chan_id = 1;
    cs->ring_fd = -1;
    if (pthread_mutex_init(&cs->chan_mtx, NULL) == 0)
        cs->chan_mtx_init = true;
    if (pthread_mutex_init(&cs->res_mtx, NULL) == 0)
        cs->res_mtx_init = true;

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

        if (g_stop || !valid_payload(&hdr, payload) ||
            ((recv_fd >= 0) != (hdr.op == NVGPU_BOP_MEM_IMPORT)) ||
            (cs->va_slot < 0 && hdr.op != NVGPU_BOP_HELLO && hdr.op != NVGPU_BOP_PING)) {
            if (recv_fd >= 0) close(recv_fd);
            if (!g_stop) send_reply(cs->sock, hdr.op, -EPROTO, NULL, 0, -1);
            break;
        }

        /* Preserve strict FIFO ordering between lock-free shm submit ring and
         * subsequent control-plane RPCs (SYNC, DESTROY, FREE, UNBIND, PING, etc.).
         * Allocation & telemetry RPCs skip the drain for full pipelining (and
         * retry once after draining on OOM so queued ring frees take effect). */
        if (cs->submit_thread_started &&
            hdr.op != NVGPU_BOP_HELLO &&
            hdr.op != NVGPU_BOP_SUBMIT_RING_SETUP &&
            hdr.op != NVGPU_BOP_GET_VRAM_USED &&
            hdr.op != NVGPU_BOP_GET_TIMESTAMP &&
            hdr.op != NVGPU_BOP_GET_IRQ_COUNT &&
            hdr.op != NVGPU_BOP_SEM_ALLOC &&
            hdr.op != NVGPU_BOP_VA_ALLOC &&
            hdr.op != NVGPU_BOP_ALLOC_VRAM &&
            hdr.op != NVGPU_BOP_ALLOC_GART &&
            hdr.op != NVGPU_BOP_BAR1_ALLOC) {
            client_drain_submit_ring(cs);
        }

        switch (hdr.op) {
            case NVGPU_BOP_PING:
                send_reply(cs->sock, hdr.op, 0, NULL, 0, -1);
                break;

            case NVGPU_BOP_SUBMIT_RING_SETUP:
                client_setup_submit_ring(cs);
                break;

            case NVGPU_BOP_HELLO:
                client_hello(cs, hdr.payload_len ? (const void *)payload : NULL);
                break;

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
                if (rc != 0 && cs->submit_thread_started) {
                    client_drain_submit_ring(cs);
                    rc = nvgpu_vk_alloc_vram(g_ctx, req->size, req->align, &phys);
                }
                if (rc == 0) {
                    cs_res_lock(cs);
                    track_range_add(&cs->vrams, &cs->vram_cnt, &cs->vram_cap, phys, req->size);
                    cs_res_unlock(cs);
                    send_reply(cs->sock, hdr.op, 0, &phys, sizeof(phys), -1);
                } else {
                    send_reply(cs->sock, hdr.op, -ENOMEM, NULL, 0, -1);
                }
                break;
            }
            case NVGPU_BOP_FREE_VRAM: {
                NVGPUBrokerFreeReq *req = (NVGPUBrokerFreeReq *)payload;
                nvgpu_vk_free_vram(g_ctx, req->addr, req->size);
                cs_res_lock(cs);
                track_range_del(cs->vrams, &cs->vram_cnt, req->addr);
                cs_res_unlock(cs);
                send_reply(cs->sock, hdr.op, 0, NULL, 0, -1);
                break;
            }

            case NVGPU_BOP_ALLOC_GART: {
                NVGPUBrokerAllocReq *req = (NVGPUBrokerAllocReq *)payload;
                uint64_t iova = 0;
                void *cpu = NULL;
                int grc = nvgpu_vk_alloc_gart(g_ctx, req->size, req->align, &iova, &cpu);
                if (grc != 0 && cs->submit_thread_started) {
                    client_drain_submit_ring(cs);
                    grc = nvgpu_vk_alloc_gart(g_ctx, req->size, req->align, &iova, &cpu);
                }
                if (grc != 0) {
                    uint64_t tot = 0, max_sz = 0;
                    uint32_t c_lt1 = 0, c_1_8 = 0, c_8_32 = 0, c_gt32 = 0;
                    cs_res_lock(cs);
                    for (uint32_t i = 0; i < cs->gart_cnt; i++) {
                        uint64_t s = cs->garts[i].size;
                        tot += s;
                        if (s > max_sz) max_sz = s;
                        if (s < (1ULL << 20)) c_lt1++;
                        else if (s < (8ULL << 20)) c_1_8++;
                        else if (s <= (32ULL << 20)) c_8_32++;
                        else c_gt32++;
                    }
                    uint32_t live_cnt = cs->gart_cnt;
                    cs_res_unlock(cs);
                    fprintf(stderr, "[broker] Client #%u GART OOM req=%llu KB (live=%u, %.1f MB: <1M=%u 1-8M=%u 8-32M=%u >32M=%u max=%.1f MB)\n",
                            cs->client_id, (unsigned long long)(req->size >> 10),
                            live_cnt, (double)tot / (1024.0 * 1024.0),
                            c_lt1, c_1_8, c_8_32, c_gt32, (double)max_sz / (1024.0 * 1024.0));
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
                cs_res_lock(cs);
                track_range_add(&cs->garts, &cs->gart_cnt, &cs->gart_cap, iova, req->size);
                cs_res_unlock(cs);
                send_reply(cs->sock, hdr.op, 0, &resp, sizeof(resp), pass_fd);
                break;
            }
            case NVGPU_BOP_FREE_GART: {
                NVGPUBrokerFreeReq *req = (NVGPUBrokerFreeReq *)payload;
                nvgpu_vk_free_gart(g_ctx, req->addr, req->size);
                cs_res_lock(cs);
                track_range_del(cs->garts, &cs->gart_cnt, req->addr);
                cs_res_unlock(cs);
                send_reply(cs->sock, hdr.op, 0, NULL, 0, -1);
                break;
            }

            case NVGPU_BOP_VA_ALLOC: {
                NVGPUBrokerAllocReq *req = (NVGPUBrokerAllocReq *)payload;
                uint64_t va = 0;
                if (!req->size || req->size >= NVGPU_BROKER_VA_SIZE ||
                    req->fixed_va > NVGPU_BROKER_VA_SIZE - req->size ||
                    req->align >= NVGPU_BROKER_VA_SIZE) {
                    send_reply(cs->sock, hdr.op, -EINVAL, NULL, 0, -1);
                    break;
                }
                if (nvgpu_vk_broker_va_alloc(g_ctx, req->size, req->align, req->fixed_va, (req->flags & 1U) != 0, &va) == 0) {
                    cs_res_lock(cs);
                    uint32_t prev = cs->alloc_cnt;
                    track_range_add(&cs->allocs, &cs->alloc_cnt, &cs->alloc_cap, va, req->size);
                    bool added = (prev != cs->alloc_cnt);
                    cs_res_unlock(cs);
                    if (!added) {
                        nvgpu_vk_va_free(g_ctx, va, req->size);
                        send_reply(cs->sock, hdr.op, -ENOMEM, NULL, 0, -1);
                        break;
                    }
                    send_reply(cs->sock, hdr.op, 0, &va, sizeof(va), -1);
                } else {
                    send_reply(cs->sock, hdr.op, -ENOMEM, NULL, 0, -1);
                }
                break;
            }
            case NVGPU_BOP_VA_FREE: {
                NVGPUBrokerFreeReq *req = (NVGPUBrokerFreeReq *)payload;
                cs_res_lock(cs);
                uint32_t i = 0;
                while (i < cs->alloc_cnt && cs->allocs[i].addr != req->addr) ++i;
                bool ok = (i < cs->alloc_cnt && cs->allocs[i].size == req->size &&
                           va_prepare(cs, req->addr, req->size));
                cs_res_unlock(cs);
                if (!ok) {
                    send_reply(cs->sock, hdr.op, -EINVAL, NULL, 0, -1);
                    break;
                }
                nvgpu_vk_va_free(g_ctx, req->addr, req->size);
                cs_res_lock(cs);
                va_update(cs, req->addr, req->size, false);
                track_range_del(cs->allocs, &cs->alloc_cnt, req->addr);
                cs_res_unlock(cs);
                send_reply(cs->sock, hdr.op, 0, NULL, 0, -1);
                break;
            }
            case NVGPU_BOP_VA_BIND: {
                NVGPUBrokerVaBindReq *req = (NVGPUBrokerVaBindReq *)payload;
                cs_res_lock(cs);
                bool ok = va_prepare(cs, req->gpu_va, req->size);
                cs_res_unlock(cs);
                if (!ok) {
                    send_reply(cs->sock, hdr.op, -EINVAL, NULL, 0, -1);
                    break;
                }
                int rc = nvgpu_vk_va_bind_mode(g_ctx, req->gpu_va, req->phys_or_iova, req->size,
                                               req->is_gart != 0, req->gart_cached,
                                               req->pte_kind, req->invalidate_tlb != 0);
                if (rc == 0) {
                    cs_res_lock(cs);
                    va_update(cs, req->gpu_va, req->size, true);
                    cs_res_unlock(cs);
                }
                send_reply(cs->sock, hdr.op, rc == 0 ? 0 : -EIO, NULL, 0, -1);
                break;
            }
            case NVGPU_BOP_VA_UNBIND: {
                NVGPUBrokerFreeReq *req = (NVGPUBrokerFreeReq *)payload;
                cs_res_lock(cs);
                bool ok = va_prepare(cs, req->addr, req->size);
                cs_res_unlock(cs);
                if (!ok) {
                    send_reply(cs->sock, hdr.op, -EINVAL, NULL, 0, -1);
                    break;
                }
                int rc = nvgpu_vk_va_unbind(g_ctx, req->addr, req->size,
                                            (req->flags & 1U) != 0, (req->flags & 2U) != 0);
                if (rc == 0) {
                    cs_res_lock(cs);
                    va_update(cs, req->addr, req->size, (req->flags & 1U) != 0);
                    cs_res_unlock(cs);
                }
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
            case NVGPU_BOP_CHAN_CREATE: {
                uint32_t mask = *(uint32_t *)payload;
                NVGPUVkChannel *ch = NULL;
                if (nvgpu_vk_chan_create(g_ctx, mask, &ch) == 0 && ch) {
                    pthread_mutex_lock(&cs->chan_mtx);
                    uint32_t cid = cs->next_chan_id++;
                    if (cs->chan_cnt >= cs->chan_cap) {
                        uint32_t nc = cs->chan_cap ? cs->chan_cap * 2U : 16U;
                        TrackedChan *na = (TrackedChan *)realloc(cs->chans, (size_t)nc * sizeof(*na));
                        if (na) { cs->chans = na; cs->chan_cap = nc; }
                    }
                    bool added = false;
                    if (cs->chan_cnt < cs->chan_cap) {
                        if (g_profile.submits)
                            nvgpu_vk_profile_attach(ch, &g_profile, cs->client_id, cid);
                        cs->chans[cs->chan_cnt++] = (TrackedChan){ .id = cid, .ptr = ch };
                        added = true;
                    }
                    pthread_mutex_unlock(&cs->chan_mtx);
                    if (!added) {
                        nvgpu_vk_chan_destroy(g_ctx, ch);
                        send_reply(cs->sock, hdr.op, -ENOMEM, NULL, 0, -1);
                        break;
                    }
                    send_reply(cs->sock, hdr.op, 0, &cid, sizeof(cid), -1);
                } else {
                    send_reply(cs->sock, hdr.op, -ENOMEM, NULL, 0, -1);
                }
                break;
            }
            case NVGPU_BOP_CHAN_DESTROY: {
                uint32_t cid = *(uint32_t *)payload;
                client_drain_chan_deferred(cs, cid, 5000U);
                NVGPUVkChannel *ch_to_destroy = NULL;
                pthread_mutex_lock(&cs->chan_mtx);
                for (uint32_t i = 0; i < cs->chan_cnt; i++) {
                    if (cs->chans[i].id == cid) {
                        chan_free_deferred(cs, &cs->chans[i]);
                        ch_to_destroy = cs->chans[i].ptr;
                        cs->chans[i] = cs->chans[--cs->chan_cnt];
                        break;
                    }
                }
                pthread_mutex_unlock(&cs->chan_mtx);
                if (ch_to_destroy)
                    nvgpu_vk_chan_destroy(g_ctx, ch_to_destroy);
                send_reply(cs->sock, hdr.op, 0, NULL, 0, -1);
                break;
            }
            case NVGPU_BOP_CHAN_SUBMIT:
            case NVGPU_BOP_CHAN_SUBMIT_ASYNC: {
                bool send_ack = (hdr.op == NVGPU_BOP_CHAN_SUBMIT);
                NVGPUBrokerChanSubmitReq *req = (NVGPUBrokerChanSubmitReq *)payload;
                uint16_t cur_err = __atomic_load_n(&cs->submit_errno, __ATOMIC_ACQUIRE);
                if (cur_err) {
                    if (send_ack) send_reply(cs->sock, hdr.op, -(int32_t)cur_err, NULL, 0, -1);
                    break;
                }
                const uint8_t *p = payload + sizeof(*req);
                const NVGPUVkSemOp *waits = req->wait_count ? (const NVGPUVkSemOp *)p : NULL;
                p += req->wait_count * sizeof(NVGPUVkSemOp);
                const NVGPUGpfifoEntry *execs = req->exec_count ? (const NVGPUGpfifoEntry *)p : NULL;
                p += req->exec_count * sizeof(NVGPUGpfifoEntry);
                const NVGPUVkSemOp *signals = req->signal_count ? (const NVGPUVkSemOp *)p : NULL;
                client_drain_chan_deferred(cs, req->chan_id, 5000U);
                pthread_mutex_lock(&cs->chan_mtx);
                NVGPUVkChannel *ch = client_find_chan(cs, req->chan_id);
                int rc = (!ch || nvgpu_vk_chan_submit(g_ctx, ch, waits, req->wait_count,
                                                      execs, req->exec_count, signals, req->signal_count)) ? -1 : 0;
                pthread_mutex_unlock(&cs->chan_mtx);
                if (rc != 0) {
                    uint16_t err = ch ? EIO : EINVAL;
                    __atomic_store_n(&cs->submit_errno, err, __ATOMIC_RELEASE);
                    __atomic_store_n(submit_status(cs->va_slot), err, __ATOMIC_RELEASE);
                    fprintf(stderr, "[broker] Client #%u channel %u submit failed (%u), lease lost\n",
                            cs->client_id, req->chan_id, err);
                }
                if (send_ack) send_reply(cs->sock, hdr.op, -(int32_t)__atomic_load_n(&cs->submit_errno, __ATOMIC_ACQUIRE), NULL, 0, -1);
                break;
            }
            case NVGPU_BOP_BAR1_ALLOC: {
                static uint32_t s_bar1_log_cnt = 0;
                NVGPUBrokerAllocReq *req = (NVGPUBrokerAllocReq *)payload;
                NVGPUBrokerBar1AllocResp resp;
                memset(&resp, 0, sizeof(resp));
                uint64_t pa = 0, boff = 0;
                int brc = nvgpu_vk_alloc_bar1_ex(g_ctx, req->size, req->align, &pa, &boff, NULL);
                if (brc != 0 && cs->submit_thread_started) {
                    client_drain_submit_ring(cs);
                    brc = nvgpu_vk_alloc_bar1_ex(g_ctx, req->size, req->align, &pa, &boff, NULL);
                }
                if (brc != 0) {
                    send_reply(cs->sock, hdr.op, -ENOMEM, NULL, 0, -1);
                } else {
                    cs_res_lock(cs);
                    track_range_add(&cs->bar1s, &cs->bar1_cnt, &cs->bar1_cap, pa, req->size);
                    cs_res_unlock(cs);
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
                cs_res_lock(cs);
                track_range_del(cs->bar1s, &cs->bar1_cnt, req->addr);
                cs_res_unlock(cs);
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
            case NVGPU_BOP_DISP_MODESET: {
                NVGPUBrokerDispModesetReq *req = (NVGPUBrokerDispModesetReq *)payload;
                int rc = nvgpu_vk_disp_modeset(g_ctx, req->display_id, req->mode_index);
                send_reply(cs->sock, hdr.op, rc == 0 ? 0 : rc, NULL, 0, -1);
                break;
            }
            case NVGPU_BOP_DISP_FLIP: {
                NVGPUBrokerDispFlipReq *req = (NVGPUBrokerDispFlipReq *)payload;
                NVGPUBrokerDispFlipResp resp = { .flip_seq = 0ULL };
                int rc = nvgpu_vk_disp_flip(g_ctx, &req->flip, req->wait_sem_id,
                                            req->wait_sem_val, &resp.flip_seq);
                send_reply(cs->sock, hdr.op, rc == 0 ? 0 : rc,
                           &resp, sizeof(resp), -1);
                break;
            }
            case NVGPU_BOP_DISP_WAIT_FLIP: {
                NVGPUBrokerDispWaitFlipReq *req = (NVGPUBrokerDispWaitFlipReq *)payload;
                int rc = nvgpu_vk_disp_wait_flip(g_ctx, req->display_id,
                                                 req->flip_seq, req->timeout_ns);
                send_reply(cs->sock, hdr.op, rc == 0 ? 0 : rc, NULL, 0, -1);
                break;
            }
            case NVGPU_BOP_DISP_SET_CURSOR: {
                NVGPUBrokerDispCursorReq *req = (NVGPUBrokerDispCursorReq *)payload;
                int rc = nvgpu_vk_disp_set_cursor(g_ctx, &req->cursor);
                send_reply(cs->sock, hdr.op, rc == 0 ? 0 : rc, NULL, 0, -1);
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
                uint32_t timeout = req->timeout_ms > 10000U ? 10000U : req->timeout_ms;
                client_drain_chan_deferred(cs, req->chan_id, timeout);
                pthread_mutex_lock(&cs->chan_mtx);
                NVGPUVkChannel *ch = client_find_chan(cs, req->chan_id);
                pthread_mutex_unlock(&cs->chan_mtx);
                uint16_t cur_err = __atomic_load_n(&cs->submit_errno, __ATOMIC_ACQUIRE);
                int rc = cur_err ? -(int)cur_err : !ch ? -EINVAL : 0;
                if (!rc && nvgpu_vk_chan_sync(g_ctx, ch, timeout) != 0) {
                    if (timeout >= 100U) {
                        fprintf(stderr, "[broker] Client #%u channel %u sync failed (timeout %u ms)\n",
                                cs->client_id, req->chan_id, timeout);
                    }
                    rc = -ETIMEDOUT;
                }
                /* After a failed full drain, route frees through ordered
                 * disconnect cleanup. The client may immediately unwind a
                 * failed allocation still referenced by the copy engine. */
                if (rc == -ETIMEDOUT && timeout == 10000U) {
                    __atomic_store_n(submit_status(cs->va_slot), EIO, __ATOMIC_RELEASE);
                    send_reply(cs->sock, hdr.op, rc, NULL, 0, -1);
                    shutdown(cs->sock, SHUT_RDWR);
                } else {
                    send_reply(cs->sock, hdr.op, rc, NULL, 0, -1);
                }
                break;
            }

            case NVGPU_BOP_MEM_EXPORT: {
                NVGPUBrokerMemExportReq *req = (NVGPUBrokerMemExportReq *)payload;
                int tfd = -1;
                if (nvgpu_vk_mem_export_fd(g_ctx, req->phys_or_iova, req->size,
                                           req->is_gart != 0, &tfd) != 0) {
                    send_reply(cs->sock, hdr.op, -EINVAL, NULL, 0, -1);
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
                ssize_t nr = pread(recv_fd, &tok, sizeof(tok), 0);
                /* Keep the token description alive until the import holds
                 * its own reference. The sender may already have exited. */
                if (nr != (ssize_t)sizeof(tok) || tok.magic != NVGPU_EXT_MEM_MAGIC ||
                    tok.owner_pid != (uint32_t)getpid()) {
                    send_reply(cs->sock, hdr.op, -EINVAL, NULL, 0, -1);
                    break;
                }
                NVGPUBrokerMemImportResp resp;
                memset(&resp, 0, sizeof(resp));
                bool is_gart = false;
                int slab_fd = -1;
                if (nvgpu_vk_broker_import_mem(g_ctx, recv_fd, tok.export_id, &resp.phys_or_iova, &resp.size,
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
                if (!track_u64_add(&cs->ext_imports, &cs->ext_cnt, &cs->ext_cap, tok.export_id)) {
                    nvgpu_vk_broker_release_export(g_ctx, tok.export_id);
                    send_reply(cs->sock, hdr.op, -ENOMEM, NULL, 0, -1);
                    break;
                }
                send_reply(cs->sock, hdr.op, 0, &resp, sizeof(resp), pass_fd);
                break;
            }
            case NVGPU_BOP_MEM_RELEASE_EXT: {
                uint64_t eid = *(uint64_t *)payload;
                if (!track_u64_del(cs->ext_imports, &cs->ext_cnt, eid)) {
                    send_reply(cs->sock, hdr.op, -EINVAL, NULL, 0, -1);
                    break;
                }
                nvgpu_vk_broker_release_export(g_ctx, eid);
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

static int serve_clients(void) {
    uint32_t next_client_id = 1;
    int result = 0;
    uint64_t next_check = 0, next_sample = 0, next_diag = 0;
    const char *diag_env = getenv("NVGPU_DIAG_METRO");
    const bool diag_enabled = (diag_env && diag_env[0] == '1');
    while (!g_stop) {
        /* Keep the health check on a deadline so neither heavy connection
         * traffic nor an idle listener can starve or hammer PCI config reads. */
        uint64_t now = clock_gettime_nsec_np(CLOCK_MONOTONIC);
        if (now >= next_check) {
            if (nvgpu_vk_device_lost(g_ctx)) {
                if (g_sem_cpu && g_sem_size >= NVGPU_VK_SHARED_DEVICE_LOST_OFFSET + sizeof(uint32_t)) {
                    nvgpu_vk_shared_device_lost_store(g_sem_cpu, g_sem_size, 1U);
                    uint32_t *epoch = (uint32_t *)(void *)(g_sem_cpu + NVGPU_VK_IRQ_EPOCH_OFFSET);
                    __atomic_add_fetch(epoch, 1U, __ATOMIC_RELEASE);
                    os_sync_wake_by_address_all(epoch, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_SHARED);
                }
                fprintf(stderr, "[broker] GPU lost, stopping all client sessions\n");
                return 1;
            }
            nvgpu_vk_broker_reap_exports(g_ctx);
            next_check = now + 250000000ULL;
        }
        uint64_t deadline = next_check;
        if (diag_enabled) {
            if (now >= next_diag && !g_stop) {
                nvgpu_vk_diag_log_line(g_ctx);
                next_diag = now + 1000000000ULL;
            }
            if (next_diag < deadline) deadline = next_diag;
        }
        if (g_profile_file) {
            if (now >= next_sample && !g_stop) {
                profile_sample(g_ctx);
                next_sample = now + PROFILE_INTERVAL_NS;
            }
            if (next_sample < deadline) deadline = next_sample;
            now = clock_gettime_nsec_np(CLOCK_MONOTONIC);
            if (now >= deadline) continue;
        }
        int wait_ms = (int)((deadline - now + 999999ULL) / 1000000ULL);
        struct pollfd listener = { .fd = g_listen_fd, .events = POLLIN };
        int ready = poll(&listener, 1, wait_ms);
        if (!ready || (ready < 0 && errno == EINTR)) continue;
        if (g_stop) break;
        if (ready < 0 || !(listener.revents & POLLIN)) {
            result = 1;
            break;
        }
        int cfd = accept(g_listen_fd, NULL, NULL);
        if (cfd < 0) {
            if (errno == EINTR || errno == EAGAIN || errno == ECONNABORTED) continue;
            perror("[broker] accept");
            result = 1;
            break;
        }
        if (fcntl(cfd, F_SETFL, 0) < 0) { close(cfd); continue; }
        int one = 1;
        setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));

        ClientState *cs = (ClientState *)calloc(1, sizeof(*cs));
        if (!cs) { close(cfd); continue; }
        cs->sock      = cfd;
        cs->client_id = next_client_id++;
        cs->va_slot   = -1;
        if (!active_client_register(cfd)) { close(cfd); free(cs); continue; }
        pthread_t th;
        if (pthread_create(&th, NULL, client_thread_main, cs) == 0) {
            pthread_detach(th);
        } else {
            active_client_unregister(cfd);
            free(cs);
        }
    }
    return result;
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

    struct sockaddr_un addr = { .sun_family = AF_UNIX };
    if (strlcpy(addr.sun_path, sock_path, sizeof(addr.sun_path)) >= sizeof(addr.sun_path)) {
        fprintf(stderr, "[broker] Socket path is too long\n");
        return 1;
    }
    /* Serialize hardware ownership across daemon launches, including custom
     * socket names. The advisory lock is released automatically at exit. */
    char lock_path[128];
    snprintf(lock_path, sizeof(lock_path), "/tmp/nvgpu_broker_%u.lock", (unsigned)getuid());
    int owner = open(lock_path, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (owner < 0 || flock(owner, LOCK_EX | LOCK_NB)) {
        perror("[broker] Cannot acquire hardware ownership");
        return 1;
    }
    setenv("NVGPU_BROKER_INTERNAL", "1", 1);
    if (profile_open()) {
        perror("[broker] Cannot create private profile");
        return 1;
    }
    signal(SIGPIPE, SIG_IGN);
    /* The compute library installs its emergency handler during boot. Defer
     * normal stop signals until the broker handler has been restored. */
    sigset_t stops;
    sigemptyset(&stops);
    sigaddset(&stops, SIGINT);
    sigaddset(&stops, SIGTERM);
    if (pthread_sigmask(SIG_BLOCK, &stops, NULL)) return 1;

    printf("[broker] Booting RTX 5070 GSP-RM GPU broker daemon...\n");
    if (nvgpu_vk_open(fw_dir, &g_ctx) != 0) {
        fprintf(stderr, "[broker] FATAL: nvgpu_vk_open() failed!\n");
        return 1;
    }

    /* Install graceful shutdown handlers AFTER nvgpu_vk_open() so SIGTERM/SIGINT
     * perform clean GSP_SUSPEND with a fresh firmware acknowledgement instead of emergency FLR quiesce. */
    struct sigaction sa;
    memset(&sa, 0, sizeof(sa));
    sa.sa_handler = on_sig;
    sigemptyset(&sa.sa_mask);
    sigaction(SIGINT,  &sa, NULL);
    sigaction(SIGTERM, &sa, NULL);

    pthread_sigmask(SIG_UNBLOCK, &stops, NULL);

    int result = 1;
    bool bound = false;
    if (nvgpu_vk_broker_get_sem_pool(g_ctx, &g_sem_fd, &g_sem_size, &g_sem_gpu_va) ||
        g_sem_fd < 0 || g_sem_size != 1048576ULL) {
        fprintf(stderr, "[broker] Shared semaphore pool unavailable\n");
        goto cleanup;
    }
    nvgpu_vk_set_broker_mode(g_ctx, true);
    g_sem_cpu = mmap(NULL, g_sem_size, PROT_READ | PROT_WRITE, MAP_SHARED, g_sem_fd, 0);
    if (g_sem_cpu == MAP_FAILED) {
        perror("[broker] Map shared semaphore pool");
        goto cleanup;
    }
    if (g_stop) goto cleanup;
    g_listen_fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (g_listen_fd < 0 || fcntl(g_listen_fd, F_SETFL, O_NONBLOCK) < 0) {
        perror("[broker] socket");
        goto cleanup;
    }
    struct stat sb;
    if (lstat(sock_path, &sb) == 0) {
        if (!S_ISSOCK(sb.st_mode) || sb.st_uid != getuid() || unlink(sock_path)) {
            fprintf(stderr, "[broker] Refusing to replace existing path %s\n", sock_path);
            goto cleanup;
        }
    }
    umask(0077);
    if (bind(g_listen_fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        perror("[broker] bind");
        goto cleanup;
    }
    bound = true;
    if (chmod(sock_path, 0600) || listen(g_listen_fd, 32)) {
        perror("[broker] listen");
        goto cleanup;
    }

    printf("[broker] READY on %s (pid=%d) — multi-process zero-copy Vulkan sharing ACTIVE!\n",
           sock_path, (int)getpid());

    result = serve_clients();

cleanup:
    g_stop = 1;
    if (g_listen_fd >= 0) close(g_listen_fd);
    drain_clients();
    if (g_sem_cpu && g_sem_cpu != MAP_FAILED) munmap(g_sem_cpu, g_sem_size);
    printf("[broker] All client workers drained — performing DART-safe GSP halt...\n");
    if (nvgpu_vk_close_checked(g_ctx) != 0) {
        fprintf(stderr, "[broker] Firmware halt or bus shutdown required recovery\n");
        result = 1;
    }
    /* Leave the closed socket in place during teardown. A concurrent loader
     * must see ECONNREFUSED, not ENOENT (standalone hardware fallback). */
    if (bound) unlink(sock_path);
    if (profile_close(!result))
        fprintf(stderr, "[broker] Failed to write complete profile\n");
    close(owner);
    if (!result) printf("[broker] Exited cleanly.\n");
    return result;
}
