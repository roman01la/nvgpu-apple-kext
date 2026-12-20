/*
 * nvgpu_vk_remote.c
 *
 * Zero-copy multi-process GPU broker client for libnvgpu_compute.dylib.
 * Connects to nvgpu-brokerd over AF_UNIX, maps the shared 1 MB semaphore pool
 * and 16 MB DART-pinned GART slabs via SCM_RIGHTS + mmap(MAP_SHARED), and
 * proxies control-plane RPCs with per-process refcounting.
 */

#include "nvgpu_vk_remote.h"
#include "nvgpu_broker_proto.h"

#include <errno.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define REMOTE_MAX_SLABS 64U
#define REMOTE_MAX_SEMS  65536U
#define REMOTE_SEM_STRIDE 16U

typedef struct RemoteSlabMap {
    bool     mapped;
    int      fd;
    uint8_t *cpu;
    uint64_t size;
} RemoteSlabMap;

struct NVGPUVkRemoteCtx {
    uint64_t          magic;
    int               sock;
    pthread_mutex_t   rpc_lock;
    NVGPUVkDeviceInfo info;

    /* Zero-copy mmap'd 1 MB 64-bit hardware timeline semaphore pool */
    int               sem_fd;
    uint8_t          *sem_cpu;
    uint64_t          sem_size;
    uint64_t          sem_gpu_va;

    /* Zero-copy mmap'd 16 MB DART-pinned GART slabs (received lazily via SCM_RIGHTS) */
    pthread_mutex_t   slab_lock;
    RemoteSlabMap     slabs[REMOTE_MAX_SLABS];
};

static pthread_mutex_t   g_rem_singleton_lock = PTHREAD_MUTEX_INITIALIZER;
static NVGPUVkRemoteCtx *g_rem_singleton      = NULL;
static uint32_t          g_rem_refs           = 0;

static inline uint64_t rem_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static const char *broker_sock_path(void) {
    const char *p = getenv("NVGPU_BROKER_SOCK");
    return (p && p[0]) ? p : NVGPU_BROKER_DEFAULT_SOCK;
}

bool nvgpu_vk_is_remote_ptr(const void *ctx) {
    if (!ctx) return false;
    return *(const uint64_t *)ctx == NVGPU_VK_REMOTE_MAGIC;
}

static int connect_broker_sock(void) {
    if (getenv("NVGPU_NO_BROKER") != NULL) return -1;
    const char *path = broker_sock_path();
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0) return -1;

    /* Avoid SIGPIPE if broker exits */
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    snprintf(addr.sun_path, sizeof(addr.sun_path), "%s", path);
    if (connect(s, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        close(s);
        return -1;
    }
    return s;
}

static int remote_rpc(NVGPUVkRemoteCtx *r, uint32_t op,
                      const void *req, uint32_t req_len, int send_fd,
                      void *resp, uint32_t max_resp_len, uint32_t *out_resp_len,
                      int *out_recv_fd) {
    if (out_resp_len) *out_resp_len = 0;
    if (out_recv_fd)  *out_recv_fd  = -1;

    pthread_mutex_lock(&r->rpc_lock);
    NVGPUBrokerHdr sh = {
        .magic       = NVGPU_BROKER_MAGIC,
        .op          = op,
        .payload_len = req_len,
        .status      = 0,
    };
    if (broker_send_msg(r->sock, &sh, req, send_fd) != 0) {
        pthread_mutex_unlock(&r->rpc_lock);
        return -EIO;
    }

    NVGPUBrokerHdr rh;
    int rfd = -1;
    if (broker_recv_hdr(r->sock, &rh, &rfd) != 0) {
        pthread_mutex_unlock(&r->rpc_lock);
        return -EIO;
    }
    if (rh.payload_len > 0) {
        if (resp && rh.payload_len <= max_resp_len) {
            if (broker_read_all(r->sock, resp, rh.payload_len) != 0) {
                if (rfd >= 0) close(rfd);
                pthread_mutex_unlock(&r->rpc_lock);
                return -EIO;
            }
        } else {
            uint8_t sink[256];
            uint32_t rem = rh.payload_len;
            while (rem > 0) {
                uint32_t chunk = rem > sizeof(sink) ? (uint32_t)sizeof(sink) : rem;
                if (broker_read_all(r->sock, sink, chunk) != 0) {
                    if (rfd >= 0) close(rfd);
                    pthread_mutex_unlock(&r->rpc_lock);
                    return -EIO;
                }
                rem -= chunk;
            }
        }
    }
    pthread_mutex_unlock(&r->rpc_lock);

    if (out_resp_len) *out_resp_len = rh.payload_len;
    if (out_recv_fd) *out_recv_fd = rfd;
    else if (rfd >= 0) close(rfd);
    return rh.status;
}

static void *remote_map_slab(NVGPUVkRemoteCtx *r, uint32_t slab_id, uint64_t slab_size,
                             uint64_t slab_off, int recv_fd) {
    if (slab_id >= REMOTE_MAX_SLABS) {
        if (recv_fd >= 0) close(recv_fd);
        return NULL;
    }
    pthread_mutex_lock(&r->slab_lock);
    if (!r->slabs[slab_id].mapped) {
        if (recv_fd < 0) {
            pthread_mutex_unlock(&r->slab_lock);
            return NULL;
        }
        void *p = mmap(NULL, (size_t)slab_size, PROT_READ | PROT_WRITE, MAP_SHARED, recv_fd, 0);
        if (p == MAP_FAILED) {
            close(recv_fd);
            pthread_mutex_unlock(&r->slab_lock);
            return NULL;
        }
        r->slabs[slab_id].mapped = true;
        r->slabs[slab_id].fd     = recv_fd;
        r->slabs[slab_id].cpu    = (uint8_t *)p;
        r->slabs[slab_id].size   = slab_size;
    } else if (recv_fd >= 0) {
        close(recv_fd);
    }
    void *ptr = r->slabs[slab_id].cpu + slab_off;
    pthread_mutex_unlock(&r->slab_lock);
    return ptr;
}

static void remote_destroy_now(NVGPUVkRemoteCtx *r) {
    if (!r) return;
    for (uint32_t i = 0; i < REMOTE_MAX_SLABS; i++) {
        if (r->slabs[i].mapped) {
            munmap(r->slabs[i].cpu, (size_t)r->slabs[i].size);
            close(r->slabs[i].fd);
            r->slabs[i].mapped = false;
        }
    }
    if (r->sem_cpu && r->sem_size) munmap(r->sem_cpu, (size_t)r->sem_size);
    if (r->sem_fd >= 0) close(r->sem_fd);
    if (r->sock >= 0) close(r->sock);
    pthread_mutex_destroy(&r->slab_lock);
    pthread_mutex_destroy(&r->rpc_lock);
    free(r);
}

int nvgpu_vk_remote_probe(NVGPUVkDeviceInfo *out_info) {
    pthread_mutex_lock(&g_rem_singleton_lock);
    if (g_rem_singleton) {
        if (out_info) *out_info = g_rem_singleton->info;
        pthread_mutex_unlock(&g_rem_singleton_lock);
        return 0;
    }
    pthread_mutex_unlock(&g_rem_singleton_lock);

    int s = connect_broker_sock();
    if (s < 0) return -1;

    NVGPUBrokerHdr sh = { .magic = NVGPU_BROKER_MAGIC, .op = NVGPU_BOP_HELLO, .payload_len = 0, .status = 0 };
    NVGPUBrokerHdr rh;
    NVGPUBrokerHelloResp hr;
    int rfd = -1;
    int ok = -1;
    if (broker_send_msg(s, &sh, NULL, -1) == 0 &&
        broker_recv_hdr(s, &rh, &rfd) == 0 &&
        rh.status == 0 && rh.payload_len == sizeof(hr) &&
        broker_read_all(s, &hr, sizeof(hr)) == 0) {
        if (out_info) *out_info = hr.info;
        ok = 0;
    }
    if (rfd >= 0) close(rfd);
    close(s);
    return ok;
}

int nvgpu_vk_remote_open(NVGPUContext **out_ctx) {
    if (!out_ctx) return -1;
    *out_ctx = NULL;

    pthread_mutex_lock(&g_rem_singleton_lock);
    if (g_rem_singleton) {
        g_rem_refs++;
        *out_ctx = (NVGPUContext *)g_rem_singleton;
        pthread_mutex_unlock(&g_rem_singleton_lock);
        return 0;
    }

    int s = connect_broker_sock();
    if (s < 0) {
        pthread_mutex_unlock(&g_rem_singleton_lock);
        return -1;
    }

    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)calloc(1, sizeof(*r));
    if (!r) {
        close(s);
        pthread_mutex_unlock(&g_rem_singleton_lock);
        return -1;
    }
    r->magic  = NVGPU_VK_REMOTE_MAGIC;
    r->sock   = s;
    r->sem_fd = -1;
    pthread_mutex_init(&r->rpc_lock, NULL);
    pthread_mutex_init(&r->slab_lock, NULL);

    NVGPUBrokerHelloResp hr;
    uint32_t rlen = 0;
    int sem_fd = -1;
    if (remote_rpc(r, NVGPU_BOP_HELLO, NULL, 0, -1, &hr, sizeof(hr), &rlen, &sem_fd) != 0 ||
        rlen != sizeof(hr) || sem_fd < 0) {
        if (sem_fd >= 0) close(sem_fd);
        remote_destroy_now(r);
        pthread_mutex_unlock(&g_rem_singleton_lock);
        return -1;
    }

    void *sem_map = mmap(NULL, (size_t)hr.sem_pool_size, PROT_READ | PROT_WRITE, MAP_SHARED, sem_fd, 0);
    if (sem_map == MAP_FAILED) {
        close(sem_fd);
        remote_destroy_now(r);
        pthread_mutex_unlock(&g_rem_singleton_lock);
        return -1;
    }
    r->info       = hr.info;
    r->sem_fd     = sem_fd;
    r->sem_cpu    = (uint8_t *)sem_map;
    r->sem_size   = hr.sem_pool_size;
    r->sem_gpu_va = hr.sem_pool_gpu_va;

    g_rem_singleton = r;
    g_rem_refs      = 1;
    pthread_mutex_unlock(&g_rem_singleton_lock);

    printf("[vk-broker-client] Connected to %s (zero-copy shm sem_pool=%llu KB, pid=%d)\n",
           broker_sock_path(), (unsigned long long)(r->sem_size >> 10), (int)getpid());
    *out_ctx = (NVGPUContext *)r;
    return 0;
}

void nvgpu_vk_remote_close(NVGPUContext *ctx) {
    if (!nvgpu_vk_is_remote_ptr(ctx)) return;
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    bool destroy = false;
    pthread_mutex_lock(&g_rem_singleton_lock);
    if (r == g_rem_singleton) {
        if (g_rem_refs > 0) g_rem_refs--;
        if (g_rem_refs == 0) {
            g_rem_singleton = NULL;
            destroy = true;
        }
    } else {
        destroy = true;
    }
    pthread_mutex_unlock(&g_rem_singleton_lock);
    if (destroy) remote_destroy_now(r);
}

int nvgpu_vk_remote_get_info(NVGPUContext *ctx, NVGPUVkDeviceInfo *out_info) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r || !out_info) return -1;
    *out_info = r->info;
    return 0;
}

uint64_t nvgpu_vk_remote_get_vram_used(NVGPUContext *ctx) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    uint64_t v = 0;
    if (remote_rpc(r, NVGPU_BOP_GET_VRAM_USED, NULL, 0, -1, &v, sizeof(v), NULL, NULL) != 0)
        return 0;
    return v;
}

uint64_t nvgpu_vk_remote_get_vram_used_active(void) {
    pthread_mutex_lock(&g_rem_singleton_lock);
    NVGPUVkRemoteCtx *r = g_rem_singleton;
    pthread_mutex_unlock(&g_rem_singleton_lock);
    return r ? nvgpu_vk_remote_get_vram_used((NVGPUContext *)r) : 0ULL;
}

uint64_t nvgpu_vk_remote_get_gpu_timestamp(NVGPUContext *ctx) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    uint64_t v = 0;
    if (remote_rpc(r, NVGPU_BOP_GET_TIMESTAMP, NULL, 0, -1, &v, sizeof(v), NULL, NULL) != 0)
        return 0;
    return v;
}

uint64_t nvgpu_vk_remote_get_irq_count(NVGPUContext *ctx) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    uint64_t v = 0;
    if (remote_rpc(r, NVGPU_BOP_GET_IRQ_COUNT, NULL, 0, -1, &v, sizeof(v), NULL, NULL) != 0)
        return 0;
    return v;
}

int nvgpu_vk_remote_alloc_vram(NVGPUContext *ctx, uint64_t size, uint64_t align, uint64_t *out_phys) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    NVGPUBrokerAllocReq req = { .size = size, .align = align };
    uint64_t phys = 0;
    if (remote_rpc(r, NVGPU_BOP_ALLOC_VRAM, &req, sizeof(req), -1, &phys, sizeof(phys), NULL, NULL) != 0)
        return -1;
    if (out_phys) *out_phys = phys;
    return 0;
}

void nvgpu_vk_remote_free_vram(NVGPUContext *ctx, uint64_t phys, uint64_t size) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    NVGPUBrokerFreeReq req = { .addr = phys, .size = size };
    remote_rpc(r, NVGPU_BOP_FREE_VRAM, &req, sizeof(req), -1, NULL, 0, NULL, NULL);
}

int nvgpu_vk_remote_alloc_gart(NVGPUContext *ctx, uint64_t size, uint64_t align,
                               uint64_t *out_iova, void **out_cpu_ptr) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    NVGPUBrokerAllocReq req = { .size = size, .align = align };
    NVGPUBrokerAllocGartResp resp;
    int rfd = -1;
    if (remote_rpc(r, NVGPU_BOP_ALLOC_GART, &req, sizeof(req), -1, &resp, sizeof(resp), NULL, &rfd) != 0) {
        if (rfd >= 0) close(rfd);
        return -1;
    }
    void *cpu = remote_map_slab(r, resp.slab_id, resp.slab_size, resp.slab_off, rfd);
    if (!cpu) {
        nvgpu_vk_remote_free_gart(ctx, resp.iova, size);
        return -1;
    }
    if (out_iova) *out_iova = resp.iova;
    if (out_cpu_ptr) *out_cpu_ptr = cpu;
    return 0;
}

void nvgpu_vk_remote_free_gart(NVGPUContext *ctx, uint64_t iova, uint64_t size) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    NVGPUBrokerFreeReq req = { .addr = iova, .size = size };
    remote_rpc(r, NVGPU_BOP_FREE_GART, &req, sizeof(req), -1, NULL, 0, NULL, NULL);
}

int nvgpu_vk_remote_va_alloc(NVGPUContext *ctx, uint64_t size, uint64_t align,
                             uint64_t fixed_va, bool sparse, uint64_t *out_va) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    NVGPUBrokerAllocReq req = { .size = size, .align = align, .fixed_va = fixed_va, .flags = sparse ? 1U : 0U };
    uint64_t va = 0;
    if (remote_rpc(r, NVGPU_BOP_VA_ALLOC, &req, sizeof(req), -1, &va, sizeof(va), NULL, NULL) != 0)
        return -1;
    if (out_va) *out_va = va;
    return 0;
}

void nvgpu_vk_remote_va_free(NVGPUContext *ctx, uint64_t gpu_va, uint64_t size) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    NVGPUBrokerFreeReq req = { .addr = gpu_va, .size = size };
    remote_rpc(r, NVGPU_BOP_VA_FREE, &req, sizeof(req), -1, NULL, 0, NULL, NULL);
}

int nvgpu_vk_remote_va_bind(NVGPUContext *ctx, uint64_t gpu_va, uint64_t phys_or_iova,
                            uint64_t size, bool is_gart, uint8_t pte_kind, bool invalidate_tlb) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    NVGPUBrokerVaBindReq req = {
        .gpu_va         = gpu_va,
        .phys_or_iova   = phys_or_iova,
        .size           = size,
        .is_gart        = is_gart ? 1U : 0U,
        .pte_kind       = pte_kind,
        .invalidate_tlb = invalidate_tlb ? 1U : 0U,
    };
    return remote_rpc(r, NVGPU_BOP_VA_BIND, &req, sizeof(req), -1, NULL, 0, NULL, NULL) == 0 ? 0 : -1;
}

int nvgpu_vk_remote_va_unbind(NVGPUContext *ctx, uint64_t gpu_va, uint64_t size,
                              bool sparse, bool invalidate_tlb) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    NVGPUBrokerFreeReq req = {
        .addr  = gpu_va,
        .size  = size,
        .flags = (sparse ? 1U : 0U) | (invalidate_tlb ? 2U : 0U),
    };
    return remote_rpc(r, NVGPU_BOP_VA_UNBIND, &req, sizeof(req), -1, NULL, 0, NULL, NULL) == 0 ? 0 : -1;
}

int nvgpu_vk_remote_tlb_invalidate(NVGPUContext *ctx) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    return remote_rpc(r, NVGPU_BOP_TLB_INV, NULL, 0, -1, NULL, 0, NULL, NULL) == 0 ? 0 : -1;
}

int nvgpu_vk_remote_sem_alloc(NVGPUContext *ctx, uint64_t initial_val, NVGPUVkSem *out_sem) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    NVGPUBrokerSemAllocResp resp;
    if (remote_rpc(r, NVGPU_BOP_SEM_ALLOC, &initial_val, sizeof(initial_val), -1,
                   &resp, sizeof(resp), NULL, NULL) != 0)
        return -1;
    if (out_sem) {
        out_sem->id      = resp.id;
        out_sem->gpu_va  = resp.gpu_va;
        out_sem->cpu_ptr = (volatile uint64_t *)(r->sem_cpu + (size_t)resp.id * REMOTE_SEM_STRIDE);
    }
    return 0;
}

void nvgpu_vk_remote_sem_free(NVGPUContext *ctx, uint32_t sem_id) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    remote_rpc(r, NVGPU_BOP_SEM_FREE, &sem_id, sizeof(sem_id), -1, NULL, 0, NULL, NULL);
}

uint64_t nvgpu_vk_remote_sem_get(NVGPUContext *ctx, uint32_t sem_id) {
    /* ZERO-SYSCALL atomic read straight from the shared hardware semaphore pool! */
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r || !r->sem_cpu || sem_id >= REMOTE_MAX_SEMS) return 0ULL;
    volatile uint64_t *p = (volatile uint64_t *)(r->sem_cpu + (size_t)sem_id * REMOTE_SEM_STRIDE);
    return __atomic_load_n((uint64_t *)p, __ATOMIC_ACQUIRE);
}

void nvgpu_vk_remote_sem_signal_cpu(NVGPUContext *ctx, uint32_t sem_id, uint64_t value) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (r->sem_cpu && sem_id < REMOTE_MAX_SEMS) {
        volatile uint64_t *p = (volatile uint64_t *)(r->sem_cpu + (size_t)sem_id * REMOTE_SEM_STRIDE);
        __atomic_store_n((uint64_t *)p, value, __ATOMIC_RELEASE);
    }
    NVGPUVkSemOp op = { .sem_id = sem_id, .value = value };
    remote_rpc(r, NVGPU_BOP_SEM_SIGNAL_CPU, &op, sizeof(op), -1, NULL, 0, NULL, NULL);
}

static bool rem_sems_satisfied(NVGPUVkRemoteCtx *r, const uint32_t *ids,
                               const uint64_t *vals, uint32_t count, bool wait_any) {
    if (count == 0) return true;
    for (uint32_t i = 0; i < count; i++) {
        uint64_t cur = nvgpu_vk_remote_sem_get((NVGPUContext *)r, ids[i]);
        bool done = (cur >= vals[i]);
        if (wait_any && done) return true;
        if (!wait_any && !done) return false;
    }
    return !wait_any;
}

int nvgpu_vk_remote_sem_wait(NVGPUContext *ctx, const uint32_t *sem_ids,
                             const uint64_t *values, uint32_t count,
                             bool wait_any, uint64_t timeout_ns) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r || count == 0) return 0;

    /* Zero-syscall fast check + 50 us adaptive spin on shared hardware memory */
    if (rem_sems_satisfied(r, sem_ids, values, count, wait_any)) return 0;
    if (timeout_ns == 0) return ETIMEDOUT;

    uint64_t start = rem_now_ns();
    uint64_t dl    = (timeout_ns > UINT64_MAX - start) ? UINT64_MAX : (start + timeout_ns);
    uint64_t spin  = start + 50000ULL;
    if (spin > dl) spin = dl;
    while (rem_now_ns() < spin) {
        if (rem_sems_satisfied(r, sem_ids, values, count, wait_any)) return 0;
#if defined(__aarch64__)
        __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
        __asm__ volatile("pause" ::: "memory");
#endif
    }

    /* Fall back to broker MSI-X condvar wait (slice <= 5 ms so rpc_lock stays responsive) */
    while (true) {
        if (rem_sems_satisfied(r, sem_ids, values, count, wait_any)) return 0;
        uint64_t now = rem_now_ns();
        if (now >= dl) return ETIMEDOUT;
        uint64_t slice = dl - now;
        if (slice > 5000000ULL) slice = 5000000ULL;

        size_t req_sz = sizeof(NVGPUBrokerSemWaitReq) + count * (sizeof(uint32_t) + sizeof(uint64_t));
        uint8_t stack_buf[512];
        uint8_t *buf = (req_sz <= sizeof(stack_buf)) ? stack_buf : (uint8_t *)malloc(req_sz);
        if (!buf) return -1;

        NVGPUBrokerSemWaitReq *req = (NVGPUBrokerSemWaitReq *)buf;
        req->timeout_ns = slice;
        req->count      = count;
        req->wait_any   = wait_any ? 1U : 0U;
        uint32_t *id_dst = (uint32_t *)(buf + sizeof(*req));
        uint64_t *vl_dst = (uint64_t *)(id_dst + count);
        memcpy(id_dst, sem_ids, count * sizeof(uint32_t));
        memcpy(vl_dst, values,  count * sizeof(uint64_t));

        int st = remote_rpc(r, NVGPU_BOP_SEM_WAIT, buf, (uint32_t)req_sz, -1, NULL, 0, NULL, NULL);
        if (buf != stack_buf) free(buf);
        if (st == 0) return 0;
        if (st != ETIMEDOUT && st != -ETIMEDOUT) return -1;
    }
}

int nvgpu_vk_remote_chan_create(NVGPUContext *ctx, uint32_t engines_mask, NVGPUVkChannel **out_chan) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    uint32_t chan_id = 0;
    if (remote_rpc(r, NVGPU_BOP_CHAN_CREATE, &engines_mask, sizeof(engines_mask), -1,
                   &chan_id, sizeof(chan_id), NULL, NULL) != 0 || chan_id == 0)
        return -1;
    *out_chan = (NVGPUVkChannel *)(uintptr_t)chan_id;
    return 0;
}

void nvgpu_vk_remote_chan_destroy(NVGPUContext *ctx, NVGPUVkChannel *chan) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    uint32_t chan_id = (uint32_t)(uintptr_t)chan;
    if (chan_id == 0) return;
    remote_rpc(r, NVGPU_BOP_CHAN_DESTROY, &chan_id, sizeof(chan_id), -1, NULL, 0, NULL, NULL);
}

int nvgpu_vk_remote_chan_submit(NVGPUContext *ctx, NVGPUVkChannel *chan,
                                const NVGPUVkSemOp *waits, uint32_t wait_count,
                                const NVGPUGpfifoEntry *execs, uint32_t exec_count,
                                const NVGPUVkSemOp *signals, uint32_t signal_count) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    uint32_t chan_id = (uint32_t)(uintptr_t)chan;
    size_t req_sz = sizeof(NVGPUBrokerChanSubmitReq) +
                    wait_count   * sizeof(NVGPUVkSemOp) +
                    exec_count   * sizeof(NVGPUGpfifoEntry) +
                    signal_count * sizeof(NVGPUVkSemOp);
    uint8_t stack_buf[4096];
    uint8_t *buf = (req_sz <= sizeof(stack_buf)) ? stack_buf : (uint8_t *)malloc(req_sz);
    if (!buf) return -1;

    NVGPUBrokerChanSubmitReq *req = (NVGPUBrokerChanSubmitReq *)buf;
    req->chan_id      = chan_id;
    req->wait_count   = wait_count;
    req->exec_count   = exec_count;
    req->signal_count = signal_count;

    uint8_t *p = buf + sizeof(*req);
    if (wait_count)   { memcpy(p, waits,   wait_count   * sizeof(NVGPUVkSemOp));     p += wait_count   * sizeof(NVGPUVkSemOp); }
    if (exec_count)   { memcpy(p, execs,   exec_count   * sizeof(NVGPUGpfifoEntry)); p += exec_count   * sizeof(NVGPUGpfifoEntry); }
    if (signal_count) { memcpy(p, signals, signal_count * sizeof(NVGPUVkSemOp));     p += signal_count * sizeof(NVGPUVkSemOp); }

    int st = remote_rpc(r, NVGPU_BOP_CHAN_SUBMIT, buf, (uint32_t)req_sz, -1, NULL, 0, NULL, NULL);
    if (buf != stack_buf) free(buf);
    return (st == 0) ? 0 : -1;
}

int nvgpu_vk_remote_chan_sync(NVGPUContext *ctx, NVGPUVkChannel *chan, uint32_t timeout_ms) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    NVGPUBrokerChanSyncReq req = { .chan_id = (uint32_t)(uintptr_t)chan, .timeout_ms = timeout_ms };
    return remote_rpc(r, NVGPU_BOP_CHAN_SYNC, &req, sizeof(req), -1, NULL, 0, NULL, NULL) == 0 ? 0 : -1;
}

int nvgpu_vk_remote_mem_export_fd(NVGPUContext *ctx, uint64_t phys_or_iova, uint64_t size,
                                  bool is_gart, int *out_fd) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r || !out_fd) return -1;
    NVGPUBrokerMemExportReq req = {
        .phys_or_iova = phys_or_iova,
        .size         = size,
        .is_gart      = is_gart ? 1U : 0U,
    };
    int tok_fd = -1;
    if (remote_rpc(r, NVGPU_BOP_MEM_EXPORT, &req, sizeof(req), -1, NULL, 0, NULL, &tok_fd) != 0 || tok_fd < 0) {
        if (tok_fd >= 0) close(tok_fd);
        return -1;
    }
    *out_fd = tok_fd;
    return 0;
}

int nvgpu_vk_remote_mem_import_fd(NVGPUContext *ctx, int fd, NVGPUVkImportedMem *out_mem) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r || fd < 0 || !out_mem) return -1;
    memset(out_mem, 0, sizeof(*out_mem));

    NVGPUBrokerMemImportResp resp;
    int slab_fd = -1;
    if (remote_rpc(r, NVGPU_BOP_MEM_IMPORT, NULL, 0, fd, &resp, sizeof(resp), NULL, &slab_fd) != 0) {
        if (slab_fd >= 0) close(slab_fd);
        return -1;
    }
    void *cpu = NULL;
    if (resp.is_gart) {
        cpu = remote_map_slab(r, resp.slab_id, resp.slab_size, resp.slab_off, slab_fd);
        if (!cpu) return -1;
    } else if (slab_fd >= 0) {
        close(slab_fd);
    }

    out_mem->export_id    = resp.export_id;
    out_mem->phys_or_iova = resp.phys_or_iova;
    out_mem->size         = resp.size;
    out_mem->cpu_ptr      = cpu;
    out_mem->is_gart      = resp.is_gart != 0;
    return 0;
}

void nvgpu_vk_remote_mem_release_imported(NVGPUContext *ctx, const NVGPUVkImportedMem *mem) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r || !mem || mem->export_id == 0) return;
    uint64_t eid = mem->export_id;
    remote_rpc(r, NVGPU_BOP_MEM_RELEASE_EXT, &eid, sizeof(eid), -1, NULL, 0, NULL, NULL);
}
