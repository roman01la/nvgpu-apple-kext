/*
 * nvgpu_vk_remote.c
 *
 * Zero-copy multi-process GPU broker client for libnvgpu_compute.dylib.
 * Connects to nvgpu-brokerd over AF_UNIX, maps the shared 1 MB semaphore pool
 * and DART-pinned GART slabs via SCM_RIGHTS + mmap(MAP_SHARED), and
 * proxies control-plane RPCs with per-process refcounting.
 */

#include "nvgpu_vk_remote.h"
#include "nvgpu_broker_proto.h"

#include <errno.h>
#include <fcntl.h>
#include <os/os_sync_wait_on_address.h>
#include <pthread.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#define REMOTE_MAX_SLABS 128U
#define REMOTE_MAX_SEMS  (NVGPU_VK_SEM_WAITERS_OFFSET / REMOTE_SEM_STRIDE)
#define REMOTE_SEM_STRIDE 16U
#define REMOTE_MAX_CHAN_SYNCS 32U

typedef struct RemoteChanSync {
    bool     used;
    uint32_t chan_id;
    uint32_t sem_id;
    uint64_t seq;
} RemoteChanSync;

typedef struct RemoteSlabMap {
    bool     mapped;
    int      fd;
    uint8_t *cpu;
    uint64_t size;
} RemoteSlabMap;

typedef struct RemoteGartAlloc {
    uint64_t iova;
    uint64_t size;
    uint64_t export_id; /* 0 for regular alloc_gart, non-zero for imported GART */
    uint32_t slab_id;
    uint64_t slab_off;
    uint64_t slab_size;
} RemoteGartAlloc;

struct NVGPUVkRemoteCtx {
    uint64_t          magic;
    int               sock;
    pthread_mutex_t   rpc_lock;
    NVGPUVkDeviceInfo info;

    /* Zero-copy mmap'd 1 MB 64-bit hardware timeline semaphore pool */
    int               sem_fd;
    uint16_t         *submit_error;
    bool              sync_submit;
    uint8_t          *sem_cpu;
    uint64_t          sem_size;
    uint64_t          sem_gpu_va;

    /* Zero-copy mmap'd DART-pinned GART slabs (received lazily via SCM_RIGHTS) */
    pthread_mutex_t   slab_lock;
    RemoteSlabMap     slabs[REMOTE_MAX_SLABS];
    RemoteGartAlloc  *gart_allocs;
    size_t            gart_alloc_count;
    size_t            gart_alloc_cap;

    /* 100 ms lock-free cache for NVGPU_BOP_GET_VRAM_USED (avoids RHISubmissionThread
     * hammering r->rpc_lock on every UE5 QueryVideoMemoryInfo / vkGetPhysicalDeviceMemoryProperties2) */
    uint64_t          cached_vram_used;
    uint64_t          cached_vram_used_ns;

    /* 100 ms lock-free calibrated PTIMER offset (gpu_ns = host_mono_ns + offset) */
    int64_t           cached_ptimer_offset_ns;
    uint64_t          cached_ptimer_cal_ns;

    /* Lazy read/write Write-Combining BAR1 aperture mapping (direct zero-copy GDDR7 access,
     * zero DMA buffers / zero IRQ registration on this lightweight IOKit user client). */
    bool              bar1_tried;
    bool              bar1_mapped;
    NVGPUClient       bar1_client;
    volatile uint8_t *bar1_cpu;
    size_t            bar1_size;
    uint32_t          bar1_active_allocs;
    int32_t           bar1_direct_allocs;
    uint32_t          bar1_dirty;
    uint64_t          bar1_flush_off;
    uint8_t           chan_is_copy_only[256];
    bool              opt_lazy_bar1_flush;
    bool              opt_batch_ring;

    /* Lock-free shared-memory submit ring (zero AF_UNIX syscalls on hot vkQueueSubmit & ctrl ops) */
    uint32_t          broker_caps;
    pthread_mutex_t   submit_ring_lock;
    bool              submit_ring_lock_init;
    int               ring_fd;
    uint8_t          *ring_cpu;
    size_t            ring_size;
    uint32_t          ring_batch_depth;
    uint32_t          ring_staged_wp;
    bool              ring_has_staged;

    /* Per-channel zero-RPC chan_sync timelines (ring submit + shared-memory sem_wait) */
    pthread_mutex_t   chan_sync_lock;
    bool              chan_sync_lock_init;
    RemoteChanSync    chan_syncs[REMOTE_MAX_CHAN_SYNCS];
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
    if (nvgpu_direct_mode_requested()) return NVGPU_REMOTE_ABSENT;
    const char *path = broker_sock_path();
    int s = socket(AF_UNIX, SOCK_STREAM, 0);
    if (s < 0) return -EIO;
    fcntl(s, F_SETFD, FD_CLOEXEC);

    /* Avoid SIGPIPE if broker exits */
    int one = 1;
    setsockopt(s, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));

    struct sockaddr_un addr;
    memset(&addr, 0, sizeof(addr));
    addr.sun_family = AF_UNIX;
    if (strlcpy(addr.sun_path, path, sizeof(addr.sun_path)) >= sizeof(addr.sun_path)) {
        close(s);
        return -ENAMETOOLONG;
    }
    if (connect(s, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
        int err = errno;
        close(s);
        /* Explicit socket paths imply a required broker. Only absence on
         * the default path is a request for local standalone execution. */
        const char *configured = getenv("NVGPU_BROKER_SOCK");
        if ((!configured || !*configured) && err == ENOENT) return NVGPU_REMOTE_ABSENT;
        return -EIO;
    }
    return s;
}

static void remote_ring_flush_locked(NVGPUVkRemoteCtx *r) {
    if (!r->ring_cpu || !r->ring_has_staged)
        return;
    NVGPUSubmitRingHdr *hdr = (NVGPUSubmitRingHdr *)r->ring_cpu;
    /* Publish with SEQ_CST so Dekker handshake with consumer_sleeping is exact */
    __atomic_store_n(&hdr->write_pos, r->ring_staged_wp, __ATOMIC_SEQ_CST);
    r->ring_has_staged = false;
    if (__atomic_load_n(&hdr->consumer_sleeping, __ATOMIC_ACQUIRE)) {
        __atomic_fetch_add(&hdr->wake_syscalls, 1ULL, __ATOMIC_RELAXED);
        os_sync_wake_by_address_any(&hdr->write_pos, sizeof(uint32_t),
                                    OS_SYNC_WAKE_BY_ADDRESS_SHARED);
    }
}

static void remote_ring_flush_if_staged(NVGPUVkRemoteCtx *r) {
    if (!r || !r->ring_cpu || !r->submit_ring_lock_init)
        return;
    if (!__atomic_load_n(&r->ring_has_staged, __ATOMIC_ACQUIRE))
        return;
    pthread_mutex_lock(&r->submit_ring_lock);
    remote_ring_flush_locked(r);
    pthread_mutex_unlock(&r->submit_ring_lock);
}

static int remote_rpc(NVGPUVkRemoteCtx *r, uint32_t op,
                      const void *req, uint32_t req_len, int send_fd,
                      void *resp, uint32_t max_resp_len, uint32_t *out_resp_len,
                      int *out_recv_fd) {
    if (out_resp_len) *out_resp_len = 0;
    if (out_recv_fd)  *out_recv_fd  = -1;

    remote_ring_flush_if_staged(r);
    pthread_mutex_lock(&r->rpc_lock);
    NVGPUBrokerHdr sh = {
        .magic       = NVGPU_BROKER_MAGIC,
        .op          = op,
        .payload_len = req_len,
        .status      = 0,
    };
    NVGPUBrokerHdr rh;
    int rfd = -1;
    if (broker_send_msg(r->sock, &sh, req, send_fd) ||
        broker_recv_hdr(r->sock, &rh, &rfd) || rh.op != op ||
        (rh.payload_len != max_resp_len && (!rh.status || rh.payload_len != 0)) ||
        (rh.payload_len && (!resp || broker_read_all(r->sock, resp, rh.payload_len)))) {
        if (rfd >= 0) close(rfd);
        shutdown(r->sock, SHUT_RDWR);
        pthread_mutex_unlock(&r->rpc_lock);
        return -EIO;
    }
    pthread_mutex_unlock(&r->rpc_lock);

    if (out_resp_len) *out_resp_len = rh.payload_len;
    if (out_recv_fd && !rh.status) *out_recv_fd = rfd;
    else if (rfd >= 0) close(rfd);
    return rh.status;
}

/* A channel rejection can leave other queues waiting for missing signals.
 * Treat the lease as lost. Cleanup RPCs still work until close. */
static bool submit_failed(const NVGPUVkRemoteCtx *r) {
    if (!r) return true;
    if (r->submit_error && __atomic_load_n(r->submit_error, __ATOMIC_ACQUIRE) != 0)
        return true;
    return nvgpu_vk_shared_device_lost_load(r->sem_cpu, r->sem_size);
}

bool nvgpu_vk_remote_device_lost(NVGPUContext *ctx) {
    if (!nvgpu_vk_is_remote_ptr(ctx)) return false;
    return submit_failed((const NVGPUVkRemoteCtx *)ctx);
}

static int remote_hello(NVGPUVkRemoteCtx *r, NVGPUBrokerHelloResp *hr, int *fd) {
    NVGPUBrokerHelloReq req = {
        .version = NVGPU_BROKER_PROTO_VER, .required_caps = NVGPU_BROKER_REQUIRED_CAPS,
        .probe_only = fd == NULL,
    };
    int rc = remote_rpc(r, NVGPU_BOP_HELLO, &req, sizeof(req), -1,
                        hr, sizeof(*hr), NULL, fd);
    if (rc || hr->version != req.version || (hr->caps & req.required_caps) != req.required_caps) {
        fprintf(stderr, "[vk-broker-client] HELLO v%u failed (%d)\n", req.version, rc);
        return (rc && rc != NVGPU_REMOTE_ABSENT) ? rc : -EPROTO;
    }
    r->broker_caps = hr->caps;
    if (fd && r->info.client_va_size == 0) {
        r->info = hr->info;
    }
    return 0;
}

static int remote_snapshot(NVGPUBrokerHelloResp *hr) {
    int sock = connect_broker_sock();
    if (sock < 0) return sock;
    NVGPUVkRemoteCtx probe = { .sock = sock, .rpc_lock = PTHREAD_MUTEX_INITIALIZER };
    int rc = remote_hello(&probe, hr, NULL);
    close(sock);
    pthread_mutex_destroy(&probe.rpc_lock);
    return rc;
}

/* Hold slab_lock across the RPC and map. Only the first reply for a new
 * generation carries an FD. Later allocations or imports must not use an
 * old mapping before the first thread installs its replacement. */
static void *remote_map_slab_locked(NVGPUVkRemoteCtx *r, uint32_t slab_id, uint64_t slab_size,
                             uint64_t slab_off, uint64_t size, int recv_fd) {
    if (slab_id >= REMOTE_MAX_SLABS || slab_off > slab_size || size > slab_size - slab_off) {
        if (recv_fd >= 0) close(recv_fd);
        return NULL;
    }
    if (recv_fd >= 0 && r->slabs[slab_id].mapped) {
        /* Broker reclaimed and reallocated this slab slot with a new generation FD */
        munmap(r->slabs[slab_id].cpu, (size_t)r->slabs[slab_id].size);
        close(r->slabs[slab_id].fd);
        r->slabs[slab_id].mapped = false;
        r->slabs[slab_id].cpu    = NULL;
        r->slabs[slab_id].fd     = -1;
        r->slabs[slab_id].size   = 0;
    }
    if (!r->slabs[slab_id].mapped) {
        if (recv_fd < 0) {
            return NULL;
        }
        void *p = mmap(NULL, (size_t)slab_size, PROT_READ | PROT_WRITE, MAP_SHARED, recv_fd, 0);
        if (p == MAP_FAILED) {
            close(recv_fd);
            return NULL;
        }
        r->slabs[slab_id].mapped = true;
        r->slabs[slab_id].fd     = recv_fd;
        r->slabs[slab_id].cpu    = (uint8_t *)p;
        r->slabs[slab_id].size   = slab_size;
    } else if (recv_fd >= 0) {
        close(recv_fd);
    }
    if (r->slabs[slab_id].size != slab_size) return NULL;
    return r->slabs[slab_id].cpu + slab_off;
}

static void remote_destroy_now(NVGPUVkRemoteCtx *r) {
    if (!r) return;
    free(r->gart_allocs);
    r->gart_allocs = NULL;
    r->gart_alloc_count = 0;
    r->gart_alloc_cap = 0;
    for (uint32_t i = 0; i < REMOTE_MAX_SLABS; i++) {
        if (r->slabs[i].mapped) {
            munmap(r->slabs[i].cpu, (size_t)r->slabs[i].size);
            close(r->slabs[i].fd);
            r->slabs[i].mapped = false;
        }
    }
    if (r->bar1_mapped) {
        nvgpu_unmap_bar(&r->bar1_client, 1);
        nvgpu_close(&r->bar1_client);
        r->bar1_mapped = false;
        r->bar1_cpu = NULL;
    }
    if (r->ring_cpu && r->ring_size) munmap(r->ring_cpu, r->ring_size);
    if (r->ring_fd >= 0) close(r->ring_fd);
    if (r->submit_ring_lock_init) pthread_mutex_destroy(&r->submit_ring_lock);
    if (r->chan_sync_lock_init) pthread_mutex_destroy(&r->chan_sync_lock);
    if (r->sem_cpu && r->sem_size) munmap(r->sem_cpu, (size_t)r->sem_size);
    if (r->sem_fd >= 0) close(r->sem_fd);
    if (r->sock >= 0) close(r->sock);
    pthread_mutex_destroy(&r->slab_lock);
    pthread_mutex_destroy(&r->rpc_lock);
    free(r);
}

static bool remote_submit_ring_enabled(void) {
    const char *env = getenv("NVGPU_NO_SUBMIT_RING");
    return !(env && env[0] != '\0' && env[0] != '0');
}

static int remote_setup_submit_ring(NVGPUVkRemoteCtx *r) {
    if (!r || r->ring_cpu) return 0;
    if (!r->submit_ring_lock_init) {
        if (pthread_mutex_init(&r->submit_ring_lock, NULL) != 0)
            return -ENOMEM;
        r->submit_ring_lock_init = true;
    }
    NVGPUBrokerSubmitRingResp resp;
    memset(&resp, 0, sizeof(resp));
    int rfd = -1;
    int rc = remote_rpc(r, NVGPU_BOP_SUBMIT_RING_SETUP, NULL, 0, -1,
                        &resp, sizeof(resp), NULL, &rfd);
    if (rc != 0 || rfd < 0 ||
        resp.total_size != NVGPU_SUBMIT_RING_TOTAL_SIZE ||
        resp.hdr_size != NVGPU_SUBMIT_RING_HDR_BYTES ||
        resp.data_size != NVGPU_SUBMIT_RING_DATA_SIZE) {
        if (rfd >= 0) close(rfd);
        return rc ? rc : -EPROTO;
    }
    void *map = mmap(NULL, resp.total_size, PROT_READ | PROT_WRITE, MAP_SHARED, rfd, 0);
    if (map == MAP_FAILED) {
        close(rfd);
        return -errno;
    }
    NVGPUSubmitRingHdr *hdr = (NVGPUSubmitRingHdr *)map;
    if (hdr->magic != NVGPU_SUBMIT_RING_MAGIC || hdr->data_size != NVGPU_SUBMIT_RING_DATA_SIZE) {
        munmap(map, resp.total_size);
        close(rfd);
        return -EPROTO;
    }
    r->ring_fd   = rfd;
    r->ring_cpu  = (uint8_t *)map;
    r->ring_size = resp.total_size;
    return 0;
}

/* Remote WC BAR1 mapping (DEVICE_LOCAL | HOST_VISIBLE) is enabled by default so
 * DX12/DX11 upload buffers (D3D12_HEAP_TYPE_UPLOAD / D3D11_USAGE_DYNAMIC) stay in
 * GDDR7 VRAM instead of crossing USB4 GART. Set NVGPU_REMOTE_BAR1=0 or NVGPU_NO_BAR1=1
 * to disable. */
static bool remote_bar1_enabled(void) {
    const char *nb = getenv("NVGPU_NO_BAR1");
    if (nb && nb[0] != '\0' && nb[0] != '0') return false;
    const char *opt = getenv("NVGPU_REMOTE_BAR1");
    return !(opt && opt[0] == '0' && opt[1] == '\0');
}

int nvgpu_vk_remote_probe(NVGPUVkDeviceInfo *out_info) {
    pthread_mutex_lock(&g_rem_singleton_lock);
    if (g_rem_singleton) {
        if (out_info) *out_info = g_rem_singleton->info;
        pthread_mutex_unlock(&g_rem_singleton_lock);
        return 0;
    }
    pthread_mutex_unlock(&g_rem_singleton_lock);

    NVGPUBrokerHelloResp hr;
    int rc = remote_snapshot(&hr);
    if (!rc && out_info) {
        *out_info = hr.info;
        if (!remote_bar1_enabled()) out_info->bar1_size_bytes = 0;
    }
    return rc;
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
        return s;
    }

    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)calloc(1, sizeof(*r));
    if (!r) {
        close(s);
        pthread_mutex_unlock(&g_rem_singleton_lock);
        return -1;
    }
    r->magic   = NVGPU_VK_REMOTE_MAGIC;
    r->sock    = s;
    r->sem_fd  = -1;
    r->ring_fd = -1;
    pthread_mutex_init(&r->rpc_lock, NULL);
    pthread_mutex_init(&r->slab_lock, NULL);
    if (pthread_mutex_init(&r->submit_ring_lock, NULL) == 0)
        r->submit_ring_lock_init = true;
    if (pthread_mutex_init(&r->chan_sync_lock, NULL) == 0)
        r->chan_sync_lock_init = true;

    NVGPUBrokerHelloResp hr;
    int sem_fd = -1;
    int hello = remote_hello(r, &hr, &sem_fd);
    if (hello || sem_fd < 0 || hr.sem_pool_size != 1048576ULL ||
        hr.info.client_va_size != NVGPU_BROKER_VA_SIZE ||
        hr.info.client_va_base < NVGPU_BROKER_VA_SIZE ||
        hr.info.client_va_base % NVGPU_BROKER_VA_SIZE != 0 ||
        hr.info.client_va_base / NVGPU_BROKER_VA_SIZE > NVGPU_BROKER_VA_SLOTS) {
        if (sem_fd >= 0) close(sem_fd);
        remote_destroy_now(r);
        pthread_mutex_unlock(&g_rem_singleton_lock);
        return hello ? hello : -EPROTO;
    }

    void *sem_map = mmap(NULL, (size_t)hr.sem_pool_size, PROT_READ | PROT_WRITE, MAP_SHARED, sem_fd, 0);
    if (sem_map == MAP_FAILED) {
        close(sem_fd);
        remote_destroy_now(r);
        pthread_mutex_unlock(&g_rem_singleton_lock);
        return -1;
    }
    r->info       = hr.info;
    r->broker_caps = hr.caps;
    if (!remote_bar1_enabled()) r->info.bar1_size_bytes = 0;
    r->sem_fd     = sem_fd;
    r->sem_cpu    = (uint8_t *)sem_map;
    r->sem_size   = hr.sem_pool_size;
    r->sem_gpu_va = hr.sem_pool_gpu_va;
    uint32_t slot = (uint32_t)(hr.info.client_va_base / NVGPU_BROKER_VA_SIZE) - 1U;
    r->submit_error = (uint16_t *)(r->sem_cpu + NVGPU_VK_SUBMIT_ERROR_OFFSET(slot));
    r->sync_submit = getenv("NVGPU_SYNC_SUBMIT") != NULL;
    {
        const char *lb = getenv("NVGPU_OPT_LAZY_BAR1_FLUSH");
        r->opt_lazy_bar1_flush = !(lb && lb[0] == '0' && lb[1] == '\0');
        const char *br = getenv("NVGPU_BATCH_SUBMIT_RING");
        r->opt_batch_ring = !(br && br[0] == '0' && br[1] == '\0');
    }

    if (!r->sync_submit && (hr.caps & NVGPU_BROKER_CAP_SUBMIT_RING) && remote_submit_ring_enabled()) {
        (void)remote_setup_submit_ring(r);
    }

    g_rem_singleton = r;
    g_rem_refs      = 1;
    pthread_mutex_unlock(&g_rem_singleton_lock);

    fprintf(stderr, "[vk-broker-client] Connected to %s (zero-copy shm sem_pool=%llu KB, submit_ring=%u KB, pid=%d)\n",
           broker_sock_path(), (unsigned long long)(r->sem_size >> 10),
           r->ring_cpu ? (unsigned)(NVGPU_SUBMIT_RING_DATA_SIZE >> 10) : 0U, (int)getpid());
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
    if (r && r->sem_cpu && r->sem_size >= NVGPU_VK_SHARED_VRAM_USED_OFFSET + sizeof(uint64_t)) {
        uint64_t v = __atomic_load_n((const uint64_t *)(r->sem_cpu + NVGPU_VK_SHARED_VRAM_USED_OFFSET), __ATOMIC_ACQUIRE);
        if (v & NVGPU_VK_TELEM_VALID_BIT) return v & ~NVGPU_VK_TELEM_VALID_BIT;
    }
    uint64_t now = rem_now_ns();
    uint64_t ts  = __atomic_load_n(&r->cached_vram_used_ns, __ATOMIC_ACQUIRE);
    if (ts != 0 && now >= ts && (now - ts) < 100000000ULL)
        return __atomic_load_n(&r->cached_vram_used, __ATOMIC_RELAXED);

    uint64_t v = 0;
    if (remote_rpc(r, NVGPU_BOP_GET_VRAM_USED, NULL, 0, -1, &v, sizeof(v), NULL, NULL) != 0)
        return __atomic_load_n(&r->cached_vram_used, __ATOMIC_RELAXED);
    __atomic_store_n(&r->cached_vram_used, v, __ATOMIC_RELAXED);
    __atomic_store_n(&r->cached_vram_used_ns, rem_now_ns(), __ATOMIC_RELEASE);
    return v;
}

uint64_t nvgpu_vk_remote_get_vram_used_active(void) {
    pthread_mutex_lock(&g_rem_singleton_lock);
    NVGPUVkRemoteCtx *r = g_rem_singleton;
    if (r) g_rem_refs++;
    pthread_mutex_unlock(&g_rem_singleton_lock);
    if (!r) return 0ULL;
    uint64_t used = nvgpu_vk_remote_get_vram_used((NVGPUContext *)r);
    nvgpu_vk_remote_close((NVGPUContext *)r);
    return used;
}

/* A VkPhysicalDevice may query budgets before any VkDevice has been
 * created. Request a snapshot without acquiring one of the VA leases. */
static uint64_t remote_gart_value(uint32_t offset, uint64_t fallback) {
    pthread_mutex_lock(&g_rem_singleton_lock);
    NVGPUVkRemoteCtx *r = g_rem_singleton;
    if (r) {
        uint64_t value = __atomic_load_n((uint64_t *)(r->sem_cpu + offset), __ATOMIC_ACQUIRE);
        pthread_mutex_unlock(&g_rem_singleton_lock);
        return value;
    }
    pthread_mutex_unlock(&g_rem_singleton_lock);
    NVGPUBrokerHelloResp hr;
    if (remote_snapshot(&hr) != 0) return fallback;
    if (offset == NVGPU_VK_GART_AVAILABLE_OFFSET) return hr.gart_available;
    if (offset == NVGPU_VK_GART_USED_OFFSET) return hr.gart_used;
    return hr.info.gart_budget_bytes;
}

uint64_t nvgpu_vk_remote_get_gart_used_active(void) {
    return remote_gart_value(NVGPU_VK_GART_USED_OFFSET, UINT64_MAX);
}

uint64_t nvgpu_vk_remote_get_gart_available_active(void) {
    return remote_gart_value(NVGPU_VK_GART_AVAILABLE_OFFSET, UINT64_MAX);
}

uint64_t nvgpu_vk_remote_get_gart_budget_active(void) {
    return remote_gart_value(NVGPU_VK_GART_BUDGET_OFFSET, 0ULL);
}

uint64_t nvgpu_vk_remote_get_bar1_used_active(void) {
    pthread_mutex_lock(&g_rem_singleton_lock);
    NVGPUVkRemoteCtx *r = g_rem_singleton;
    if (r && r->sem_cpu && r->sem_size >= NVGPU_VK_BAR1_USED_64K_OFFSET + sizeof(uint32_t)) {
        uint32_t blocks64k = __atomic_load_n(
            (const uint32_t *)(r->sem_cpu + NVGPU_VK_BAR1_USED_64K_OFFSET), __ATOMIC_ACQUIRE);
        pthread_mutex_unlock(&g_rem_singleton_lock);
        return (uint64_t)blocks64k << 16;
    }
    pthread_mutex_unlock(&g_rem_singleton_lock);
    /* Before vkCreateDevice connects to the broker (e.g. DXGI adapter
     * enumeration), match nvgpu_vk_remote_get_vram_used_active() and return 0
     * instead of UINT64_MAX so BAR1 heapBudget isn't clamped to 0. */
    return 0ULL;
}

uint64_t nvgpu_vk_remote_get_gpu_timestamp(NVGPUContext *ctx) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    uint64_t now = rem_now_ns();
    uint64_t cal = __atomic_load_n(&r->cached_ptimer_cal_ns, __ATOMIC_ACQUIRE);
    if (cal != 0 && now >= cal && (now - cal) < 100000000ULL) {
        int64_t off = __atomic_load_n(&r->cached_ptimer_offset_ns, __ATOMIC_RELAXED);
        return (uint64_t)((int64_t)now + off);
    }

    uint64_t t0 = rem_now_ns();
    uint64_t v = 0;
    if (remote_rpc(r, NVGPU_BOP_GET_TIMESTAMP, NULL, 0, -1, &v, sizeof(v), NULL, NULL) != 0)
        return (cal != 0) ? (uint64_t)((int64_t)now + __atomic_load_n(&r->cached_ptimer_offset_ns, __ATOMIC_RELAXED)) : 0ULL;
    uint64_t t1 = rem_now_ns();
    uint64_t mid = t0 + ((t1 - t0) >> 1);
    __atomic_store_n(&r->cached_ptimer_offset_ns, (int64_t)v - (int64_t)mid, __ATOMIC_RELAXED);
    __atomic_store_n(&r->cached_ptimer_cal_ns, t1, __ATOMIC_RELEASE);
    return v;
}

uint64_t nvgpu_vk_remote_get_irq_count(NVGPUContext *ctx) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (r && r->sem_cpu && r->sem_size >= NVGPU_VK_SHARED_IRQ_COUNT_OFFSET + sizeof(uint64_t)) {
        uint64_t v = __atomic_load_n((const uint64_t *)(r->sem_cpu + NVGPU_VK_SHARED_IRQ_COUNT_OFFSET), __ATOMIC_ACQUIRE);
        if (v & NVGPU_VK_TELEM_VALID_BIT) return v & ~NVGPU_VK_TELEM_VALID_BIT;
    }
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
    __atomic_store_n(&r->cached_vram_used_ns, 0ULL, __ATOMIC_RELEASE);
    if (out_phys) *out_phys = phys;
    return 0;
}

static inline bool remote_ring_ctrl_active(const NVGPUVkRemoteCtx *r) {
    return r && !r->sync_submit && r->ring_cpu != NULL &&
           (r->broker_caps & NVGPU_BROKER_CAP_RING_CTRL) != 0U;
}

static inline bool remote_va_in_window(const NVGPUVkRemoteCtx *r, uint64_t gpu_va, uint64_t size) {
    if (!r || size == 0 || r->info.client_va_size == 0) return false;
    if (size > UINT64_MAX - gpu_va) return false;
    uint64_t base = r->info.client_va_base;
    uint64_t end  = base + r->info.client_va_size;
    return gpu_va >= base && (gpu_va + size) <= end;
}

static int remote_ctrl_via_ring(NVGPUVkRemoteCtx *r, uint32_t ctrl_op,
                                const void *payload, uint32_t payload_bytes);

void nvgpu_vk_remote_free_vram(NVGPUContext *ctx, uint64_t phys, uint64_t size) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    NVGPUBrokerFreeReq req = { .addr = phys, .size = size };
    if (remote_ring_ctrl_active(r) && !submit_failed(r) &&
        remote_ctrl_via_ring(r, NVGPU_RING_OP_FREE_VRAM, &req, sizeof(req)) == 0) {
        __atomic_store_n(&r->cached_vram_used_ns, 0ULL, __ATOMIC_RELEASE);
        return;
    }
    remote_rpc(r, NVGPU_BOP_FREE_VRAM, &req, sizeof(req), -1, NULL, 0, NULL, NULL);
    __atomic_store_n(&r->cached_vram_used_ns, 0ULL, __ATOMIC_RELEASE);
}

static void remote_track_gart_alloc_locked(NVGPUVkRemoteCtx *r, uint64_t iova, uint64_t size,
                                           uint64_t export_id, uint32_t slab_id,
                                           uint64_t slab_off, uint64_t slab_size) {
    if (r->gart_alloc_count == r->gart_alloc_cap) {
        size_t ncap = r->gart_alloc_cap ? r->gart_alloc_cap * 2U : 128U;
        RemoteGartAlloc *np = (RemoteGartAlloc *)realloc(r->gart_allocs, ncap * sizeof(*np));
        if (!np) return;
        r->gart_allocs = np;
        r->gart_alloc_cap = ncap;
    }
    r->gart_allocs[r->gart_alloc_count++] = (RemoteGartAlloc){
        .iova      = iova,
        .size      = size,
        .export_id = export_id,
        .slab_id   = slab_id,
        .slab_off  = slab_off,
        .slab_size = slab_size,
    };
}

static void remote_untrack_gart_alloc_locked(NVGPUVkRemoteCtx *r, uint64_t iova, uint64_t export_id) {
    for (size_t i = 0; i < r->gart_alloc_count; i++) {
        if ((export_id != 0 && r->gart_allocs[i].export_id == export_id) ||
            (export_id == 0 && r->gart_allocs[i].export_id == 0 && r->gart_allocs[i].iova == iova)) {
            r->gart_allocs[i] = r->gart_allocs[--r->gart_alloc_count];
            return;
        }
    }
}

int nvgpu_vk_remote_alloc_gart(NVGPUContext *ctx, uint64_t size, uint64_t align,
                               uint64_t *out_iova, void **out_cpu_ptr) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    NVGPUBrokerAllocReq req = { .size = size, .align = align };
    NVGPUBrokerAllocGartResp resp;
    int rfd = -1;
    pthread_mutex_lock(&r->slab_lock);
    if (remote_rpc(r, NVGPU_BOP_ALLOC_GART, &req, sizeof(req), -1, &resp, sizeof(resp), NULL, &rfd) != 0) {
        pthread_mutex_unlock(&r->slab_lock);
        if (rfd >= 0) close(rfd);
        return -1;
    }
    void *cpu = remote_map_slab_locked(r, resp.slab_id, resp.slab_size, resp.slab_off, size, rfd);
    if (cpu) {
        remote_track_gart_alloc_locked(r, resp.iova, size, 0, resp.slab_id, resp.slab_off, resp.slab_size);
    }
    pthread_mutex_unlock(&r->slab_lock);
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
    pthread_mutex_lock(&r->slab_lock);
    remote_untrack_gart_alloc_locked(r, iova, 0);
    pthread_mutex_unlock(&r->slab_lock);
    NVGPUBrokerFreeReq req = { .addr = iova, .size = size };
    if (remote_ring_ctrl_active(r) && !submit_failed(r) &&
        remote_ctrl_via_ring(r, NVGPU_RING_OP_FREE_GART, &req, sizeof(req)) == 0) {
        return;
    }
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

int nvgpu_vk_remote_va_bind_mode(NVGPUContext *ctx, uint64_t gpu_va, uint64_t phys_or_iova,
                                 uint64_t size, bool is_gart, uint8_t gart_cache_mode,
                                 uint8_t pte_kind, bool invalidate_tlb) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    NVGPUBrokerVaBindReq req = {
        .gpu_va         = gpu_va,
        .phys_or_iova   = phys_or_iova,
        .size           = size,
        .is_gart        = is_gart ? 1U : 0U,
        .pte_kind       = pte_kind,
        .invalidate_tlb = invalidate_tlb ? 1U : 0U,
        .gart_cached    = gart_cache_mode,
    };
    if (remote_ring_ctrl_active(r) && !submit_failed(r) && remote_va_in_window(r, gpu_va, size)) {
        int rrc = remote_ctrl_via_ring(r, NVGPU_RING_OP_VA_BIND, &req, sizeof(req));
        if (rrc <= 0) return rrc;
    }
    return remote_rpc(r, NVGPU_BOP_VA_BIND, &req, sizeof(req), -1, NULL, 0, NULL, NULL) == 0 ? 0 : -1;
}

int nvgpu_vk_remote_va_bind_ex(NVGPUContext *ctx, uint64_t gpu_va, uint64_t phys_or_iova,
                               uint64_t size, bool is_gart, bool gart_cached,
                               uint8_t pte_kind, bool invalidate_tlb) {
    return nvgpu_vk_remote_va_bind_mode(ctx, gpu_va, phys_or_iova, size, is_gart,
                                        gart_cached ? NVGPU_VK_GART_CACHED_RW : NVGPU_VK_GART_UNCACHED,
                                        pte_kind, invalidate_tlb);
}

int nvgpu_vk_remote_va_bind(NVGPUContext *ctx, uint64_t gpu_va, uint64_t phys_or_iova,
                            uint64_t size, bool is_gart, uint8_t pte_kind, bool invalidate_tlb) {
    return nvgpu_vk_remote_va_bind_ex(ctx, gpu_va, phys_or_iova, size,
                                      is_gart, false, pte_kind, invalidate_tlb);
}

int nvgpu_vk_remote_va_unbind(NVGPUContext *ctx, uint64_t gpu_va, uint64_t size,
                              bool sparse, bool invalidate_tlb) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    NVGPUBrokerFreeReq req = {
        .addr  = gpu_va,
        .size  = size,
        .flags = (sparse ? 1U : 0U) | (invalidate_tlb ? 2U : 0U),
    };
    if (remote_ring_ctrl_active(r) && !submit_failed(r) && remote_va_in_window(r, gpu_va, size)) {
        int rrc = remote_ctrl_via_ring(r, NVGPU_RING_OP_VA_UNBIND, &req, sizeof(req));
        if (rrc <= 0) return rrc;
    }
    return remote_rpc(r, NVGPU_BOP_VA_UNBIND, &req, sizeof(req), -1, NULL, 0, NULL, NULL) == 0 ? 0 : -1;
}

int nvgpu_vk_remote_tlb_invalidate(NVGPUContext *ctx) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (remote_ring_ctrl_active(r) && !submit_failed(r)) {
        int rrc = remote_ctrl_via_ring(r, NVGPU_RING_OP_TLB_INV, NULL, 0);
        if (rrc <= 0) return rrc;
    }
    return remote_rpc(r, NVGPU_BOP_TLB_INV, NULL, 0, -1, NULL, 0, NULL, NULL) == 0 ? 0 : -1;
}

int nvgpu_vk_remote_flush_binds(NVGPUContext *ctx) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!remote_ring_ctrl_active(r)) return 0;
    NVGPUSubmitRingHdr *hdr = (NVGPUSubmitRingHdr *)r->ring_cpu;
    uint32_t target = __atomic_load_n(&hdr->write_pos, __ATOMIC_ACQUIRE);
    uint32_t rp = __atomic_load_n(&hdr->read_pos, __ATOMIC_ACQUIRE);
    if ((int32_t)(rp - target) >= 0) return submit_failed(r) ? -1 : 0;

    uint64_t spin_dl = rem_now_ns() + 50000ULL;
    while ((int32_t)(rp - target) < 0) {
        if (__atomic_load_n(&hdr->consumer_closed, __ATOMIC_ACQUIRE) || submit_failed(r))
            return -1;
        if (rem_now_ns() < spin_dl) {
#if defined(__aarch64__)
            __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
            __asm__ volatile("pause" ::: "memory");
#endif
            rp = __atomic_load_n(&hdr->read_pos, __ATOMIC_ACQUIRE);
            continue;
        }
        if (__atomic_load_n(&hdr->consumer_sleeping, __ATOMIC_ACQUIRE)) {
            os_sync_wake_by_address_any(&hdr->write_pos, sizeof(uint32_t),
                                        OS_SYNC_WAKE_BY_ADDRESS_SHARED);
        }
        __atomic_fetch_add(&hdr->producer_waiting, 1U, __ATOMIC_SEQ_CST);
        rp = __atomic_load_n(&hdr->read_pos, __ATOMIC_ACQUIRE);
        if ((int32_t)(rp - target) < 0 &&
            !__atomic_load_n(&hdr->consumer_closed, __ATOMIC_ACQUIRE) && !submit_failed(r)) {
            struct pollfd peer = { .fd = r->sock, .events = POLLIN };
            if (poll(&peer, 1, 0) > 0 && (peer.revents & (POLLHUP | POLLERR | POLLNVAL))) {
                __atomic_fetch_sub(&hdr->producer_waiting, 1U, __ATOMIC_RELEASE);
                return -1;
            }
            os_sync_wait_on_address_with_timeout(
                &hdr->read_pos, rp, sizeof(uint32_t),
                OS_SYNC_WAIT_ON_ADDRESS_SHARED,
                OS_CLOCK_MACH_ABSOLUTE_TIME, 2000000ULL);
        }
        __atomic_fetch_sub(&hdr->producer_waiting, 1U, __ATOMIC_RELEASE);
        rp = __atomic_load_n(&hdr->read_pos, __ATOMIC_ACQUIRE);
    }
    return submit_failed(r) ? -1 : 0;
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
    if (!r || sem_id >= REMOTE_MAX_SEMS) return;
    if (r->sem_cpu) {
        volatile uint64_t *p = (volatile uint64_t *)(r->sem_cpu + (size_t)sem_id * REMOTE_SEM_STRIDE);
        __atomic_store_n((uint64_t *)p, value, __ATOMIC_RELEASE);
        __sync_synchronize();
        if (r->sem_size >= NVGPU_VK_IRQ_EPOCH_OFFSET + sizeof(uint32_t)) {
            uint32_t *epoch = (uint32_t *)(r->sem_cpu + NVGPU_VK_IRQ_EPOCH_OFFSET);
            __atomic_add_fetch(epoch, 1U, __ATOMIC_RELEASE);
            os_sync_wake_by_address_all(epoch, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_SHARED);
        }
        return;
    }
    NVGPUVkSemOp op = { .sem_id = sem_id, .value = value };
    remote_rpc(r, NVGPU_BOP_SEM_SIGNAL_CPU, &op, sizeof(op), -1, NULL, 0, NULL, NULL);
}

static bool rem_sems_satisfied(NVGPUVkRemoteCtx *r, const uint32_t *ids,
                               const uint64_t *vals, uint32_t count, bool wait_any) {
    if (count == 0) return true;
    if (count == 0) return 0;
    remote_ring_flush_if_staged(r);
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
    if (!r || submit_failed(r)) return -EIO;
    if (count == 0) return 0;
    if (!sem_ids || !values) return -EINVAL;
    if (count == 0) return 0;
    remote_ring_flush_if_staged(r);
    for (uint32_t i = 0; i < count; i++)
        if (sem_ids[i] >= REMOTE_MAX_SEMS) return -EINVAL;

    /* 100% LOCK-FREE wait straight on the zero-copy shared hardware semaphore
     * pool (r->sem_cpu). NEVER acquires r->rpc_lock and NEVER blocks the broker
     * socket, so dxvk-submit / vkd3d-proton / alloc threads run concurrently
     * with full CPU/GPU pipelining and zero 5 ms mutex stalls! */
    if (rem_sems_satisfied(r, sem_ids, values, count, wait_any)) return 0;
    if (timeout_ns == 0) return ETIMEDOUT;

    uint64_t start = rem_now_ns();
    uint64_t dl    = (timeout_ns > UINT64_MAX - start) ? UINT64_MAX : (start + timeout_ns);
    uint64_t spin  = start + 100000ULL; /* 100 us low-latency spin */
    if (spin > dl) spin = dl;
    while (rem_now_ns() < spin) {
        if (submit_failed(r)) return -EIO;
        if (rem_sems_satisfied(r, sem_ids, values, count, wait_any)) return 0;
#if defined(__aarch64__)
        __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
        __asm__ volatile("pause" ::: "memory");
#endif
    }

    /* Event-driven cross-process futex wait on the shared MSI-X epoch in sem_pool
     * (woken directly by nvgpu-brokerd's MSI-X non-stall interrupt callback!).
     * 250 us safety-net chunk guarantees prompt wakeup even when IRQs are coalesced. */
    uint32_t *irq_epoch = (r->sem_cpu && r->sem_size >= NVGPU_VK_IRQ_EPOCH_OFFSET + sizeof(uint32_t))
                          ? (uint32_t *)(r->sem_cpu + NVGPU_VK_IRQ_EPOCH_OFFSET)
                          : NULL;
    uint32_t *waiters = (irq_epoch && r->sem_size >= NVGPU_VK_SEM_WAITERS_OFFSET + sizeof(uint32_t))
                        ? (uint32_t *)(void *)(r->sem_cpu + NVGPU_VK_SEM_WAITERS_OFFSET)
                        : NULL;
    if (waiters)
        __atomic_fetch_add(waiters, 1U, __ATOMIC_ACQ_REL);
    int wret = 0;
    uint32_t sleep_us = 50;
    while (true) {
        uint32_t ep = irq_epoch ? __atomic_load_n(irq_epoch, __ATOMIC_ACQUIRE) : 0U;
        if (submit_failed(r)) { wret = -EIO; break; }
        if (rem_sems_satisfied(r, sem_ids, values, count, wait_any)) { wret = 0; break; }
        uint64_t now = rem_now_ns();
        if (now >= dl) { wret = ETIMEDOUT; break; }
        /* Never hang forever on an orphaned shared mapping after broker exit. */
        if (now - start >= 2000000ULL) {
            /* Darwin only reports stream hangup with a read or write
             * event registered. Leave any queued RPC response untouched. */
            struct pollfd peer = { .fd = r->sock, .events = POLLIN };
            if (poll(&peer, 1, 0) > 0 && (peer.revents & (POLLHUP | POLLERR | POLLNVAL))) {
                wret = -EIO;
                break;
            }
        }
        uint64_t rem_ns = dl - now;
        if (irq_epoch) {
            uint64_t wait_ns = (rem_ns < 250000ULL) ? rem_ns : 250000ULL;
            os_sync_wait_on_address_with_timeout(
                irq_epoch, ep, sizeof(uint32_t),
                OS_SYNC_WAIT_ON_ADDRESS_SHARED,
                OS_CLOCK_MACH_ABSOLUTE_TIME, wait_ns);
        } else {
            uint64_t rem_us = (rem_ns + 999ULL) / 1000ULL;
            uint32_t us = (rem_us < sleep_us) ? (uint32_t)rem_us : sleep_us;
            usleep(us);
            if (sleep_us < 400) sleep_us <<= 1;
        }
    }
    if (waiters)
        __atomic_fetch_sub(waiters, 1U, __ATOMIC_RELEASE);
    return wret;
}

int nvgpu_vk_remote_chan_create(NVGPUContext *ctx, uint32_t engines_mask, NVGPUVkChannel **out_chan) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    uint32_t chan_id = 0;
    if (remote_rpc(r, NVGPU_BOP_CHAN_CREATE, &engines_mask, sizeof(engines_mask), -1,
                   &chan_id, sizeof(chan_id), NULL, NULL) != 0 || chan_id == 0)
        return -1;
    if (chan_id < 256U) {
        const uint32_t clean_mask = engines_mask & ~NVGPU_VK_CHAN_FLAG_NO_L2_COH;
        r->chan_is_copy_only[chan_id] = (clean_mask == NVGPU_VK_ENG_COPY) ? 1U : 0U;
    }
    *out_chan = (NVGPUVkChannel *)(uintptr_t)chan_id;
    return 0;
}

void nvgpu_vk_remote_chan_destroy(NVGPUContext *ctx, NVGPUVkChannel *chan) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    uint32_t chan_id = (uint32_t)(uintptr_t)chan;
    if (chan_id == 0) return;
    remote_rpc(r, NVGPU_BOP_CHAN_DESTROY, &chan_id, sizeof(chan_id), -1, NULL, 0, NULL, NULL);
    uint32_t free_sem_id = UINT32_MAX;
    if (r->chan_sync_lock_init) pthread_mutex_lock(&r->chan_sync_lock);
    for (uint32_t i = 0; i < REMOTE_MAX_CHAN_SYNCS; i++) {
        if (r->chan_syncs[i].used && r->chan_syncs[i].chan_id == chan_id) {
            free_sem_id = r->chan_syncs[i].sem_id;
            r->chan_syncs[i] = (RemoteChanSync){0};
            break;
        }
    }
    if (r->chan_sync_lock_init) pthread_mutex_unlock(&r->chan_sync_lock);
    if (free_sem_id != UINT32_MAX) {
        nvgpu_vk_remote_sem_free(ctx, free_sem_id);
    }
}

/* Lock-free shared-memory submit ring producer (zero AF_UNIX syscalls and zero
 * r->rpc_lock contention on hot vkQueueSubmit and pipelined control-op paths).
 * Returns 0 on success, 1 if payload exceeds ring chunk size (caller falls back
 * to socket), -1 on error. */
static int remote_ring_enqueue(NVGPUVkRemoteCtx *r, uint32_t chan_id, uint32_t ctrl_op,
                               const NVGPUVkSemOp *waits, uint32_t wait_count,
                               const NVGPUGpfifoEntry *execs, uint32_t exec_count,
                               const NVGPUVkSemOp *signals, uint32_t signal_count,
                               const void *ctrl_payload, uint32_t ctrl_bytes) {
    NVGPUSubmitRingHdr *hdr = (NVGPUSubmitRingHdr *)r->ring_cpu;
    const uint32_t data_size = hdr->data_size;
    const uint32_t mask = data_size - 1U;
    uint64_t wait_b = (chan_id != 0U) ? (uint64_t)wait_count * sizeof(NVGPUVkSemOp) : 0ULL;
    uint64_t exec_b = (chan_id != 0U) ? (uint64_t)exec_count * sizeof(NVGPUGpfifoEntry) : 0ULL;
    uint64_t sig_b  = (chan_id != 0U) ? (uint64_t)signal_count * sizeof(NVGPUVkSemOp) : 0ULL;
    uint64_t pay_b  = (chan_id != 0U) ? (wait_b + exec_b + sig_b) : (uint64_t)ctrl_bytes;
    uint64_t rec_b64 = (sizeof(NVGPUSubmitRingRec) + pay_b + 7ULL) & ~7ULL;
    if (rec_b64 > (uint64_t)(data_size >> 1))
        return 1; /* Fall back to socket for oversized >128 KB submit */
    uint32_t rec_bytes = (uint32_t)rec_b64;

    pthread_mutex_lock(&r->submit_ring_lock);
    if (__atomic_load_n(&hdr->consumer_closed, __ATOMIC_ACQUIRE) || submit_failed(r)) {
        pthread_mutex_unlock(&r->submit_ring_lock);
        return -1;
    }

    uint32_t wp = r->ring_has_staged ? r->ring_staged_wp
                                     : __atomic_load_n(&hdr->write_pos, __ATOMIC_RELAXED);
    uint32_t off = wp & mask;
    uint32_t tail_room = data_size - off;
    uint32_t pad_bytes = (tail_room < rec_bytes) ? tail_room : 0U;
    uint32_t post_tail = (pad_bytes > 0U) ? data_size : tail_room;
    uint32_t rem = post_tail - rec_bytes;
    if (rem > 0U && rem < sizeof(NVGPUSubmitRingRec)) {
        /* Absorb 8 or 16 trailing bytes so wp normally never leaves tail_room < 24. */
        rec_bytes += rem;
    }
    uint32_t need = pad_bytes + rec_bytes;

    /* Wait for ring space if backpressured (rare with 256 KB ring) */
    uint32_t rp = __atomic_load_n(&hdr->read_pos, __ATOMIC_ACQUIRE);
    if (data_size - (wp - rp) < need) {
        /* Flush staged records first so the broker can drain and we never deadlock! */
        remote_ring_flush_locked(r);
        uint64_t start = rem_now_ns();
        uint64_t spin_dl = start + 50000ULL;
        while (data_size - (wp - rp) < need) {
            if (__atomic_load_n(&hdr->consumer_closed, __ATOMIC_ACQUIRE) || submit_failed(r)) {
                pthread_mutex_unlock(&r->submit_ring_lock);
                return -1;
            }
            if (rem_now_ns() < spin_dl) {
#if defined(__aarch64__)
                __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
                __asm__ volatile("pause" ::: "memory");
#endif
                rp = __atomic_load_n(&hdr->read_pos, __ATOMIC_ACQUIRE);
                continue;
            }
            /* Wake consumer if sleeping, then sleep on read_pos */
            if (__atomic_load_n(&hdr->consumer_sleeping, __ATOMIC_ACQUIRE)) {
                os_sync_wake_by_address_any(&hdr->write_pos, sizeof(uint32_t),
                                            OS_SYNC_WAKE_BY_ADDRESS_SHARED);
            }
            __atomic_fetch_add(&hdr->producer_waiting, 1U, __ATOMIC_SEQ_CST);
            rp = __atomic_load_n(&hdr->read_pos, __ATOMIC_ACQUIRE);
            if (data_size - (wp - rp) < need &&
                !__atomic_load_n(&hdr->consumer_closed, __ATOMIC_ACQUIRE) && !submit_failed(r)) {
                struct pollfd peer = { .fd = r->sock, .events = POLLIN };
                if (poll(&peer, 1, 0) > 0 && (peer.revents & (POLLHUP | POLLERR | POLLNVAL))) {
                    __atomic_fetch_sub(&hdr->producer_waiting, 1U, __ATOMIC_RELEASE);
                    pthread_mutex_unlock(&r->submit_ring_lock);
                    return -1;
                }
                os_sync_wait_on_address_with_timeout(
                    &hdr->read_pos, rp, sizeof(uint32_t),
                    OS_SYNC_WAIT_ON_ADDRESS_SHARED,
                    OS_CLOCK_MACH_ABSOLUTE_TIME, 2000000ULL);
            }
            __atomic_fetch_sub(&hdr->producer_waiting, 1U, __ATOMIC_RELEASE);
            rp = __atomic_load_n(&hdr->read_pos, __ATOMIC_ACQUIRE);
        }
    }

    uint8_t *ring_data = r->ring_cpu + NVGPU_SUBMIT_RING_HDR_BYTES;
    if (pad_bytes > 0U) {
        NVGPUSubmitRingRec pad_rec = {
            .rec_bytes    = pad_bytes,
            .chan_id      = 0U,
            .wait_count   = 0U,
            .exec_count   = 0U,
            .signal_count = 0U,
            .pad          = NVGPU_RING_OP_PAD,
        };
        /* A short tail (< sizeof(pad_rec)) is implicit padding published together
         * with the record at offset 0; never write beyond the ring data mapping. */
        if (pad_bytes >= sizeof(pad_rec))
            memcpy(ring_data + off, &pad_rec, sizeof(pad_rec));
        off = 0U;
    }

    NVGPUSubmitRingRec rec = {
        .rec_bytes    = rec_bytes,
        .chan_id      = chan_id,
        .wait_count   = (chan_id != 0U) ? wait_count : ctrl_bytes,
        .exec_count   = (chan_id != 0U) ? exec_count : 0U,
        .signal_count = (chan_id != 0U) ? signal_count : 0U,
        .pad          = (chan_id != 0U) ? 0U : ctrl_op,
    };
    memcpy(ring_data + off, &rec, sizeof(rec));
    uint8_t *dst = ring_data + off + sizeof(rec);
    if (chan_id != 0U) {
        if (wait_count)   { memcpy(dst, waits,   (size_t)wait_b); dst += wait_b; }
        if (exec_count)   { memcpy(dst, execs,   (size_t)exec_b); dst += exec_b; }
        if (signal_count) { memcpy(dst, signals, (size_t)sig_b);  }
    } else if (ctrl_bytes > 0U && ctrl_payload) {
        memcpy(dst, ctrl_payload, (size_t)ctrl_bytes);
    }

    r->ring_staged_wp = wp + need;
    __atomic_store_n(&r->ring_has_staged, true, __ATOMIC_RELEASE);
    if (!(r->opt_batch_ring && r->ring_batch_depth > 0U && chan_id != 0U)) {
        remote_ring_flush_locked(r);
    }

    pthread_mutex_unlock(&r->submit_ring_lock);
    return submit_failed(r) ? -1 : 0;
}

void nvgpu_vk_remote_ring_batch_begin(NVGPUContext *ctx) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r || !r->opt_batch_ring || !r->ring_cpu || !r->submit_ring_lock_init)
        return;
    pthread_mutex_lock(&r->submit_ring_lock);
    r->ring_batch_depth++;
    pthread_mutex_unlock(&r->submit_ring_lock);
}

void nvgpu_vk_remote_ring_batch_end(NVGPUContext *ctx) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r || !r->opt_batch_ring || !r->ring_cpu || !r->submit_ring_lock_init)
        return;
    pthread_mutex_lock(&r->submit_ring_lock);
    if (r->ring_batch_depth > 0U) {
        r->ring_batch_depth--;
        if (r->ring_batch_depth == 0U)
            remote_ring_flush_locked(r);
    }
    pthread_mutex_unlock(&r->submit_ring_lock);
}

void nvgpu_vk_remote_bar1_adjust_direct(NVGPUContext *ctx, int32_t delta) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r || delta == 0) return;
    __atomic_fetch_add(&r->bar1_direct_allocs, delta, __ATOMIC_RELEASE);
}

void nvgpu_vk_remote_bar1_mark_dirty(NVGPUContext *ctx) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r) return;
    __atomic_store_n(&r->bar1_dirty, 1U, __ATOMIC_RELEASE);
}

static int remote_submit_via_ring(NVGPUVkRemoteCtx *r, uint32_t chan_id,
                                  const NVGPUVkSemOp *waits, uint32_t wait_count,
                                  const NVGPUGpfifoEntry *execs, uint32_t exec_count,
                                  const NVGPUVkSemOp *signals, uint32_t signal_count) {
    return remote_ring_enqueue(r, chan_id, 0U, waits, wait_count,
                               execs, exec_count, signals, signal_count, NULL, 0U);
}

static int remote_ctrl_via_ring(NVGPUVkRemoteCtx *r, uint32_t ctrl_op,
                                const void *payload, uint32_t payload_bytes) {
    if (!remote_ring_ctrl_active(r)) return 1;
    return remote_ring_enqueue(r, 0U, ctrl_op, NULL, 0U, NULL, 0U, NULL, 0U,
                               payload, payload_bytes);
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
    if (!r || !chan_id || submit_failed(r) || req_sz > (16U << 20)) return -1;

    /* Flush Apple Silicon's write-combining buffers and drain the USB4/PCIe posted-write
     * queue via a BAR1 readback only when this submit can actually consume direct WC BAR1
     * CPU writes (skips copy-only COPY5 GART->VRAM uploads and shadowed BAR1 allocations). */
    const bool is_copy_only = (chan_id < 256U && r->chan_is_copy_only[chan_id] != 0U);
    const bool need_bar1_flush =
        r->bar1_mapped &&
        (r->opt_lazy_bar1_flush
            ? (!is_copy_only &&
               (__atomic_load_n(&r->bar1_direct_allocs, __ATOMIC_ACQUIRE) > 0 ||
                __atomic_exchange_n(&r->bar1_dirty, 0U, __ATOMIC_ACQ_REL) != 0U))
            : (__atomic_load_n(&r->bar1_active_allocs, __ATOMIC_ACQUIRE) > 0));
    if (need_bar1_flush) {
        __sync_synchronize();
        uint64_t foff = __atomic_load_n(&r->bar1_flush_off, __ATOMIC_RELAXED);
        if (foff + 4ULL <= r->bar1_size) {
            (void)*(volatile const uint32_t *)(r->bar1_cpu + foff);
            __sync_synchronize();
        }
    }

    /* Fast path: lock-free shared-memory submit ring (zero AF_UNIX syscalls) */
    if (!r->sync_submit && r->ring_cpu != NULL) {
        int rrc = remote_submit_via_ring(r, chan_id, waits, wait_count,
                                         execs, exec_count, signals, signal_count);
        if (rrc <= 0)
            return rrc;
        /* rrc == 1: payload > 128 KB; fall through to socket path */
    }

    _Alignas(uint64_t) uint8_t stack_buf[4096];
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

    int st = 0;
    if (!r->sync_submit) {
        /* Pipelined fire-and-forget submit on strictly-ordered AF_UNIX SOCK_STREAM:
         * eliminates ~40 us per-submit RPC round-trip stall while preserving strict FIFO
         * ordering relative to all subsequent synchronous RPCs (ALLOC/VA_BIND/SYNC). */
        pthread_mutex_lock(&r->rpc_lock);
        NVGPUBrokerHdr sh = {
            .magic       = NVGPU_BROKER_MAGIC,
            .op          = NVGPU_BOP_CHAN_SUBMIT_ASYNC,
            .payload_len = (uint32_t)req_sz,
            .status      = 0,
        };
        st = (broker_send_msg(r->sock, &sh, buf, -1) == 0) ? 0 : -EIO;
        pthread_mutex_unlock(&r->rpc_lock);
    } else {
        st = remote_rpc(r, NVGPU_BOP_CHAN_SUBMIT, buf, (uint32_t)req_sz, -1, NULL, 0, NULL, NULL);
    }
    if (buf != stack_buf) free(buf);
    return (st == 0 && !submit_failed(r)) ? 0 : -1;
}

int nvgpu_vk_remote_chan_sync(NVGPUContext *ctx, NVGPUVkChannel *chan, uint32_t timeout_ms) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    uint32_t chan_id = (uint32_t)(uintptr_t)chan;
    if (!r || !chan_id || submit_failed(r)) return -1;
    remote_ring_flush_if_staged(r);

    if (remote_ring_ctrl_active(r) && r->sem_cpu != NULL && r->chan_sync_lock_init) {
        int slot = -1;
        uint32_t sem_id = UINT32_MAX;
        uint64_t target = 0ULL;
        pthread_mutex_lock(&r->chan_sync_lock);
        for (uint32_t i = 0; i < REMOTE_MAX_CHAN_SYNCS; i++) {
            if (r->chan_syncs[i].used && r->chan_syncs[i].chan_id == chan_id) {
                slot = (int)i;
                sem_id = r->chan_syncs[i].sem_id;
                break;
            }
        }
        pthread_mutex_unlock(&r->chan_sync_lock);

        if (slot < 0) {
            NVGPUVkSem s = {0};
            if (nvgpu_vk_remote_sem_alloc(ctx, 0ULL, &s) == 0) {
                pthread_mutex_lock(&r->chan_sync_lock);
                for (uint32_t i = 0; i < REMOTE_MAX_CHAN_SYNCS; i++) {
                    if (r->chan_syncs[i].used && r->chan_syncs[i].chan_id == chan_id) {
                        slot = (int)i;
                        sem_id = r->chan_syncs[i].sem_id;
                        break;
                    }
                }
                if (slot < 0) {
                    for (uint32_t i = 0; i < REMOTE_MAX_CHAN_SYNCS; i++) {
                        if (!r->chan_syncs[i].used) {
                            r->chan_syncs[i] = (RemoteChanSync){
                                .used = true, .chan_id = chan_id, .sem_id = s.id, .seq = 0ULL
                            };
                            slot = (int)i;
                            sem_id = s.id;
                            break;
                        }
                    }
                }
                pthread_mutex_unlock(&r->chan_sync_lock);
                if (slot < 0 || sem_id != s.id) {
                    nvgpu_vk_remote_sem_free(ctx, s.id);
                }
            }
        }

        if (slot >= 0 && sem_id != UINT32_MAX) {
            pthread_mutex_lock(&r->chan_sync_lock);
            int sub_rc = -1;
            if (r->chan_syncs[slot].used && r->chan_syncs[slot].chan_id == chan_id &&
                r->chan_syncs[slot].sem_id == sem_id) {
                target = ++r->chan_syncs[slot].seq;
                NVGPUVkSemOp sig = { .sem_id = sem_id, .value = target };
                sub_rc = nvgpu_vk_remote_chan_submit(ctx, chan, NULL, 0, NULL, 0, &sig, 1);
            }
            pthread_mutex_unlock(&r->chan_sync_lock);
            if (sub_rc == 0) {
                uint64_t tns = (timeout_ms >= 10000U) ? (10000ULL * 1000000ULL)
                                                      : ((uint64_t)timeout_ms * 1000000ULL);
                int wrc = nvgpu_vk_remote_sem_wait(ctx, &sem_id, &target, 1, false, tns);
                if (wrc == 0) return 0;
                if (wrc < 0) return -1;
                /* Fall through to RPC CHAN_SYNC on timeout so hang logging & lease revocation run */
            } else {
                return -1;
            }
        }
    }

    NVGPUBrokerChanSyncReq req = { .chan_id = chan_id, .timeout_ms = timeout_ms };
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
    pthread_mutex_lock(&r->slab_lock);
    if (remote_rpc(r, NVGPU_BOP_MEM_IMPORT, NULL, 0, fd, &resp, sizeof(resp), NULL, &slab_fd) != 0) {
        pthread_mutex_unlock(&r->slab_lock);
        if (slab_fd >= 0) close(slab_fd);
        return -1;
    }
    void *cpu = NULL;
    if (resp.is_gart) {
        cpu = remote_map_slab_locked(r, resp.slab_id, resp.slab_size, resp.slab_off,
                                     resp.size, slab_fd);
        if (cpu) {
            remote_track_gart_alloc_locked(r, resp.phys_or_iova, resp.size, resp.export_id,
                                           resp.slab_id, resp.slab_off, resp.slab_size);
        }
    } else if (slab_fd >= 0) {
        close(slab_fd);
    }

    pthread_mutex_unlock(&r->slab_lock);
    if (resp.is_gart && !cpu) {
        NVGPUVkImportedMem failed = { .export_id = resp.export_id };
        nvgpu_vk_remote_mem_release_imported(ctx, &failed);
        return -1;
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
    pthread_mutex_lock(&r->slab_lock);
    remote_untrack_gart_alloc_locked(r, 0, mem->export_id);
    pthread_mutex_unlock(&r->slab_lock);
    uint64_t eid = mem->export_id;
    remote_rpc(r, NVGPU_BOP_MEM_RELEASE_EXT, &eid, sizeof(eid), -1, NULL, 0, NULL, NULL);
}

int nvgpu_vk_remote_export_gart_shm(NVGPUContext *ctx, uint64_t iova,
                                    uint32_t *out_slab_id, uint64_t *out_slab_off,
                                    uint64_t *out_slab_size, int *out_dup_fd) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r) return -EINVAL;
    if (out_dup_fd) *out_dup_fd = -1;

    pthread_mutex_lock(&r->slab_lock);
    int rc = -ENOENT;
    for (size_t i = 0; i < r->gart_alloc_count; i++) {
        const RemoteGartAlloc *a = &r->gart_allocs[i];
        if (a->iova == iova) {
            if (a->slab_id >= REMOTE_MAX_SLABS || !r->slabs[a->slab_id].mapped ||
                r->slabs[a->slab_id].fd < 0) {
                rc = -ENOENT;
                break;
            }
            if (out_dup_fd) {
                int dfd = dup(r->slabs[a->slab_id].fd);
                if (dfd < 0) {
                    rc = -errno;
                    break;
                }
                fcntl(dfd, F_SETFD, FD_CLOEXEC);
                *out_dup_fd = dfd;
            }
            if (out_slab_id)   *out_slab_id   = a->slab_id;
            if (out_slab_off)  *out_slab_off  = a->slab_off;
            if (out_slab_size) *out_slab_size = a->slab_size;
            rc = 0;
            break;
        }
    }
    pthread_mutex_unlock(&r->slab_lock);
    return rc;
}

int nvgpu_vk_remote_get_bar1_offset(NVGPUContext *ctx, const void *bar1_cpu_ptr,
                                    uint64_t *out_bar1_off) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r || !bar1_cpu_ptr || !out_bar1_off) return -EINVAL;
    pthread_mutex_lock(&r->slab_lock);
    if (!r->bar1_mapped || !r->bar1_cpu) {
        pthread_mutex_unlock(&r->slab_lock);
        return -ENOENT;
    }
    uintptr_t base = (uintptr_t)r->bar1_cpu;
    uintptr_t addr = (uintptr_t)bar1_cpu_ptr;
    if (addr < base || addr >= base + r->bar1_size) {
        pthread_mutex_unlock(&r->slab_lock);
        return -ENOENT;
    }
    *out_bar1_off = (uint64_t)(addr - base);
    pthread_mutex_unlock(&r->slab_lock);
    return 0;
}

int nvgpu_vk_remote_dup_sem_pool_fd(NVGPUContext *ctx, uint64_t *out_sem_size) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r) return -EINVAL;
    if (r->sem_fd < 0 || r->sem_size == 0) return -ENOTSUP;
    int dfd = dup(r->sem_fd);
    if (dfd < 0) return -errno;
    fcntl(dfd, F_SETFD, FD_CLOEXEC);
    if (out_sem_size) *out_sem_size = r->sem_size;
    return dfd;
}

static bool remote_ensure_bar1_mapped(NVGPUVkRemoteCtx *r) {
    pthread_mutex_lock(&r->slab_lock);
    if (r->bar1_tried) {
        bool ok = r->bar1_mapped;
        pthread_mutex_unlock(&r->slab_lock);
        return ok;
    }
    r->bar1_tried = true;
    const char *nb = getenv("NVGPU_NO_BAR1");
    bool bar1_disabled = (nb && nb[0] != '\0' && nb[0] != '0');
    if (remote_bar1_enabled() && !bar1_disabled && nvgpu_open(&r->bar1_client, 0) == 0) {
        void *ptr = NULL;
        size_t sz = 0;
        if (nvgpu_map_bar(&r->bar1_client, 1, /* write_combine */ true, &ptr, &sz) == 0 &&
            ptr && sz >= (256ULL << 20)) {
            r->bar1_cpu    = (volatile uint8_t *)ptr;
            r->bar1_size   = sz;
            r->bar1_mapped = true;
        } else {
            nvgpu_close(&r->bar1_client);
        }
    }
    bool ok = r->bar1_mapped;
    pthread_mutex_unlock(&r->slab_lock);
    return ok;
}

int nvgpu_vk_remote_alloc_bar1(NVGPUContext *ctx, uint64_t size, uint64_t align,
                               uint64_t *out_vram_pa, void **out_cpu_ptr) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r || !out_vram_pa || !out_cpu_ptr || size == 0) return -1;
    if (!remote_ensure_bar1_mapped(r)) return -1;

    NVGPUBrokerAllocReq req = { .size = size, .align = align };
    NVGPUBrokerBar1AllocResp resp;
    if (remote_rpc(r, NVGPU_BOP_BAR1_ALLOC, &req, sizeof(req), -1,
                   &resp, sizeof(resp), NULL, NULL) != 0) {
        return -1;
    }
    if (resp.bar1_off + resp.size > r->bar1_size) {
        nvgpu_vk_remote_free_bar1(ctx, resp.vram_pa, resp.size);
        return -1;
    }
    __atomic_store_n(&r->cached_vram_used_ns, 0ULL, __ATOMIC_RELEASE);
    __atomic_store_n(&r->bar1_flush_off, resp.bar1_off, __ATOMIC_RELEASE);
    __atomic_add_fetch(&r->bar1_active_allocs, 1U, __ATOMIC_RELEASE);
    __atomic_add_fetch(&r->bar1_direct_allocs, 1, __ATOMIC_RELEASE);
    *out_vram_pa = resp.vram_pa;
    *out_cpu_ptr = (void *)(r->bar1_cpu + resp.bar1_off);
    return 0;
}

void nvgpu_vk_remote_free_bar1(NVGPUContext *ctx, uint64_t vram_pa, uint64_t size) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r || vram_pa == 0) return;
    uint32_t prev = __atomic_load_n(&r->bar1_active_allocs, __ATOMIC_RELAXED);
    while (prev > 0 && !__atomic_compare_exchange_n(&r->bar1_active_allocs, &prev, prev - 1U,
                                                    false, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
    }
    int32_t dprev = __atomic_load_n(&r->bar1_direct_allocs, __ATOMIC_RELAXED);
    while (dprev > 0 && !__atomic_compare_exchange_n(&r->bar1_direct_allocs, &dprev, dprev - 1,
                                                     false, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
    }
    /* Fall back to permanently-mapped slot 0 so submit flush never reads a freed slot */
    __atomic_store_n(&r->bar1_flush_off, 0ULL, __ATOMIC_RELEASE);
    NVGPUBrokerFreeReq req = { .addr = vram_pa, .size = size };
    if (remote_ring_ctrl_active(r) && !submit_failed(r) &&
        remote_ctrl_via_ring(r, NVGPU_RING_OP_BAR1_FREE, &req, sizeof(req)) == 0) {
        __atomic_store_n(&r->cached_vram_used_ns, 0ULL, __ATOMIC_RELEASE);
        return;
    }
    remote_rpc(r, NVGPU_BOP_BAR1_FREE, &req, sizeof(req), -1, NULL, 0, NULL, NULL);
    __atomic_store_n(&r->cached_vram_used_ns, 0ULL, __ATOMIC_RELEASE);
}

int nvgpu_vk_remote_disp_probe(NVGPUContext *ctx, NVGPUDisplayInfo *out_info) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r || !out_info) return -1;
    memset(out_info, 0, sizeof(*out_info));
    return remote_rpc(r, NVGPU_BOP_DISP_PROBE, NULL, 0, -1,
                      out_info, sizeof(*out_info), NULL, NULL) == 0 ? 0 : -1;
}

int nvgpu_vk_remote_disp_modeset(NVGPUContext *ctx, uint32_t display_id, uint32_t mode_index) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r) return -EINVAL;
    NVGPUBrokerDispModesetReq req = {
        .display_id = display_id,
        .mode_index = mode_index,
    };
    return remote_rpc(r, NVGPU_BOP_DISP_MODESET, &req, sizeof(req), -1,
                      NULL, 0, NULL, NULL);
}

int nvgpu_vk_remote_disp_flip(NVGPUContext *ctx, const NVGPUDisplayFlipParams *flip,
                              uint32_t wait_sem_id, uint64_t wait_sem_val,
                              uint64_t *out_flip_seq) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r || !flip) return -EINVAL;
    NVGPUBrokerDispFlipReq req;
    memset(&req, 0, sizeof(req));
    req.flip         = *flip;
    req.wait_sem_id  = wait_sem_id;
    req.wait_sem_val = wait_sem_val;
    NVGPUBrokerDispFlipResp resp = { 0 };
    int rc = remote_rpc(r, NVGPU_BOP_DISP_FLIP, &req, sizeof(req), -1,
                        &resp, sizeof(resp), NULL, NULL);
    if (rc == 0 && out_flip_seq) *out_flip_seq = resp.flip_seq;
    return rc;
}

int nvgpu_vk_remote_disp_wait_flip(NVGPUContext *ctx, uint32_t display_id,
                                   uint64_t flip_seq, uint64_t timeout_ns) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r) return -EINVAL;
    NVGPUBrokerDispWaitFlipReq req = {
        .display_id = display_id,
        .flip_seq   = flip_seq,
        .timeout_ns = timeout_ns,
    };
    return remote_rpc(r, NVGPU_BOP_DISP_WAIT_FLIP, &req, sizeof(req), -1,
                      NULL, 0, NULL, NULL);
}

int nvgpu_vk_remote_disp_scanout(NVGPUContext *ctx, uint32_t display_id,
                                 uint64_t vram_pa, uint32_t width, uint32_t height,
                                 uint32_t stride_bytes) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r) return -1;
    NVGPUBrokerDispScanoutReq req = {
        .vram_pa      = vram_pa,
        .display_id   = display_id,
        .width        = width,
        .height       = height,
        .stride_bytes = stride_bytes,
    };
    return remote_rpc(r, NVGPU_BOP_DISP_SCANOUT, &req, sizeof(req), -1,
                      NULL, 0, NULL, NULL) == 0 ? 0 : -1;
}

int nvgpu_vk_remote_disp_set_vrr(NVGPUContext *ctx, const NVGPUDisplayVrrConfig *cfg) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r || !cfg) return -1;
    NVGPUBrokerDispVrrReq req = {
        .display_id     = cfg->display_id,
        .enable         = cfg->enable ? 1U : 0U,
        .min_refresh_hz = cfg->min_refresh_hz,
        .max_refresh_hz = cfg->max_refresh_hz,
    };
    return remote_rpc(r, NVGPU_BOP_DISP_SET_VRR, &req, sizeof(req), -1,
                      NULL, 0, NULL, NULL) == 0 ? 0 : -1;
}

int nvgpu_vk_remote_disp_set_hdr10_metadata(NVGPUContext *ctx, const NVGPUDisplayHdr10Metadata *meta) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r || !meta) return -1;
    NVGPUBrokerDispHdrReq req;
    memset(&req, 0, sizeof(req));
    req.display_id        = meta->display_id;
    req.enable            = meta->enable ? 1U : 0U;
    req.eotf              = meta->eotf;
    req.bt2020            = meta->bt2020 ? 1U : 0U;
    memcpy(req.primaries_x, meta->primaries_x, sizeof(req.primaries_x));
    memcpy(req.primaries_y, meta->primaries_y, sizeof(req.primaries_y));
    req.white_x           = meta->white_x;
    req.white_y           = meta->white_y;
    req.max_mastering_lum = meta->max_mastering_lum;
    req.min_mastering_lum = meta->min_mastering_lum;
    req.max_cll           = meta->max_cll;
    req.max_fall          = meta->max_fall;
    return remote_rpc(r, NVGPU_BOP_DISP_SET_HDR_METADATA, &req, sizeof(req), -1,
                      NULL, 0, NULL, NULL) == 0 ? 0 : -1;
}

int nvgpu_vk_remote_disp_set_cursor(NVGPUContext *ctx, const NVGPUDisplayCursorParams *cursor) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)ctx;
    if (!r || !cursor) return -1;
    NVGPUBrokerDispCursorReq req = { .cursor = *cursor };
    return remote_rpc(r, NVGPU_BOP_DISP_SET_CURSOR, &req, sizeof(req), -1,
                      NULL, 0, NULL, NULL);
}
