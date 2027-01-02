/*
 * nvgpu_vk.c
 *
 * Native macOS Blackwell (GB205 / RTX 5070) Vulkan KMD bridge inside
 * libnvgpu_compute.dylib for Mesa NVK (`nvkmd_nvgpu`).
 */

#include "nvgpu_vk.h"
#include "nvgpu_internal.h"
#include "nvgpu_profile.h"
#include "nvgpu_broker_proto.h"
#include "nvgpu_vk_remote.h"

#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <os/os_sync_wait_on_address.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <time.h>
#include <unistd.h>

/* =========================================================================
 * Blackwell BAR0 Interrupt & Host Semaphore Constants (verified 620.85.02)
 * ========================================================================= */
#define REG_NV_VF_CPU_INTR_LEAF(i)           (0x00B81000U + (i) * 4U)
#define REG_NV_VF_CPU_INTR_LEAF_EN_SET(i)    (0x00B81200U + (i) * 4U)
#define REG_NV_VF_CPU_INTR_LEAF_EN_CLEAR(i)  (0x00B81400U + (i) * 4U)
#define REG_NV_VF_CPU_INTR_TOP(i)            (0x00B81600U + (i) * 4U)
#define REG_NV_VF_CPU_INTR_TOP_EN_SET(i)     (0x00B81608U + (i) * 4U)
#define REG_NV_VF_CPU_INTR_TOP_EN_CLEAR(i)   (0x00B81610U + (i) * 4U)

/* Host Channel (NVCA6F / NVC56F) Methods */
#define HOST_NON_STALL_INTERRUPT             0x0020U
#define HOST_SEM_ADDR_LO                     0x005CU
#define HOST_SEM_ADDR_HI                     0x0060U
#define HOST_SEM_PAYLOAD_LO                  0x0064U
#define HOST_SEM_PAYLOAD_HI                  0x0068U
#define HOST_SEM_EXECUTE                     0x006CU

/* NVC56F_SEM_EXECUTE flags */
#define SEM_EXEC_OP_RELEASE                  0x00000001U
#define SEM_EXEC_OP_ACQ_STRICT_GEQ           0x00000002U
#define SEM_EXEC_ACQ_SWITCH_TSG_EN           (1U << 12)
#define SEM_EXEC_RELEASE_WFI_EN              (1U << 20)
#define SEM_EXEC_PAYLOAD_64BIT               (1U << 24)

/* Pinned GART budget is shared by all clients (~1,974 MB free in 2 GB DART window after GSP) */
#define NVGPU_VK_GART_SLAB_DEFAULT_BYTES     (32ULL * 1024ULL * 1024ULL)
#define NVGPU_VK_GART_SMALL_THRESHOLD_BYTES  (1ULL * 1024ULL * 1024ULL)
#define NVGPU_VK_GART_MAX_SLABS              64U
#define NVGPU_VK_GART_BUDGET_BYTES           (1920ULL * 1024ULL * 1024ULL)
#define NVGPU_VK_GART_MIN_ALIGN_BYTES        16384ULL /* Apple Silicon 16 KB VM page size */

/* Persistent 64-bit Hardware Timeline Semaphore Pool (1 MB DART slab = 65,536 semaphores) */
#define NVGPU_VK_MAX_SEMS                    65536U
#define NVGPU_VK_SEM_STRIDE                  16U /* 16-byte aligned for 64-bit + timestamp */
#define NVGPU_VK_SEM_POOL_BYTES              (NVGPU_VK_MAX_SEMS * NVGPU_VK_SEM_STRIDE) /* 1 MB */

/* In-process refcounted persistent NVGPUContext singleton (avoids GSP cold-boot per VkDevice) */
static pthread_mutex_t g_vk_singleton_lock = PTHREAD_MUTEX_INITIALIZER;
static NVGPUContext   *g_vk_singleton_ctx  = NULL;
static uint32_t        g_vk_singleton_refs = 0;
static int             g_vk_hw_lock_fd     = -1;
static bool            g_vk_atexit_reg     = false;

static int vk_acquire_hw_lock(void) {
    char lock_path[128];
    snprintf(lock_path, sizeof(lock_path), "/tmp/nvgpu_broker_%u.lock", (unsigned)getuid());
    int fd = open(lock_path, O_RDWR | O_CREAT | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    if (flock(fd, LOCK_EX | LOCK_NB) != 0) {
        int err = errno;
        close(fd);
        errno = err;
        return -1;
    }
    return fd;
}

static void vk_singleton_atexit(void) {
    pthread_mutex_lock(&g_vk_singleton_lock);
    NVGPUContext *ctx = g_vk_singleton_ctx;
    int lock_fd = g_vk_hw_lock_fd;
    g_vk_singleton_ctx = NULL;
    g_vk_singleton_refs = 0;
    g_vk_hw_lock_fd = -1;
    pthread_mutex_unlock(&g_vk_singleton_lock);
    if (ctx) {
        nvgpu_ctx_destroy(ctx);
    }
    if (lock_fd >= 0) {
        close(lock_fd);
    }
}

#define NVGPU_VK_MAX_EXPORTS                 1024U
#define NVGPU_VK_BAR1_MAX_PD0                32U   /* Up to 32 x 512 MB = 16 GB BAR1 */
#define NVGPU_VK_BAR1_BASE_SLOT              4U    /* Start at BAR1 offset 8 MB (PD0 scan: only slot 0 used by GSP) */
#define NVGPU_VK_BAR1_TOP_GUARD_SLOTS        4U    /* Reserve top 8 MB for self-test & safety guard */

typedef struct GartSlab {
    NVGPUDMABuffer dma;
    uint64_t       iova;        /* Synthetic key (0xF000000000000000 | slab_idx<<32) */
    uint8_t       *cpu;
    uint64_t       size;
    int            shm_fd;      /* POSIX shm FD for zero-copy multi-process sharing (-1 if kernel DMA) */
    bool           is_pinned_shm;
    bool           is_small_slab; /* Segregate <1 MB allocs so small buffers never pin 32 MB large slabs */
    uint32_t       gen;         /* Generation counter incremented on idle reclaim/reuse */
} GartSlab;

typedef struct GartFreeRange {
    uint64_t iova;
    uint64_t size;
} GartFreeRange;

typedef struct ExportObserver {
    int fd;
    uint64_t id;
    struct ExportObserver *next;
} ExportObserver;

typedef struct ExportedMemEntry {
    bool pending_free, bar1;
    uint64_t free_size;
    bool     in_use;
    uint64_t export_id;
    uint64_t phys_or_iova;
    uint64_t size;
    uint32_t slab_id;
    uint64_t slab_off;
    uint64_t slab_size;
    bool     is_gart;
    uint32_t refcount;
} ExportedMemEntry;

#define NVGPU_VK_BAR1_SUBBLOCK_BYTES (64ULL * 1024ULL) /* 64 KB sub-allocation quantum */
#define NVGPU_VK_BAR1_SUPER_SLOTS    8U                /* 8 x 2 MB = 16 MB contiguous BAR1 super-slab */
#define NVGPU_VK_BAR1_SUPER_BLOCKS   (NVGPU_VK_BAR1_SUPER_SLOTS * 32U) /* 256 x 64 KB blocks */

typedef struct Bar1Slot {
    bool     in_use;
    bool     is_subpool;
    uint32_t sub_total_blocks;                       /* num_slots * 32 (up to 256) */
    uint64_t sub_bitmap[4];                          /* bit b = 1 => 64 KB block b allocated */
    uint16_t sub_blocks[NVGPU_VK_BAR1_SUPER_BLOCKS]; /* start block b => contiguous 64 KB count */
    uint64_t vram_pa;
    uint64_t size;
    uint32_t num_slots;                              /* >0 on head slot only; 0 on tail slots */
} Bar1Slot;

typedef struct VkSemDiagRec {
    uint32_t sem_id;
    uint64_t value;
    uint64_t submit_seq;
} VkSemDiagRec;

struct NVGPUVkChannel {
    NVGPUChannel           ch;
    NVGPUChannel          *ch_ptr; /* points to &ch or a borrowed RM copy channel */
    uint32_t               engines_mask;
    uint32_t               sync_sem_id;
    pthread_mutex_t        sync_lock;
    uint64_t               sync_seq;
    pthread_mutex_t        lock;
    bool                   borrows_rm_ce;
    bool                   rm_alive;
    bool                   in_use;
    bool                   skip_l2_coh;
    _Atomic uint32_t       copy5_queued_cnt;
#define VK_SEM_DIAG_RING 128U
#define VK_SEM_DIAG_MASK (VK_SEM_DIAG_RING - 1U)

    uint64_t               diag_submit_seq;
    VkSemDiagRec           diag_waits[VK_SEM_DIAG_RING];
    uint32_t               diag_wait_head;
    VkSemDiagRec           diag_sigs[VK_SEM_DIAG_RING];
    uint32_t               diag_sig_head;
    _Atomic(struct ProfileQueue *) profile;
    struct NVGPUVkChannel *next;
};

struct NVGPUVkState {
    NVGPUContext    *ctx;
    pthread_mutex_t  rm_lock;

    /* Apple-DART-safe persistent GART slab allocator (POSIX shm-backed when available) */
    pthread_mutex_t  gart_lock;
    GartSlab         slabs[NVGPU_VK_GART_MAX_SLABS];
    uint32_t         num_slabs;
    uint64_t         gart_allocated_bytes;
    GartFreeRange   *gart_free;
    uint32_t         gart_free_count;
    uint32_t         gart_free_cap;

    /* 64-bit GPU hardware timeline semaphore pool (65,536 slots, O(1) rotating cursor) */
    pthread_mutex_t  sem_lock;
    NVGPUDMABuffer   dma_sem_pool;
    int              sem_pool_fd;
    bool             sem_pool_pinned;
    uint64_t         sem_pool_gpu_va;
    uint8_t         *sem_pool_cpu;
    uint8_t          sem_used[NVGPU_VK_MAX_SEMS];
    uint32_t         sem_alloc_cursor;

    /* MSI-X non-stall interrupt listener */
    pthread_mutex_t  irq_lock;
    pthread_cond_t   irq_cond;
    pthread_t        irq_thread;
    CFRunLoopRef     irq_runloop;
    bool             irq_thread_started;
    bool             irq_ready;
    _Atomic bool     irq_stopping;
    _Atomic bool     device_lost;
    uint32_t         irq_vec_mask;
    volatile uint64_t irq_count;

    /* Cross-process / in-process external memory export table */
    pthread_mutex_t  ext_lock;
    ExportObserver  *observers;
    uint32_t         live_exports;
    ExportedMemEntry exports[NVGPU_VK_MAX_EXPORTS];
    uint64_t         next_export_id;

    /* Multi-PD0 Write-Combining BAR1 direct VRAM mapping (DEVICE_LOCAL | HOST_VISIBLE) */
    pthread_mutex_t  bar1_lock;
    volatile uint8_t *bar1_cpu;
    size_t           bar1_size;
    uint64_t         bar1_pd1_pa;
    uint64_t         bar1_pd0_pa[NVGPU_VK_BAR1_MAX_PD0];
    bool             bar1_pd0_owned[NVGPU_VK_BAR1_MAX_PD0];
    uint32_t         bar1_num_pd0;
    uint32_t         bar1_total_hw_slots;
    uint32_t         bar1_num_slots;
    uint32_t         bar1_mmu_slot_start;
    uint32_t         bar1_mmu_slot_count;
    bool             bar1_probed;
    bool             bar1_ready;
    bool             is_broker_daemon;
    Bar1Slot        *bar1_slots;

    /* True dual-CE allocation tracker + tracked Vulkan channels */
    bool             rm_ce_borrowed;
    bool             rm_ce2_borrowed;
    NVGPUVkChannel  *chan_list;

    /* Direct NV_DISPLAY (VK_KHR_display) engine handle */
    NVGPUDisplay    *disp;

    /* Opt-in deferred COPY5 doorbell kick (NVGPU_COPY5_DELAY_US) to de-overlap WSI readback from GR0 slot 1 */
    pthread_mutex_t  copy5_lock;
    pthread_cond_t   copy5_cond;
    pthread_t        copy5_thread;
    bool             copy5_thread_started;
    bool             copy5_stop;
    uint32_t         copy5_flush_gen;
    struct Copy5Item {
        NVGPUVkChannel  *chan;
        NVGPUVkSemOp     waits[8];
        uint32_t         wait_count;
        NVGPUGpfifoEntry execs[8];
        uint32_t         exec_count;
        NVGPUVkSemOp     signals[8];
        uint32_t         signal_count;
        uint32_t         delay_us;
        uint32_t         flush_gen;
    } copy5_q[16];
    uint32_t         copy5_head;
    uint32_t         copy5_count;
    NVGPUVkChannel  *copy5_inflight_chan;
    uint64_t         copy5_last_done_ns;
    uint64_t         copy5_frame_ema_us;
    uint32_t         copy5_slow_streak;
    _Atomic uint64_t copy5_stat_queued;
    _Atomic uint64_t copy5_stat_skipped;
    _Atomic uint64_t copy5_stat_flushed;
    _Atomic uint64_t copy5_stat_slept;
    _Atomic uint64_t copy5_stat_piggyback;
    _Atomic uint32_t copy5_stat_max_waits;

    /* Opt-in diagnostic counters (NVGPU_DIAG_METRO=1) & selective GART L2 caching */
    _Atomic bool     has_cached_gart_ro; /* Any L2-cached GART bound -> pre-exec 0x0E invalidate */
    _Atomic bool     has_cached_gart_rw; /* Any GPU-writable L2-cached GART bound -> post-exec WFI + 0x10 flush */
    _Atomic uint64_t gart_bind_cached;
    _Atomic uint64_t gart_bind_cached_ro;
    _Atomic uint64_t gart_bind_coh;
    _Atomic uint64_t bar1_alloc_ok;
    _Atomic uint64_t bar1_alloc_fail;
    _Atomic uint32_t bar1_cur_slots;
    _Atomic uint32_t bar1_peak_slots;
    _Atomic uint64_t gart_alloc_cnt;
    _Atomic uint64_t gart_alloc_bytes;
    _Atomic uint64_t vram_alloc_cnt;
    _Atomic uint64_t vram_alloc_bytes;
};

/* NVGPU_GART_CACHED:
 *   0 = force ALL GART uncached (PCF=0x19) kill-switch
 *   1 = selective caching (default when unset): honor per-binding gart_cached
 *   2 = debug force-all cached (PCF=0x18) */
static inline int vk_gart_cached_mode(void) {
    static int s_mode = -1;
    if (s_mode < 0) {
        const char *v = getenv("NVGPU_GART_CACHED");
        if (!v || v[0] == '\0' || v[0] == '1') s_mode = 1;
        else if (v[0] == '0') s_mode = 0;
        else if (v[0] == '2') s_mode = 2;
        else s_mode = 1;
    }
    return s_mode;
}

/* =========================================================================
 * Helpers
 * ========================================================================= */
static inline uint64_t vk_align_up(uint64_t v, uint64_t a) {
    if (a <= 1ULL) return v;
    return (v + a - 1ULL) & ~(a - 1ULL);
}

static inline uint64_t vk_now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint32_t vk_pb_hdr_incr(uint32_t subch, uint32_t method_bytes, uint32_t count) {
    return (1U << 29) | ((count & 0x1FFFU) << 16) | ((subch & 7U) << 13) | ((method_bytes >> 2) & 0xFFFU);
}

#include "nvgpu_profile_queue.h"

static inline void vk_bar0_wr32(NVGPUGsp *gsp, uint32_t off, uint32_t val) {
    __sync_synchronize();
    *(volatile uint32_t *)(gsp->bar0 + off) = val;
    __sync_synchronize();
}

static inline uint32_t vk_bar0_rd32(NVGPUGsp *gsp, uint32_t off) {
    uint32_t v = *(volatile const uint32_t *)(gsp->bar0 + off);
    __sync_synchronize();
    return v;
}

static void fill_device_info_from_client(const NVGPUClient *c, const NVGPUDeviceProps *props,
                                         bool msix_enabled, NVGPUVkDeviceInfo *out) {
    memset(out, 0, sizeof(*out));
    out->pci_vendor_id        = (uint16_t)c->info.vendor_id;
    out->pci_device_id        = (uint16_t)c->info.device_id;
    out->pci_subsys_vendor_id = (uint16_t)c->info.subsys_vendor_id;
    out->pci_subsys_id        = (uint16_t)c->info.subsys_id;
    out->pci_bus              = (uint8_t)c->info.pci_bus;
    out->pci_dev              = (uint8_t)c->info.pci_device;
    out->pci_func             = (uint8_t)c->info.pci_function;
    out->pci_revision_id      = (uint8_t)c->info.revision_id;

    /* Blackwell GB20x (GeForce RTX 50-series & RTX PRO Blackwell) */
    out->chipset          = nvgpu_blackwell_chipset_for_device(c->info.device_id);
    out->sm               = 120U;
    out->gpc_count        = props ? (uint8_t)props->num_gpcs : 4U;
    out->tpc_count        = props ? (uint16_t)(props->num_gpcs * props->num_tpc_per_gpc) : 24U;
    out->mp_count         = props ? (uint16_t)props->total_sms : 48U;
    out->max_warps_per_mp = props ? (uint16_t)props->max_warps_per_sm : 48U;

    out->cls_copy         = (uint16_t)BLACKWELL_DMA_COPY_B;          /* 0xCAB5 */
    out->cls_eng2d        = (uint16_t)FERMI_TWOD_A;                  /* 0x902D */
    out->cls_eng3d        = (uint16_t)BLACKWELL_B;                   /* 0xCE97 */
    out->cls_m2mf         = (uint16_t)BLACKWELL_INLINE_TO_MEMORY_A;  /* 0xCD40 */
    out->cls_compute      = (uint16_t)BLACKWELL_COMPUTE_B;           /* 0xCEC0 */
    out->cls_vdec         = 0x0000CFB0U;                             /* 6th-Gen NVDEC0 */
    out->cls_venc         = 0x0000CFB7U;                             /* 9th-Gen NVENC0 */
    out->cls_ofa          = 0x0000CFFAU;                             /* Blackwell OFA0 */

    out->vram_size_bytes   = props ? props->vram_size_bytes : (12ULL * 1024ULL * 1024ULL * 1024ULL);
    out->bar1_size_bytes   = (c->info.num_bars > 1 && (c->info.bars[1].flags & 1U))
                             ? c->info.bars[1].length : 0ULL;
    out->gart_budget_bytes = NVGPU_VK_GART_BUDGET_BYTES;
    out->num_irq_vectors   = c->info.num_irq_vectors;
    out->irq_type          = c->info.irq_type;
    out->msix_enabled      = msix_enabled;
    snprintf(out->device_name, sizeof(out->device_name),
             "%s", nvgpu_blackwell_device_name(c->info.device_id));
}

/* =========================================================================
 * MSI-X Non-Stall Interrupt Listener Thread
 * ========================================================================= */
static inline void vk_publish_irq_count(NVGPUVkState *st, uint64_t cnt) {
    if (!st || !st->sem_pool_cpu) return;
    uint64_t *slot = (uint64_t *)(st->sem_pool_cpu + NVGPU_VK_SHARED_IRQ_COUNT_OFFSET);
    __atomic_store_n(slot, NVGPU_VK_TELEM_VALID_BIT | (cnt & ~NVGPU_VK_TELEM_VALID_BIT), __ATOMIC_RELEASE);
}

static void vk_publish_vram_used(NVGPUContext *ctx, NVGPUVkState *st) {
    if (!ctx || !st || !st->sem_pool_cpu) return;
    NVGPUVramStats vs = {0};
    pthread_mutex_lock(&st->rm_lock);
    int rc = nvgpu_vram_get_stats(ctx, &vs);
    pthread_mutex_unlock(&st->rm_lock);
    if (rc == 0) {
        uint64_t *slot = (uint64_t *)(st->sem_pool_cpu + NVGPU_VK_SHARED_VRAM_USED_OFFSET);
        __atomic_store_n(slot, NVGPU_VK_TELEM_VALID_BIT | (vs.used_bytes & ~NVGPU_VK_TELEM_VALID_BIT), __ATOMIC_RELEASE);
    }
}

static void vk_msix_callback(uint32_t vector, uint64_t count, uint64_t timestamp, void *user_ctx) {
    (void)vector;
    (void)count;
    (void)timestamp;
    NVGPUVkState *st = (NVGPUVkState *)user_ctx;
    if (!st || st->irq_stopping || st->device_lost) return;

    NVGPUGsp *gsp = nvgpu_ctx_get_gsp(st->ctx);
    if (gsp && gsp->bar0 && gsp->booted) {
        /* Clear pending non-stall interrupt leaf bits (subtree 0 -> leaves 0 and 1) */
        uint32_t l0 = vk_bar0_rd32(gsp, REG_NV_VF_CPU_INTR_LEAF(0));
        if (l0) vk_bar0_wr32(gsp, REG_NV_VF_CPU_INTR_LEAF(0), l0);
        uint32_t l1 = vk_bar0_rd32(gsp, REG_NV_VF_CPU_INTR_LEAF(1));
        if (l1) vk_bar0_wr32(gsp, REG_NV_VF_CPU_INTR_LEAF(1), l1);
    }

    uint64_t new_cnt = __atomic_add_fetch(&st->irq_count, 1ULL, __ATOMIC_RELAXED);
    vk_publish_irq_count(st, new_cnt);
    if (st->sem_pool_cpu) {
        uint32_t *epoch = (uint32_t *)(st->sem_pool_cpu + NVGPU_VK_IRQ_EPOCH_OFFSET);
        __atomic_add_fetch(epoch, 1U, __ATOMIC_RELEASE);
        os_sync_wake_by_address_all(epoch, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_SHARED);
    }

    pthread_mutex_lock(&st->irq_lock);
    pthread_cond_broadcast(&st->irq_cond);
    pthread_mutex_unlock(&st->irq_lock);

    /* Re-arm non-stall subtree 0 after clearing leaf bits */
    if (gsp && gsp->bar0 && gsp->booted && !st->irq_stopping) {
        vk_bar0_wr32(gsp, REG_NV_VF_CPU_INTR_TOP_EN_SET(0), 0x1U);
    }
}

static void *vk_irq_thread_main(void *arg) {
    NVGPUVkState *st = (NVGPUVkState *)arg;
    NVGPUClient *c = nvgpu_ctx_get_client(st->ctx);
    NVGPUGsp *gsp = nvgpu_ctx_get_gsp(st->ctx);

    pthread_mutex_lock(&st->irq_lock);
    st->irq_runloop = CFRunLoopGetCurrent();
    CFRetain(st->irq_runloop);
    pthread_mutex_unlock(&st->irq_lock);

    NVGPUSharedIRQPage *irq_page = NULL;
    if (nvgpu_map_irq_page(c, &irq_page) == 0 && c->info.num_irq_vectors > 0) {
        /* Enable vector 0 (and vector 1 if multi-vector MSI-X) for non-stall delivery.
         * Primary ISR ack writes TOP_EN_CLEAR(0) = 1 to mask subtree 0 until we clear leaves,
         * preventing any interrupt storm. */
        uint32_t max_v = (c->info.num_irq_vectors >= 2U) ? 2U : 1U;
        uint32_t mask = (max_v == 2U) ? 0x3U : 0x1U;

        if (nvgpu_register_irq_async(c, mask, vk_msix_callback, st) == 0) {
            bool any_ok = false;
            for (uint32_t v = 0; v < max_v; v++) {
                NVGPUIRQConfig cfg;
                memset(&cfg, 0, sizeof(cfg));
                cfg.vector           = v;
                cfg.enable           = 1U;
                cfg.notify_userspace = 1U;
                cfg.mmio_ack_enable  = 1U;
                cfg.mmio_ack_offset  = REG_NV_VF_CPU_INTR_TOP_EN_CLEAR(0);
                cfg.mmio_ack_value   = 0x1U;
                if (nvgpu_configure_irq(c, &cfg) == 0) {
                    any_ok = true;
                }
            }
            if (any_ok && gsp && gsp->bar0) {
                /* Enable all non-stall leaf sources in subtree 0 (leaves 0 and 1) and unmask subtree 0 */
                vk_bar0_wr32(gsp, REG_NV_VF_CPU_INTR_LEAF(0), 0xFFFFFFFFU);
                vk_bar0_wr32(gsp, REG_NV_VF_CPU_INTR_LEAF(1), 0xFFFFFFFFU);
                vk_bar0_wr32(gsp, REG_NV_VF_CPU_INTR_LEAF_EN_SET(0), 0xFFFFFFFFU);
                vk_bar0_wr32(gsp, REG_NV_VF_CPU_INTR_LEAF_EN_SET(1), 0xFFFFFFFFU);
                vk_bar0_wr32(gsp, REG_NV_VF_CPU_INTR_TOP_EN_SET(0), 0x1U);

                pthread_mutex_lock(&st->irq_lock);
                st->irq_vec_mask = mask;
                st->irq_ready = true;
                pthread_cond_broadcast(&st->irq_cond);
                pthread_mutex_unlock(&st->irq_lock);
            }
        }
    }

    if (!st->irq_ready) {
        pthread_mutex_lock(&st->irq_lock);
        pthread_cond_broadcast(&st->irq_cond);
        pthread_mutex_unlock(&st->irq_lock);
        return NULL;
    }

    /* Run CFRunLoop until stopped in nvgpu_vk_teardown_phase2_pre_flr() */
    while (!st->irq_stopping) {
        CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.25, false);
    }
    return NULL;
}

/* =========================================================================
 * Persistent DART GART Slab Allocator (Zero DART Unmaps While GPU Alive!)
 * ========================================================================= */
static void gart_freelist_insert(NVGPUVkState *st, uint64_t iova, uint64_t size) {
    if (size == 0) return;
    uint32_t idx = 0;
    while (idx < st->gart_free_count && st->gart_free[idx].iova < iova) idx++;

    bool merged_prev = false;
    if (idx > 0 && st->gart_free[idx - 1].iova + st->gart_free[idx - 1].size == iova) {
        st->gart_free[idx - 1].size += size;
        merged_prev = true;
    }
    if (idx < st->gart_free_count && iova + size == st->gart_free[idx].iova) {
        if (merged_prev) {
            st->gart_free[idx - 1].size += st->gart_free[idx].size;
            memmove(&st->gart_free[idx], &st->gart_free[idx + 1],
                    (size_t)(st->gart_free_count - idx - 1U) * sizeof(GartFreeRange));
            st->gart_free_count--;
        } else {
            st->gart_free[idx].iova = iova;
            st->gart_free[idx].size += size;
        }
        return;
    }
    if (merged_prev) return;

    if (st->gart_free_count >= st->gart_free_cap) {
        uint32_t ncap = st->gart_free_cap ? st->gart_free_cap * 2U : 256U;
        GartFreeRange *nl = (GartFreeRange *)realloc(st->gart_free, (size_t)ncap * sizeof(GartFreeRange));
        if (!nl) return;
        st->gart_free = nl;
        st->gart_free_cap = ncap;
    }
    memmove(&st->gart_free[idx + 1], &st->gart_free[idx],
            (size_t)(st->gart_free_count - idx) * sizeof(GartFreeRange));
    st->gart_free[idx] = (GartFreeRange){ .iova = iova, .size = size };
    st->gart_free_count++;
}

static inline int gart_slab_idx_from_iova(const NVGPUVkState *st, uint64_t iova) {
    uint32_t idx = (uint32_t)((iova & 0x0FFFFFFFFFFFFFFFULL) >> 32);
    if (idx < st->num_slabs && st->slabs[idx].size > 0 &&
        iova >= st->slabs[idx].iova &&
        iova < st->slabs[idx].iova + st->slabs[idx].size) {
        return (int)idx;
    }
    return -1;
}

static bool gart_freelist_alloc_class(NVGPUVkState *st, uint64_t size, uint64_t align,
                                      bool filter_class, bool want_small, uint64_t *out_iova) {
    int best = -1;
    uint64_t best_waste = ~0ULL;
    uint64_t best_start = 0;
    for (uint32_t i = 0; i < st->gart_free_count; i++) {
        if (filter_class) {
            int si = gart_slab_idx_from_iova(st, st->gart_free[i].iova);
            if (si >= 0 && st->slabs[si].is_small_slab != want_small)
                continue;
        }
        uint64_t start = vk_align_up(st->gart_free[i].iova, align);
        uint64_t end   = st->gart_free[i].iova + st->gart_free[i].size;
        if (start >= st->gart_free[i].iova && start + size <= end && start + size >= start) {
            uint64_t waste = st->gart_free[i].size - size;
            if (waste < best_waste) {
                best_waste = waste;
                best = (int)i;
                best_start = start;
                if (waste == 0) break;
            }
        }
    }
    if (best < 0) return false;

    uint64_t ob = st->gart_free[best].iova;
    uint64_t oe = ob + st->gart_free[best].size;
    uint64_t prefix = best_start - ob;
    uint64_t suffix = oe - (best_start + size);
    memmove(&st->gart_free[best], &st->gart_free[best + 1],
            (size_t)(st->gart_free_count - (uint32_t)best - 1U) * sizeof(GartFreeRange));
    st->gart_free_count--;
    if (prefix > 0) gart_freelist_insert(st, ob, prefix);
    if (suffix > 0) gart_freelist_insert(st, best_start + size, suffix);
    *out_iova = best_start;
    return true;
}

static void *gart_iova_to_cpu(NVGPUVkState *st, uint64_t iova, uint64_t size) {
    for (uint32_t i = 0; i < st->num_slabs; i++) {
        if (iova >= st->slabs[i].iova &&
            iova + size <= st->slabs[i].iova + st->slabs[i].size) {
            return st->slabs[i].cpu + (iova - st->slabs[i].iova);
        }
    }
    return NULL;
}

/* Allocate an unlinked POSIX shm RAM buffer and pin it via Apple DART for
 * zero-copy cross-process sharing. Falls back to nvgpu_dma_alloc() on failure. */
static uint32_t g_shm_seq = 0;

static int vk_alloc_shareable_dma(NVGPUClient *c, uint64_t size,
                                  NVGPUDMABuffer *out_dma, uint8_t **out_cpu,
                                  int *out_fd, bool *out_pinned) {
    *out_fd     = -1;
    *out_pinned = false;
    *out_cpu    = NULL;
    memset(out_dma, 0, sizeof(*out_dma));

    uint64_t aligned = vk_align_up(size, NVGPU_VK_GART_MIN_ALIGN_BYTES);

    /* Try POSIX shm_open + immediate shm_unlink (pure RAM Mach memory object) */
    char name[32];
    uint32_t seq = __atomic_add_fetch(&g_shm_seq, 1U, __ATOMIC_RELAXED);
    snprintf(name, sizeof(name), "/nvg_%u_%u", (unsigned)(getpid() & 0xFFFF), (unsigned)seq);
    int fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
    if (fd >= 0) {
        shm_unlink(name);
        if (ftruncate(fd, (off_t)aligned) == 0) {
            void *p = mmap(NULL, (size_t)aligned, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            if (p != MAP_FAILED) {
                /* Fault and zero every page in RAM before wiring with Apple DART */
                memset(p, 0, (size_t)aligned);
                if (nvgpu_dma_pin_user(c, p, aligned, NVGPU_DMA_DIR_INOUT, out_dma) == 0) {
                    *out_cpu    = (uint8_t *)p;
                    *out_fd     = fd;
                    *out_pinned = true;
                    return 0;
                }
                fprintf(stderr, "[vk-gart] nvgpu_dma_pin_user(size=%llu MB) failed\n",
                        (unsigned long long)(aligned >> 20));
                munmap(p, (size_t)aligned);
            } else {
                fprintf(stderr, "[vk-gart] mmap(size=%llu MB) failed: errno=%d\n",
                        (unsigned long long)(aligned >> 20), errno);
            }
        }
        close(fd);
    } else {
        fprintf(stderr, "[vk-gart] shm_open(%s) failed: errno=%d\n", name, errno);
    }

    /* Never fall back to unshareable kernel DMA inside nvgpu-brokerd or direct host daemon
     * mode (would fail slab_fd < 0 / export_gart_shm). */
    if (nvgpu_direct_mode_requested()) {
        return -1;
    }

    /* Fallback: kernel IOBufferMemoryDescriptor DMA (single-process mode) */
    if (nvgpu_dma_alloc(c, aligned, NVGPU_DMA_DIR_INOUT, true, out_dma) != 0) {
        return -1;
    }
    memset(out_dma->mapped_ptr, 0, out_dma->mapped_size);
    *out_cpu = (uint8_t *)out_dma->mapped_ptr;
    return 0;
}

static int vk_map_dma_to_mmu(NVGPURm *rm, uint64_t gpu_va, const NVGPUDMABuffer *dma,
                             uint64_t dma_off, uint64_t size, uint32_t aperture,
                             uint8_t pte_kind, bool inv_tlb) {
    if (dma->info.num_segments == 1U || !dma->segments) {
        return nvgpu_mmu_map_ex(rm, gpu_va, dma->info.first_iova + dma_off,
                                size, aperture, pte_kind, inv_tlb);
    }
    uint64_t cur_off = 0, mapped = 0;
    for (uint32_t i = 0; i < dma->info.num_segments && mapped < size; i++) {
        uint64_t slen = dma->segments[i].length;
        if (cur_off + slen <= dma_off) {
            cur_off += slen;
            continue;
        }
        uint64_t seg_skip = (dma_off > cur_off) ? (dma_off - cur_off) : 0ULL;
        uint64_t chunk = slen - seg_skip;
        if (chunk > size - mapped) chunk = size - mapped;
        bool last = (mapped + chunk >= size);
        if (nvgpu_mmu_map_ex(rm, gpu_va + mapped, dma->segments[i].iova + seg_skip,
                             chunk, aperture, pte_kind,
                             last && inv_tlb) != 0) {
            return -1;
        }
        mapped += chunk;
        cur_off += slen;
    }
    return (mapped == size) ? 0 : -1;
}

static int gart_find_slab_locked(const NVGPUVkState *st, uint64_t iova, uint64_t size,
                                 uint32_t *out_idx, uint64_t *out_off) {
    for (uint32_t i = 0; i < st->num_slabs; i++) {
        if (st->slabs[i].size == 0) continue;
        if (iova >= st->slabs[i].iova &&
            iova + size <= st->slabs[i].iova + st->slabs[i].size) {
            if (out_idx) *out_idx = i;
            if (out_off) *out_off = iova - st->slabs[i].iova;
            return 0;
        }
    }
    return -1;
}

static bool gart_slab_is_exported(NVGPUVkState *st, uint32_t slab_idx) {
    bool exp = false;
    pthread_mutex_lock(&st->ext_lock);
    for (uint32_t i = 0; i < NVGPU_VK_MAX_EXPORTS; i++) {
        if (st->exports[i].in_use && st->exports[i].is_gart &&
            st->exports[i].slab_id == slab_idx && st->exports[i].refcount > 0) {
            exp = true;
            break;
        }
    }
    pthread_mutex_unlock(&st->ext_lock);
    return exp;
}

static int gart_find_full_free_entry_locked(const NVGPUVkState *st, uint64_t iova, uint64_t size) {
    if (size == 0) return -1;
    for (uint32_t f = 0; f < st->gart_free_count; f++) {
        if (st->gart_free[f].iova == iova && st->gart_free[f].size == size)
            return (int)f;
    }
    return -1;
}

/* Publish exact live GART usage + DART budget into the zero-copy shared 1 MB
 * semaphore pool tail so all broker clients see real remaining DART headroom
 * in VK_EXT_memory_budget with zero IPC overhead. Caller holds st->gart_lock. */
static void vk_publish_gart_stats_locked(const NVGPUVkState *st) {
    if (!st || !st->sem_pool_cpu) return;
    uint64_t free_bytes = 0;
    uint64_t available = st->gart_allocated_bytes < NVGPU_VK_GART_BUDGET_BYTES
                       ? NVGPU_VK_GART_BUDGET_BYTES - st->gart_allocated_bytes : 0;
    for (uint32_t f = 0; f < st->gart_free_count; f++) {
        free_bytes += st->gart_free[f].size;
        if (st->gart_free[f].size > available) available = st->gart_free[f].size;
    }
    uint64_t *avail_slot = (uint64_t *)(st->sem_pool_cpu + NVGPU_VK_GART_AVAILABLE_OFFSET);
    __atomic_store_n(avail_slot, available, __ATOMIC_RELEASE);
    uint64_t used_bytes = (st->gart_allocated_bytes > free_bytes)
                        ? (st->gart_allocated_bytes - free_bytes) : 0ULL;
    uint64_t *used_slot   = (uint64_t *)(st->sem_pool_cpu + NVGPU_VK_GART_USED_OFFSET);
    uint64_t *budget_slot = (uint64_t *)(st->sem_pool_cpu + NVGPU_VK_GART_BUDGET_OFFSET);
    __atomic_store_n(used_slot, used_bytes, __ATOMIC_RELEASE);
    __atomic_store_n(budget_slot, NVGPU_VK_GART_BUDGET_BYTES, __ATOMIC_RELEASE);
}

/* 100% DART-SAFE idle GART slab reclamation:
 * Only unpins slabs (idx >= 1) that are 100% free AND unexported, AFTER syncing
 * all active GPU channels and invalidating the MMU TLB so ZERO GPU DMA or TLB
 * entries can reference the unpinned IOVA. */
/* NVGPU_GART_RECLAIM:
 *   0 (default): keep allocated GART slabs pooled in DART until Phase 3 BME=0
 *                shutdown so USB4 multi-bus AppleT8110DART topologies never
 *                experience mid-session IOVA unmap/reuse churn (opposite-class
 *                100%-free slabs still relabel in place with zero DART unpin).
 *   1 (opt-in):  allow mid-session idle slab unpinning under full rm_lock,
 *                cross-engine quiesce, MMU TLB flush, and link-health checks. */
static inline bool vk_gart_reclaim_enabled(void) {
    const char *v = getenv("NVGPU_GART_RECLAIM");
    return (v && v[0] == '1');
}

static uint64_t gart_reclaim_idle_slabs_locked(NVGPUVkState *st, uint64_t need_bytes) {
    if (!st || !vk_gart_reclaim_enabled() || st->device_lost || nvgpu_vk_device_lost(st->ctx))
        return 0ULL;
    bool has_cand = false;
    for (uint32_t i = 1; i < st->num_slabs; i++) {
        if (st->slabs[i].size > 0 &&
            gart_find_full_free_entry_locked(st, st->slabs[i].iova, st->slabs[i].size) >= 0 &&
            !gart_slab_is_exported(st, i)) {
            has_cand = true;
            break;
        }
    }
    if (!has_cand) return 0ULL;

    /* Keep candidate slab identities stable through unpin. Serialize with
     * channel creation and destruction, and never unpin after a failed fence
     * or link drop. Hold rm_lock across the entire drain, TLB flush, and
     * nvgpu_dma_free() reclaim loop. */
    pthread_mutex_lock(&st->rm_lock);
    const uint64_t deadline = vk_now_ns() + 2000000000ULL;
    bool idle = true;
    for (NVGPUVkChannel *ch = st->chan_list; ch; ch = ch->next) {
        if (!ch->in_use || !ch->rm_alive) continue;
        uint64_t now = vk_now_ns();
        if (now >= deadline || nvgpu_vk_chan_sync(st->ctx, ch,
            (uint32_t)((deadline - now + 999999ULL) / 1000000ULL)) != 0) {
            idle = false;
            break;
        }
    }
    if (idle && nvgpu_ctx_get_gr_chan(st->ctx) && nvgpu_sync(st->ctx, 2000) != 0)
        idle = false;
    NVGPURm *rm = nvgpu_ctx_get_rm(st->ctx);
    if (idle && rm && rm->ce_ready && !st->rm_ce_borrowed && nvgpu_ce_sync(st->ctx, 2000) != 0)
        idle = false;
    if (idle && rm) idle = nvgpu_mmu_invalidate_tlb(rm) == 0;
    if (idle && (st->device_lost || nvgpu_vk_device_lost(st->ctx)))
        idle = false;
    if (!idle) {
        pthread_mutex_unlock(&st->rm_lock);
        fprintf(stderr, "[vk-gart] Keeping idle slabs pinned after failed sync or invalidate\n");
        return 0;
    }

    NVGPUClient *c = nvgpu_ctx_get_client(st->ctx);
    uint64_t reclaimed = 0ULL;
    for (uint32_t i = 1; i < st->num_slabs && reclaimed < need_bytes; i++) {
        GartSlab *s = &st->slabs[i];
        if (s->size == 0) continue;
        int fi = gart_find_full_free_entry_locked(st, s->iova, s->size);
        if (fi < 0 || gart_slab_is_exported(st, i)) continue;

        /* Remove free entry */
        memmove(&st->gart_free[fi], &st->gart_free[fi + 1],
                (st->gart_free_count - 1U - (uint32_t)fi) * sizeof(GartFreeRange));
        st->gart_free_count--;

        uint64_t old_sz = s->size;
        uint32_t next_gen = s->gen + 1U;
        if (s->dma.mapped_ptr || s->dma.info.size) {
            nvgpu_dma_free(c, &s->dma);
        }
        if (s->is_pinned_shm && s->cpu) {
            munmap(s->cpu, (size_t)old_sz);
        }
        if (s->shm_fd >= 0) close(s->shm_fd);

        memset(s, 0, sizeof(*s));
        s->shm_fd = -1;
        s->gen    = next_gen;
        st->gart_allocated_bytes -= old_sz;
        reclaimed += old_sz;
        fprintf(stderr, "[vk-gart] reclaimed idle slab #%u (-%llu MB, total=%llu / %llu MB, gen=%u)\n",
                i, (unsigned long long)(old_sz >> 20),
                (unsigned long long)(st->gart_allocated_bytes >> 20),
                (unsigned long long)(NVGPU_VK_GART_BUDGET_BYTES >> 20),
                next_gen);
    }
    pthread_mutex_unlock(&st->rm_lock);
    if (reclaimed > 0ULL) vk_publish_gart_stats_locked(st);
    return reclaimed;
}

static int gart_add_slab_locked(NVGPUVkState *st, uint64_t min_bytes, bool is_small) {
    if (!min_bytes || min_bytes > NVGPU_VK_GART_BUDGET_BYTES) return -1;

    /* Zero-cost relabel: if an existing opposite-class slab is 100% free and
     * large enough, repurpose it in place without unpinning/repinning DART. */
    for (uint32_t i = 1; i < st->num_slabs; i++) {
        GartSlab *s = &st->slabs[i];
        if (s->size >= min_bytes && s->is_small_slab != is_small &&
            gart_find_full_free_entry_locked(st, s->iova, s->size) >= 0) {
            s->is_small_slab = is_small;
            return 0;
        }
    }

    uint64_t slab_sz = NVGPU_VK_GART_SLAB_DEFAULT_BYTES;
    if (min_bytes > slab_sz) slab_sz = vk_align_up(min_bytes, NVGPU_VK_GART_MIN_ALIGN_BYTES);

    if (st->gart_allocated_bytes + slab_sz > NVGPU_VK_GART_BUDGET_BYTES) {
        uint64_t remaining = NVGPU_VK_GART_BUDGET_BYTES - st->gart_allocated_bytes;
        if (remaining >= min_bytes) slab_sz = remaining;
        else gart_reclaim_idle_slabs_locked(st, slab_sz - remaining);
    }
    if (st->gart_allocated_bytes + slab_sz > NVGPU_VK_GART_BUDGET_BYTES) {
        uint64_t free_bytes = 0, largest_free = 0;
        for (uint32_t f = 0; f < st->gart_free_count; f++) {
            free_bytes += st->gart_free[f].size;
            if (st->gart_free[f].size > largest_free) largest_free = st->gart_free[f].size;
        }
        uint32_t n_small = 0, n_large = 0;
        for (uint32_t i = 0; i < st->num_slabs; i++) {
            if (st->slabs[i].size == 0) continue;
            if (st->slabs[i].is_small_slab) n_small++; else n_large++;
        }
        fprintf(stderr, "[vk-gart] DART budget exceeded (cur=%llu MB + req=%llu MB > %llu MB; "
                "need=%llu KB class=%s free=%llu MB largest=%llu MB slabs=%uS/%uL)\n",
                (unsigned long long)(st->gart_allocated_bytes >> 20),
                (unsigned long long)(slab_sz >> 20),
                (unsigned long long)(NVGPU_VK_GART_BUDGET_BYTES >> 20),
                (unsigned long long)(min_bytes >> 10),
                is_small ? "small" : "large",
                (unsigned long long)(free_bytes >> 20),
                (unsigned long long)(largest_free >> 20),
                n_small, n_large);
        return -1;
    }

    /* Reuse a reclaimed empty slab slot if available; otherwise append */
    uint32_t slab_idx = NVGPU_VK_GART_MAX_SLABS;
    for (uint32_t i = 0; i < st->num_slabs; i++) {
        if (st->slabs[i].size == 0) { slab_idx = i; break; }
    }
    bool appending = false;
    if (slab_idx == NVGPU_VK_GART_MAX_SLABS) {
        if (st->num_slabs >= NVGPU_VK_GART_MAX_SLABS) return -1;
        slab_idx = st->num_slabs;
        appending = true;
    }

    NVGPUClient *c = nvgpu_ctx_get_client(st->ctx);
    GartSlab *s = &st->slabs[slab_idx];
    uint32_t saved_gen = s->gen ? s->gen : 1U;
    memset(s, 0, sizeof(*s));
    s->shm_fd = -1;
    s->gen    = saved_gen;

    uint8_t *cpu = NULL;
    if (vk_alloc_shareable_dma(c, slab_sz, &s->dma, &cpu, &s->shm_fd, &s->is_pinned_shm) != 0) {
        /* Try reclaiming idle slabs if DART IOVA space was full */
        if (gart_reclaim_idle_slabs_locked(st, slab_sz) == 0 ||
            vk_alloc_shareable_dma(c, slab_sz, &s->dma, &cpu, &s->shm_fd, &s->is_pinned_shm) != 0) {
            return -1;
        }
    }
    /* Always use a synthetic slab key (4 GB stride per slab_idx) so gart_freelist_insert()
     * NEVER merges free ranges across distinct shm/DART slabs! */
    s->iova          = 0xF000000000000000ULL | ((uint64_t)slab_idx << 32);
    s->cpu           = cpu;
    s->size          = s->dma.info.size;
    s->is_small_slab = is_small;
    if (appending) st->num_slabs++;
    st->gart_allocated_bytes += s->size;
    fprintf(stderr, "[vk-gart] slab #%u (%s): +%llu MB (total=%llu / %llu MB, segs=%u, gen=%u)\n",
            slab_idx, is_small ? "small" : "large",
            (unsigned long long)(s->size >> 20),
            (unsigned long long)(st->gart_allocated_bytes >> 20),
            (unsigned long long)(NVGPU_VK_GART_BUDGET_BYTES >> 20),
            s->dma.info.num_segments, s->gen);
    gart_freelist_insert(st, s->iova, s->size);
    vk_publish_gart_stats_locked(st);
    return 0;
}

/* =========================================================================
 * Lazy Initialization & 3-Phase DART-Safe Teardown
 * ========================================================================= */
static void vk_mark_device_lost(NVGPUVkState *st) {
    if (!st) return;
    st->device_lost = true;
    if (st->sem_pool_cpu) {
        nvgpu_vk_shared_device_lost_store(st->sem_pool_cpu, NVGPU_VK_SEM_POOL_BYTES, 1U);
        uint32_t *epoch = (uint32_t *)(void *)(st->sem_pool_cpu + NVGPU_VK_IRQ_EPOCH_OFFSET);
        __atomic_add_fetch(epoch, 1U, __ATOMIC_RELEASE);
        os_sync_wake_by_address_all(epoch, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_SHARED);
    }
    pthread_mutex_lock(&st->irq_lock);
    pthread_cond_broadcast(&st->irq_cond);
    pthread_mutex_unlock(&st->irq_lock);
}

bool nvgpu_vk_device_lost(NVGPUContext *ctx) {
    if (!ctx) return false;
    if (nvgpu_vk_is_remote_ptr(ctx)) return nvgpu_vk_remote_device_lost(ctx);
    NVGPUVkState *st = *nvgpu_ctx_vk_state_slot(ctx);
    if (st && st->device_lost) return true;
    NVGPUClient *c = nvgpu_ctx_get_client(ctx);
    uint32_t command = 0;
    if (c && !(c->irq_page &&
               __atomic_load_n(&c->irq_page->device_terminated, __ATOMIC_ACQUIRE)) &&
        nvgpu_cfg_read(c, 4, 2, &command) == 0 &&
        (command & 0xffffU) != 0xffffU && (command & 6U) == 6U)
        return false;

    if (st) vk_mark_device_lost(st);
    return true;
}

static NVGPUVkState *vk_ensure_state(NVGPUContext *ctx) {
    if (!ctx) return NULL;
    NVGPUVkState **slot = nvgpu_ctx_vk_state_slot(ctx);
    if (*slot) return (*slot)->device_lost ? NULL : *slot;

    NVGPUVkState *st = (NVGPUVkState *)calloc(1, sizeof(*st));
    if (!st) return NULL;
    st->ctx = ctx;
    st->sem_pool_fd = -1;
    st->next_export_id = 1ULL;
    pthread_mutex_init(&st->rm_lock, NULL);
    pthread_mutex_init(&st->gart_lock, NULL);
    pthread_mutex_init(&st->sem_lock, NULL);
    pthread_mutex_init(&st->irq_lock, NULL);
    pthread_cond_init(&st->irq_cond, NULL);
    pthread_mutex_init(&st->ext_lock, NULL);
    pthread_mutex_init(&st->bar1_lock, NULL);
    pthread_mutex_init(&st->copy5_lock, NULL);
    pthread_cond_init(&st->copy5_cond, NULL);

    /* Allocate persistent 1 MB uncached shareable DART sysmem pool for 65,536 timeline semaphores */
    NVGPUClient *c = nvgpu_ctx_get_client(ctx);
    NVGPURm *rm = nvgpu_ctx_get_rm(ctx);
    if (vk_alloc_shareable_dma(c, NVGPU_VK_SEM_POOL_BYTES, &st->dma_sem_pool,
                               &st->sem_pool_cpu, &st->sem_pool_fd, &st->sem_pool_pinned) != 0) {
        fprintf(stderr, "[vk] failed to allocate 1 MB semaphore pool\n");
        free(st);
        return NULL;
    }
    st->sem_pool_gpu_va = nvgpu_mmu_alloc_va(rm, NVGPU_VK_SEM_POOL_BYTES, 65536ULL);
    /* Reserve last 6 semaphore slots (96 bytes) for waiter count + shared IRQ/VRAM telemetry + MSI-X futex epoch */
    for (uint32_t ri = NVGPU_VK_MAX_SEMS - 6U; ri < NVGPU_VK_MAX_SEMS; ri++) {
        st->sem_used[ri] = 1U;
    }
    if (vk_map_dma_to_mmu(rm, st->sem_pool_gpu_va, &st->dma_sem_pool, 0,
                          NVGPU_VK_SEM_POOL_BYTES, NVGPU_MMU_APERTURE_SYSMEM_COH, 0U, true) != 0) {
        fprintf(stderr, "[vk] failed to map semaphore pool into MMU v3\n");
        free(st);
        return NULL;
    }

    /* Pre-allocate 1st 32 MB DART GART slab (small-object class for <1 MB allocs) */
    if (gart_add_slab_locked(st, NVGPU_VK_GART_SLAB_DEFAULT_BYTES, true) != 0) {
        fprintf(stderr, "[vk] warning: initial 32 MB GART slab alloc failed\n");
    }
    vk_publish_gart_stats_locked(st);
    vk_publish_irq_count(st, 0ULL);
    vk_publish_vram_used(ctx, st);

    *slot = st;

    /* Start MSI-X listener thread (unless explicitly disabled via NVGPU_NO_MSIX=1) */
    if (!getenv("NVGPU_NO_MSIX")) {
        if (pthread_create(&st->irq_thread, NULL, vk_irq_thread_main, st) == 0) {
            st->irq_thread_started = true;
            /* Wait up to 250 ms for CFRunLoop + MSI-X registration to complete */
            struct timespec ts;
            clock_gettime(CLOCK_REALTIME, &ts);
            ts.tv_nsec += 250000000L;
            if (ts.tv_nsec >= 1000000000L) { ts.tv_sec += 1; ts.tv_nsec -= 1000000000L; }
            pthread_mutex_lock(&st->irq_lock);
            if (!st->irq_ready) {
                pthread_cond_timedwait(&st->irq_cond, &st->irq_lock, &ts);
            }
            pthread_mutex_unlock(&st->irq_lock);
            printf("[vk] MSI-X non-stall interrupt listener %s (vec_mask=0x%x)\n",
                   st->irq_ready ? "ACTIVE" : "FALLBACK-POLL", st->irq_vec_mask);
        }
    }

    return st;
}

static uint32_t vk_copy5_delay_config(bool *out_adaptive) {
    static int s_us = -1;
    static int s_adaptive = 0;
    if (s_us < 0) {
        const char *e = getenv("NVGPU_COPY5_DELAY_US");
        if (!e || e[0] == '\0') {
            s_adaptive = 1;
            s_us = 2000;
        } else {
            int v = atoi(e);
            if (v < 0) v = 0;
            if (v > 10000) v = 10000;
            s_adaptive = 0;
            s_us = v;
        }
    }
    if (out_adaptive) *out_adaptive = (s_adaptive != 0);
    return (uint32_t)s_us;
}

static bool vk_diag_metro_on(void) {
    static int s_on = -1;
    if (s_on < 0) {
        const char *e = getenv("NVGPU_DIAG_METRO");
        s_on = (e && e[0] == '1') ? 1 : 0;
    }
    return s_on != 0;
}

static uint64_t vk_monotonic_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int nvgpu_vk_chan_submit_now(NVGPUContext *ctx, NVGPUVkState *st, NVGPUVkChannel *chan,
                                    const NVGPUVkSemOp *waits, uint32_t wait_count,
                                    const NVGPUGpfifoEntry *execs, uint32_t exec_count,
                                    const NVGPUVkSemOp *signals, uint32_t signal_count);

static void *vk_copy5_thread_main(void *arg) {
    NVGPUVkState *st = (NVGPUVkState *)arg;
    for (;;) {
        pthread_mutex_lock(&st->copy5_lock);
        while (st->copy5_count == 0U && !st->copy5_stop) {
            pthread_cond_wait(&st->copy5_cond, &st->copy5_lock);
        }
        if (st->copy5_count == 0U && st->copy5_stop) {
            pthread_mutex_unlock(&st->copy5_lock);
            break;
        }
        struct Copy5Item item = st->copy5_q[st->copy5_head];
        st->copy5_head = (st->copy5_head + 1U) & 15U;
        st->copy5_count--;
        st->copy5_inflight_chan = item.chan;
        bool need_flush = st->copy5_stop || (st->copy5_flush_gen != item.flush_gen);
        pthread_mutex_unlock(&st->copy5_lock);

        /* Wait for ALL producer semaphores via MSI-X IRQ in short slices so flush/stop reacts quickly. */
        if (!need_flush && item.delay_us > 0U && item.wait_count > 0U && !st->device_lost) {
            uint64_t waited_ns = 0;
            const uint64_t max_wait_ns = 500000000ULL;
            uint32_t wsems[8];
            uint64_t wvals[8];
            for (uint32_t i = 0; i < item.wait_count; i++) {
                wsems[i] = item.waits[i].sem_id;
                wvals[i] = item.waits[i].value;
            }
            while (waited_ns < max_wait_ns) {
                pthread_mutex_lock(&st->copy5_lock);
                bool abort_wait = st->copy5_stop || (st->copy5_flush_gen != item.flush_gen);
                pthread_mutex_unlock(&st->copy5_lock);
                if (abort_wait || st->device_lost) { need_flush = true; break; }
                int wrc = nvgpu_vk_sem_wait(st->ctx, wsems, wvals, item.wait_count,
                                            /* wait_any */ false, 5000000ULL);
                if (wrc == 0) break;
                if (wrc != ETIMEDOUT) break;
                waited_ns += 5000000ULL;
            }
        }
        /* Sleep in <=200 us steps so flush/stop never stalls teardown. */
        bool aborted = need_flush;
        if (!need_flush && item.delay_us > 0U && !st->device_lost) {
            uint32_t rem = item.delay_us;
            while (rem > 0U) {
                pthread_mutex_lock(&st->copy5_lock);
                bool abort_sleep = st->copy5_stop || (st->copy5_flush_gen != item.flush_gen);
                pthread_mutex_unlock(&st->copy5_lock);
                if (abort_sleep || st->device_lost) { aborted = true; break; }
                uint32_t step = (rem > 200U) ? 200U : rem;
                usleep(step);
                rem -= step;
            }
            if (!aborted && !st->device_lost) {
                atomic_fetch_add_explicit(&st->copy5_stat_slept, 1ULL, memory_order_relaxed);
            }
        }
        if (aborted) {
            atomic_fetch_add_explicit(&st->copy5_stat_flushed, 1ULL, memory_order_relaxed);
        }

        if (item.chan && !st->device_lost && item.chan->in_use && item.chan->rm_alive && item.chan->ch_ptr) {
            (void)nvgpu_vk_chan_submit_now(st->ctx, st, item.chan,
                                           item.waits, item.wait_count,
                                           item.execs, item.exec_count,
                                           item.signals, item.signal_count);
        }

        pthread_mutex_lock(&st->copy5_lock);
        st->copy5_inflight_chan = NULL;
        if (item.chan) {
            atomic_fetch_sub_explicit(&item.chan->copy5_queued_cnt, 1U, memory_order_release);
        }
        pthread_cond_broadcast(&st->copy5_cond);
        pthread_mutex_unlock(&st->copy5_lock);
    }
    return NULL;
}

static bool vk_copy5_ensure_thread_locked(NVGPUVkState *st) {
    if (st->copy5_thread_started) return true;
    if (st->copy5_stop) return false;
    if (pthread_create(&st->copy5_thread, NULL, vk_copy5_thread_main, st) == 0) {
        st->copy5_thread_started = true;
        return true;
    }
    return false;
}

static void vk_copy5_flush_chan(NVGPUVkState *st, NVGPUVkChannel *chan) {
    if (!st || !st->copy5_thread_started) return;
    if (chan != NULL &&
        atomic_load_explicit(&chan->copy5_queued_cnt, memory_order_acquire) == 0U) {
        return;
    }
    pthread_mutex_lock(&st->copy5_lock);
    for (;;) {
        bool found = (chan == NULL) ? (st->copy5_count > 0U || st->copy5_inflight_chan != NULL)
                                    : (st->copy5_inflight_chan == chan);
        if (!found && chan != NULL) {
            for (uint32_t i = 0; i < st->copy5_count; i++) {
                uint32_t idx = (st->copy5_head + i) & 15U;
                if (st->copy5_q[idx].chan == chan) { found = true; break; }
            }
        }
        if (!found) break;
        st->copy5_flush_gen++;
        pthread_cond_broadcast(&st->copy5_cond);
        pthread_cond_wait(&st->copy5_cond, &st->copy5_lock);
    }
    pthread_mutex_unlock(&st->copy5_lock);
}

static void vk_copy5_stop(NVGPUVkState *st) {
    if (!st || !st->copy5_thread_started) return;
    pthread_mutex_lock(&st->copy5_lock);
    st->copy5_stop = true;
    st->copy5_flush_gen++;
    pthread_cond_broadcast(&st->copy5_cond);
    pthread_mutex_unlock(&st->copy5_lock);
    pthread_join(st->copy5_thread, NULL);
    st->copy5_thread_started = false;
}

void nvgpu_vk_teardown_phase1_rm(NVGPUContext *ctx, bool channels_clean) {
    if (!ctx) return;
    NVGPUVkState **slot = nvgpu_ctx_vk_state_slot(ctx);
    NVGPUVkState *st = *slot;
    if (!st) return;

    vk_copy5_stop(st);
    NVGPURm *rm = nvgpu_ctx_get_rm(ctx);
    NVGPUGsp *gsp = nvgpu_ctx_get_gsp(ctx);
    if (rm) {
        pthread_mutex_lock(&st->rm_lock);
        nvgpu_mmu_attach_bar1_pool(rm, NULL, 0);
        pthread_mutex_unlock(&st->rm_lock);
    }
    if (channels_clean && rm && gsp && gsp->booted) {
        if (st->disp) {
            nvgpu_disp_shutdown_rm(st->disp);
        }
        for (NVGPUVkChannel *c = st->chan_list; c; c = c->next) {
            if (c->rm_alive) {
                if (nvgpu_vk_chan_sync(ctx, c, 1000) != 0) {
                    vk_mark_device_lost(st);
                    gsp->force_flr = true;
                    return;
                }
                if (!c->borrows_rm_ce) {
                    nvgpu_channel_destroy(rm, &c->ch);
                } else {
                    if (c->ch_ptr == &rm->ce2_chan) st->rm_ce2_borrowed = false;
                    else st->rm_ce_borrowed = false;
                }
                c->rm_alive = false;
            }
        }
    }
}

void nvgpu_vk_teardown_phase2_pre_flr(NVGPUContext *ctx) {
    if (!ctx) return;
    NVGPUVkState **slot = nvgpu_ctx_vk_state_slot(ctx);
    NVGPUVkState *st = *slot;
    if (!st) return;

    st->irq_stopping = true;
    NVGPUGsp *gsp = nvgpu_ctx_get_gsp(ctx);
    NVGPUClient *c = nvgpu_ctx_get_client(ctx);
    if (!st->device_lost && gsp && gsp->bar0 && gsp->booted && st->irq_ready) {
        vk_bar0_wr32(gsp, REG_NV_VF_CPU_INTR_TOP_EN_CLEAR(0), 0x1U);
        vk_bar0_wr32(gsp, REG_NV_VF_CPU_INTR_LEAF_EN_CLEAR(0), 0xFFFFFFFFU);
        vk_bar0_wr32(gsp, REG_NV_VF_CPU_INTR_LEAF_EN_CLEAR(1), 0xFFFFFFFFU);
    }
    if (c && st->irq_vec_mask) {
        for (uint32_t v = 0; v < 32; v++) {
            if (st->irq_vec_mask & (1U << v)) {
                NVGPUIRQConfig cfg;
                memset(&cfg, 0, sizeof(cfg));
                cfg.vector = v;
                cfg.enable = 0U;
                nvgpu_configure_irq(c, &cfg);
            }
        }
        st->irq_vec_mask = 0;
    }
    if (st->irq_thread_started) {
        pthread_mutex_lock(&st->irq_lock);
        if (st->irq_runloop) {
            CFRunLoopStop(st->irq_runloop);
        }
        pthread_mutex_unlock(&st->irq_lock);
        pthread_join(st->irq_thread, NULL);
        st->irq_thread_started = false;
    }
    if (st->irq_runloop) {
        CFRelease(st->irq_runloop);
        st->irq_runloop = NULL;
    }
}

void nvgpu_vk_teardown_phase3_dma(NVGPUContext *ctx) {
    if (!ctx) return;
    NVGPUVkState **slot = nvgpu_ctx_vk_state_slot(ctx);
    NVGPUVkState *st = *slot;
    if (!st) return;

    NVGPUClient *c = nvgpu_ctx_get_client(ctx);

    /* Free all Vulkan channel DMA buffers (BusMaster is guaranteed 0) */
    NVGPUVkChannel *ch = st->chan_list;
    while (ch) {
        NVGPUVkChannel *next = ch->next;
        if (!ch->borrows_rm_ce) {
            nvgpu_channel_free_dma(c, &ch->ch);
        }
        pthread_mutex_destroy(&ch->sync_lock);
        pthread_mutex_destroy(&ch->lock);
        free(ch->profile);
        free(ch);
        ch = next;
    }
    st->chan_list = NULL;

    if (st->disp) {
        nvgpu_disp_free_dma(st->disp);
        free(st->disp);
        st->disp = NULL;
    }

    /* Free semaphore pool DMA buffer (+ unmap/close shm FD if pinned) */
    if (st->dma_sem_pool.mapped_ptr || st->dma_sem_pool.info.size) {
        nvgpu_dma_free(c, &st->dma_sem_pool);
    }
    if (st->sem_pool_pinned && st->sem_pool_cpu) {
        munmap(st->sem_pool_cpu, NVGPU_VK_SEM_POOL_BYTES);
    }
    if (st->sem_pool_fd >= 0) close(st->sem_pool_fd);

    /* Free all persistent GART slabs (BusMaster is guaranteed 0) */
    for (uint32_t i = 0; i < st->num_slabs; i++) {
        if (st->slabs[i].dma.mapped_ptr || st->slabs[i].dma.info.size) {
            nvgpu_dma_free(c, &st->slabs[i].dma);
        }
        if (st->slabs[i].is_pinned_shm && st->slabs[i].cpu) {
            munmap(st->slabs[i].cpu, (size_t)st->slabs[i].size);
        }
        if (st->slabs[i].shm_fd >= 0) close(st->slabs[i].shm_fd);
    }
    nvgpu_mmu_attach_bar1_pool(nvgpu_ctx_get_rm(ctx), NULL, 0);
    if (st->bar1_cpu) {
        nvgpu_unmap_bar(c, 1);
        st->bar1_cpu = NULL;
    }
    if (st->bar1_pd1_pa) {
        NVGPURm *rm = nvgpu_ctx_get_rm(ctx);
        NVGPUGsp *gsp = nvgpu_ctx_get_gsp(ctx);
        bool cleared_any = false;
        if (st->bar1_mmu_slot_count > 0U && st->bar1_pd0_pa[0]) {
            uint64_t zero_dpde[2] = { 0ULL, 0ULL };
            for (uint32_t s = 0; s < st->bar1_mmu_slot_count; s++) {
                uint32_t hw = NVGPU_VK_BAR1_BASE_SLOT + st->bar1_mmu_slot_start + s;
                if (hw < 256U) {
                    nvgpu_vk_vram_write_pramin(ctx, st->bar1_pd0_pa[0] + (uint64_t)hw * 16ULL, zero_dpde, 16);
                    cleared_any = true;
                }
            }
            st->bar1_mmu_slot_count = 0U;
        }
        for (uint32_t p = 0; p < st->bar1_num_pd0; p++) {
            if (st->bar1_pd0_owned[p] && st->bar1_pd0_pa[p]) {
                uint64_t zero_pde = 0ULL;
                nvgpu_vk_vram_write_pramin(ctx, st->bar1_pd1_pa + (uint64_t)p * 8ULL, &zero_pde, 8);
                cleared_any = true;
            }
        }
        if (cleared_any && gsp && gsp->bar0) {
            vk_bar0_wr32(gsp, 0xB830B0U, 0x80000043U);
        }
        if (rm) {
            for (uint32_t p = 0; p < st->bar1_num_pd0; p++) {
                if (st->bar1_pd0_owned[p] && st->bar1_pd0_pa[p]) {
                    pthread_mutex_lock(&st->rm_lock);
                    nvgpu_vram_free_phys(rm, st->bar1_pd0_pa[p], 4096ULL);
                    pthread_mutex_unlock(&st->rm_lock);
                    st->bar1_pd0_owned[p] = false;
                    st->bar1_pd0_pa[p] = 0ULL;
                }
            }
        }
    }
    free(st->bar1_slots);
    st->bar1_slots = NULL;
    st->bar1_num_slots = 0;
    st->num_slabs = 0;
    free(st->gart_free);
    st->gart_free = NULL;

    pthread_mutex_destroy(&st->bar1_lock);
    while (st->observers) {
        ExportObserver *o = st->observers;
        st->observers = o->next;
        close(o->fd);
        free(o);
    }
    pthread_mutex_destroy(&st->ext_lock);
    pthread_cond_destroy(&st->irq_cond);
    pthread_mutex_destroy(&st->irq_lock);
    pthread_mutex_destroy(&st->sem_lock);
    pthread_mutex_destroy(&st->gart_lock);
    pthread_mutex_destroy(&st->rm_lock);
    free(st);
    *slot = NULL;
}

/* =========================================================================
 * Public Vulkan KMD API
 * ========================================================================= */
static const char *resolve_fw_dir(const char *fw_dir) {
    if (fw_dir && fw_dir[0] != '\0') return fw_dir;
    const char *env = getenv("NVGPU_FW_DIR");
    if (env && env[0] != '\0') return env;

    /* Resolve firmware relative to libnvgpu_compute.dylib (e.g. compute/build/../firmware) */
    static char rel_fw_buf[1024];
    Dl_info dli;
    struct stat sb;
    if (dladdr((const void *)resolve_fw_dir, &dli) && dli.dli_fname && dli.dli_fname[0]) {
        const char *slash = strrchr(dli.dli_fname, '/');
        if (slash) {
            size_t dir_len = (size_t)(slash - dli.dli_fname);
            const char *suffixes[] = { "/../firmware", "/firmware" };
            for (size_t i = 0; i < sizeof(suffixes) / sizeof(suffixes[0]); i++) {
                if (dir_len + strlen(suffixes[i]) + 1 < sizeof(rel_fw_buf)) {
                    memcpy(rel_fw_buf, dli.dli_fname, dir_len);
                    strcpy(rel_fw_buf + dir_len, suffixes[i]);
                    if (stat(rel_fw_buf, &sb) == 0 && S_ISDIR(sb.st_mode))
                        return rel_fw_buf;
                }
            }
        }
    }

    static const char *defaults[] = {
        "./compute/firmware",
        "./firmware",
    };
    for (size_t i = 0; i < sizeof(defaults) / sizeof(defaults[0]); i++) {
        if (stat(defaults[i], &sb) == 0 && S_ISDIR(sb.st_mode)) {
            return defaults[i];
        }
    }
    return defaults[0];
}

bool nvgpu_vk_is_broker_client(NVGPUContext *ctx) {
    return nvgpu_vk_is_remote_ptr(ctx);
}

int nvgpu_vk_probe(NVGPUVkDeviceInfo *out_info) {
    /* 1. Try multi-process GPU broker first if listening */
    int rc = nvgpu_vk_remote_probe(out_info);
    if (rc != NVGPU_REMOTE_ABSENT) return rc;

    /* 2. If this process already holds the booted persistent GPU context, answer directly
     * without opening a competing IOKit user client handle! */
    pthread_mutex_lock(&g_vk_singleton_lock);
    NVGPUContext *existing = g_vk_singleton_ctx;
    pthread_mutex_unlock(&g_vk_singleton_lock);
    if (existing) {
        return out_info ? nvgpu_vk_get_info(existing, out_info) : 0;
    }

    NVGPUClient c;
    if (nvgpu_open(&c, 0) != 0) {
        return -1;
    }
    if (c.info.vendor_id != 0x10de || !nvgpu_is_blackwell_gb20x_device(c.info.device_id)) {
        nvgpu_close(&c);
        return -ENODEV;
    }
    nvgpu_try_auto_rebar(&c);
    if (out_info) {
        fill_device_info_from_client(&c, NULL, c.info.num_irq_vectors > 0, out_info);
    }
    nvgpu_close(&c);
    return 0;
}

int nvgpu_vk_open(const char *fw_dir, NVGPUContext **out_ctx) {
    if (!out_ctx) return -1;
    *out_ctx = NULL;

    /* 1. Connect transparently to nvgpu-brokerd if running (zero-copy multi-process sharing!) */
    int rc = nvgpu_vk_remote_open(out_ctx);
    if (rc != NVGPU_REMOTE_ABSENT) return rc;

    pthread_mutex_lock(&g_vk_singleton_lock);
    if (g_vk_singleton_ctx) {
        g_vk_singleton_refs++;
        *out_ctx = g_vk_singleton_ctx;
        pthread_mutex_unlock(&g_vk_singleton_lock);
        return 0;
    }

    int lock_fd = -1;
    if (getenv("NVGPU_BROKER_INTERNAL") == NULL) {
        lock_fd = vk_acquire_hw_lock();
        if (lock_fd < 0) {
            perror("[vk] Cannot acquire exclusive hardware ownership lock");
            pthread_mutex_unlock(&g_vk_singleton_lock);
            return -1;
        }
    }

    const char *resolved = resolve_fw_dir(fw_dir);
    NVGPUContext *ctx = NULL;
    if (nvgpu_ctx_create(resolved, &ctx) != 0) {
        if (lock_fd >= 0) close(lock_fd);
        pthread_mutex_unlock(&g_vk_singleton_lock);
        return -1;
    }
    if (!vk_ensure_state(ctx)) {
        nvgpu_ctx_destroy(ctx);
        if (lock_fd >= 0) close(lock_fd);
        pthread_mutex_unlock(&g_vk_singleton_lock);
        return -1;
    }
    g_vk_singleton_ctx = ctx;
    g_vk_singleton_refs = 1;
    g_vk_hw_lock_fd = lock_fd;
    if (!g_vk_atexit_reg) {
        atexit(vk_singleton_atexit);
        g_vk_atexit_reg = true;
    }
    pthread_mutex_unlock(&g_vk_singleton_lock);

    *out_ctx = ctx;
    return 0;
}

void nvgpu_vk_close(NVGPUContext *ctx) {
    (void)nvgpu_vk_close_checked(ctx);
}

int nvgpu_vk_close_checked(NVGPUContext *ctx) {
    if (!ctx) return 0;
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        nvgpu_vk_remote_close(ctx);
        return 0;
    }
    bool destroy_now = false;
    int lock_fd = -1;
    pthread_mutex_lock(&g_vk_singleton_lock);
    if (ctx == g_vk_singleton_ctx) {
        if (g_vk_singleton_refs > 0) g_vk_singleton_refs--;
        if (g_vk_singleton_refs == 0 && getenv("NVGPU_VK_NO_PERSIST") != NULL) {
            g_vk_singleton_ctx = NULL;
            lock_fd = g_vk_hw_lock_fd;
            g_vk_hw_lock_fd = -1;
            destroy_now = true;
        }
    } else {
        destroy_now = true;
    }
    pthread_mutex_unlock(&g_vk_singleton_lock);

    if (!destroy_now) return 0;
    int rc = nvgpu_ctx_destroy_checked(ctx);
    if (lock_fd >= 0) close(lock_fd);
    return rc;
}

int nvgpu_vk_shutdown_checked(void) {
    pthread_mutex_lock(&g_vk_singleton_lock);
    NVGPUContext *ctx = g_vk_singleton_ctx;
    int lock_fd = g_vk_hw_lock_fd;
    g_vk_singleton_ctx = NULL;
    g_vk_singleton_refs = 0;
    g_vk_hw_lock_fd = -1;
    pthread_mutex_unlock(&g_vk_singleton_lock);
    int rc = ctx ? nvgpu_ctx_destroy_checked(ctx) : 0;
    if (lock_fd >= 0) close(lock_fd);
    return rc;
}

uint64_t nvgpu_vk_get_vram_used_active(void) {
    uint64_t rv = nvgpu_vk_remote_get_vram_used_active();
    if (rv > 0) return rv;
    pthread_mutex_lock(&g_vk_singleton_lock);
    NVGPUContext *ctx = g_vk_singleton_ctx;
    uint64_t used = ctx ? nvgpu_vk_get_vram_used(ctx) : 0ULL;
    pthread_mutex_unlock(&g_vk_singleton_lock);
    return used;
}

uint64_t nvgpu_vk_get_gart_used_active(void) {
    uint64_t rv = nvgpu_vk_remote_get_gart_used_active();
    if (rv != UINT64_MAX) return rv;
    pthread_mutex_lock(&g_vk_singleton_lock);
    NVGPUContext *ctx = g_vk_singleton_ctx;
    uint64_t used = 0ULL;
    if (ctx) {
        NVGPUVkState *st = *nvgpu_ctx_vk_state_slot(ctx);
        if (st && st->sem_pool_cpu) {
            const uint64_t *used_slot = (const uint64_t *)(st->sem_pool_cpu + NVGPU_VK_GART_USED_OFFSET);
            used = __atomic_load_n(used_slot, __ATOMIC_ACQUIRE);
        }
    }
    pthread_mutex_unlock(&g_vk_singleton_lock);
    return used;
}

uint64_t nvgpu_vk_get_gart_available_active(void) {
    uint64_t available = nvgpu_vk_remote_get_gart_available_active();
    if (available != UINT64_MAX) return available;
    pthread_mutex_lock(&g_vk_singleton_lock);
    NVGPUContext *ctx = g_vk_singleton_ctx;
    NVGPUVkState *st = ctx ? *nvgpu_ctx_vk_state_slot(ctx) : NULL;
    if (st && st->sem_pool_cpu) {
        const uint64_t *slot = (const uint64_t *)(st->sem_pool_cpu + NVGPU_VK_GART_AVAILABLE_OFFSET);
        available = __atomic_load_n(slot, __ATOMIC_ACQUIRE);
    }
    pthread_mutex_unlock(&g_vk_singleton_lock);
    return available;
}

uint64_t nvgpu_vk_get_gart_budget_active(void) {
    uint64_t rv = nvgpu_vk_remote_get_gart_budget_active();
    if (rv > 0ULL) return rv;
    return NVGPU_VK_GART_BUDGET_BYTES;
}

uint32_t nvgpu_vk_get_active_context_refs(void) {
    pthread_mutex_lock(&g_vk_singleton_lock);
    uint32_t refs = g_vk_singleton_refs;
    pthread_mutex_unlock(&g_vk_singleton_lock);
    return refs;
}

int nvgpu_vk_get_info(NVGPUContext *ctx, NVGPUVkDeviceInfo *out_info) {
    if (!ctx || !out_info) return -1;
    if (nvgpu_vk_is_remote_ptr(ctx)) return nvgpu_vk_remote_get_info(ctx, out_info);
    NVGPUVkState *st = vk_ensure_state(ctx);
    fill_device_info_from_client(nvgpu_ctx_get_client(ctx),
                                 nvgpu_ctx_get_props_ptr(ctx),
                                 st ? st->irq_ready : false,
                                 out_info);
    NVGPURm *rm = nvgpu_ctx_get_rm(ctx);
    if (rm && rm->has_zcull_info) {
        out_info->has_zcull_info = true;
        out_info->zcull_info     = rm->zcull_info;
    }
    return 0;
}

uint64_t nvgpu_vk_get_vram_used(NVGPUContext *ctx) {
    if (!ctx) return 0;
    if (nvgpu_vk_is_remote_ptr(ctx)) return nvgpu_vk_remote_get_vram_used(ctx);
    NVGPUVkState *st = *nvgpu_ctx_vk_state_slot(ctx);
    NVGPUVramStats vs = {0};
    if (st) pthread_mutex_lock(&st->rm_lock);
    int rc = nvgpu_vram_get_stats(ctx, &vs);
    if (st) pthread_mutex_unlock(&st->rm_lock);
    if (rc == 0 && st && st->sem_pool_cpu) {
        uint64_t *slot = (uint64_t *)(st->sem_pool_cpu + NVGPU_VK_SHARED_VRAM_USED_OFFSET);
        __atomic_store_n(slot, NVGPU_VK_TELEM_VALID_BIT | (vs.used_bytes & ~NVGPU_VK_TELEM_VALID_BIT), __ATOMIC_RELEASE);
    }
    return rc == 0 ? vs.used_bytes : 0;
}

uint64_t nvgpu_vk_get_gpu_timestamp(NVGPUContext *ctx) {
    if (nvgpu_vk_is_remote_ptr(ctx)) return nvgpu_vk_remote_get_gpu_timestamp(ctx);
    return nvgpu_ctx_read_ptimer_ns(ctx);
}

/* =========================================================================
 * Physical VRAM & DART GART Slab Allocation
 * ========================================================================= */
/* An exporter can free its allocation before the receiving process imports
 * it. Both token descriptors and successful imports own references. Never
 * call into a backing allocator with ext_lock held (gart_lock nests it). */
static bool defer_export_free(NVGPUVkState *st, uint64_t addr, uint64_t size,
                              bool gart, bool bar1) {
    bool deferred = false;
    pthread_mutex_lock(&st->ext_lock);
    for (unsigned i = 0; st->live_exports && i < NVGPU_VK_MAX_EXPORTS; i++) {
        ExportedMemEntry *e = &st->exports[i];
        if (e->in_use && e->phys_or_iova == addr && e->is_gart == gart) {
            e->free_size = size;
            e->bar1 = bar1;
            e->pending_free = deferred = true;
            break;
        }
    }
    pthread_mutex_unlock(&st->ext_lock);
    return deferred;
}

int nvgpu_vk_alloc_vram(NVGPUContext *ctx, uint64_t size, uint64_t align, uint64_t *out_phys) {
    if (nvgpu_vk_is_remote_ptr(ctx)) return nvgpu_vk_remote_alloc_vram(ctx, size, align, out_phys);
    nvgpu_vk_broker_reap_exports(ctx);
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || !out_phys || size == 0) return -1;
    pthread_mutex_lock(&st->rm_lock);
    int rc = nvgpu_vram_alloc_phys(nvgpu_ctx_get_rm(ctx), size, align, out_phys);
    pthread_mutex_unlock(&st->rm_lock);
    if (rc == 0) {
        atomic_fetch_add_explicit(&st->vram_alloc_cnt, 1, memory_order_relaxed);
        atomic_fetch_add_explicit(&st->vram_alloc_bytes, size, memory_order_relaxed);
        vk_publish_vram_used(ctx, st);
    }
    return rc;
}

void nvgpu_vk_free_vram(NVGPUContext *ctx, uint64_t phys, uint64_t size) {
    if (nvgpu_vk_is_remote_ptr(ctx)) { nvgpu_vk_remote_free_vram(ctx, phys, size); return; }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || size == 0) return;
    if (defer_export_free(st, phys, size, false, false)) return;
    pthread_mutex_lock(&st->rm_lock);
    nvgpu_vram_free_phys(nvgpu_ctx_get_rm(ctx), phys, size);
    pthread_mutex_unlock(&st->rm_lock);
    vk_publish_vram_used(ctx, st);
}

int nvgpu_vk_alloc_gart(NVGPUContext *ctx, uint64_t size, uint64_t align,
                        uint64_t *out_iova, void **out_cpu_ptr) {
    if (nvgpu_vk_is_remote_ptr(ctx)) return nvgpu_vk_remote_alloc_gart(ctx, size, align, out_iova, out_cpu_ptr);
    nvgpu_vk_broker_reap_exports(ctx);
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || !out_iova || size == 0) return -1;
    /* Align to Apple Silicon 16 KB VM page size for zero-copy Metal WSI & VK_EXT_map_memory_placed */
    if (size > NVGPU_VK_GART_BUDGET_BYTES || (align & (align - 1)) ||
        align > (1ULL << 32)) return -1;
    if (align < NVGPU_VK_GART_MIN_ALIGN_BYTES) align = NVGPU_VK_GART_MIN_ALIGN_BYTES;
    uint64_t sz = vk_align_up(size, NVGPU_VK_GART_MIN_ALIGN_BYTES);

    pthread_mutex_lock(&st->gart_lock);
    uint64_t iova = 0;
    bool want_small = (sz < NVGPU_VK_GART_SMALL_THRESHOLD_BYTES);
    bool ok = gart_freelist_alloc_class(st, sz, align, true, want_small, &iova);
    if (!ok) {
        /* Every synthetic slab base is already 4 GiB aligned. Adding an
         * entire alignment quantum here needlessly consumes DART space. */
        if (gart_add_slab_locked(st, sz, want_small) == 0) {
            ok = gart_freelist_alloc_class(st, sz, align, true, want_small, &iova);
        }
        /* Last resort at the DART ceiling: spill into opposite-class free space
         * before failing with OOM. */
        if (!ok) {
            ok = gart_freelist_alloc_class(st, sz, align, false, want_small, &iova);
        }
    }
    void *cpu = ok ? gart_iova_to_cpu(st, iova, sz) : NULL;
    if (ok && !cpu) {
        fprintf(stderr, "[vk-gart] BUG: gart_iova_to_cpu failed for iova=0x%llx sz=%llu\n",
                (unsigned long long)iova, (unsigned long long)sz);
        gart_freelist_insert(st, iova, sz);
        ok = false;
    }
    if (ok) vk_publish_gart_stats_locked(st);
    pthread_mutex_unlock(&st->gart_lock);

    if (!ok || !cpu) return -1;
    atomic_fetch_add_explicit(&st->gart_alloc_cnt, 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&st->gart_alloc_bytes, sz, memory_order_relaxed);
    /* Note: Fresh slabs are zeroed once on creation; skip redundant memset on reused staging ranges. */
    *out_iova = iova;
    if (out_cpu_ptr) *out_cpu_ptr = cpu;
    return 0;
}

void nvgpu_vk_free_gart(NVGPUContext *ctx, uint64_t iova, uint64_t size) {
    if (nvgpu_vk_is_remote_ptr(ctx)) { nvgpu_vk_remote_free_gart(ctx, iova, size); return; }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || size == 0) return;
    uint64_t sz = vk_align_up(size, NVGPU_VK_GART_MIN_ALIGN_BYTES);
    if (defer_export_free(st, iova, size, true, false)) return;
    pthread_mutex_lock(&st->gart_lock);
    gart_freelist_insert(st, iova, sz);
    vk_publish_gart_stats_locked(st);
    pthread_mutex_unlock(&st->gart_lock);
}

/* =========================================================================
 * 57-bit MMU v3 Virtual Address Space Operations
 * ========================================================================= */
/* Keep broker RM allocations within the range recycled by va_free.
 * Leave [16,64) GiB as headroom for internal channel allocations.
 * Reserve the selected address under rm_lock before touching sparse PTEs. */
#define BROKER_RM_VA_LIMIT (16ULL << 30)
static uint64_t broker_va_candidate(const NVGPURm *rm, uint64_t sz, uint64_t align) {
    if (align < 4096) align = 4096;
    if ((align & (align - 1)) || align >= BROKER_RM_VA_LIMIT ||
        !sz || sz > BROKER_RM_VA_LIMIT) return 0;
    for (uint32_t i = 0; i < rm->va_free_count; i++) {
        NVGPUVramRange r = rm->va_free_list[i];
        if (r.base >= BROKER_RM_VA_LIMIT) continue;
        uint64_t addr = vk_align_up(r.base, align);
        if (addr && addr <= BROKER_RM_VA_LIMIT - sz && addr - r.base + sz <= r.size)
            return addr;
    }
    if (rm->mmu.next_gpu_va >= BROKER_RM_VA_LIMIT) return 0;
    uint64_t addr = vk_align_up(rm->mmu.next_gpu_va, align);
    return addr <= BROKER_RM_VA_LIMIT - sz ? addr : 0;
}

static int vk_va_alloc_local(NVGPUContext *ctx, uint64_t size, uint64_t align,
                             uint64_t fixed_va, bool sparse, uint64_t *out_va, bool broker) {
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || !out_va || size == 0) return -1;
    NVGPURm *rm = nvgpu_ctx_get_rm(ctx);
    uint64_t sz = vk_align_up(size, 4096ULL);

    pthread_mutex_lock(&st->rm_lock);
    uint64_t va = 0;
    if (broker) {
        if (!fixed_va) fixed_va = broker_va_candidate(rm, sz, align);
        if (!fixed_va || size > BROKER_RM_VA_LIMIT || fixed_va > BROKER_RM_VA_LIMIT - sz) {
            pthread_mutex_unlock(&st->rm_lock);
            return -1;
        }
    }
    if (fixed_va != 0ULL) {
        if (nvgpu_mmu_reserve_va_fixed(rm, fixed_va, sz) != 0) {
            pthread_mutex_unlock(&st->rm_lock);
            return -1;
        }
        va = fixed_va;
    } else {
        va = nvgpu_mmu_alloc_va(rm, sz, align);
    }

    if (sparse) {
        if (nvgpu_mmu_map_sparse(rm, va, sz, true) != 0) {
            nvgpu_mmu_free_va(rm, va, sz);
            pthread_mutex_unlock(&st->rm_lock);
            return -1;
        }
    }
    pthread_mutex_unlock(&st->rm_lock);

    *out_va = va;
    return 0;
}

int nvgpu_vk_va_alloc(NVGPUContext *ctx, uint64_t size, uint64_t align,
                      uint64_t fixed_va, bool sparse, uint64_t *out_va) {
    if (nvgpu_vk_is_remote_ptr(ctx)) return nvgpu_vk_remote_va_alloc(ctx, size, align, fixed_va, sparse, out_va);
    return vk_va_alloc_local(ctx, size, align, fixed_va, sparse, out_va, false);
}

int nvgpu_vk_broker_va_alloc(NVGPUContext *ctx, uint64_t size, uint64_t align,
                              uint64_t fixed_va, bool sparse, uint64_t *out_va) {
    return vk_va_alloc_local(ctx, size, align, fixed_va, sparse, out_va, true);
}

void nvgpu_vk_va_free(NVGPUContext *ctx, uint64_t gpu_va, uint64_t size) {
    if (nvgpu_vk_is_remote_ptr(ctx)) { nvgpu_vk_remote_va_free(ctx, gpu_va, size); return; }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || size == 0) return;
    NVGPURm *rm = nvgpu_ctx_get_rm(ctx);
    pthread_mutex_lock(&st->rm_lock);
    nvgpu_mmu_unmap(rm, gpu_va, size, true);
    if (gpu_va < BROKER_RM_VA_LIMIT) {
        nvgpu_mmu_free_va(rm, gpu_va, size);
    }
    pthread_mutex_unlock(&st->rm_lock);
}

static bool vk_mmu_defer_tlb_enabled(void) {
    static int s_en = -1;
    if (s_en < 0) {
        const char *e = getenv("NVGPU_MMU_DEFER_TLB");
        s_en = (e && e[0] == '0' && e[1] == '\0') ? 0 : 1;
    }
    return s_en != 0;
}

int nvgpu_vk_va_bind_mode(NVGPUContext *ctx, uint64_t gpu_va, uint64_t phys_or_iova,
                          uint64_t size, bool is_gart, uint8_t gart_cache_mode,
                          uint8_t pte_kind, bool invalidate_tlb) {
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        return nvgpu_vk_remote_va_bind_mode(ctx, gpu_va, phys_or_iova, size,
                                            is_gart, gart_cache_mode, pte_kind, invalidate_tlb);
    }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || size == 0) return -1;
    NVGPURm *rm = nvgpu_ctx_get_rm(ctx);
    const bool defer_tlb = invalidate_tlb && vk_mmu_defer_tlb_enabled();
    const bool do_inv = invalidate_tlb && !defer_tlb;

    if (is_gart) {
        /* Handle both single-segment and multi-segment DART-pinned shm GART slabs */
        uint32_t slab_idx = 0;
        uint64_t slab_off = 0;
        pthread_mutex_lock(&st->gart_lock);
        bool found = (gart_find_slab_locked(st, phys_or_iova, size, &slab_idx, &slab_off) == 0);
        const NVGPUDMABuffer *dma = found ? &st->slabs[slab_idx].dma : NULL;
        pthread_mutex_unlock(&st->gart_lock);

        const int mode = vk_gart_cached_mode();
        uint8_t eff_mode = NVGPU_VK_GART_UNCACHED;
        if (mode == 2) {
            eff_mode = NVGPU_VK_GART_CACHED_RW;
        } else if (mode == 1) {
            if (gart_cache_mode == NVGPU_VK_GART_UNCACHED)
                eff_mode = NVGPU_VK_GART_UNCACHED;
            else if (gart_cache_mode == NVGPU_VK_GART_CACHED_RO)
                eff_mode = NVGPU_VK_GART_CACHED_RO;
            else
                eff_mode = NVGPU_VK_GART_CACHED_RW;
        }
        const uint32_t gart_ap = (eff_mode != NVGPU_VK_GART_UNCACHED)
                                 ? NVGPU_MMU_APERTURE_SYSMEM_CACHED
                                 : NVGPU_MMU_APERTURE_SYSMEM_COH;
        if (eff_mode != NVGPU_VK_GART_UNCACHED) {
            atomic_store_explicit(&st->has_cached_gart_ro, true, memory_order_release);
            if (eff_mode == NVGPU_VK_GART_CACHED_RW) {
                atomic_store_explicit(&st->has_cached_gart_rw, true, memory_order_release);
                atomic_fetch_add_explicit(&st->gart_bind_cached, 1, memory_order_relaxed);
            } else {
                atomic_fetch_add_explicit(&st->gart_bind_cached_ro, 1, memory_order_relaxed);
            }
        } else {
            atomic_fetch_add_explicit(&st->gart_bind_coh, 1, memory_order_relaxed);
        }

        pthread_mutex_lock(&st->rm_lock);
        int rc = (found && dma)
                 ? vk_map_dma_to_mmu(rm, gpu_va, dma, slab_off, size, gart_ap, pte_kind, do_inv)
                 : nvgpu_mmu_map_ex(rm, gpu_va, phys_or_iova, size, gart_ap, pte_kind, do_inv);
        if (rc == 0 && defer_tlb) nvgpu_mmu_mark_tlb_dirty(rm);
        pthread_mutex_unlock(&st->rm_lock);
        return rc;
    }

    pthread_mutex_lock(&st->rm_lock);
    int rc = nvgpu_mmu_map_ex(rm, gpu_va, phys_or_iova, size, NVGPU_MMU_APERTURE_VIDMEM, pte_kind, do_inv);
    if (rc == 0 && defer_tlb) nvgpu_mmu_mark_tlb_dirty(rm);
    pthread_mutex_unlock(&st->rm_lock);
    return rc;
}

int nvgpu_vk_va_bind_ex(NVGPUContext *ctx, uint64_t gpu_va, uint64_t phys_or_iova,
                        uint64_t size, bool is_gart, bool gart_cached,
                        uint8_t pte_kind, bool invalidate_tlb) {
    return nvgpu_vk_va_bind_mode(ctx, gpu_va, phys_or_iova, size, is_gart,
                                 gart_cached ? NVGPU_VK_GART_CACHED_RW : NVGPU_VK_GART_UNCACHED,
                                 pte_kind, invalidate_tlb);
}

int nvgpu_vk_va_bind(NVGPUContext *ctx, uint64_t gpu_va, uint64_t phys_or_iova,
                     uint64_t size, bool is_gart, uint8_t pte_kind, bool invalidate_tlb) {
    return nvgpu_vk_va_bind_ex(ctx, gpu_va, phys_or_iova, size,
                               is_gart, false, pte_kind, invalidate_tlb);
}

int nvgpu_vk_va_unbind(NVGPUContext *ctx, uint64_t gpu_va, uint64_t size,
                       bool sparse, bool invalidate_tlb) {
    if (nvgpu_vk_is_remote_ptr(ctx)) return nvgpu_vk_remote_va_unbind(ctx, gpu_va, size, sparse, invalidate_tlb);
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || size == 0) return -1;
    NVGPURm *rm = nvgpu_ctx_get_rm(ctx);
    const bool defer_tlb = invalidate_tlb && vk_mmu_defer_tlb_enabled();
    const bool do_inv = invalidate_tlb && !defer_tlb;

    pthread_mutex_lock(&st->rm_lock);
    int rc = sparse ? nvgpu_mmu_map_sparse(rm, gpu_va, size, do_inv)
                    : nvgpu_mmu_unmap(rm, gpu_va, size, do_inv);
    if (rc == 0 && defer_tlb) nvgpu_mmu_mark_tlb_dirty(rm);
    pthread_mutex_unlock(&st->rm_lock);
    return rc;
}

int nvgpu_vk_tlb_invalidate(NVGPUContext *ctx) {
    if (nvgpu_vk_is_remote_ptr(ctx)) return nvgpu_vk_remote_tlb_invalidate(ctx);
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return -1;
    pthread_mutex_lock(&st->rm_lock);
    int rc = nvgpu_mmu_invalidate_tlb(nvgpu_ctx_get_rm(ctx));
    pthread_mutex_unlock(&st->rm_lock);
    return rc;
}

int nvgpu_vk_flush_binds(NVGPUContext *ctx) {
    if (nvgpu_vk_is_remote_ptr(ctx)) return nvgpu_vk_remote_flush_binds(ctx);
    return 0;
}

/* =========================================================================
 * 64-bit Hardware Timeline Semaphores + MSI-X Host Waits
 * ========================================================================= */
static inline volatile uint64_t *sem_cpu_ptr_for(NVGPUVkState *st, uint32_t id) {
    return (volatile uint64_t *)(st->sem_pool_cpu + (size_t)id * NVGPU_VK_SEM_STRIDE);
}

static inline uint64_t sem_gpu_va_for(NVGPUVkState *st, uint32_t id) {
    return st->sem_pool_gpu_va + (uint64_t)id * NVGPU_VK_SEM_STRIDE;
}

int nvgpu_vk_sem_alloc(NVGPUContext *ctx, uint64_t initial_val, NVGPUVkSem *out_sem) {
    if (nvgpu_vk_is_remote_ptr(ctx)) return nvgpu_vk_remote_sem_alloc(ctx, initial_val, out_sem);
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || !out_sem) return -1;

    pthread_mutex_lock(&st->sem_lock);
    uint32_t id = NVGPU_VK_MAX_SEMS;
    uint32_t cur = st->sem_alloc_cursor;
    for (uint32_t n = 0; n < NVGPU_VK_MAX_SEMS; n++) {
        uint32_t idx = (cur + n) & (NVGPU_VK_MAX_SEMS - 1U);
        if (!st->sem_used[idx]) {
            st->sem_used[idx] = 1;
            st->sem_alloc_cursor = (idx + 1U) & (NVGPU_VK_MAX_SEMS - 1U);
            id = idx;
            break;
        }
    }
    pthread_mutex_unlock(&st->sem_lock);
    if (id == NVGPU_VK_MAX_SEMS) return -1;

    volatile uint64_t *ptr = sem_cpu_ptr_for(st, id);
    __atomic_store_n((uint64_t *)ptr, initial_val, __ATOMIC_RELEASE);
    *((uint64_t *)ptr + 1) = 0ULL;
    __sync_synchronize();

    out_sem->id      = id;
    out_sem->gpu_va  = sem_gpu_va_for(st, id);
    out_sem->cpu_ptr = ptr;
    return 0;
}

void nvgpu_vk_sem_free(NVGPUContext *ctx, uint32_t sem_id) {
    if (nvgpu_vk_is_remote_ptr(ctx)) { nvgpu_vk_remote_sem_free(ctx, sem_id); return; }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || sem_id >= NVGPU_VK_MAX_SEMS) return;
    pthread_mutex_lock(&st->sem_lock);
    st->sem_used[sem_id] = 0;
    pthread_mutex_unlock(&st->sem_lock);
}

uint64_t nvgpu_vk_sem_get(NVGPUContext *ctx, uint32_t sem_id) {
    if (nvgpu_vk_is_remote_ptr(ctx)) return nvgpu_vk_remote_sem_get(ctx, sem_id);
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || sem_id >= NVGPU_VK_MAX_SEMS) return 0ULL;
    return __atomic_load_n((uint64_t *)sem_cpu_ptr_for(st, sem_id), __ATOMIC_ACQUIRE);
}

void nvgpu_vk_sem_signal_cpu(NVGPUContext *ctx, uint32_t sem_id, uint64_t value) {
    if (nvgpu_vk_is_remote_ptr(ctx)) { nvgpu_vk_remote_sem_signal_cpu(ctx, sem_id, value); return; }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || sem_id >= NVGPU_VK_MAX_SEMS) return;
    volatile uint64_t *ptr = sem_cpu_ptr_for(st, sem_id);
    __atomic_store_n((uint64_t *)ptr, value, __ATOMIC_RELEASE);
    __sync_synchronize();
    if (st->sem_pool_cpu) {
        uint32_t *epoch = (uint32_t *)(st->sem_pool_cpu + NVGPU_VK_IRQ_EPOCH_OFFSET);
        __atomic_add_fetch(epoch, 1U, __ATOMIC_RELEASE);
        os_sync_wake_by_address_all(epoch, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_SHARED);
    }

    pthread_mutex_lock(&st->irq_lock);
    pthread_cond_broadcast(&st->irq_cond);
    pthread_mutex_unlock(&st->irq_lock);
}

static bool sems_satisfied(NVGPUVkState *st, const uint32_t *sem_ids,
                           const uint64_t *values, uint32_t count, bool wait_any) {
    if (count == 0) return true;
    for (uint32_t i = 0; i < count; i++) {
        uint32_t id = sem_ids[i];
        if (id >= NVGPU_VK_MAX_SEMS) return false;
        uint64_t cur = __atomic_load_n((uint64_t *)sem_cpu_ptr_for(st, id), __ATOMIC_ACQUIRE);
        bool done = (cur >= values[i]);
        if (wait_any && done) return true;
        if (!wait_any && !done) return false;
    }
    return !wait_any;
}

int nvgpu_vk_sem_wait(NVGPUContext *ctx, const uint32_t *sem_ids,
                      const uint64_t *values, uint32_t count,
                      bool wait_any, uint64_t timeout_ns) {
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        return nvgpu_vk_remote_sem_wait(ctx, sem_ids, values, count, wait_any, timeout_ns);
    }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return -1;
    if (count == 0) return 0;

    if (sems_satisfied(st, sem_ids, values, count, wait_any)) return 0;
    if (timeout_ns == 0) return ETIMEDOUT;

    uint64_t start_ns = vk_now_ns();
    uint64_t deadline_ns = (timeout_ns > UINT64_MAX - start_ns) ? UINT64_MAX : (start_ns + timeout_ns);

    /* Fast adaptive spin (~50 us) for sub-100us GPU workloads */
    uint64_t spin_until = start_ns + 50000ULL;
    if (spin_until > deadline_ns) spin_until = deadline_ns;
    while (vk_now_ns() < spin_until) {
        if (sems_satisfied(st, sem_ids, values, count, wait_any)) return 0;
#if defined(__aarch64__)
        __asm__ volatile("yield" ::: "memory");
#elif defined(__x86_64__)
        __asm__ volatile("pause" ::: "memory");
#endif
    }

    /* Sleep on shared MSI-X / CPU-signal epoch futex (zero P-core busy-wait,
     * wakes immediately on MSI-X interrupts, local signals, or remote client signals!). */
    bool logged_hang = false;
    if (st->sem_pool_cpu) {
        uint32_t *epoch = (uint32_t *)(st->sem_pool_cpu + NVGPU_VK_IRQ_EPOCH_OFFSET);
        uint32_t *waiters = (uint32_t *)(void *)(st->sem_pool_cpu + NVGPU_VK_SEM_WAITERS_OFFSET);
        __atomic_fetch_add(waiters, 1U, __ATOMIC_ACQ_REL);
        int wret = 0;
        while (true) {
            uint32_t ep = __atomic_load_n(epoch, __ATOMIC_ACQUIRE);
            if (sems_satisfied(st, sem_ids, values, count, wait_any)) { wret = 0; break; }
            if (st->device_lost) { wret = -1; break; }
            uint64_t now = vk_now_ns();
            if (!logged_hang && (now - start_ns) >= 3000000000ULL) {
                logged_hang = true;
                fprintf(stderr, "[vk] sem_wait >3s (count=%u wait_any=%d):", count, (int)wait_any);
                for (uint32_t i = 0; i < count && i < 4U; i++) {
                    uint64_t cur = (sem_ids[i] < NVGPU_VK_MAX_SEMS)
                                       ? __atomic_load_n((uint64_t *)sem_cpu_ptr_for(st, sem_ids[i]), __ATOMIC_ACQUIRE)
                                       : ~0ULL;
                    fprintf(stderr, " [id=%u cur=%llu want=%llu]",
                            sem_ids[i], (unsigned long long)cur, (unsigned long long)values[i]);
                }
                fprintf(stderr, " irqs=%llu\n", (unsigned long long)st->irq_count);
            }
            if (now >= deadline_ns) { wret = ETIMEDOUT; break; }
            uint64_t slice_ns = 250000ULL;
            uint64_t rem_ns = deadline_ns - now;
            if (slice_ns > rem_ns) slice_ns = rem_ns;
            os_sync_wait_on_address_with_timeout(
                epoch, ep, sizeof(uint32_t),
                OS_SYNC_WAIT_ON_ADDRESS_SHARED,
                OS_CLOCK_MACH_ABSOLUTE_TIME, slice_ns);
        }
        __atomic_fetch_sub(waiters, 1U, __ATOMIC_RELEASE);
        return wret;
    }

    pthread_mutex_lock(&st->irq_lock);
    while (!sems_satisfied(st, sem_ids, values, count, wait_any)) {
        if (st->device_lost) {
            pthread_mutex_unlock(&st->irq_lock);
            return -1;
        }
        uint64_t now = vk_now_ns();
        if (!logged_hang && (now - start_ns) >= 3000000000ULL) {
            logged_hang = true;
            fprintf(stderr, "[vk] sem_wait >3s (count=%u wait_any=%d):", count, (int)wait_any);
            for (uint32_t i = 0; i < count && i < 4U; i++) {
                uint64_t cur = (sem_ids[i] < NVGPU_VK_MAX_SEMS)
                                   ? __atomic_load_n((uint64_t *)sem_cpu_ptr_for(st, sem_ids[i]), __ATOMIC_ACQUIRE)
                                   : ~0ULL;
                fprintf(stderr, " [id=%u cur=%llu want=%llu]",
                        sem_ids[i], (unsigned long long)cur, (unsigned long long)values[i]);
            }
            fprintf(stderr, " irqs=%llu\n", (unsigned long long)st->irq_count);
        }
        if (now >= deadline_ns) {
            pthread_mutex_unlock(&st->irq_lock);
            return ETIMEDOUT;
        }
        /* Wake immediately on MSI-X interrupt or safety-poll slice (2 ms when MSI-X active, 250 us fallback) */
        uint64_t slice_ns = st->irq_ready ? 2000000ULL : 250000ULL;
        uint64_t rem_ns = deadline_ns - now;
        if (slice_ns > rem_ns) slice_ns = rem_ns;

        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        uint64_t abs_ns = (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec + slice_ns;
        ts.tv_sec  = (time_t)(abs_ns / 1000000000ULL);
        ts.tv_nsec = (long)(abs_ns % 1000000000ULL);
        pthread_cond_timedwait(&st->irq_cond, &st->irq_lock, &ts);
    }
    pthread_mutex_unlock(&st->irq_lock);
    return 0;
}

uint64_t nvgpu_vk_get_irq_count(NVGPUContext *ctx) {
    if (nvgpu_vk_is_remote_ptr(ctx)) return nvgpu_vk_remote_get_irq_count(ctx);
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return 0ULL;
    return __atomic_load_n(&st->irq_count, __ATOMIC_RELAXED);
}

/* =========================================================================
 * Multi-Engine Vulkan Channels (GR0 3D+Compute+2D+I2M+GRCE & COPY5)
 * ========================================================================= */
typedef struct GrAttachCtx {
    NVGPUContext *ctx;
    uint32_t      engines_mask;
    uint32_t      primary_class;
} GrAttachCtx;

typedef struct NvB0B5AllocParamsLocal {
    uint32_t version;
    uint32_t engineType;
} NvB0B5AllocParamsLocal;

static int vk_gr_post_engine_cb(NVGPURm *rm, NVGPUChannel *ch, void *user_ctx) {
    GrAttachCtx *ac = (GrAttachCtx *)user_ctx;

    /* 1. Promote Golden GR context buffers for this GR0 channel */
    if (nvgpu_ctx_promote_gr_channel(rm, ch, ac->ctx) != 0) {
        return -1;
    }

    /* 2. Attach all additional requested engine classes onto this SYNC GR0 channel */
    if ((ac->engines_mask & NVGPU_VK_ENG_3D) && ac->primary_class != BLACKWELL_B) {
        if (nvgpu_channel_add_engine(rm, ch, BLACKWELL_B, NULL, 0, NULL) != 0) return -1;
    }
    if ((ac->engines_mask & NVGPU_VK_ENG_COMPUTE) && ac->primary_class != BLACKWELL_COMPUTE_B) {
        if (nvgpu_channel_add_engine(rm, ch, BLACKWELL_COMPUTE_B, NULL, 0, NULL) != 0) return -1;
    }
    if (ac->engines_mask & NVGPU_VK_ENG_M2MF) {
        if (nvgpu_channel_add_engine(rm, ch, BLACKWELL_INLINE_TO_MEMORY_A, NULL, 0, NULL) != 0) return -1;
    }
    if (ac->engines_mask & NVGPU_VK_ENG_2D) {
        if (nvgpu_channel_add_engine(rm, ch, FERMI_TWOD_A, NULL, 0, NULL) != 0) return -1;
    }
    if (ac->engines_mask & NVGPU_VK_ENG_COPY) {
        /* GRCE (COPY0, engineType=9) shares the GR0 TSG */
        NvB0B5AllocParamsLocal ce_p = { .version = 1U, .engineType = 9U };
        if (nvgpu_channel_add_engine(rm, ch, BLACKWELL_DMA_COPY_B, &ce_p, sizeof(ce_p), NULL) != 0) {
            return -1;
        }
    }
    return 0;
}

int nvgpu_vk_chan_create(NVGPUContext *ctx, uint32_t engines_mask, NVGPUVkChannel **out_chan) {
    if (nvgpu_vk_is_remote_ptr(ctx)) return nvgpu_vk_remote_chan_create(ctx, engines_mask, out_chan);
    NVGPUVkState *st = vk_ensure_state(ctx);
    const bool skip_l2_coh = (engines_mask & NVGPU_VK_CHAN_FLAG_NO_L2_COH) != 0;
    engines_mask &= ~NVGPU_VK_CHAN_FLAG_NO_L2_COH;
    if (!st || !out_chan || engines_mask == 0) return -1;
    *out_chan = NULL;

    NVGPUVkChannel *vkch = (NVGPUVkChannel *)calloc(1, sizeof(*vkch));
    if (!vkch) return -1;
    vkch->engines_mask = engines_mask;
    vkch->skip_l2_coh = skip_l2_coh;
    pthread_mutex_init(&vkch->lock, NULL);
    pthread_mutex_init(&vkch->sync_lock, NULL);

    NVGPUVkSem sync_sem;
    if (nvgpu_vk_sem_alloc(ctx, 0ULL, &sync_sem) != 0) {
        pthread_mutex_destroy(&vkch->sync_lock);
        pthread_mutex_destroy(&vkch->lock);
        free(vkch);
        return -1;
    }
    vkch->sync_sem_id = sync_sem.id;

    NVGPURm *rm = nvgpu_ctx_get_rm(ctx);
    bool needs_gr   = (engines_mask & (NVGPU_VK_ENG_3D | NVGPU_VK_ENG_2D |
                                       NVGPU_VK_ENG_M2MF | NVGPU_VK_ENG_COMPUTE)) != 0;
    bool needs_vdec = (engines_mask & NVGPU_VK_ENG_VDEC) != 0;
    bool needs_venc = (engines_mask & NVGPU_VK_ENG_VENC) != 0;
    bool needs_ofa  = (engines_mask & NVGPU_VK_ENG_OFA) != 0;
    uint32_t media_cls_eng = 0;

    pthread_mutex_lock(&st->rm_lock);
    int rc = 0;
    vkch->ch_ptr = &vkch->ch;
    if (needs_vdec) {
        /* 6th-Gen NVDEC0 (0xCFB0) dedicated hardware video decode channel */
        rc = nvgpu_ctx_create_nvdec_channel(ctx, &vkch->ch, &media_cls_eng);
    } else if (needs_venc) {
        /* 9th-Gen NVENC0 (0xCFB7) dedicated hardware video encode channel */
        rc = nvgpu_ctx_create_nvenc_channel(ctx, &vkch->ch, &media_cls_eng);
    } else if (needs_ofa) {
        /* Hardware Optical Flow Accelerator OFA0 (0xCFFA / 0xD1FA) channel */
        rc = nvgpu_ctx_create_ofa_channel(ctx, &vkch->ch, &media_cls_eng);
    } else if (needs_gr) {
        uint32_t primary_cls = (engines_mask & NVGPU_VK_ENG_3D) ? BLACKWELL_B : BLACKWELL_COMPUTE_B;
        GrAttachCtx ac = { .ctx = ctx, .engines_mask = engines_mask, .primary_class = primary_cls };
        /* SUBCONTEXT_SYNC (0) supports 3D (0xCE97), Compute (0xCEC0), I2M (0xCD40), 2D (0x902D), & GRCE (0xCAB5)! */
        rc = nvgpu_channel_create_ex(rm, &vkch->ch,
                                     NV2080_ENGINE_TYPE_GRAPHICS, primary_cls,
                                     0U /* SUBCONTEXT_SYNC */,
                                     NULL, 0,
                                     vk_gr_post_engine_cb, &ac);
    } else if (!st->rm_ce_borrowed && rm->ce_ready) {
        /* 1st Copy-only channel borrows COPY5 (et=14, PCE 2+3, independent runlist 0xd03800)
         * for true dual-CE hardware parallelism with GR0 + COPY0 (PCE 0+1)! */
        vkch->borrows_rm_ce = true;
        vkch->ch_ptr = &rm->ce_chan;
        st->rm_ce_borrowed = true;
        rc = 0;
    } else if (!st->rm_ce2_borrowed && rm->ce2_ready &&
               getenv("NVGPU_DUAL_CE") && !strcmp(getenv("NVGPU_DUAL_CE"), "1")) {
        /* COPY0 shares the base GR TSG. Lend it exclusively, with the
         * original context retaining ownership of its DMA and RM handles. */
        vkch->borrows_rm_ce = true;
        vkch->ch_ptr = &rm->ce2_chan;
        st->rm_ce2_borrowed = true;
    } else {
        /* Keep app transfer queues (!skip_l2_coh) on verified COPY5 (et=14, pce=0xc).
         * Route WSI blit readback queue (skip_l2_coh) onto a verified disjoint async CE
         * (e.g. GB205 COPY4 et=13, rl=0xd03400, pce=0x3) so dev->upload (COPY5) never
         * stalls behind Frame N's 1.1ms YCoCg422 G2H readback.
         * Kill-switch: NVGPU_WSI_DEDICATED_CE=0; override: NVGPU_WSI_CE_ET=<et>. */
        const char *wsi_ce_env = getenv("NVGPU_WSI_DEDICATED_CE");
        const bool wsi_ded_ce = !(wsi_ce_env && wsi_ce_env[0] == '0' && wsi_ce_env[1] == '\0');
        uint32_t chosen_et = 14U; /* COPY5 default */
        bool tried_ce2 = false;
        if (vkch->skip_l2_coh && wsi_ded_ce) {
            const uint32_t gr_rl = rm->eng_rl_pri[1U];
            const uint32_t c5_pce = rm->ce_pce_mask[14U];
            const char *pref_env = getenv("NVGPU_WSI_CE_ET");
            uint32_t pref = pref_env ? (uint32_t)atoi(pref_env) : 0U;
            if (pref == 9U && !st->rm_ce2_borrowed && rm->ce2_ready) {
                vkch->borrows_rm_ce = true;
                vkch->ch_ptr = &rm->ce2_chan;
                st->rm_ce2_borrowed = true;
                tried_ce2 = true;
                rc = 0;
            } else if (pref >= 9U && pref <= 18U && pref != 14U &&
                       rm->eng_rl_pri[pref] != 0U && rm->eng_rl_pri[pref] != gr_rl &&
                       rm->ce_pce_mask[pref] != 0U &&
                       (rm->ce_pce_mask[pref] & c5_pce) == 0U) {
                chosen_et = pref;
            } else {
                const uint32_t cands[2] = { 13U /* COPY4 */, 10U /* COPY1 */ };
                for (uint32_t ci = 0; ci < 2U; ci++) {
                    uint32_t et = cands[ci];
                    if (rm->eng_rl_pri[et] != 0U &&
                        rm->eng_rl_pri[et] != gr_rl &&
                        rm->ce_pce_mask[et] != 0U &&
                        (rm->ce_pce_mask[et] & c5_pce) == 0U) {
                        chosen_et = et;
                        break;
                    }
                }
            }
        }
        if (!tried_ce2) {
            struct { uint32_t version; uint32_t engineType; } ce_p = { 1U, chosen_et };
            rc = nvgpu_channel_create(rm, &vkch->ch, chosen_et, BLACKWELL_DMA_COPY_B, &ce_p, sizeof(ce_p));
            if (rc != 0 && chosen_et != 14U) {
                ce_p.engineType = 14U;
                rc = nvgpu_channel_create(rm, &vkch->ch, 14U, BLACKWELL_DMA_COPY_B, &ce_p, sizeof(ce_p));
            }
            if (rc != 0) {
                rc = nvgpu_channel_create_shared_ce(rm, nvgpu_ctx_get_gr_chan(ctx), &vkch->ch);
            }
        }
    }

    if (rc == 0) {
        vkch->rm_alive = true;
        vkch->in_use   = true;
        vkch->next     = st->chan_list;
        st->chan_list  = vkch;
    } else {
        /* Even on failure, keep DMA tracked in chan_list for Phase 3 DART-safe cleanup! */
        vkch->rm_alive = false;
        vkch->in_use   = false;
        vkch->next     = st->chan_list;
        st->chan_list  = vkch;
    }
    pthread_mutex_unlock(&st->rm_lock);

    if (rc != 0) {
        nvgpu_vk_sem_free(ctx, vkch->sync_sem_id);
        return -1;
    }

    /* Pre-bind all requested engine objects to Mesa NVK's fixed subchannels:
     *   subch 0 = 3D (0xCE97), 1 = Compute (0xCEC0), 2 = M2MF (0xCD40),
     *   3 = 2D (0x902D), 4 = Copy (0xCAB5) or NVDEC0 (0xCFB0). */
    {
        uint32_t init_pb[16];
        uint32_t n = 0;
        if (engines_mask & NVGPU_VK_ENG_3D) {
            init_pb[n++] = vk_pb_hdr_incr(0, 0x0000U, 1);
            init_pb[n++] = BLACKWELL_B;
        }
        if (engines_mask & NVGPU_VK_ENG_COMPUTE) {
            init_pb[n++] = vk_pb_hdr_incr(1, 0x0000U, 1);
            init_pb[n++] = BLACKWELL_COMPUTE_B;
        }
        if (engines_mask & NVGPU_VK_ENG_M2MF) {
            init_pb[n++] = vk_pb_hdr_incr(2, 0x0000U, 1);
            init_pb[n++] = BLACKWELL_INLINE_TO_MEMORY_A;
        }
        if (engines_mask & NVGPU_VK_ENG_2D) {
            init_pb[n++] = vk_pb_hdr_incr(3, 0x0000U, 1);
            init_pb[n++] = FERMI_TWOD_A;
        }
        if (engines_mask & NVGPU_VK_ENG_COPY) {
            init_pb[n++] = vk_pb_hdr_incr(4, 0x0000U, 1);
            init_pb[n++] = BLACKWELL_DMA_COPY_B;
        }
        if (engines_mask & NVGPU_VK_ENG_VDEC) {
            init_pb[n++] = vk_pb_hdr_incr(4, 0x0000U, 1);
            init_pb[n++] = media_cls_eng ? media_cls_eng : 0x0000CFB0U;
        }
        if (engines_mask & NVGPU_VK_ENG_VENC) {
            init_pb[n++] = vk_pb_hdr_incr(4, 0x0000U, 1);
            init_pb[n++] = media_cls_eng ? media_cls_eng : 0x0000CFB7U;
        }
        if (engines_mask & NVGPU_VK_ENG_OFA) {
            init_pb[n++] = vk_pb_hdr_incr(4, 0x0000U, 1);
            init_pb[n++] = media_cls_eng ? media_cls_eng : 0x0000CFFAU;
        }
        if (n > 0) {
            pthread_mutex_lock(&vkch->lock);
            int pb_rc = nvgpu_channel_push_words(rm, vkch->ch_ptr, init_pb, n, true);
            pthread_mutex_unlock(&vkch->lock);
            if (pb_rc != 0 || nvgpu_vk_chan_sync(ctx, vkch, 3000) != 0) {
                fprintf(stderr, "[vk] SET_OBJECT subchannel bind failed on chid=%u (mask=0x%x)\n",
                        vkch->ch_ptr->chid, engines_mask);
                nvgpu_vk_chan_destroy(ctx, vkch);
                return -1;
            }
        }
    }

    char ce_lbl[32];
    uint32_t et_log = vkch->ch_ptr->engine_type;
    snprintf(ce_lbl, sizeof(ce_lbl), "COPY%u/et=%u/pce=0x%x",
             (et_log >= 9U && et_log <= 18U) ? (et_log - 9U) : et_log,
             et_log,
             (et_log < 32U) ? rm->ce_pce_mask[et_log] : 0U);
    printf("[vk] Created channel chid=%u (mask=0x%x, %s, extra_engines=%u, no_l2_coh=%u) — subchannels bound!\n",
           vkch->ch_ptr->chid, engines_mask,
           needs_vdec ? "NVDEC0/0xCFB0"
                      : (needs_venc ? "NVENC0/0xCFB7"
                                    : (needs_ofa ? "OFA0/0xCFFA"
                                                 : (needs_gr ? "GR0" : ce_lbl))),
           vkch->ch_ptr->num_extra_engines,
           vkch->skip_l2_coh ? 1U : 0U);
    *out_chan = vkch;
    return 0;
}

void nvgpu_vk_chan_destroy(NVGPUContext *ctx, NVGPUVkChannel *chan) {
    if (nvgpu_vk_is_remote_ptr(ctx)) { nvgpu_vk_remote_chan_destroy(ctx, chan); return; }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || !chan) return;
    vk_copy5_flush_chan(st, chan);

    /* Never recycle this timeline or free a live RM channel on timeout. */
    if (nvgpu_vk_chan_sync(ctx, chan, 2000) != 0) {
        vk_mark_device_lost(st);
        fprintf(stderr, "[vk] channel drain failed, retaining DMA until reset\n");
        return;
    }

    pthread_mutex_lock(&st->rm_lock);
    if (chan->rm_alive) {
        if (chan->borrows_rm_ce) {
            if (chan->ch_ptr == &nvgpu_ctx_get_rm(ctx)->ce2_chan)
                st->rm_ce2_borrowed = false;
            else
                st->rm_ce_borrowed = false;
        } else {
            nvgpu_channel_destroy(nvgpu_ctx_get_rm(ctx), &chan->ch);
        }
        chan->rm_alive = false;
    }
    chan->in_use = false;
    pthread_mutex_unlock(&st->rm_lock);

    nvgpu_vk_sem_free(ctx, chan->sync_sem_id);
    /* DART SAFETY: Keep chan->ch DMA buffers allocated in st->chan_list until Phase 3 after GPU FLR! */
}

static void vk_dump_chan_sem_diag(NVGPUContext *ctx, NVGPUVkState *st, NVGPUVkChannel *fault_chan) {
    if (!ctx || !st || !fault_chan) return;
    NVGPURm *rm = nvgpu_ctx_get_rm(ctx);
    uint32_t fc_id = fault_chan->ch_ptr ? fault_chan->ch_ptr->chid : 0U;
    fprintf(stderr, "[sem-diag] sem_pool_gpu_va=0x%llx\n",
            (unsigned long long)st->sem_pool_gpu_va);
    uint32_t wh = fault_chan->diag_wait_head;
    uint32_t wcnt = wh < 16U ? wh : 16U;
    fprintf(stderr, "[sem-diag] FAULT chid=%u last %u waits (newest first, submit_seq=%llu):\n",
            fc_id, wcnt, (unsigned long long)fault_chan->diag_submit_seq);
    for (uint32_t i = 0; i < wcnt; i++) {
        const VkSemDiagRec *r = &fault_chan->diag_waits[(wh - 1U - i) & VK_SEM_DIAG_MASK];
        uint64_t cur = (st->sem_pool_cpu && r->sem_id < NVGPU_VK_MAX_SEMS)
                       ? *sem_cpu_ptr_for(st, r->sem_id) : 0ULL;
        fprintf(stderr, "  wait[%2u] sub=%llu sem=%u target=%llu cur=%llu%s\n",
                i, (unsigned long long)r->submit_seq, r->sem_id,
                (unsigned long long)r->value, (unsigned long long)cur,
                (cur < r->value) ? " UNSATISFIED!" : "");
    }
    uint32_t all_w = wh < VK_SEM_DIAG_RING ? wh : VK_SEM_DIAG_RING;
    uint32_t unsat_sems[8];
    uint64_t unsat_curs[8];
    uint32_t unsat_cnt = 0;
    for (uint32_t i = 0; i < all_w; i++) {
        const VkSemDiagRec *r = &fault_chan->diag_waits[(wh - 1U - i) & VK_SEM_DIAG_MASK];
        uint64_t cur = (st->sem_pool_cpu && r->sem_id < NVGPU_VK_MAX_SEMS)
                       ? *sem_cpu_ptr_for(st, r->sem_id) : 0ULL;
        if (cur < r->value) {
            fprintf(stderr, "  UNSAT[%3u] sub=%llu sem=%u target=%llu cur=%llu UNSATISFIED!\n",
                    i, (unsigned long long)r->submit_seq, r->sem_id,
                    (unsigned long long)r->value, (unsigned long long)cur);
            bool seen = false;
            for (uint32_t j = 0; j < unsat_cnt; j++) {
                if (unsat_sems[j] == r->sem_id) { seen = true; break; }
            }
            if (!seen && unsat_cnt < 8U) {
                unsat_sems[unsat_cnt] = r->sem_id;
                unsat_curs[unsat_cnt] = cur;
                unsat_cnt++;
            }
        }
    }
    for (uint32_t u = 0; u < unsat_cnt; u++) {
        bool found_sig = false;
        for (NVGPUVkChannel *c = st->chan_list; c; c = c->next) {
            if (!c->in_use || !c->rm_alive || !c->ch_ptr) continue;
            uint32_t csh = c->diag_sig_head;
            uint32_t cs_n = csh < VK_SEM_DIAG_RING ? csh : VK_SEM_DIAG_RING;
            for (uint32_t i = 0; i < cs_n; i++) {
                const VkSemDiagRec *rs = &c->diag_sigs[(csh - 1U - i) & VK_SEM_DIAG_MASK];
                if (rs->sem_id == unsat_sems[u]) {
                    fprintf(stderr,
                            "[sem-diag] UNSATISFIED sem=%u (cur=%llu) last_sig_by chid=%u sub=%llu val=%llu\n",
                            unsat_sems[u], (unsigned long long)unsat_curs[u],
                            c->ch_ptr->chid, (unsigned long long)rs->submit_seq,
                            (unsigned long long)rs->value);
                    found_sig = true;
                    break;
                }
            }
        }
        if (!found_sig) {
            fprintf(stderr,
                    "[sem-diag] UNSATISFIED sem=%u (cur=%llu) no GPU channel signaled in last %u sigs (CPU/app/bind_ctx?)\n",
                    unsat_sems[u], (unsigned long long)unsat_curs[u], VK_SEM_DIAG_RING);
        }
    }
    uint32_t sh = fault_chan->diag_sig_head;
    uint32_t scnt = sh < 8U ? sh : 8U;
    fprintf(stderr, "[sem-diag] FAULT chid=%u last %u signals:\n", fc_id, scnt);
    for (uint32_t i = 0; i < scnt; i++) {
        const VkSemDiagRec *r = &fault_chan->diag_sigs[(sh - 1U - i) & VK_SEM_DIAG_MASK];
        uint64_t cur = (st->sem_pool_cpu && r->sem_id < NVGPU_VK_MAX_SEMS)
                       ? *sem_cpu_ptr_for(st, r->sem_id) : 0ULL;
        fprintf(stderr, "  sig[%2u]  sub=%llu sem=%u target=%llu cur=%llu\n",
                i, (unsigned long long)r->submit_seq, r->sem_id,
                (unsigned long long)r->value, (unsigned long long)cur);
    }
    /* Unlocked snapshot only on fatal path to avoid deadlocking on copy5_lock or peer chan->lock. */
    NVGPUVkChannel *inf = st->copy5_inflight_chan;
    fprintf(stderr, "[sem-diag] copy5_q count=%u inflight_chid=%d\n",
            st->copy5_count,
            (inf && inf->ch_ptr) ? (int)inf->ch_ptr->chid : -1);
    for (NVGPUVkChannel *c = st->chan_list; c; c = c->next) {
        if (!c->in_use || !c->rm_alive || !c->ch_ptr) continue;
        nvgpu_rm_dump_chram(rm, c->ch_ptr, (c == fault_chan) ? "FAULT_CH" : "PEER_CH");
        uint32_t cwh = c->diag_wait_head;
        uint32_t csh = c->diag_sig_head;
        if (cwh > 0U) {
            const VkSemDiagRec *rw = &c->diag_waits[(cwh - 1U) & VK_SEM_DIAG_MASK];
            uint64_t cur = (st->sem_pool_cpu && rw->sem_id < NVGPU_VK_MAX_SEMS)
                           ? *sem_cpu_ptr_for(st, rw->sem_id) : 0ULL;
            fprintf(stderr, "  peer chid=%u newest_wait sub=%llu sem=%u target=%llu cur=%llu%s\n",
                    c->ch_ptr->chid, (unsigned long long)rw->submit_seq, rw->sem_id,
                    (unsigned long long)rw->value, (unsigned long long)cur,
                    (cur < rw->value) ? " UNSATISFIED!" : "");
        }
        if (csh > 0U) {
            const VkSemDiagRec *rs = &c->diag_sigs[(csh - 1U) & VK_SEM_DIAG_MASK];
            uint64_t cur = (st->sem_pool_cpu && rs->sem_id < NVGPU_VK_MAX_SEMS)
                           ? *sem_cpu_ptr_for(st, rs->sem_id) : 0ULL;
            fprintf(stderr, "  peer chid=%u newest_sig  sub=%llu sem=%u target=%llu cur=%llu%s\n",
                    c->ch_ptr->chid, (unsigned long long)rs->submit_seq, rs->sem_id,
                    (unsigned long long)rs->value, (unsigned long long)cur,
                    (cur < rs->value) ? " PENDING" : "");
        }
    }
    fflush(stderr);
}

static int nvgpu_vk_chan_submit_now_ex(NVGPUContext *ctx, NVGPUVkState *st, NVGPUVkChannel *chan,
                                       const NVGPUVkSemOp *waits, uint32_t wait_count,
                                       const NVGPUGpfifoEntry *execs, uint32_t exec_count,
                                       const NVGPUVkSemOp *signals, uint32_t signal_count,
                                       bool nonblocking) {
    NVGPURm *rm = nvgpu_ctx_get_rm(ctx);
    NVGPUChannel *hwch = chan->ch_ptr;
    /* Coalesced HubMMU TLB invalidation BEFORE taking chan->lock to preserve lock ordering. */
    if (nvgpu_mmu_is_tlb_dirty(rm)) {
        pthread_mutex_lock(&st->rm_lock);
        int tlb_rc = nvgpu_mmu_flush_tlb_if_dirty(rm);
        pthread_mutex_unlock(&st->rm_lock);
        if (tlb_rc != 0) return -1;
    }
    pthread_mutex_lock(&chan->lock);

    if (nonblocking) {
        uint64_t slots = (uint64_t)wait_count * 2ULL + (uint64_t)signal_count * 2ULL + 16ULL;
        if (execs && exec_count > 0U) {
            for (uint32_t i = 0; i < exec_count; i++) {
                uint32_t nw = execs[i].size_bytes >> 2;
                if (nw > 0U)
                    slots += 2ULL * (uint64_t)((nw + 0x1FFFFEU) / 0x1FFFFFU);
            }
        }
        uint32_t need32 = (slots > UINT32_MAX) ? UINT32_MAX : (uint32_t)slots;
        int rrc = nvgpu_channel_gpfifo_try_reserve(rm, hwch, need32);
        if (rrc == EAGAIN) {
            pthread_mutex_unlock(&chan->lock);
            return EAGAIN;
        }
        if (rrc != 0) {
            pthread_mutex_unlock(&chan->lock);
            return -1;
        }
    }

    /* Flush any write-combining BAR1 posted writes before pushing doorbell work.
     * Remote broker clients already flush BAR1 on the client side before enqueueing
     * the submit RPC, so skip the redundant synchronous USB4 BAR0 MMIO read inside
     * the broker daemon (and whenever no BAR1 slots are active in-process). */
    static int s_skip_submit_bar0_flush = -1;
    if (s_skip_submit_bar0_flush < 0) {
        const char *e = getenv("NVGPU_SKIP_SUBMIT_BAR0_FLUSH");
        s_skip_submit_bar0_flush = (e && e[0] == '0' && e[1] == '\0') ? 0 : 1;
    }
    if (!chan->skip_l2_coh && st->bar1_ready && st->bar1_cpu &&
        (!s_skip_submit_bar0_flush ||
         (!st->is_broker_daemon &&
          atomic_load_explicit(&st->bar1_cur_slots, memory_order_acquire) > 0U))) {
        __sync_synchronize();
        (void)vk_bar0_rd32(nvgpu_ctx_get_gsp(ctx), 0x00000000U);
    }

    int rc = 0;

    uint64_t sseq = ++chan->diag_submit_seq;
    if (waits) {
        for (uint32_t i = 0; i < wait_count; i++) {
            VkSemDiagRec *r = &chan->diag_waits[chan->diag_wait_head++ & VK_SEM_DIAG_MASK];
            r->sem_id     = waits[i].sem_id;
            r->value      = waits[i].value;
            r->submit_seq = sseq;
        }
    }
    if (signals) {
        for (uint32_t i = 0; i < signal_count; i++) {
            VkSemDiagRec *r = &chan->diag_sigs[chan->diag_sig_head++ & VK_SEM_DIAG_MASK];
            r->sem_id     = signals[i].sem_id;
            r->value      = signals[i].value;
            r->submit_seq = sseq;
        }
    }

    /* 1. Hardware 64-bit semaphore waits (ACQ_STRICT_GEQ + SWITCH_TSG) */
    for (uint32_t i = 0; i < wait_count && rc == 0; i++) {
        if (waits[i].sem_id >= NVGPU_VK_MAX_SEMS) { rc = -1; break; }
        if (st->sem_pool_cpu &&
            __atomic_load_n((const uint64_t *)sem_cpu_ptr_for(st, waits[i].sem_id),
                            __ATOMIC_ACQUIRE) >= waits[i].value)
            continue;
        uint64_t sva = sem_gpu_va_for(st, waits[i].sem_id);
        uint32_t pb[6];
        pb[0] = vk_pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
        pb[1] = (uint32_t)(sva & 0xFFFFFFFFULL);
        pb[2] = (uint32_t)(sva >> 32);
        pb[3] = (uint32_t)(waits[i].value & 0xFFFFFFFFULL);
        pb[4] = (uint32_t)(waits[i].value >> 32);
        pb[5] = SEM_EXEC_OP_ACQ_STRICT_GEQ | SEM_EXEC_ACQ_SWITCH_TSG_EN | SEM_EXEC_PAYLOAD_64BIT;
        rc = nvgpu_channel_push_words(rm, hwch, pb, 6, false);
    }

    ProfileSubmit *timing = NULL;
    if (chan->profile) {
        profile_collect(chan);
        if (!rc && execs && exec_count) {
            timing = profile_reserve(chan, wait_count, exec_count, signal_count);
            if (timing) rc = profile_marker(rm, chan, false);
        }
    }

    /* 2. When any GART mapping is L2-cached (PCF=0x18), invalidate clean GPU L2
     * sysmem lines (0x0E) before exec so CPU writes are visible, and flush dirty
     * L2 lines (WFI + 0x10) on ALL signaling channels (including GR0 and chan_sync)
     * so GPU writes are visible in host RAM before semaphore release.
     * Channels created with NVGPU_VK_CHAN_FLAG_NO_L2_COH only touch uncached-coherent
     * GART (PCF=0x11/0x19) and/or VRAM, so they skip both operations. */
    static int s_skip_l2_flush_dirty = -1;
    if (s_skip_l2_flush_dirty < 0) {
        const char *e = getenv("NVGPU_SKIP_L2_FLUSH_DIRTY");
        s_skip_l2_flush_dirty = (e && e[0] == '1' && e[1] == '\0') ? 1 : 0;
    }
    static int s_skip_l2_inv_ro = -1;
    if (s_skip_l2_inv_ro < 0) {
        const char *e = getenv("NVGPU_SKIP_L2_INV_RO");
        s_skip_l2_inv_ro = (e && e[0] == '1' && e[1] == '\0') ? 1 : 0;
    }
    const bool has_ro = !chan->skip_l2_coh &&
                        atomic_load_explicit(&st->has_cached_gart_ro, memory_order_acquire);
    const bool need_l2_inv = has_ro && !s_skip_l2_inv_ro && exec_count > 0 && execs;
    const bool need_l2_flush = !chan->skip_l2_coh &&
                               atomic_load_explicit(&st->has_cached_gart_rw, memory_order_acquire) &&
                               !s_skip_l2_flush_dirty;
    if (rc == 0 && need_l2_inv && exec_count > 0 && execs) {
        uint32_t inv_pb[5] = {
            vk_pb_hdr_incr(0, 0x0028U /* NVC86F_MEM_OP_A */, 4),
            0U, 0U, 0U,
            (0x0EU << 27) /* OPERATION_L2_SYSMEM_INVALIDATE (clean lines only) */
        };
        rc = nvgpu_channel_push_words(rm, hwch, inv_pb, 5, false);
    }
    if (rc == 0 && exec_count > 0 && execs)
        rc = nvgpu_channel_push_gpfifo(rm, hwch, execs, exec_count, false);

    if (rc == 0 && need_l2_flush && signal_count > 0) {
        uint32_t fl_pb[7] = {
            vk_pb_hdr_incr(0, 0x0078U /* NVC86F_WFI */, 1),
            0U,
            vk_pb_hdr_incr(0, 0x0028U /* NVC86F_MEM_OP_A */, 4),
            0U, 0U, 0U,
            (0x10U << 27) /* OPERATION_L2_FLUSH_DIRTY */
        };
        rc = nvgpu_channel_push_words(rm, hwch, fl_pb, 7, false);
    }

    if (!rc && timing) rc = profile_marker(rm, chan, true);

    /* 3. Batched hardware 64-bit semaphore releases: WFI only on i==0,
     * gated NON_STALL_INTERRUPT only when a waiter is sleeping (or every 16th submit). */
    if (rc == 0 && signal_count > 0 && signals) {
        const uint32_t waiters_now = st->sem_pool_cpu
            ? __atomic_load_n((const uint32_t *)(const void *)(st->sem_pool_cpu + NVGPU_VK_SEM_WAITERS_OFFSET),
                              __ATOMIC_ACQUIRE)
            : 1U;
        const bool emit_irq = st->irq_ready && (waiters_now > 0U || (sseq & 15ULL) == 0ULL);
        for (uint32_t base = 0; base < signal_count && rc == 0; ) {
            uint32_t pb[64];
            uint32_t n = 0;
            uint32_t end = base + 8U;
            if (end > signal_count) end = signal_count;
            for (uint32_t i = base; i < end; i++) {
                if (signals[i].sem_id >= NVGPU_VK_MAX_SEMS) { rc = -1; break; }
                uint64_t sva = sem_gpu_va_for(st, signals[i].sem_id);
                uint32_t wfi = (i == 0U) ? SEM_EXEC_RELEASE_WFI_EN : 0U;
                pb[n++] = vk_pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
                pb[n++] = (uint32_t)(sva & 0xFFFFFFFFULL);
                pb[n++] = (uint32_t)(sva >> 32);
                pb[n++] = (uint32_t)(signals[i].value & 0xFFFFFFFFULL);
                pb[n++] = (uint32_t)(signals[i].value >> 32);
                pb[n++] = SEM_EXEC_OP_RELEASE | wfi | SEM_EXEC_PAYLOAD_64BIT;
                if (i + 1U == signal_count && emit_irq) {
                    pb[n++] = vk_pb_hdr_incr(0, HOST_NON_STALL_INTERRUPT, 1);
                    pb[n++] = 0U;
                }
            }
            if (rc == 0 && n > 0)
                rc = nvgpu_channel_push_words(rm, hwch, pb, n, false);
            base = end;
        }
    }

    /* 4. Single doorbell kick for the entire submission batch */
    if (rc == 0) {
        nvgpu_channel_kick(rm, hwch);
    } else {
        if (timing) timing->failed = 1;
        vk_dump_chan_sem_diag(ctx, st, chan);
        nvgpu_gsp_drain_events(rm->gsp);
    }

    pthread_mutex_unlock(&chan->lock);
    return rc;
}

static int nvgpu_vk_chan_submit_now(NVGPUContext *ctx, NVGPUVkState *st, NVGPUVkChannel *chan,
                                    const NVGPUVkSemOp *waits, uint32_t wait_count,
                                    const NVGPUGpfifoEntry *execs, uint32_t exec_count,
                                    const NVGPUVkSemOp *signals, uint32_t signal_count) {
    return nvgpu_vk_chan_submit_now_ex(ctx, st, chan, waits, wait_count,
                                         execs, exec_count, signals, signal_count, false);
}

static int nvgpu_vk_chan_submit_impl(NVGPUContext *ctx, NVGPUVkChannel *chan,
                                     const NVGPUVkSemOp *waits, uint32_t wait_count,
                                     const NVGPUGpfifoEntry *execs, uint32_t exec_count,
                                     const NVGPUVkSemOp *signals, uint32_t signal_count,
                                     bool nonblocking) {
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        return nvgpu_vk_remote_chan_submit(ctx, chan, waits, wait_count, execs, exec_count, signals, signal_count);
    }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || !chan || !chan->rm_alive || !chan->ch_ptr) return -1;

    bool adaptive_delay = false;
    const uint32_t delay_us = vk_copy5_delay_config(&adaptive_delay);
    if (delay_us > 0U && chan->skip_l2_coh && chan->engines_mask == NVGPU_VK_ENG_COPY) {
        if (exec_count > 0U && exec_count <= 8U && wait_count > 0U && wait_count <= 8U &&
            signal_count <= 8U && waits != NULL && execs != NULL && (signal_count == 0U || signals != NULL)) {
            bool queued = false;
            bool bypassed = false;
            uint32_t qcnt_now = 0U;
            uint64_t ema_now = 0ULL;
            uint64_t now_ns = adaptive_delay ? vk_monotonic_ns() : 0ULL;
            pthread_mutex_lock(&st->copy5_lock);
            if (adaptive_delay) {
                if (st->copy5_last_done_ns != 0ULL && now_ns > st->copy5_last_done_ns) {
                    uint64_t dt_us = (now_ns - st->copy5_last_done_ns) / 1000ULL;
                    /* Ignore startup and swapchain-recreate stalls so they cannot trip the slow-frame gate. */
                    if (dt_us < 100000ULL) {
                        st->copy5_frame_ema_us = (st->copy5_frame_ema_us == 0ULL)
                            ? dt_us
                            : ((st->copy5_frame_ema_us * 7ULL + dt_us) >> 3);
                        if (st->copy5_frame_ema_us >= 12000ULL) {
                            if (st->copy5_slow_streak < 8U)
                                st->copy5_slow_streak++;
                        } else {
                            st->copy5_slow_streak = 0U;
                        }
                    }
                }
                st->copy5_last_done_ns = now_ns;
                bypassed = (st->copy5_slow_streak < 8U);
            }
            ema_now = st->copy5_frame_ema_us;
            qcnt_now = st->copy5_count;
            if (!bypassed && vk_copy5_ensure_thread_locked(st) && st->copy5_count < 16U) {
                uint32_t tail = (st->copy5_head + st->copy5_count) & 15U;
                struct Copy5Item *it = &st->copy5_q[tail];
                it->chan = chan;
                it->wait_count = wait_count;
                memcpy(it->waits, waits, wait_count * sizeof(NVGPUVkSemOp));
                it->exec_count = exec_count;
                memcpy(it->execs, execs, exec_count * sizeof(NVGPUGpfifoEntry));
                it->signal_count = signal_count;
                if (signal_count > 0U)
                    memcpy(it->signals, signals, signal_count * sizeof(NVGPUVkSemOp));
                it->delay_us  = delay_us;
                it->flush_gen = st->copy5_flush_gen;
                st->copy5_count++;
                atomic_fetch_add_explicit(&chan->copy5_queued_cnt, 1U, memory_order_release);
                queued = true;
                pthread_cond_signal(&st->copy5_cond);
            }
            pthread_mutex_unlock(&st->copy5_lock);
            if (queued) {
                uint32_t cur_max = atomic_load_explicit(&st->copy5_stat_max_waits, memory_order_relaxed);
                while (wait_count > cur_max &&
                       !atomic_compare_exchange_weak_explicit(&st->copy5_stat_max_waits, &cur_max, wait_count,
                                                              memory_order_relaxed, memory_order_relaxed)) {}
                uint64_t qn = atomic_fetch_add_explicit(&st->copy5_stat_queued, 1ULL, memory_order_relaxed) + 1ULL;
                if (vk_diag_metro_on() && (qn % 200ULL) == 0ULL) {
                    fprintf(stderr,
                            "[copy5-delay] queued=%llu piggy=%llu skipped=%llu flushed=%llu slept=%llu ema_us=%llu max_waits=%u delay_us=%u adaptive=%d\n",
                            (unsigned long long)qn,
                            (unsigned long long)atomic_load_explicit(&st->copy5_stat_piggyback, memory_order_relaxed),
                            (unsigned long long)atomic_load_explicit(&st->copy5_stat_skipped, memory_order_relaxed),
                            (unsigned long long)atomic_load_explicit(&st->copy5_stat_flushed, memory_order_relaxed),
                            (unsigned long long)atomic_load_explicit(&st->copy5_stat_slept, memory_order_relaxed),
                            (unsigned long long)ema_now,
                            (unsigned)atomic_load_explicit(&st->copy5_stat_max_waits, memory_order_relaxed),
                            (unsigned)delay_us,
                            adaptive_delay ? 1 : 0);
                }
                return 0;
            }
            if (!bypassed) {
                uint64_t sn = atomic_fetch_add_explicit(&st->copy5_stat_skipped, 1ULL, memory_order_relaxed) + 1ULL;
                if (vk_diag_metro_on() && (sn <= 5ULL || (sn % 200ULL) == 0ULL)) {
                    fprintf(stderr, "[copy5-delay] SKIP wait=%u exec=%u sig=%u qcnt=%u\n",
                            wait_count, exec_count, signal_count, qcnt_now);
                }
            }
        } else if (exec_count == 0U && wait_count == 0U && signal_count > 0U && signal_count <= 8U && signals != NULL) {
            if (atomic_load_explicit(&chan->copy5_queued_cnt, memory_order_acquire) != 0U) {
                bool piggy = false;
                pthread_mutex_lock(&st->copy5_lock);
                bool has_pending = (st->copy5_inflight_chan == chan);
                if (!has_pending) {
                    for (uint32_t i = 0; i < st->copy5_count; i++) {
                        uint32_t idx = (st->copy5_head + i) & 15U;
                        if (st->copy5_q[idx].chan == chan) { has_pending = true; break; }
                    }
                }
                if (has_pending && st->copy5_count < 16U) {
                    uint32_t tail = (st->copy5_head + st->copy5_count) & 15U;
                    struct Copy5Item *it = &st->copy5_q[tail];
                    it->chan = chan;
                    it->wait_count = 0U;
                    it->exec_count = 0U;
                    it->signal_count = signal_count;
                    memcpy(it->signals, signals, signal_count * sizeof(NVGPUVkSemOp));
                    it->delay_us  = 0U;
                    it->flush_gen = st->copy5_flush_gen;
                    st->copy5_count++;
                    atomic_fetch_add_explicit(&chan->copy5_queued_cnt, 1U, memory_order_release);
                    piggy = true;
                    pthread_cond_signal(&st->copy5_cond);
                }
                pthread_mutex_unlock(&st->copy5_lock);
                if (piggy) {
                    atomic_fetch_add_explicit(&st->copy5_stat_piggyback, 1ULL, memory_order_relaxed);
                    return 0;
                }
                uint64_t sn = atomic_fetch_add_explicit(&st->copy5_stat_skipped, 1ULL, memory_order_relaxed) + 1ULL;
                if (vk_diag_metro_on() && (sn <= 5ULL || (sn % 200ULL) == 0ULL)) {
                    pthread_mutex_lock(&st->copy5_lock);
                    uint32_t qcnt_now = st->copy5_count;
                    pthread_mutex_unlock(&st->copy5_lock);
                    fprintf(stderr, "[copy5-delay] SKIP wait=%u exec=%u sig=%u qcnt=%u\n",
                            wait_count, exec_count, signal_count, qcnt_now);
                }
            }
        } else {
            if (atomic_load_explicit(&chan->copy5_queued_cnt, memory_order_acquire) != 0U) {
                uint64_t sn = atomic_fetch_add_explicit(&st->copy5_stat_skipped, 1ULL, memory_order_relaxed) + 1ULL;
                if (vk_diag_metro_on() && (sn <= 5ULL || (sn % 200ULL) == 0ULL)) {
                    pthread_mutex_lock(&st->copy5_lock);
                    uint32_t qcnt_now = st->copy5_count;
                    pthread_mutex_unlock(&st->copy5_lock);
                    fprintf(stderr, "[copy5-delay] SKIP wait=%u exec=%u sig=%u qcnt=%u\n",
                            wait_count, exec_count, signal_count, qcnt_now);
                }
            }
        }
    }

    if (chan->skip_l2_coh && chan->engines_mask == NVGPU_VK_ENG_COPY && st->copy5_thread_started) {
        vk_copy5_flush_chan(st, chan);
    }
    return nvgpu_vk_chan_submit_now_ex(ctx, st, chan, waits, wait_count,
                                         execs, exec_count, signals, signal_count, nonblocking);
}

int nvgpu_vk_chan_submit(NVGPUContext *ctx, NVGPUVkChannel *chan,
                         const NVGPUVkSemOp *waits, uint32_t wait_count,
                         const NVGPUGpfifoEntry *execs, uint32_t exec_count,
                         const NVGPUVkSemOp *signals, uint32_t signal_count) {
    return nvgpu_vk_chan_submit_impl(ctx, chan, waits, wait_count,
                                     execs, exec_count, signals, signal_count, false);
}

int nvgpu_vk_chan_try_submit(NVGPUContext *ctx, NVGPUVkChannel *chan,
                             const NVGPUVkSemOp *waits, uint32_t wait_count,
                             const NVGPUGpfifoEntry *execs, uint32_t exec_count,
                             const NVGPUVkSemOp *signals, uint32_t signal_count) {
    return nvgpu_vk_chan_submit_impl(ctx, chan, waits, wait_count,
                                     execs, exec_count, signals, signal_count, true);
}

void nvgpu_vk_chan_dump_timeout_diag(NVGPUContext *ctx, NVGPUVkChannel *chan,
                                     uint32_t needed) {
    if (!ctx || nvgpu_vk_is_remote_ptr(ctx) || !chan || !chan->rm_alive || !chan->ch_ptr)
        return;
    NVGPUVkState *st = vk_ensure_state(ctx);
    NVGPURm *rm = nvgpu_ctx_get_rm(ctx);
    if (!st || !rm) return;
    pthread_mutex_lock(&chan->lock);
    nvgpu_channel_dump_gpfifo_timeout(rm, chan->ch_ptr, needed);
    vk_dump_chan_sem_diag(ctx, st, chan);
    nvgpu_gsp_drain_events(rm->gsp);
    pthread_mutex_unlock(&chan->lock);
}

int nvgpu_vk_sync_all_channels(NVGPUContext *ctx, uint32_t timeout_ms) {
    if (!ctx || nvgpu_vk_is_remote_ptr(ctx)) return 0;
    NVGPUVkState *st = *nvgpu_ctx_vk_state_slot(ctx);
    if (!st) return 0;
    if (st->device_lost) return -1;
    pthread_mutex_lock(&st->rm_lock);
    int rc = 0;
    for (NVGPUVkChannel *ch = st->chan_list; ch; ch = ch->next) {
        if (!ch->in_use || !ch->rm_alive) continue;
        if (nvgpu_vk_chan_sync(ctx, ch, timeout_ms) != 0) {
            rc = -1;
            break;
        }
    }
    pthread_mutex_unlock(&st->rm_lock);
    return rc;
}

int nvgpu_vk_chan_sync(NVGPUContext *ctx, NVGPUVkChannel *chan, uint32_t timeout_ms) {
    if (nvgpu_vk_is_remote_ptr(ctx)) return nvgpu_vk_remote_chan_sync(ctx, chan, timeout_ms);
    if (!ctx || !chan || !chan->rm_alive) return -1;
    NVGPUVkState *st = *nvgpu_ctx_vk_state_slot(ctx);
    if (st) vk_copy5_flush_chan(st, chan);
    /* Sequence assignment and FIFO insertion must have identical order,
     * even when a concurrent GART reclaim also drains this channel. */
    pthread_mutex_lock(&chan->sync_lock);
    uint64_t target = ++chan->sync_seq;
    NVGPUVkSemOp sig = { .sem_id = chan->sync_sem_id, .value = target };
    int submitted = nvgpu_vk_chan_submit(ctx, chan, NULL, 0, NULL, 0, &sig, 1);
    pthread_mutex_unlock(&chan->sync_lock);
    if (submitted != 0) return -1;
    int rc = nvgpu_vk_sem_wait(ctx, &chan->sync_sem_id, &target, 1, false,
                               (uint64_t)timeout_ms * 1000000ULL);
    if (rc == 0 && chan->profile) {
        pthread_mutex_lock(&chan->lock);
        profile_collect(chan);
        pthread_mutex_unlock(&chan->lock);
    }
    if (rc == ETIMEDOUT && timeout_ms >= 1000U) {
        /* Inspect only this channel, after dropping the IRQ lock. */
        pthread_mutex_lock(&chan->lock);
        NVGPUChannel *hw = chan->ch_ptr;
        fprintf(stderr, "[vk] ch%u drain timeout, timeline %u current=%llu target=%llu gp_put=%llu\n",
                hw->chid, chan->sync_sem_id,
                (unsigned long long)nvgpu_vk_sem_get(ctx, chan->sync_sem_id),
                (unsigned long long)target, (unsigned long long)hw->gp_total_put);
        nvgpu_rm_dump_fault_diag(nvgpu_ctx_get_rm(ctx), hw, "chan_drain_timeout");
        vk_dump_chan_sem_diag(ctx, st, chan);
        pthread_mutex_unlock(&chan->lock);
    }
    return (rc == 0) ? 0 : -1;
}

/* =========================================================================
 * Direct BAR0 PRAMIN VRAM Read/Write Helpers
 * ========================================================================= */
void nvgpu_vk_vram_write_pramin(NVGPUContext *ctx, uint64_t vram_pa, const void *src, uint64_t size) {
    NVGPUVkState *st = vk_ensure_state(ctx);
    NVGPUGsp *gsp = nvgpu_ctx_get_gsp(ctx);
    if (!st || !gsp || !gsp->bar0 || !src || size == 0) return;

    pthread_mutex_lock(&st->rm_lock);
    uint32_t old_win = vk_bar0_rd32(gsp, 0x10FD40U);
    const uint8_t *s = (const uint8_t *)src;
    uint64_t off = 0;
    while (off < size) {
        uint64_t cur = vram_pa + off;
        uint32_t win = (uint32_t)(cur >> 16);
        uint32_t woff = (uint32_t)(cur & 0xFFFFU);
        uint64_t chunk = 0x100000ULL - woff;
        if (chunk > size - off) chunk = size - off;
        vk_bar0_wr32(gsp, 0x10FD40U, win);
        volatile uint8_t *dst = (volatile uint8_t *)(gsp->bar0 + 0x700000U + woff);
        uint64_t i = 0;
        for (; i + 4ULL <= chunk; i += 4ULL) {
            uint32_t w;
            memcpy(&w, s + off + i, 4);
            *(volatile uint32_t *)(dst + i) = w;
        }
        for (; i < chunk; i++) dst[i] = s[off + i];
        off += chunk;
    }
    vk_bar0_wr32(gsp, 0x10FD40U, old_win);
    pthread_mutex_unlock(&st->rm_lock);
}
void nvgpu_vk_vram_read_pramin(NVGPUContext *ctx, void *dst, uint64_t vram_pa, uint64_t size) {
    NVGPUVkState *st = vk_ensure_state(ctx);
    NVGPUGsp *gsp = nvgpu_ctx_get_gsp(ctx);
    if (!st || !gsp || !gsp->bar0 || !dst || size == 0) return;

    pthread_mutex_lock(&st->rm_lock);
    uint32_t old_win = vk_bar0_rd32(gsp, 0x10FD40U);
    uint8_t *d = (uint8_t *)dst;
    uint64_t off = 0;
    while (off < size) {
        uint64_t cur = vram_pa + off;
        uint32_t win = (uint32_t)(cur >> 16);
        uint32_t woff = (uint32_t)(cur & 0xFFFFU);
        uint64_t chunk = 0x100000ULL - woff;
        if (chunk > size - off) chunk = size - off;
        vk_bar0_wr32(gsp, 0x10FD40U, win);
        volatile const uint8_t *src = (volatile const uint8_t *)(gsp->bar0 + 0x700000U + woff);
        uint64_t i = 0;
        for (; i + 4ULL <= chunk; i += 4ULL) {
            uint32_t w = *(volatile const uint32_t *)(src + i);
            memcpy(d + off + i, &w, 4);
        }
        for (; i < chunk; i++) d[off + i] = src[i];
        off += chunk;
    }
    vk_bar0_wr32(gsp, 0x10FD40U, old_win);
    pthread_mutex_unlock(&st->rm_lock);
}

/* =========================================================================
 * Broker-Server Helpers & Cross-Process External Memory FD Export/Import
 * ========================================================================= */
int nvgpu_vk_broker_get_sem_pool(NVGPUContext *ctx, int *out_fd, uint64_t *out_size, uint64_t *out_gpu_va) {
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || st->sem_pool_fd < 0) return -1;
    if (out_fd)     *out_fd     = st->sem_pool_fd;
    if (out_size)   *out_size   = NVGPU_VK_SEM_POOL_BYTES;
    if (out_gpu_va) *out_gpu_va = st->sem_pool_gpu_va;
    return 0;
}

int nvgpu_vk_broker_get_gart_slab(NVGPUContext *ctx, uint64_t iova, uint64_t size,
                                  uint32_t *out_slab_id, uint64_t *out_slab_off,
                                  uint64_t *out_slab_size, int *out_shm_fd) {
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return -1;
    pthread_mutex_lock(&st->gart_lock);
    uint32_t idx = 0;
    uint64_t off = 0;
    int rc = gart_find_slab_locked(st, iova, size, &idx, &off);
    if (rc == 0) {
        if (out_slab_id)   *out_slab_id   = idx;
        if (out_slab_off)  *out_slab_off  = off;
        if (out_slab_size) *out_slab_size = st->slabs[idx].size;
        if (out_shm_fd)    *out_shm_fd    = st->slabs[idx].shm_fd;
    }
    pthread_mutex_unlock(&st->gart_lock);
    return rc;
}

uint32_t nvgpu_vk_broker_get_gart_slab_gen(NVGPUContext *ctx, uint32_t slab_id) {
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || slab_id >= NVGPU_VK_GART_MAX_SLABS) return 0U;
    pthread_mutex_lock(&st->gart_lock);
    uint32_t gen = st->slabs[slab_id].gen;
    pthread_mutex_unlock(&st->gart_lock);
    return gen;
}

int nvgpu_vk_broker_export_mem(NVGPUContext *ctx, uint64_t phys_or_iova, uint64_t size,
                               bool is_gart, uint64_t *out_export_id,
                               uint32_t *out_slab_id, uint64_t *out_slab_off, uint64_t *out_slab_size) {
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || size == 0 || !out_export_id) return -1;

    uint32_t slab_id = 0;
    uint64_t slab_off = 0, slab_size = 0;
    if (is_gart) {
        if (nvgpu_vk_broker_get_gart_slab(ctx, phys_or_iova, size, &slab_id, &slab_off, &slab_size, NULL) != 0)
            return -1;
    }

    pthread_mutex_lock(&st->ext_lock);
    int slot = -1;
    for (uint32_t i = 0; i < NVGPU_VK_MAX_EXPORTS; i++) {
        if (st->exports[i].in_use &&
            st->exports[i].phys_or_iova == phys_or_iova &&
            st->exports[i].is_gart == is_gart) {
            if (st->exports[i].size != size) {
                pthread_mutex_unlock(&st->ext_lock);
                return -1;
            }
            st->exports[i].refcount++;
            *out_export_id = st->exports[i].export_id;
            if (out_slab_id)   *out_slab_id   = st->exports[i].slab_id;
            if (out_slab_off)  *out_slab_off  = st->exports[i].slab_off;
            if (out_slab_size) *out_slab_size = st->exports[i].slab_size;
            pthread_mutex_unlock(&st->ext_lock);
            return 0;
        }
        if (!st->exports[i].in_use && slot < 0) slot = (int)i;
    }
    if (slot < 0) {
        pthread_mutex_unlock(&st->ext_lock);
        return -1;
    }
    st->live_exports++;
    uint64_t eid = st->next_export_id++;
    st->exports[slot] = (ExportedMemEntry){
        .in_use       = true,
        .export_id    = eid,
        .phys_or_iova = phys_or_iova,
        .size         = size,
        .slab_id      = slab_id,
        .slab_off     = slab_off,
        .slab_size    = slab_size,
        .is_gart      = is_gart,
        .refcount     = 1,
    };
    pthread_mutex_unlock(&st->ext_lock);

    *out_export_id = eid;
    if (out_slab_id)   *out_slab_id   = slab_id;
    if (out_slab_off)  *out_slab_off  = slab_off;
    if (out_slab_size) *out_slab_size = slab_size;
    return 0;
}

int nvgpu_vk_broker_import_mem(NVGPUContext *ctx, int token_fd, uint64_t export_id,
                               uint64_t *out_phys_or_iova, uint64_t *out_size, bool *out_is_gart,
                               uint32_t *out_slab_id, uint64_t *out_slab_off,
                               uint64_t *out_slab_size, int *out_shm_fd) {
    NVGPUVkState *st = vk_ensure_state(ctx);
    struct stat token;
    if (!st || export_id == 0 || fstat(token_fd, &token) || !S_ISREG(token.st_mode))
        return -1;

    pthread_mutex_lock(&st->ext_lock);
    /* Only an actual duplicate of this export's token can keep the backing
     * pinned. Reject stale descriptors after a broker restart or copied data. */
    bool observed = false;
    for (ExportObserver *o = st->observers; o; o = o->next) {
        struct stat watch;
        if (o->id == export_id && !fstat(o->fd, &watch) &&
            watch.st_dev == token.st_dev && watch.st_ino == token.st_ino) {
            observed = true;
            break;
        }
    }
    if (!observed) {
        pthread_mutex_unlock(&st->ext_lock);
        return -1;
    }
    int found = -1;
    for (uint32_t i = 0; i < NVGPU_VK_MAX_EXPORTS; i++) {
        if (st->exports[i].in_use && st->exports[i].export_id == export_id) {
            st->exports[i].refcount++;
            found = (int)i;
            break;
        }
    }
    if (found < 0) {
        pthread_mutex_unlock(&st->ext_lock);
        return -1;
    }
    ExportedMemEntry e = st->exports[found];
    pthread_mutex_unlock(&st->ext_lock);

    if (out_phys_or_iova) *out_phys_or_iova = e.phys_or_iova;
    if (out_size)         *out_size         = e.size;
    if (out_is_gart)      *out_is_gart      = e.is_gart;
    if (out_slab_id)      *out_slab_id      = e.slab_id;
    if (out_slab_off)     *out_slab_off     = e.slab_off;
    if (out_slab_size)    *out_slab_size    = e.slab_size;
    if (out_shm_fd) {
        *out_shm_fd = -1;
        if (e.is_gart) {
            pthread_mutex_lock(&st->gart_lock);
            if (e.slab_id < st->num_slabs) *out_shm_fd = st->slabs[e.slab_id].shm_fd;
            pthread_mutex_unlock(&st->gart_lock);
        }
    }
    return 0;
}

void nvgpu_vk_broker_release_export(NVGPUContext *ctx, uint64_t export_id) {
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || export_id == 0) return;
    ExportedMemEntry done = {0};
    pthread_mutex_lock(&st->ext_lock);
    for (unsigned i = 0; i < NVGPU_VK_MAX_EXPORTS; i++) {
        ExportedMemEntry *e = &st->exports[i];
        if (e->in_use && e->export_id == export_id) {
            if (--e->refcount == 0) {
                done = *e;
                e->in_use = false;
                st->live_exports--;
            }
            break;
        }
    }
    pthread_mutex_unlock(&st->ext_lock);
    if (!done.pending_free) return;
    if (done.is_gart) nvgpu_vk_free_gart(ctx, done.phys_or_iova, done.free_size);
    else if (done.bar1) nvgpu_vk_free_bar1(ctx, done.phys_or_iova, done.free_size);
    else nvgpu_vk_free_vram(ctx, done.phys_or_iova, done.free_size);
}

/* flock follows the open file description through dup and SCM_RIGHTS.
 * The independent observer acquires its lock only after the last close. */
void nvgpu_vk_broker_reap_exports(NVGPUContext *ctx) {
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return;
    ExportObserver *closed = NULL;
    pthread_mutex_lock(&st->ext_lock);
    for (ExportObserver **it = &st->observers; *it;) {
        ExportObserver *o = *it;
        if (flock(o->fd, LOCK_EX | LOCK_NB) != 0) {
            it = &o->next;
            continue;
        }
        *it = o->next;
        o->next = closed;
        closed = o;
    }
    pthread_mutex_unlock(&st->ext_lock);
    while (closed) {
        ExportObserver *o = closed;
        closed = o->next;
        close(o->fd);
        nvgpu_vk_broker_release_export(ctx, o->id);
        free(o);
    }
}

int nvgpu_vk_mem_export_fd(NVGPUContext *ctx, uint64_t phys_or_iova, uint64_t size,
                           bool is_gart, int *out_fd) {
    if (!ctx || !out_fd || size == 0) return -1;
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        return nvgpu_vk_remote_mem_export_fd(ctx, phys_or_iova, size, is_gart, out_fd);
    }

    nvgpu_vk_broker_reap_exports(ctx);
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return -1;
    NVGPUExtMemToken tok;
    memset(&tok, 0, sizeof(tok));
    tok.magic        = NVGPU_EXT_MEM_MAGIC;
    tok.phys_or_iova = phys_or_iova;
    tok.size         = size;
    tok.is_gart      = is_gart ? 1U : 0U;
    tok.owner_pid    = (uint32_t)getpid();
    if (nvgpu_vk_broker_export_mem(ctx, phys_or_iova, size, is_gart,
                                   &tok.export_id, &tok.slab_id, &tok.slab_off, &tok.slab_size) != 0)
        return -1;

    char path[] = "/tmp/nvgpu_ext_XXXXXX";
    int fd = mkstemp(path);
    int watch = fd < 0 ? -1 : open(path, O_RDWR | O_CLOEXEC | O_NOFOLLOW);
    ExportObserver *o = malloc(sizeof(*o));
    if (fd < 0 || unlink(path) || watch < 0 || !o ||
        fcntl(fd, F_SETFD, FD_CLOEXEC) || flock(fd, LOCK_SH | LOCK_NB) ||
        pwrite(fd, &tok, sizeof(tok), 0) != sizeof(tok)) {
        if (fd >= 0) close(fd);
        if (watch >= 0) close(watch);
        free(o);
        nvgpu_vk_broker_release_export(ctx, tok.export_id);
        return -1;
    }
    pthread_mutex_lock(&st->ext_lock);
    *o = (ExportObserver){ watch, tok.export_id, st->observers };
    st->observers = o;
    pthread_mutex_unlock(&st->ext_lock);
    *out_fd = fd;
    return 0;
}

int nvgpu_vk_export_gart_shm(NVGPUContext *ctx, uint64_t iova,
                             uint32_t *out_slab_id, uint64_t *out_slab_off,
                             uint64_t *out_slab_size, int *out_dup_fd) {
    if (out_dup_fd) *out_dup_fd = -1;
    if (!ctx) return -EINVAL;
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        return nvgpu_vk_remote_export_gart_shm(ctx, iova, out_slab_id,
                                               out_slab_off, out_slab_size, out_dup_fd);
    }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return -ENODEV;
    pthread_mutex_lock(&st->gart_lock);
    uint32_t idx = 0;
    uint64_t off = 0;
    int rc = gart_find_slab_locked(st, iova, 1ULL, &idx, &off);
    if (rc == 0) {
        if (!st->slabs[idx].is_pinned_shm || st->slabs[idx].shm_fd < 0) {
            rc = -ENOENT;
        } else {
            if (out_dup_fd) {
                int dfd = fcntl(st->slabs[idx].shm_fd, F_DUPFD_CLOEXEC, 0);
                if (dfd < 0) rc = -errno;
                else *out_dup_fd = dfd;
            }
            if (rc == 0) {
                if (out_slab_id)   *out_slab_id   = idx;
                if (out_slab_off)  *out_slab_off  = off;
                if (out_slab_size) *out_slab_size = st->slabs[idx].size;
            }
        }
    } else {
        rc = -ENOENT;
    }
    pthread_mutex_unlock(&st->gart_lock);
    return rc;
}

void nvgpu_vk_set_broker_mode(NVGPUContext *ctx, bool enabled) {
    if (!ctx || nvgpu_vk_is_remote_ptr(ctx)) return;
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (st) st->is_broker_daemon = enabled;
}

int nvgpu_vk_get_bar1_offset(NVGPUContext *ctx, const void *bar1_cpu_ptr,
                             uint64_t *out_bar1_off) {
    if (!ctx || !bar1_cpu_ptr || !out_bar1_off) return -EINVAL;
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        return nvgpu_vk_remote_get_bar1_offset(ctx, bar1_cpu_ptr, out_bar1_off);
    }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return -ENOENT;
    pthread_mutex_lock(&st->bar1_lock);
    if (!st->bar1_ready || !st->bar1_cpu) {
        pthread_mutex_unlock(&st->bar1_lock);
        return -ENOENT;
    }
    uintptr_t base = (uintptr_t)st->bar1_cpu;
    uintptr_t addr = (uintptr_t)bar1_cpu_ptr;
    if (addr < base || addr >= base + st->bar1_size) {
        pthread_mutex_unlock(&st->bar1_lock);
        return -ENOENT;
    }
    *out_bar1_off = (uint64_t)(addr - base);
    pthread_mutex_unlock(&st->bar1_lock);
    return 0;
}

int nvgpu_vk_dup_sem_pool_fd(NVGPUContext *ctx, uint64_t *out_sem_size) {
    if (!ctx) return -EINVAL;
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        return nvgpu_vk_remote_dup_sem_pool_fd(ctx, out_sem_size);
    }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return -ENODEV;
    if (st->sem_pool_fd < 0) return -ENOTSUP;
    int dfd = fcntl(st->sem_pool_fd, F_DUPFD_CLOEXEC, 0);
    if (dfd < 0) return -errno;
    if (out_sem_size) *out_sem_size = NVGPU_VK_SEM_POOL_BYTES;
    return dfd;
}

int nvgpu_vk_mem_import_fd(NVGPUContext *ctx, int fd, NVGPUVkImportedMem *out_mem) {
    if (!ctx || fd < 0 || !out_mem) return -1;
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        return nvgpu_vk_remote_mem_import_fd(ctx, fd, out_mem);
    }

    NVGPUExtMemToken tok;
    memset(&tok, 0, sizeof(tok));
    if (pread(fd, &tok, sizeof(tok), 0) != sizeof(tok) ||
        tok.magic != NVGPU_EXT_MEM_MAGIC || tok.owner_pid != (uint32_t)getpid()) return -1;

    uint64_t phys = 0, sz = 0, slab_off = 0, slab_size = 0;
    uint32_t slab_id = 0;
    bool is_gart = false;
    if (nvgpu_vk_broker_import_mem(ctx, fd, tok.export_id, &phys, &sz, &is_gart,
                                   &slab_id, &slab_off, &slab_size, NULL) != 0)
        return -1;

    void *cpu = NULL;
    if (is_gart) {
        NVGPUVkState *st = vk_ensure_state(ctx);
        pthread_mutex_lock(&st->gart_lock);
        if (slab_id < st->num_slabs) cpu = st->slabs[slab_id].cpu + slab_off;
        pthread_mutex_unlock(&st->gart_lock);
    }

    out_mem->export_id    = tok.export_id;
    out_mem->phys_or_iova = phys;
    out_mem->size         = sz;
    out_mem->cpu_ptr      = cpu;
    out_mem->is_gart      = is_gart;
    return 0;
}

void nvgpu_vk_mem_release_imported(NVGPUContext *ctx, const NVGPUVkImportedMem *mem) {
    if (!ctx || !mem || mem->export_id == 0) return;
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        nvgpu_vk_remote_mem_release_imported(ctx, mem);
        return;
    }
    nvgpu_vk_broker_release_export(ctx, mem->export_id);
}

/* =========================================================================
 * Multi-PD0 Write-Combining BAR1 Direct VRAM Allocator (Self-Verifying!)
 * ========================================================================= */
static inline uint64_t bar1_slot_dpde_pa(const NVGPUVkState *st, uint32_t hw_slot) {
    return st->bar1_pd0_pa[hw_slot >> 8] + (uint64_t)(hw_slot & 0xFFU) * 16ULL;
}

static bool bar1_self_test_slot(NVGPUVkState *st, uint32_t test_slot, uint32_t magic) {
    NVGPUGsp *gsp = nvgpu_ctx_get_gsp(st->ctx);
    NVGPURm  *rm  = nvgpu_ctx_get_rm(st->ctx);
    const uint64_t page2m = 2ULL * 1024ULL * 1024ULL;

    uint64_t test_vram_pa = 0;
    pthread_mutex_lock(&st->rm_lock);
    int alloc_rc = nvgpu_vram_alloc_phys(rm, page2m, page2m, &test_vram_pa);
    pthread_mutex_unlock(&st->rm_lock);
    if (alloc_rc != 0) return false;

    uint64_t dpde_pa = bar1_slot_dpde_pa(st, test_slot);
    uint64_t saved_dpde[2] = { 0, 0 };
    nvgpu_vk_vram_read_pramin(st->ctx, saved_dpde, dpde_pa, 16);

    /* NV_MMU_VER3_PTE: VALID=1, APERTURE=0(VIDMEM), PCF=0x10(CACHED), KIND=0(PITCH) */
    uint64_t test_dpde[2] = {
        1ULL | (0x10ULL << 3) | (test_vram_pa & 0x000FFFFFFFFFF000ULL),
        0ULL
    };
    nvgpu_vk_vram_write_pramin(st->ctx, dpde_pa, test_dpde, 16);
    vk_bar0_wr32(gsp, 0xB830B0U, 0x80000043U); /* HubMMU ALL_PDB + ALL_VA TLB invalidate */
    usleep(50);

    volatile uint32_t *bar1_w = (volatile uint32_t *)(st->bar1_cpu + (uint64_t)test_slot * page2m);
    bar1_w[0] = magic;
    bar1_w[1] = ~magic;
    __sync_synchronize();
    (void)vk_bar0_rd32(gsp, 0x00000000U); /* PCIe posted-write flush */

    uint32_t rb[2] = { 0, 0 };
    nvgpu_vk_vram_read_pramin(st->ctx, rb, test_vram_pa, 8);

    /* Restore test slot & free scratch VRAM */
    nvgpu_vk_vram_write_pramin(st->ctx, dpde_pa, saved_dpde, 16);
    vk_bar0_wr32(gsp, 0xB830B0U, 0x80000043U);
    pthread_mutex_lock(&st->rm_lock);
    nvgpu_vram_free_phys(rm, test_vram_pa, page2m);
    pthread_mutex_unlock(&st->rm_lock);

    if (rb[0] != magic || rb[1] != ~magic) {
        fprintf(stderr, "[vk-bar1] BAR1 WC self-test mismatch at slot %u (%u MB): got 0x%08x/0x%08x exp 0x%08x/0x%08x (dpde=0x%llx)\n",
                test_slot, test_slot * 2U, rb[0], rb[1], magic, ~magic, (unsigned long long)dpde_pa);
        return false;
    }
    return true;
}

static bool bar1_init_locked(NVGPUVkState *st) {
    if (st->bar1_probed) return st->bar1_ready;
    st->bar1_probed = true;
    st->bar1_ready  = false;

    const char *nb = getenv("NVGPU_NO_BAR1");
    if (nb && nb[0] != '\0' && nb[0] != '0') return false;
    NVGPUClient *c   = nvgpu_ctx_get_client(st->ctx);
    NVGPUGsp    *gsp = nvgpu_ctx_get_gsp(st->ctx);
    NVGPURm     *rm  = nvgpu_ctx_get_rm(st->ctx);
    if (!c || !gsp || !rm || !gsp->static_info.bar1_pde_base) return false;

    void *ptr = NULL;
    size_t bsz = 0;
    if (nvgpu_map_bar(c, 1, /* write_combine */ true, &ptr, &bsz) != 0 || !ptr || bsz < (256ULL << 20)) {
        return false;
    }
    st->bar1_cpu  = (volatile uint8_t *)ptr;
    st->bar1_size = bsz;

    /* Compute hardware 2 MB slot count & PD0 count (256 dual-PDEs = 512 MB per PD0) */
    uint32_t total_hw_slots = (uint32_t)(bsz >> 21);
    const uint32_t max_hw_slots = NVGPU_VK_BAR1_MAX_PD0 * 256U;
    if (total_hw_slots > max_hw_slots) total_hw_slots = max_hw_slots;
    if (total_hw_slots <= NVGPU_VK_BAR1_BASE_SLOT + NVGPU_VK_BAR1_TOP_GUARD_SLOTS) return false;

    uint32_t num_pd0 = (total_hw_slots + 255U) >> 8;
    uint32_t usable_slots = total_hw_slots - NVGPU_VK_BAR1_BASE_SLOT - NVGPU_VK_BAR1_TOP_GUARD_SLOTS;

    /* Walk BAR1's 57-bit MMU v3 page directory down to PD0[0], recording the chain
     * so chain[chain_len - 2] is always PD1 regardless of whether bar1_pde_base is PD4 or PD3. */
    uint64_t chain[5] = { 0 };
    int chain_len = 0;
    uint64_t cur_pa = gsp->static_info.bar1_pde_base;
    chain[chain_len++] = cur_pa;
    for (int depth = 0; depth < 4; depth++) {
        uint64_t e[2] = { 0, 0 };
        nvgpu_vk_vram_read_pramin(st->ctx, e, cur_pa, 16);
        /* A PD4..PD1 PDE has bit0=0 (IS_PTE=0) and bits[2:1]=1 (APERTURE=VIDMEM) */
        if ((e[0] & 1ULL) == 0ULL && ((e[0] >> 1) & 3ULL) == 1ULL) {
            uint64_t next_pa = e[0] & 0x000FFFFFFFFFF000ULL;
            if (next_pa == 0 || next_pa == cur_pa) break;
            cur_pa = next_pa;
            chain[chain_len++] = cur_pa;
        } else {
            break;
        }
    }

    uint64_t pd0_0_pa = chain[chain_len - 1];
    uint64_t pd1_pa   = (chain_len >= 2) ? chain[chain_len - 2] : 0ULL;
    if (num_pd0 > 1 && pd1_pa == 0ULL) {
        fprintf(stderr, "[vk-bar1] Cannot locate PD1 for %u MB BAR1 (chain_len=%d)\n",
                (unsigned)(bsz >> 20), chain_len);
        return false;
    }

    st->bar1_pd1_pa         = pd1_pa;
    st->bar1_num_pd0        = num_pd0;
    st->bar1_total_hw_slots = total_hw_slots;
    st->bar1_num_slots      = usable_slots;
    memset(st->bar1_pd0_pa, 0, sizeof(st->bar1_pd0_pa));
    memset(st->bar1_pd0_owned, 0, sizeof(st->bar1_pd0_owned));
    st->bar1_pd0_pa[0] = pd0_0_pa;

    /* Populate PD1[1 .. num_pd0-1] with existing or newly-allocated 4 KB PD0 VRAM pages */
    bool allocated_any_pd0 = false;
    uint8_t zero_page[4096];
    memset(zero_page, 0, sizeof(zero_page));
    for (uint32_t p = 1; p < num_pd0; p++) {
        uint64_t pde = 0ULL;
        nvgpu_vk_vram_read_pramin(st->ctx, &pde, pd1_pa + (uint64_t)p * 8ULL, 8);
        if ((pde & 1ULL) == 0ULL && ((pde >> 1) & 3ULL) == 1ULL &&
            (pde & 0x000FFFFFFFFFF000ULL) != 0ULL) {
            st->bar1_pd0_pa[p] = pde & 0x000FFFFFFFFFF000ULL;
            st->bar1_pd0_owned[p] = false;
        } else if (pde == 0ULL) {
            uint64_t new_pd0_pa = 0ULL;
            pthread_mutex_lock(&st->rm_lock);
            int arc = nvgpu_vram_alloc_phys(rm, 4096ULL, 4096ULL, &new_pd0_pa);
            pthread_mutex_unlock(&st->rm_lock);
            if (arc != 0) {
                fprintf(stderr, "[vk-bar1] Failed to allocate PD0[%u] VRAM page for %u MB BAR1\n",
                        p, (unsigned)(bsz >> 20));
                goto fail_pd0;
            }
            nvgpu_vk_vram_write_pramin(st->ctx, new_pd0_pa, zero_page, sizeof(zero_page));
            /* NV_MMU_VER3_PDE: IS_PTE=0, APERTURE=1(VIDMEM), PCF=2 -> 0x12 | pa */
            uint64_t new_pde = (1ULL << 1) | (2ULL << 3) | (new_pd0_pa & 0x000FFFFFFFFFF000ULL);
            nvgpu_vk_vram_write_pramin(st->ctx, pd1_pa + (uint64_t)p * 8ULL, &new_pde, 8);
            st->bar1_pd0_pa[p] = new_pd0_pa;
            st->bar1_pd0_owned[p] = true;
            allocated_any_pd0 = true;
        } else {
            fprintf(stderr, "[vk-bar1] Unexpected PD1[%u]=0x%016llx for %u MB BAR1\n",
                    p, (unsigned long long)pde, (unsigned)(bsz >> 20));
            goto fail_pd0;
        }
    }
    if (allocated_any_pd0) {
        vk_bar0_wr32(gsp, 0xB830B0U, 0x80000043U);
        usleep(50);
    }

    st->bar1_slots = (Bar1Slot *)calloc(usable_slots, sizeof(Bar1Slot));
    if (!st->bar1_slots) goto fail_pd0;

    /* Hardware round-trip self-test on low PD0[0] slot 124 (248 MB) AND high slot (if >256 MB) */
    uint32_t low_test_slot = 124U;
    if (!bar1_self_test_slot(st, low_test_slot, 0x5070BA21U)) {
        goto fail_pd0;
    }
    uint32_t high_test_slot = 0U;
    if (total_hw_slots > 128U) {
        high_test_slot = total_hw_slots - 2U;
        if (!bar1_self_test_slot(st, high_test_slot, 0x5070F00DU)) {
            goto fail_pd0;
        }
    }

    /* Audit usable PD0 entries (4 .. total_hw_slots - 5) and reserve any pre-populated GSP slots */
    uint32_t pre_used_usable = 0;
    for (uint32_t hw = NVGPU_VK_BAR1_BASE_SLOT; hw < NVGPU_VK_BAR1_BASE_SLOT + usable_slots; hw++) {
        uint64_t e[2] = { 0, 0 };
        nvgpu_vk_vram_read_pramin(st->ctx, e, bar1_slot_dpde_pa(st, hw), 16);
        if (e[0] != 0ULL || e[1] != 0ULL) {
            st->bar1_slots[hw - NVGPU_VK_BAR1_BASE_SLOT].in_use = true;
            st->bar1_slots[hw - NVGPU_VK_BAR1_BASE_SLOT].num_slots = 0U;
            pre_used_usable++;
        }
    }

    st->bar1_ready = true;
    printf("[vk-bar1] %u MB Write-Combining BAR1 VRAM ACTIVE (pd1=0x%llx, pd0[0]=0x%llx, %u PD0s, %u MB pool, pre_used=%u, self-test %s PASS!)\n",
           (unsigned)(bsz >> 20),
           (unsigned long long)pd1_pa,
           (unsigned long long)pd0_0_pa,
           num_pd0,
           usable_slots * 2U,
           pre_used_usable,
           high_test_slot ? "LOW+HIGH" : "LOW");
    fflush(stdout);

    const char *mmu_bar1_env = getenv("NVGPU_MMU_BAR1_POOL");
    const bool want_mmu_bar1 = !(mmu_bar1_env && mmu_bar1_env[0] == '0' && mmu_bar1_env[1] == '\0');
    const uint64_t mmu_pool_bytes = (uint64_t)NVGPU_MMU_POOL_PAGES * 4096ULL;
    const uint32_t mmu_pool_slots = (uint32_t)(mmu_pool_bytes >> 21);
    const uint64_t page2m = 2ULL * 1024ULL * 1024ULL;
    if (want_mmu_bar1 &&
        usable_slots > mmu_pool_slots + 32U &&
        rm->mmu.pool_vram_pa != 0ULL &&
        (rm->mmu.pool_vram_pa & (page2m - 1ULL)) == 0ULL) {
        uint32_t start = usable_slots - mmu_pool_slots;
        bool all_free = true;
        for (uint32_t s = 0; s < mmu_pool_slots; s++) {
            if (st->bar1_slots[start + s].in_use) { all_free = false; break; }
        }
        if (all_free) {
            for (uint32_t s = 0; s < mmu_pool_slots; s++) {
                uint32_t hw = NVGPU_VK_BAR1_BASE_SLOT + start + s;
                uint64_t pa = rm->mmu.pool_vram_pa + (uint64_t)s * page2m;
                uint64_t dpde[2] = {
                    1ULL | (0x10ULL << 3) | (pa & 0x000FFFFFFFFFF000ULL),
                    0ULL
                };
                nvgpu_vk_vram_write_pramin(st->ctx, bar1_slot_dpde_pa(st, hw), dpde, 16);
            }
            vk_bar0_wr32(gsp, 0xB830B0U, 0x80000043U);
            usleep(50);
            volatile uint8_t *pool_va = st->bar1_cpu + (uint64_t)(NVGPU_VK_BAR1_BASE_SLOT + start) * page2m;
            uint64_t bar1_pd4_0 = *(volatile const uint64_t *)pool_va;
            if (bar1_pd4_0 == rm->mmu.pd4_va[0]) {
                for (uint32_t s = 0; s < mmu_pool_slots; s++) {
                    st->bar1_slots[start + s].in_use = true;
                    st->bar1_slots[start + s].num_slots = 0U;
                }
                st->bar1_mmu_slot_start = start;
                st->bar1_mmu_slot_count = mmu_pool_slots;
                pthread_mutex_lock(&st->rm_lock);
                nvgpu_mmu_attach_bar1_pool(rm, pool_va, mmu_pool_bytes);
                pthread_mutex_unlock(&st->rm_lock);
                printf("[vk-bar1] Mapped %u MB MMU page-table pool into WC BAR1 (hw_slots %u..%u, self-test PASS!)\n",
                       (unsigned)(mmu_pool_bytes >> 20),
                       NVGPU_VK_BAR1_BASE_SLOT + start,
                       NVGPU_VK_BAR1_BASE_SLOT + start + mmu_pool_slots - 1U);
                fflush(stdout);
            } else {
                uint64_t zero_dpde[2] = { 0ULL, 0ULL };
                for (uint32_t s = 0; s < mmu_pool_slots; s++) {
                    uint32_t hw = NVGPU_VK_BAR1_BASE_SLOT + start + s;
                    nvgpu_vk_vram_write_pramin(st->ctx, bar1_slot_dpde_pa(st, hw), zero_dpde, 16);
                }
                vk_bar0_wr32(gsp, 0xB830B0U, 0x80000043U);
                usleep(50);
                fprintf(stderr, "[vk-bar1] MMU pool BAR1 self-test mismatch: got 0x%016llx exp 0x%016llx (using PRAMIN fallback)\n",
                        (unsigned long long)bar1_pd4_0, (unsigned long long)rm->mmu.pd4_va[0]);
            }
        }
    }
    return true;

fail_pd0:
    if (st->bar1_slots) {
        free(st->bar1_slots);
        st->bar1_slots = NULL;
    }
    for (uint32_t p = 1; p < num_pd0; p++) {
        if (st->bar1_pd0_owned[p] && st->bar1_pd0_pa[p]) {
            uint64_t zero_pde = 0ULL;
            nvgpu_vk_vram_write_pramin(st->ctx, pd1_pa + (uint64_t)p * 8ULL, &zero_pde, 8);
            pthread_mutex_lock(&st->rm_lock);
            nvgpu_vram_free_phys(rm, st->bar1_pd0_pa[p], 4096ULL);
            pthread_mutex_unlock(&st->rm_lock);
            st->bar1_pd0_owned[p] = false;
            st->bar1_pd0_pa[p] = 0ULL;
        }
    }
    if (allocated_any_pd0) {
        vk_bar0_wr32(gsp, 0xB830B0U, 0x80000043U);
    }
    st->bar1_num_slots = 0;
    return false;
}

static bool bar1_bm_is_free(const uint64_t bm[4], uint32_t b, uint32_t nblk) {
    uint32_t end = b + nblk;
    while (b < end) {
        uint32_t w = b >> 6;
        uint32_t off = b & 63U;
        uint32_t take = 64U - off;
        if (take > (end - b)) take = end - b;
        uint64_t mask = (take == 64U) ? ~0ULL : (((1ULL << take) - 1ULL) << off);
        if ((bm[w] & mask) != 0ULL) return false;
        b += take;
    }
    return true;
}

static void bar1_bm_set(uint64_t bm[4], uint32_t b, uint32_t nblk) {
    uint32_t end = b + nblk;
    while (b < end) {
        uint32_t w = b >> 6;
        uint32_t off = b & 63U;
        uint32_t take = 64U - off;
        if (take > (end - b)) take = end - b;
        uint64_t mask = (take == 64U) ? ~0ULL : (((1ULL << take) - 1ULL) << off);
        bm[w] |= mask;
        b += take;
    }
}

static void bar1_bm_clear(uint64_t bm[4], uint32_t b, uint32_t nblk) {
    uint32_t end = b + nblk;
    while (b < end) {
        uint32_t w = b >> 6;
        uint32_t off = b & 63U;
        uint32_t take = 64U - off;
        if (take > (end - b)) take = end - b;
        uint64_t mask = (take == 64U) ? ~0ULL : (((1ULL << take) - 1ULL) << off);
        bm[w] &= ~mask;
        b += take;
    }
}

static uint32_t bar1_bm_popcount(const uint64_t bm[4]) {
    return (uint32_t)(__builtin_popcountll(bm[0]) +
                      __builtin_popcountll(bm[1]) +
                      __builtin_popcountll(bm[2]) +
                      __builtin_popcountll(bm[3]));
}

static bool bar1_bm_empty(const uint64_t bm[4]) {
    return (bm[0] | bm[1] | bm[2] | bm[3]) == 0ULL;
}

static void bar1_publish_used_locked(NVGPUVkState *st) {
    if (!st || !st->sem_pool_cpu) return;
    uint32_t blocks64k = 0;
    for (uint32_t i = 0; i < st->bar1_num_slots; i++) {
        const Bar1Slot *sl = &st->bar1_slots[i];
        if (!sl->in_use || sl->num_slots == 0U) continue;
        if (sl->is_subpool) {
            blocks64k += bar1_bm_popcount(sl->sub_bitmap);
        } else {
            blocks64k += sl->num_slots * 32U;
        }
    }
    uint32_t *slot = (uint32_t *)(st->sem_pool_cpu + NVGPU_VK_BAR1_USED_64K_OFFSET);
    __atomic_store_n(slot, blocks64k, __ATOMIC_RELEASE);
}

int nvgpu_vk_alloc_bar1_ex(NVGPUContext *ctx, uint64_t size, uint64_t align,
                           uint64_t *out_vram_pa, uint64_t *out_bar1_off, void **out_cpu_ptr) {
    if (!ctx || nvgpu_vk_is_remote_ptr(ctx) || !out_vram_pa || size == 0) return -1;
    nvgpu_vk_broker_reap_exports(ctx);
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return -1;

    const uint64_t page2m = 2ULL * 1024ULL * 1024ULL;
    const uint64_t blk64k = NVGPU_VK_BAR1_SUBBLOCK_BYTES;

    pthread_mutex_lock(&st->bar1_lock);
    if (!bar1_init_locked(st)) {
        pthread_mutex_unlock(&st->bar1_lock);
        atomic_fetch_add_explicit(&st->bar1_alloc_fail, 1, memory_order_relaxed);
        return -1;
    }

    /* Fast contiguous BAR1 super-slab sub-allocator (64 KB blocks, up to 16 MB = 8 x 2 MB
     * contiguous super-slab, 256 blocks per super-slab):
     * Packs sub-2 MB and odd-sized <4 MB (e.g. 1.5 MB) D3D12_HEAP_TYPE_UPLOAD buffers tightly
     * inside 176 MB WC BAR1 without stranding 0.5 MB tails or flushing HubMMU TLB per alloc. */
    if (align <= (1ULL << 20) &&
        (size < page2m || (size < (4ULL << 20) && (size % page2m) != 0ULL))) {
        uint32_t nblk = (uint32_t)((size + blk64k - 1ULL) / blk64k);
        if (nblk == 0U) nblk = 1U;
        if (nblk <= NVGPU_VK_BAR1_SUPER_BLOCKS) {
            uint32_t align_blk = 1U;
            if (align > blk64k) {
                uint64_t ab = (align + blk64k - 1ULL) / blk64k;
                while (align_blk < ab && align_blk < 16U) align_blk <<= 1;
            }
            /* 1. Try existing head subpools first (zero PRAMIN/TLB/RM overhead!) */
            for (uint32_t i = 0; i < st->bar1_num_slots; i++) {
                Bar1Slot *sl = &st->bar1_slots[i];
                if (!sl->in_use || !sl->is_subpool || sl->num_slots == 0U) continue;
                for (uint32_t b = 0; b + nblk <= sl->sub_total_blocks; b += align_blk) {
                    if (bar1_bm_is_free(sl->sub_bitmap, b, nblk)) {
                        bar1_bm_set(sl->sub_bitmap, b, nblk);
                        sl->sub_blocks[b] = (uint16_t)nblk;
                        uint64_t off_in_slot = (uint64_t)b * blk64k;
                        uint64_t bar1_off = (uint64_t)(NVGPU_VK_BAR1_BASE_SLOT + i) * page2m + off_in_slot;
                        *out_vram_pa = sl->vram_pa + off_in_slot;
                        if (out_bar1_off) *out_bar1_off = bar1_off;
                        if (out_cpu_ptr)  *out_cpu_ptr  = (void *)(st->bar1_cpu + bar1_off);
                        bar1_publish_used_locked(st);
                        atomic_fetch_add_explicit(&st->bar1_alloc_ok, 1, memory_order_relaxed);
                        pthread_mutex_unlock(&st->bar1_lock);
                        vk_publish_vram_used(ctx, st);
                        return 0;
                    }
                }
            }
            /* 2. Carve a new contiguous BAR1 super-slab (try 8, 4, 2, 1 slots) */
            static const uint32_t slab_tiers[4] = { NVGPU_VK_BAR1_SUPER_SLOTS, 4U, 2U, 1U };
            NVGPURm *rm = nvgpu_ctx_get_rm(ctx);
            NVGPUGsp *gsp = nvgpu_ctx_get_gsp(ctx);
            int slot_idx = -1;
            uint32_t chosen_slots = 0U;
            uint64_t vram_pa = 0ULL;
            for (size_t t = 0; t < 4; t++) {
                uint32_t want_slots = slab_tiers[t];
                if (want_slots * 32U < nblk) continue;
                int cand = -1;
                for (uint32_t i = 0; i + want_slots <= st->bar1_num_slots; i++) {
                    bool free_run = true;
                    for (uint32_t k = 0; k < want_slots; k++) {
                        if (st->bar1_slots[i + k].in_use) { free_run = false; i += k; break; }
                    }
                    if (free_run) { cand = (int)i; break; }
                }
                if (cand < 0) continue;
                uint64_t slab_sz = (uint64_t)want_slots * page2m;
                uint64_t cand_pa = 0ULL;
                pthread_mutex_lock(&st->rm_lock);
                int rc = nvgpu_vram_alloc_phys(rm, slab_sz, page2m, &cand_pa);
                pthread_mutex_unlock(&st->rm_lock);
                if (rc == 0) {
                    slot_idx = cand;
                    chosen_slots = want_slots;
                    vram_pa = cand_pa;
                    break;
                }
            }
            if (slot_idx < 0) {
                pthread_mutex_unlock(&st->bar1_lock);
                atomic_fetch_add_explicit(&st->bar1_alloc_fail, 1, memory_order_relaxed);
                return -1;
            }
            for (uint32_t k = 0; k < chosen_slots; k++) {
                uint32_t hw_slot = NVGPU_VK_BAR1_BASE_SLOT + (uint32_t)slot_idx + k;
                uint64_t dpde[2] = {
                    1ULL | (0x10ULL << 3) | ((vram_pa + (uint64_t)k * page2m) & 0x000FFFFFFFFFF000ULL),
                    0ULL
                };
                nvgpu_vk_vram_write_pramin(ctx, bar1_slot_dpde_pa(st, hw_slot), dpde, 16);
                memset(&st->bar1_slots[(uint32_t)slot_idx + k], 0, sizeof(st->bar1_slots[0]));
                st->bar1_slots[(uint32_t)slot_idx + k].in_use = true;
            }
            vk_bar0_wr32(gsp, 0xB830B0U, 0x80000043U);
            usleep(20);

            Bar1Slot *sl = &st->bar1_slots[slot_idx];
            sl->is_subpool       = true;
            sl->num_slots        = chosen_slots;
            sl->sub_total_blocks = chosen_slots * 32U;
            sl->vram_pa          = vram_pa;
            sl->size             = (uint64_t)chosen_slots * page2m;
            bar1_bm_set(sl->sub_bitmap, 0U, nblk);
            sl->sub_blocks[0]    = (uint16_t)nblk;

            uint64_t bar1_off = (uint64_t)(NVGPU_VK_BAR1_BASE_SLOT + (uint32_t)slot_idx) * page2m;
            *out_vram_pa = vram_pa;
            if (out_bar1_off) *out_bar1_off = bar1_off;
            if (out_cpu_ptr)  *out_cpu_ptr  = (void *)(st->bar1_cpu + bar1_off);
            uint32_t cur = atomic_fetch_add_explicit(&st->bar1_cur_slots, chosen_slots, memory_order_relaxed) + chosen_slots;
            uint32_t peak = atomic_load_explicit(&st->bar1_peak_slots, memory_order_relaxed);
            while (cur > peak && !atomic_compare_exchange_weak(&st->bar1_peak_slots, &peak, cur)) {}
            bar1_publish_used_locked(st);
            atomic_fetch_add_explicit(&st->bar1_alloc_ok, 1, memory_order_relaxed);
            pthread_mutex_unlock(&st->bar1_lock);
            vk_publish_vram_used(ctx, st);
            return 0;
        }
    }

    uint32_t nslots = (uint32_t)((size + page2m - 1ULL) / page2m);
    if (nslots == 0 || nslots > st->bar1_num_slots) {
        pthread_mutex_unlock(&st->bar1_lock);
        atomic_fetch_add_explicit(&st->bar1_alloc_fail, 1, memory_order_relaxed);
        return -1;
    }

    int start = -1;
    for (uint32_t i = 0; i + nslots <= st->bar1_num_slots; i++) {
        bool free_run = true;
        for (uint32_t k = 0; k < nslots; k++) {
            if (st->bar1_slots[i + k].in_use) { free_run = false; i += k; break; }
        }
        if (free_run) { start = (int)i; break; }
    }
    if (start < 0) {
        pthread_mutex_unlock(&st->bar1_lock);
        atomic_fetch_add_explicit(&st->bar1_alloc_fail, 1, memory_order_relaxed);
        return -1;
    }

    uint64_t vram_sz = (uint64_t)nslots * page2m;
    uint64_t vram_align = (align > page2m) ? align : page2m;
    uint64_t vram_pa = 0;
    NVGPURm *rm = nvgpu_ctx_get_rm(ctx);
    NVGPUGsp *gsp = nvgpu_ctx_get_gsp(ctx);

    pthread_mutex_lock(&st->rm_lock);
    int rc = nvgpu_vram_alloc_phys(rm, vram_sz, vram_align, &vram_pa);
    pthread_mutex_unlock(&st->rm_lock);
    if (rc != 0) {
        pthread_mutex_unlock(&st->bar1_lock);
        atomic_fetch_add_explicit(&st->bar1_alloc_fail, 1, memory_order_relaxed);
        return -1;
    }

    for (uint32_t k = 0; k < nslots; k++) {
        uint32_t hw_slot = NVGPU_VK_BAR1_BASE_SLOT + (uint32_t)start + k;
        uint64_t dpde[2] = {
            1ULL | (0x10ULL << 3) | ((vram_pa + (uint64_t)k * page2m) & 0x000FFFFFFFFFF000ULL),
            0ULL
        };
        nvgpu_vk_vram_write_pramin(ctx, bar1_slot_dpde_pa(st, hw_slot), dpde, 16);
        memset(&st->bar1_slots[(uint32_t)start + k], 0, sizeof(st->bar1_slots[0]));
        st->bar1_slots[(uint32_t)start + k].in_use    = true;
        st->bar1_slots[(uint32_t)start + k].vram_pa   = (k == 0) ? vram_pa : 0ULL;
        st->bar1_slots[(uint32_t)start + k].size      = (k == 0) ? vram_sz : 0ULL;
        st->bar1_slots[(uint32_t)start + k].num_slots = (k == 0) ? nslots : 0U;
    }
    vk_bar0_wr32(gsp, 0xB830B0U, 0x80000043U);
    usleep(20);

    uint64_t bar1_off = (uint64_t)(NVGPU_VK_BAR1_BASE_SLOT + (uint32_t)start) * page2m;
    *out_vram_pa = vram_pa;
    if (out_bar1_off) *out_bar1_off = bar1_off;
    if (out_cpu_ptr)  *out_cpu_ptr  = (void *)(st->bar1_cpu + bar1_off);
    uint32_t cur = atomic_fetch_add_explicit(&st->bar1_cur_slots, nslots, memory_order_relaxed) + nslots;
    uint32_t peak = atomic_load_explicit(&st->bar1_peak_slots, memory_order_relaxed);
    while (cur > peak && !atomic_compare_exchange_weak(&st->bar1_peak_slots, &peak, cur)) {}
    bar1_publish_used_locked(st);
    atomic_fetch_add_explicit(&st->bar1_alloc_ok, 1, memory_order_relaxed);
    pthread_mutex_unlock(&st->bar1_lock);
    vk_publish_vram_used(ctx, st);
    return 0;
}

int nvgpu_vk_alloc_bar1(NVGPUContext *ctx, uint64_t size, uint64_t align,
                        uint64_t *out_vram_pa, void **out_cpu_ptr) {
    if (!ctx || !out_vram_pa || !out_cpu_ptr || size == 0) return -1;
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        return nvgpu_vk_remote_alloc_bar1(ctx, size, align, out_vram_pa, out_cpu_ptr);
    }
    return nvgpu_vk_alloc_bar1_ex(ctx, size, align, out_vram_pa, NULL, out_cpu_ptr);
}

void nvgpu_vk_free_bar1(NVGPUContext *ctx, uint64_t vram_pa, uint64_t size) {
    if (!ctx) return;
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        nvgpu_vk_remote_free_bar1(ctx, vram_pa, size);
        return;
    }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st || !st->bar1_ready) return;

    if (defer_export_free(st, vram_pa, size, false, true)) return;
    const uint64_t blk64k = NVGPU_VK_BAR1_SUBBLOCK_BYTES;

    pthread_mutex_lock(&st->bar1_lock);
    for (uint32_t i = 0; i < st->bar1_num_slots; i++) {
        Bar1Slot *sl = &st->bar1_slots[i];
        if (!sl->in_use || sl->num_slots == 0) continue;

        if (sl->is_subpool && vram_pa >= sl->vram_pa && vram_pa < sl->vram_pa + sl->size) {
            uint64_t off = vram_pa - sl->vram_pa;
            if ((off % blk64k) == 0ULL) {
                uint32_t b = (uint32_t)(off / blk64k);
                uint32_t nblk = sl->sub_blocks[b];
                if (nblk > 0U && b + nblk <= sl->sub_total_blocks) {
                    bar1_bm_clear(sl->sub_bitmap, b, nblk);
                    sl->sub_blocks[b] = 0U;
                    if (bar1_bm_empty(sl->sub_bitmap)) {
                        uint64_t base_pa = sl->vram_pa;
                        uint64_t base_sz = sl->size;
                        uint32_t nslots = sl->num_slots;
                        uint64_t zero_dpde[2] = { 0ULL, 0ULL };
                        for (uint32_t k = 0; k < nslots; k++) {
                            uint32_t hw_slot = NVGPU_VK_BAR1_BASE_SLOT + i + k;
                            nvgpu_vk_vram_write_pramin(ctx, bar1_slot_dpde_pa(st, hw_slot), zero_dpde, 16);
                            memset(&st->bar1_slots[i + k], 0, sizeof(st->bar1_slots[i + k]));
                        }
                        vk_bar0_wr32(nvgpu_ctx_get_gsp(ctx), 0xB830B0U, 0x80000043U);
                        atomic_fetch_sub_explicit(&st->bar1_cur_slots, nslots, memory_order_relaxed);
                        pthread_mutex_lock(&st->rm_lock);
                        nvgpu_vram_free_phys(nvgpu_ctx_get_rm(ctx), base_pa, base_sz);
                        pthread_mutex_unlock(&st->rm_lock);
                    }
                    bar1_publish_used_locked(st);
                }
            }
            break;
        }

        if (!sl->is_subpool && sl->vram_pa == vram_pa) {
            uint32_t nslots = sl->num_slots;
            uint64_t vram_sz = sl->size;
            uint64_t zero_dpde[2] = { 0ULL, 0ULL };
            for (uint32_t k = 0; k < nslots; k++) {
                uint32_t hw_slot = NVGPU_VK_BAR1_BASE_SLOT + i + k;
                nvgpu_vk_vram_write_pramin(ctx, bar1_slot_dpde_pa(st, hw_slot), zero_dpde, 16);
                memset(&st->bar1_slots[i + k], 0, sizeof(st->bar1_slots[i + k]));
            }
            vk_bar0_wr32(nvgpu_ctx_get_gsp(ctx), 0xB830B0U, 0x80000043U);
            atomic_fetch_sub_explicit(&st->bar1_cur_slots, nslots, memory_order_relaxed);
            bar1_publish_used_locked(st);
            pthread_mutex_lock(&st->rm_lock);
            nvgpu_vram_free_phys(nvgpu_ctx_get_rm(ctx), vram_pa, vram_sz);
            pthread_mutex_unlock(&st->rm_lock);
            break;
        }
    }
    pthread_mutex_unlock(&st->bar1_lock);
    vk_publish_vram_used(ctx, st);
}

void nvgpu_vk_bar1_adjust_direct(NVGPUContext *ctx, int32_t delta) {
    if (nvgpu_vk_is_remote_ptr(ctx))
        nvgpu_vk_remote_bar1_adjust_direct(ctx, delta);
}

void nvgpu_vk_bar1_mark_dirty(NVGPUContext *ctx) {
    if (nvgpu_vk_is_remote_ptr(ctx))
        nvgpu_vk_remote_bar1_mark_dirty(ctx);
}

void nvgpu_vk_ring_batch_begin(NVGPUContext *ctx) {
    if (nvgpu_vk_is_remote_ptr(ctx))
        nvgpu_vk_remote_ring_batch_begin(ctx);
}

void nvgpu_vk_ring_batch_end(NVGPUContext *ctx) {
    if (nvgpu_vk_is_remote_ptr(ctx))
        nvgpu_vk_remote_ring_batch_end(ctx);
}

uint64_t nvgpu_vk_get_bar1_used_active(void) {
    uint64_t rv = nvgpu_vk_remote_get_bar1_used_active();
    if (rv != UINT64_MAX) return rv;
    pthread_mutex_lock(&g_vk_singleton_lock);
    NVGPUContext *ctx = g_vk_singleton_ctx;
    uint64_t used = 0ULL;
    if (ctx) {
        NVGPUVkState *st = *nvgpu_ctx_vk_state_slot(ctx);
        if (st && st->sem_pool_cpu) {
            const uint32_t *slot = (const uint32_t *)(st->sem_pool_cpu + NVGPU_VK_BAR1_USED_64K_OFFSET);
            used = (uint64_t)__atomic_load_n(slot, __ATOMIC_ACQUIRE) << 16;
        }
    }
    pthread_mutex_unlock(&g_vk_singleton_lock);
    return used;
}

/* =========================================================================
 * Direct NV_DISPLAY (VK_KHR_display) WSI Bridge
 * ========================================================================= */
int nvgpu_vk_disp_probe(NVGPUContext *ctx, NVGPUDisplayInfo *out_info) {
    if (!ctx || !out_info) return -1;
    memset(out_info, 0, sizeof(*out_info));
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        return nvgpu_vk_remote_disp_probe(ctx, out_info);
    }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return -1;

    pthread_mutex_lock(&st->rm_lock);
    int rc = 0;
    if (!st->disp) {
        rc = nvgpu_disp_init(ctx, &st->disp, out_info);
    } else {
        rc = nvgpu_disp_probe(st->disp, out_info);
    }
    pthread_mutex_unlock(&st->rm_lock);
    return rc;
}

int nvgpu_vk_disp_probe_singleton(NVGPUDisplayInfo *out_info) {
    if (!out_info) return -1;
    memset(out_info, 0, sizeof(*out_info));

    /* Reuse active singleton context if already open; otherwise open temporarily */
    NVGPUContext *ctx = NULL;
    bool opened_here = false;
    pthread_mutex_lock(&g_vk_singleton_lock);
    if (g_vk_singleton_ctx) {
        ctx = g_vk_singleton_ctx;
        g_vk_singleton_refs++;
    }
    pthread_mutex_unlock(&g_vk_singleton_lock);

    if (!ctx) {
        if (nvgpu_vk_open(NULL, &ctx) != 0 || !ctx) return -1;
        opened_here = true;
    }

    int rc = nvgpu_vk_disp_probe(ctx, out_info);

    if (opened_here) {
        nvgpu_vk_close(ctx);
    } else {
        pthread_mutex_lock(&g_vk_singleton_lock);
        if (g_vk_singleton_refs > 0) g_vk_singleton_refs--;
        pthread_mutex_unlock(&g_vk_singleton_lock);
    }
    return rc;
}

static int vk_sem_id_to_dart_iova(const NVGPUVkState *st, uint32_t sem_id,
                                  uint64_t *out_iova) {
    if (!st || !out_iova || sem_id >= NVGPU_VK_MAX_SEMS || !st->dma_sem_pool.segments)
        return -EINVAL;
    uint64_t target_off = (uint64_t)sem_id * NVGPU_VK_SEM_STRIDE;
    uint64_t cur_off = 0;
    for (uint32_t i = 0; i < st->dma_sem_pool.info.num_segments; i++) {
        uint64_t slen = st->dma_sem_pool.segments[i].length;
        if (target_off < cur_off + slen) {
            *out_iova = st->dma_sem_pool.segments[i].iova + (target_off - cur_off);
            return 0;
        }
        cur_off += slen;
    }
    return -ERANGE;
}

int nvgpu_vk_disp_modeset(NVGPUContext *ctx, uint32_t display_id, uint32_t mode_index) {
    if (!ctx) return -1;
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        return nvgpu_vk_remote_disp_modeset(ctx, display_id, mode_index);
    }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return -1;

    pthread_mutex_lock(&st->rm_lock);
    if (!st->disp) {
        NVGPUDisplayInfo tmp;
        if (nvgpu_disp_init(ctx, &st->disp, &tmp) != 0) {
            pthread_mutex_unlock(&st->rm_lock);
            return -1;
        }
    }
    int rc = nvgpu_disp_modeset(st->disp, display_id, mode_index);
    pthread_mutex_unlock(&st->rm_lock);
    return rc;
}

int nvgpu_vk_disp_flip(NVGPUContext *ctx, const NVGPUDisplayFlipParams *flip,
                       uint32_t wait_sem_id, uint64_t wait_sem_val,
                       uint64_t *out_flip_seq) {
    if (!ctx || !flip) return -EINVAL;
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        return nvgpu_vk_remote_disp_flip(ctx, flip, wait_sem_id, wait_sem_val, out_flip_seq);
    }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return -ENODEV;

    NVGPUDisplayFlipParams hw_flip = *flip;
    if (wait_sem_val > 0ULL && !hw_flip.acq_sem_iova) {
        uint64_t sem_iova = 0ULL;
        if (vk_sem_id_to_dart_iova(st, wait_sem_id, &sem_iova) == 0 &&
            (sem_iova & 0xFULL) == 0ULL) {
            hw_flip.acq_sem_iova = sem_iova;
            hw_flip.acq_sem_val  = wait_sem_val;
        } else {
            /* Safe fallback if semaphore pool address is unavailable or unaligned */
            int wrc = nvgpu_vk_sem_wait(ctx, &wait_sem_id, &wait_sem_val,
                                        1U, false, 2000000000ULL);
            if (wrc != 0) return wrc;
        }
    }

    pthread_mutex_lock(&st->rm_lock);
    if (!st->disp) {
        NVGPUDisplayInfo tmp;
        if (nvgpu_disp_init(ctx, &st->disp, &tmp) != 0) {
            pthread_mutex_unlock(&st->rm_lock);
            return -EIO;
        }
    }
    int rc = nvgpu_disp_flip(st->disp, &hw_flip, out_flip_seq);
    pthread_mutex_unlock(&st->rm_lock);
    return rc;
}

int nvgpu_vk_disp_wait_flip(NVGPUContext *ctx, uint32_t display_id,
                            uint64_t flip_seq, uint64_t timeout_ns) {
    if (flip_seq == 0ULL) return 0;
    if (!ctx) return -EINVAL;
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        return nvgpu_vk_remote_disp_wait_flip(ctx, display_id, flip_seq, timeout_ns);
    }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return -ENODEV;

    /* Never hold st->rm_lock while waiting for hardware flip completion. */
    pthread_mutex_lock(&st->rm_lock);
    NVGPUDisplay *disp = st->disp;
    pthread_mutex_unlock(&st->rm_lock);
    if (!disp) return -ENODEV;
    return nvgpu_disp_wait_flip(disp, display_id, flip_seq, timeout_ns);
}

int nvgpu_vk_disp_scanout(NVGPUContext *ctx, uint32_t display_id,
                          uint64_t vram_pa, uint32_t width, uint32_t height,
                          uint32_t stride_bytes) {
    if (!ctx) return -1;
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        return nvgpu_vk_remote_disp_scanout(ctx, display_id, vram_pa, width, height, stride_bytes);
    }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return -1;

    pthread_mutex_lock(&st->rm_lock);
    if (!st->disp) {
        NVGPUDisplayInfo tmp;
        if (nvgpu_disp_init(ctx, &st->disp, &tmp) != 0) {
            pthread_mutex_unlock(&st->rm_lock);
            return -1;
        }
    }
    int rc = nvgpu_disp_scanout_vram(st->disp, display_id, vram_pa, width, height, stride_bytes);
    pthread_mutex_unlock(&st->rm_lock);
    return rc;
}

int nvgpu_vk_disp_set_vrr(NVGPUContext *ctx, const NVGPUDisplayVrrConfig *cfg) {
    if (!ctx || !cfg) return -1;
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        return nvgpu_vk_remote_disp_set_vrr(ctx, cfg);
    }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return -1;

    pthread_mutex_lock(&st->rm_lock);
    if (!st->disp) {
        NVGPUDisplayInfo tmp;
        if (nvgpu_disp_init(ctx, &st->disp, &tmp) != 0) {
            pthread_mutex_unlock(&st->rm_lock);
            return -1;
        }
    }
    int rc = nvgpu_disp_set_vrr(st->disp, cfg);
    pthread_mutex_unlock(&st->rm_lock);
    return rc;
}

int nvgpu_vk_disp_set_hdr10_metadata(NVGPUContext *ctx, const NVGPUDisplayHdr10Metadata *meta) {
    if (!ctx || !meta) return -1;
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        return nvgpu_vk_remote_disp_set_hdr10_metadata(ctx, meta);
    }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return -1;

    pthread_mutex_lock(&st->rm_lock);
    if (!st->disp) {
        NVGPUDisplayInfo tmp;
        if (nvgpu_disp_init(ctx, &st->disp, &tmp) != 0) {
            pthread_mutex_unlock(&st->rm_lock);
            return -1;
        }
    }
    int rc = nvgpu_disp_set_hdr10_metadata(st->disp, meta);
    pthread_mutex_unlock(&st->rm_lock);
    return rc;
}

int nvgpu_vk_disp_set_cursor(NVGPUContext *ctx, const NVGPUDisplayCursorParams *cursor) {
    if (!ctx || !cursor) return -1;
    if (nvgpu_vk_is_remote_ptr(ctx)) {
        return nvgpu_vk_remote_disp_set_cursor(ctx, cursor);
    }
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return -1;

    pthread_mutex_lock(&st->rm_lock);
    if (!st->disp) {
        NVGPUDisplayInfo tmp;
        if (nvgpu_disp_init(ctx, &st->disp, &tmp) != 0) {
            pthread_mutex_unlock(&st->rm_lock);
            return -1;
        }
    }
    int rc = nvgpu_disp_set_cursor(st->disp, cursor);
    pthread_mutex_unlock(&st->rm_lock);
    return rc;
}

void nvgpu_vk_diag_log_line(NVGPUContext *ctx) {
    if (!ctx || nvgpu_vk_is_remote_ptr(ctx)) return;
    NVGPUVkState *st = vk_ensure_state(ctx);
    if (!st) return;

    struct {
        uint32_t pexCounterMask;
        uint32_t pexCounters[7];
    } pex;
    memset(&pex, 0, sizeof(pex));
    pex.pexCounterMask = 0x3U; /* TX_BYTES | RX_BYTES */
    uint32_t rm_st = 0;
    uint64_t p2m = 0, p64k = 0, p4k = 0;
    NVGPUVramStats vs = {0};
    NVGPUTelemetry tel = {0};

    NVGPURm *rm = nvgpu_ctx_get_rm(ctx);
    pthread_mutex_lock(&st->rm_lock);
    int prc = nvgpu_rm_ctrl(rm, rm->h_subdevice, 0x20801819U /* GET_PEX_UTIL_COUNTERS */,
                            &pex, sizeof(pex), &rm_st);
    nvgpu_mmu_get_page_stats_ex(rm, &p2m, &p64k, &p4k);
    (void)nvgpu_vram_get_stats(ctx, &vs);
    (void)nvgpu_get_telemetry(ctx, &tel);
    pthread_mutex_unlock(&st->rm_lock);

    static bool s_have_prev = false;
    static uint32_t s_prev_tx = 0, s_prev_rx = 0;
    static uint64_t s_prev_ns = 0;
    uint64_t now_ns = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    uint32_t dtx = (s_have_prev && prc == 0) ? (pex.pexCounters[0] - s_prev_tx) : 0U;
    uint32_t drx = (s_have_prev && prc == 0) ? (pex.pexCounters[1] - s_prev_rx) : 0U;
    double dt_s = (s_have_prev && now_ns > s_prev_ns) ? ((double)(now_ns - s_prev_ns) / 1e9) : 0.0;
    if (prc == 0) { s_prev_tx = pex.pexCounters[0]; s_prev_rx = pex.pexCounters[1]; s_prev_ns = now_ns; s_have_prev = true; }

    ProfileSample ps;
    memset(&ps, 0, sizeof(ps));
    nvgpu_ctx_profile_sample(ctx, &ps);

    uint64_t gart_used = st->sem_pool_cpu
        ? __atomic_load_n((uint64_t *)(st->sem_pool_cpu + NVGPU_VK_GART_USED_OFFSET), __ATOMIC_ACQUIRE)
        : 0ULL;
    const int gmode = vk_gart_cached_mode();
    fprintf(stderr,
            "[diag] mode=%s dt=%.2f gpc_mhz=%.1f mclk_mhz=%.1f gpu%%=%d fb%%=%d pwr_w=%.1f temp=%dC "
            "pex_rc=%d(0x%x) pex_dtx=%u pex_drx=%u "
            "vram_used_mb=%.1f gart_used_mb=%.1f gart_allocs=%llu(%.1fMB) gart_binds=rw:%llu/ro:%llu/coh:%llu vram_allocs=%llu(%.1fMB) "
            "bar1_slots=%u/peak=%u/ok=%llu/fail=%llu mmu_2m=%llu mmu_64k=%llu mmu_4k=%llu tlb_inv=%llu pt4k_rec=%llu\n",
            gmode == 0 ? "COH" : (gmode == 2 ? "ALL" : "SEL"), dt_s,
            ps.graphics_khz > 0 ? ps.graphics_khz / 1000.0 : -1.0,
            ps.memory_khz > 0 ? ps.memory_khz / 1000.0 : -1.0,
            ps.gpu_pct, ps.fb_pct,
            tel.power_mw / 1000.0, tel.gpu_temp_c,
            prc, rm_st, dtx, drx,
            vs.used_bytes / (1024.0 * 1024.0),
            gart_used / (1024.0 * 1024.0),
            (unsigned long long)atomic_load(&st->gart_alloc_cnt),
            atomic_load(&st->gart_alloc_bytes) / (1024.0 * 1024.0),
            (unsigned long long)atomic_load(&st->gart_bind_cached),
            (unsigned long long)atomic_load(&st->gart_bind_cached_ro),
            (unsigned long long)atomic_load(&st->gart_bind_coh),
            (unsigned long long)atomic_load(&st->vram_alloc_cnt),
            atomic_load(&st->vram_alloc_bytes) / (1024.0 * 1024.0),
            atomic_load(&st->bar1_cur_slots),
            atomic_load(&st->bar1_peak_slots),
            (unsigned long long)atomic_load(&st->bar1_alloc_ok),
            (unsigned long long)atomic_load(&st->bar1_alloc_fail),
            (unsigned long long)p2m,
            (unsigned long long)p64k,
            (unsigned long long)p4k,
            (unsigned long long)rm->tlb_inv_count,
            (unsigned long long)rm->pt4k_reclaim_count);
    fflush(stderr);
}
