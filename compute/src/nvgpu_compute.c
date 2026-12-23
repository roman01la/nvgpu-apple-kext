/*
 * nvgpu_compute.c
 *
 * Standalone Blackwell (GB205 / RTX 5070, sm_120) Compute Engine implementation:
 *   - Golden GR context initialization + NV2080_CTRL_CMD_GPU_PROMOTE_CTX
 *   - BLACKWELL_COMPUTE_B (0xCEC0) channel on GR0
 *   - 64-slot async QMD v5.00 ring buffer + hardware DEPENDENT_QMD0 batch chaining
 *   - On-chip 64-bit GPU PTIMER hardware timestamps (start/end per launch)
 *   - Coalescing GDDR7 VRAM allocator + MMU unmap (nvgpu_buf_alloc / nvgpu_buf_free)
 *   - Double-buffered ping-pong Copy Engine H2D / D2H transfers
 *   - NV2080_CTRL_CMD_PERF_BOOST (max clocks) & static GR geometry query
 *   - Strictly enforces Apple Silicon DART-safe shutdown invariant
 */

#include "nvgpu_compute.h"
#include "nvgpu_gsp.h"
#include "nvgpu_rm.h"
#include "nvgpu_internal.h"
#include "nvgpu_profile.h"
#include "nvgpu_vk.h"

#include <execinfo.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* =========================================================================
 * Apple Silicon DART Crash-Guard Safety Net
 *
 * NVGPUDirect.kext's NVGPUUserClient::clientDied() unmaps DART DMA buffers
 * immediately on process exit/crash. If the GPU still has PCIe BusMaster=1
 * with GSP-RM running, any upstream PCIe TLP panics AppleT8110DART!
 * Installing atexit() + crash signal handlers guarantees BusMaster=0 + FLR
 * BEFORE the process exits or dies on ANY error, assert, or segfault.
 * ========================================================================= */
static NVGPUContext *volatile g_dart_guard_ctx = NULL;
static volatile sig_atomic_t  g_dart_guard_installed = 0;
static volatile sig_atomic_t  g_dart_guard_in_handler = 0;

static void nvgpu_dart_guard_atexit(void) {
    NVGPUContext *ctx = g_dart_guard_ctx;
    if (ctx) {
        fprintf(stderr, "[nvgpu] atexit safety net: quiescing active RTX 5070 context before exit...\n");
        nvgpu_ctx_destroy(ctx);
    }
}

static void nvgpu_dart_guard_signal(int sig) {
    if (__atomic_exchange_n(&g_dart_guard_in_handler, 1, __ATOMIC_ACQ_REL) == 0) {
        NVGPUContext *ctx = g_dart_guard_ctx;
        if (ctx) {
            NVGPUClient *c = nvgpu_ctx_get_client(ctx);
            if (c && c->conn) {
                /* Physically silence all GPU upstream PCIe DMA before DART teardown! */
                nvgpu_set_bus_control(c, true, false);
                usleep(5000);
                nvgpu_reset(c, NVGPU_RESET_FLR);
                nvgpu_set_bus_control(c, true, false);
            }
            g_dart_guard_ctx = NULL;
        }
        const char msg[] = "\n[nvgpu] EMERGENCY DART-SAFE QUIESCE (BusMaster=0 + FLR) on fatal signal!\n";
        (void)write(STDERR_FILENO, msg, sizeof(msg) - 1);
        void *frames[24];
        int n = backtrace(frames, 24);
        backtrace_symbols_fd(frames, n, STDERR_FILENO);
    }
    signal(sig, SIG_DFL);
    raise(sig);
}

static void nvgpu_dart_guard_install(NVGPUContext *ctx) {
    g_dart_guard_ctx = ctx;
    if (__atomic_exchange_n(&g_dart_guard_installed, 1, __ATOMIC_ACQ_REL) == 0) {
        atexit(nvgpu_dart_guard_atexit);
        const int sigs[] = { SIGABRT, SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGINT, SIGTERM };
        for (size_t i = 0; i < sizeof(sigs) / sizeof(sigs[0]); i++) {
            int sig = sigs[i];
            if (sig == SIGINT || sig == SIGTERM) {
                /* Preserve custom non-SIG_DFL shutdown handlers installed by host
                 * daemons/apps (e.g. nvk-vkd, nvgpu-brokerd) so they perform clean
                 * GSP_SUSPEND instead of emergency FLR quiesce. */
                struct sigaction cur;
                if (sigaction(sig, NULL, &cur) == 0 && cur.sa_handler != SIG_DFL)
                    continue;
            }
            struct sigaction sa;
            memset(&sa, 0, sizeof(sa));
            sa.sa_handler = nvgpu_dart_guard_signal;
            sigemptyset(&sa.sa_mask);
            sa.sa_flags = SA_RESETHAND;
            sigaction(sig, &sa, NULL);
        }
    }
}

/* =========================================================================
 * Blackwell Compute (0xCEC0 / NVC6C0) Methods & Constants
 * ========================================================================= */
#define COMP_SET_OBJECT                              0x0000U
#define COMP_SET_SHADER_SHARED_MEMORY_WINDOW_A       0x02A0U
#define COMP_SET_SHADER_SHARED_MEMORY_WINDOW_B       0x02A4U
#define COMP_SEND_PCAS_A                             0x02B4U
#define COMP_SEND_SIGNALING_PCAS2_B                  0x02C0U
#define COMP_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A 0x02E4U
#define COMP_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B 0x02E8U
#define COMP_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C 0x02ECU
#define COMP_SET_SHADER_LOCAL_MEMORY_A               0x0790U
#define COMP_SET_SHADER_LOCAL_MEMORY_B               0x0794U
#define COMP_SET_SHADER_LOCAL_MEMORY_WINDOW_A        0x07B0U
#define COMP_SET_SHADER_LOCAL_MEMORY_WINDOW_B        0x07B4U
#define COMP_INVALIDATE_SHADER_CACHES_NO_WFI         0x1698U

#define PCAS_ACTION_PREFETCH_SCHEDULE                0x00000009U

/* Host Channel (NVC56F / subch 0) Semaphore Methods */
#define HOST_SEM_ADDR_LO                             0x005CU
#define HOST_SEM_ADDR_HI                             0x0060U
#define HOST_SEM_PAYLOAD_LO                          0x0064U
#define HOST_SEM_PAYLOAD_HI                          0x0068U
#define HOST_SEM_EXECUTE                             0x006CU

/* Fixed Virtual Address Windows for SM Shared & Local Memory Apertures */
#define NVGPU_LOCAL_MEM_WINDOW                       0x729300000000ULL
#define NVGPU_SHARED_MEM_WINDOW                      0x729400000000ULL

/* RM Control Command IDs (verified against 620.85.02) */
#define CTRL_CMD_GPU_PROMOTE_CTX                     0x2080012BU
#define CTRL_CMD_INTERNAL_STATIC_KGR_GET_INFO        0x20800A2AU
#define CTRL_CMD_INTERNAL_STATIC_KGR_GET_CTX_BUFS    0x20800A32U
#define CTRL_CMD_PERF_BOOST                          0x2080200AU
#define CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES   0x90F10106U

/* GR Context Engine IDs */
#define GR_ENG_ID_GRAPHICS       0U
#define GR_ENG_ID_GRAPHICS_PATCH 16U

/* GR Info Indices */
#define GR_INFO_SM_VERSION       0x0CU
#define GR_INFO_MAX_WARPS_PER_SM 0x0DU
#define GR_INFO_NUM_GPCS         0x14U
#define GR_INFO_NUM_TPC_PER_GPC  0x17U
#define GR_INFO_GPU_CORE_COUNT   0x1DU
#define GR_INFO_NUM_SM_PER_TPC   0x20U

/* Double-buffered Copy Engine staging: 2 x 8 MB ping-pong = 16 MB DART sysmem */
#define NVGPU_STAGE_CHUNK        (8ULL * 1024ULL * 1024ULL)
#define NVGPU_STAGING_SIZE       (2ULL * NVGPU_STAGE_CHUNK)

/* 64-slot async QMD v5.00 + cbuf0 + hardware timestamp ring (256 KB uncached sysmem PCF=0x19) */
#define NVGPU_QMD_SLOTS          64U
#define NVGPU_QMD_STRIDE         512U    /* 256-byte aligned; QMD v5.00 is 384 B */
#define NVGPU_CBUF0_STRIDE       2048U   /* 256-byte aligned; up to 2 KB kernel args per slot */
#define NVGPU_TS_STRIDE          32U     /* 16 B start record + 16 B end record */
#define NVGPU_QMD_BASE_OFF       0x00000U
#define NVGPU_CBUF0_BASE_OFF     (NVGPU_QMD_SLOTS * NVGPU_QMD_STRIDE)       /* 0x08000 (32 KB) */
#define NVGPU_TS_BASE_OFF        (NVGPU_CBUF0_BASE_OFF + NVGPU_QMD_SLOTS * NVGPU_CBUF0_STRIDE) /* 0x28000 (160 KB) */
#define NVGPU_LAUNCH_BUF_SIZE    (256ULL * 1024ULL)

typedef struct NVGPUSemTs16 {
    uint32_t payload_lo;
    uint32_t payload_hi;
    uint64_t timestamp_ns;
} NVGPUSemTs16;
_Static_assert(sizeof(NVGPUSemTs16) == 16, "NVGPUSemTs16 must be 16 bytes");

typedef struct NVGPULaunchTsPair {
    NVGPUSemTs16 start;
    NVGPUSemTs16 end;
} NVGPULaunchTsPair;
_Static_assert(sizeof(NVGPULaunchTsPair) == 32, "NVGPULaunchTsPair must be 32 bytes");

/* =========================================================================
 * Exact 620.85.02 Wire Structs
 * ========================================================================= */
typedef struct CtrlInternalEngCtxBufInfo {
    uint32_t size;
    uint32_t alignment;
} CtrlInternalEngCtxBufInfo;

typedef struct CtrlStaticGrCtxBufsInfo {
    CtrlInternalEngCtxBufInfo engine[26];
} CtrlStaticGrCtxBufsInfo;

typedef struct CtrlStaticKgrGetCtxBufsParams {
    CtrlStaticGrCtxBufsInfo engineContextBuffersInfo[8];
} CtrlStaticKgrGetCtxBufsParams;
_Static_assert(sizeof(CtrlStaticKgrGetCtxBufsParams) == 8 * 26 * 8, "CtxBufs size mismatch");

typedef struct CtrlInternalGrInfo {
    uint32_t index;
    uint32_t data;
} CtrlInternalGrInfo;

typedef struct CtrlStaticGrInfo {
    CtrlInternalGrInfo infoList[63];
} CtrlStaticGrInfo;

typedef struct CtrlStaticKgrGetInfoParams {
    CtrlStaticGrInfo engineInfo[8];
} CtrlStaticKgrGetInfoParams;
_Static_assert(sizeof(CtrlStaticKgrGetInfoParams) == 8 * 63 * 8, "GrInfo size mismatch");

typedef struct CtrlGpuPromoteCtxEntry {
    uint64_t gpuPhysAddr;
    uint64_t gpuVirtAddr;
    uint64_t size;
    uint32_t physAttr;
    uint16_t bufferId;
    uint8_t  bInitialize;
    uint8_t  bNonmapped;
} CtrlGpuPromoteCtxEntry;
_Static_assert(sizeof(CtrlGpuPromoteCtxEntry) == 32, "PromoteCtxEntry must be 32 bytes");

typedef struct CtrlGpuPromoteCtxParams {
    uint32_t engineType;
    uint32_t hClient;
    uint32_t ChID;
    uint32_t hChanClient;
    uint32_t hObject;
    uint32_t hVirtMemory;
    uint64_t virtAddress;
    uint64_t size;
    uint32_t entryCount;
    uint32_t pad0;
    CtrlGpuPromoteCtxEntry promoteEntry[16];
} CtrlGpuPromoteCtxParams;
_Static_assert(sizeof(CtrlGpuPromoteCtxParams) == 560, "PromoteCtxParams must be 560 bytes");

typedef struct CtrlVaspaceCopyPdesLevel {
    uint64_t physAddress;
    uint64_t size;
    uint32_t aperture;
    uint8_t  pageShift;
    uint8_t  pad[3];
} CtrlVaspaceCopyPdesLevel;
_Static_assert(sizeof(CtrlVaspaceCopyPdesLevel) == 24, "CopyPdesLevel must be 24 bytes");

typedef struct CtrlVaspaceCopyServerReservedPdesParams {
    uint32_t hSubDevice;
    uint32_t subDeviceId;
    uint64_t pageSize;
    uint64_t virtAddrLo;
    uint64_t virtAddrHi;
    uint32_t numLevelsToCopy;
    uint32_t pad0;
    CtrlVaspaceCopyPdesLevel levels[6];
} CtrlVaspaceCopyServerReservedPdesParams;
_Static_assert(sizeof(CtrlVaspaceCopyServerReservedPdesParams) == 184, "CopyPdesParams must be 184 bytes");

typedef struct CtrlPerfBoostParams {
    uint32_t flags;
    uint32_t duration;
} CtrlPerfBoostParams;
_Static_assert(sizeof(CtrlPerfBoostParams) == 8, "PerfBoostParams must be 8 bytes");

typedef struct Nv0000AllocParamsLocal {
    uint32_t hClient;
    uint32_t processID;
    char     processName[100];
    uint32_t pad0;
    uint64_t pOsPidInfo;
} Nv0000AllocParamsLocal;

typedef struct Nv0080AllocParamsLocal {
    uint32_t deviceId;
    uint32_t hClientShare;
    uint32_t hTargetClient;
    uint32_t hTargetDevice;
    uint32_t flags;
    uint32_t pad0;
    uint64_t vaSpaceSize;
    uint64_t vaStartInternal;
    uint64_t vaLimitInternal;
    uint32_t vaMode;
    uint32_t pad1;
} Nv0080AllocParamsLocal;

typedef struct Nv2080AllocParamsLocal {
    uint32_t subDeviceId;
} Nv2080AllocParamsLocal;

typedef struct NvVaspaceAllocParamsLocal {
    uint32_t index;
    uint32_t flags;
    uint64_t vaSize;
    uint64_t vaStartInternal;
    uint64_t vaLimitInternal;
    uint32_t bigPageSize;
    uint32_t pad0;
    uint64_t vaBase;
    uint32_t pasid;
    uint32_t pad1;
} NvVaspaceAllocParamsLocal;

typedef struct NvMemDescLocal {
    uint64_t base;
    uint64_t size;
    uint32_t addressSpace; /* 1=SYSMEM, 2=FBMEM */
    uint32_t cacheAttrib;  /* 0=CACHED */
} NvMemDescLocal;

typedef struct NvChannelAllocParamsLocal {
    uint32_t hObjectError;
    uint32_t hObjectBuffer;
    uint64_t gpFifoOffset;
    uint32_t gpFifoEntries;
    uint32_t flags;
    uint32_t hContextShare;
    uint32_t hVASpace;
    uint32_t hHandleVASpace;
    uint32_t hUserdMemory[8];
    uint32_t pad0;
    uint64_t userdOffset[8];
    uint32_t engineType;
    uint32_t cid;
    uint32_t subDeviceId;
    uint32_t hObjectEccError;
    NvMemDescLocal instanceMem;
    NvMemDescLocal userdMem;
    NvMemDescLocal ramfcMem;
    NvMemDescLocal mthdbufMem;
    uint32_t hPhysChannelGroup;
    uint32_t internalFlags;
    NvMemDescLocal errorNotifierMem;
    NvMemDescLocal eccErrorNotifierMem;
    uint32_t ProcessID;
    uint32_t SubProcessID;
    uint32_t encryptIv[3];
    uint32_t decryptIv[3];
    uint32_t hmacNonce[8];
    uint32_t tpcConfigID;
    uint32_t pad1;
} NvChannelAllocParamsLocal;
_Static_assert(sizeof(NvChannelAllocParamsLocal) == 376, "ChannelAllocParams must be 376 bytes");

/* =========================================================================
 * GR Context Buffer Descriptor
 * ========================================================================= */
typedef struct GrCtxBufDesc {
    uint16_t buf_id;
    uint64_t size;
    bool     phys;
    bool     virt;
    bool     local;
    uint64_t vram_pa;
    uint64_t gpu_va;
} GrCtxBufDesc;

/* =========================================================================
 * Main Compute Context
 * ========================================================================= */
struct NVGPUContext {
    NVGPUClient      client;
    bool             client_open;
    NVGPUGsp         gsp;
    bool             gsp_booted;
    NVGPURm          rm;
    bool             rm_ready;

    /* Privileged golden-context bootstrap client (lives until shutdown) */
    uint32_t         priv_client;
    uint32_t         priv_device;
    uint32_t         priv_subdevice;
    uint32_t         priv_vaspace;
    uint32_t         priv_channel;
    uint32_t         priv_compute;
    uint32_t         priv_3d;
    uint32_t         priv_dma;

    /* GR Context Buffer descriptors */
    GrCtxBufDesc     gr_bufs[12];
    uint32_t         num_gr_bufs;

    /* Compute Channel (GR0 + BLACKWELL_COMPUTE_B 0xCEC0) */
    NVGPUChannel     gr_chan;
    bool             gr_ready;

    /* Shader local memory in GDDR7 VRAM */
    uint64_t         lmem_vram_pa;
    uint64_t         lmem_gpu_va;
    uint64_t         lmem_per_tpc;

    /* 64-slot async QMD v5.00 + cbuf0 + hardware timestamp ring (uncached sysmem) */
    NVGPUDMABuffer   dma_launch;
    uint64_t         launch_gpu_va;
    uint8_t         *launch_cpu;
    uint32_t         slot_ticket[NVGPU_QMD_SLOTS];

    /* Double-buffered DART sysmem staging buffer for H2D/D2H copies */
    NVGPUDMABuffer   dma_staging;
    uint64_t         staging_gpu_va;

    /* Zero-copy PinUserDMA registry (freed safely in Phase 3 after GSP halt/FLR) */
    struct {
        NVGPUDMABuffer dma;
        uint64_t       user_gpu_va;   /* base_gpu_va + sub_off returned to caller */
        uint64_t       base_gpu_va;   /* page-aligned GPU VA mapped in MMU v3 */
        uint64_t       mapped_size;
        bool           active;
    } *pinned;
    uint32_t         pinned_cap;

    /* Persistent PMUMON clock sample cursor */
    uint32_t         pmumon_tail;
    uint32_t         pmumon_seq;

    /* RUSD (RM_USER_SHARED_DATA 0x00DE) live PMU power/util/fan shared page */
    NVGPUDMABuffer   dma_rusd;
    bool             rusd_active;

    /* Blackwell Hardware Video & Media Engine Channels (lazy-initialized via nvgpu_video_init) */
    NVGPUChannel     nvdec_chan;
    NVGPUChannel     nvenc_chan;
    NVGPUChannel     nvjpg_chan;
    NVGPUChannel     ofa_chan;
    uint32_t         nvdec_cls_eng_id;
    uint32_t         nvenc_cls_eng_id;
    uint32_t         nvjpg_cls_eng_id;
    uint32_t         ofa_cls_eng_id;
    bool             nvdec_ready;
    bool             nvenc_ready;
    bool             nvjpg_ready;
    bool             ofa_ready;
    bool             video_inited;
    NVGPUVideoCaps   video_caps;
    bool             media_faulted;

    /* Queried GPU geometry */
    NVGPUDeviceProps props;

    /* Optional Vulkan KMD runtime state (nvgpu_vk.c) */
    NVGPUVkState    *vk_state;
};

/* =========================================================================
 * Utilities
 * ========================================================================= */
static inline uint64_t align_up(uint64_t v, uint64_t a) {
    if (a <= 1ULL) return v;
    return (v + a - 1ULL) & ~(a - 1ULL);
}

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint64_t now_ms(void) {
    return now_ns() / 1000000ULL;
}

static inline uint32_t pb_hdr_incr(uint32_t subch, uint32_t method_bytes, uint32_t count) {
    return (1U << 29) | ((count & 0x1FFFU) << 16) | ((subch & 7U) << 13) | ((method_bytes >> 2) & 0xFFFU);
}

static inline void qmd_set_bits(uint32_t *qmd, uint32_t hi, uint32_t lo, uint64_t val) {
    uint32_t width = hi - lo + 1U;
    uint64_t mask = (width >= 64U) ? ~0ULL : ((1ULL << width) - 1ULL);
    val &= mask;
    uint32_t dw_lo = lo / 32U;
    uint32_t bit_lo = lo % 32U;
    uint32_t dw_hi = hi / 32U;
    if (dw_lo == dw_hi) {
        uint32_t m32 = (uint32_t)mask << bit_lo;
        qmd[dw_lo] = (qmd[dw_lo] & ~m32) | ((uint32_t)val << bit_lo);
    } else {
        uint32_t lo_bits = 32U - bit_lo;
        uint32_t m_lo = ((1U << lo_bits) - 1U) << bit_lo;
        qmd[dw_lo] = (qmd[dw_lo] & ~m_lo) | ((uint32_t)(val & ((1ULL << lo_bits) - 1ULL)) << bit_lo);
        uint32_t hi_bits = width - lo_bits;
        uint32_t m_hi = (hi_bits >= 32U) ? 0xFFFFFFFFU : ((1U << hi_bits) - 1U);
        qmd[dw_hi] = (qmd[dw_hi] & ~m_hi) | (uint32_t)(val >> lo_bits);
    }
}

static inline uint32_t *slot_qmd_cpu(NVGPUContext *ctx, uint32_t slot) {
    return (uint32_t *)(ctx->launch_cpu + NVGPU_QMD_BASE_OFF + (size_t)slot * NVGPU_QMD_STRIDE);
}
static inline uint64_t slot_qmd_va(NVGPUContext *ctx, uint32_t slot) {
    return ctx->launch_gpu_va + NVGPU_QMD_BASE_OFF + (uint64_t)slot * NVGPU_QMD_STRIDE;
}
static inline uint8_t *slot_cbuf0_cpu(NVGPUContext *ctx, uint32_t slot) {
    return ctx->launch_cpu + NVGPU_CBUF0_BASE_OFF + (size_t)slot * NVGPU_CBUF0_STRIDE;
}
static inline uint64_t slot_cbuf0_va(NVGPUContext *ctx, uint32_t slot) {
    return ctx->launch_gpu_va + NVGPU_CBUF0_BASE_OFF + (uint64_t)slot * NVGPU_CBUF0_STRIDE;
}
static inline volatile NVGPULaunchTsPair *slot_ts_cpu(NVGPUContext *ctx, uint32_t slot) {
    return (volatile NVGPULaunchTsPair *)(ctx->launch_cpu + NVGPU_TS_BASE_OFF + (size_t)slot * NVGPU_TS_STRIDE);
}
static inline uint64_t slot_ts_start_va(NVGPUContext *ctx, uint32_t slot) {
    return ctx->launch_gpu_va + NVGPU_TS_BASE_OFF + (uint64_t)slot * NVGPU_TS_STRIDE;
}
static inline uint64_t slot_ts_end_va(NVGPUContext *ctx, uint32_t slot) {
    return ctx->launch_gpu_va + NVGPU_TS_BASE_OFF + (uint64_t)slot * NVGPU_TS_STRIDE + 16ULL;
}

/* =========================================================================
 * Golden GR Context & PROMOTE_CTX
 * ========================================================================= */
static int promote_ctx_subset(NVGPURm *rm, uint32_t h_client, uint32_t h_subdev,
                              uint32_t h_obj, GrCtxBufDesc *bufs, uint32_t count,
                              int override_phys, int override_virt, bool alloc_fresh) {
    CtrlGpuPromoteCtxParams prom;
    memset(&prom, 0, sizeof(prom));
    prom.engineType  = NV2080_ENGINE_TYPE_GRAPHICS;
    prom.hChanClient = h_client;
    prom.hObject     = h_obj;
    prom.entryCount  = count;

    for (uint32_t i = 0; i < count; i++) {
        GrCtxBufDesc *b = &bufs[i];
        bool use_p = (override_phys >= 0) ? (override_phys != 0) : b->phys;
        bool use_v = (override_virt >= 0) ? (override_virt != 0) : b->virt;

        if (alloc_fresh && b->vram_pa == 0) {
            uint64_t align = (b->buf_id == 5U) ? (2ULL << 20) : 65536ULL;
            if (nvgpu_vram_alloc(rm, b->size, align, &b->vram_pa, &b->gpu_va) != 0) {
                return -1;
            }
            nvgpu_vram_zero(rm, b->vram_pa, b->size);
        }

        CtrlGpuPromoteCtxEntry *e = &prom.promoteEntry[i];
        e->bufferId    = b->buf_id;
        e->gpuVirtAddr = use_v ? b->gpu_va : 0ULL;
        e->gpuPhysAddr = use_p ? b->vram_pa : 0ULL;
        e->size        = use_p ? b->size : 0ULL;
        e->physAttr    = use_p ? 0x4U : 0U; /* NV_MEMORY_VIDMEM */
        e->bInitialize = use_p ? 1U : 0U;
        e->bNonmapped  = (use_p && !use_v) ? 1U : 0U;
    }

    uint32_t st = 0;
    if (nvgpu_rm_ctrl_for(rm, h_client, h_subdev, CTRL_CMD_GPU_PROMOTE_CTX,
                          &prom, sizeof(prom), &st) != 0) {
        fprintf(stderr, "[compute] NV2080_CTRL_CMD_GPU_PROMOTE_CTX failed: status=0x%x (entries=%u)\n",
                st, count);
        return -1;
    }
    return 0;
}

static int init_golden_gr_context(NVGPUContext *ctx) {
    NVGPURm *rm = &ctx->rm;
    uint32_t st = 0;

    CtrlStaticKgrGetCtxBufsParams *bi = (CtrlStaticKgrGetCtxBufsParams *)calloc(1, sizeof(*bi));
    if (!bi) return -1;
    if (nvgpu_rm_ctrl(rm, rm->h_subdevice, CTRL_CMD_INTERNAL_STATIC_KGR_GET_CTX_BUFS,
                      bi, sizeof(*bi), &st) != 0) {
        fprintf(stderr, "[compute] KGR_GET_CONTEXT_BUFFERS_INFO failed: status=0x%x\n", st);
        free(bi);
        return -1;
    }

    const CtrlStaticGrCtxBufsInfo *eng = &bi->engineContextBuffersInfo[0];
    uint64_t gr_align = eng->engine[GR_ENG_ID_GRAPHICS].alignment ? eng->engine[GR_ENG_ID_GRAPHICS].alignment : 65536ULL;
    uint64_t gr_size  = align_up((uint64_t)eng->engine[GR_ENG_ID_GRAPHICS].size + 0x40000ULL, gr_align);
    uint64_t pa_align = eng->engine[GR_ENG_ID_GRAPHICS_PATCH].alignment ? eng->engine[GR_ENG_ID_GRAPHICS_PATCH].alignment : 4096ULL;
    uint64_t pa_size  = align_up((uint64_t)eng->engine[GR_ENG_ID_GRAPHICS_PATCH].size, pa_align);
    if (pa_size == 0) pa_size = 65536ULL;

    uint32_t n = 0;
    ctx->gr_bufs[n++] = (GrCtxBufDesc){ .buf_id = 0,  .size = gr_size, .phys = true,  .virt = true,  .local = false };
    ctx->gr_bufs[n++] = (GrCtxBufDesc){ .buf_id = 1,  .size = pa_size, .phys = true,  .virt = true,  .local = true  };
    ctx->gr_bufs[n++] = (GrCtxBufDesc){ .buf_id = 2,  .size = pa_size, .phys = true,  .virt = true,  .local = false };
    for (uint16_t id = 3; id <= 6; id++) {
        uint64_t al = (id == 5) ? (2ULL << 20) : (eng->engine[id + 14].alignment ? eng->engine[id + 14].alignment : 4096ULL);
        uint64_t sz = align_up(eng->engine[id + 14].size ? eng->engine[id + 14].size : 65536ULL, al);
        ctx->gr_bufs[n++] = (GrCtxBufDesc){ .buf_id = id, .size = sz, .phys = false, .virt = true, .local = false };
    }
    {
        uint64_t al9  = eng->engine[9 + 14].alignment ? eng->engine[9 + 14].alignment : 4096ULL;
        uint64_t sz9  = align_up(eng->engine[9 + 14].size ? eng->engine[9 + 14].size : 65536ULL, al9);
        uint64_t al10 = eng->engine[10 + 14].alignment ? eng->engine[10 + 14].alignment : 4096ULL;
        uint64_t sz10 = align_up(eng->engine[10 + 14].size ? eng->engine[10 + 14].size : 65536ULL, al10);
        ctx->gr_bufs[n++] = (GrCtxBufDesc){ .buf_id = 9,  .size = sz9,  .phys = true, .virt = true,  .local = false };
        ctx->gr_bufs[n++] = (GrCtxBufDesc){ .buf_id = 10, .size = sz10, .phys = true, .virt = false, .local = false };
        ctx->gr_bufs[n++] = (GrCtxBufDesc){ .buf_id = 11, .size = sz10, .phys = true, .virt = true,  .local = false };
    }
    ctx->num_gr_bufs = n;
    free(bi);

    ctx->priv_client = 0xC1E00004U;
    Nv0000AllocParamsLocal root_p;
    memset(&root_p, 0, sizeof(root_p));
    root_p.hClient = ctx->priv_client;
    root_p.processID = (uint32_t)getpid();
    snprintf(root_p.processName, sizeof(root_p.processName), "nvgpu-golden");
    if (nvgpu_rm_alloc_for(rm, ctx->priv_client, 0, ctx->priv_client, 0x00000000U,
                           &root_p, sizeof(root_p), &st) != 0) {
        if (nvgpu_rm_alloc_for(rm, ctx->priv_client, ctx->priv_client, ctx->priv_client, NV01_ROOT_CLIENT,
                               &root_p, sizeof(root_p), &st) != 0) {
            fprintf(stderr, "[compute] golden root client alloc failed: status=0x%x\n", st);
            return -1;
        }
    }

    ctx->priv_device = nvgpu_rm_next_handle(rm);
    Nv0080AllocParamsLocal dev_p;
    memset(&dev_p, 0, sizeof(dev_p));
    dev_p.deviceId = 0;
    dev_p.hClientShare = ctx->priv_client;
    if (nvgpu_rm_alloc_for(rm, ctx->priv_client, ctx->priv_client, ctx->priv_device, NV01_DEVICE_0,
                           &dev_p, sizeof(dev_p), &st) != 0) {
        return -1;
    }

    ctx->priv_subdevice = nvgpu_rm_next_handle(rm);
    Nv2080AllocParamsLocal sub_p = { .subDeviceId = 0 };
    if (nvgpu_rm_alloc_for(rm, ctx->priv_client, ctx->priv_device, ctx->priv_subdevice, NV20_SUBDEVICE_0,
                           &sub_p, sizeof(sub_p), &st) != 0) {
        return -1;
    }

    ctx->priv_vaspace = nvgpu_rm_next_handle(rm);
    NvVaspaceAllocParamsLocal vas_p;
    memset(&vas_p, 0, sizeof(vas_p));
    if (nvgpu_rm_alloc_for(rm, ctx->priv_client, ctx->priv_device, ctx->priv_vaspace, FERMI_VASPACE_A,
                           &vas_p, sizeof(vas_p), &st) != 0) {
        return -1;
    }

    uint64_t res_sz = 512ULL << 20;
    uint64_t res_va = nvgpu_mmu_alloc_va(rm, res_sz, res_sz);
    uint64_t pde_pas[4] = { 0 };
    if (nvgpu_mmu_get_pdes(rm, res_va, pde_pas) != 0) return -1;

    CtrlVaspaceCopyServerReservedPdesParams pdes_p;
    memset(&pdes_p, 0, sizeof(pdes_p));
    pdes_p.pageSize        = res_sz;
    pdes_p.virtAddrLo      = res_va;
    pdes_p.virtAddrHi      = res_va + res_sz - 1ULL;
    pdes_p.numLevelsToCopy = 4U;
    const uint8_t shifts[4] = { 56, 47, 38, 29 };
    for (int i = 0; i < 4; i++) {
        pdes_p.levels[i].physAddress = pde_pas[i];
        pdes_p.levels[i].size        = (i == 0) ? 16ULL : 4096ULL;
        pdes_p.levels[i].aperture    = 1U;
        pdes_p.levels[i].pageShift   = shifts[i];
    }
    if (nvgpu_rm_ctrl_for(rm, ctx->priv_client, ctx->priv_vaspace,
                          CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
                          &pdes_p, sizeof(pdes_p), &st) != 0) {
        pdes_p.numLevelsToCopy = 3U;
        if (nvgpu_rm_ctrl_for(rm, ctx->priv_client, ctx->priv_vaspace,
                              CTRL_CMD_VASPACE_COPY_SERVER_RESERVED_PDES,
                              &pdes_p, sizeof(pdes_p), &st) != 0) {
            return -1;
        }
    }

    uint64_t gp_pa = 0, gp_va = 0, userd_pa = 0, userd_va = 0, inst_pa = 0, inst_va = 0, mb_pa = 0, mb_va = 0;
    uint32_t mb_sz = rm->ce_mthdbuf_size ? rm->ce_mthdbuf_size : 0x10000U;
    if (nvgpu_vram_alloc(rm, 4096ULL, 4096ULL, &gp_pa, &gp_va) != 0) return -1;
    if (nvgpu_vram_alloc(rm, 4096ULL, 4096ULL, &userd_pa, &userd_va) != 0) return -1;
    if (nvgpu_vram_alloc(rm, 4096ULL, 4096ULL, &inst_pa, &inst_va) != 0) return -1;
    if (nvgpu_vram_alloc(rm, mb_sz,   4096ULL, &mb_pa, &mb_va) != 0) return -1;
    nvgpu_vram_zero(rm, gp_pa, 4096ULL);
    nvgpu_vram_zero(rm, userd_pa, 4096ULL);
    nvgpu_vram_zero(rm, inst_pa, 4096ULL);
    nvgpu_vram_zero(rm, mb_pa, mb_sz);

    ctx->priv_channel = nvgpu_rm_next_handle(rm);
    NvChannelAllocParamsLocal gg;
    memset(&gg, 0, sizeof(gg));
    gg.gpFifoOffset  = gp_va;
    gg.gpFifoEntries = 32U;
    gg.engineType    = NV2080_ENGINE_TYPE_GRAPHICS;
    gg.cid           = 0U;
    gg.hVASpace      = ctx->priv_vaspace;
    gg.flags         = (1U << 21);
    gg.internalFlags = (1U << 2) | (1U << 4);
    gg.ProcessID     = (uint32_t)getpid();
    gg.userdMem      = (NvMemDescLocal){ .base = userd_pa, .size = 512ULL,  .addressSpace = 2U, .cacheAttrib = 0U };
    gg.ramfcMem      = (NvMemDescLocal){ .base = inst_pa,  .size = 512ULL,  .addressSpace = 2U, .cacheAttrib = 0U };
    gg.instanceMem   = (NvMemDescLocal){ .base = inst_pa,  .size = 4096ULL, .addressSpace = 2U, .cacheAttrib = 0U };
    gg.mthdbufMem    = (NvMemDescLocal){ .base = mb_pa,    .size = mb_sz,   .addressSpace = 2U, .cacheAttrib = 0U };

    if (nvgpu_rm_alloc_for(rm, ctx->priv_client, ctx->priv_device, ctx->priv_channel,
                           BLACKWELL_CHANNEL_GPFIFO_B, &gg, sizeof(gg), &st) != 0) {
        fprintf(stderr, "[compute] golden GR0 channel alloc failed: status=0x%x\n", st);
        return -1;
    }

    GrCtxBufDesc global_bufs[12];
    uint32_t ng = 0;
    for (uint32_t i = 0; i < ctx->num_gr_bufs; i++) {
        if (!ctx->gr_bufs[i].local) {
            global_bufs[ng++] = ctx->gr_bufs[i];
        }
    }
    if (promote_ctx_subset(rm, ctx->priv_client, ctx->priv_subdevice, ctx->priv_channel,
                           global_bufs, ng, -1, -1, true) != 0) {
        return -1;
    }
    for (uint32_t g = 0; g < ng; g++) {
        for (uint32_t i = 0; i < ctx->num_gr_bufs; i++) {
            if (ctx->gr_bufs[i].buf_id == global_bufs[g].buf_id) {
                ctx->gr_bufs[i].vram_pa = global_bufs[g].vram_pa;
                ctx->gr_bufs[i].gpu_va  = global_bufs[g].gpu_va;
            }
        }
    }

    ctx->priv_compute = nvgpu_rm_next_handle(rm);
    if (nvgpu_rm_alloc_for(rm, ctx->priv_client, ctx->priv_channel, ctx->priv_compute,
                           BLACKWELL_COMPUTE_B, NULL, 0, &st) != 0) {
        fprintf(stderr, "[compute] golden BLACKWELL_COMPUTE_B alloc failed: status=0x%x\n", st);
        return -1;
    }
    ctx->priv_3d = nvgpu_rm_next_handle(rm);
    if (nvgpu_rm_alloc_for(rm, ctx->priv_client, ctx->priv_channel, ctx->priv_3d,
                           BLACKWELL_B, NULL, 0, &st) != 0) {
        /* Non-fatal if golden channel already covers GR state via COMPUTE_B */
        ctx->priv_3d = 0;
    }
    ctx->priv_dma = nvgpu_rm_next_handle(rm);
    if (nvgpu_rm_alloc_for(rm, ctx->priv_client, ctx->priv_channel, ctx->priv_dma,
                           BLACKWELL_DMA_COPY_B, NULL, 0, &st) != 0) {
        ctx->priv_dma = 0;
    }

    printf("[compute] Golden GR context initialized (gr=0x%llx, patch=0x%llx)\n",
           (unsigned long long)gr_size, (unsigned long long)pa_size);
    return 0;
}

static int gr_channel_promote_hook(NVGPURm *rm, NVGPUChannel *ch, void *user_ctx) {
    NVGPUContext *ctx = (NVGPUContext *)user_ctx;
    GrCtxBufDesc ch_bufs[3];
    uint32_t nc = 0;
    for (uint32_t i = 0; i < ctx->num_gr_bufs && nc < 3; i++) {
        if (ctx->gr_bufs[i].buf_id <= 2U) {
            ch_bufs[nc] = ctx->gr_bufs[i];
            ch_bufs[nc].vram_pa = 0;
            ch_bufs[nc].gpu_va  = 0;
            nc++;
        }
    }

    if (promote_ctx_subset(rm, rm->h_client, rm->h_subdevice, ch->h_channel,
                           ch_bufs, nc, 1, 0, true) != 0) {
        fprintf(stderr, "[compute] Step 1 PROMOTE_CTX (phys) failed!\n");
        return -1;
    }

    GrCtxBufDesc virt_bufs[12];
    uint32_t nv = 0;
    for (uint32_t i = 0; i < nc; i++) {
        if (ch_bufs[i].buf_id != 0U) virt_bufs[nv++] = ch_bufs[i];
    }
    for (uint32_t i = 0; i < ctx->num_gr_bufs; i++) {
        if (ctx->gr_bufs[i].buf_id >= 3U && ctx->gr_bufs[i].virt && ctx->gr_bufs[i].gpu_va != 0) {
            virt_bufs[nv++] = ctx->gr_bufs[i];
        }
    }
    if (promote_ctx_subset(rm, rm->h_client, rm->h_subdevice, ch->h_channel,
                           virt_bufs, nv, 0, 1, false) != 0) {
        return -1;
    }
    if (promote_ctx_subset(rm, rm->h_client, rm->h_subdevice, ch->h_channel,
                           &ch_bufs[0], 1, 0, 1, false) != 0) {
        return -1;
    }
    return 0;
}

/* =========================================================================
 * Query Static GR Info & Enable Max Boost Clocks
 * ========================================================================= */
static void query_gr_props_and_boost(NVGPUContext *ctx) {
    NVGPURm *rm = &ctx->rm;
    uint32_t st = 0;

    ctx->props.vendor_id        = ctx->client.info.vendor_id;
    ctx->props.device_id        = ctx->client.info.device_id;
    ctx->props.vram_size_bytes  = ctx->gsp.static_info.fb_length;
    ctx->props.sm_version       = 0x0A04U;
    ctx->props.num_gpcs         = 4;
    ctx->props.num_tpc_per_gpc  = 6;
    ctx->props.num_sm_per_tpc   = 2;
    ctx->props.max_warps_per_sm = 48;

    uint32_t gpu_cores = 0;
    CtrlStaticKgrGetInfoParams *gi = (CtrlStaticKgrGetInfoParams *)calloc(1, sizeof(*gi));
    if (gi) {
        if (nvgpu_rm_ctrl(rm, rm->h_subdevice, CTRL_CMD_INTERNAL_STATIC_KGR_GET_INFO,
                          gi, sizeof(*gi), &st) == 0) {
            const CtrlStaticGrInfo *info = &gi->engineInfo[0];
            for (uint32_t i = 0; i < 63; i++) {
                uint32_t idx = info->infoList[i].index;
                uint32_t val = info->infoList[i].data;
                if (idx == GR_INFO_SM_VERSION && val)       ctx->props.sm_version       = val;
                if (idx == GR_INFO_MAX_WARPS_PER_SM && val) ctx->props.max_warps_per_sm = val;
                if (idx == GR_INFO_NUM_GPCS && val)         ctx->props.num_gpcs         = val;
                if (idx == GR_INFO_NUM_TPC_PER_GPC && val)  ctx->props.num_tpc_per_gpc  = val;
                if (idx == GR_INFO_NUM_SM_PER_TPC && val)   ctx->props.num_sm_per_tpc   = val;
                if (idx == GR_INFO_GPU_CORE_COUNT && val)   gpu_cores                   = val;
            }
        }
        free(gi);
    }
    ctx->props.total_sms = gpu_cores ? (gpu_cores / 128U)
                                     : (ctx->props.num_gpcs * ctx->props.num_tpc_per_gpc * ctx->props.num_sm_per_tpc);

    CtrlPerfBoostParams boost = {
        .flags    = (1U << 4) | (1U << 6) | 2U,
        .duration = 0xFFFFFFFFU
    };
    if (nvgpu_rm_ctrl(rm, rm->h_subdevice, CTRL_CMD_PERF_BOOST, &boost, sizeof(boost), &st) == 0) {
        printf("[compute] PERF_BOOST enabled (max P-state)\n");
    }

    printf("[compute] GPU Geometry: sm_version=0x%04x, %u SMs, %u warps/SM, %.2f GB GDDR7\n",
           ctx->props.sm_version, ctx->props.total_sms, ctx->props.max_warps_per_sm,
           (double)ctx->props.vram_size_bytes / (1024.0 * 1024.0 * 1024.0));
}

/* =========================================================================
 * Compute Channel Initialization Pushbuffer (0xCEC0)
 * ========================================================================= */
static int init_compute_subchannel(NVGPUContext *ctx) {
    uint32_t total_tpcs = ctx->props.num_gpcs * ctx->props.num_tpc_per_gpc;
    if (total_tpcs == 0) total_tpcs = 24;
    ctx->lmem_per_tpc = 256ULL * 1024ULL;
    uint64_t lmem_total = align_up(ctx->lmem_per_tpc * (uint64_t)total_tpcs, 65536ULL);
    if (nvgpu_vram_alloc(&ctx->rm, lmem_total, 65536ULL, &ctx->lmem_vram_pa, &ctx->lmem_gpu_va) != 0) {
        return -1;
    }

    uint32_t seq = ++ctx->gr_chan.sem_seq;
    uint32_t pb[32];
    uint32_t n = 0;

    pb[n++] = pb_hdr_incr(1, COMP_SET_OBJECT, 1);
    pb[n++] = BLACKWELL_COMPUTE_B;

    pb[n++] = pb_hdr_incr(1, COMP_SET_SHADER_LOCAL_MEMORY_WINDOW_A, 2);
    pb[n++] = (uint32_t)(NVGPU_LOCAL_MEM_WINDOW >> 32);
    pb[n++] = (uint32_t)(NVGPU_LOCAL_MEM_WINDOW & 0xFFFFFFFFULL);

    pb[n++] = pb_hdr_incr(1, COMP_SET_SHADER_SHARED_MEMORY_WINDOW_A, 2);
    pb[n++] = (uint32_t)(NVGPU_SHARED_MEM_WINDOW >> 32);
    pb[n++] = (uint32_t)(NVGPU_SHARED_MEM_WINDOW & 0xFFFFFFFFULL);

    pb[n++] = pb_hdr_incr(1, COMP_SET_SHADER_LOCAL_MEMORY_A, 2);
    pb[n++] = (uint32_t)(ctx->lmem_gpu_va >> 32);
    pb[n++] = (uint32_t)(ctx->lmem_gpu_va & 0xFFFFFFFFULL);

    pb[n++] = pb_hdr_incr(1, COMP_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A, 3);
    pb[n++] = (uint32_t)(ctx->lmem_per_tpc >> 32);
    pb[n++] = (uint32_t)(ctx->lmem_per_tpc & 0xFFFFFFFFULL);
    pb[n++] = 0xFFU;

    pb[n++] = pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
    pb[n++] = (uint32_t)(ctx->gr_chan.sem_gpu_va & 0xFFFFFFFFULL);
    pb[n++] = (uint32_t)(ctx->gr_chan.sem_gpu_va >> 32);
    pb[n++] = seq;
    pb[n++] = 0U;
    pb[n++] = 1U | (1U << 20);

    if (nvgpu_channel_submit(&ctx->rm, &ctx->gr_chan, pb, n) != 0) return -1;
    if (nvgpu_channel_wait_sem(&ctx->gr_chan, seq, 5000) != 0) {
        fprintf(stderr, "[compute] GR0 compute subchannel init semaphore timed out!\n");
        nvgpu_gsp_drain_events(&ctx->gsp);
        return -1;
    }
    printf("[compute] BLACKWELL_COMPUTE_B (0xCEC0) online on GR0 (64-slot async QMD ring + PTIMER)\n");
    return 0;
}

/* =========================================================================
 * QMD v5.00 Packet Builder Helper
 * ========================================================================= */
static void build_qmd_v5(NVGPUContext *ctx, uint32_t *q, const NVGPUKernel *k,
                         uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                         uint32_t block_x, uint32_t block_y, uint32_t block_z,
                         uint64_t cbuf0_va, uint32_t cbuf0_aligned,
                         uint64_t next_qmd_va,
                         bool emit_rel0_ts, uint64_t rel0_va, uint32_t rel0_seq,
                         bool emit_rel1_seq, uint64_t rel1_va, uint32_t rel1_seq) {
    uint32_t smem = (uint32_t)align_up(k->smem_size, 128U);
    /* Configure SM shared-memory carveout high enough for multi-CTA occupancy:
     *   0 B       -> 32 KB SMEM (max L1 cache)
     *   1..32 KB  -> 64 KB SMEM (fits 2 x 32 KB CTAs/SM!)
     *   > 32 KB   -> 100 KB SMEM (max Blackwell SM carveout) */
    uint32_t smem_conf_kb = 32U;
    if (smem > 32U * 1024U)      smem_conf_kb = 100U;
    else if (smem > 16U * 1024U) smem_conf_kb = 100U;
    else if (smem > 0U)          smem_conf_kb = 64U;
    uint32_t smem_cfg = (smem_conf_kb * 1024U) / 4096U + 1U;

    uint32_t sm = ctx->props.sm_version;
    uint32_t sass_ver = ((sm & 0xF00U) >> 4) | (sm & 0xFU);
    uint32_t prefetch_sz = (k->code_size + 255U) >> 8;
    if (prefetch_sz == 0) prefetch_sz = 1U;
    if (prefetch_sz > 0x1FFU) prefetch_sz = 0x1FFU;

    memset(q, 0, 384U);

    qmd_set_bits(q, 149, 144, 0x3FU);            /* QMD_GROUP_ID */
    qmd_set_bits(q, 153, 151, 2U);               /* QMD_TYPE = GRID_CTA */

    /* Release 0: 16-byte FOUR_WORDS semaphore + 64-bit GPU PTIMER timestamp */
    if (emit_rel0_ts) {
        qmd_set_bits(q, 288, 288, 1U);           /* RELEASE0_ENABLE = TRUE */
        qmd_set_bits(q, 290, 289, 0U);           /* SEMAPHORE_FOUR_WORDS (16 B w/ timestamp!) */
        qmd_set_bits(q, 291, 291, 1U);           /* FE_SYSMEMBAR */
        qmd_set_bits(q, 511, 480, rel0_va & 0xFFFFFFFFULL);
        qmd_set_bits(q, 536, 512, (rel0_va >> 32) & 0x1FFFFFFULL);
        qmd_set_bits(q, 575, 544, rel0_seq);
        qmd_set_bits(q, 607, 576, 0U);
    }

    /* Release 1: 4-byte global monotonic sequence counter for nvgpu_sync() */
    if (emit_rel1_seq) {
        qmd_set_bits(q, 304, 304, 1U);           /* RELEASE1_ENABLE = TRUE */
        qmd_set_bits(q, 306, 305, 1U);           /* SEMAPHORE_ONE_WORD */
        qmd_set_bits(q, 307, 307, 1U);           /* FE_SYSMEMBAR */
        qmd_set_bits(q, 799, 768, rel1_va & 0xFFFFFFFFULL);
        qmd_set_bits(q, 824, 800, (rel1_va >> 32) & 0x1FFFFFFULL);
        qmd_set_bits(q, 863, 832, rel1_seq);
        qmd_set_bits(q, 895, 864, 0U);
    }

    /* Optional hardware QMD-to-QMD chaining */
    if (next_qmd_va != 0ULL) {
        qmd_set_bits(q, 336, 336, 1U);           /* DEPENDENT_QMD0_ENABLE */
        qmd_set_bits(q, 339, 337, 1U);           /* ACTION = QMD_SCHEDULE */
        qmd_set_bits(q, 340, 340, 1U);           /* PREFETCH = TRUE */
        qmd_set_bits(q, 415, 384, (uint32_t)(next_qmd_va >> 8));
    }

    qmd_set_bits(q, 455, 448, sass_ver);
    qmd_set_bits(q, 456, 456, 1U);
    qmd_set_bits(q, 457, 457, 1U);
    qmd_set_bits(q, 471, 468, 5U);               /* QMD_MAJOR_VERSION = 5 */
    qmd_set_bits(q, 472, 472, 1U);
    qmd_set_bits(q, 473, 473, 1U);
    qmd_set_bits(q, 474, 474, 1U);
    qmd_set_bits(q, 475, 475, 1U);
    qmd_set_bits(q, 476, 476, 1U);
    qmd_set_bits(q, 477, 477, 1U);
    qmd_set_bits(q, 625, 624, 1U);               /* CWD_MEMBAR_TYPE = L1_SYSMEMBAR */

    uint64_t prog_sh4 = k->code_gpu_va >> 4;
    uint64_t prog_sh8 = k->code_gpu_va >> 8;
    qmd_set_bits(q, 1055, 1024, prog_sh4 & 0xFFFFFFFFULL);
    qmd_set_bits(q, 1076, 1056, (prog_sh4 >> 32) & 0x1FFFFFULL);
    qmd_set_bits(q, 1085, 1077, prefetch_sz);
    qmd_set_bits(q, 1919, 1888, prog_sh8 & 0xFFFFFFFFULL);
    qmd_set_bits(q, 1936, 1920, (prog_sh8 >> 32) & 0x1FFFFULL);

    qmd_set_bits(q, 1103, 1088, block_x);
    qmd_set_bits(q, 1119, 1104, block_y);
    qmd_set_bits(q, 1127, 1120, block_z);
    qmd_set_bits(q, 1136, 1128, k->num_gprs);
    qmd_set_bits(q, 1141, 1137, k->num_barriers);
    qmd_set_bits(q, 1162, 1152, smem >> 7);
    qmd_set_bits(q, 1168, 1163, smem_cfg);
    qmd_set_bits(q, 1174, 1169, 0x1AU);
    qmd_set_bits(q, 1180, 1175, smem_cfg);
    qmd_set_bits(q, 1199, 1184, k->slm_size >> 4);

    qmd_set_bits(q, 1279, 1248, grid_x);
    qmd_set_bits(q, 1295, 1280, grid_y);
    qmd_set_bits(q, 1327, 1312, grid_z);

    uint64_t cb0_sh6 = cbuf0_va >> 6;
    qmd_set_bits(q, 1375, 1344, cb0_sh6 & 0xFFFFFFFFULL);
    qmd_set_bits(q, 1394, 1376, (cb0_sh6 >> 32) & 0x7FFFFULL);
    qmd_set_bits(q, 1407, 1395, cbuf0_aligned >> 4);
    qmd_set_bits(q, 1856, 1856, 1U);
    qmd_set_bits(q, 1859, 1859, 1U);
}

/* =========================================================================
 * Public API Implementation
 * ========================================================================= */
void nvgpu_try_auto_rebar(NVGPUClient *c) {
    if (!c || !c->conn || c->info.num_bars <= 1) return;
    const char *env = getenv("NVGPU_REBAR_MB");
    uint64_t cur_mb = c->info.bars[1].length >> 20;

    if (env && env[0] != '\0' && strcmp(env, "auto") != 0) {
        char *end = NULL;
        unsigned long long req = strtoull(env, &end, 0);
        if (end == env || req == 0) return;
        if (cur_mb == (uint64_t)req) return;
        int rc = nvgpu_resize_bar1(c, (uint64_t)req);
        if (rc == 0) {
            fprintf(stderr, "[nvgpu-rebar] BAR1 resized %llu MB -> %llu MB (NVGPU_REBAR_MB=%s)\n",
                    (unsigned long long)cur_mb, (unsigned long long)(c->info.bars[1].length >> 20), env);
        } else if (rc != kIOReturnUnsupported && rc != kIOReturnBadArgument && rc != kIOReturnBusy) {
            fprintf(stderr, "[nvgpu-rebar] nvgpu_resize_bar1(%llu MB) failed: 0x%x (keeping %llu MB)\n",
                    req, rc, (unsigned long long)cur_mb);
        }
        return;
    }

    static const uint64_t targets[] = { 4096ULL, 2048ULL, 1024ULL, 512ULL };
    for (size_t i = 0; i < sizeof(targets) / sizeof(targets[0]); i++) {
        uint64_t t = targets[i];
        if (cur_mb >= t) return;
        int rc = nvgpu_resize_bar1(c, t);
        if (rc == 0) {
            fprintf(stderr, "[nvgpu-rebar] Auto-resized BAR1 %llu MB -> %llu MB\n",
                    (unsigned long long)cur_mb, (unsigned long long)(c->info.bars[1].length >> 20));
            return;
        }
        /* Pre-reboot kext (selector 16 unsupported) or busy device: stop silently. */
        if (rc == kIOReturnUnsupported || rc == kIOReturnBadArgument || rc == kIOReturnBusy) {
            return;
        }
    }
}

int nvgpu_ctx_create(const char *fw_dir, NVGPUContext **out_ctx) {
    if (!fw_dir || !out_ctx) return -1;
    *out_ctx = NULL;

    NVGPUContext *ctx = (NVGPUContext *)calloc(1, sizeof(NVGPUContext));
    if (!ctx) return -1;

    if (nvgpu_open(&ctx->client, 0) != 0) {
        fprintf(stderr, "[compute] nvgpu_open failed\n");
        free(ctx);
        return -1;
    }
    ctx->client_open = true;
    nvgpu_dart_guard_install(ctx);

    /* Expand hardware PCIe ReBAR BEFORE nvgpu_gsp_boot() so GSP system_info
     * (0x1011 GPU_PHYS_FB_ADDR / 0x1012 GPU_PHYS_INST_ADDR) matches live BARs. */
    nvgpu_try_auto_rebar(&ctx->client);

    if (nvgpu_gsp_boot(&ctx->gsp, &ctx->client, fw_dir) != 0) {
        fprintf(stderr, "[compute] nvgpu_gsp_boot failed\n");
        goto fail;
    }
    ctx->gsp_booted = true;

    if (nvgpu_rm_init(&ctx->rm, &ctx->gsp) != 0) {
        fprintf(stderr, "[compute] nvgpu_rm_init failed\n");
        goto fail;
    }
    ctx->rm_ready = true;

    query_gr_props_and_boost(ctx);

    if (init_golden_gr_context(ctx) != 0) {
        fprintf(stderr, "[compute] init_golden_gr_context failed\n");
        goto fail;
    }

    if (nvgpu_channel_create_ex(&ctx->rm, &ctx->gr_chan,
                                NV2080_ENGINE_TYPE_GRAPHICS, BLACKWELL_COMPUTE_B,
                                1U /* SUBCONTEXT_ASYNC */,
                                NULL, 0,
                                gr_channel_promote_hook, ctx) != 0) {
        fprintf(stderr, "[compute] GR0 compute channel creation failed\n");
        goto fail;
    }
    ctx->gr_ready = true;

    /* Allocate 256 KB uncached sysmem for 64-slot async QMD + cbuf0 + PTIMER ring */
    if (nvgpu_dma_alloc(&ctx->client, NVGPU_LAUNCH_BUF_SIZE, NVGPU_DMA_DIR_INOUT, true, &ctx->dma_launch) != 0 ||
        ctx->dma_launch.info.num_segments != 1) {
        fprintf(stderr, "[compute] failed to allocate launch ring DMA buffer\n");
        goto fail;
    }
    memset(ctx->dma_launch.mapped_ptr, 0, ctx->dma_launch.mapped_size);
    ctx->launch_gpu_va = nvgpu_mmu_alloc_va(&ctx->rm, NVGPU_LAUNCH_BUF_SIZE, 65536ULL);
    if (nvgpu_mmu_map(&ctx->rm, ctx->launch_gpu_va, ctx->dma_launch.info.first_iova,
                      NVGPU_LAUNCH_BUF_SIZE, NVGPU_MMU_APERTURE_SYSMEM_COH, true) != 0) {
        goto fail;
    }
    ctx->launch_cpu = (uint8_t *)ctx->dma_launch.mapped_ptr;

    /* Allocate 16 MB double-buffered (2 x 8 MB) staging buffer for overlapped H2D/D2H */
    if (nvgpu_dma_alloc(&ctx->client, NVGPU_STAGING_SIZE, NVGPU_DMA_DIR_INOUT, true, &ctx->dma_staging) != 0 ||
        ctx->dma_staging.info.num_segments != 1) {
        fprintf(stderr, "[compute] failed to allocate staging DMA buffer\n");
        goto fail;
    }
    ctx->staging_gpu_va = nvgpu_mmu_alloc_va(&ctx->rm, NVGPU_STAGING_SIZE, 2ULL << 20);
    if (nvgpu_mmu_map(&ctx->rm, ctx->staging_gpu_va, ctx->dma_staging.info.first_iova,
                      NVGPU_STAGING_SIZE, NVGPU_MMU_APERTURE_SYSMEM_COH, true) != 0) {
        goto fail;
    }

    if (init_compute_subchannel(ctx) != 0) {
        goto fail;
    }

    /* Bring up second Copy Engine (COPY0 / PCE 0+1 inside GR0's TSG, disjoint from COPY5 / PCE 2+3) */
    nvgpu_rm_init_second_ce(&ctx->rm, &ctx->gr_chan);

    /* Initialize RM_USER_SHARED_DATA (0x00DE) for live PMU power, TDP, engine util, and fan RPM */
    if (nvgpu_dma_alloc(&ctx->client, 16384ULL, NVGPU_DMA_DIR_INOUT, true, &ctx->dma_rusd) == 0 &&
        ctx->dma_rusd.info.num_segments == 1) {
        memset(ctx->dma_rusd.mapped_ptr, 0, ctx->dma_rusd.mapped_size);
        struct {
            uint8_t  bInit;
            uint8_t  pad[7];
            uint64_t physAddr;
        } rusd_init = { 1U, {0}, ctx->dma_rusd.info.first_iova };
        uint32_t rst = 0;
        if (nvgpu_rm_ctrl(&ctx->rm, ctx->rm.h_subdevice, 0x20800AFEU, &rusd_init, sizeof(rusd_init), &rst) == 0) {
            ctx->rusd_active = true;
            struct {
                uint64_t polledDataMask;
                uint32_t pollIntervalMs;
                uint32_t pad;
            } rusd_poll = { 0x5BULL /* CLOCK|PERF|POWER|THERMAL|FAN */, 100U, 0U };
            nvgpu_rm_ctrl(&ctx->rm, ctx->rm.h_subdevice, 0x20800AFFU, &rusd_poll, sizeof(rusd_poll), &rst);
        }
    }

    *out_ctx = ctx;
    return 0;

fail:
    nvgpu_ctx_destroy(ctx);
    return -1;
}

void nvgpu_ctx_destroy(NVGPUContext *ctx) {
    (void)nvgpu_ctx_destroy_checked(ctx);
}

int nvgpu_ctx_destroy_checked(NVGPUContext *ctx) {
    if (!ctx) return 0;
    int shutdown_status = 0;
    if (g_dart_guard_ctx == ctx) {
        g_dart_guard_ctx = NULL;
    }

    bool channels_clean = !ctx->gsp_booted || !nvgpu_vk_device_lost(ctx);
    if (channels_clean && ctx->gr_ready) {
        if (nvgpu_sync(ctx, 2000) != 0) channels_clean = false;
    }
    if (channels_clean && ctx->rm.ce_ready) {
        if (nvgpu_ce_sync(ctx, 2000) != 0) channels_clean = false;
    }
    if (!channels_clean) {
        ctx->gsp.force_flr = true;
    }

    /* PHASE 1 (DART SAFETY): Free RM objects while GSP is running (ZERO DMA unmaps!) */
    nvgpu_vk_teardown_phase1_rm(ctx, channels_clean);
    if (ctx->gsp_booted && nvgpu_vk_device_lost(ctx)) {
        /* No BAR/mailbox access after a reset. Keep the quiesce/FLR path. */
        ctx->gsp.rx_linked = false;
        ctx->gsp.force_flr = true;
        channels_clean = false;
    }
    if (ctx->rm_ready && ctx->gsp_booted && channels_clean) {
        if (ctx->rusd_active) {
            uint32_t rst = 0;
            struct {
                uint64_t polledDataMask;
                uint32_t pollIntervalMs;
                uint32_t pad;
            } rusd_stop = { 0ULL, 100U, 0U };
            nvgpu_rm_ctrl(&ctx->rm, ctx->rm.h_subdevice, 0x20800AFFU, &rusd_stop, sizeof(rusd_stop), &rst);
            struct {
                uint8_t  bInit;
                uint8_t  pad[7];
                uint64_t physAddr;
            } rusd_deinit = { 0U, {0}, 0ULL };
            nvgpu_rm_ctrl(&ctx->rm, ctx->rm.h_subdevice, 0x20800AFEU, &rusd_deinit, sizeof(rusd_deinit), &rst);
            ctx->rusd_active = false;
        }
        if (ctx->rm.ce2_ready) {
            /* ce2_chan shares gr_chan's TSG; free its engine + channel BEFORE destroying gr_chan! */
            uint32_t st2 = 0;
            if (ctx->rm.ce2_chan.h_engine) {
                nvgpu_rm_free(&ctx->rm, ctx->rm.ce2_chan.h_channel, ctx->rm.ce2_chan.h_engine, &st2);
                ctx->rm.ce2_chan.h_engine = 0;
            }
            if (ctx->rm.ce2_chan.h_channel && ctx->gr_chan.h_tsg) {
                nvgpu_rm_free(&ctx->rm, ctx->gr_chan.h_tsg, ctx->rm.ce2_chan.h_channel, &st2);
                ctx->rm.ce2_chan.h_channel = 0;
            }
            ctx->rm.ce2_ready = false;
        }
        if (ctx->gr_ready) {
            nvgpu_channel_destroy(&ctx->rm, &ctx->gr_chan);
            ctx->gr_ready = false;
        }
        if (ctx->nvdec_ready) {
            nvgpu_channel_destroy(&ctx->rm, &ctx->nvdec_chan);
            ctx->nvdec_ready = false;
        }
        if (ctx->nvenc_ready) {
            nvgpu_channel_destroy(&ctx->rm, &ctx->nvenc_chan);
            ctx->nvenc_ready = false;
        }
        if (ctx->nvjpg_ready) {
            nvgpu_channel_destroy(&ctx->rm, &ctx->nvjpg_chan);
            ctx->nvjpg_ready = false;
        }
        if (ctx->ofa_ready) {
            nvgpu_channel_destroy(&ctx->rm, &ctx->ofa_chan);
            ctx->ofa_ready = false;
        }
        uint32_t st = 0;
        if (ctx->priv_client) {
            nvgpu_rm_free_for(&ctx->rm, ctx->priv_client, ctx->priv_client, ctx->priv_client, &st);
            ctx->priv_client = 0;
        }
        nvgpu_rm_free_objects(&ctx->rm);
    }

    /* PHASE 2 (DART SAFETY): Halt GSP / FLR GPU + drain PCIe BEFORE unmapping ANY DART DMA! */
    nvgpu_vk_teardown_phase2_pre_flr(ctx);
    if (ctx->gsp_booted) {
        shutdown_status = nvgpu_gsp_shutdown(&ctx->gsp);
        ctx->gsp_booted = false;
    }

    /* PHASE 3: Safe to unmap all DART DMA buffers (BusMaster is guaranteed 0) */
    if (ctx->client_open && ctx->client.conn) {
        nvgpu_set_bus_control(&ctx->client, /* mem_en */ true, /* bus_master_en */ false);
        nvgpu_vk_teardown_phase3_dma(ctx);
        if (ctx->pinned) {
            for (uint32_t i = 0; i < ctx->pinned_cap; i++) {
                if (ctx->pinned[i].active) {
                    nvgpu_dma_free(&ctx->client, &ctx->pinned[i].dma);
                    ctx->pinned[i].active = false;
                }
            }
            free(ctx->pinned);
            ctx->pinned = NULL;
        }
        if (ctx->dma_rusd.mapped_ptr || ctx->dma_rusd.info.size)
            nvgpu_dma_free(&ctx->client, &ctx->dma_rusd);
        if (ctx->dma_staging.mapped_ptr || ctx->dma_staging.info.size)
            nvgpu_dma_free(&ctx->client, &ctx->dma_staging);
        if (ctx->dma_launch.mapped_ptr || ctx->dma_launch.info.size)
            nvgpu_dma_free(&ctx->client, &ctx->dma_launch);
        nvgpu_channel_free_dma(&ctx->client, &ctx->gr_chan);
        nvgpu_channel_free_dma(&ctx->client, &ctx->nvdec_chan);
        nvgpu_channel_free_dma(&ctx->client, &ctx->nvenc_chan);
        nvgpu_channel_free_dma(&ctx->client, &ctx->nvjpg_chan);
        nvgpu_channel_free_dma(&ctx->client, &ctx->ofa_chan);
        if (ctx->rm_ready) {
            nvgpu_rm_free_dma(&ctx->rm);
            ctx->rm_ready = false;
        }
        nvgpu_close(&ctx->client);
        ctx->client_open = false;
    }

    free(ctx);
    return shutdown_status;
}

int nvgpu_ctx_get_props(NVGPUContext *ctx, NVGPUDeviceProps *out_props) {
    if (!ctx || !out_props) return -1;
    *out_props = ctx->props;
    return 0;
}

int nvgpu_vram_get_stats(NVGPUContext *ctx, NVGPUVramStats *out_stats) {
    if (!ctx || !out_stats) return -1;
    uint64_t fl_bytes = 0;
    for (uint32_t i = 0; i < ctx->rm.vram_free_count; i++) {
        fl_bytes += ctx->rm.vram_free_list[i].size;
    }
    out_stats->total_bytes     = ctx->rm.vram_limit - ctx->rm.vram_base + 1ULL;
    out_stats->used_bytes      = ctx->rm.vram_used_bytes;
    out_stats->free_list_bytes = fl_bytes;
    out_stats->active_allocs   = ctx->rm.vram_active_count;
    out_stats->free_blocks     = ctx->rm.vram_free_count;
    return 0;
}

/* Live GPU telemetry via BAR0 PTIMER + GSP-RM CTRL RPCs (P-state, clocks, temp) */
typedef struct Nv2080PstateParams {
    uint32_t currPstate;
} Nv2080PstateParams;

typedef struct Nv2080ClkPmumonSample {
    uint64_t timestamp;
    uint32_t gpcClkFreqKHz;
    uint32_t dramClkFreqKHz;
    uint32_t nvdClkFreqKHz;
    uint32_t activeGpcClkFreqKHz;
} Nv2080ClkPmumonSample;

typedef struct Nv2080ClkPmumonParams {
    uint32_t tailIndex;
    uint32_t sequenceId;
    uint32_t headIndex;
    uint32_t numSamples;
    uint32_t resetCount;
    uint32_t retrievalMode;
    Nv2080ClkPmumonSample samples[250];
} Nv2080ClkPmumonParams;

typedef struct Nv2080ThermInstr {
    uint32_t result;
    uint32_t executed;
    uint32_t opcode;
    uint32_t operands[8];
} Nv2080ThermInstr;

typedef struct Nv2080ThermExecV2Params {
    uint32_t         clientAPIVersion;
    uint32_t         clientAPIRevision;
    uint32_t         clientInstructionSizeOf;
    uint32_t         executeFlags;
    uint32_t         successfulInstructions;
    uint32_t         instructionListSize;
    Nv2080ThermInstr instructionList[32];
} Nv2080ThermExecV2Params;

static uint64_t read_bar0_ptimer_ns(NVGPUContext *ctx) {
    volatile uint32_t *t_lo = (volatile uint32_t *)(ctx->gsp.bar0 + 0x00009400U);
    volatile uint32_t *t_hi = (volatile uint32_t *)(ctx->gsp.bar0 + 0x00009410U);
    uint32_t hi1, lo, hi2;
    do {
        hi1 = *t_hi;
        lo  = *t_lo;
        hi2 = *t_hi;
    } while (hi1 != hi2);
    return ((uint64_t)hi2 << 32) | (uint64_t)lo;
}

/* Broker listener only, after device health check and before context teardown.
 * No GSP control RPCs or shared PMUMON cursors on this path. */
void nvgpu_ctx_profile_sample(NVGPUContext *ctx, ProfileSample *s) {
    uint64_t before = clock_gettime_nsec_np(CLOCK_MONOTONIC);
    s->gpu_ns = read_bar0_ptimer_ns(ctx);
    s->wall_ns = clock_gettime_nsec_np(CLOCK_REALTIME);
    profile_decode(s, ctx->rusd_active && ctx->dma_rusd.mapped_size >= 2040
                       ? ctx->dma_rusd.mapped_ptr : NULL);
    s->read_ns = clock_gettime_nsec_np(CLOCK_MONOTONIC) - before;
    s->mono_ns = before + s->read_ns / 2;
}

int nvgpu_get_telemetry(NVGPUContext *ctx, NVGPUTelemetry *out_tel) {
    if (!ctx || !out_tel) return -1;
    memset(out_tel, 0, sizeof(*out_tel));
    out_tel->pstate = 0xFFU;
    out_tel->ptimer_ns = read_bar0_ptimer_ns(ctx);

    uint32_t st = 0;

    /* 1. Current P-state (NV2080_CTRL_CMD_PERF_GET_CURRENT_PSTATE = 0x20802068) */
    Nv2080PstateParams ps = { 0 };
    if (nvgpu_rm_ctrl(&ctx->rm, ctx->rm.h_subdevice, 0x20802068U, &ps, sizeof(ps), &st) == 0 &&
        ps.currPstate != 0) {
        out_tel->pstate = (uint32_t)__builtin_ctz(ps.currPstate);
    }

    /* 2. Live SM (GPC) & GDDR7 (DRAM) clocks via PMUMON (0x20801037) */
    Nv2080ClkPmumonParams *clk = (Nv2080ClkPmumonParams *)calloc(1, sizeof(*clk));
    if (clk) {
        clk->tailIndex     = ctx->pmumon_tail;
        clk->sequenceId    = ctx->pmumon_seq;
        clk->retrievalMode = 1U; /* NV2080_CTRL_PMUMON_RETRIEVAL_MODE_LATEST_SAMPLE_ONLY */
        if (nvgpu_rm_ctrl(&ctx->rm, ctx->rm.h_subdevice, 0x20801037U, clk, sizeof(*clk), &st) == 0 &&
            clk->numSamples > 0) {
            const Nv2080ClkPmumonSample *s = &clk->samples[clk->numSamples - 1U];
            if (s->gpcClkFreqKHz != 0xFFFFFFFFU)       out_tel->gpc_clk_mhz = s->gpcClkFreqKHz / 1000U;
            if (s->activeGpcClkFreqKHz != 0xFFFFFFFFU) out_tel->active_gpc_clk_mhz = s->activeGpcClkFreqKHz / 1000U;
            if (s->dramClkFreqKHz != 0xFFFFFFFFU)      out_tel->dram_clk_mhz = s->dramClkFreqKHz / 1000U;
            ctx->pmumon_tail = clk->tailIndex;
            ctx->pmumon_seq  = clk->sequenceId;
        }
        free(clk);
    }

    /* 3. Live GPU core die temperature via THERMAL_SYSTEM_EXECUTE_V2 (0x20800513) */
    Nv2080ThermExecV2Params *th = (Nv2080ThermExecV2Params *)calloc(1, sizeof(*th));
    if (th) {
        th->clientAPIVersion        = 1U;
        th->clientAPIRevision       = 0U;
        th->clientInstructionSizeOf = (uint32_t)sizeof(Nv2080ThermInstr);
        th->executeFlags            = 1U; /* IGNORE_FAIL */
        th->instructionListSize     = 1U;
        th->instructionList[0].opcode      = 0x00001500U; /* GET_STATUS_SENSOR_READING */
        th->instructionList[0].operands[0] = 0U;          /* sensorIndex = 0 (GPU core) */
        if (nvgpu_rm_ctrl(&ctx->rm, ctx->rm.h_subdevice, 0x20800513U, th, sizeof(*th), &st) == 0 &&
            th->instructionList[0].executed && th->instructionList[0].result == 0) {
            int32_t raw = (int32_t)th->instructionList[0].operands[1];
            out_tel->gpu_temp_c = (raw > 256 || raw < -256) ? (raw / 256) : raw;
        }
        free(th);
    }

    /* 4. Live PMU Power, TDP Limit, Engine Utilization, and Fan RPM from RUSD (0x00DE) */
    if (ctx->rusd_active && ctx->dma_rusd.mapped_ptr) {
        const volatile uint8_t *base = (const volatile uint8_t *)ctx->dma_rusd.mapped_ptr;

        /* Lockless timestamp-guarded reader matching NV00DE_SHARED_DATA protocol */
        #define RUSD_READ_BLOCK(off, dst_buf, sz, ok_var) do { \
            (ok_var) = false; \
            for (int _try = 0; _try < 8; _try++) { \
                uint64_t _t0 = *(const volatile uint64_t *)(base + (off)); \
                __sync_synchronize(); \
                if (_t0 == 0ULL || _t0 == 1ULL || _t0 == ~0ULL) break; \
                memcpy((dst_buf), (const void *)(base + (off) + 8U), (sz)); \
                __sync_synchronize(); \
                uint64_t _t1 = *(const volatile uint64_t *)(base + (off)); \
                if (_t0 == _t1) { (ok_var) = true; break; } \
            } \
        } while (0)

        bool ok = false;

        /* perfDevUtil @ offset 1992 (40 B payload: gpu, fb, 4x {busy, period}) */
        uint32_t util_buf[10] = { 0 };
        RUSD_READ_BLOCK(1992U, util_buf, sizeof(util_buf), ok);
        if (ok) {
            out_tel->gpu_util_pct   = util_buf[0];
            out_tel->fb_util_pct    = util_buf[1];
            out_tel->nvenc_util_pct = util_buf[2];
            out_tel->nvdec_util_pct = util_buf[4];
            out_tel->nvjpg_util_pct = util_buf[6];
            out_tel->nvofa_util_pct = util_buf[8];
        }

        /* powerLimitGpu @ offset 2296 (8 B payload: requestedmW, enforcedmW) */
        uint32_t plim_buf[2] = { 0 };
        RUSD_READ_BLOCK(2296U, plim_buf, sizeof(plim_buf), ok);
        if (ok) {
            out_tel->power_limit_mw = plim_buf[1] ? plim_buf[1] : plim_buf[0];
        }

        /* avgPowerUsage @ offset 2472 (12 B payload: avgGpu, avgModule, avgMem mW) */
        uint32_t pavg_buf[3] = { 0 };
        RUSD_READ_BLOCK(2472U, pavg_buf, sizeof(pavg_buf), ok);
        if (ok && pavg_buf[0] != 0) {
            out_tel->power_mw = pavg_buf[0];
        }

        /* instPowerUsage @ offset 2496 (12 B payload: instGpu, instModule, instCpu mW) */
        uint32_t pinst_buf[3] = { 0 };
        RUSD_READ_BLOCK(2496U, pinst_buf, sizeof(pinst_buf), ok);
        if (ok) {
            out_tel->inst_power_mw = pinst_buf[0];
            if (out_tel->power_mw == 0) out_tel->power_mw = pinst_buf[0];
        }

        /* powerPolicyStatus @ offset 2520 (4 B payload: tgpmW) */
        uint32_t ppol_buf[1] = { 0 };
        RUSD_READ_BLOCK(2520U, ppol_buf, sizeof(ppol_buf), ok);
        if (ok && out_tel->power_mw == 0 && ppol_buf[0] != 0) {
            out_tel->power_mw = ppol_buf[0];
        }

        /* fanCoolerStatus @ offset 2584 (64 B payload: rpmCurr[16]) */
        uint32_t fan_buf[16] = { 0 };
        RUSD_READ_BLOCK(2584U, fan_buf, sizeof(fan_buf), ok);
        if (ok) {
            out_tel->fan_rpm = fan_buf[0];
        }

        #undef RUSD_READ_BLOCK
    }

    return 0;
}

int nvgpu_buf_alloc(NVGPUContext *ctx, uint64_t size, uint64_t *out_gpu_va) {
    if (!ctx || !out_gpu_va || size == 0) return -1;
    uint64_t pa = 0;
    return nvgpu_vram_alloc(&ctx->rm, size, 65536ULL, &pa, out_gpu_va);
}

int nvgpu_buf_free(NVGPUContext *ctx, uint64_t gpu_va) {
    if (!ctx || gpu_va == 0) return -1;
    return nvgpu_vram_free(&ctx->rm, gpu_va);
}

int nvgpu_host_pin(NVGPUContext *ctx, void *user_ptr, uint64_t size, uint64_t *out_gpu_va) {
    if (!ctx || !user_ptr || size == 0 || !out_gpu_va) return -1;

    uintptr_t raw_addr     = (uintptr_t)user_ptr;
    uintptr_t aligned_addr = raw_addr & ~(uintptr_t)0x3FFFULL; /* 16 KB Apple Silicon page */
    uint64_t  sub_off      = (uint64_t)(raw_addr - aligned_addr);
    uint64_t  aligned_sz   = align_up(size + sub_off, 16384ULL);

    NVGPUDMABuffer dma;
    memset(&dma, 0, sizeof(dma));
    if (nvgpu_dma_pin_user(&ctx->client, (void *)aligned_addr, aligned_sz,
                           NVGPU_DMA_DIR_INOUT, &dma) != 0) {
        fprintf(stderr, "[compute] nvgpu_dma_pin_user failed (ptr=%p size=%llu)\n",
                user_ptr, (unsigned long long)size);
        return -1;
    }

    uint64_t va_align = (aligned_sz >= (2ULL << 20)) ? (2ULL << 20) : 65536ULL;
    uint64_t base_va = nvgpu_mmu_alloc_va(&ctx->rm, aligned_sz, va_align);

    /* Map all DART IOVA segments into a single contiguous GPU VA range */
    uint64_t mapped = 0;
    uint32_t nsegs = dma.info.num_segments;
    if (nsegs == 1U) {
        if (nvgpu_mmu_map(&ctx->rm, base_va, dma.info.first_iova, aligned_sz,
                          NVGPU_MMU_APERTURE_SYSMEM_COH, true) != 0) {
            nvgpu_mmu_free_va(&ctx->rm, base_va, aligned_sz);
            nvgpu_dma_free(&ctx->client, &dma);
            return -1;
        }
        mapped = aligned_sz;
    } else if (dma.segments && nsegs > 1U) {
        for (uint32_t s = 0; s < nsegs && mapped < aligned_sz; s++) {
            uint64_t slen = dma.segments[s].length;
            if (mapped + slen > aligned_sz) slen = aligned_sz - mapped;
            bool last = (s + 1U == nsegs) || (mapped + slen >= aligned_sz);
            if (nvgpu_mmu_map(&ctx->rm, base_va + mapped, dma.segments[s].iova, slen,
                              NVGPU_MMU_APERTURE_SYSMEM_COH, last) != 0) {
                nvgpu_mmu_unmap(&ctx->rm, base_va, mapped, true);
                nvgpu_mmu_free_va(&ctx->rm, base_va, aligned_sz);
                nvgpu_dma_free(&ctx->client, &dma);
                return -1;
            }
            mapped += slen;
        }
    } else {
        nvgpu_mmu_free_va(&ctx->rm, base_va, aligned_sz);
        nvgpu_dma_free(&ctx->client, &dma);
        return -1;
    }

    /* Record in pinned buffer table for DART-safe unpin & shutdown cleanup */
    uint32_t slot = ctx->pinned_cap;
    for (uint32_t i = 0; i < ctx->pinned_cap; i++) {
        if (!ctx->pinned[i].active) { slot = i; break; }
    }
    if (slot == ctx->pinned_cap) {
        uint32_t ncap = ctx->pinned_cap ? ctx->pinned_cap * 2U : 32U;
        void *np = realloc(ctx->pinned, (size_t)ncap * sizeof(*ctx->pinned));
        if (!np) {
            nvgpu_mmu_unmap(&ctx->rm, base_va, aligned_sz, true);
            nvgpu_mmu_free_va(&ctx->rm, base_va, aligned_sz);
            nvgpu_dma_free(&ctx->client, &dma);
            return -1;
        }
        ctx->pinned = np;
        memset(&ctx->pinned[ctx->pinned_cap], 0,
               (size_t)(ncap - ctx->pinned_cap) * sizeof(*ctx->pinned));
        slot = ctx->pinned_cap;
        ctx->pinned_cap = ncap;
    }
    ctx->pinned[slot].dma         = dma;
    ctx->pinned[slot].user_gpu_va = base_va + sub_off;
    ctx->pinned[slot].base_gpu_va = base_va;
    ctx->pinned[slot].mapped_size = aligned_sz;
    ctx->pinned[slot].active      = true;

    *out_gpu_va = base_va + sub_off;
    return 0;
}

int nvgpu_host_unpin(NVGPUContext *ctx, uint64_t gpu_va) {
    if (!ctx || gpu_va == 0 || !ctx->pinned) return -1;
    for (uint32_t i = 0; i < ctx->pinned_cap; i++) {
        if (ctx->pinned[i].active && ctx->pinned[i].user_gpu_va == gpu_va) {
            if (nvgpu_vk_device_lost(ctx)) {
                fprintf(stderr, "[compute] nvgpu_host_unpin: GPU link lost — deferring DART unmap to Phase 3\n");
                ctx->gsp.force_flr = true;
                return -1;
            }
            /* DART SAFETY: drain GR0, ALL Copy Engines, and all Vulkan channels
             * and unmap GPU MMU before freeing DART pin!
             * If any channel timed out/faulted, NEVER unmap DART while BusMaster is enabled; defer
             * freeing to Phase 3 teardown after BusMaster is disabled + GPU quiesced/FLR'd! */
            int gr_rc = ctx->gr_ready ? nvgpu_sync(ctx, 10000) : 0;
            int ce_rc = ctx->rm.ce_ready ? nvgpu_ce_sync(ctx, 10000) : 0;
            int vk_rc = nvgpu_vk_sync_all_channels(ctx, 10000);
            if (gr_rc != 0 || ce_rc != 0 || vk_rc != 0) {
                fprintf(stderr, "[compute] nvgpu_host_unpin: channel busy/faulted — deferring DART unmap to shutdown\n");
                ctx->gsp.force_flr = true;
                return -1;
            }
            nvgpu_mmu_unmap(&ctx->rm, ctx->pinned[i].base_gpu_va, ctx->pinned[i].mapped_size, true);
            nvgpu_mmu_free_va(&ctx->rm, ctx->pinned[i].base_gpu_va, ctx->pinned[i].mapped_size);
            usleep(1000);
            if (nvgpu_vk_device_lost(ctx)) {
                fprintf(stderr, "[compute] nvgpu_host_unpin: GPU link dropped during unmap — deferring DART free to Phase 3\n");
                ctx->gsp.force_flr = true;
                return -1;
            }
            nvgpu_dma_free(&ctx->client, &ctx->pinned[i].dma);
            ctx->pinned[i].active = false;
            return 0;
        }
    }
    return -1;
}

/* Double-buffered ping-pong H2D: overlaps host memcpy with USB4 Copy Engine DMA */
int nvgpu_memcpy_h2d(NVGPUContext *ctx, uint64_t dst_gpu_va, const void *src_host, uint64_t size) {
    if (!ctx || (!src_host && size > 0)) return -1;
    if (size == 0) return 0;

    const uint8_t *src = (const uint8_t *)src_host;
    uint8_t *stage_base = (uint8_t *)ctx->dma_staging.mapped_ptr;
    uint32_t slot_seq[2] = { 0, 0 };
    bool slot_busy[2] = { false, false };
    uint32_t last_seq = 0;
    uint64_t off = 0;
    uint32_t idx = 0;

    while (off < size) {
        uint32_t s = idx & 1U;
        if (slot_busy[s]) {
            if (nvgpu_ce_wait(&ctx->rm, slot_seq[s], 10000) != 0) return -1;
            slot_busy[s] = false;
        }
        uint64_t chunk = size - off;
        if (chunk > NVGPU_STAGE_CHUNK) chunk = NVGPU_STAGE_CHUNK;
        memcpy(stage_base + (uint64_t)s * NVGPU_STAGE_CHUNK, src + off, (size_t)chunk);
        __sync_synchronize();
        if (nvgpu_ce_copy_async(&ctx->rm, dst_gpu_va + off,
                                ctx->staging_gpu_va + (uint64_t)s * NVGPU_STAGE_CHUNK,
                                chunk, &slot_seq[s]) != 0) {
            return -1;
        }
        slot_busy[s] = true;
        last_seq = slot_seq[s];
        off += chunk;
        idx++;
    }
    return nvgpu_ce_wait(&ctx->rm, last_seq, 10000);
}

/* Double-buffered ping-pong D2H: overlaps USB4 Copy Engine DMA with host memcpy */
int nvgpu_memcpy_d2h(NVGPUContext *ctx, void *dst_host, uint64_t src_gpu_va, uint64_t size) {
    if (!ctx || (!dst_host && size > 0)) return -1;
    if (size == 0) return 0;

    uint8_t *dst = (uint8_t *)dst_host;
    const uint8_t *stage_base = (const uint8_t *)ctx->dma_staging.mapped_ptr;
    uint32_t slot_seq[2] = { 0, 0 };
    uint64_t slot_off[2] = { 0, 0 };
    uint64_t slot_len[2] = { 0, 0 };
    bool slot_busy[2] = { false, false };
    uint64_t off = 0;
    uint32_t idx = 0;

    while (off < size) {
        uint32_t s = idx & 1U;
        if (slot_busy[s]) {
            if (nvgpu_ce_wait(&ctx->rm, slot_seq[s], 10000) != 0) return -1;
            __sync_synchronize();
            memcpy(dst + slot_off[s], stage_base + (uint64_t)s * NVGPU_STAGE_CHUNK, (size_t)slot_len[s]);
            slot_busy[s] = false;
        }
        uint64_t chunk = size - off;
        if (chunk > NVGPU_STAGE_CHUNK) chunk = NVGPU_STAGE_CHUNK;
        if (nvgpu_ce_copy_async(&ctx->rm,
                                ctx->staging_gpu_va + (uint64_t)s * NVGPU_STAGE_CHUNK,
                                src_gpu_va + off, chunk, &slot_seq[s]) != 0) {
            return -1;
        }
        slot_off[s] = off;
        slot_len[s] = chunk;
        slot_busy[s] = true;
        off += chunk;
        idx++;
    }
    /* Drain remaining 1 or 2 in-flight slots in order */
    for (uint32_t k = 0; k < 2; k++) {
        uint32_t s = (idx + k) & 1U;
        if (slot_busy[s]) {
            if (nvgpu_ce_wait(&ctx->rm, slot_seq[s], 10000) != 0) return -1;
            __sync_synchronize();
            memcpy(dst + slot_off[s], stage_base + (uint64_t)s * NVGPU_STAGE_CHUNK, (size_t)slot_len[s]);
            slot_busy[s] = false;
        }
    }
    return 0;
}

int nvgpu_memcpy_d2d(NVGPUContext *ctx, uint64_t dst_gpu_va, uint64_t src_gpu_va, uint64_t size) {
    if (!ctx) return -1;
    return nvgpu_ce_copy(&ctx->rm, dst_gpu_va, src_gpu_va, size, 10000);
}

uint32_t nvgpu_ce_count(NVGPUContext *ctx) {
    if (!ctx) return 0U;
    return (ctx->rm.ce_ready ? 1U : 0U) + (ctx->rm.ce2_ready ? 1U : 0U);
}

int nvgpu_memcpy_async_ce(NVGPUContext *ctx, uint32_t ce_idx, uint64_t dst_gpu_va, uint64_t src_gpu_va,
                          uint64_t size, uint32_t *out_ce_ticket) {
    if (!ctx || !ctx->rm.ce_ready) return -1;
    return nvgpu_ce_copy_async_ex(&ctx->rm, ce_idx, dst_gpu_va, src_gpu_va, size, out_ce_ticket);
}

int nvgpu_ce_wait_ticket_ex(NVGPUContext *ctx, uint32_t ce_idx, uint32_t ce_ticket, uint32_t timeout_ms) {
    if (!ctx || !ctx->rm.ce_ready) return -1;
    return nvgpu_ce_wait_ex(&ctx->rm, ce_idx, ce_ticket, timeout_ms);
}

int nvgpu_memcpy_async(NVGPUContext *ctx, uint64_t dst_gpu_va, uint64_t src_gpu_va,
                       uint64_t size, uint32_t *out_ce_ticket) {
    return nvgpu_memcpy_async_ce(ctx, 0U, dst_gpu_va, src_gpu_va, size, out_ce_ticket);
}

int nvgpu_ce_wait_ticket(NVGPUContext *ctx, uint32_t ce_ticket, uint32_t timeout_ms) {
    return nvgpu_ce_wait_ticket_ex(ctx, 0U, ce_ticket, timeout_ms);
}

int nvgpu_ce_sync(NVGPUContext *ctx, uint32_t timeout_ms) {
    if (!ctx || !ctx->rm.ce_ready) return -1;
    int rc0 = nvgpu_ce_wait_ex(&ctx->rm, 0U, ctx->rm.ce_chan.sem_seq, timeout_ms);
    int rc1 = ctx->rm.ce2_ready ? nvgpu_ce_wait_ex(&ctx->rm, 1U, ctx->rm.ce2_chan.sem_seq, timeout_ms) : 0;
    return (rc0 == 0 && rc1 == 0) ? 0 : -1;
}

/* Cross-channel GPU hardware semaphore wait: GR0 waits for CE[ce_idx] to reach ce_ticket */
int nvgpu_gr_wait_ce_ex(NVGPUContext *ctx, uint32_t ce_idx, uint32_t ce_ticket) {
    if (!ctx || !ctx->gr_ready || !ctx->rm.ce_ready) return -1;
    NVGPUChannel *ce = (ce_idx == 1U && ctx->rm.ce2_ready) ? &ctx->rm.ce2_chan : &ctx->rm.ce_chan;
    uint64_t sem_va = ce->sem_gpu_va;
    uint32_t pb[8];
    uint32_t n = 0;
    pb[n++] = pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
    pb[n++] = (uint32_t)(sem_va & 0xFFFFFFFFULL);
    pb[n++] = (uint32_t)(sem_va >> 32);
    pb[n++] = ce_ticket;
    pb[n++] = 0U;
    /* OPERATION_ACQ_CIRC_GEQ(3) | ACQUIRE_SWITCH_TSG_EN(1<<12) */
    pb[n++] = 3U | (1U << 12);
    return nvgpu_channel_submit(&ctx->rm, &ctx->gr_chan, pb, n);
}

/* Cross-channel GPU hardware semaphore wait: CE[ce_idx] waits for GR0 to reach gr_ticket */
int nvgpu_ce_wait_gr_ex(NVGPUContext *ctx, uint32_t ce_idx, uint32_t gr_ticket) {
    if (!ctx || !ctx->gr_ready || !ctx->rm.ce_ready) return -1;
    NVGPUChannel *ce = (ce_idx == 1U && ctx->rm.ce2_ready) ? &ctx->rm.ce2_chan : &ctx->rm.ce_chan;
    uint64_t sem_va = ctx->gr_chan.sem_gpu_va;
    uint32_t pb[8];
    uint32_t n = 0;
    pb[n++] = pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
    pb[n++] = (uint32_t)(sem_va & 0xFFFFFFFFULL);
    pb[n++] = (uint32_t)(sem_va >> 32);
    pb[n++] = gr_ticket;
    pb[n++] = 0U;
    pb[n++] = 3U | (1U << 12);
    return nvgpu_channel_submit(&ctx->rm, ce, pb, n);
}

int nvgpu_gr_wait_ce(NVGPUContext *ctx, uint32_t ce_ticket) {
    return nvgpu_gr_wait_ce_ex(ctx, 0U, ce_ticket);
}

int nvgpu_ce_wait_gr(NVGPUContext *ctx, uint32_t gr_ticket) {
    return nvgpu_ce_wait_gr_ex(ctx, 0U, gr_ticket);
}

int nvgpu_kernel_load_sass(NVGPUContext *ctx,
                           const void *sass_code, uint32_t sass_size,
                           uint32_t num_gprs, uint32_t smem_size,
                           uint32_t slm_size, uint32_t num_barriers,
                           NVGPUKernel *out_kernel) {
    if (!ctx || !sass_code || sass_size == 0 || !out_kernel) return -1;
    memset(out_kernel, 0, sizeof(*out_kernel));

    uint64_t alloc_sz = align_up(sass_size, 4096ULL) + 4096ULL;
    uint64_t pa = 0, va = 0;
    if (nvgpu_vram_alloc(&ctx->rm, alloc_sz, 4096ULL, &pa, &va) != 0) return -1;
    nvgpu_vram_zero(&ctx->rm, pa, alloc_sz);

    if (nvgpu_memcpy_h2d(ctx, va, sass_code, sass_size) != 0) {
        nvgpu_vram_free(&ctx->rm, va);
        return -1;
    }

    out_kernel->code_gpu_va  = va;
    out_kernel->code_vram_pa = pa;
    out_kernel->code_size    = sass_size;
    out_kernel->num_gprs     = num_gprs ? num_gprs : 32U;
    out_kernel->smem_size    = (uint32_t)align_up(smem_size, 128ULL);
    out_kernel->slm_size     = (uint32_t)align_up(slm_size, 32ULL);
    out_kernel->num_barriers = num_barriers ? num_barriers : 1U;
    return 0;
}

int nvgpu_kernel_unload(NVGPUContext *ctx, NVGPUKernel *k) {
    if (!ctx || !k || k->code_gpu_va == 0) return -1;
    int rc = nvgpu_vram_free(&ctx->rm, k->code_gpu_va);
    memset(k, 0, sizeof(*k));
    return rc;
}

int nvgpu_compute_sync_nop(NVGPUContext *ctx, uint32_t timeout_ms) {
    if (!ctx || !ctx->gr_ready) return -1;
    uint32_t seq = ++ctx->gr_chan.sem_seq;
    uint32_t pb[8];
    uint32_t n = 0;
    pb[n++] = pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
    pb[n++] = (uint32_t)(ctx->gr_chan.sem_gpu_va & 0xFFFFFFFFULL);
    pb[n++] = (uint32_t)(ctx->gr_chan.sem_gpu_va >> 32);
    pb[n++] = seq;
    pb[n++] = 0U;
    pb[n++] = 1U | (1U << 20);
    if (nvgpu_channel_submit(&ctx->rm, &ctx->gr_chan, pb, n) != 0) return -1;
    return nvgpu_wait_ticket(ctx, seq, timeout_ms);
}

int nvgpu_wait_ticket(NVGPUContext *ctx, uint32_t ticket, uint32_t timeout_ms) {
    if (!ctx || !ctx->gr_ready) return -1;
    uint64_t dl = now_ms() + timeout_ms;
    while (now_ms() < dl) {
        __sync_synchronize();
        if ((int32_t)(ctx->gr_chan.sem_cpu[0] - ticket) >= 0) {
            return 0;
        }
        usleep(10);
    }
    fprintf(stderr, "[compute] semaphore timeout: got=0x%08x expect=0x%08x (GPGet=%u GPPut=%u)\n",
            ctx->gr_chan.sem_cpu[0], ticket,
            ctx->gr_chan.userd[0x88 / 4U], ctx->gr_chan.userd[0x8C / 4U]);
    nvgpu_gsp_drain_events(&ctx->gsp);
    return -1;
}

int nvgpu_sync(NVGPUContext *ctx, uint32_t timeout_ms) {
    if (!ctx || !ctx->gr_ready) return -1;
    return nvgpu_wait_ticket(ctx, ctx->gr_chan.sem_seq, timeout_ms);
}

double nvgpu_ticket_gpu_us(NVGPUContext *ctx, uint32_t ticket) {
    if (!ctx) return 0.0;
    uint32_t slot = ticket & (NVGPU_QMD_SLOTS - 1U);
    if (ctx->slot_ticket[slot] != ticket) return 0.0;
    __sync_synchronize();
    volatile NVGPULaunchTsPair *ts = slot_ts_cpu(ctx, slot);
    uint64_t t0 = ts->start.timestamp_ns;
    uint64_t t1 = ts->end.timestamp_ns;
    if (t1 > t0) return (double)(t1 - t0) / 1000.0;
    return 0.0;
}

int nvgpu_kernel_launch_async(NVGPUContext *ctx, const NVGPUKernel *k,
                              uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                              uint32_t block_x, uint32_t block_y, uint32_t block_z,
                              const void *cbuf0_args, uint32_t cbuf0_size,
                              uint32_t *out_ticket) {
    if (!ctx || !ctx->gr_ready || !k) return -1;
    if (cbuf0_size > NVGPU_CBUF0_STRIDE) return -1;

    uint32_t seq  = ++ctx->gr_chan.sem_seq;
    uint32_t slot = seq & (NVGPU_QMD_SLOTS - 1U);

    /* Ensure previous occupant of this ring slot has retired before reusing it */
    if (ctx->slot_ticket[slot] != 0) {
        if (nvgpu_wait_ticket(ctx, ctx->slot_ticket[slot], 10000) != 0) return -1;
    }
    ctx->slot_ticket[slot] = seq;

    uint32_t cbuf0_aligned = (uint32_t)align_up(cbuf0_size > 0 ? cbuf0_size : 256U, 256U);
    uint8_t *cb_cpu = slot_cbuf0_cpu(ctx, slot);
    memset(cb_cpu, 0, cbuf0_aligned);
    if (cbuf0_args && cbuf0_size > 0) {
        memcpy(cb_cpu, cbuf0_args, cbuf0_size);
    }

    volatile NVGPULaunchTsPair *ts = slot_ts_cpu(ctx, slot);
    ts->start.payload_lo = 0; ts->start.timestamp_ns = 0;
    ts->end.payload_lo   = 0; ts->end.timestamp_ns   = 0;

    build_qmd_v5(ctx, slot_qmd_cpu(ctx, slot), k,
                 grid_x, grid_y, grid_z, block_x, block_y, block_z,
                 slot_cbuf0_va(ctx, slot), cbuf0_aligned,
                 0ULL /* no chain */,
                 true, slot_ts_end_va(ctx, slot), seq,
                 true, ctx->gr_chan.sem_gpu_va, seq);

    __sync_synchronize();

    /* Pushbuffer: record start PTIMER timestamp (WFI) -> invalidate caches -> dispatch QMD */
    uint64_t ts_s_va = slot_ts_start_va(ctx, slot);
    uint64_t qmd_va  = slot_qmd_va(ctx, slot);
    uint32_t pb[16];
    uint32_t n = 0;
    pb[n++] = pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
    pb[n++] = (uint32_t)(ts_s_va & 0xFFFFFFFFULL);
    pb[n++] = (uint32_t)(ts_s_va >> 32);
    pb[n++] = seq;
    pb[n++] = 0U;
    /* OPERATION_RELEASE(1) | RELEASE_WFI_EN(1<<20) | RELEASE_TIMESTAMP_EN(1<<25) */
    pb[n++] = 1U | (1U << 20) | (1U << 25);

    pb[n++] = pb_hdr_incr(1, COMP_INVALIDATE_SHADER_CACHES_NO_WFI, 1);
    pb[n++] = (1U << 0) | (1U << 4) | (1U << 12);
    pb[n++] = pb_hdr_incr(1, COMP_SEND_PCAS_A, 1);
    pb[n++] = (uint32_t)(qmd_va >> 8);
    pb[n++] = pb_hdr_incr(1, COMP_SEND_SIGNALING_PCAS2_B, 1);
    pb[n++] = PCAS_ACTION_PREFETCH_SCHEDULE;

    if (nvgpu_channel_submit(&ctx->rm, &ctx->gr_chan, pb, n) != 0) return -1;
    if (out_ticket) *out_ticket = seq;
    return 0;
}

int nvgpu_kernel_launch(NVGPUContext *ctx, const NVGPUKernel *k,
                        uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                        uint32_t block_x, uint32_t block_y, uint32_t block_z,
                        const void *cbuf0_args, uint32_t cbuf0_size,
                        uint32_t timeout_ms, double *out_gpu_us) {
    uint32_t ticket = 0;
    uint64_t t0 = now_ns();
    if (nvgpu_kernel_launch_async(ctx, k, grid_x, grid_y, grid_z,
                                  block_x, block_y, block_z,
                                  cbuf0_args, cbuf0_size, &ticket) != 0) {
        return -1;
    }
    if (nvgpu_wait_ticket(ctx, ticket, timeout_ms) != 0) return -1;
    uint64_t t1 = now_ns();
    if (out_gpu_us) {
        double hw_us = nvgpu_ticket_gpu_us(ctx, ticket);
        *out_gpu_us = (hw_us > 0.0) ? hw_us : ((double)(t1 - t0) / 1000.0);
    }
    return 0;
}

int nvgpu_kernel_launch_chain(NVGPUContext *ctx, const NVGPUChainNode *nodes, uint32_t count,
                              uint32_t timeout_ms, double *out_total_gpu_us) {
    if (!ctx || !ctx->gr_ready || !nodes || count == 0 || count >= NVGPU_QMD_SLOTS) return -1;
    for (uint32_t i = 0; i < count; i++) {
        if (!nodes[i].kernel || nodes[i].cbuf0_size > NVGPU_CBUF0_STRIDE) return -1;
    }

    /* Drain any prior async launches so slots 0..count-1 are free */
    if (nvgpu_sync(ctx, timeout_ms) != 0) return -1;

    uint32_t seq = ++ctx->gr_chan.sem_seq;
    volatile NVGPULaunchTsPair *ts = slot_ts_cpu(ctx, 0);
    ts->start.payload_lo = 0; ts->start.timestamp_ns = 0;
    ts->end.payload_lo   = 0; ts->end.timestamp_ns   = 0;

    /* Populate distinct cbuf0 + QMD v5.00 per node, chained purely in GPU hardware */
    for (uint32_t i = 0; i < count; i++) {
        const NVGPUChainNode *nd = &nodes[i];
        uint32_t cb_aligned = (uint32_t)align_up(nd->cbuf0_size > 0 ? nd->cbuf0_size : 256U, 256U);
        uint8_t *cb_cpu = slot_cbuf0_cpu(ctx, i);
        memset(cb_cpu, 0, cb_aligned);
        if (nd->cbuf0_args && nd->cbuf0_size > 0) {
            memcpy(cb_cpu, nd->cbuf0_args, nd->cbuf0_size);
        }
        bool is_last = (i == count - 1U);
        uint64_t next_va = is_last ? 0ULL : slot_qmd_va(ctx, i + 1U);
        ctx->slot_ticket[i] = seq;
        build_qmd_v5(ctx, slot_qmd_cpu(ctx, i), nd->kernel,
                     nd->grid_x, nd->grid_y, nd->grid_z,
                     nd->block_x, nd->block_y, nd->block_z,
                     slot_cbuf0_va(ctx, i), cb_aligned,
                     next_va,
                     is_last, slot_ts_end_va(ctx, 0), seq,
                     is_last, ctx->gr_chan.sem_gpu_va, seq);
    }
    __sync_synchronize();

    uint64_t ts_s_va = slot_ts_start_va(ctx, 0);
    uint64_t qmd0_va = slot_qmd_va(ctx, 0);
    uint32_t pb[16];
    uint32_t n = 0;
    pb[n++] = pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
    pb[n++] = (uint32_t)(ts_s_va & 0xFFFFFFFFULL);
    pb[n++] = (uint32_t)(ts_s_va >> 32);
    pb[n++] = seq;
    pb[n++] = 0U;
    pb[n++] = 1U | (1U << 20) | (1U << 25);

    pb[n++] = pb_hdr_incr(1, COMP_INVALIDATE_SHADER_CACHES_NO_WFI, 1);
    pb[n++] = (1U << 0) | (1U << 4) | (1U << 12);
    pb[n++] = pb_hdr_incr(1, COMP_SEND_PCAS_A, 1);
    pb[n++] = (uint32_t)(qmd0_va >> 8);
    pb[n++] = pb_hdr_incr(1, COMP_SEND_SIGNALING_PCAS2_B, 1);
    pb[n++] = PCAS_ACTION_PREFETCH_SCHEDULE;

    uint64_t t0 = now_ns();
    if (nvgpu_channel_submit(&ctx->rm, &ctx->gr_chan, pb, n) != 0) return -1;
    if (nvgpu_wait_ticket(ctx, seq, timeout_ms) != 0) return -1;
    uint64_t t1 = now_ns();

    if (out_total_gpu_us) {
        __sync_synchronize();
        uint64_t s_ns = ts->start.timestamp_ns;
        uint64_t e_ns = ts->end.timestamp_ns;
        *out_total_gpu_us = (e_ns > s_ns) ? ((double)(e_ns - s_ns) / 1000.0)
                                          : ((double)(t1 - t0) / 1000.0);
    }
    return 0;
}

int nvgpu_kernel_launch_batch(NVGPUContext *ctx, const NVGPUKernel *k, uint32_t count,
                              uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                              uint32_t block_x, uint32_t block_y, uint32_t block_z,
                              const void *cbuf0_args, uint32_t cbuf0_size,
                              uint32_t timeout_ms, double *out_total_gpu_us) {
    if (!ctx || !ctx->gr_ready || !k || count == 0 || count >= NVGPU_QMD_SLOTS) return -1;
    NVGPUChainNode nodes[NVGPU_QMD_SLOTS];
    for (uint32_t i = 0; i < count; i++) {
        nodes[i].kernel     = k;
        nodes[i].grid_x     = grid_x;  nodes[i].grid_y  = grid_y;  nodes[i].grid_z  = grid_z;
        nodes[i].block_x    = block_x; nodes[i].block_y = block_y; nodes[i].block_z = block_z;
        nodes[i].cbuf0_args = cbuf0_args;
        nodes[i].cbuf0_size = cbuf0_size;
    }
    return nvgpu_kernel_launch_chain(ctx, nodes, count, timeout_ms, out_total_gpu_us);
}

/* =========================================================================
 * Blackwell Hardware Video Engines:
 *   6th-Gen NVDEC0 (0xCFB0, ENG 0x13)
 *   9th-Gen NVENC0 (0xCFB7, ENG 0x1B)
 *   NVJPEG0        (0xCFD1, ENG 0x2B)
 * ========================================================================= */
#define NV2080_ENGINE_TYPE_NVDEC0   0x13U
#define NV2080_ENGINE_TYPE_NVENC0   0x1BU
#define NV2080_ENGINE_TYPE_NVJPEG0  0x2BU
#define NV2080_ENGINE_TYPE_OFA0     0x33U

#define NVCFB0_VIDEO_DECODER        0x0000CFB0U
#define NVCFB7_VIDEO_ENCODER        0x0000CFB7U
#define NVCFD1_VIDEO_NVJPG          0x0000CFD1U
#define NVCFFA_VIDEO_OFA            0x0000CFFAU
#define NVD1FA_VIDEO_OFA            0x0000D1FAU

#define CTRL_CMD_NVDEC_GET_CAPS_V2  0x00801C02U
#define CTRL_CMD_NVENC_GET_CAPS_V2  0x00801B02U
#define CTRL_CMD_NVJPG_GET_CAPS_V2  0x00801F02U

/* NVDEC Hardware Methods (clc9b0 / NVCFB0 compatible) */
#define NVDEC_SET_OBJECT                  0x0000U
#define NVDEC_SET_APPLICATION_ID          0x0200U
#define NVDEC_EXECUTE                     0x0300U
#define NVDEC_SET_CONTROL_PARAMS          0x0400U
#define NVDEC_SET_DRV_PIC_SETUP_OFFSET    0x0404U
#define NVDEC_SET_IN_BUF_BASE_OFFSET      0x0408U
#define NVDEC_SET_PICTURE_INDEX           0x040CU
#define NVDEC_SET_SLICE_OFFSETS_OFFSET    0x0410U
#define NVDEC_SET_COLOC_DATA_OFFSET       0x0414U
#define NVDEC_SET_HISTORY_OFFSET          0x0418U
#define NVDEC_SET_NVDEC_STATUS_OFFSET     0x0424U
#define NVDEC_SET_PICTURE_LUMA_OFFSET0    0x0430U
#define NVDEC_SET_PICTURE_CHROMA_OFFSET0  0x0474U
#define NVDEC_H264_SET_MBHIST_OFFSET      0x0500U

/* NVJPEG Hardware Methods (clc9d1 / NVCFD1 compatible) */
#define NVJPG_SET_OBJECT                  0x0000U
#define NVJPG_SET_APPLICATION_ID          0x0200U
#define NVJPG_EXECUTE                     0x0300U
#define NVJPG_SET_CONTROL_PARAMS          0x0700U
#define NVJPG_SET_TOTAL_CORE_NUM          0x0704U
#define NVJPG_SET_IN_DRV_PIC_SETUP        0x0708U
#define NVJPG_SET_OUT_STATUS              0x070CU
#define NVJPG_SET_PER_CORE_INDEX0         0x0710U
#define NVJPG_SET_PER_CORE_BITSTREAM0     0x0714U
#define NVJPG_SET_PER_CORE_CUR_PIC0       0x0718U
#define NVJPG_SET_PER_CORE_CHROMA_U0      0x071CU
#define NVJPG_SET_PER_CORE_CHROMA_V0      0x0720U

/* NVENC Hardware Methods (clc9b7 / NVCFB7 compatible) */
#define NVENC_SET_OBJECT                  0x0000U
#define NVENC_SET_APPLICATION_ID          0x0200U
#define NVENC_EXECUTE                     0x0300U
#define NVENC_SET_CONTROL_PARAMS          0x0700U
#define NVENC_SET_PICTURE_INDEX           0x0704U
#define NVENC_SET_IN_DRV_PIC_SETUP        0x0710U
#define NVENC_SET_OUT_ENC_STATUS          0x0718U
#define NVENC_SET_OUT_BITSTREAM           0x071CU
#define NVENC_SET_IOHISTORY               0x0720U
#define NVENC_SET_OUT_REF_PIC_LUMA        0x0730U
#define NVENC_SET_IN_CUR_PIC              0x0734U
#define NVENC_SET_IN_CUR_PIC_CHROMA_U     0x0740U
#define NVENC_SET_IN_CUR_PIC_CHROMA_V     0x0744U
#define NVENC_SET_OUT_REF_PIC_CHROMA      0x074CU

typedef struct NvVideoAllocParamsLocal {
    uint32_t size;
    uint32_t prohibitMultipleInstances;
    uint32_t engineInstance;
} NvVideoAllocParamsLocal;

typedef struct NvConstructedFalconInfo {
    uint32_t engDesc;
    uint32_t ctxAttr;
    uint32_t ctxBufferSize;
    uint32_t addrSpaceList;
    uint32_t registerBase;
} NvConstructedFalconInfo;

typedef struct NvGetConstructedFalconInfoParams {
    uint32_t                numConstructedFalcons;
    NvConstructedFalconInfo table[64];
} NvGetConstructedFalconInfoParams;

static int video_channel_promote_hook(NVGPURm *rm, NVGPUChannel *ch, void *user_ctx) {
    uint64_t ctx_size = *(const uint64_t *)user_ctx;
    if (ctx_size == 0) ctx_size = 65536ULL;
    ctx_size = align_up(ctx_size, 4096ULL);

    uint64_t vram_pa = 0, gpu_va = 0;
    if (nvgpu_vram_alloc(rm, ctx_size, 65536ULL, &vram_pa, &gpu_va) != 0) {
        fprintf(stderr, "[video] failed to alloc %llu B Falcon ctx buffer\n", (unsigned long long)ctx_size);
        return -1;
    }
    nvgpu_vram_zero(rm, vram_pa, ctx_size);

    /* Step 1: Promote physical Falcon context buffer (bInitialize=1, bNonmapped=1) per _kflcnPromoteContext */
    CtrlGpuPromoteCtxParams p;
    memset(&p, 0, sizeof(p));
    p.engineType  = ch->engine_type;
    p.hClient     = rm->h_client;
    p.hChanClient = rm->h_client;
    p.hObject     = ch->h_channel;
    p.ChID        = ch->chid;
    p.size        = ctx_size;
    p.entryCount  = 1U;
    p.promoteEntry[0].gpuPhysAddr = vram_pa;
    p.promoteEntry[0].size        = ctx_size;
    p.promoteEntry[0].physAttr    = 0U; /* VIDMEM(0) | GPU_CACHEABLE_NO(0) */
    p.promoteEntry[0].bufferId    = 0U;
    p.promoteEntry[0].bInitialize = 1U;
    p.promoteEntry[0].bNonmapped  = 1U;

    uint32_t st = 0;
    if (nvgpu_rm_ctrl(rm, rm->h_subdevice, CTRL_CMD_GPU_PROMOTE_CTX, &p, sizeof(p), &st) != 0) {
        fprintf(stderr, "[video] Falcon PROMOTE_CTX (phys, eng=%u) failed: status=0x%x\n", ch->engine_type, st);
        return -1;
    }

    /* Step 2: Promote virtual GPU VA of the Falcon context buffer */
    memset(&p, 0, sizeof(p));
    p.engineType  = ch->engine_type;
    p.hClient     = rm->h_client;
    p.hChanClient = rm->h_client;
    p.hObject     = ch->h_channel;
    p.ChID        = ch->chid;
    p.virtAddress = gpu_va;
    p.size        = ctx_size;
    p.entryCount  = 1U;
    p.promoteEntry[0].gpuVirtAddr = gpu_va;
    p.promoteEntry[0].size        = ctx_size;
    p.promoteEntry[0].physAttr    = 0U;
    p.promoteEntry[0].bufferId    = 0U;
    p.promoteEntry[0].bInitialize = 0U;
    p.promoteEntry[0].bNonmapped  = 0U;
    if (nvgpu_rm_ctrl(rm, rm->h_subdevice, CTRL_CMD_GPU_PROMOTE_CTX, &p, sizeof(p), &st) != 0) {
        /* Some Falcon engines accept phys-only promote (bNonmapped=1) without a second virt promote */
        fprintf(stderr, "[video] Falcon PROMOTE_CTX (virt, eng=%u) note: status=0x%x\n", ch->engine_type, st);
    }
    return 0;
}

static int wait_channel_sem_u32(volatile uint32_t *sem_cpu, uint32_t target, uint32_t timeout_ms) {
    uint64_t t0 = now_ms();
    while (1) {
        __sync_synchronize();
        if ((int32_t)(*sem_cpu - target) >= 0) return 0;
        if (now_ms() - t0 >= timeout_ms) return -1;
        usleep(50);
    }
}

int nvgpu_video_init(NVGPUContext *ctx, NVGPUVideoCaps *out_caps) {
    if (!ctx || !ctx->rm_ready) return -1;
    if (ctx->video_inited) {
        if (out_caps) *out_caps = ctx->video_caps;
        return 0;
    }

    memset(&ctx->video_caps, 0, sizeof(ctx->video_caps));
    uint32_t st = 0;

    /* 1. Query RM hardware capability tables for NVDEC0, NVENC0, NVJPEG0 */
    struct { uint8_t capsTbl[8]; uint32_t instanceId; } dec_c = { {0}, 0U };
    if (nvgpu_rm_ctrl(&ctx->rm, ctx->rm.h_device, CTRL_CMD_NVDEC_GET_CAPS_V2, &dec_c, sizeof(dec_c), &st) == 0) {
        memcpy(ctx->video_caps.nvdec_caps, dec_c.capsTbl, 8);
    }
    struct { uint8_t capsTbl[6]; uint8_t pad[2]; uint32_t instanceId; } enc_c = { {0}, {0}, 0U };
    if (nvgpu_rm_ctrl(&ctx->rm, ctx->rm.h_device, CTRL_CMD_NVENC_GET_CAPS_V2, &enc_c, sizeof(enc_c), &st) == 0) {
        memcpy(ctx->video_caps.nvenc_caps, enc_c.capsTbl, 6);
    }
    struct { uint8_t capsTbl[9]; uint8_t pad[3]; uint32_t instanceId; } jpg_c = { {0}, {0}, 0U };
    if (nvgpu_rm_ctrl(&ctx->rm, ctx->rm.h_device, CTRL_CMD_NVJPG_GET_CAPS_V2, &jpg_c, sizeof(jpg_c), &st) == 0) {
        memcpy(ctx->video_caps.nvjpg_caps, jpg_c.capsTbl, 9);
    }

    NvVideoAllocParamsLocal vpar = { (uint32_t)sizeof(NvVideoAllocParamsLocal), 0U, 0U };
    typedef struct { uint32_t hObject, classEngineID, classID, engineID; } GetClsEngIdParams;

    /* Query exact Falcon context buffer sizes from GSP-RM (0x208001B0) */
    uint64_t nvdec_ctx_sz = 65536ULL, nvenc_ctx_sz = 65536ULL, nvjpg_ctx_sz = 65536ULL, ofa_ctx_sz = 65536ULL;
    NvGetConstructedFalconInfoParams *fi = (NvGetConstructedFalconInfoParams *)calloc(1, sizeof(*fi));
    if (fi) {
        if (nvgpu_rm_ctrl(&ctx->rm, ctx->rm.h_subdevice, 0x208001B0U, fi, sizeof(*fi), &st) == 0) {
            for (uint32_t i = 0; i < fi->numConstructedFalcons && i < 64U; i++) {
                uint32_t sz = fi->table[i].ctxBufferSize;
                uint32_t rb = fi->table[i].registerBase;
                if (rb == 0x848000U || rb == 0x840000U)
                    nvdec_ctx_sz = sz ? sz : nvdec_ctx_sz;
                else if (rb == 0x1c8000U || rb == 0x1c0000U || rb == 0x1c4000U || rb == 0x1cc000U)
                    nvenc_ctx_sz = sz ? sz : nvenc_ctx_sz;
                else if (rb == 0x828000U || rb == 0x820000U)
                    nvjpg_ctx_sz = sz ? sz : nvjpg_ctx_sz;
                else if (rb == 0x1b0000U || rb == 0x1b8000U || rb == 0x800000U)
                    ofa_ctx_sz = sz ? sz : ofa_ctx_sz;
            }
        }
        free(fi);
    }

    /* 2. Bring up 6th-Gen NVDEC0 (0xCFB0) GPFIFO channel + Falcon context promote */
    if (nvgpu_channel_create_ex(&ctx->rm, &ctx->nvdec_chan,
                                NV2080_ENGINE_TYPE_NVDEC0, NVCFB0_VIDEO_DECODER,
                                0U, &vpar, sizeof(vpar),
                                video_channel_promote_hook, &nvdec_ctx_sz) == 0) {
        ctx->nvdec_ready = true;
        ctx->video_caps.nvdec_ready = 1U;
        ctx->video_caps.nvdec_chid  = ctx->nvdec_chan.chid;
        GetClsEngIdParams ce = { ctx->nvdec_chan.h_engine, 0, 0, 0 };
        ctx->nvdec_cls_eng_id = (nvgpu_rm_ctrl(&ctx->rm, ctx->nvdec_chan.h_channel, 0x906F0101U, &ce, sizeof(ce), &st) == 0 && ce.classEngineID)
                                ? ce.classEngineID : (0x001F0000U | NVCFB0_VIDEO_DECODER);
        fprintf(stderr, "[video] 6th-Gen NVDEC0 (0xCFB0) online: chid=%u token=0x%08x clsEng=0x%08x\n",
                ctx->nvdec_chan.chid, ctx->nvdec_chan.work_submit_token, ctx->nvdec_cls_eng_id);
    }

    /* 3. Bring up 9th-Gen NVENC0 (0xCFB7) GPFIFO channel + Falcon context promote */
    if (nvgpu_channel_create_ex(&ctx->rm, &ctx->nvenc_chan,
                                NV2080_ENGINE_TYPE_NVENC0, NVCFB7_VIDEO_ENCODER,
                                0U, &vpar, sizeof(vpar),
                                video_channel_promote_hook, &nvenc_ctx_sz) == 0) {
        ctx->nvenc_ready = true;
        ctx->video_caps.nvenc_ready = 1U;
        ctx->video_caps.nvenc_chid  = ctx->nvenc_chan.chid;
        GetClsEngIdParams ce = { ctx->nvenc_chan.h_engine, 0, 0, 0 };
        ctx->nvenc_cls_eng_id = (nvgpu_rm_ctrl(&ctx->rm, ctx->nvenc_chan.h_channel, 0x906F0101U, &ce, sizeof(ce), &st) == 0 && ce.classEngineID)
                                ? ce.classEngineID : (0x001F0000U | NVCFB7_VIDEO_ENCODER);
        fprintf(stderr, "[video] 9th-Gen NVENC0 (0xCFB7) online: chid=%u token=0x%08x clsEng=0x%08x\n",
                ctx->nvenc_chan.chid, ctx->nvenc_chan.work_submit_token, ctx->nvenc_cls_eng_id);
    }

    /* 4. Bring up Hardware NVJPEG0 (0xCFD1) GPFIFO channel + Falcon context promote */
    if (nvgpu_channel_create_ex(&ctx->rm, &ctx->nvjpg_chan,
                                NV2080_ENGINE_TYPE_NVJPEG0, NVCFD1_VIDEO_NVJPG,
                                0U, &vpar, sizeof(vpar),
                                video_channel_promote_hook, &nvjpg_ctx_sz) == 0) {
        ctx->nvjpg_ready = true;
        ctx->video_caps.nvjpg_ready = 1U;
        ctx->video_caps.nvjpg_chid  = ctx->nvjpg_chan.chid;
        GetClsEngIdParams ce = { ctx->nvjpg_chan.h_engine, 0, 0, 0 };
        ctx->nvjpg_cls_eng_id = (nvgpu_rm_ctrl(&ctx->rm, ctx->nvjpg_chan.h_channel, 0x906F0101U, &ce, sizeof(ce), &st) == 0 && ce.classEngineID)
                                ? ce.classEngineID : (0x001F0000U | NVCFD1_VIDEO_NVJPG);
        fprintf(stderr, "[video] Hardware NVJPEG0 (0xCFD1) online: chid=%u token=0x%08x clsEng=0x%08x\n",
                ctx->nvjpg_chan.chid, ctx->nvjpg_chan.work_submit_token, ctx->nvjpg_cls_eng_id);
    }

    /* 5. Bring up Hardware Optical Flow Accelerator OFA0 (0xCFFA / 0xD1FA) channel */
    uint32_t ofa_cls = NVCFFA_VIDEO_OFA;
    int ofa_rc = nvgpu_channel_create_ex(&ctx->rm, &ctx->ofa_chan,
                                         NV2080_ENGINE_TYPE_OFA0, ofa_cls,
                                         0U, &vpar, sizeof(vpar),
                                         video_channel_promote_hook, &ofa_ctx_sz);
    if (ofa_rc != 0) {
        ofa_cls = NVD1FA_VIDEO_OFA;
        ofa_rc = nvgpu_channel_create_ex(&ctx->rm, &ctx->ofa_chan,
                                         NV2080_ENGINE_TYPE_OFA0, ofa_cls,
                                         0U, &vpar, sizeof(vpar),
                                         video_channel_promote_hook, &ofa_ctx_sz);
    }
    if (ofa_rc == 0) {
        ctx->ofa_ready = true;
        ctx->video_caps.ofa_ready = 1U;
        ctx->video_caps.ofa_chid  = ctx->ofa_chan.chid;
        GetClsEngIdParams ce = { ctx->ofa_chan.h_engine, 0, 0, 0 };
        ctx->ofa_cls_eng_id = (nvgpu_rm_ctrl(&ctx->rm, ctx->ofa_chan.h_channel, 0x906F0101U, &ce, sizeof(ce), &st) == 0 && ce.classEngineID)
                              ? ce.classEngineID : (0x001F0000U | ofa_cls);
        fprintf(stderr, "[video] Hardware OFA0 (0x%04X) online: chid=%u token=0x%08x clsEng=0x%08x\n",
                ofa_cls, ctx->ofa_chan.chid, ctx->ofa_chan.work_submit_token, ctx->ofa_cls_eng_id);
    }

    ctx->video_inited = true;
    if (out_caps) *out_caps = ctx->video_caps;
    return (ctx->nvdec_ready || ctx->nvenc_ready || ctx->nvjpg_ready || ctx->ofa_ready) ? 0 : -1;
}

int nvgpu_video_sync_nop(NVGPUContext *ctx, uint32_t engine_idx, uint32_t timeout_ms, double *out_gpu_us) {
    if (!ctx || !ctx->video_inited) return -1;
    NVGPUChannel *ch = NULL;
    uint32_t cls = 0;
    if (engine_idx == 0U && ctx->nvdec_ready)      { ch = &ctx->nvdec_chan; cls = ctx->nvdec_cls_eng_id; }
    else if (engine_idx == 1U && ctx->nvenc_ready) { ch = &ctx->nvenc_chan; cls = ctx->nvenc_cls_eng_id; }
    else if (engine_idx == 2U && ctx->nvjpg_ready) { ch = &ctx->nvjpg_chan; cls = ctx->nvjpg_cls_eng_id; }
    else if (engine_idx == 3U && ctx->ofa_ready)   { ch = &ctx->ofa_chan;   cls = ctx->ofa_cls_eng_id; }
    else return -1;

    uint32_t seq = ++ch->sem_seq;
    uint64_t ts_start_va = ch->sem_gpu_va + 16ULL;
    uint64_t ts_end_va   = ch->sem_gpu_va;
    volatile NVGPUSemTs16 *ts_s = (volatile NVGPUSemTs16 *)((volatile uint8_t *)ch->sem_cpu + 16U);
    volatile NVGPUSemTs16 *ts_e = (volatile NVGPUSemTs16 *)ch->sem_cpu;
    ts_s->timestamp_ns = 0ULL;
    ts_e->timestamp_ns = 0ULL;

    uint32_t pb[20];
    uint32_t n = 0;
    /* Start timestamp */
    pb[n++] = pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
    pb[n++] = (uint32_t)(ts_start_va & 0xFFFFFFFFULL);
    pb[n++] = (uint32_t)(ts_start_va >> 32);
    pb[n++] = seq;
    pb[n++] = 0U;
    pb[n++] = 1U | (1U << 20) | (1U << 25);
    /* Bind video engine class on subch 4 (all non-GR engines: CE/NVDEC/NVENC/NVJPEG) */
    pb[n++] = pb_hdr_incr(4, NVDEC_SET_OBJECT, 1);
    pb[n++] = cls;
    /* End timestamp + WFI release */
    pb[n++] = pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
    pb[n++] = (uint32_t)(ts_end_va & 0xFFFFFFFFULL);
    pb[n++] = (uint32_t)(ts_end_va >> 32);
    pb[n++] = seq;
    pb[n++] = 0U;
    pb[n++] = 1U | (1U << 20) | (1U << 25);

    uint64_t t0 = now_ns();
    if (nvgpu_channel_submit(&ctx->rm, ch, pb, n) != 0) return -1;
    if (wait_channel_sem_u32(ch->sem_cpu, seq, timeout_ms) != 0) {
        fprintf(stderr, "[video] sync_nop eng=%u chid=%u TIMEOUT: GPGet=%u GPPut=%u sem_s=%u sem_e=%u\n",
                engine_idx, ch->chid, ch->userd[0x88 / 4], ch->userd[0x8C / 4],
                ts_s->payload_lo, ts_e->payload_lo);
        return -1;
    }
    uint64_t t1 = now_ns();
    if (out_gpu_us) {
        __sync_synchronize();
        uint64_t s_ns = ts_s->timestamp_ns, e_ns = ts_e->timestamp_ns;
        *out_gpu_us = (e_ns > s_ns) ? ((double)(e_ns - s_ns) / 1000.0)
                                    : ((double)(t1 - t0) / 1000.0);
    }
    return 0;
}

static int nvdec_submit_h264_internal(NVGPUContext *ctx, const NVGPUNvdecH264Job *job, uint32_t *out_seq) {
    if (!ctx || ctx->media_faulted || !ctx->nvdec_ready || !job) return -1;
    /* All NVDEC offsets are 256B-aligned 40-bit addresses (va >> 8 fits in u32) */
    if ((job->pic_setup_va & 0xFFULL) || (job->bitstream_va & 0xFFULL) ||
        (job->slice_offsets_va & 0xFFULL) || (job->coloc_va & 0xFFULL) ||
        (job->mbhist_va & 0xFFULL) || (job->history_va & 0xFFULL) ||
        (job->status_va & 0xFFULL) || (job->luma_va & 0xFFULL) || (job->chroma_va & 0xFFULL)) {
        fprintf(stderr, "[video] NVDEC H.264 buffer addresses must be 256-byte aligned\n");
        return -1;
    }

    NVGPUChannel *ch = &ctx->nvdec_chan;
    uint32_t seq = ++ch->sem_seq;
    uint64_t ts_start_va = ch->sem_gpu_va + 16ULL;
    uint64_t ts_end_va   = ch->sem_gpu_va;
    volatile NVGPUSemTs16 *ts_s = (volatile NVGPUSemTs16 *)((volatile uint8_t *)ch->sem_cpu + 16U);
    volatile NVGPUSemTs16 *ts_e = (volatile NVGPUSemTs16 *)ch->sem_cpu;
    ts_s->timestamp_ns = 0ULL;
    ts_e->timestamp_ns = 0ULL;

    uint32_t pb[128];
    uint32_t n = 0;

    /* Start PTIMER timestamp */
    pb[n++] = pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
    pb[n++] = (uint32_t)(ts_start_va & 0xFFFFFFFFULL);
    pb[n++] = (uint32_t)(ts_start_va >> 32);
    pb[n++] = seq;
    pb[n++] = 0U;
    pb[n++] = 1U | (1U << 20) | (1U << 25);

    /* Bind NVCFB0_VIDEO_DECODER on subch 4 (NVDEC/NVENC/NVJPEG/CE subchannel) */
    pb[n++] = pb_hdr_incr(4, NVDEC_SET_OBJECT, 1);
    pb[n++] = ctx->nvdec_cls_eng_id;

    /* Application ID = H.264 (3) */
    pb[n++] = pb_hdr_incr(4, NVDEC_SET_APPLICATION_ID, 1);
    pb[n++] = 3U;

    /* Control Params: codec=H264(3) | gptimer_on(bit4) | err_conceal(bit6) | mbtimer_on(bit13) | all_intra(bit17) */
    uint32_t ctrl_params = 3U | (1U << 4) | (1U << 6) | (1U << 13) | ((job->all_intra ? 1U : 0U) << 17);
    pb[n++] = pb_hdr_incr(4, NVDEC_SET_CONTROL_PARAMS, 1);
    pb[n++] = ctrl_params;

    pb[n++] = pb_hdr_incr(4, NVDEC_SET_DRV_PIC_SETUP_OFFSET, 1);
    pb[n++] = (uint32_t)(job->pic_setup_va >> 8);

    pb[n++] = pb_hdr_incr(4, NVDEC_SET_IN_BUF_BASE_OFFSET, 1);
    pb[n++] = (uint32_t)(job->bitstream_va >> 8);

    pb[n++] = pb_hdr_incr(4, NVDEC_SET_PICTURE_INDEX, 1);
    pb[n++] = job->frame_idx;

    pb[n++] = pb_hdr_incr(4, NVDEC_SET_SLICE_OFFSETS_OFFSET, 1);
    pb[n++] = (uint32_t)(job->slice_offsets_va >> 8);

    pb[n++] = pb_hdr_incr(4, NVDEC_SET_COLOC_DATA_OFFSET, 1);
    pb[n++] = (uint32_t)(job->coloc_va >> 8);

    pb[n++] = pb_hdr_incr(4, NVDEC_SET_HISTORY_OFFSET, 1);
    pb[n++] = (uint32_t)(job->history_va >> 8);

    pb[n++] = pb_hdr_incr(4, NVDEC_SET_NVDEC_STATUS_OFFSET, 1);
    pb[n++] = (uint32_t)(job->status_va >> 8);

    /* DPB Luma & Chroma offsets (slot 0 = target surface, slots 1..16 = 0) */
    pb[n++] = pb_hdr_incr(4, NVDEC_SET_PICTURE_LUMA_OFFSET0, 17);
    pb[n++] = (uint32_t)(job->luma_va >> 8);
    for (int i = 1; i < 17; i++) pb[n++] = 0U;

    pb[n++] = pb_hdr_incr(4, NVDEC_SET_PICTURE_CHROMA_OFFSET0, 17);
    pb[n++] = (uint32_t)(job->chroma_va >> 8);
    for (int i = 1; i < 17; i++) pb[n++] = 0U;

    pb[n++] = pb_hdr_incr(4, NVDEC_H264_SET_MBHIST_OFFSET, 1);
    pb[n++] = (uint32_t)(job->mbhist_va >> 8);

    /* Kick 6th-Gen NVDEC hardware decode! */
    pb[n++] = pb_hdr_incr(4, NVDEC_EXECUTE, 1);
    pb[n++] = 0U; /* notify=Disable, notify_on=End, awaken=Disable */

    /* End PTIMER timestamp + WFI hardware semaphore release */
    pb[n++] = pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
    pb[n++] = (uint32_t)(ts_end_va & 0xFFFFFFFFULL);
    pb[n++] = (uint32_t)(ts_end_va >> 32);
    pb[n++] = seq;
    pb[n++] = 0U;
    pb[n++] = 1U | (1U << 20) | (1U << 25);

    if (nvgpu_channel_submit(&ctx->rm, ch, pb, n) != 0) return -1;
    if (out_seq) *out_seq = seq;
    return 0;
}

int nvgpu_nvdec_decode_h264_async(NVGPUContext *ctx, const NVGPUNvdecH264Job *job,
                                  uint32_t *out_nvdec_seq) {
    return nvdec_submit_h264_internal(ctx, job, out_nvdec_seq);
}

int nvgpu_nvdec_decode_h264(NVGPUContext *ctx, const NVGPUNvdecH264Job *job,
                            uint32_t timeout_ms, double *out_gpu_us, uint32_t *out_nvdec_seq) {
    uint32_t seq = 0;
    uint64_t t0 = now_ns();
    if (nvdec_submit_h264_internal(ctx, job, &seq) != 0) return -1;
    if (wait_channel_sem_u32(ctx->nvdec_chan.sem_cpu, seq, timeout_ms) != 0) {
        /* Completion is unknown. Reject further media submits on this
         * context and require hardware recovery before releasing DMA. */
        ctx->media_faulted = true;
        ctx->gsp.force_flr = true;
        fprintf(stderr, "[video] NVDEC H.264 decode timed out (seq=%u, cur=%u)\n",
                seq, *ctx->nvdec_chan.sem_cpu);
        return -1;
    }
    uint64_t t1 = now_ns();
    if (out_gpu_us) {
        __sync_synchronize();
        volatile NVGPUSemTs16 *ts_s = (volatile NVGPUSemTs16 *)((volatile uint8_t *)ctx->nvdec_chan.sem_cpu + 16U);
        volatile NVGPUSemTs16 *ts_e = (volatile NVGPUSemTs16 *)ctx->nvdec_chan.sem_cpu;
        uint64_t s_ns = ts_s->timestamp_ns, e_ns = ts_e->timestamp_ns;
        *out_gpu_us = (e_ns > s_ns) ? ((double)(e_ns - s_ns) / 1000.0)
                                    : ((double)(t1 - t0) / 1000.0);
    }
    if (out_nvdec_seq) *out_nvdec_seq = seq;
    return 0;
}

int nvgpu_nvdec_decode(NVGPUContext *ctx, const NVGPUNvdecJob *job,
                       uint32_t timeout_ms, double *out_gpu_us, uint32_t *out_nvdec_seq) {
    if (!ctx || ctx->media_faulted || !ctx->nvdec_ready || !job || job->num_extra > 24U) return -1;
    NVGPUChannel *ch = &ctx->nvdec_chan;
    uint32_t seq = ++ch->sem_seq;
    uint64_t ts_start_va = ch->sem_gpu_va + 16ULL;
    uint64_t ts_end_va   = ch->sem_gpu_va;
    volatile NVGPUSemTs16 *ts_s = (volatile NVGPUSemTs16 *)((volatile uint8_t *)ch->sem_cpu + 16U);
    volatile NVGPUSemTs16 *ts_e = (volatile NVGPUSemTs16 *)ch->sem_cpu;
    ts_s->timestamp_ns = 0ULL;
    ts_e->timestamp_ns = 0ULL;

    uint32_t pb[256];
    uint32_t n = 0;

    /* Start PTIMER timestamp */
    pb[n++] = pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
    pb[n++] = (uint32_t)(ts_start_va & 0xFFFFFFFFULL);
    pb[n++] = (uint32_t)(ts_start_va >> 32);
    pb[n++] = seq;
    pb[n++] = 0U;
    pb[n++] = 1U | (1U << 20) | (1U << 25);

    pb[n++] = pb_hdr_incr(4, NVDEC_SET_OBJECT, 1);
    pb[n++] = ctx->nvdec_cls_eng_id;

    pb[n++] = pb_hdr_incr(4, NVDEC_SET_APPLICATION_ID, 1);
    pb[n++] = job->app_id;

    pb[n++] = pb_hdr_incr(4, NVDEC_SET_CONTROL_PARAMS, 1);
    pb[n++] = job->control_params;

    pb[n++] = pb_hdr_incr(4, NVDEC_SET_DRV_PIC_SETUP_OFFSET, 1);
    pb[n++] = (uint32_t)(job->pic_setup_va >> 8);

    pb[n++] = pb_hdr_incr(4, NVDEC_SET_IN_BUF_BASE_OFFSET, 1);
    pb[n++] = (uint32_t)(job->bitstream_va >> 8);

    pb[n++] = pb_hdr_incr(4, NVDEC_SET_PICTURE_INDEX, 1);
    pb[n++] = job->frame_idx;

    if (job->slice_offsets_va) {
        pb[n++] = pb_hdr_incr(4, NVDEC_SET_SLICE_OFFSETS_OFFSET, 1);
        pb[n++] = (uint32_t)(job->slice_offsets_va >> 8);
    }
    if (job->coloc_va) {
        pb[n++] = pb_hdr_incr(4, NVDEC_SET_COLOC_DATA_OFFSET, 1);
        pb[n++] = (uint32_t)(job->coloc_va >> 8);
    }
    if (job->history_va) {
        pb[n++] = pb_hdr_incr(4, NVDEC_SET_HISTORY_OFFSET, 1);
        pb[n++] = (uint32_t)(job->history_va >> 8);
    }

    pb[n++] = pb_hdr_incr(4, NVDEC_SET_NVDEC_STATUS_OFFSET, 1);
    pb[n++] = (uint32_t)(job->status_va >> 8);

    /* Full 17-slot DPB luma & chroma offsets */
    pb[n++] = pb_hdr_incr(4, NVDEC_SET_PICTURE_LUMA_OFFSET0, 17);
    for (int i = 0; i < 17; i++) pb[n++] = (uint32_t)(job->luma_va[i] >> 8);

    pb[n++] = pb_hdr_incr(4, NVDEC_SET_PICTURE_CHROMA_OFFSET0, 17);
    for (int i = 0; i < 17; i++) pb[n++] = (uint32_t)(job->chroma_va[i] >> 8);

    /* Codec-specific auxiliary buffers / parameters */
    for (uint32_t i = 0; i < job->num_extra; i++) {
        pb[n++] = pb_hdr_incr(4, job->extra_method[i], 1);
        pb[n++] = job->extra_is_raw[i] ? (uint32_t)job->extra_val[i]
                                       : (uint32_t)(job->extra_val[i] >> 8);
    }

    pb[n++] = pb_hdr_incr(4, NVDEC_EXECUTE, 1);
    pb[n++] = 0U;

    /* End PTIMER timestamp + WFI hardware semaphore release */
    pb[n++] = pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
    pb[n++] = (uint32_t)(ts_end_va & 0xFFFFFFFFULL);
    pb[n++] = (uint32_t)(ts_end_va >> 32);
    pb[n++] = seq;
    pb[n++] = 0U;
    pb[n++] = 1U | (1U << 20) | (1U << 25);

    uint64_t t0 = now_ns();
    if (nvgpu_channel_submit(&ctx->rm, ch, pb, n) != 0) return -1;
    if (wait_channel_sem_u32(ch->sem_cpu, seq, timeout_ms) != 0) {
        /* Completion is unknown. Reject further media submits on this
         * context and require hardware recovery before releasing DMA. */
        ctx->media_faulted = true;
        ctx->gsp.force_flr = true;
        fprintf(stderr, "[video] NVDEC multi-codec decode (app=%u) timed out (seq=%u, cur=%u)\n",
                job->app_id, seq, *ch->sem_cpu);
        nvgpu_gsp_drain_events(&ctx->gsp);
        return -1;
    }
    uint64_t t1 = now_ns();
    if (out_gpu_us) {
        __sync_synchronize();
        uint64_t s_ns = ts_s->timestamp_ns, e_ns = ts_e->timestamp_ns;
        *out_gpu_us = (e_ns > s_ns) ? ((double)(e_ns - s_ns) / 1000.0)
                                    : ((double)(t1 - t0) / 1000.0);
    }
    if (out_nvdec_seq) *out_nvdec_seq = seq;
    return 0;
}

int nvgpu_nvjpg_execute(NVGPUContext *ctx, const NVGPUNvjpgJob *job,
                        uint32_t timeout_ms, double *out_gpu_us) {
    if (!ctx || ctx->media_faulted || !ctx->nvjpg_ready || !job) return -1;
    NVGPUChannel *ch = &ctx->nvjpg_chan;
    uint32_t seq = ++ch->sem_seq;
    uint64_t ts_start_va = ch->sem_gpu_va + 16ULL;
    uint64_t ts_end_va   = ch->sem_gpu_va;
    volatile NVGPUSemTs16 *ts_s = (volatile NVGPUSemTs16 *)((volatile uint8_t *)ch->sem_cpu + 16U);
    volatile NVGPUSemTs16 *ts_e = (volatile NVGPUSemTs16 *)ch->sem_cpu;
    ts_s->timestamp_ns = 0ULL;
    ts_e->timestamp_ns = 0ULL;

    uint32_t pb[64];
    uint32_t n = 0;

    pb[n++] = pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
    pb[n++] = (uint32_t)(ts_start_va & 0xFFFFFFFFULL);
    pb[n++] = (uint32_t)(ts_start_va >> 32);
    pb[n++] = seq;
    pb[n++] = 0U;
    pb[n++] = 1U | (1U << 20) | (1U << 25);

    pb[n++] = pb_hdr_incr(4, NVJPG_SET_OBJECT, 1);
    pb[n++] = ctx->nvjpg_cls_eng_id;

    pb[n++] = pb_hdr_incr(4, NVJPG_SET_APPLICATION_ID, 1);
    pb[n++] = job->app_id;

    pb[n++] = pb_hdr_incr(4, NVJPG_SET_CONTROL_PARAMS, 1);
    pb[n++] = job->control_params;

    pb[n++] = pb_hdr_incr(4, NVJPG_SET_TOTAL_CORE_NUM, 1);
    pb[n++] = job->total_core_num;

    pb[n++] = pb_hdr_incr(4, NVJPG_SET_IN_DRV_PIC_SETUP, 1);
    pb[n++] = (uint32_t)(job->pic_setup_va >> 8);

    pb[n++] = pb_hdr_incr(4, NVJPG_SET_OUT_STATUS, 1);
    pb[n++] = (uint32_t)(job->status_va >> 8);

    pb[n++] = pb_hdr_incr(4, NVJPG_SET_PER_CORE_INDEX0, 1);
    pb[n++] = job->core_index;

    pb[n++] = pb_hdr_incr(4, NVJPG_SET_PER_CORE_BITSTREAM0, 1);
    pb[n++] = (uint32_t)(job->bitstream_va >> 8);

    pb[n++] = pb_hdr_incr(4, NVJPG_SET_PER_CORE_CUR_PIC0, 1);
    pb[n++] = (uint32_t)(job->cur_pic_va >> 8);

    if (job->chroma_u_va) {
        pb[n++] = pb_hdr_incr(4, NVJPG_SET_PER_CORE_CHROMA_U0, 1);
        pb[n++] = (uint32_t)(job->chroma_u_va >> 8);
    }
    if (job->chroma_v_va) {
        pb[n++] = pb_hdr_incr(4, NVJPG_SET_PER_CORE_CHROMA_V0, 1);
        pb[n++] = (uint32_t)(job->chroma_v_va >> 8);
    }

    pb[n++] = pb_hdr_incr(4, NVJPG_EXECUTE, 1);
    pb[n++] = 0U;

    pb[n++] = pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
    pb[n++] = (uint32_t)(ts_end_va & 0xFFFFFFFFULL);
    pb[n++] = (uint32_t)(ts_end_va >> 32);
    pb[n++] = seq;
    pb[n++] = 0U;
    pb[n++] = 1U | (1U << 20) | (1U << 25);

    uint64_t t0 = now_ns();
    if (nvgpu_channel_submit(&ctx->rm, ch, pb, n) != 0) return -1;
    if (wait_channel_sem_u32(ch->sem_cpu, seq, timeout_ms) != 0) {
        /* Completion is unknown. Reject further media submits on this
         * context and require hardware recovery before releasing DMA. */
        ctx->media_faulted = true;
        ctx->gsp.force_flr = true;
        fprintf(stderr, "[video] NVJPEG0 execute (app=%u) timed out (seq=%u, cur=%u)\n",
                job->app_id, seq, *ch->sem_cpu);
        nvgpu_gsp_drain_events(&ctx->gsp);
        return -1;
    }
    uint64_t t1 = now_ns();
    if (out_gpu_us) {
        __sync_synchronize();
        uint64_t s_ns = ts_s->timestamp_ns, e_ns = ts_e->timestamp_ns;
        *out_gpu_us = (e_ns > s_ns) ? ((double)(e_ns - s_ns) / 1000.0)
                                    : ((double)(t1 - t0) / 1000.0);
    }
    return 0;
}

int nvgpu_nvenc_encode(NVGPUContext *ctx, const NVGPUNvencJob *job,
                       uint32_t timeout_ms, double *out_gpu_us) {
    if (!ctx || ctx->media_faulted || !ctx->nvenc_ready || !job || job->num_extra > 24U) return -1;
    NVGPUChannel *ch = &ctx->nvenc_chan;
    uint32_t seq = ++ch->sem_seq;
    uint64_t ts_start_va = ch->sem_gpu_va + 16ULL;
    uint64_t ts_end_va   = ch->sem_gpu_va;
    volatile NVGPUSemTs16 *ts_s = (volatile NVGPUSemTs16 *)((volatile uint8_t *)ch->sem_cpu + 16U);
    volatile NVGPUSemTs16 *ts_e = (volatile NVGPUSemTs16 *)ch->sem_cpu;
    ts_s->timestamp_ns = 0ULL;
    ts_e->timestamp_ns = 0ULL;

    uint32_t pb[192];
    uint32_t n = 0;

    pb[n++] = pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
    pb[n++] = (uint32_t)(ts_start_va & 0xFFFFFFFFULL);
    pb[n++] = (uint32_t)(ts_start_va >> 32);
    pb[n++] = seq;
    pb[n++] = 0U;
    pb[n++] = 1U | (1U << 20) | (1U << 25);

    pb[n++] = pb_hdr_incr(4, NVENC_SET_OBJECT, 1);
    pb[n++] = ctx->nvenc_cls_eng_id;

    pb[n++] = pb_hdr_incr(4, NVENC_SET_APPLICATION_ID, 1);
    pb[n++] = job->app_id;

    pb[n++] = pb_hdr_incr(4, NVENC_SET_CONTROL_PARAMS, 1);
    pb[n++] = job->control_params;

    pb[n++] = pb_hdr_incr(4, NVENC_SET_PICTURE_INDEX, 1);
    pb[n++] = job->frame_idx;

    pb[n++] = pb_hdr_incr(4, NVENC_SET_IN_DRV_PIC_SETUP, 1);
    pb[n++] = (uint32_t)(job->pic_setup_va >> 8);

    pb[n++] = pb_hdr_incr(4, NVENC_SET_OUT_ENC_STATUS, 1);
    pb[n++] = (uint32_t)(job->status_va >> 8);

    pb[n++] = pb_hdr_incr(4, NVENC_SET_OUT_BITSTREAM, 1);
    pb[n++] = (uint32_t)(job->bitstream_va >> 8);

    if (job->history_va) {
        pb[n++] = pb_hdr_incr(4, NVENC_SET_IOHISTORY, 1);
        pb[n++] = (uint32_t)(job->history_va >> 8);
    }
    if (job->recon_luma_va) {
        pb[n++] = pb_hdr_incr(4, NVENC_SET_OUT_REF_PIC_LUMA, 1);
        pb[n++] = (uint32_t)(job->recon_luma_va >> 8);
    }
    if (job->in_luma_va) {
        pb[n++] = pb_hdr_incr(4, NVENC_SET_IN_CUR_PIC, 1);
        pb[n++] = (uint32_t)(job->in_luma_va >> 8);
    }
    if (job->in_chroma_u_va) {
        pb[n++] = pb_hdr_incr(4, NVENC_SET_IN_CUR_PIC_CHROMA_U, 1);
        pb[n++] = (uint32_t)(job->in_chroma_u_va >> 8);
    }
    if (job->in_chroma_v_va) {
        pb[n++] = pb_hdr_incr(4, NVENC_SET_IN_CUR_PIC_CHROMA_V, 1);
        pb[n++] = (uint32_t)(job->in_chroma_v_va >> 8);
    }
    if (job->recon_chroma_va) {
        pb[n++] = pb_hdr_incr(4, NVENC_SET_OUT_REF_PIC_CHROMA, 1);
        pb[n++] = (uint32_t)(job->recon_chroma_va >> 8);
    }

    for (uint32_t i = 0; i < job->num_extra; i++) {
        pb[n++] = pb_hdr_incr(4, job->extra_method[i], 1);
        pb[n++] = job->extra_is_raw[i] ? (uint32_t)job->extra_val[i]
                                       : (uint32_t)(job->extra_val[i] >> 8);
    }

    pb[n++] = pb_hdr_incr(4, NVENC_EXECUTE, 1);
    pb[n++] = 0U;

    pb[n++] = pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
    pb[n++] = (uint32_t)(ts_end_va & 0xFFFFFFFFULL);
    pb[n++] = (uint32_t)(ts_end_va >> 32);
    pb[n++] = seq;
    pb[n++] = 0U;
    pb[n++] = 1U | (1U << 20) | (1U << 25);

    uint64_t t0 = now_ns();
    if (nvgpu_channel_submit(&ctx->rm, ch, pb, n) != 0) return -1;
    if (wait_channel_sem_u32(ch->sem_cpu, seq, timeout_ms) != 0) {
        /* Completion is unknown. Reject further media submits on this
         * context and require hardware recovery before releasing DMA. */
        ctx->media_faulted = true;
        ctx->gsp.force_flr = true;
        fprintf(stderr, "[video] NVENC0 encode (app=%u) timed out (seq=%u, cur=%u)\n",
                job->app_id, seq, *ch->sem_cpu);
        nvgpu_gsp_drain_events(&ctx->gsp);
        return -1;
    }
    uint64_t t1 = now_ns();
    if (out_gpu_us) {
        __sync_synchronize();
        uint64_t s_ns = ts_s->timestamp_ns, e_ns = ts_e->timestamp_ns;
        *out_gpu_us = (e_ns > s_ns) ? ((double)(e_ns - s_ns) / 1000.0)
                                    : ((double)(t1 - t0) / 1000.0);
    }
    return 0;
}

int nvgpu_gr_wait_nvdec(NVGPUContext *ctx, uint32_t nvdec_seq) {
    if (!ctx || !ctx->gr_ready || !ctx->nvdec_ready) return -1;
    uint64_t sem_va = ctx->nvdec_chan.sem_gpu_va;
    uint32_t pb[6];
    pb[0] = pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5);
    pb[1] = (uint32_t)(sem_va & 0xFFFFFFFFULL);
    pb[2] = (uint32_t)(sem_va >> 32);
    pb[3] = nvdec_seq;
    pb[4] = 0U;
    pb[5] = 4U; /* ACQUIRE_STRICT_GEQ (NVC56F) */
    return nvgpu_channel_submit(&ctx->rm, &ctx->gr_chan, pb, 6);
}

/* =========================================================================
 * Internal Accessors for nvgpu_vk.c
 * ========================================================================= */
NVGPUClient *nvgpu_ctx_get_client(NVGPUContext *ctx) {
    return ctx ? &ctx->client : NULL;
}

NVGPUGsp *nvgpu_ctx_get_gsp(NVGPUContext *ctx) {
    return ctx ? &ctx->gsp : NULL;
}

NVGPURm *nvgpu_ctx_get_rm(NVGPUContext *ctx) {
    return ctx ? &ctx->rm : NULL;
}

const NVGPUChannel *nvgpu_ctx_get_gr_chan(const NVGPUContext *ctx) {
    return (ctx && ctx->gr_ready) ? &ctx->gr_chan : NULL;
}

const NVGPUDeviceProps *nvgpu_ctx_get_props_ptr(const NVGPUContext *ctx) {
    return ctx ? &ctx->props : NULL;
}

uint64_t nvgpu_ctx_read_ptimer_ns(NVGPUContext *ctx) {
    if (!ctx || !ctx->gsp.bar0) return 0;
    return read_bar0_ptimer_ns(ctx);
}

int nvgpu_ctx_promote_gr_channel(NVGPURm *rm, NVGPUChannel *ch, NVGPUContext *ctx) {
    return gr_channel_promote_hook(rm, ch, ctx);
}

int nvgpu_ctx_create_nvdec_channel(NVGPUContext *ctx, NVGPUChannel *out_ch, uint32_t *out_cls_eng_id) {
    if (!ctx || !ctx->rm_ready || !out_ch) return -1;
    uint32_t st = 0;
    uint64_t nvdec_ctx_sz = 65536ULL;
    NvGetConstructedFalconInfoParams *fi = (NvGetConstructedFalconInfoParams *)calloc(1, sizeof(*fi));
    if (fi) {
        if (nvgpu_rm_ctrl(&ctx->rm, ctx->rm.h_subdevice, 0x208001B0U, fi, sizeof(*fi), &st) == 0) {
            for (uint32_t i = 0; i < fi->numConstructedFalcons && i < 64U; i++) {
                if (fi->table[i].registerBase == 0x848000U || fi->table[i].registerBase == 0x840000U) {
                    if (fi->table[i].ctxBufferSize) nvdec_ctx_sz = fi->table[i].ctxBufferSize;
                    break;
                }
            }
        }
        free(fi);
    }

    NvVideoAllocParamsLocal vpar = { (uint32_t)sizeof(NvVideoAllocParamsLocal), 0U, 0U };
    if (nvgpu_channel_create_ex(&ctx->rm, out_ch,
                                NV2080_ENGINE_TYPE_NVDEC0, NVCFB0_VIDEO_DECODER,
                                0U, &vpar, sizeof(vpar),
                                video_channel_promote_hook, &nvdec_ctx_sz) != 0) {
        return -1;
    }
    if (out_cls_eng_id) {
        typedef struct { uint32_t hObject, classEngineID, classID, engineID; } GetClsEngIdParams;
        GetClsEngIdParams ce = { out_ch->h_engine, 0, 0, 0 };
        *out_cls_eng_id = (nvgpu_rm_ctrl(&ctx->rm, out_ch->h_channel, 0x906F0101U, &ce, sizeof(ce), &st) == 0 && ce.classEngineID)
                          ? ce.classEngineID : (0x001F0000U | NVCFB0_VIDEO_DECODER);
    }
    return 0;
}

int nvgpu_ctx_create_nvenc_channel(NVGPUContext *ctx, NVGPUChannel *out_ch, uint32_t *out_cls_eng_id) {
    if (!ctx || !ctx->rm_ready || !out_ch) return -1;
    uint32_t st = 0;
    uint64_t nvenc_ctx_sz = 65536ULL;
    NvGetConstructedFalconInfoParams *fi = (NvGetConstructedFalconInfoParams *)calloc(1, sizeof(*fi));
    if (fi) {
        if (nvgpu_rm_ctrl(&ctx->rm, ctx->rm.h_subdevice, 0x208001B0U, fi, sizeof(*fi), &st) == 0) {
            for (uint32_t i = 0; i < fi->numConstructedFalcons && i < 64U; i++) {
                uint32_t rb = fi->table[i].registerBase;
                if (rb == 0x1c8000U || rb == 0x1c0000U || rb == 0x1c4000U || rb == 0x1cc000U) {
                    if (fi->table[i].ctxBufferSize) nvenc_ctx_sz = fi->table[i].ctxBufferSize;
                    break;
                }
            }
        }
        free(fi);
    }

    NvVideoAllocParamsLocal vpar = { (uint32_t)sizeof(NvVideoAllocParamsLocal), 0U, 0U };
    if (nvgpu_channel_create_ex(&ctx->rm, out_ch,
                                NV2080_ENGINE_TYPE_NVENC0, NVCFB7_VIDEO_ENCODER,
                                0U, &vpar, sizeof(vpar),
                                video_channel_promote_hook, &nvenc_ctx_sz) != 0) {
        return -1;
    }
    if (out_cls_eng_id) {
        typedef struct { uint32_t hObject, classEngineID, classID, engineID; } GetClsEngIdParams;
        GetClsEngIdParams ce = { out_ch->h_engine, 0, 0, 0 };
        *out_cls_eng_id = (nvgpu_rm_ctrl(&ctx->rm, out_ch->h_channel, 0x906F0101U, &ce, sizeof(ce), &st) == 0 && ce.classEngineID)
                          ? ce.classEngineID : (0x001F0000U | NVCFB7_VIDEO_ENCODER);
    }
    return 0;
}

int nvgpu_ctx_create_ofa_channel(NVGPUContext *ctx, NVGPUChannel *out_ch, uint32_t *out_cls_eng_id) {
    if (!ctx || !ctx->rm_ready || !out_ch) return -1;
    uint32_t st = 0;
    uint64_t ofa_ctx_sz = 65536ULL;
    NvGetConstructedFalconInfoParams *fi = (NvGetConstructedFalconInfoParams *)calloc(1, sizeof(*fi));
    if (fi) {
        if (nvgpu_rm_ctrl(&ctx->rm, ctx->rm.h_subdevice, 0x208001B0U, fi, sizeof(*fi), &st) == 0) {
            for (uint32_t i = 0; i < fi->numConstructedFalcons && i < 64U; i++) {
                uint32_t rb = fi->table[i].registerBase;
                if (rb == 0x1b0000U || rb == 0x1b8000U || rb == 0x800000U) {
                    if (fi->table[i].ctxBufferSize) ofa_ctx_sz = fi->table[i].ctxBufferSize;
                    break;
                }
            }
        }
        free(fi);
    }

    NvVideoAllocParamsLocal vpar = { (uint32_t)sizeof(NvVideoAllocParamsLocal), 0U, 0U };
    uint32_t ofa_cls = NVCFFA_VIDEO_OFA;
    int rc = nvgpu_channel_create_ex(&ctx->rm, out_ch,
                                     NV2080_ENGINE_TYPE_OFA0, ofa_cls,
                                     0U, &vpar, sizeof(vpar),
                                     video_channel_promote_hook, &ofa_ctx_sz);
    if (rc != 0) {
        ofa_cls = NVD1FA_VIDEO_OFA;
        rc = nvgpu_channel_create_ex(&ctx->rm, out_ch,
                                     NV2080_ENGINE_TYPE_OFA0, ofa_cls,
                                     0U, &vpar, sizeof(vpar),
                                     video_channel_promote_hook, &ofa_ctx_sz);
    }
    if (rc != 0) return -1;
    if (out_cls_eng_id) {
        typedef struct { uint32_t hObject, classEngineID, classID, engineID; } GetClsEngIdParams;
        GetClsEngIdParams ce = { out_ch->h_engine, 0, 0, 0 };
        *out_cls_eng_id = (nvgpu_rm_ctrl(&ctx->rm, out_ch->h_channel, 0x906F0101U, &ce, sizeof(ce), &st) == 0 && ce.classEngineID)
                          ? ce.classEngineID : (0x001F0000U | ofa_cls);
    }
    return 0;
}

NVGPUVkState **nvgpu_ctx_vk_state_slot(NVGPUContext *ctx) {
    return ctx ? &ctx->vk_state : NULL;
}
