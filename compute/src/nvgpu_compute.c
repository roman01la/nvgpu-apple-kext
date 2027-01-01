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
#define COMP_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_A 0x02E4U
#define COMP_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_B 0x02E8U
#define COMP_SET_SHADER_LOCAL_MEMORY_NON_THROTTLED_C 0x02ECU
#define COMP_SET_SHADER_LOCAL_MEMORY_A               0x0790U
#define COMP_SET_SHADER_LOCAL_MEMORY_B               0x0794U
#define COMP_SET_SHADER_LOCAL_MEMORY_WINDOW_A        0x07B0U
#define COMP_SET_SHADER_LOCAL_MEMORY_WINDOW_B        0x07B4U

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
    printf("[compute] BLACKWELL_COMPUTE_B (0xCEC0) online on GR0\n");
    return 0;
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
        nvgpu_channel_free_dma(&ctx->client, &ctx->gr_chan);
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

/* =========================================================================
 * Blackwell Hardware Video Engine Channel Helpers (for nvgpu_vk.c)
 * ========================================================================= */
#define NV2080_ENGINE_TYPE_NVDEC0   0x13U
#define NV2080_ENGINE_TYPE_NVENC0   0x1BU
#define NV2080_ENGINE_TYPE_OFA0     0x33U

#define NVCFB0_VIDEO_DECODER        0x0000CFB0U
#define NVCFB7_VIDEO_ENCODER        0x0000CFB7U
#define NVCFFA_VIDEO_OFA            0x0000CFFAU
#define NVD1FA_VIDEO_OFA            0x0000D1FAU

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
