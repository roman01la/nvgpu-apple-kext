/*
 * nvgpu_rm.c
 *
 * Standalone Blackwell (GB205 / RTX 5070) RM RPC client, 57-bit MMU v3
 * page table manager, GDDR7 VRAM allocator, GPFIFO channel + doorbell
 * submission, and Copy Engine (BLACKWELL_DMA_COPY_B, 0xCAB5) implementation.
 *
 * All wire layouts verified directly against open-gpu-kernel-modules 620.85.02.
 */

#include "nvgpu_rm.h"

#include <errno.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* =========================================================================
 * RM RPC Function IDs (rpc_global_enums.h, 620.85.02)
 * ========================================================================= */
#define RPC_FUNC_ALLOC_CHANNEL_DMA  6U
#define RPC_FUNC_FREE               10U
#define RPC_FUNC_GSP_RM_CONTROL     76U
#define RPC_FUNC_GSP_RM_ALLOC       103U

/* RM Control Command IDs */
#define CTRL_CMD_DMA_INVALIDATE_TLB          0x0080180CU
#define CTRL_CMD_DMA_SET_PAGE_DIRECTORY      0x00801813U
#define CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE  0x20801112U
#define CTRL_CMD_CE_GET_CE_PCE_MASK          0x20802A02U
#define CTRL_CMD_CE_GET_CAPS_V2              0x20802A03U
#define CTRL_CMD_CE_GET_FAULT_MTHDBUF_SIZE   0x20802A08U
#define CTRL_CMD_TSG_GPFIFO_SCHEDULE         0xA06C0101U
#define CTRL_CMD_TSG_BIND                    0xA06C0102U
#define CTRL_CMD_CH_GPFIFO_SCHEDULE          0xA06F0103U
#define CTRL_CMD_CH_BIND                     0xA06F0104U
#define CTRL_CMD_CH_GET_WORK_SUBMIT_TOKEN    0xC36F0108U

/* Blackwell BAR0 Doorbell (NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET + NV_VIRTUAL_FUNCTION_DOORBELL) */
#define REG_NV_VF_DOORBELL                   (0x00B80000U + 0x00030090U)

/* Copy Engine (BLACKWELL_DMA_COPY_B 0xCAB5 / NVC8B5) Methods */
#define CE_SET_OBJECT                        0x0000U
#define CE_SET_SEMAPHORE_A                   0x0240U
#define CE_SET_SEMAPHORE_B                   0x0244U
#define CE_SET_SEMAPHORE_PAYLOAD             0x0248U
#define CE_LAUNCH_DMA                        0x0300U
#define CE_OFFSET_IN_UPPER                   0x0400U
#define CE_OFFSET_IN_LOWER                   0x0404U
#define CE_OFFSET_OUT_UPPER                  0x0408U
#define CE_OFFSET_OUT_LOWER                  0x040CU
#define CE_PITCH_IN                          0x0410U
#define CE_PITCH_OUT                         0x0414U
#define CE_LINE_LENGTH_IN                    0x0418U
#define CE_LINE_COUNT                        0x041CU

/* =========================================================================
 * Exact 620.85.02 Wire Structs
 * ========================================================================= */
typedef struct RpcGspRmAllocV03 {
    uint32_t hClient;
    uint32_t hParent;
    uint32_t hObject;
    uint32_t hClass;
    uint32_t status;
    uint32_t paramsSize;
    uint32_t flags;
    uint8_t  reserved[4];
    uint8_t  params[];
} RpcGspRmAllocV03;
_Static_assert(sizeof(RpcGspRmAllocV03) == 32, "RpcGspRmAllocV03 must be 32 bytes");

typedef struct RpcGspRmControlV03 {
    uint32_t hClient;
    uint32_t hObject;
    uint32_t cmd;
    uint32_t status;
    uint32_t paramsSize;
    uint32_t rmapiRpcFlags;
    uint32_t rmctrlFlags;
    uint32_t rmctrlAccessRight;
    uint64_t reserved0;
    uint8_t  params[];
} RpcGspRmControlV03;
_Static_assert(sizeof(RpcGspRmControlV03) == 40, "RpcGspRmControlV03 must be 40 bytes");

typedef struct RpcFreeV03 {
    uint32_t hRoot;
    uint32_t hObjectParent;
    uint32_t hObjectOld;
    uint32_t status;
} RpcFreeV03;
_Static_assert(sizeof(RpcFreeV03) == 16, "RpcFreeV03 must be 16 bytes");

typedef struct NvMemoryDescParamsV18 {
    uint64_t base;
    uint64_t size;
    uint32_t addressSpace; /* 1=ADDR_SYSMEM, 2=ADDR_FBMEM */
    uint32_t cacheAttrib;  /* 0=NV_MEMORY_CACHED, 1=NV_MEMORY_UNCACHED */
} NvMemoryDescParamsV18;
_Static_assert(sizeof(NvMemoryDescParamsV18) == 24, "NvMemoryDescParamsV18 must be 24 bytes");

typedef struct NvChannelAllocParams {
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
    NvMemoryDescParamsV18 instanceMem;
    NvMemoryDescParamsV18 userdMem;
    NvMemoryDescParamsV18 ramfcMem;
    NvMemoryDescParamsV18 mthdbufMem;
    uint32_t hPhysChannelGroup;
    uint32_t internalFlags;
    NvMemoryDescParamsV18 errorNotifierMem;
    NvMemoryDescParamsV18 eccErrorNotifierMem;
    uint32_t ProcessID;
    uint32_t SubProcessID;
    uint32_t encryptIv[3];
    uint32_t decryptIv[3];
    uint32_t hmacNonce[8];
    uint32_t tpcConfigID;
    uint32_t pad1;
} NvChannelAllocParams;

typedef struct Nv0000AllocParams {
    uint32_t hClient;
    uint32_t processID;
    char     processName[100]; /* NV_PROC_NAME_MAX_LENGTH */
    uint32_t pad0;
    uint64_t pOsPidInfo;
} Nv0000AllocParams;

typedef struct Nv0080AllocParams {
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
} Nv0080AllocParams;

typedef struct Nv2080AllocParams {
    uint32_t subDeviceId;
} Nv2080AllocParams;

typedef struct NvVaspaceAllocParams {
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
} NvVaspaceAllocParams;

typedef struct NvChannelGroupAllocParams {
    uint32_t hObjectError;
    uint32_t hObjectEccError;
    uint32_t hVASpace;
    uint32_t engineType;
    uint8_t  bIsCallingContextVgpuPlugin;
    uint8_t  pad0[3];
    uint32_t reserved;
    uint32_t reserved2;
    uint32_t internalFlags;
} NvChannelGroupAllocParams;

typedef struct NvCtxshareAllocParams {
    uint32_t hVASpace;
    uint32_t flags;
    uint32_t subctxId;
    uint32_t reserved;
} NvCtxshareAllocParams;

typedef struct NvB0B5AllocParams {
    uint32_t version;
    uint32_t engineType;
} NvB0B5AllocParams;

typedef struct CtrlDmaSetPageDirParams {
    uint64_t physAddress;
    uint32_t numEntries;
    uint32_t flags;
    uint32_t hVASpace;
    uint32_t chId;
    uint32_t subDeviceId;
    uint32_t pasid;
} CtrlDmaSetPageDirParams;

typedef struct CtrlDmaInvalidateTlbParams {
    uint32_t hVASpace;
    uint32_t flags;
} CtrlDmaInvalidateTlbParams;

typedef struct CtrlGpfifoScheduleParams {
    uint8_t bEnable;
    uint8_t bSkipSubmit;
    uint8_t bSkipEnable;
} CtrlGpfifoScheduleParams;

typedef struct CtrlWorkSubmitTokenParams {
    uint32_t workSubmitToken;
} CtrlWorkSubmitTokenParams;

typedef struct CtrlCeFaultMthdBufSizeParams {
    uint32_t size;
} CtrlCeFaultMthdBufSizeParams;

typedef struct CtrlFifoDeviceEntry {
    uint32_t engineData[18];
    uint32_t pbdmaIds[2];
    uint32_t pbdmaFaultIds[2];
    uint32_t numPbdmas;
    char     engineName[16];
} CtrlFifoDeviceEntry;

typedef struct CtrlFifoGetDevInfoTableParams {
    uint32_t baseIndex;
    uint32_t numEntries;
    uint8_t  bMore;
    uint8_t  pad[3];
    CtrlFifoDeviceEntry entries[32];
} CtrlFifoGetDevInfoTableParams;

/* =========================================================================
 * Helpers
 * ========================================================================= */
static inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

static inline uint64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

static inline void bar0_wr32(NVGPUGsp *gsp, uint32_t off, uint32_t val) {
    __sync_synchronize();
    *(volatile uint32_t *)(gsp->bar0 + off) = val;
    __sync_synchronize();
}

static inline uint32_t bar0_rd32(NVGPUGsp *gsp, uint32_t off) {
    uint32_t v = *(volatile const uint32_t *)(gsp->bar0 + off);
    __sync_synchronize();
    return v;
}

static void vram_zero_pramin(NVGPUGsp *gsp, uint64_t vram_pa, uint64_t size) {
    uint32_t old_win = bar0_rd32(gsp, 0x10FD40U);
    uint64_t off = 0;
    while (off < size) {
        uint64_t cur = vram_pa + off;
        uint32_t win = (uint32_t)(cur >> 16);
        uint32_t woff = (uint32_t)(cur & 0xFFFFU);
        uint64_t chunk = 0x100000ULL - woff; /* PRAMIN is 1 MB (0x700000..0x7FFFFF) */
        if (chunk > size - off) chunk = size - off;
        bar0_wr32(gsp, 0x10FD40U, win);
        volatile uint32_t *dst = (volatile uint32_t *)(gsp->bar0 + 0x700000U + woff);
        for (uint64_t i = 0; i < chunk / 4ULL; i++) dst[i] = 0;
        off += chunk;
    }
    bar0_wr32(gsp, 0x10FD40U, old_win);
}

static void vram_write_pramin(NVGPUGsp *gsp, uint64_t vram_pa, const void *src, uint64_t size) {
    uint32_t old_win = bar0_rd32(gsp, 0x10FD40U);
    const uint32_t *s32 = (const uint32_t *)src;
    uint64_t off = 0;
    while (off < size) {
        uint64_t cur = vram_pa + off;
        uint32_t win = (uint32_t)(cur >> 16);
        uint32_t woff = (uint32_t)(cur & 0xFFFFU);
        uint64_t chunk = 0x100000ULL - woff;
        if (chunk > size - off) chunk = size - off;
        bar0_wr32(gsp, 0x10FD40U, win);
        volatile uint32_t *dst = (volatile uint32_t *)(gsp->bar0 + 0x700000U + woff);
        for (uint64_t i = 0; i < chunk / 4ULL; i++) dst[i] = s32[(off / 4ULL) + i];
        off += chunk;
    }
    bar0_wr32(gsp, 0x10FD40U, old_win);
}

static inline uint32_t next_handle(NVGPURm *rm) {
    return rm->next_handle++;
}

static int alloc_dma_zero(NVGPUClient *c, uint64_t size, NVGPUDMABuffer *out) {
    memset(out, 0, sizeof(*out));
    int rc = nvgpu_dma_alloc(c, size, NVGPU_DMA_DIR_INOUT, true, out);
    if (rc != 0) {
        fprintf(stderr, "[rm] nvgpu_dma_alloc(0x%llx) failed: 0x%x\n",
                (unsigned long long)size, rc);
        return rc;
    }
    if (out->info.num_segments != 1) {
        fprintf(stderr, "[rm] expected single contiguous DART segment, got %u\n",
                out->info.num_segments);
        nvgpu_dma_free(c, out);
        return -1;
    }
    memset(out->mapped_ptr, 0, out->mapped_size);
    return 0;
}

/* Pushbuffer method header (NVC46F_DMA_SEC_OP_INC_METHOD = 1 << 29, subch in bits 15:13) */
static inline uint32_t pb_hdr_incr(uint32_t subch, uint32_t method_bytes, uint32_t count) {
    return (1U << 29) | ((count & 0x1FFFU) << 16) | ((subch & 7U) << 13) | ((method_bytes >> 2) & 0xFFFU);
}

/* =========================================================================
 * Low-level GSP-RM RPC Wrappers
 * ========================================================================= */
uint32_t nvgpu_rm_next_handle(NVGPURm *rm) {
    return next_handle(rm);
}

int nvgpu_rm_alloc_for(NVGPURm *rm, uint32_t h_client, uint32_t h_parent, uint32_t h_object,
                       uint32_t h_class, void *params, uint32_t params_size,
                       uint32_t *out_status) {
    uint32_t total = (uint32_t)sizeof(RpcGspRmAllocV03) + params_size;
    uint8_t *buf = (uint8_t *)calloc(1, total);
    uint8_t *resp = (uint8_t *)calloc(1, total);
    if (!buf || !resp) { free(buf); free(resp); return -1; }

    RpcGspRmAllocV03 *req = (RpcGspRmAllocV03 *)buf;
    req->hClient    = h_client;
    req->hParent    = h_parent;
    req->hObject    = h_object;
    req->hClass     = h_class;
    req->paramsSize = params_size;
    req->flags      = 0;
    if (params && params_size > 0) {
        memcpy(req->params, params, params_size);
    }

    uint32_t out_len = 0, rpc_res = 0xFFFFFFFFU;
    int rc = nvgpu_gsp_rm_rpc(rm->gsp, RPC_FUNC_GSP_RM_ALLOC,
                              buf, total, resp, total, &out_len, &rpc_res, 10000);
    if (rc == 0 && out_len >= sizeof(RpcGspRmAllocV03)) {
        RpcGspRmAllocV03 *r = (RpcGspRmAllocV03 *)resp;
        uint32_t st = (rpc_res != 0) ? rpc_res : r->status;
        if (out_status) *out_status = st;
        if (st == 0 && params && params_size > 0 && out_len >= sizeof(RpcGspRmAllocV03) + params_size) {
            memcpy(params, r->params, params_size);
        }
        if (st != 0) rc = -1;
    } else {
        if (out_status) *out_status = rpc_res;
        rc = -1;
    }

    free(buf);
    free(resp);
    return rc;
}

int nvgpu_rm_alloc(NVGPURm *rm, uint32_t h_parent, uint32_t h_object,
                   uint32_t h_class, void *params, uint32_t params_size,
                   uint32_t *out_status) {
    return nvgpu_rm_alloc_for(rm, rm->h_client, h_parent, h_object, h_class, params, params_size, out_status);
}

int nvgpu_rm_ctrl_for(NVGPURm *rm, uint32_t h_client, uint32_t h_object, uint32_t cmd,
                      void *params, uint32_t params_size,
                      uint32_t *out_status) {
    uint32_t total = (uint32_t)sizeof(RpcGspRmControlV03) + params_size;
    uint8_t *buf = (uint8_t *)calloc(1, total);
    uint8_t *resp = (uint8_t *)calloc(1, total);
    if (!buf || !resp) { free(buf); free(resp); return -1; }

    RpcGspRmControlV03 *req = (RpcGspRmControlV03 *)buf;
    req->hClient    = h_client;
    req->hObject    = h_object;
    req->cmd        = cmd;
    req->paramsSize = params_size;
    if (params && params_size > 0) {
        memcpy(req->params, params, params_size);
    }

    uint32_t out_len = 0, rpc_res = 0xFFFFFFFFU;
    int rc = nvgpu_gsp_rm_rpc(rm->gsp, RPC_FUNC_GSP_RM_CONTROL,
                              buf, total, resp, total, &out_len, &rpc_res, 10000);
    if (rc == 0 && out_len >= sizeof(RpcGspRmControlV03)) {
        RpcGspRmControlV03 *r = (RpcGspRmControlV03 *)resp;
        uint32_t st = (rpc_res != 0) ? rpc_res : r->status;
        if (out_status) *out_status = st;
        if (st == 0 && params && params_size > 0 && out_len >= sizeof(RpcGspRmControlV03) + params_size) {
            memcpy(params, r->params, params_size);
        }
        if (st != 0) rc = -1;
    } else {
        if (out_status) *out_status = rpc_res;
        rc = -1;
    }

    free(buf);
    free(resp);
    return rc;
}

int nvgpu_rm_ctrl(NVGPURm *rm, uint32_t h_object, uint32_t cmd,
                  void *params, uint32_t params_size,
                  uint32_t *out_status) {
    return nvgpu_rm_ctrl_for(rm, rm->h_client, h_object, cmd, params, params_size, out_status);
}

int nvgpu_rm_free_for(NVGPURm *rm, uint32_t h_client, uint32_t h_parent, uint32_t h_object,
                      uint32_t *out_status) {
    RpcFreeV03 req = {
        .hRoot         = h_client,
        .hObjectParent = h_parent,
        .hObjectOld    = h_object,
        .status        = 0
    };
    RpcFreeV03 resp;
    memset(&resp, 0, sizeof(resp));
    uint32_t out_len = 0, rpc_res = 0xFFFFFFFFU;
    int rc = nvgpu_gsp_rm_rpc(rm->gsp, RPC_FUNC_FREE,
                              &req, sizeof(req), &resp, sizeof(resp),
                              &out_len, &rpc_res, 5000);
    uint32_t st = (rpc_res != 0) ? rpc_res : resp.status;
    if (out_status) *out_status = st;
    return (rc == 0 && st == 0) ? 0 : -1;
}

int nvgpu_rm_free(NVGPURm *rm, uint32_t h_parent, uint32_t h_object,
                  uint32_t *out_status) {
    return nvgpu_rm_free_for(rm, rm->h_client, h_parent, h_object, out_status);
}

/* =========================================================================
 * Blackwell 57-bit MMU v3 Page Table Manager (lives in DART Coherent Sysmem)
 *
 * Hierarchy (kern_gmmu_fmt_gh10x.c):
 *   PD4 [56:56]       -> 2 entries  x 8 B  (NV_MMU_VER3_PDE)
 *   PD3 [55:47]       -> 512 entries x 8 B (NV_MMU_VER3_PDE)
 *   PD2 [46:38]       -> 512 entries x 8 B (NV_MMU_VER3_PDE)
 *   PD1 [37:29]       -> 512 entries x 8 B (NV_MMU_VER3_PDE)
 *   PD0 [28:21]       -> 256 entries x 16 B (NV_MMU_VER3_DUAL_PDE, 4 KB)
 *       OR 2 MB PTE directly in PD0 (bit 0 = VALID = 1)!
 *   PT_4K [20:12]     -> 512 entries x 8 B (NV_MMU_VER3_PTE, 4 KB)
 *
 * PDE bits:
 *   bit 0     = 0 (IS_PTE = FALSE)
 *   bits 2:1  = APERTURE (1=VIDMEM, 2=SYS_COH)
 *   bits 5:3  = PCF (2 = VALID_CACHED_ATS_NOT_ALLOWED)
 *   bits 51:12 = phys_addr[51:12] (page-aligned)
 *
 * DUAL_PDE (16 bytes = { lo64, hi64 }):
 *   lo64: BIG page table (64K) — unused when mapping 4K pages (APERTURE_BIG=0)
 *   hi64: SMALL page table (4K):
 *     bits 2:1 (66:65)   = APERTURE_SMALL (2 = SYS_COH)
 *     bits 5:3 (69:67)   = PCF_SMALL (2 = VALID_CACHED_ATS_NOT_ALLOWED)
 *     bits 51:12 (115:76)= pt_phys[51:12]
 *   OR 2 MB Large Page PTE in lo64 (bit 0 = 1, hi64 = 0)!
 *
 * PTE bits (NV_MMU_VER3_PTE):
 *   bit 0     = 1 (VALID_TRUE)
 *   bits 2:1  = APERTURE (0=VIDMEM, 2=SYS_COH)
 *   bits 7:3  = PCF (0x10 = REGULAR_RW_ATOMIC_CACHED_ACD; or 0x18 = NO_ATOMIC_CACHED_ACD)
 *   bits 11:8 = KIND (0 = PITCH)
 *   bits 51:12 = phys_addr[51:12]
 * ========================================================================= */
static inline uint64_t mmu_make_pde_vidmem(uint64_t next_pa) {
    /* IS_PTE=0, APERTURE=1 (VIDMEM), PCF=2 (VALID_CACHED_ATS_NOT_ALLOWED) -> matches CE4 0x...012! */
    return (1ULL << 1) | (2ULL << 3) | (next_pa & 0x000FFFFFFFFFF000ULL);
}

static inline uint64_t mmu_make_pte_ex(uint64_t phys_addr, uint32_t aperture, uint8_t pte_kind) {
    /* VALID=1, APERTURE (0=VIDMEM, 2=SYS_COH), KIND=pte_kind[3:0] in bits 11:8
     * VIDMEM:        PCF=0x10 (REGULAR_RW_ATOMIC_CACHED_ACD -> cached in GPU L2!)
     * SYSMEM_CACHED: PCF=0x18 (REGULAR_RW_NO_ATOMIC_CACHED_ACD -> 48 MB GPU L2 cached, flushed per submit!)
     * SYSMEM_COH:    PCF=0x19 (REGULAR_RW_NO_ATOMIC_UNCACHED_ACD -> uncached for GPFIFO/semaphores) */
    uint64_t pcf;
    if (aperture == NVGPU_MMU_APERTURE_VIDMEM)
        pcf = 0x10ULL;
    else if (aperture == NVGPU_MMU_APERTURE_SYSMEM_CACHED)
        pcf = 0x18ULL;
    else
        pcf = 0x19ULL;
    return 1ULL |
           (((uint64_t)(aperture & 3U)) << 1) |
           ((pcf & 0x1FULL) << 3) |
           (((uint64_t)(pte_kind & 0xFU)) << 8) |
           (phys_addr & 0x000FFFFFFFFFF000ULL);
}

static inline uint64_t mmu_make_pte_sparse(void) {
    /* NV_MMU_VER3_PTE: VALID=0, PCF=0x01 (SPARSE: reads return 0, writes dropped) */
    return (1ULL << 3);
}

static inline uint32_t mmu_pa_to_idx(const NVGPUMmu *mmu, uint64_t pa) {
    return (uint32_t)((pa - mmu->pool_vram_pa) >> 12);
}

static void mmu_zero_vram(NVGPUMmu *mmu, uint64_t vram_pa, uint64_t size) {
    if (mmu->bar1_pool_cpu != NULL &&
        vram_pa >= mmu->pool_vram_pa &&
        size <= mmu->bar1_pool_size &&
        vram_pa - mmu->pool_vram_pa <= mmu->bar1_pool_size - size &&
        ((vram_pa | size) & 7ULL) == 0ULL) {
        volatile uint64_t *dst = (volatile uint64_t *)(mmu->bar1_pool_cpu + (vram_pa - mmu->pool_vram_pa));
        uint64_t n = size >> 3;
        for (uint64_t i = 0; i < n; i++)
            dst[i] = 0ULL;
        mmu->bar1_wc_dirty = true;
        return;
    }
    vram_zero_pramin(mmu->gsp, vram_pa, size);
}

static void mmu_write_vram(NVGPUMmu *mmu, uint64_t vram_pa, const void *src, uint64_t size) {
    if (mmu->bar1_pool_cpu != NULL &&
        vram_pa >= mmu->pool_vram_pa &&
        size <= mmu->bar1_pool_size &&
        vram_pa - mmu->pool_vram_pa <= mmu->bar1_pool_size - size &&
        ((vram_pa | size) & 7ULL) == 0ULL) {
        volatile uint64_t *dst = (volatile uint64_t *)(mmu->bar1_pool_cpu + (vram_pa - mmu->pool_vram_pa));
        const uint64_t *s64 = (const uint64_t *)src;
        uint64_t n = size >> 3;
        for (uint64_t i = 0; i < n; i++)
            dst[i] = s64[i];
        mmu->bar1_wc_dirty = true;
        return;
    }
    vram_write_pramin(mmu->gsp, vram_pa, src, size);
}

static void mmu_retire_page(NVGPUMmu *mmu, uint64_t pa) {
    if (!mmu || pa < mmu->pool_vram_pa) return;
    uint32_t idx = mmu_pa_to_idx(mmu, pa);
    if (idx == 0U || idx >= NVGPU_MMU_POOL_PAGES) return;
    if (mmu->pt4k_live) mmu->pt4k_live[idx] = 0U;
    if (mmu->retired_pages && mmu->retired_page_count < NVGPU_MMU_POOL_PAGES) {
        mmu->retired_pages[mmu->retired_page_count++] = idx;
    }
}

static void mmu_reclaim_retired(NVGPUMmu *mmu) {
    if (!mmu || !mmu->retired_pages || !mmu->free_pages) return;
    uint32_t cnt = mmu->retired_page_count;
    for (uint32_t i = 0; i < cnt; i++) {
        if (mmu->free_page_count < NVGPU_MMU_POOL_PAGES) {
            mmu->free_pages[mmu->free_page_count++] = mmu->retired_pages[i];
        }
    }
    mmu->retired_page_count = 0U;
}

void nvgpu_mmu_attach_bar1_pool(NVGPURm *rm, volatile uint8_t *bar1_va, uint64_t size) {
    if (!rm) return;
    if (bar1_va == NULL && rm->mmu.bar1_wc_dirty) {
        __sync_synchronize();
        if (rm->gsp && rm->gsp->bar0) (void)bar0_rd32(rm->gsp, 0x00000000U);
        rm->mmu.bar1_wc_dirty = false;
    }
    rm->mmu.bar1_pool_cpu  = bar1_va;
    rm->mmu.bar1_pool_size = (bar1_va != NULL) ? size : 0ULL;
}

static int mmu_alloc_page(NVGPUMmu *mmu, uint64_t **out_va, uint64_t *out_pa) {
    uint32_t idx = 0U;
    if (mmu->free_pages && mmu->free_page_count > 0U) {
        idx = mmu->free_pages[--mmu->free_page_count];
    } else {
        if (mmu->next_page >= NVGPU_MMU_POOL_PAGES) {
            fprintf(stderr, "[mmu] page table pool exhausted (%u pages)\n", NVGPU_MMU_POOL_PAGES);
            return -1;
        }
        idx = mmu->next_page++;
    }
    if (mmu->pt4k_live) mmu->pt4k_live[idx] = 0U;
    uint8_t *va = mmu->shadow_mem + (size_t)idx * 4096U;
    uint64_t pa = mmu->pool_vram_pa + (uint64_t)idx * 4096ULL;
    memset(va, 0, 4096U);
    mmu_zero_vram(mmu, pa, 4096U);
    *out_va = (uint64_t *)va;
    *out_pa = pa;
    return 0;
}

static uint64_t *mmu_pa_to_va(NVGPUMmu *mmu, uint64_t pa) {
    uint64_t off = pa - mmu->pool_vram_pa;
    return (uint64_t *)(mmu->shadow_mem + off);
}

static uint64_t mmu_va_to_pa(NVGPUMmu *mmu, const void *va) {
    uint64_t off = (uint64_t)((const uint8_t *)va - mmu->shadow_mem);
    return mmu->pool_vram_pa + off;
}

static int mmu_walk_or_alloc_pde(NVGPUMmu *mmu, uint64_t *table, uint32_t idx, uint64_t **out_next) {
    uint64_t e = table[idx];
    if (((e >> 1) & 3ULL) == 0ULL) {
        uint64_t *next_va = NULL;
        uint64_t next_pa = 0;
        if (mmu_alloc_page(mmu, &next_va, &next_pa) != 0) return -1;
        uint64_t pde = mmu_make_pde_vidmem(next_pa);
        table[idx] = pde;
        mmu_write_vram(mmu, mmu_va_to_pa(mmu, &table[idx]), &pde, 8ULL);
        *out_next = next_va;
        return 0;
    }
    uint64_t next_pa = e & 0x000FFFFFFFFFF000ULL;
    *out_next = mmu_pa_to_va(mmu, next_pa);
    return 0;
}

static int mmu_init(NVGPUMmu *mmu, NVGPURm *rm) {
    memset(mmu, 0, sizeof(*mmu));
    mmu->client = rm->client;
    mmu->gsp    = rm->gsp;
    uint64_t pool_bytes = (uint64_t)NVGPU_MMU_POOL_PAGES * 4096ULL;
    mmu->shadow_mem    = (uint8_t *)calloc(1, pool_bytes);
    mmu->pt4k_live     = (uint16_t *)calloc(NVGPU_MMU_POOL_PAGES, sizeof(uint16_t));
    mmu->free_pages    = (uint32_t *)calloc(NVGPU_MMU_POOL_PAGES, sizeof(uint32_t));
    mmu->retired_pages = (uint32_t *)calloc(NVGPU_MMU_POOL_PAGES, sizeof(uint32_t));
    if (!mmu->shadow_mem || !mmu->pt4k_live || !mmu->free_pages || !mmu->retired_pages) {
        free(mmu->retired_pages);
        free(mmu->free_pages);
        free(mmu->pt4k_live);
        free(mmu->shadow_mem);
        memset(mmu, 0, sizeof(*mmu));
        return -1;
    }
    mmu->pool_vram_pa = align_up(rm->vram_cursor, 2ULL * 1024ULL * 1024ULL);
    rm->vram_cursor   = mmu->pool_vram_pa + pool_bytes;
    if (mmu_alloc_page(mmu, &mmu->pd4_va, &mmu->pd4_pa) != 0) {
        free(mmu->retired_pages);
        free(mmu->free_pages);
        free(mmu->pt4k_live);
        free(mmu->shadow_mem);
        memset(mmu, 0, sizeof(*mmu));
        return -1;
    }
    /* Start GPU VAs at 256 MB (well above NULL & RM reserved low range) */
    mmu->next_gpu_va = 0x10000000ULL;
    return 0;
}

static void mmu_destroy(NVGPUMmu *mmu) {
    free(mmu->retired_pages);
    free(mmu->free_pages);
    free(mmu->pt4k_live);
    free(mmu->shadow_mem);
    memset(mmu, 0, sizeof(*mmu));
}

/* =========================================================================
 * Coalescing Free-List Range Allocator Helpers (shared by VRAM PA & GPU VA)
 * ========================================================================= */
static void freelist_insert(NVGPUVramRange **list_ptr, uint32_t *count, uint32_t *cap,
                            uint64_t base, uint64_t size) {
    if (size == 0) return;
    NVGPUVramRange *list = *list_ptr;
    /* Find sorted insertion position by base address */
    uint32_t idx = 0;
    while (idx < *count && list[idx].base < base) idx++;

    /* Try merge with previous */
    bool merged_prev = false;
    if (idx > 0 && list[idx - 1].base + list[idx - 1].size == base) {
        list[idx - 1].size += size;
        merged_prev = true;
    }
    /* Try merge with next */
    if (idx < *count && base + size == list[idx].base) {
        if (merged_prev) {
            list[idx - 1].size += list[idx].size;
            memmove(&list[idx], &list[idx + 1], (size_t)(*count - idx - 1) * sizeof(*list));
            (*count)--;
        } else {
            list[idx].base = base;
            list[idx].size += size;
        }
        return;
    }
    if (merged_prev) return;
    if (*count >= *cap) {
        uint32_t new_cap = (*cap == 0) ? NVGPU_INIT_FREE_BLOCKS : (*cap * 2U);
        NVGPUVramRange *nl = (NVGPUVramRange *)realloc(list, (size_t)new_cap * sizeof(*nl));
        if (!nl) return;
        *list_ptr = list = nl;
        *cap = new_cap;
    }
    memmove(&list[idx + 1], &list[idx], (size_t)(*count - idx) * sizeof(*list));
    list[idx].base = base;
    list[idx].size = size;
    (*count)++;
}

static bool freelist_alloc(NVGPUVramRange **list_ptr, uint32_t *count, uint32_t *cap,
                           uint64_t size, uint64_t align, uint64_t *out_base) {
    NVGPUVramRange *list = *list_ptr;
    int best_idx = -1;
    uint64_t best_waste = ~0ULL;
    uint64_t best_aligned = 0;
    for (uint32_t i = 0; i < *count; i++) {
        uint64_t start = align_up(list[i].base, align);
        uint64_t end   = list[i].base + list[i].size;
        if (start >= list[i].base && start + size <= end && start + size >= start) {
            uint64_t waste = list[i].size - size;
            if (waste < best_waste) {
                best_waste = waste;
                best_idx = (int)i;
                best_aligned = start;
                if (waste == 0) break;
            }
        }
    }
    if (best_idx < 0) return false;

    uint64_t orig_base = list[best_idx].base;
    uint64_t orig_end  = orig_base + list[best_idx].size;
    uint64_t prefix    = best_aligned - orig_base;
    uint64_t suffix    = orig_end - (best_aligned + size);

    /* Remove chosen block and re-insert prefix/suffix remainders */
    memmove(&list[best_idx], &list[best_idx + 1],
            (size_t)(*count - (uint32_t)best_idx - 1U) * sizeof(*list));
    (*count)--;
    if (prefix > 0) freelist_insert(list_ptr, count, cap, orig_base, prefix);
    if (suffix > 0) freelist_insert(list_ptr, count, cap, best_aligned + size, suffix);

    *out_base = best_aligned;
    return true;
}

uint64_t nvgpu_mmu_alloc_va(NVGPURm *rm, uint64_t size, uint64_t align_bytes) {
    if (align_bytes < 4096ULL) align_bytes = 4096ULL;
    uint64_t sz = align_up(size, 4096ULL);
    uint64_t va = 0;
    if (freelist_alloc(&rm->va_free_list, &rm->va_free_count, &rm->va_free_cap,
                       sz, align_bytes, &va)) {
        return va;
    }
    va = align_up(rm->mmu.next_gpu_va, align_bytes);
    if (va > rm->mmu.next_gpu_va) {
        freelist_insert(&rm->va_free_list, &rm->va_free_count, &rm->va_free_cap,
                        rm->mmu.next_gpu_va, va - rm->mmu.next_gpu_va);
    }
    rm->mmu.next_gpu_va = align_up(va + sz, 4096ULL);
    return va;
}

int nvgpu_mmu_reserve_va_fixed(NVGPURm *rm, uint64_t gpu_va, uint64_t size) {
    if (!rm || size == 0 || (gpu_va & 0xFFFULL) != 0ULL) return -1;
    uint64_t sz = align_up(size, 4096ULL);
    uint64_t end = gpu_va + sz;
    if (end <= gpu_va) return -1;

    /* Case 1: completely above bump cursor */
    if (gpu_va >= rm->mmu.next_gpu_va) {
        if (gpu_va > rm->mmu.next_gpu_va) {
            freelist_insert(&rm->va_free_list, &rm->va_free_count, &rm->va_free_cap,
                            rm->mmu.next_gpu_va, gpu_va - rm->mmu.next_gpu_va);
        }
        rm->mmu.next_gpu_va = end;
        return 0;
    }

    /* Case 2: contained inside a free-list entry */
    for (uint32_t i = 0; i < rm->va_free_count; i++) {
        uint64_t fbase = rm->va_free_list[i].base;
        uint64_t fend  = fbase + rm->va_free_list[i].size;
        if (gpu_va >= fbase && end <= fend) {
            uint64_t prefix = gpu_va - fbase;
            uint64_t suffix = fend - end;
            memmove(&rm->va_free_list[i], &rm->va_free_list[i + 1],
                    (size_t)(rm->va_free_count - i - 1U) * sizeof(rm->va_free_list[0]));
            rm->va_free_count--;
            if (prefix > 0) freelist_insert(&rm->va_free_list, &rm->va_free_count, &rm->va_free_cap, fbase, prefix);
            if (suffix > 0) freelist_insert(&rm->va_free_list, &rm->va_free_count, &rm->va_free_cap, end, suffix);
            return 0;
        }
    }

    /* Fixed VA may be outside bump range (e.g., high VA above 4 TB) - allow if non-overlapping */
    if (gpu_va >= (1ULL << 40)) {
        return 0;
    }
    return -1;
}

void nvgpu_mmu_free_va(NVGPURm *rm, uint64_t gpu_va, uint64_t size) {
    if (!rm || size == 0) return;
    if (gpu_va >= (1ULL << 40)) return; /* High fixed VA not managed by low free-list */
    freelist_insert(&rm->va_free_list, &rm->va_free_count, &rm->va_free_cap,
                    gpu_va & ~0xFFFULL, align_up(size, 4096ULL));
}

static bool mmu_rpc_tlb_enabled(void) {
    static int s_en = -1;
    if (s_en < 0) {
        const char *e = getenv("NVGPU_MMU_RPC_TLB");
        s_en = (e && e[0] == '1' && e[1] == '\0') ? 1 : 0;
    }
    return s_en != 0;
}

static int mmu_wait_tlb_idle(NVGPUGsp *gsp, uint32_t timeout_us) {
    const uint64_t timeout_ns = (uint64_t)timeout_us * 1000ULL;
    uint64_t start_ns = 0ULL;
    uint32_t iter = 0U;
    for (;;) {
        uint32_t v = bar0_rd32(gsp, 0xB830B0U);
        if ((v & 0x80000000U) == 0U) return 0;
        if ((++iter & 63U) == 0U) {
            struct timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            uint64_t now_ns = (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
            if (start_ns == 0ULL) {
                start_ns = now_ns;
            } else {
                uint64_t elapsed_ns = now_ns - start_ns;
                if (elapsed_ns >= timeout_ns) return -1;
                if (elapsed_ns >= 200000ULL) sched_yield();
            }
        }
    }
}

int nvgpu_mmu_invalidate_tlb(NVGPURm *rm) {
    if (!rm || !rm->gsp || !rm->gsp->bar0) return -1;
    /* Flush any pending WC BAR1 page-table writes to GDDR7 before HubMMU invalidation. */
    if (rm->mmu.bar1_wc_dirty) {
        __sync_synchronize();
        (void)bar0_rd32(rm->gsp, 0x00000000U);
        rm->mmu.bar1_wc_dirty = false;
    }

    int rc = 0;
    /* Hardware HubMMU TLB + PDE cache invalidate (NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE):
     * TRIGGER(31) | ACK_GLOBALLY(7) | SYS_MEMBAR(6) | ALL_PDB(1) | ALL_VA(0) = 0x800000C3U.
     * Matches open-gpu-kernel-modules kgmmuCommitTlbInvalidate_GB100/_TU102. */
    int hw_rc = mmu_wait_tlb_idle(rm->gsp, 5000U);
    if (hw_rc == 0) {
        bar0_wr32(rm->gsp, 0xB830B0U, 0x800000C3U);
        hw_rc = mmu_wait_tlb_idle(rm->gsp, 5000U);
    }

    if (hw_rc != 0 || mmu_rpc_tlb_enabled()) {
        if (hw_rc != 0) {
            static uint32_t s_tlb_warn = 0U;
            uint32_t wn = __atomic_fetch_add(&s_tlb_warn, 1U, __ATOMIC_RELAXED);
            if (wn < 5U || (wn % 100U) == 0U) {
                fprintf(stderr, "[mmu] HW HubMMU TLB invalidate timeout (count=%u), falling back to GSP RPC\n", wn + 1U);
            }
        }
        CtrlDmaInvalidateTlbParams p = {
            .hVASpace = rm->h_vaspace,
            .flags    = 1U /* ALL_TRUE */
        };
        uint32_t st = 0;
        rc = nvgpu_rm_ctrl(rm, rm->h_device, CTRL_CMD_DMA_INVALIDATE_TLB, &p, sizeof(p), &st);
        if (rc != 0) {
            fprintf(stderr, "[mmu] NV0080_CTRL_CMD_DMA_INVALIDATE_TLB failed: status=0x%x\n", st);
        }
    }
    mmu_reclaim_retired(&rm->mmu);
    __atomic_store_n(&rm->tlb_dirty, 0, __ATOMIC_RELEASE);
    rm->tlb_inv_count++;
    return rc;
}

void nvgpu_mmu_mark_tlb_dirty(NVGPURm *rm) {
    if (!rm) return;
    __atomic_store_n(&rm->tlb_dirty, 1, __ATOMIC_RELEASE);
}

bool nvgpu_mmu_is_tlb_dirty(const NVGPURm *rm) {
    return rm && __atomic_load_n(&rm->tlb_dirty, __ATOMIC_ACQUIRE) != 0;
}

int nvgpu_mmu_flush_tlb_if_dirty(NVGPURm *rm) {
    if (!rm || __atomic_load_n(&rm->tlb_dirty, __ATOMIC_ACQUIRE) == 0) return 0;
    return nvgpu_mmu_invalidate_tlb(rm);
}

static inline uint64_t mmu_make_big_pde_vidmem(uint64_t pt64k_pa) {
    /* NV_MMU_VER3_DUAL_PDE: IS_PTE=0, APERTURE_BIG=1 (VIDMEM), PCF_BIG=2, ADDRESS_BIG [51:8] */
    return (1ULL << 1) | (2ULL << 3) | (pt64k_pa & 0x000FFFFFFFFFFF00ULL);
}

static inline bool mmu_dpde_has_pt64k(uint64_t lo) {
    return (lo & 1ULL) == 0ULL && ((lo >> 1) & 3ULL) == 1ULL;
}

static inline bool mmu_dpde_has_pt4k(uint64_t hi) {
    return ((hi >> 1) & 3ULL) == 1ULL;
}

static bool mmu_big_page_enabled(void) {
    static int s_en = -1;
    if (s_en < 0) {
        const char *e = getenv("NVGPU_MMU_BIG_PAGE");
        s_en = (e && e[0] == '0' && e[1] == '\0') ? 0 : 1;
    }
    return s_en != 0;
}

static int mmu_alloc_pt64k(NVGPUMmu *mmu, uint64_t **out_va, uint64_t *out_pa) {
    if (mmu->pt64k_rem_slots == 0U) {
        uint64_t *pg_va = NULL;
        uint64_t pg_pa = 0;
        if (mmu_alloc_page(mmu, &pg_va, &pg_pa) != 0) return -1;
        mmu->pt64k_cur_va = pg_va;
        mmu->pt64k_cur_pa = pg_pa;
        mmu->pt64k_rem_slots = 16U; /* 16 x 256 B PT_64K tables per 4 KB page */
    }
    uint32_t slot = 16U - mmu->pt64k_rem_slots;
    mmu->pt64k_rem_slots--;
    *out_va = mmu->pt64k_cur_va + (size_t)slot * 32U;
    *out_pa = mmu->pt64k_cur_pa + (uint64_t)slot * 256ULL;
    return 0;
}

/* Ensure dpde[0] points to a 32-entry PT_64K big page table (caller guarantees !pt4k). */
static int mmu_ensure_pt64k(NVGPUMmu *mmu, uint64_t *dpde, uint64_t **out_pt64k) {
    if (mmu_dpde_has_pt64k(dpde[0])) {
        *out_pt64k = mmu_pa_to_va(mmu, dpde[0] & 0x000FFFFFFFFFFF00ULL);
        return 0;
    }

    uint64_t *pt64k = NULL;
    uint64_t pt_pa = 0;
    if (mmu_alloc_pt64k(mmu, &pt64k, &pt_pa) != 0) return -1;

    uint64_t old_lo = dpde[0];
    if ((old_lo & 1ULL) != 0ULL) {
        /* Preserve existing 2 MB mapping across all 32 x 64 KB pages */
        uint64_t base_pa = old_lo & 0x000FFFFFFFFFF000ULL;
        uint64_t attrs   = old_lo & ~0x000FFFFFFFFFF000ULL;
        for (uint32_t i = 0; i < 32U; i++) {
            pt64k[i] = attrs | ((base_pa + (uint64_t)i * 65536ULL) & 0x000FFFFFFFFFF000ULL);
        }
        mmu_write_vram(mmu, pt_pa, pt64k, 256ULL);
    } else if (old_lo == mmu_make_pte_sparse()) {
        for (uint32_t i = 0; i < 32U; i++) {
            pt64k[i] = mmu_make_pte_sparse();
        }
        mmu_write_vram(mmu, pt_pa, pt64k, 256ULL);
    }

    dpde[0] = mmu_make_big_pde_vidmem(pt_pa);
    dpde[1] = (2ULL << 3); /* PCF_SMALL = INVALID_ATS_NOT_ALLOWED */
    mmu_write_vram(mmu, mmu_va_to_pa(mmu, dpde), dpde, 16ULL);
    *out_pt64k = pt64k;
    return 0;
}

/* Split an existing 2 MB large-page PTE or PT_64K big-page table in dpde[0] into a 512-entry 4 KB PT in dpde[1]. */
static int mmu_ensure_pt4k(NVGPUMmu *mmu, uint64_t *dpde, uint64_t **out_pt4k) {
    if (mmu_dpde_has_pt4k(dpde[1])) {
        *out_pt4k = mmu_pa_to_va(mmu, dpde[1] & 0x000FFFFFFFFFF000ULL);
        return 0;
    }

    uint64_t *pt4k = NULL;
    uint64_t pt_pa = 0;
    if (mmu_alloc_page(mmu, &pt4k, &pt_pa) != 0) return -1;

    uint64_t old_lo = dpde[0];
    const uint64_t sparse = mmu_make_pte_sparse();
    uint16_t live = 0U;
    if (mmu_dpde_has_pt64k(old_lo)) {
        /* Expand existing 32 x 64 KB entries into 512 x 4 KB entries */
        const uint64_t *pt64k = mmu_pa_to_va(mmu, old_lo & 0x000FFFFFFFFFFF00ULL);
        bool any = false;
        for (uint32_t j = 0; j < 32U; j++) {
            uint64_t e = pt64k[j];
            if ((e & 1ULL) != 0ULL) {
                uint64_t base_pa = e & 0x000FFFFFFFFFF000ULL;
                uint64_t attrs   = e & ~0x000FFFFFFFFFF000ULL;
                for (uint32_t k = 0; k < 16U; k++) {
                    pt4k[j * 16U + k] = attrs | ((base_pa + (uint64_t)k * 4096ULL) & 0x000FFFFFFFFFF000ULL);
                }
                live += 16U;
                any = true;
            } else if (e == sparse) {
                for (uint32_t k = 0; k < 16U; k++) {
                    pt4k[j * 16U + k] = sparse;
                }
                live += 16U;
                any = true;
            }
        }
        if (any) mmu_write_vram(mmu, pt_pa, pt4k, 4096ULL);
    } else if ((old_lo & 1ULL) != 0ULL) {
        /* Preserve existing 2 MB mapping across all 512 x 4 KB pages */
        uint64_t base_pa = old_lo & 0x000FFFFFFFFFF000ULL;
        uint64_t attrs   = old_lo & ~0x000FFFFFFFFFF000ULL;
        for (uint32_t i = 0; i < 512U; i++) {
            pt4k[i] = attrs | ((base_pa + (uint64_t)i * 4096ULL) & 0x000FFFFFFFFFF000ULL);
        }
        live = 512U;
        mmu_write_vram(mmu, pt_pa, pt4k, 4096ULL);
    } else if (old_lo == sparse) {
        /* Preserve existing 2 MB sparse mapping across all 512 x 4 KB pages */
        for (uint32_t i = 0; i < 512U; i++) {
            pt4k[i] = sparse;
        }
        live = 512U;
        mmu_write_vram(mmu, pt_pa, pt4k, 4096ULL);
    }

    if (mmu->pt4k_live) mmu->pt4k_live[mmu_pa_to_idx(mmu, pt_pa)] = live;
    dpde[0] = (2ULL << 3); /* INVALID_ATS_NOT_ALLOWED */
    dpde[1] = mmu_make_pde_vidmem(pt_pa);
    mmu_write_vram(mmu, mmu_va_to_pa(mmu, dpde), dpde, 16ULL);
    *out_pt4k = pt4k;
    return 0;
}

int nvgpu_mmu_map_ex(NVGPURm *rm, uint64_t gpu_va, uint64_t phys_addr,
                     uint64_t size, uint32_t aperture, uint8_t pte_kind,
                     bool invalidate_tlb) {
    NVGPUMmu *mmu = &rm->mmu;
    uint64_t cur_va = gpu_va & ~0xFFFULL;
    uint64_t cur_pa = phys_addr & ~0xFFFULL;
    uint64_t rem = align_up(size + (gpu_va & 0xFFFULL), 4096ULL);
    const bool use_big = mmu_big_page_enabled();

    while (rem > 0) {
        uint32_t i4 = (uint32_t)((cur_va >> 56) & 0x1ULL);
        uint32_t i3 = (uint32_t)((cur_va >> 47) & 0x1FFULL);
        uint32_t i2 = (uint32_t)((cur_va >> 38) & 0x1FFULL);
        uint32_t i1 = (uint32_t)((cur_va >> 29) & 0x1FFULL);
        uint32_t i0 = (uint32_t)((cur_va >> 21) & 0xFFULL);

        uint64_t *pd3 = NULL, *pd2 = NULL, *pd1 = NULL, *pd0 = NULL;
        if (mmu_walk_or_alloc_pde(mmu, mmu->pd4_va, i4, &pd3) != 0) return -1;
        if (mmu_walk_or_alloc_pde(mmu, pd3, i3, &pd2) != 0) return -1;
        if (mmu_walk_or_alloc_pde(mmu, pd2, i2, &pd1) != 0) return -1;
        if (mmu_walk_or_alloc_pde(mmu, pd1, i1, &pd0) != 0) return -1;

        /* Dual-PDE entry is 16 bytes (2 qwords: lo = big-PT/2M-PTE, hi = small-PT) */
        uint64_t *dpde = &pd0[i0 * 2U];

        /* Use 2 MB large page PTE directly in PD0 when aligned and >= 2 MB remaining */
        const uint64_t page2m = 2ULL * 1024ULL * 1024ULL;
        const uint64_t page64k = 65536ULL;
        if (rem >= page2m && (cur_va & (page2m - 1ULL)) == 0 && (cur_pa & (page2m - 1ULL)) == 0) {
            uint64_t old_pt4k_pa = mmu_dpde_has_pt4k(dpde[1])
                                   ? (dpde[1] & 0x000FFFFFFFFFF000ULL) : 0ULL;
            dpde[0] = mmu_make_pte_ex(cur_pa, aperture, pte_kind);
            dpde[1] = 0;
            mmu_write_vram(mmu, mmu_va_to_pa(mmu, dpde), dpde, 16ULL);
            if (old_pt4k_pa != 0ULL) {
                mmu_retire_page(mmu, old_pt4k_pa);
                rm->pt4k_reclaim_count++;
            }
            rm->mmu_2m_count++;
            cur_va += page2m;
            cur_pa += page2m;
            rem    -= page2m;
            continue;
        }

        /* Use 64 KB big-page PTE via PT_64K (dpde[0]) when aligned and >= 64 KB remaining */
        if (use_big && !mmu_dpde_has_pt4k(dpde[1]) &&
            rem >= page64k && (cur_va & (page64k - 1ULL)) == 0 && (cur_pa & (page64k - 1ULL)) == 0) {
            uint64_t *pt64k = NULL;
            if (mmu_ensure_pt64k(mmu, dpde, &pt64k) != 0) return -1;

            uint32_t pti64 = (uint32_t)((cur_va >> 16) & 0x1FULL);
            uint32_t pti64_start = pti64;
            while (rem >= page64k && (cur_pa & (page64k - 1ULL)) == 0 && pti64 < 32U) {
                pt64k[pti64] = mmu_make_pte_ex(cur_pa, aperture, pte_kind);
                cur_va += page64k;
                cur_pa += page64k;
                rem    -= page64k;
                pti64++;
            }
            rm->mmu_64k_count += (uint64_t)(pti64 - pti64_start);
            mmu_write_vram(mmu, mmu_va_to_pa(mmu, &pt64k[pti64_start]),
                           &pt64k[pti64_start], (uint64_t)(pti64 - pti64_start) * 8ULL);
            continue;
        }

        /* Otherwise map 4 KB pages via SMALL page table (dpde[1]) */
        uint64_t *pt4k = NULL;
        if (mmu_ensure_pt4k(mmu, dpde, &pt4k) != 0) return -1;
        uint64_t pt4k_pa = dpde[1] & 0x000FFFFFFFFFF000ULL;
        uint16_t *live = mmu->pt4k_live ? &mmu->pt4k_live[mmu_pa_to_idx(mmu, pt4k_pa)] : NULL;

        uint32_t pti = (uint32_t)((cur_va >> 12) & 0x1FFULL);
        uint32_t pti_start = pti;
        while (rem > 0 && pti < 512U) {
            uint64_t old = pt4k[pti];
            uint64_t nw  = mmu_make_pte_ex(cur_pa, aperture, pte_kind);
            if (live && old == 0ULL && nw != 0ULL) (*live)++;
            pt4k[pti] = nw;
            cur_va += 4096ULL;
            cur_pa += 4096ULL;
            rem    -= 4096ULL;
            pti++;
        }
        rm->mmu_4k_count += (uint64_t)(pti - pti_start);
        mmu_write_vram(mmu, mmu_va_to_pa(mmu, &pt4k[pti_start]),
                       &pt4k[pti_start], (uint64_t)(pti - pti_start) * 8ULL);
    }

    __sync_synchronize();
    if (invalidate_tlb) {
        return nvgpu_mmu_invalidate_tlb(rm);
    }
    return 0;
}

int nvgpu_mmu_map(NVGPURm *rm, uint64_t gpu_va, uint64_t phys_addr,
                  uint64_t size, uint32_t aperture, bool invalidate_tlb) {
    return nvgpu_mmu_map_ex(rm, gpu_va, phys_addr, size, aperture, 0U, invalidate_tlb);
}

void nvgpu_mmu_get_page_stats(NVGPURm *rm, uint64_t *pages_2m, uint64_t *pages_4k) {
    if (pages_2m) *pages_2m = rm ? rm->mmu_2m_count : 0ULL;
    if (pages_4k) *pages_4k = rm ? rm->mmu_4k_count : 0ULL;
}

void nvgpu_mmu_get_page_stats_ex(NVGPURm *rm, uint64_t *pages_2m, uint64_t *pages_64k, uint64_t *pages_4k) {
    if (pages_2m)  *pages_2m  = rm ? rm->mmu_2m_count  : 0ULL;
    if (pages_64k) *pages_64k = rm ? rm->mmu_64k_count : 0ULL;
    if (pages_4k)  *pages_4k  = rm ? rm->mmu_4k_count  : 0ULL;
}

int nvgpu_mmu_map_sparse(NVGPURm *rm, uint64_t gpu_va, uint64_t size, bool invalidate_tlb) {
    NVGPUMmu *mmu = &rm->mmu;
    uint64_t cur_va = gpu_va & ~0xFFFULL;
    uint64_t rem = align_up(size + (gpu_va & 0xFFFULL), 4096ULL);
    const uint64_t page2m = 2ULL * 1024ULL * 1024ULL;
    const uint64_t page64k = 65536ULL;
    const uint64_t sparse_pte = mmu_make_pte_sparse();
    const bool use_big = mmu_big_page_enabled();

    while (rem > 0) {
        uint32_t i4 = (uint32_t)((cur_va >> 56) & 0x1ULL);
        uint32_t i3 = (uint32_t)((cur_va >> 47) & 0x1FFULL);
        uint32_t i2 = (uint32_t)((cur_va >> 38) & 0x1FFULL);
        uint32_t i1 = (uint32_t)((cur_va >> 29) & 0x1FFULL);
        uint32_t i0 = (uint32_t)((cur_va >> 21) & 0xFFULL);

        uint64_t *pd3 = NULL, *pd2 = NULL, *pd1 = NULL, *pd0 = NULL;
        if (mmu_walk_or_alloc_pde(mmu, mmu->pd4_va, i4, &pd3) != 0) return -1;
        if (mmu_walk_or_alloc_pde(mmu, pd3, i3, &pd2) != 0) return -1;
        if (mmu_walk_or_alloc_pde(mmu, pd2, i2, &pd1) != 0) return -1;
        if (mmu_walk_or_alloc_pde(mmu, pd1, i1, &pd0) != 0) return -1;

        uint64_t *dpde = &pd0[i0 * 2U];
        if (rem >= page2m && (cur_va & (page2m - 1ULL)) == 0) {
            uint64_t old_pt4k_pa = mmu_dpde_has_pt4k(dpde[1])
                                   ? (dpde[1] & 0x000FFFFFFFFFF000ULL) : 0ULL;
            dpde[0] = sparse_pte;
            dpde[1] = 0;
            mmu_write_vram(mmu, mmu_va_to_pa(mmu, dpde), dpde, 16ULL);
            if (old_pt4k_pa != 0ULL) {
                mmu_retire_page(mmu, old_pt4k_pa);
                rm->pt4k_reclaim_count++;
            }
            cur_va += page2m;
            rem    -= page2m;
            continue;
        }

        if (use_big && !mmu_dpde_has_pt4k(dpde[1]) &&
            rem >= page64k && (cur_va & (page64k - 1ULL)) == 0) {
            uint64_t *pt64k = NULL;
            if (mmu_ensure_pt64k(mmu, dpde, &pt64k) != 0) return -1;

            uint32_t pti64 = (uint32_t)((cur_va >> 16) & 0x1FULL);
            uint32_t pti64_start = pti64;
            while (rem >= page64k && pti64 < 32U) {
                pt64k[pti64] = sparse_pte;
                cur_va += page64k;
                rem    -= page64k;
                pti64++;
            }
            mmu_write_vram(mmu, mmu_va_to_pa(mmu, &pt64k[pti64_start]),
                           &pt64k[pti64_start], (uint64_t)(pti64 - pti64_start) * 8ULL);
            continue;
        }

        uint64_t *pt4k = NULL;
        if (mmu_ensure_pt4k(mmu, dpde, &pt4k) != 0) return -1;
        uint64_t pt4k_pa = dpde[1] & 0x000FFFFFFFFFF000ULL;
        uint16_t *live = mmu->pt4k_live ? &mmu->pt4k_live[mmu_pa_to_idx(mmu, pt4k_pa)] : NULL;

        uint32_t pti = (uint32_t)((cur_va >> 12) & 0x1FFULL);
        uint32_t pti_start = pti;
        while (rem > 0 && pti < 512U) {
            if (live && pt4k[pti] == 0ULL && sparse_pte != 0ULL) (*live)++;
            pt4k[pti] = sparse_pte;
            cur_va += 4096ULL;
            rem    -= 4096ULL;
            pti++;
        }
        mmu_write_vram(mmu, mmu_va_to_pa(mmu, &pt4k[pti_start]),
                       &pt4k[pti_start], (uint64_t)(pti - pti_start) * 8ULL);
    }

    __sync_synchronize();
    if (invalidate_tlb) {
        return nvgpu_mmu_invalidate_tlb(rm);
    }
    return 0;
}

int nvgpu_mmu_unmap(NVGPURm *rm, uint64_t gpu_va, uint64_t size, bool invalidate_tlb) {
    NVGPUMmu *mmu = &rm->mmu;
    uint64_t cur_va = gpu_va & ~0xFFFULL;
    uint64_t rem = align_up(size + (gpu_va & 0xFFFULL), 4096ULL);
    const uint64_t page2m  = 2ULL * 1024ULL * 1024ULL;
    const uint64_t page64k = 65536ULL;

    while (rem > 0) {
        uint32_t i4 = (uint32_t)((cur_va >> 56) & 0x1ULL);
        uint32_t i3 = (uint32_t)((cur_va >> 47) & 0x1FFULL);
        uint32_t i2 = (uint32_t)((cur_va >> 38) & 0x1FFULL);
        uint32_t i1 = (uint32_t)((cur_va >> 29) & 0x1FFULL);
        uint32_t i0 = (uint32_t)((cur_va >> 21) & 0xFFULL);

        uint64_t e4 = mmu->pd4_va[i4];
        if (((e4 >> 1) & 3ULL) == 0ULL) {
            uint64_t span = (1ULL << 56);
            uint64_t step = span - (cur_va & (span - 1ULL));
            if (step >= rem) break;
            cur_va += step; rem -= step;
            continue;
        }
        uint64_t *pd3 = mmu_pa_to_va(mmu, e4 & 0x000FFFFFFFFFF000ULL);
        uint64_t e3 = pd3[i3];
        if (((e3 >> 1) & 3ULL) == 0ULL) {
            uint64_t span = (1ULL << 47);
            uint64_t step = span - (cur_va & (span - 1ULL));
            if (step >= rem) break;
            cur_va += step; rem -= step;
            continue;
        }
        uint64_t *pd2 = mmu_pa_to_va(mmu, e3 & 0x000FFFFFFFFFF000ULL);
        uint64_t e2 = pd2[i2];
        if (((e2 >> 1) & 3ULL) == 0ULL) {
            uint64_t span = (1ULL << 38);
            uint64_t step = span - (cur_va & (span - 1ULL));
            if (step >= rem) break;
            cur_va += step; rem -= step;
            continue;
        }
        uint64_t *pd1 = mmu_pa_to_va(mmu, e2 & 0x000FFFFFFFFFF000ULL);
        uint64_t e1 = pd1[i1];
        if (((e1 >> 1) & 3ULL) == 0ULL) {
            uint64_t span = (1ULL << 29);
            uint64_t step = span - (cur_va & (span - 1ULL));
            if (step >= rem) break;
            cur_va += step; rem -= step;
            continue;
        }
        uint64_t *pd0 = mmu_pa_to_va(mmu, e1 & 0x000FFFFFFFFFF000ULL);

        uint64_t *dpde = &pd0[i0 * 2U];
        /* Check if mapped as a 2 MB large page PTE (valid or sparse) directly in dpde[0] */
        if (((dpde[0] & 1ULL) != 0ULL || dpde[0] == mmu_make_pte_sparse()) &&
            !mmu_dpde_has_pt4k(dpde[1])) {
            if ((cur_va & (page2m - 1ULL)) == 0 && rem >= page2m) {
                dpde[0] = 0;
                dpde[1] = 0;
                mmu_write_vram(mmu, mmu_va_to_pa(mmu, dpde), dpde, 16ULL);
                cur_va += page2m;
                rem    -= page2m;
                continue;
            }
            /* Partial unmap inside a 2 MB large page: split to 4 KB PT first */
            uint64_t *pt4k = NULL;
            if (mmu_ensure_pt4k(mmu, dpde, &pt4k) != 0) return -1;
        }
        /* Check if mapped via PT_64K big page table in dpde[0] */
        if (mmu_dpde_has_pt64k(dpde[0]) && !mmu_dpde_has_pt4k(dpde[1])) {
            if ((cur_va & (page64k - 1ULL)) == 0 && rem >= page64k) {
                uint64_t *pt64k = mmu_pa_to_va(mmu, dpde[0] & 0x000FFFFFFFFFFF00ULL);
                uint32_t pti64 = (uint32_t)((cur_va >> 16) & 0x1FULL);
                uint32_t first_dirty = 32U, last_dirty = 0U;
                while (rem >= page64k && pti64 < 32U) {
                    if (pt64k[pti64] != 0ULL) {
                        pt64k[pti64] = 0ULL;
                        if (pti64 < first_dirty) first_dirty = pti64;
                        last_dirty = pti64;
                    }
                    cur_va += page64k;
                    rem    -= page64k;
                    pti64++;
                }
                if (first_dirty <= last_dirty) {
                    mmu_write_vram(mmu, mmu_va_to_pa(mmu, &pt64k[first_dirty]),
                                   &pt64k[first_dirty], (uint64_t)(last_dirty - first_dirty + 1U) * 8ULL);
                }
                continue;
            }
            /* Sub-64 KB unmap inside a PT_64K slot: split to 4 KB PT first */
            uint64_t *pt4k = NULL;
            if (mmu_ensure_pt4k(mmu, dpde, &pt4k) != 0) return -1;
        }
        /* Otherwise clear 4 KB PTEs in small PT */
        if (mmu_dpde_has_pt4k(dpde[1])) {
            uint64_t pt4k_pa = dpde[1] & 0x000FFFFFFFFFF000ULL;
            uint64_t *pt4k = mmu_pa_to_va(mmu, pt4k_pa);
            uint16_t *live = mmu->pt4k_live ? &mmu->pt4k_live[mmu_pa_to_idx(mmu, pt4k_pa)] : NULL;
            uint32_t pti = (uint32_t)((cur_va >> 12) & 0x1FFULL);
            uint32_t first_dirty = 512U, last_dirty = 0U;
            while (rem > 0 && pti < 512U) {
                if (pt4k[pti] != 0ULL) {
                    pt4k[pti] = 0ULL;
                    if (live && *live > 0U) (*live)--;
                    if (pti < first_dirty) first_dirty = pti;
                    last_dirty = pti;
                }
                cur_va += 4096ULL;
                rem    -= 4096ULL;
                pti++;
            }
            if (live && *live == 0U) {
                dpde[0] = 0ULL;
                dpde[1] = 0ULL;
                mmu_write_vram(mmu, mmu_va_to_pa(mmu, dpde), dpde, 16ULL);
                mmu_retire_page(mmu, pt4k_pa);
                rm->pt4k_reclaim_count++;
            } else if (first_dirty <= last_dirty) {
                mmu_write_vram(mmu, mmu_va_to_pa(mmu, &pt4k[first_dirty]),
                               &pt4k[first_dirty], (uint64_t)(last_dirty - first_dirty + 1U) * 8ULL);
            }
        } else {
            uint64_t step = page2m - (cur_va & (page2m - 1ULL));
            if (step >= rem) break;
            cur_va += step;
            rem    -= step;
        }
    }
    __sync_synchronize();
    if (invalidate_tlb) {
        return nvgpu_mmu_invalidate_tlb(rm);
    }
    return 0;
}

int nvgpu_mmu_get_pdes(NVGPURm *rm, uint64_t gpu_va, uint64_t out_pa[4]) {
    NVGPUMmu *mmu = &rm->mmu;
    uint32_t i4 = (uint32_t)((gpu_va >> 56) & 0x1ULL);
    uint32_t i3 = (uint32_t)((gpu_va >> 47) & 0x1FFULL);
    uint32_t i2 = (uint32_t)((gpu_va >> 38) & 0x1FFULL);
    uint64_t *pd3 = NULL, *pd2 = NULL, *pd1 = NULL;
    if (mmu_walk_or_alloc_pde(mmu, mmu->pd4_va, i4, &pd3) != 0) return -1;
    if (mmu_walk_or_alloc_pde(mmu, pd3, i3, &pd2) != 0) return -1;
    if (mmu_walk_or_alloc_pde(mmu, pd2, i2, &pd1) != 0) return -1;
    out_pa[0] = mmu->pd4_pa;
    out_pa[1] = mmu_va_to_pa(mmu, pd3);
    out_pa[2] = mmu_va_to_pa(mmu, pd2);
    out_pa[3] = mmu_va_to_pa(mmu, pd1);
    return 0;
}

void nvgpu_vram_zero(NVGPURm *rm, uint64_t vram_pa, uint64_t size) {
    vram_zero_pramin(rm->gsp, vram_pa, size);
}

/* =========================================================================
 * GDDR7 VRAM Allocator (Coalescing Free-List + Bump Fallback on FB Region 0)
 * ========================================================================= */
int nvgpu_vram_alloc_phys(NVGPURm *rm, uint64_t size, uint64_t align, uint64_t *out_phys) {
    if (!rm || size == 0 || !out_phys) return -1;
    if (align < 4096ULL) align = 4096ULL;
    uint64_t sz = align_up(size, 4096ULL);

    uint64_t phys = 0;
    bool from_freelist = freelist_alloc(&rm->vram_free_list, &rm->vram_free_count,
                                        &rm->vram_free_cap, sz, align, &phys);
    if (!from_freelist) {
        phys = align_up(rm->vram_cursor, align);
        if (phys + sz - 1ULL > rm->vram_limit) {
            fprintf(stderr, "[vram] out of GDDR7 VRAM (req=%llu B, avail=%llu B)\n",
                    (unsigned long long)sz,
                    (unsigned long long)(rm->vram_limit - rm->vram_cursor + 1ULL));
            return -1;
        }
        /* Return alignment gap to free-list so zero VRAM is wasted */
        if (phys > rm->vram_cursor) {
            freelist_insert(&rm->vram_free_list, &rm->vram_free_count, &rm->vram_free_cap,
                            rm->vram_cursor, phys - rm->vram_cursor);
        }
        rm->vram_cursor = phys + sz;
    }
    rm->vram_used_bytes += sz;
    rm->vram_active_count++;
    *out_phys = phys;
    return 0;
}

void nvgpu_vram_free_phys(NVGPURm *rm, uint64_t phys, uint64_t size) {
    if (!rm || size == 0) return;
    uint64_t sz = align_up(size, 4096ULL);
    freelist_insert(&rm->vram_free_list, &rm->vram_free_count, &rm->vram_free_cap, phys, sz);
    if (rm->vram_used_bytes >= sz) rm->vram_used_bytes -= sz;
    if (rm->vram_active_count > 0) rm->vram_active_count--;
}

int nvgpu_vram_alloc(NVGPURm *rm, uint64_t size, uint64_t align,
                     uint64_t *out_phys, uint64_t *out_gpu_va) {
    if (size == 0) return -1;
    if (align < 65536ULL) align = 65536ULL; /* 64 KB default alignment */
    uint64_t sz = align_up(size, 4096ULL);
    if (sz >= (2ULL << 20) && align < (2ULL << 20)) align = (2ULL << 20);

    uint64_t phys = 0;
    if (nvgpu_vram_alloc_phys(rm, sz, align, &phys) != 0) return -1;

    uint64_t gpu_va = nvgpu_mmu_alloc_va(rm, sz, align);
    if (nvgpu_mmu_map(rm, gpu_va, phys, sz, NVGPU_MMU_APERTURE_VIDMEM, true) != 0) {
        nvgpu_vram_free_phys(rm, phys, sz);
        nvgpu_mmu_free_va(rm, gpu_va, sz);
        return -1;
    }

    /* Track active allocation in dynamically growing table for nvgpu_vram_free() */
    uint32_t slot = rm->vram_allocs_cap;
    for (uint32_t i = 0; i < rm->vram_allocs_cap; i++) {
        if (!rm->vram_allocs[i].in_use) { slot = i; break; }
    }
    if (slot == rm->vram_allocs_cap) {
        uint32_t new_cap = (rm->vram_allocs_cap == 0) ? NVGPU_INIT_VRAM_ALLOCS : (rm->vram_allocs_cap * 2U);
        NVGPUVramAlloc *na = (NVGPUVramAlloc *)realloc(rm->vram_allocs, (size_t)new_cap * sizeof(*na));
        if (!na) {
            nvgpu_mmu_unmap(rm, gpu_va, sz, true);
            nvgpu_vram_free_phys(rm, phys, sz);
            nvgpu_mmu_free_va(rm, gpu_va, sz);
            return -1;
        }
        memset(&na[rm->vram_allocs_cap], 0, (size_t)(new_cap - rm->vram_allocs_cap) * sizeof(*na));
        rm->vram_allocs = na;
        slot = rm->vram_allocs_cap;
        rm->vram_allocs_cap = new_cap;
    }
    rm->vram_allocs[slot] = (NVGPUVramAlloc){
        .gpu_va = gpu_va, .phys = phys, .size = sz, .in_use = true
    };

    if (out_phys) *out_phys = phys;
    if (out_gpu_va) *out_gpu_va = gpu_va;
    return 0;
}

int nvgpu_vram_free(NVGPURm *rm, uint64_t gpu_va) {
    if (!rm || gpu_va == 0) return -1;
    for (uint32_t i = 0; i < rm->vram_allocs_cap; i++) {
        if (rm->vram_allocs[i].in_use && rm->vram_allocs[i].gpu_va == gpu_va) {
            uint64_t phys = rm->vram_allocs[i].phys;
            uint64_t sz   = rm->vram_allocs[i].size;
            rm->vram_allocs[i].in_use = false;
            nvgpu_mmu_unmap(rm, gpu_va, sz, true);
            nvgpu_vram_free_phys(rm, phys, sz);
            nvgpu_mmu_free_va(rm, gpu_va, sz);
            return 0;
        }
    }
    return -1;
}

/* =========================================================================
 * GPFIFO Channel + Engine Creation / Submission
 * ========================================================================= */
int nvgpu_channel_create_ex(NVGPURm *rm, NVGPUChannel *ch,
                            uint32_t engine_type, uint32_t engine_class,
                            uint32_t subctx_flags,
                            const void *engine_alloc_params, uint32_t engine_params_size,
                            NVGPUChannelPostEngineFn post_engine_cb, void *post_engine_ctx) {
    memset(ch, 0, sizeof(*ch));
    ch->engine_type  = engine_type;
    ch->engine_class = engine_class;

    /* 1. Allocate TSG (KEPLER_CHANNEL_GROUP_A) */
    ch->h_tsg = next_handle(rm);
    NvChannelGroupAllocParams tsg_p;
    memset(&tsg_p, 0, sizeof(tsg_p));
    tsg_p.hVASpace   = (engine_type == NV2080_ENGINE_TYPE_GRAPHICS) ? 0U : rm->h_vaspace;
    tsg_p.engineType = engine_type;
    uint32_t st = 0;
    if (nvgpu_rm_alloc(rm, rm->h_device, ch->h_tsg, KEPLER_CHANNEL_GROUP_A,
                       &tsg_p, sizeof(tsg_p), &st) != 0) {
        fprintf(stderr, "[ch] KEPLER_CHANNEL_GROUP_A alloc failed: status=0x%x\n", st);
        return -1;
    }

    /* 2. Allocate Context Share / Subcontext (FERMI_CONTEXT_SHARE_A) */
    ch->h_ctxshare = next_handle(rm);
    NvCtxshareAllocParams cs_p;
    memset(&cs_p, 0, sizeof(cs_p));
    cs_p.hVASpace = rm->h_vaspace;
    cs_p.flags    = subctx_flags; /* 0=SYNC, 1=ASYNC */
    if (nvgpu_rm_alloc(rm, ch->h_tsg, ch->h_ctxshare, FERMI_CONTEXT_SHARE_A,
                       &cs_p, sizeof(cs_p), &st) != 0) {
        fprintf(stderr, "[ch] FERMI_CONTEXT_SHARE_A alloc failed: status=0x%x\n", st);
        goto fail;
    }

    /* 3. Allocate DART sysmem buffers for InstanceBlock, USERD, MthdBuf, GPFIFO+PB+Sem */
    uint32_t mthdbuf_sz = rm->ce_mthdbuf_size ? rm->ce_mthdbuf_size : 0x10000U;
    if (engine_type == NV2080_ENGINE_TYPE_GRAPHICS && mthdbuf_sz < 0x10000U) {
        mthdbuf_sz = 0x10000U; /* GR0 requires >= 0x5000 bytes (larger than CE's 0x4000) */
    }
    uint64_t gpfifo_bytes = (uint64_t)NVGPU_GPFIFO_ENTRIES * 8ULL; /* 8 KB */
    uint64_t total_ring_bytes = align_up(gpfifo_bytes + NVGPU_PB_SIZE + 4096ULL, 4096ULL);

    if (alloc_dma_zero(rm->client, 4096ULL, &ch->dma_inst) != 0) goto fail;
    if (alloc_dma_zero(rm->client, 4096ULL, &ch->dma_userd) != 0) goto fail;
    if (alloc_dma_zero(rm->client, align_up(mthdbuf_sz, 4096ULL), &ch->dma_mthdbuf) != 0) goto fail;
    if (alloc_dma_zero(rm->client, total_ring_bytes, &ch->dma_gpfifo) != 0) goto fail;

    /* Map GPFIFO + Pushbuffer + Semaphore page into GPU VA space */
    ch->gpfifo_gpu_va = nvgpu_mmu_alloc_va(rm, total_ring_bytes, 65536ULL);
    ch->pb_gpu_va     = ch->gpfifo_gpu_va + gpfifo_bytes;
    ch->sem_gpu_va    = ch->pb_gpu_va + NVGPU_PB_SIZE;

    if (nvgpu_mmu_map(rm, ch->gpfifo_gpu_va, ch->dma_gpfifo.info.first_iova,
                      total_ring_bytes, NVGPU_MMU_APERTURE_SYSMEM_COH, true) != 0) {
        goto fail;
    }

    ch->userd      = (volatile uint32_t *)ch->dma_userd.mapped_ptr;
    ch->gpfifo_cpu = (uint64_t *)ch->dma_gpfifo.mapped_ptr;
    ch->pb_cpu     = (uint32_t *)((uint8_t *)ch->dma_gpfifo.mapped_ptr + gpfifo_bytes);
    ch->sem_cpu    = (volatile uint32_t *)((uint8_t *)ch->dma_gpfifo.mapped_ptr + gpfifo_bytes + NVGPU_PB_SIZE);

    /* 4. Allocate BLACKWELL_CHANNEL_GPFIFO_B (0xCA6F) via GSP_RM_ALLOC */
    ch->h_channel = next_handle(rm);
    NvChannelAllocParams ch_p;
    memset(&ch_p, 0, sizeof(ch_p));

    ch_p.gpFifoOffset  = ch->gpfifo_gpu_va;
    ch_p.gpFifoEntries = NVGPU_GPFIFO_ENTRIES;
    ch_p.flags         = 0U; /* USERD_INDEX_PAGE_FIXED=FALSE: allow multiple COPY5/NVDEC0/GR0 channels */
    ch_p.hContextShare = ch->h_ctxshare;
    ch_p.hVASpace      = 0U; /* TSG channel uses hContextShare */
    ch_p.engineType    = (engine_type == NV2080_ENGINE_TYPE_GRAPHICS) ? 0U : engine_type;
    ch_p.subDeviceId   = 0U;
    /* PRIVILEGE_USER(0) | ERROR_NOTIFIER_TYPE_NONE(1<<2) | ECC_ERROR_NOTIFIER_TYPE_NONE(1<<4) */
    ch_p.internalFlags = (1U << 2) | (1U << 4);
    ch_p.ProcessID     = (uint32_t)getpid();

    ch_p.instanceMem = (NvMemoryDescParamsV18){
        .base         = ch->dma_inst.info.first_iova,
        .size         = 4096ULL,
        .addressSpace = 1U, /* ADDR_SYSMEM */
        .cacheAttrib  = 0U  /* NV_MEMORY_CACHED */
    };
    ch_p.userdMem = (NvMemoryDescParamsV18){
        .base         = ch->dma_userd.info.first_iova,
        .size         = 512ULL,
        .addressSpace = 1U, /* ADDR_SYSMEM */
        .cacheAttrib  = 0U  /* NV_MEMORY_CACHED */
    };
    ch_p.ramfcMem = (NvMemoryDescParamsV18){
        .base         = ch->dma_inst.info.first_iova,
        .size         = 512ULL,
        .addressSpace = 1U, /* ADDR_SYSMEM */
        .cacheAttrib  = 0U  /* NV_MEMORY_CACHED */
    };
    ch_p.mthdbufMem = (NvMemoryDescParamsV18){
        .base         = ch->dma_mthdbuf.info.first_iova,
        .size         = mthdbuf_sz,
        .addressSpace = 1U, /* ADDR_SYSMEM */
        .cacheAttrib  = 0U  /* NV_MEMORY_CACHED */
    };

    if (nvgpu_rm_alloc(rm, ch->h_tsg, ch->h_channel, BLACKWELL_CHANNEL_GPFIFO_B,
                       &ch_p, sizeof(ch_p), &st) != 0) {
        fprintf(stderr, "[ch] BLACKWELL_CHANNEL_GPFIFO_B (0x%x) alloc failed: status=0x%x\n",
                BLACKWELL_CHANNEL_GPFIFO_B, st);
        goto fail;
    }
    ch->chid = ch_p.cid;

    /* 5. Allocate Engine Object on Channel (e.g. BLACKWELL_DMA_COPY_B 0xCAB5 or BLACKWELL_COMPUTE_B 0xCEC0) */
    ch->h_engine = next_handle(rm);
    uint8_t eng_p_copy[256];
    void *ep = NULL;
    if (engine_alloc_params && engine_params_size > 0 && engine_params_size <= sizeof(eng_p_copy)) {
        memcpy(eng_p_copy, engine_alloc_params, engine_params_size);
        ep = eng_p_copy;
    }
    if (nvgpu_rm_alloc(rm, ch->h_channel, ch->h_engine, engine_class,
                       ep, engine_params_size, &st) != 0) {
        fprintf(stderr, "[ch] engine class 0x%x alloc failed: status=0x%x\n", engine_class, st);
        goto fail;
    }

    /* Optional post-engine hook (e.g. GR0 PROMOTE_CTX before BIND/SCHEDULE) */
    if (post_engine_cb && post_engine_cb(rm, ch, post_engine_ctx) != 0) {
        goto fail;
    }

    /* 6. Bind & Schedule Channel & TSG in hardware */
    uint32_t bind_eng = engine_type;
    if (nvgpu_rm_ctrl(rm, ch->h_channel, CTRL_CMD_CH_BIND, &bind_eng, sizeof(bind_eng), &st) != 0) {
        fprintf(stderr, "[ch] CH BIND(eng=%u) returned status=0x%x\n", engine_type, st);
    }
    CtrlGpfifoScheduleParams sched = { .bEnable = 1, .bSkipSubmit = 0, .bSkipEnable = 0 };
    if (nvgpu_rm_ctrl(rm, ch->h_channel, CTRL_CMD_CH_GPFIFO_SCHEDULE, &sched, sizeof(sched), &st) != 0) {
        fprintf(stderr, "[ch] CH GPFIFO_SCHEDULE returned status=0x%x (trying TSG schedule)\n", st);
    }
    if (nvgpu_rm_ctrl(rm, ch->h_tsg, CTRL_CMD_TSG_GPFIFO_SCHEDULE, &sched, sizeof(sched), &st) != 0) {
        fprintf(stderr, "[ch] TSG GPFIFO_SCHEDULE failed: status=0x%x\n", st);
        goto fail;
    }

    /* 7. Query Work Submit Token (doorbell value) */
    CtrlWorkSubmitTokenParams tok = { 0 };
    if (nvgpu_rm_ctrl(rm, ch->h_channel, CTRL_CMD_CH_GET_WORK_SUBMIT_TOKEN,
                      &tok, sizeof(tok), &st) != 0) {
        fprintf(stderr, "[ch] GET_WORK_SUBMIT_TOKEN failed: status=0x%x\n", st);
        goto fail;
    }
    ch->work_submit_token = tok.workSubmitToken;

    printf("[ch] Channel created: chid=%u engineType=%u class=0x%04x token=0x%08x gpfifo_va=0x%llx\n",
           ch->chid, engine_type, engine_class, ch->work_submit_token,
           (unsigned long long)ch->gpfifo_gpu_va);
    return 0;

fail:
    /* DART SAFETY: Do NOT unmap DART DMA buffers here; caller frees them via
     * nvgpu_rm_free_dma() ONLY after nvgpu_gsp_shutdown() halts/FLRs the GPU. */
    return -1;
}

int nvgpu_channel_create(NVGPURm *rm, NVGPUChannel *ch,
                         uint32_t engine_type, uint32_t engine_class,
                         const void *engine_alloc_params, uint32_t engine_params_size) {
    return nvgpu_channel_create_ex(rm, ch, engine_type, engine_class, 0,
                                   engine_alloc_params, engine_params_size, NULL, NULL);
}

int nvgpu_channel_create_shared_ce(NVGPURm *rm, const NVGPUChannel *gr_chan, NVGPUChannel *ch) {
    if (!rm || !ch || !gr_chan || !gr_chan->h_tsg || !gr_chan->h_ctxshare) {
        return -1;
    }
    memset(ch, 0, sizeof(*ch));
    ch->engine_type  = 9U; /* NV2080_ENGINE_TYPE_COPY0 (GRCE / PCE 0+1) */
    ch->engine_class = BLACKWELL_DMA_COPY_B;
    ch->h_tsg        = gr_chan->h_tsg;
    ch->h_ctxshare   = gr_chan->h_ctxshare;
    ch->shared_tsg   = true;

    uint32_t mthdbuf_sz = rm->ce_mthdbuf_size ? rm->ce_mthdbuf_size : 0x10000U;
    uint64_t gpfifo_bytes = (uint64_t)NVGPU_GPFIFO_ENTRIES * 8ULL;
    uint64_t total_ring_bytes = align_up(gpfifo_bytes + NVGPU_PB_SIZE + 4096ULL, 4096ULL);

    if (alloc_dma_zero(rm->client, 4096ULL, &ch->dma_inst) != 0) return -1;
    if (alloc_dma_zero(rm->client, 4096ULL, &ch->dma_userd) != 0) return -1;
    if (alloc_dma_zero(rm->client, align_up(mthdbuf_sz, 4096ULL), &ch->dma_mthdbuf) != 0) return -1;
    if (alloc_dma_zero(rm->client, total_ring_bytes, &ch->dma_gpfifo) != 0) return -1;

    ch->gpfifo_gpu_va = nvgpu_mmu_alloc_va(rm, total_ring_bytes, 65536ULL);
    ch->pb_gpu_va     = ch->gpfifo_gpu_va + gpfifo_bytes;
    ch->sem_gpu_va    = ch->pb_gpu_va + NVGPU_PB_SIZE;
    if (nvgpu_mmu_map(rm, ch->gpfifo_gpu_va, ch->dma_gpfifo.info.first_iova,
                      total_ring_bytes, NVGPU_MMU_APERTURE_SYSMEM_COH, true) != 0) {
        return -1;
    }

    ch->userd      = (volatile uint32_t *)ch->dma_userd.mapped_ptr;
    ch->gpfifo_cpu = (uint64_t *)ch->dma_gpfifo.mapped_ptr;
    ch->pb_cpu     = (uint32_t *)((uint8_t *)ch->dma_gpfifo.mapped_ptr + gpfifo_bytes);
    ch->sem_cpu    = (volatile uint32_t *)((uint8_t *)ch->dma_gpfifo.mapped_ptr + gpfifo_bytes + NVGPU_PB_SIZE);

    uint32_t st = 0;
    ch->h_channel = next_handle(rm);
    NvChannelAllocParams ch_p;
    memset(&ch_p, 0, sizeof(ch_p));
    ch_p.gpFifoOffset  = ch->gpfifo_gpu_va;
    ch_p.gpFifoEntries = NVGPU_GPFIFO_ENTRIES;
    ch_p.flags         = 0U;
    ch_p.hContextShare = ch->h_ctxshare;
    ch_p.hVASpace      = 0U;
    ch_p.engineType    = 0U; /* GR0/GRCE TSG channel */
    ch_p.subDeviceId   = 0U;
    ch_p.internalFlags = (1U << 2) | (1U << 4);
    ch_p.ProcessID     = (uint32_t)getpid();
    ch_p.instanceMem   = (NvMemoryDescParamsV18){ ch->dma_inst.info.first_iova, 4096ULL, 1U, 0U };
    ch_p.userdMem      = (NvMemoryDescParamsV18){ ch->dma_userd.info.first_iova, 512ULL, 1U, 0U };
    ch_p.ramfcMem      = (NvMemoryDescParamsV18){ ch->dma_inst.info.first_iova, 512ULL, 1U, 0U };
    ch_p.mthdbufMem    = (NvMemoryDescParamsV18){ ch->dma_mthdbuf.info.first_iova, mthdbuf_sz, 1U, 0U };

    if (nvgpu_rm_alloc(rm, ch->h_tsg, ch->h_channel, BLACKWELL_CHANNEL_GPFIFO_B,
                       &ch_p, sizeof(ch_p), &st) != 0) {
        fprintf(stderr, "[ch] shared COPY0 channel alloc failed: status=0x%x\n", st);
        ch->h_channel = 0;
        return -1;
    }
    ch->chid = ch_p.cid;

    ch->h_engine = next_handle(rm);
    NvB0B5AllocParams ce_p = { .version = 1U, .engineType = 9U /* COPY0 / PCE 0+1 */ };
    if (nvgpu_rm_alloc(rm, ch->h_channel, ch->h_engine, BLACKWELL_DMA_COPY_B,
                       &ce_p, sizeof(ce_p), &st) != 0) {
        fprintf(stderr, "[ch] shared COPY0 0xCAB5 engine alloc failed: status=0x%x\n", st);
        nvgpu_rm_free(rm, ch->h_tsg, ch->h_channel, &st);
        ch->h_channel = 0;
        ch->h_engine = 0;
        return -1;
    }

    uint32_t bind_eng = 1U; /* GR0/GRCE runlist */
    nvgpu_rm_ctrl(rm, ch->h_channel, CTRL_CMD_CH_BIND, &bind_eng, sizeof(bind_eng), &st);
    CtrlGpfifoScheduleParams sched = { .bEnable = 1, .bSkipSubmit = 0, .bSkipEnable = 0 };
    nvgpu_rm_ctrl(rm, ch->h_channel, CTRL_CMD_CH_GPFIFO_SCHEDULE, &sched, sizeof(sched), &st);
    nvgpu_rm_ctrl(rm, ch->h_tsg, CTRL_CMD_TSG_GPFIFO_SCHEDULE, &sched, sizeof(sched), &st);

    CtrlWorkSubmitTokenParams tok = { 0 };
    if (nvgpu_rm_ctrl(rm, ch->h_channel, CTRL_CMD_CH_GET_WORK_SUBMIT_TOKEN,
                      &tok, sizeof(tok), &st) != 0) {
        fprintf(stderr, "[ch] shared COPY0 GET_WORK_SUBMIT_TOKEN failed: status=0x%x\n", st);
        nvgpu_rm_free(rm, ch->h_channel, ch->h_engine, &st);
        nvgpu_rm_free(rm, ch->h_tsg, ch->h_channel, &st);
        ch->h_engine = 0;
        ch->h_channel = 0;
        return -1;
    }
    ch->work_submit_token = tok.workSubmitToken;
    printf("[ch] Channel created: chid=%u engineType=9 (shared COPY0/PCE0+1) class=0xcab5 token=0x%08x gpfifo_va=0x%llx\n",
           ch->chid, ch->work_submit_token, (unsigned long long)ch->gpfifo_gpu_va);
    return 0;
}

int nvgpu_channel_add_engine(NVGPURm *rm, NVGPUChannel *ch, uint32_t engine_class,
                             const void *params, uint32_t params_size, uint32_t *out_handle) {
    if (!rm || !ch || !ch->h_channel || ch->num_extra_engines >= NVGPU_CHANNEL_MAX_EXTRA_ENGINES) {
        return -1;
    }
    uint32_t h_obj = next_handle(rm);
    uint8_t p_copy[256];
    void *ep = NULL;
    if (params && params_size > 0) {
        if (params_size > sizeof(p_copy)) return -1;
        memcpy(p_copy, params, params_size);
        ep = p_copy;
    }
    uint32_t st = 0;
    if (nvgpu_rm_alloc(rm, ch->h_channel, h_obj, engine_class, ep, params_size, &st) != 0) {
        fprintf(stderr, "[ch] add_engine class=0x%04x on chid=%u failed: status=0x%x\n",
                engine_class, ch->chid, st);
        return -1;
    }
    ch->extra_engines[ch->num_extra_engines++] = h_obj;
    if (out_handle) *out_handle = h_obj;
    return 0;
}

void nvgpu_channel_destroy(NVGPURm *rm, NVGPUChannel *ch) {
    if (!ch) return;
    uint32_t st = 0;
    while (ch->num_extra_engines > 0) {
        uint32_t h = ch->extra_engines[--ch->num_extra_engines];
        if (h && ch->h_channel) nvgpu_rm_free(rm, ch->h_channel, h, &st);
        ch->extra_engines[ch->num_extra_engines] = 0;
    }
    if (ch->h_engine)   { nvgpu_rm_free(rm, ch->h_channel, ch->h_engine, &st); ch->h_engine = 0; }
    if (ch->h_channel)  { nvgpu_rm_free(rm, ch->h_tsg, ch->h_channel, &st);    ch->h_channel = 0; }
    if (!ch->shared_tsg) {
        if (ch->h_ctxshare) { nvgpu_rm_free(rm, ch->h_tsg, ch->h_ctxshare, &st);   ch->h_ctxshare = 0; }
        if (ch->h_tsg)      { nvgpu_rm_free(rm, rm->h_device, ch->h_tsg, &st);     ch->h_tsg = 0; }
    } else {
        ch->h_ctxshare = 0;
        ch->h_tsg = 0;
    }
}

void nvgpu_channel_free_dma(NVGPUClient *client, NVGPUChannel *ch) {
    if (!ch || !client) return;
    if (ch->dma_gpfifo.mapped_ptr  || ch->dma_gpfifo.info.size)  nvgpu_dma_free(client, &ch->dma_gpfifo);
    if (ch->dma_mthdbuf.mapped_ptr || ch->dma_mthdbuf.info.size) nvgpu_dma_free(client, &ch->dma_mthdbuf);
    if (ch->dma_userd.mapped_ptr   || ch->dma_userd.info.size)   nvgpu_dma_free(client, &ch->dma_userd);
    if (ch->dma_inst.mapped_ptr    || ch->dma_inst.info.size)    nvgpu_dma_free(client, &ch->dma_inst);
    memset(ch, 0, sizeof(*ch));
}

/* Blackwell (NVCA6F / 0xCA6F) removed hardware GPGet writeback from USERD
 * (clca6f.h: Ignored00[0x23], only GPPut at 0x8C remains). Track GPFIFO
 * progress via a dedicated 64-bit host semaphore at sem_gpu_va + 256 bytes
 * (isolated on its own 128-byte Apple Silicon cache line, clear of offsets 0..31). */
#define NVGPU_GPGET_SEM_OFFSET   256ULL
#define NVGPU_GPGET_MARK_STRIDE  64ULL
#define NVGPU_GPFIFO_RESERVE     8U /* Reserve slots for GPGet marker + ext_base */

static inline uint64_t gpfifo_read_completed(const NVGPUChannel *ch) {
    volatile uint64_t *p = (volatile uint64_t *)((volatile uint8_t *)ch->sem_cpu + NVGPU_GPGET_SEM_OFFSET);
    return __atomic_load_n((uint64_t *)p, __ATOMIC_ACQUIRE);
}

/* Emit a 1-entry non-WFI 64-bit host semaphore release updating the channel's
 * software GPGet counter once PBDMA finishes fetching all preceding entries.
 * Caller guarantees at least 2 free raw GPFIFO entries (via NVGPU_GPFIFO_RESERVE). */
static void gpfifo_emit_gpget_marker(NVGPUChannel *ch) {
    uint32_t pb_cap_words = NVGPU_PB_SIZE / 4U;
    if (ch->pb_put + 6U > pb_cap_words) {
        ch->pb_put = 0;
    }
    uint32_t start_word = ch->pb_put;
    uint64_t pb_addr    = ch->pb_gpu_va + (uint64_t)start_word * 4ULL;
    uint64_t ext_base   = (pb_addr >> 40) & 0x1FFFFULL;
    bool     need_ext   = (ext_base != ch->gp_last_ext_base);
    uint64_t entry_cnt  = need_ext ? 2ULL : 1ULL;
    uint64_t target     = ch->gp_total_put + entry_cnt;
    uint64_t mva        = ch->sem_gpu_va + NVGPU_GPGET_SEM_OFFSET;

    uint32_t *dst = &ch->pb_cpu[start_word];
    /* NVCA6F_SEM_ADDR_LO (0x5C), 5 incrementing DWORDs on subch 0 (SEC_OP_INC_METHOD = 1<<29) */
    dst[0] = (1U << 29) | (5U << 16) | (0U << 13) | (0x005CU >> 2);
    dst[1] = (uint32_t)(mva & 0xFFFFFFFFULL);
    dst[2] = (uint32_t)(mva >> 32);
    dst[3] = (uint32_t)(target & 0xFFFFFFFFULL);
    dst[4] = (uint32_t)(target >> 32);
    /* RELEASE (0x1) | PAYLOAD_64BIT (1<<24), WFI=0 (host PBDMA order suffices) */
    dst[5] = 0x00000001U | (1U << 24);
    ch->pb_put += 6U;

    if (need_ext) {
        uint32_t xe0 = (uint32_t)(ext_base << 8);
        uint32_t xe1 = 0x00000004U;
        ch->gpfifo_cpu[ch->gp_put] = ((uint64_t)xe1 << 32) | (uint64_t)xe0;
        ch->gp_put = (ch->gp_put + 1U) % NVGPU_GPFIFO_ENTRIES;
        ch->gp_total_put++;
        ch->gp_last_ext_base = ext_base;
    }

    uint32_t e0 = (uint32_t)(pb_addr & 0xFFFFFFFCULL);
    uint32_t e1 = (uint32_t)((pb_addr >> 32) & 0xFFULL) | (6U << 10);
    ch->gpfifo_cpu[ch->gp_put] = ((uint64_t)e1 << 32) | (uint64_t)e0;
    ch->gp_put = (ch->gp_put + 1U) % NVGPU_GPFIFO_ENTRIES;
    ch->gp_total_put++;
    ch->gp_last_marked_put = ch->gp_total_put;
}

void nvgpu_rm_dump_chram(NVGPURm *rm, const NVGPUChannel *ch, const char *tag) {
    if (!rm || !rm->gsp || !rm->gsp->bar0 || !ch) return;
    uint32_t base = (ch->engine_type < 32U) ? rm->eng_chram_pri[ch->engine_type] : 0U;
    if (base == 0U) {
        fprintf(stderr, "[fault-diag] %s chid=%u et=%u chram=N/A gp_done=%llu gp_put=%llu\n",
                tag ? tag : "ch", ch->chid, ch->engine_type,
                (unsigned long long)gpfifo_read_completed(ch),
                (unsigned long long)ch->gp_total_put);
        return;
    }
    uint32_t hw_chid = ch->work_submit_token & 0xFFFFU;
    uint32_t v = bar0_rd32(rm->gsp, base + hw_chid * 4U);
    fprintf(stderr,
            "[fault-diag] %s chid=%u hw_chid=%u et=%u CHRAM(0x%x)=0x%08x [EN=%u NEXT=%u BUSY=%u PBDMA_FLT=%u ENG_FLT=%u ON_PBDMA=%u ON_ENG=%u PEND=%u CTX_RLD=%u PBDMA_BUSY=%u ENG_BUSY=%u ACQ_FAIL=%u] gp_done=%llu gp_put=%llu\n",
            tag ? tag : "ch", ch->chid, hw_chid, ch->engine_type, base + hw_chid * 4U, v,
            (v >> 1) & 1U, (v >> 2) & 1U, (v >> 3) & 1U, (v >> 4) & 1U,
            (v >> 5) & 1U, (v >> 6) & 1U, (v >> 7) & 1U, (v >> 8) & 1U,
            (v >> 9) & 1U, (v >> 10) & 1U, (v >> 11) & 1U, (v >> 12) & 1U,
            (unsigned long long)gpfifo_read_completed(ch),
            (unsigned long long)ch->gp_total_put);
}

void nvgpu_rm_dump_fault_diag(NVGPURm *rm, const NVGPUChannel *ch, const char *reason) {
    if (!rm || !rm->gsp || !rm->gsp->bar0) return;
    NVGPUGsp *gsp = rm->gsp;
    uint32_t addr_lo = bar0_rd32(gsp, 0xB83080U);
    uint32_t addr_hi = bar0_rd32(gsp, 0xB83084U);
    uint32_t inst_lo = bar0_rd32(gsp, 0xB83088U);
    uint32_t inst_hi = bar0_rd32(gsp, 0xB8308CU);
    uint32_t info    = bar0_rd32(gsp, 0xB83090U);
    uint32_t status  = bar0_rd32(gsp, 0xB83094U);
    uint32_t fb_lo   = bar0_rd32(gsp, 0xB83000U);
    uint32_t fb_hi   = bar0_rd32(gsp, 0xB83004U);
    uint32_t fb_get  = bar0_rd32(gsp, 0xB83008U);
    uint32_t fb_put  = bar0_rd32(gsp, 0xB8300CU);
    uint32_t fb_sz   = bar0_rd32(gsp, 0xB83010U);
    uint64_t fault_va = ((uint64_t)addr_hi << 32) | addr_lo;
    fprintf(stderr,
            "[fault-diag] reason=%s VF_MMU_FAULT: va=0x%016llx (lo=0x%08x hi=0x%08x) "
            "inst=0x%08x_%08x info=0x%08x status=0x%08x | "
            "FB0: lo=0x%08x hi=0x%08x get=0x%08x put=0x%08x sz=0x%08x\n",
            reason ? reason : "unknown",
            (unsigned long long)fault_va, addr_lo, addr_hi,
            inst_hi, inst_lo, info, status,
            fb_lo, fb_hi, fb_get, fb_put, fb_sz);
    fprintf(stderr,
            "[fault-diag] PGRAPH STATUS=0x%08x INTR=0x%08x EXC=0x%08x CLASS_ERR=0x%08x TRAPPED_ADDR=0x%08x DATA=0x%08x_%08x\n",
            bar0_rd32(gsp, 0x400700U),
            bar0_rd32(gsp, 0x400100U),
            bar0_rd32(gsp, 0x400108U),
            bar0_rd32(gsp, 0x400110U),
            bar0_rd32(gsp, 0x400704U),
            bar0_rd32(gsp, 0x40070CU),
            bar0_rd32(gsp, 0x400708U));
    if (ch) {
        uint64_t gp_done = gpfifo_read_completed(ch);
        uint32_t userd_put = ch->userd ? ch->userd[0x8C / 4U] : 0U;
        fprintf(stderr,
                "[fault-diag] chid=%u engine_type=%u gp_put=%u userd_gpput=%u gp_done=%llu gp_total_put=%llu\n",
                ch->chid, ch->engine_type, ch->gp_put, userd_put,
                (unsigned long long)gp_done, (unsigned long long)ch->gp_total_put);
        nvgpu_rm_dump_chram(rm, ch, reason);
        if (ch->gpfifo_cpu) {
            uint32_t start = (uint32_t)(gp_done % NVGPU_GPFIFO_ENTRIES);
            for (uint32_t i = 0; i < 16U; i++) {
                uint32_t idx = (start + i) % NVGPU_GPFIFO_ENTRIES;
                uint64_t e = ch->gpfifo_cpu[idx];
                uint32_t e0 = (uint32_t)e;
                uint32_t e1 = (uint32_t)(e >> 32);
                uint64_t pb_va = ((uint64_t)(e1 & 0xFFU) << 32) | (e0 & ~3ULL);
                uint32_t len_dw = (e1 >> 10) & 0x1FFFFFU;
                bool is_ext = ((e0 & 0xFFU) == 0U && e1 == 4U);
                fprintf(stderr,
                        "[fault-diag]   gp[%u] raw=0x%016llx %s va=0x%010llx len_dw=%u\n",
                        idx, (unsigned long long)e, is_ext ? "EXT" : "PB ",
                        (unsigned long long)pb_va, len_dw);
                if (!is_ext && ch->pb_cpu && len_dw >= 5U && len_dw <= 16U &&
                    pb_va >= ch->pb_gpu_va &&
                    pb_va - ch->pb_gpu_va <= (uint64_t)NVGPU_PB_SIZE - (uint64_t)len_dw * 4ULL) {
                    const uint32_t *w = &ch->pb_cpu[(pb_va - ch->pb_gpu_va) >> 2];
                    if (len_dw >= 6U && w[0] == ((1U << 29) | (5U << 16) | (0x005CU >> 2))) {
                        uint64_t sva = ((uint64_t)w[2] << 32) | w[1];
                        uint64_t sval = ((uint64_t)w[4] << 32) | w[3];
                        uint32_t sop = w[5];
                        const char *op_name = ((sop & 3U) == 2U) ? "ACQ_GEQ"
                                            : (((sop & 3U) == 1U) ? "RELEASE" : "OTHER");
                        fprintf(stderr,
                                "[fault-diag]     HOST_SEM %s sva=0x%llx val=%llu (0x%llx) op=0x%08x\n",
                                op_name, (unsigned long long)sva,
                                (unsigned long long)sval, (unsigned long long)sval, sop);
                    }
                }
            }
        }
    }
    fflush(stderr);
    nvgpu_gsp_drain_events(gsp);
    nvgpu_gsp_dump_logs(gsp, reason);
}

static int gpfifo_wait_space(NVGPURm *rm, NVGPUChannel *ch, uint32_t needed) {
    const uint64_t usable = (uint64_t)(NVGPU_GPFIFO_ENTRIES - NVGPU_GPFIFO_RESERVE);
    if ((uint64_t)needed >= usable) return -1;

    /* Fast path: check cached software GPGet counter with no barriers/syscalls */
    uint64_t gp_done = gpfifo_read_completed(ch);
    uint64_t used = (ch->gp_total_put >= gp_done) ? (ch->gp_total_put - gp_done) : 0ULL;
    if (used + (uint64_t)needed <= usable) return 0;

    /* Ring is nearly full: emit a fresh GPGet marker if needed and kick doorbell */
    if (ch->gp_total_put > ch->gp_last_marked_put) {
        gpfifo_emit_gpget_marker(ch);
    }
    nvgpu_channel_kick(rm, ch);

    uint64_t dl = now_ms() + 5000ULL;
    while (1) {
        __sync_synchronize();
        gp_done = gpfifo_read_completed(ch);
        used = (ch->gp_total_put >= gp_done) ? (ch->gp_total_put - gp_done) : 0ULL;
        if (used + (uint64_t)needed <= usable) return 0;
        if (now_ms() >= dl) {
            fprintf(stderr, "[ch] GPFIFO ring full timeout (chid=%u done=%llu total_put=%llu put=%u need=%u)\n",
                    ch->chid, (unsigned long long)gp_done, (unsigned long long)ch->gp_total_put,
                    ch->gp_put, needed);
            nvgpu_rm_dump_fault_diag(rm, ch, "gpfifo_full_timeout");
            return -1;
        }
        usleep(20);
    }
}

int nvgpu_channel_gpfifo_try_reserve(NVGPURm *rm, NVGPUChannel *ch, uint32_t needed) {
    const uint64_t usable = (uint64_t)(NVGPU_GPFIFO_ENTRIES - NVGPU_GPFIFO_RESERVE);
    if (!rm || !ch) return -1;
    if ((uint64_t)needed >= usable) return 0;

    __sync_synchronize();
    uint64_t gp_done = gpfifo_read_completed(ch);
    uint64_t used = (ch->gp_total_put >= gp_done) ? (ch->gp_total_put - gp_done) : 0ULL;
    if (used + (uint64_t)needed <= usable) return 0;

    if (ch->gp_total_put > ch->gp_last_marked_put) {
        gpfifo_emit_gpget_marker(ch);
    }
    nvgpu_channel_kick(rm, ch);
    return EAGAIN;
}

void nvgpu_channel_dump_gpfifo_timeout(NVGPURm *rm, const NVGPUChannel *ch, uint32_t needed) {
    if (!rm || !ch) return;
    uint64_t gp_done = gpfifo_read_completed(ch);
    fprintf(stderr, "[ch] GPFIFO ring full timeout (chid=%u done=%llu total_put=%llu put=%u need=%u)\n",
            ch->chid, (unsigned long long)gp_done, (unsigned long long)ch->gp_total_put,
            ch->gp_put, needed);
    nvgpu_rm_dump_fault_diag(rm, ch, "gpfifo_full_timeout");
}

void nvgpu_channel_kick(NVGPURm *rm, NVGPUChannel *ch) {
    __sync_synchronize();
    /* Update USERD.GPPut (offset 0x8C = dword 0x23) */
    ch->userd[0x8C / 4U] = ch->gp_put;
    __sync_synchronize();
    /* Ring Blackwell BAR0 Doorbell */
    bar0_wr32(rm->gsp, REG_NV_VF_DOORBELL, ch->work_submit_token);
}

int nvgpu_channel_push_gpfifo(NVGPURm *rm, NVGPUChannel *ch,
                              const NVGPUGpfifoEntry *entries, uint32_t count,
                              bool ring_doorbell) {
    if (!rm || !ch) return -1;
    if (count == 0) {
        if (ring_doorbell) nvgpu_channel_kick(rm, ch);
        return 0;
    }

    for (uint32_t i = 0; i < count; i++) {
        uint64_t addr = entries[i].addr;
        uint32_t nwords = entries[i].size_bytes >> 2;
        if (nwords == 0) continue;
        if ((addr & 3ULL) != 0ULL || (entries[i].size_bytes & 3U) != 0U) return -1;

        /* If this entry is followed by one or more no_prefetch entries (e.g.
         * indirect pushbuffer data completing an incomplete 1INC method),
         * reserve GPFIFO space for the whole sequence up front so
         * gpfifo_wait_space() never injects a GPGet marker mid-method. */
        if (!entries[i].no_prefetch && i + 1U < count && entries[i + 1U].no_prefetch) {
            uint32_t pair_slots = 2U;
            for (uint32_t j = i + 1U; j < count && entries[j].no_prefetch; j++) {
                pair_slots += 2U;
            }
            if (gpfifo_wait_space(rm, ch, pair_slots) != 0) return -1;
        }

        /* Split segments > 2097151 DWORDs (8 MB - 4 B) if ever needed */
        uint64_t cur_addr = addr;
        uint32_t rem_words = nwords;
        while (rem_words > 0) {
            uint32_t chunk = (rem_words > 0x1FFFFFU) ? 0x1FFFFFU : rem_words;
            uint64_t ext_base = (cur_addr >> 40) & 0x1FFFFULL; /* bits [56:40] */
            bool need_ext = (ext_base != ch->gp_last_ext_base);

            if (gpfifo_wait_space(rm, ch, need_ext ? 2U : 1U) != 0) return -1;

            /* Recompute need_ext in case gpfifo_wait_space emitted a GPGet marker */
            need_ext = (ext_base != ch->gp_last_ext_base);

            if (need_ext) {
                /* NVCA6F_GP_ENTRY1_OPCODE_SET_PB_SEGMENT_EXTENDED_BASE (0x4), OPERAND in e0[24:8] */
                uint32_t xe0 = (uint32_t)(ext_base << 8);
                uint32_t xe1 = 0x00000004U;
                ch->gpfifo_cpu[ch->gp_put] = ((uint64_t)xe1 << 32) | (uint64_t)xe0;
                ch->gp_put = (ch->gp_put + 1U) % NVGPU_GPFIFO_ENTRIES;
                ch->gp_total_put++;
                ch->gp_last_ext_base = ext_base;
            }

            uint32_t e0 = (uint32_t)(cur_addr & 0xFFFFFFFCULL);
            uint32_t e1 = (uint32_t)((cur_addr >> 32) & 0xFFULL) |
                          ((chunk & 0x1FFFFFU) << 10) |
                          (entries[i].no_prefetch ? (1U << 31) : 0U);
            ch->gpfifo_cpu[ch->gp_put] = ((uint64_t)e1 << 32) | (uint64_t)e0;
            ch->gp_put = (ch->gp_put + 1U) % NVGPU_GPFIFO_ENTRIES;
            ch->gp_total_put++;

            cur_addr += (uint64_t)chunk * 4ULL;
            rem_words -= chunk;
        }
    }

    if (ch->gp_total_put - ch->gp_last_marked_put >= NVGPU_GPGET_MARK_STRIDE) {
        gpfifo_emit_gpget_marker(ch);
    }

    if (ring_doorbell) {
        nvgpu_channel_kick(rm, ch);
    }
    return 0;
}

int nvgpu_channel_push_words(NVGPURm *rm, NVGPUChannel *ch,
                             const uint32_t *words, uint32_t nwords,
                             bool ring_doorbell) {
    uint32_t pb_cap_words = NVGPU_PB_SIZE / 4U;
    if (nwords == 0 || nwords >= pb_cap_words) return -1;

    if (ch->pb_put + nwords > pb_cap_words) {
        ch->pb_put = 0; /* wrap to start of pushbuffer */
    }
    uint32_t start_word = ch->pb_put;
    memcpy(&ch->pb_cpu[start_word], words, (size_t)nwords * 4U);
    ch->pb_put += nwords;

    NVGPUGpfifoEntry entry = {
        .addr        = ch->pb_gpu_va + (uint64_t)start_word * 4ULL,
        .size_bytes  = nwords * 4U,
        .no_prefetch = false
    };
    return nvgpu_channel_push_gpfifo(rm, ch, &entry, 1U, ring_doorbell);
}

int nvgpu_channel_submit(NVGPURm *rm, NVGPUChannel *ch, const uint32_t *words, uint32_t nwords) {
    return nvgpu_channel_push_words(rm, ch, words, nwords, true);
}

int nvgpu_channel_wait_sem(NVGPUChannel *ch, uint32_t target_val, uint32_t timeout_ms) {
    uint64_t dl = now_ms() + timeout_ms;
    while (now_ms() < dl) {
        __sync_synchronize();
        if (ch->sem_cpu[0] == target_val) {
            return 0;
        }
        usleep(50);
    }
    fprintf(stderr, "[ch] semaphore timeout: got=0x%08x expect=0x%08x (GPGet=%u GPPut=%u)\n",
            ch->sem_cpu[0], target_val, ch->userd[0x88 / 4U], ch->userd[0x8C / 4U]);
    const uint32_t *u32 = (const uint32_t *)ch->dma_userd.mapped_ptr;
    for (size_t i = 0; i < 128; i++) {
        if (u32[i] != 0) fprintf(stderr, "  userd[0x%03zx]=0x%08x\n", i * 4, u32[i]);
    }
    return -1;
}

/* =========================================================================
 * Copy Engine (BLACKWELL_DMA_COPY_B, 0xCAB5) Operations
 * ========================================================================= */
int nvgpu_ce_sync_nop(NVGPURm *rm, uint32_t timeout_ms) {
    if (!rm->ce_ready) return -1;
    NVGPUChannel *ch = &rm->ce_chan;
    uint32_t seq = ++ch->sem_seq;

    uint32_t pb[16];
    uint32_t n = 0;
    /* Bind Copy Engine class (0xCAB5) to subchannel 4 */
    pb[n++] = pb_hdr_incr(4, CE_SET_OBJECT, 1);
    pb[n++] = ch->engine_class;
    /* Program semaphore release (4-byte payload) */
    pb[n++] = pb_hdr_incr(4, CE_SET_SEMAPHORE_A, 3);
    pb[n++] = (uint32_t)(ch->sem_gpu_va >> 32);
    pb[n++] = (uint32_t)(ch->sem_gpu_va & 0xFFFFFFFFULL);
    pb[n++] = seq;
    /* LAUNCH_DMA: DATA_TRANSFER_TYPE=NONE(0), FLUSH_ENABLE(1<<2), SEMAPHORE_TYPE=ONE_WORD(1<<3) */
    pb[n++] = pb_hdr_incr(4, CE_LAUNCH_DMA, 1);
    pb[n++] = (1U << 2) | (1U << 3);

    if (nvgpu_channel_submit(rm, ch, pb, n) != 0) return -1;
    return nvgpu_channel_wait_sem(ch, seq, timeout_ms);
}

static NVGPUChannel *get_ce_chan(NVGPURm *rm, uint32_t ce_idx) {
    if (!rm) return NULL;
    if (ce_idx == 0U && rm->ce_ready)  return &rm->ce_chan;
    if (ce_idx == 1U && rm->ce2_ready) return &rm->ce2_chan;
    /* Fallback to primary CE if caller requests ce_idx=1 on a GPU without a 2nd async CE */
    if (ce_idx == 1U && rm->ce_ready)  return &rm->ce_chan;
    return NULL;
}

int nvgpu_ce_copy_async_ex(NVGPURm *rm, uint32_t ce_idx, uint64_t dst_gpu_va, uint64_t src_gpu_va,
                           uint64_t size, uint32_t *out_seq) {
    NVGPUChannel *ch = get_ce_chan(rm, ce_idx);
    if (!ch) return -1;
    if (size == 0) {
        if (out_seq) *out_seq = ch->sem_seq;
        return 0;
    }
    uint64_t off = 0;
    uint32_t last_seq = ch->sem_seq;
    while (off < size) {
        uint64_t chunk = size - off;
        if (chunk > (64ULL * 1024ULL * 1024ULL)) {
            chunk = 64ULL * 1024ULL * 1024ULL;
        }
        bool is_last = (off + chunk == size);
        uint32_t seq = is_last ? (++ch->sem_seq) : 0;
        if (is_last) last_seq = seq;

        uint64_t s = src_gpu_va + off;
        uint64_t d = dst_gpu_va + off;

        uint32_t pb[24];
        uint32_t n = 0;
        pb[n++] = pb_hdr_incr(4, CE_SET_OBJECT, 1);
        pb[n++] = ch->engine_class;

        pb[n++] = pb_hdr_incr(4, CE_OFFSET_IN_UPPER, 8);
        pb[n++] = (uint32_t)(s >> 32);
        pb[n++] = (uint32_t)(s & 0xFFFFFFFFULL);
        pb[n++] = (uint32_t)(d >> 32);
        pb[n++] = (uint32_t)(d & 0xFFFFFFFFULL);
        pb[n++] = (uint32_t)chunk;
        pb[n++] = (uint32_t)chunk;
        pb[n++] = (uint32_t)chunk;
        pb[n++] = 1U;

        uint32_t launch = 2U | (1U << 2) | (1U << 7) | (1U << 8);
        if (is_last) {
            pb[n++] = pb_hdr_incr(4, CE_SET_SEMAPHORE_A, 3);
            pb[n++] = (uint32_t)(ch->sem_gpu_va >> 32);
            pb[n++] = (uint32_t)(ch->sem_gpu_va & 0xFFFFFFFFULL);
            pb[n++] = seq;
            launch |= (1U << 3);
        }

        pb[n++] = pb_hdr_incr(4, CE_LAUNCH_DMA, 1);
        pb[n++] = launch;

        if (nvgpu_channel_submit(rm, ch, pb, n) != 0) return -1;
        off += chunk;
    }
    if (out_seq) *out_seq = last_seq;
    return 0;
}

int nvgpu_ce_wait_ex(NVGPURm *rm, uint32_t ce_idx, uint32_t target_seq, uint32_t timeout_ms) {
    NVGPUChannel *ch = get_ce_chan(rm, ce_idx);
    if (!ch) return -1;
    uint64_t dl = now_ms() + timeout_ms;
    while (now_ms() < dl) {
        __sync_synchronize();
        if ((int32_t)(ch->sem_cpu[0] - target_seq) >= 0) return 0;
        usleep(20);
    }
    return nvgpu_channel_wait_sem(ch, target_seq, 100);
}

int nvgpu_ce_copy_async(NVGPURm *rm, uint64_t dst_gpu_va, uint64_t src_gpu_va,
                        uint64_t size, uint32_t *out_seq) {
    return nvgpu_ce_copy_async_ex(rm, 0U, dst_gpu_va, src_gpu_va, size, out_seq);
}

int nvgpu_ce_wait(NVGPURm *rm, uint32_t target_seq, uint32_t timeout_ms) {
    return nvgpu_ce_wait_ex(rm, 0U, target_seq, timeout_ms);
}

int nvgpu_ce_copy(NVGPURm *rm, uint64_t dst_gpu_va, uint64_t src_gpu_va,
                  uint64_t size, uint32_t timeout_ms) {
    uint32_t seq = 0;
    if (nvgpu_ce_copy_async(rm, dst_gpu_va, src_gpu_va, size, &seq) != 0) return -1;
    if (size == 0) return 0;
    return nvgpu_ce_wait(rm, seq, timeout_ms);
}

/* =========================================================================
 * RM Lifecycle Init / Destroy
 * ========================================================================= */
int nvgpu_rm_init(NVGPURm *rm, NVGPUGsp *gsp) {
    memset(rm, 0, sizeof(*rm));
    rm->gsp         = gsp;
    rm->client      = gsp->client;
    rm->next_handle = 0xCAF00001U;

    rm->vram_free_cap  = NVGPU_INIT_FREE_BLOCKS;
    rm->vram_free_list = (NVGPUVramRange *)calloc(rm->vram_free_cap, sizeof(NVGPUVramRange));
    rm->va_free_cap    = NVGPU_INIT_FREE_BLOCKS;
    rm->va_free_list   = (NVGPUVramRange *)calloc(rm->va_free_cap, sizeof(NVGPUVramRange));
    rm->vram_allocs_cap = NVGPU_INIT_VRAM_ALLOCS;
    rm->vram_allocs    = (NVGPUVramAlloc *)calloc(rm->vram_allocs_cap, sizeof(NVGPUVramAlloc));
    if (!rm->vram_free_list || !rm->va_free_list || !rm->vram_allocs) {
        goto fail;
    }

    /* Determine usable GDDR7 VRAM from FB Region 0 */
    if (gsp->static_info.num_fb_regions > 0) {
        rm->vram_base   = gsp->static_info.fb_regions[0].base;
        rm->vram_limit  = gsp->static_info.fb_regions[0].limit;
        /* Leave first 16 MB unused (avoids zero phys addr & any early firmware area) */
        rm->vram_cursor = align_up(rm->vram_base + (16ULL << 20), 2ULL << 20);
    }

    uint32_t st = 0;

    /* 1. Allocate Root Client (NV01_ROOT_CLIENT = 0x0041) */
    rm->h_client = next_handle(rm);
    Nv0000AllocParams root_p;
    memset(&root_p, 0, sizeof(root_p));
    root_p.hClient   = rm->h_client;
    root_p.processID = (uint32_t)getpid();
    snprintf(root_p.processName, sizeof(root_p.processName), "nvgpu-compute");
    if (nvgpu_rm_alloc(rm, rm->h_client, rm->h_client, NV01_ROOT_CLIENT,
                       &root_p, sizeof(root_p), &st) != 0) {
        fprintf(stderr, "[rm] NV01_ROOT_CLIENT alloc failed: status=0x%x\n", st);
        goto fail;
    }
    printf("[rm] Allocated NV01_ROOT_CLIENT (hClient=0x%x)\n", rm->h_client);

    /* 2. Allocate Device (NV01_DEVICE_0 = 0x0080) */
    rm->h_device = next_handle(rm);
    Nv0080AllocParams dev_p;
    memset(&dev_p, 0, sizeof(dev_p));
    dev_p.deviceId = 0;
    if (nvgpu_rm_alloc(rm, rm->h_client, rm->h_device, NV01_DEVICE_0,
                       &dev_p, sizeof(dev_p), &st) != 0) {
        fprintf(stderr, "[rm] NV01_DEVICE_0 alloc failed: status=0x%x\n", st);
        goto fail;
    }
    printf("[rm] Allocated NV01_DEVICE_0 (hDevice=0x%x)\n", rm->h_device);

    /* 3. Allocate Subdevice (NV20_SUBDEVICE_0 = 0x2080) */
    rm->h_subdevice = next_handle(rm);
    Nv2080AllocParams sub_p = { .subDeviceId = 0 };
    if (nvgpu_rm_alloc(rm, rm->h_device, rm->h_subdevice, NV20_SUBDEVICE_0,
                       &sub_p, sizeof(sub_p), &st) != 0) {
        fprintf(stderr, "[rm] NV20_SUBDEVICE_0 alloc failed: status=0x%x\n", st);
        goto fail;
    }
    printf("[rm] Allocated NV20_SUBDEVICE_0 (hSubdevice=0x%x)\n", rm->h_subdevice);

    /* 4. Query Device Info Table (engines, runlists, CHRAM bases) & CE fault method buffer size */
    uint32_t alt_ce_cands[16];
    uint32_t alt_ce_cnt = 0U;
    CtrlFifoGetDevInfoTableParams *dt = (CtrlFifoGetDevInfoTableParams *)calloc(1, sizeof(*dt));
    if (dt) {
        if (nvgpu_rm_ctrl(rm, rm->h_subdevice, CTRL_CMD_FIFO_GET_DEVICE_INFO_TABLE,
                          dt, sizeof(*dt), &st) == 0) {
            bool dump_eng = (getenv("NVGPU_DUMP_ENGINES") != NULL);
            for (uint32_t i = 0; i < dt->numEntries && i < 32; i++) {
                const CtrlFifoDeviceEntry *e = &dt->entries[i];
                uint32_t et = e->engineData[2];
                if (dump_eng) {
                    fprintf(stderr, "[eng][%2u] et=%2u (0x%02x) host=%u rl=%u rlPri=0x%x chram=0x%x inst=%u reset=%u\n",
                            i, et, et, e->engineData[12], e->engineData[13], e->engineData[11],
                            e->engineData[14], e->engineData[1], e->engineData[4]);
                }
                if (e->engineData[12] /* isHostDriven */ && et < 32U) {
                    rm->eng_rl_pri[et]    = e->engineData[11];
                    rm->eng_chram_pri[et] = e->engineData[14];
                }
                if (e->engineData[12] /* isHostDriven */ && et == 14U /* COPY5 */) {
                    rm->ce_rl_pri    = e->engineData[11];
                    rm->ce_chram_pri = e->engineData[14];
                } else if (e->engineData[12] && et >= 9U && et <= 18U && et != 14U && alt_ce_cnt < 16U) {
                    /* Collect distinct host-driven Copy Engines (prefer non-GRCE async CEs) */
                    alt_ce_cands[alt_ce_cnt++] = et;
                }
            }
        } else {
            fprintf(stderr, "[rm] GET_DEVICE_INFO_TABLE failed: status=0x%x\n", st);
        }
        free(dt);
    }

    /* Query hardware LCE -> PCE mask and capability flags for each host-driven Copy Engine */
    {
        char map_buf[256];
        size_t mpos = 0;
        map_buf[0] = '\0';
        for (uint32_t et = 9U; et <= 18U; et++) {
            if (rm->eng_rl_pri[et] == 0U)
                continue;
            struct { uint32_t ceEngineType; uint32_t pceMask; } pm = { et, 0U };
            struct { uint32_t ceEngineType; uint8_t capsTbl[2]; uint8_t pad[2]; } cp = { et, { 0U, 0U }, { 0U, 0U } };
            uint32_t pst = 0U, cst = 0U;
            int prc = nvgpu_rm_ctrl(rm, rm->h_subdevice, CTRL_CMD_CE_GET_CE_PCE_MASK,
                                    &pm, sizeof(pm), &pst);
            int crc = nvgpu_rm_ctrl(rm, rm->h_subdevice, CTRL_CMD_CE_GET_CAPS_V2,
                                    &cp, sizeof(cp), &cst);
            rm->ce_pce_mask[et] = (prc == 0 && pst == 0U) ? pm.pceMask : 0U;
            rm->ce_caps[et]     = (crc == 0 && cst == 0U)
                                  ? (uint16_t)(cp.capsTbl[0] | ((uint16_t)cp.capsTbl[1] << 8))
                                  : 0U;
            if (getenv("NVGPU_DUMP_ENGINES") != NULL) {
                fprintf(stderr,
                        "[ce-pce] et=%2u (COPY%u) rlPri=0x%x chram=0x%x pce_rc=%d st=0x%x pceMask=0x%x caps_rc=%d st=0x%x caps=0x%04x\n",
                        et, et - 9U, rm->eng_rl_pri[et], rm->eng_chram_pri[et],
                        prc, pst, rm->ce_pce_mask[et], crc, cst, rm->ce_caps[et]);
            }
            if (rm->ce_pce_mask[et] != 0U && mpos < sizeof(map_buf) - 48) {
                int w = snprintf(map_buf + mpos, sizeof(map_buf) - mpos,
                                 "%sCOPY%u(et=%u,rl=0x%x,pce=0x%x,caps=0x%04x)",
                                 mpos ? " " : "", et - 9U, et,
                                 rm->eng_rl_pri[et], rm->ce_pce_mask[et], rm->ce_caps[et]);
                if (w > 0) mpos += (size_t)w;
            }
        }
        printf("[rm] CE PCE map: %s\n", mpos ? map_buf : "(none)");
    }

    CtrlCeFaultMthdBufSizeParams mbs = { 0 };
    if (nvgpu_rm_ctrl(rm, rm->h_subdevice, CTRL_CMD_CE_GET_FAULT_MTHDBUF_SIZE,
                      &mbs, sizeof(mbs), &st) == 0 && mbs.size > 0) {
        rm->ce_mthdbuf_size = mbs.size;
        printf("[rm] CE fault method buffer size = %u bytes\n", rm->ce_mthdbuf_size);
    } else {
        rm->ce_mthdbuf_size = 0x10000U;
    }

    /* 5. Initialize 57-bit MMU v3 page table pool in GDDR7 VRAM */
    if (mmu_init(&rm->mmu, rm) != 0) {
        goto fail;
    }

    /* 6. Allocate FERMI_VASPACE_A (0x90F1) as EXTERNALLY_OWNED | ENABLE_PAGE_FAULTING */
    rm->h_vaspace = next_handle(rm);
    NvVaspaceAllocParams vas_p;
    memset(&vas_p, 0, sizeof(vas_p));
    vas_p.index       = 0; /* GPU_NEW */
    vas_p.flags       = (1U << 6) | (1U << 3); /* ENABLE_PAGE_FAULTING | IS_EXTERNALLY_OWNED */
    vas_p.vaBase      = 0x00100000ULL;
    vas_p.vaSize      = (1ULL << 57) - 0x00100000ULL;
    vas_p.bigPageSize = 65536U;
    if (nvgpu_rm_alloc(rm, rm->h_device, rm->h_vaspace, FERMI_VASPACE_A,
                       &vas_p, sizeof(vas_p), &st) != 0) {
        fprintf(stderr, "[rm] FERMI_VASPACE_A alloc failed: status=0x%x\n", st);
        goto fail;
    }

    /* 7. Bind our GDDR7 VRAM PD4 root to FERMI_VASPACE_A */
    CtrlDmaSetPageDirParams pdb_p;
    memset(&pdb_p, 0, sizeof(pdb_p));
    pdb_p.physAddress = rm->mmu.pd4_pa;
    pdb_p.numEntries  = 2U; /* 57-bit PD4[56:56] has 2 entries */
    pdb_p.flags       = (0U /* APERTURE_VIDMEM */) | (1U << 3 /* ALL_CHANNELS_TRUE */);
    pdb_p.hVASpace    = rm->h_vaspace;
    pdb_p.subDeviceId = 1U;
    pdb_p.pasid       = 0xFFFFFFFFU;
    if (nvgpu_rm_ctrl(rm, rm->h_device, CTRL_CMD_DMA_SET_PAGE_DIRECTORY,
                      &pdb_p, sizeof(pdb_p), &st) != 0) {
        fprintf(stderr, "[rm] DMA_SET_PAGE_DIRECTORY failed: status=0x%x\n", st);
        goto fail;
    }
    printf("[rm] Bound 57-bit MMU v3 PD4 (vram_pa=0x%llx) to FERMI_VASPACE_A (0x%x)\n",
           (unsigned long long)rm->mmu.pd4_pa, rm->h_vaspace);

    /* 8. Create primary async Copy Engine channel (BLACKWELL_DMA_COPY_B 0xCAB5 on COPY5 / PCE 2+3) */
    NvB0B5AllocParams ce_p = {
        .version    = 1U,
        .engineType = 14U /* NV2080_ENGINE_TYPE_COPY5 */
    };
    if (nvgpu_channel_create(rm, &rm->ce_chan, 14U,
                             BLACKWELL_DMA_COPY_B, &ce_p, sizeof(ce_p)) != 0) {
        goto fail;
    }
    rm->ce_ready = true;

    /* 9. Query hardware ZCULL geometry for Mesa NVK Early-Z / Hi-Z occlusion culling */
    {
        struct {
            uint32_t widthAlignPixels;
            uint32_t heightAlignPixels;
            uint32_t pixelSquaresByAliquots;
            uint32_t aliquotTotal;
            uint32_t zcullRegionByteMultiplier;
            uint32_t zcullRegionHeaderSize;
            uint32_t zcullSubregionHeaderSize;
            uint32_t subregionCount;
            uint32_t subregionWidthAlignPixels;
            uint32_t subregionHeightAlignPixels;
        } zc;
        memset(&zc, 0, sizeof(zc));
        uint32_t zst = 0;
        int zrc = nvgpu_rm_ctrl(rm, rm->h_subdevice, 0x20801206U /* NV2080_CTRL_CMD_GR_GET_ZCULL_INFO */,
                                &zc, sizeof(zc), &zst);
        if (zrc != 0 || zc.aliquotTotal == 0) {
            /* Fallback: NV2080_CTRL_CMD_INTERNAL_STATIC_KGR_GET_ZCULL_INFO (8 engines) */
            struct {
                uint32_t vals[8][10];
            } kzc;
            memset(&kzc, 0, sizeof(kzc));
            if (nvgpu_rm_ctrl(rm, rm->h_subdevice, 0x20800a2cU, &kzc, sizeof(kzc), &zst) == 0 &&
                kzc.vals[0][3] > 0) {
                memcpy(&zc, &kzc.vals[0][0], sizeof(zc));
                zrc = 0;
            }
        }
        if (zrc == 0 && zc.aliquotTotal > 0 && zc.pixelSquaresByAliquots > 0 &&
            zc.subregionCount > 0 && zc.subregionCount <= 16U &&
            zc.subregionWidthAlignPixels > 0 && zc.subregionHeightAlignPixels > 0) {
            rm->zcull_info.width_align_pixels            = zc.widthAlignPixels;
            rm->zcull_info.height_align_pixels           = zc.heightAlignPixels;
            rm->zcull_info.pixel_squares_by_aliquots     = zc.pixelSquaresByAliquots;
            rm->zcull_info.aliquot_total                 = zc.aliquotTotal;
            rm->zcull_info.zcull_region_byte_multiplier  = zc.zcullRegionByteMultiplier;
            rm->zcull_info.zcull_region_header_size      = zc.zcullRegionHeaderSize;
            rm->zcull_info.zcull_subregion_header_size   = zc.zcullSubregionHeaderSize;
            rm->zcull_info.subregion_count               = zc.subregionCount;
            rm->zcull_info.subregion_width_align_pixels  = zc.subregionWidthAlignPixels;
            rm->zcull_info.subregion_height_align_pixels = zc.subregionHeightAlignPixels;
            rm->zcull_info.ctxsw_size = zc.aliquotTotal * zc.zcullRegionByteMultiplier +
                                        zc.zcullRegionHeaderSize + zc.zcullSubregionHeaderSize;
            rm->zcull_info.ctxsw_align = 4096U;
            rm->has_zcull_info = true;
            printf("[rm] ZCULL enabled: align=%ux%u px_per_aliq=%u aliq_total=%u subregions=%u (%ux%u) mult=%u hdr=%u/%u\n",
                   zc.widthAlignPixels, zc.heightAlignPixels, zc.pixelSquaresByAliquots,
                   zc.aliquotTotal, zc.subregionCount,
                   zc.subregionWidthAlignPixels, zc.subregionHeightAlignPixels,
                   zc.zcullRegionByteMultiplier, zc.zcullRegionHeaderSize, zc.zcullSubregionHeaderSize);
        } else {
            fprintf(stderr, "[rm] ZCULL query unavailable (rc=%d st=0x%x aliq=%u)\n",
                    zrc, zst, zc.aliquotTotal);
        }
    }

    (void)alt_ce_cands; (void)alt_ce_cnt;
    return 0;

fail:
    /* Keep DART DMA buffers pinned until caller halts/FLRs GPU via nvgpu_gsp_shutdown() */
    nvgpu_rm_free_objects(rm);
    return -1;
}

int nvgpu_rm_init_second_ce(NVGPURm *rm, const NVGPUChannel *gr_chan) {
    if (!rm || !rm->ce_ready || rm->ce2_ready || !gr_chan || !gr_chan->h_tsg) return 0;

    /* Allocate COPY0 (NV2080_ENGINE_TYPE_COPY0 = 9, physical PCE 0+1, pceMask=0x0003,
     * completely disjoint from primary COPY5's PCE 2+3 pceMask=0x000c!) as a dedicated
     * channel sharing GR0's TSG + ctxshare (matching Blackwell's GRCE architecture). */
    NVGPUChannel *ch = &rm->ce2_chan;
    memset(ch, 0, sizeof(*ch));
    ch->engine_type  = 9U; /* NV2080_ENGINE_TYPE_COPY0 */
    ch->engine_class = BLACKWELL_DMA_COPY_B;

    uint32_t mthdbuf_sz = rm->ce_mthdbuf_size ? rm->ce_mthdbuf_size : 0x10000U;
    uint64_t gpfifo_bytes = (uint64_t)NVGPU_GPFIFO_ENTRIES * 8ULL;
    uint64_t total_ring_bytes = align_up(gpfifo_bytes + NVGPU_PB_SIZE + 4096ULL, 4096ULL);

    if (alloc_dma_zero(rm->client, 4096ULL, &ch->dma_inst) != 0) return -1;
    if (alloc_dma_zero(rm->client, 4096ULL, &ch->dma_userd) != 0) return -1;
    if (alloc_dma_zero(rm->client, align_up(mthdbuf_sz, 4096ULL), &ch->dma_mthdbuf) != 0) return -1;
    if (alloc_dma_zero(rm->client, total_ring_bytes, &ch->dma_gpfifo) != 0) return -1;

    ch->gpfifo_gpu_va = nvgpu_mmu_alloc_va(rm, total_ring_bytes, 65536ULL);
    ch->pb_gpu_va     = ch->gpfifo_gpu_va + gpfifo_bytes;
    ch->sem_gpu_va    = ch->pb_gpu_va + NVGPU_PB_SIZE;
    if (nvgpu_mmu_map(rm, ch->gpfifo_gpu_va, ch->dma_gpfifo.info.first_iova,
                      total_ring_bytes, NVGPU_MMU_APERTURE_SYSMEM_COH, true) != 0) {
        return -1;
    }

    ch->userd      = (volatile uint32_t *)ch->dma_userd.mapped_ptr;
    ch->gpfifo_cpu = (uint64_t *)ch->dma_gpfifo.mapped_ptr;
    ch->pb_cpu     = (uint32_t *)((uint8_t *)ch->dma_gpfifo.mapped_ptr + gpfifo_bytes);
    ch->sem_cpu    = (volatile uint32_t *)((uint8_t *)ch->dma_gpfifo.mapped_ptr + gpfifo_bytes + NVGPU_PB_SIZE);

    uint32_t st = 0;
    ch->h_channel = next_handle(rm);
    NvChannelAllocParams ch_p;
    memset(&ch_p, 0, sizeof(ch_p));
    ch_p.gpFifoOffset  = ch->gpfifo_gpu_va;
    ch_p.gpFifoEntries = NVGPU_GPFIFO_ENTRIES;
    ch_p.flags         = 0U;
    ch_p.hContextShare = gr_chan->h_ctxshare;
    ch_p.hVASpace      = 0U;
    ch_p.engineType    = 0U; /* GR0 TSG channel */
    ch_p.subDeviceId   = 0U;
    ch_p.internalFlags = (1U << 2) | (1U << 4);
    ch_p.ProcessID     = (uint32_t)getpid();
    ch_p.instanceMem   = (NvMemoryDescParamsV18){ ch->dma_inst.info.first_iova, 4096ULL, 1U, 0U };
    ch_p.userdMem      = (NvMemoryDescParamsV18){ ch->dma_userd.info.first_iova, 512ULL, 1U, 0U };
    ch_p.ramfcMem      = (NvMemoryDescParamsV18){ ch->dma_inst.info.first_iova, 512ULL, 1U, 0U };
    ch_p.mthdbufMem    = (NvMemoryDescParamsV18){ ch->dma_mthdbuf.info.first_iova, mthdbuf_sz, 1U, 0U };

    if (nvgpu_rm_alloc(rm, gr_chan->h_tsg, ch->h_channel, BLACKWELL_CHANNEL_GPFIFO_B,
                       &ch_p, sizeof(ch_p), &st) != 0) {
        fprintf(stderr, "[rm] secondary CE channel alloc failed: status=0x%x\n", st);
        ch->h_channel = 0;
        return -1;
    }
    ch->chid = ch_p.cid;

    ch->h_engine = next_handle(rm);
    NvB0B5AllocParams ce2_p = { .version = 1U, .engineType = 9U /* COPY0 (PCE 0+1) */ };
    if (nvgpu_rm_alloc(rm, ch->h_channel, ch->h_engine, BLACKWELL_DMA_COPY_B,
                       &ce2_p, sizeof(ce2_p), &st) != 0) {
        fprintf(stderr, "[rm] secondary CE 0xCAB5 engine alloc failed: status=0x%x\n", st);
        nvgpu_rm_free(rm, gr_chan->h_tsg, ch->h_channel, &st);
        ch->h_channel = 0;
        ch->h_engine = 0;
        return -1;
    }

    uint32_t bind_eng = 1U; /* GR0/GRCE runlist */
    nvgpu_rm_ctrl(rm, ch->h_channel, CTRL_CMD_CH_BIND, &bind_eng, sizeof(bind_eng), &st);
    CtrlGpfifoScheduleParams sched = { .bEnable = 1, .bSkipSubmit = 0, .bSkipEnable = 0 };
    nvgpu_rm_ctrl(rm, ch->h_channel, CTRL_CMD_CH_GPFIFO_SCHEDULE, &sched, sizeof(sched), &st);
    nvgpu_rm_ctrl(rm, gr_chan->h_tsg, CTRL_CMD_TSG_GPFIFO_SCHEDULE, &sched, sizeof(sched), &st);

    CtrlWorkSubmitTokenParams tok = { 0 };
    if (nvgpu_rm_ctrl(rm, ch->h_channel, CTRL_CMD_CH_GET_WORK_SUBMIT_TOKEN,
                      &tok, sizeof(tok), &st) != 0) {
        nvgpu_rm_free(rm, ch->h_channel, ch->h_engine, &st);
        nvgpu_rm_free(rm, gr_chan->h_tsg, ch->h_channel, &st);
        ch->h_engine = 0;
        ch->h_channel = 0;
        return -1;
    }
    ch->work_submit_token = tok.workSubmitToken;
    /* Keep h_tsg/h_ctxshare = 0 on ce2_chan so teardown doesn't double-free GR0's TSG! */
    /* Wait: save parent h_tsg in a local? No — nvgpu_rm_free_objects runs AFTER gr_chan is destroyed
     * (which destroys gr_chan->h_tsg and recursively frees child channels!), so clearing h_tsg/h_channel
     * if gr_chan already freed its TSG is clean — let's store h_tsg only for freeing if still alive. */
    ch->h_tsg = 0;
    ch->h_ctxshare = 0;

    /* Quick 100 ms NOP liveness check on PCE 0+1 */
    uint32_t seq = ++ch->sem_seq;
    uint32_t pb[8];
    uint32_t n = 0;
    pb[n++] = pb_hdr_incr(4, CE_SET_OBJECT, 1);
    pb[n++] = ch->engine_class;
    pb[n++] = pb_hdr_incr(4, CE_SET_SEMAPHORE_A, 3);
    pb[n++] = (uint32_t)(ch->sem_gpu_va >> 32);
    pb[n++] = (uint32_t)(ch->sem_gpu_va & 0xFFFFFFFFULL);
    pb[n++] = seq;
    pb[n++] = pb_hdr_incr(4, CE_LAUNCH_DMA, 1);
    pb[n++] = (1U << 2) | (1U << 3);
    if (nvgpu_channel_submit(rm, ch, pb, n) != 0 ||
        nvgpu_channel_wait_sem(ch, seq, 100) != 0) {
        fprintf(stderr, "[rm] secondary CE COPY0 NOP liveness check failed\n");
        return -1;
    }

    rm->ce2_ready = true;
    rm->ce2_engine_type = 9U;
    printf("[ch] Channel created: chid=%u engineType=9 (COPY0/PCE0+1) class=0xcab5 token=0x%08x gpfifo_va=0x%llx\n",
           ch->chid, ch->work_submit_token, (unsigned long long)ch->gpfifo_gpu_va);
    return 0;
}

void nvgpu_rm_free_objects(NVGPURm *rm) {
    if (!rm || !rm->gsp || !rm->gsp->booted) return;
    if (rm->ce2_ready) { nvgpu_channel_destroy(rm, &rm->ce2_chan); rm->ce2_ready = false; }
    nvgpu_channel_destroy(rm, &rm->ce_chan);
    rm->ce_ready = false;
    uint32_t st = 0;
    if (rm->h_vaspace)   { nvgpu_rm_free(rm, rm->h_device, rm->h_vaspace, &st);   rm->h_vaspace = 0; }
    if (rm->h_subdevice) { nvgpu_rm_free(rm, rm->h_device, rm->h_subdevice, &st); rm->h_subdevice = 0; }
    if (rm->h_device)    { nvgpu_rm_free(rm, rm->h_client, rm->h_device, &st);    rm->h_device = 0; }
    if (rm->h_client)    { nvgpu_rm_free(rm, rm->h_client, rm->h_client, &st);    rm->h_client = 0; }
}

void nvgpu_rm_free_dma(NVGPURm *rm) {
    if (!rm) return;
    nvgpu_channel_free_dma(rm->client, &rm->ce2_chan);
    nvgpu_channel_free_dma(rm->client, &rm->ce_chan);
    mmu_destroy(&rm->mmu);
    free(rm->vram_free_list);
    free(rm->va_free_list);
    free(rm->vram_allocs);
    memset(rm, 0, sizeof(*rm));
}

void nvgpu_rm_destroy(NVGPURm *rm) {
    nvgpu_rm_free_objects(rm);
    nvgpu_rm_free_dma(rm);
}
