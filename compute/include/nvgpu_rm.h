/*
 * nvgpu_rm.h
 *
 * Standalone Blackwell (GB205 / RTX 5070) RM RPC client, 57-bit MMU v3
 * page table manager, GDDR7 VRAM allocator, GPFIFO channel manager, and
 * Copy Engine (BLACKWELL_DMA_COPY_B, 0xCAB5) DMA engine.
 */

#ifndef NVGPU_RM_H
#define NVGPU_RM_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "nvgpu_gsp.h"

#ifdef __cplusplus
extern "C" {
#endif

/* =========================================================================
 * Blackwell GB205 RM Class IDs (verified from 620.85.02 g_gpu_class_list.c)
 * ========================================================================= */
#define NV01_ROOT_CLIENT              0x00000041U
#define NV01_DEVICE_0                 0x00000080U
#define NV20_SUBDEVICE_0              0x00002080U
#define FERMI_CONTEXT_SHARE_A         0x00009067U
#define FERMI_VASPACE_A               0x000090F1U
#define KEPLER_CHANNEL_GROUP_A        0x0000A06CU
#define BLACKWELL_USERMODE_A          0x0000C761U
#define BLACKWELL_CHANNEL_GPFIFO_B    0x0000CA6FU
#define FERMI_TWOD_A                  0x0000902DU
#define BLACKWELL_INLINE_TO_MEMORY_A  0x0000CD40U
#define BLACKWELL_DMA_COPY_B          0x0000CAB5U
#define BLACKWELL_B                   0x0000CE97U
#define BLACKWELL_COMPUTE_B           0x0000CEC0U

/* Engine Types (cl2080_notification.h) */
#define NV2080_ENGINE_TYPE_GRAPHICS   0x00000001U
#define NV2080_ENGINE_TYPE_GR0        0x00000001U
#define NV2080_ENGINE_TYPE_COPY0      0x00000009U
#define NV2080_ENGINE_TYPE_COPY1      0x0000000AU
#define NV2080_ENGINE_TYPE_COPY2      0x0000000BU

/* MMU v3 Page Aperture */
#define NVGPU_MMU_APERTURE_VIDMEM        0U /* GDDR7 VRAM (PCF=0x10 L2-cached) */
#define NVGPU_MMU_APERTURE_SYSMEM_COH    2U /* Coherent DART sysmem (PCF=0x19 uncached, for GPFIFO/semaphores) */
#define NVGPU_MMU_APERTURE_SYSMEM_CACHED 6U /* Coherent DART sysmem (hw_ap=2, PCF=0x18 48MB L2-cached!) */

/* =========================================================================
 * 57-bit Blackwell MMU v3 Page Table Pool (lives in GDDR7 VRAM, lazily zeroed)
 * ========================================================================= */
#define NVGPU_MMU_POOL_PAGES 16384U /* 64 MB pool = up to 16384 4KB page-table pages (~32 GB 4KB VA) */

typedef struct NVGPUMmu {
    NVGPUClient   *client;
    NVGPUGsp      *gsp;
    uint8_t       *shadow_mem;  /* Host RAM mirror of VRAM page tables for fast CPU walks */
    uint64_t       pool_vram_pa;/* Base physical GDDR7 VRAM address of page table pool (2 MB aligned) */
    volatile uint8_t *bar1_pool_cpu; /* Optional WC BAR1 mapping of page table pool */
    uint64_t       bar1_pool_size;
    bool           bar1_wc_dirty;
    uint32_t       next_page;   /* Next free 4 KB page index in pool */
    uint16_t      *pt4k_live;   /* Live non-zero PTE count per 4 KB PT_4K page */
    uint32_t      *free_pages;  /* Reusable page indices (safe after TLB invalidation) */
    uint32_t       free_page_count;
    uint32_t      *retired_pages;/* Freed page indices awaiting HubMMU TLB/PDE invalidation */
    uint32_t       retired_page_count;
    uint64_t      *pt64k_cur_va;/* Sub-allocator for 256 B PT_64K tables (16 per 4 KB page) */
    uint64_t       pt64k_cur_pa;
    uint32_t       pt64k_rem_slots;
    uint64_t       pd4_pa;      /* Root PD4 GDDR7 VRAM physical address (page 0) */
    uint64_t      *pd4_va;      /* CPU shadow pointer to PD4 (page 0) */
    uint64_t       next_gpu_va; /* Bump GPU virtual address allocator */
} NVGPUMmu;

/* =========================================================================
 * GPFIFO + Pushbuffer Channel (used for Copy Engine and Compute Engine)
 * ========================================================================= */
#define NVGPU_GPFIFO_ENTRIES 16384U
#define NVGPU_PB_SIZE        (512U * 1024U) /* 512 KB pushbuffer ring */

#define NVGPU_CHANNEL_MAX_EXTRA_ENGINES 8U

typedef struct NVGPUGpfifoEntry {
    uint64_t addr;
    uint32_t size_bytes;
    bool     no_prefetch;
} NVGPUGpfifoEntry;

typedef struct NVGPUChannel {
    uint32_t h_tsg;
    uint32_t h_ctxshare;
    uint32_t h_channel;
    uint32_t h_engine;
    uint32_t extra_engines[NVGPU_CHANNEL_MAX_EXTRA_ENGINES];
    uint32_t num_extra_engines;
    uint32_t chid;
    uint32_t engine_type;
    uint32_t engine_class;
    uint32_t work_submit_token;

    /* DART sysmem backing for channel hardware structures */
    NVGPUDMABuffer dma_inst;     /* 4 KB instance block (RAMFC at offset 0, 512 B) */
    NVGPUDMABuffer dma_userd;    /* 4 KB USERD (GPPut at offset 0x8C) */
    NVGPUDMABuffer dma_mthdbuf;  /* CE/GR fault method buffer */
    NVGPUDMABuffer dma_gpfifo;   /* GPFIFO ring + pushbuffer + semaphore page */

    /* GPU VAs inside NVGPUMmu */
    uint64_t gpfifo_gpu_va;
    uint64_t pb_gpu_va;
    uint64_t sem_gpu_va;

    /* CPU pointers into dma_gpfifo / dma_userd */
    volatile uint32_t *userd;
    uint64_t          *gpfifo_cpu;
    uint32_t          *pb_cpu;
    volatile uint32_t *sem_cpu;

    uint32_t gp_put;
    uint32_t pb_put;    /* DWORD offset inside pushbuffer */
    uint32_t sem_seq;
    uint64_t gp_total_put;       /* Monotonic count of GPFIFO entries written (Blackwell NVCA6F has no USERD.GPGet) */
    uint64_t gp_last_marked_put; /* gp_total_put at last host GPGet marker release */
    uint64_t gp_last_ext_base;   /* Sticky PBDMA PB_SEGMENT_EXTENDED_BASE [56:40] */
    bool     shared_tsg; /* true if h_tsg/h_ctxshare belong to another channel (do not free them) */
} NVGPUChannel;

/* =========================================================================
 * Coalescing GDDR7 VRAM Free-List & Dynamic Active Allocation Tracker
 * ========================================================================= */
#define NVGPU_INIT_VRAM_ALLOCS 1024U
#define NVGPU_INIT_FREE_BLOCKS 1024U

typedef struct NVGPUVramRange {
    uint64_t base;
    uint64_t size;
} NVGPUVramRange;

typedef struct NVGPUVramAlloc {
    uint64_t gpu_va;
    uint64_t phys;
    uint64_t size;
    bool     in_use;
} NVGPUVramAlloc;

/* Hardware ZCULL geometry (matches NV2080_CTRL_GR_GET_ZCULL_INFO_PARAMS & Mesa nv_zcull_device_info) */
typedef struct NVGPUZcullInfo {
    uint32_t width_align_pixels;
    uint32_t height_align_pixels;
    uint32_t pixel_squares_by_aliquots;
    uint32_t aliquot_total;
    uint32_t zcull_region_byte_multiplier;
    uint32_t zcull_region_header_size;
    uint32_t zcull_subregion_header_size;
    uint32_t subregion_count;
    uint32_t subregion_width_align_pixels;
    uint32_t subregion_height_align_pixels;
    uint32_t ctxsw_size;
    uint32_t ctxsw_align;
} NVGPUZcullInfo;

/* =========================================================================
 * Main RM / Device Context (owns Client, Device, Subdevice, VASpace, MMU, VRAM)
 * ========================================================================= */
typedef struct NVGPURm {
    NVGPUGsp    *gsp;
    NVGPUClient *client;

    uint32_t next_handle;
    uint32_t h_client;
    uint32_t h_device;
    uint32_t h_subdevice;
    uint32_t h_vaspace;

    uint32_t ce_mthdbuf_size;
    uint32_t ce_chram_pri;
    uint32_t ce_rl_pri;
    uint32_t eng_chram_pri[32];
    uint32_t eng_rl_pri[32];
    uint32_t ce_pce_mask[32];
    uint16_t ce_caps[32];

    /* Usable GDDR7 VRAM region (FB region 0) + dynamically growing coalescing free-lists */
    uint64_t        vram_base;
    uint64_t        vram_limit;
    uint64_t        vram_cursor;
    NVGPUVramRange *vram_free_list;
    uint32_t        vram_free_count;
    uint32_t        vram_free_cap;
    NVGPUVramRange *va_free_list;
    uint32_t        va_free_count;
    uint32_t        va_free_cap;
    NVGPUVramAlloc *vram_allocs;
    uint32_t        vram_allocs_cap;
    uint64_t        vram_used_bytes;
    uint32_t        vram_active_count;

    /* 57-bit MMU v3 page tables */
    NVGPUMmu mmu;

    /* Dedicated async Copy Engine channels (BLACKWELL_DMA_COPY_B 0xCAB5):
     * ce_chan = primary (COPY5), ce2_chan = secondary distinct async CE for full-duplex H2D+D2H */
    NVGPUChannel ce_chan;
    bool         ce_ready;
    NVGPUChannel ce2_chan;
    bool         ce2_ready;
    uint32_t     ce2_engine_type;

    /* Hardware ZCULL geometry queried via NV2080_CTRL_CMD_GR_GET_ZCULL_INFO */
    bool           has_zcull_info;
    NVGPUZcullInfo zcull_info;

    /* Opt-in diagnostics: cumulative 2 MB vs 64 KB vs 4 KB MMU v3 mappings */
    uint64_t       mmu_2m_count;
    uint64_t       mmu_64k_count;
    uint64_t       mmu_4k_count;
    int            tlb_dirty;          /* Atomic flag: pending coalesced HubMMU TLB invalidate */
    uint64_t       tlb_inv_count;      /* Total HubMMU TLB invalidations issued */
    uint64_t       pt4k_reclaim_count; /* Empty PT_4K pages detached and retired */
} NVGPURm;

/* =========================================================================
 * Low-level GSP-RM RPC Wrappers
 * ========================================================================= */
uint32_t nvgpu_rm_next_handle(NVGPURm *rm);

int nvgpu_rm_alloc_for(NVGPURm *rm, uint32_t h_client, uint32_t h_parent, uint32_t h_object,
                       uint32_t h_class, void *params, uint32_t params_size,
                       uint32_t *out_status);

int nvgpu_rm_ctrl_for(NVGPURm *rm, uint32_t h_client, uint32_t h_object, uint32_t cmd,
                      void *params, uint32_t params_size,
                      uint32_t *out_status);

int nvgpu_rm_free_for(NVGPURm *rm, uint32_t h_client, uint32_t h_parent, uint32_t h_object,
                      uint32_t *out_status);

int nvgpu_rm_alloc(NVGPURm *rm, uint32_t h_parent, uint32_t h_object,
                   uint32_t h_class, void *params, uint32_t params_size,
                   uint32_t *out_status);

int nvgpu_rm_ctrl(NVGPURm *rm, uint32_t h_object, uint32_t cmd,
                  void *params, uint32_t params_size,
                  uint32_t *out_status);

int nvgpu_rm_free(NVGPURm *rm, uint32_t h_parent, uint32_t h_object,
                  uint32_t *out_status);

/* =========================================================================
 * High-level Lifecycle, MMU v3, VRAM Allocator, Channel & Copy Engine API
 * ========================================================================= */
int  nvgpu_rm_init(NVGPURm *rm, NVGPUGsp *gsp);
/* Bring up secondary Copy Engine (COPY0 / PCE 0+1 inside GR0's TSG, disjoint from COPY5 / PCE 2+3) */
int  nvgpu_rm_init_second_ce(NVGPURm *rm, const NVGPUChannel *gr_chan);
/* Phase 1: free RM objects via GSP-RM RPC while GSP is running (no DMA unmaps) */
void nvgpu_rm_free_objects(NVGPURm *rm);
/* Phase 2: free DART DMA buffers ONLY AFTER nvgpu_gsp_shutdown() has halted/FLR'd GPU */
void nvgpu_rm_free_dma(NVGPURm *rm);
void nvgpu_rm_destroy(NVGPURm *rm);

/* Map/unmap physical VRAM (aperture=0) or DART sysmem (aperture=2) at a 4KB/2MB GPU VA */
int nvgpu_mmu_map_ex(NVGPURm *rm, uint64_t gpu_va, uint64_t phys_addr,
                     uint64_t size, uint32_t aperture, uint8_t pte_kind,
                     bool invalidate_tlb);
int nvgpu_mmu_map(NVGPURm *rm, uint64_t gpu_va, uint64_t phys_addr,
                  uint64_t size, uint32_t aperture, bool invalidate_tlb);
int nvgpu_mmu_map_sparse(NVGPURm *rm, uint64_t gpu_va, uint64_t size, bool invalidate_tlb);
int nvgpu_mmu_unmap(NVGPURm *rm, uint64_t gpu_va, uint64_t size, bool invalidate_tlb);

/* Allocate/free GPU VA space (coalescing free-list + bump fallback) */
uint64_t nvgpu_mmu_alloc_va(NVGPURm *rm, uint64_t size, uint64_t align_bytes);
int      nvgpu_mmu_reserve_va_fixed(NVGPURm *rm, uint64_t gpu_va, uint64_t size);
void     nvgpu_mmu_free_va(NVGPURm *rm, uint64_t gpu_va, uint64_t size);

/* Allocate/walk PD4..PD1 VRAM physical addresses covering a 512MB VA range */
int nvgpu_mmu_get_pdes(NVGPURm *rm, uint64_t gpu_va, uint64_t out_pa[4]);

/* Attach/detach optional WC BAR1 mapping for the 2 MB-aligned MMU page-table pool */
void nvgpu_mmu_attach_bar1_pool(NVGPURm *rm, volatile uint8_t *bar1_va, uint64_t size);

/* Coalesced HubMMU TLB invalidation helpers */
int  nvgpu_mmu_invalidate_tlb(NVGPURm *rm);
void nvgpu_mmu_mark_tlb_dirty(NVGPURm *rm);
bool nvgpu_mmu_is_tlb_dirty(const NVGPURm *rm);
int  nvgpu_mmu_flush_tlb_if_dirty(NVGPURm *rm);
void nvgpu_mmu_get_page_stats(NVGPURm *rm, uint64_t *pages_2m, uint64_t *pages_4k);
void nvgpu_mmu_get_page_stats_ex(NVGPURm *rm, uint64_t *pages_2m, uint64_t *pages_64k, uint64_t *pages_4k);

/* Dump VF_MMU_FAULT, VF_MMU_FB0, optional channel state, and GSP events to stderr */
void nvgpu_rm_dump_chram(NVGPURm *rm, const NVGPUChannel *ch, const char *tag);
void nvgpu_rm_dump_fault_diag(NVGPURm *rm, const NVGPUChannel *ch, const char *reason);

/* Zero GDDR7 VRAM physical range via BAR0 PRAMIN */
void nvgpu_vram_zero(NVGPURm *rm, uint64_t vram_pa, uint64_t size);

/* Decoupled physical GDDR7 VRAM alloc/free (no VA bind; for Vulkan BOs & sparse binds) */
int  nvgpu_vram_alloc_phys(NVGPURm *rm, uint64_t size, uint64_t align, uint64_t *out_phys);
void nvgpu_vram_free_phys(NVGPURm *rm, uint64_t phys, uint64_t size);

/* Allocate/free physical GDDR7 VRAM from usable FB Region 0 and map/unmap GPU VA */
int nvgpu_vram_alloc(NVGPURm *rm, uint64_t size, uint64_t align,
                     uint64_t *out_phys, uint64_t *out_gpu_va);
int nvgpu_vram_free(NVGPURm *rm, uint64_t gpu_va);

typedef int (*NVGPUChannelPostEngineFn)(NVGPURm *rm, NVGPUChannel *ch, void *user_ctx);

/* Attach an additional engine class object (e.g. 0xCE97/0x902D/0xA140/0xCAB5) onto an existing channel */
int nvgpu_channel_add_engine(NVGPURm *rm, NVGPUChannel *ch, uint32_t engine_class,
                             const void *params, uint32_t params_size, uint32_t *out_handle);

/* Create a GPFIFO channel + bound engine object (with optional subcontext flags & post-engine hook) */
int nvgpu_channel_create_ex(NVGPURm *rm, NVGPUChannel *ch,
                            uint32_t engine_type, uint32_t engine_class,
                            uint32_t subctx_flags,
                            const void *engine_alloc_params, uint32_t engine_params_size,
                            NVGPUChannelPostEngineFn post_engine_cb, void *post_engine_ctx);

int nvgpu_channel_create(NVGPURm *rm, NVGPUChannel *ch,
                         uint32_t engine_type, uint32_t engine_class,
                         const void *engine_alloc_params, uint32_t engine_params_size);

/* Create a dedicated COPY0 (PCE 0+1) channel sharing gr_chan's TSG */
int nvgpu_channel_create_shared_ce(NVGPURm *rm, const NVGPUChannel *gr_chan, NVGPUChannel *ch);

void nvgpu_channel_destroy(NVGPURm *rm, NVGPUChannel *ch);
void nvgpu_channel_free_dma(NVGPUClient *client, NVGPUChannel *ch);

/* Low-level GPFIFO submission (direct GPU-VA pushbuf entries & inline pushbuf words + doorbell) */
int  nvgpu_channel_push_gpfifo(NVGPURm *rm, NVGPUChannel *ch,
                               const NVGPUGpfifoEntry *entries, uint32_t count,
                               bool ring_doorbell);
int  nvgpu_channel_gpfifo_try_reserve(NVGPURm *rm, NVGPUChannel *ch, uint32_t needed);
void nvgpu_channel_dump_gpfifo_timeout(NVGPURm *rm, const NVGPUChannel *ch, uint32_t needed);
int  nvgpu_channel_push_words(NVGPURm *rm, NVGPUChannel *ch,
                              const uint32_t *words, uint32_t nwords,
                              bool ring_doorbell);
void nvgpu_channel_kick(NVGPURm *rm, NVGPUChannel *ch);

/* Submit pushbuffer DWORDs via GPFIFO + ring Blackwell BAR0 doorbell */
int nvgpu_channel_submit(NVGPURm *rm, NVGPUChannel *ch, const uint32_t *words, uint32_t nwords);

/* Wait for channel semaphore to reach target_val */
int nvgpu_channel_wait_sem(NVGPUChannel *ch, uint32_t target_val, uint32_t timeout_ms);

/* Issue a synchronous or async GPU Copy Engine DMA (ce_idx=0: primary CE5, ce_idx=1: secondary CE) */
int nvgpu_ce_copy_async_ex(NVGPURm *rm, uint32_t ce_idx, uint64_t dst_gpu_va, uint64_t src_gpu_va,
                           uint64_t size, uint32_t *out_seq);
int nvgpu_ce_wait_ex(NVGPURm *rm, uint32_t ce_idx, uint32_t target_seq, uint32_t timeout_ms);
int nvgpu_ce_copy_async(NVGPURm *rm, uint64_t dst_gpu_va, uint64_t src_gpu_va,
                        uint64_t size, uint32_t *out_seq);
int nvgpu_ce_wait(NVGPURm *rm, uint32_t target_seq, uint32_t timeout_ms);
int nvgpu_ce_copy(NVGPURm *rm, uint64_t dst_gpu_va, uint64_t src_gpu_va,
                  uint64_t size, uint32_t timeout_ms);

/* Issue a Copy Engine NOP + semaphore release (connectivity test) */
int nvgpu_ce_sync_nop(NVGPURm *rm, uint32_t timeout_ms);

#ifdef __cplusplus
}
#endif

#endif /* NVGPU_RM_H */
