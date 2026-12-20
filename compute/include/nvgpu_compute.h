/*
 * nvgpu_compute.h
 *
 * Standalone native macOS Blackwell (GB205 / RTX 5070, sm_120) GPU Compute SDK.
 * Drives BLACKWELL_COMPUTE_B (0xCEC0) with QMD v5.00 + BLACKWELL_DMA_COPY_B (0xCAB5)
 * directly over NVGPUDirect.kext on Apple Silicon (zero Linux VM, zero external runtime).
 */

#ifndef NVGPU_COMPUTE_H
#define NVGPU_COMPUTE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NVGPUContext NVGPUContext;

typedef struct NVGPUDeviceProps {
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t sm_version;      /* e.g. 0x0a04 = sm_120 */
    uint32_t num_gpcs;
    uint32_t num_tpc_per_gpc;
    uint32_t num_sm_per_tpc;
    uint32_t total_sms;       /* e.g. 48 on RTX 5070 */
    uint32_t max_warps_per_sm;
    uint64_t vram_size_bytes;
} NVGPUDeviceProps;

typedef struct NVGPUVramStats {
    uint64_t total_bytes;
    uint64_t used_bytes;
    uint64_t free_list_bytes;
    uint32_t active_allocs;
    uint32_t free_blocks;
} NVGPUVramStats;

typedef struct NVGPUTelemetry {
    uint32_t pstate;             /* 0=P0, 8=P8, 0xFF=unknown */
    uint32_t gpc_clk_mhz;        /* Programmed SM/GPC clock (MHz) */
    uint32_t active_gpc_clk_mhz; /* Active SM/GPC clock (MHz) */
    uint32_t dram_clk_mhz;       /* GDDR7 memory clock (MHz) */
    int32_t  gpu_temp_c;         /* Core die temperature (deg C) */
    uint32_t gpu_util_pct;       /* GPU GR/SM utilization (%) */
    uint32_t fb_util_pct;        /* GDDR7 memory controller utilization (%) */
    uint32_t nvenc_util_pct;     /* 9th-Gen NVENC utilization (%) */
    uint32_t nvdec_util_pct;     /* 6th-Gen NVDEC utilization (%) */
    uint32_t nvjpg_util_pct;     /* NVJPEG utilization (%) */
    uint32_t nvofa_util_pct;     /* Optical Flow Accelerator utilization (%) */
    uint32_t power_mw;           /* Average / TGP board power draw (mW) */
    uint32_t inst_power_mw;      /* Instantaneous board power draw (mW) */
    uint32_t power_limit_mw;     /* Enforced TDP power limit (mW) */
    uint32_t fan_rpm;            /* Primary fan speed (RPM) */
    uint64_t ptimer_ns;          /* Live 64-bit GPU PTIMER (ns) */
} NVGPUTelemetry;

typedef struct NVGPUKernel {
    uint64_t code_gpu_va;
    uint64_t code_vram_pa;
    uint32_t code_size;
    uint32_t num_gprs;
    uint32_t smem_size;
    uint32_t slm_size;
    uint32_t num_barriers;
    uint16_t local_size[3];
} NVGPUKernel;

typedef struct NVGPUChainNode {
    const NVGPUKernel *kernel;
    uint32_t           grid_x, grid_y, grid_z;
    uint32_t           block_x, block_y, block_z;
    const void        *cbuf0_args;
    uint32_t           cbuf0_size;
} NVGPUChainNode;

/* Boot RTX 5070 GSP-RM, initialize 57-bit MMU v3, Copy Engine (0xCAB5),
 * Golden GR Context, Compute Channel (0xCEC0), and max boost clocks. */
int nvgpu_ctx_create(const char *fw_dir, NVGPUContext **out_ctx);

/* DART-safe shutdown: frees RM objects, halts/FLRs GPU, drains PCIe, unmaps DMA. */
void nvgpu_ctx_destroy(NVGPUContext *ctx);

/* Query live GPU geometry, VRAM capacity, and GSP-RM telemetry (clocks, temp, P-state). */
int nvgpu_ctx_get_props(NVGPUContext *ctx, NVGPUDeviceProps *out_props);
int nvgpu_vram_get_stats(NVGPUContext *ctx, NVGPUVramStats *out_stats);
int nvgpu_get_telemetry(NVGPUContext *ctx, NVGPUTelemetry *out_tel);

/* Allocate / free aligned GDDR7 VRAM mapped into 57-bit GPU virtual address space. */
int nvgpu_buf_alloc(NVGPUContext *ctx, uint64_t size, uint64_t *out_gpu_va);
int nvgpu_buf_free(NVGPUContext *ctx, uint64_t gpu_va);

/* Zero-copy PinUserDMA: pin page-aligned host RAM into Apple Silicon DART + Blackwell 57-bit MMU v3.
 * Returns a GPU VA directly addressable by Copy Engine (0xCAB5) and SM shaders (0xCEC0) with ZERO
 * CPU staging copies. Call nvgpu_host_unpin() to sync GPU engines, unmap MMU, and release DART pin. */
int nvgpu_host_pin(NVGPUContext *ctx, void *user_ptr, uint64_t size, uint64_t *out_gpu_va);
int nvgpu_host_unpin(NVGPUContext *ctx, uint64_t gpu_va);

/* Double-buffered Copy Engine transfers (Host <-> GDDR7, GDDR7 <-> GDDR7). */
int nvgpu_memcpy_h2d(NVGPUContext *ctx, uint64_t dst_gpu_va, const void *src_host, uint64_t size);
int nvgpu_memcpy_d2h(NVGPUContext *ctx, void *dst_host, uint64_t src_gpu_va, uint64_t size);
int nvgpu_memcpy_d2d(NVGPUContext *ctx, uint64_t dst_gpu_va, uint64_t src_gpu_va, uint64_t size);

/* Non-blocking Copy Engine DMA (ce_idx=0: primary CE5, ce_idx=1: secondary async CE for full-duplex
 * simultaneous H2D + D2H over USB4) plus GPU-side cross-channel hardware semaphores (CE <-> GR0). */
int nvgpu_memcpy_async_ce(NVGPUContext *ctx, uint32_t ce_idx, uint64_t dst_gpu_va, uint64_t src_gpu_va,
                          uint64_t size, uint32_t *out_ce_ticket);
int nvgpu_ce_wait_ticket_ex(NVGPUContext *ctx, uint32_t ce_idx, uint32_t ce_ticket, uint32_t timeout_ms);
int nvgpu_gr_wait_ce_ex(NVGPUContext *ctx, uint32_t ce_idx, uint32_t ce_ticket);
int nvgpu_ce_wait_gr_ex(NVGPUContext *ctx, uint32_t ce_idx, uint32_t gr_ticket);
uint32_t nvgpu_ce_count(NVGPUContext *ctx);

int nvgpu_memcpy_async(NVGPUContext *ctx, uint64_t dst_gpu_va, uint64_t src_gpu_va,
                       uint64_t size, uint32_t *out_ce_ticket);
int nvgpu_ce_wait_ticket(NVGPUContext *ctx, uint32_t ce_ticket, uint32_t timeout_ms);
int nvgpu_ce_sync(NVGPUContext *ctx, uint32_t timeout_ms);
int nvgpu_gr_wait_ce(NVGPUContext *ctx, uint32_t ce_ticket);
int nvgpu_ce_wait_gr(NVGPUContext *ctx, uint32_t gr_ticket);

/* Upload compiled sm_120 SASS binary into GDDR7 VRAM (with 4 KB prefetch zero guard). */
int nvgpu_kernel_load_sass(NVGPUContext *ctx,
                           const void *sass_code, uint32_t sass_size,
                           uint32_t num_gprs, uint32_t smem_size,
                           uint32_t slm_size, uint32_t num_barriers,
                           NVGPUKernel *out_kernel);

/* Free a previously loaded kernel's VRAM code allocation. */
int nvgpu_kernel_unload(NVGPUContext *ctx, NVGPUKernel *k);

/* Synchronous kernel launch via QMD v5.00.
 * If out_gpu_us != NULL, stores exact on-chip GPU hardware PTIMER execution time in us
 * (falls back to host wall-clock only if hardware timestamp delta is 0). */
int nvgpu_kernel_launch(NVGPUContext *ctx, const NVGPUKernel *k,
                        uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                        uint32_t block_x, uint32_t block_y, uint32_t block_z,
                        const void *cbuf0_args, uint32_t cbuf0_size,
                        uint32_t timeout_ms, double *out_gpu_us);

/* Non-blocking async kernel launch into 64-slot QMD v5.00 ring.
 * Returns immediately after ringing doorbell; pass *out_ticket to nvgpu_wait_ticket()
 * or wait for all queued kernels via nvgpu_sync(). */
int nvgpu_kernel_launch_async(NVGPUContext *ctx, const NVGPUKernel *k,
                              uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                              uint32_t block_x, uint32_t block_y, uint32_t block_z,
                              const void *cbuf0_args, uint32_t cbuf0_size,
                              uint32_t *out_ticket);

/* Hardware QMD-chained batch launch: links `count` (1..63) identical launches via
 * NVCEC0_QMDV05_00_DEPENDENT_QMD0 and dispatches all of them with a SINGLE doorbell ring.
 * Stores exact on-chip GPU hardware total elapsed time in microseconds in *out_total_gpu_us. */
int nvgpu_kernel_launch_batch(NVGPUContext *ctx, const NVGPUKernel *k, uint32_t count,
                              uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                              uint32_t block_x, uint32_t block_y, uint32_t block_z,
                              const void *cbuf0_args, uint32_t cbuf0_size,
                              uint32_t timeout_ms, double *out_total_gpu_us);

/* Heterogeneous hardware QMD chain: links `count` (1..63) DISTINCT kernels, grids, blocks,
 * and cbuf0 argument buffers purely in GPU hardware via DEPENDENT_QMD0 (single doorbell ring!).
 * Stores exact on-chip GPU hardware total elapsed time in microseconds in *out_total_gpu_us. */
int nvgpu_kernel_launch_chain(NVGPUContext *ctx, const NVGPUChainNode *nodes, uint32_t count,
                              uint32_t timeout_ms, double *out_total_gpu_us);

/* Wait for a specific async launch ticket (or all queued launches via nvgpu_sync). */
int nvgpu_wait_ticket(NVGPUContext *ctx, uint32_t ticket, uint32_t timeout_ms);
int nvgpu_sync(NVGPUContext *ctx, uint32_t timeout_ms);

/* Read exact on-chip GPU hardware execution time (us) for a completed launch ticket. */
double nvgpu_ticket_gpu_us(NVGPUContext *ctx, uint32_t ticket);

/* Host-side channel NOP synchronization check on Compute channel (GR0). */
int nvgpu_compute_sync_nop(NVGPUContext *ctx, uint32_t timeout_ms);

/* =========================================================================
 * Blackwell Hardware Video & Media Engines:
 *   - 6th-Gen NVDEC (NVCFB0_VIDEO_DECODER, 0xCFB0, ENG 0x13)
 *   - 9th-Gen NVENC (NVCFB7_VIDEO_ENCODER, 0xCFB7, ENG 0x1B)
 *   - Hardware NVJPEG (NVCFD1_VIDEO_NVJPG, 0xCFD1, ENG 0x2B)
 *   - Optical Flow Accelerator OFA0 (NVCFFA_VIDEO_OFA, 0xCFFA, ENG 0x33)
 * ========================================================================= */
typedef struct NVGPUVideoCaps {
    uint8_t  nvdec_caps[8];
    uint8_t  nvenc_caps[6];
    uint8_t  nvjpg_caps[9];
    uint8_t  pad0;
    uint32_t nvdec_ready;
    uint32_t nvenc_ready;
    uint32_t nvjpg_ready;
    uint32_t nvdec_chid;
    uint32_t nvenc_chid;
    uint32_t nvjpg_chid;
    uint32_t ofa_ready;
    uint32_t ofa_chid;
} NVGPUVideoCaps;

typedef struct NVGPUNvdecH264Job {
    uint64_t pic_setup_va;      /* 256B-aligned GPU VA of nvdec_h264_pic_s (764 B) */
    uint64_t bitstream_va;      /* 256B-aligned GPU VA of H.264 NAL + 16B EOS */
    uint64_t slice_offsets_va;  /* 256B-aligned GPU VA of uint32_t[256] slice offsets */
    uint64_t coloc_va;          /* 256B-aligned GPU VA of colocated MV buffer */
    uint64_t mbhist_va;         /* 256B-aligned GPU VA of H.264 MB history buffer */
    uint64_t history_va;        /* 256B-aligned GPU VA of decode history buffer */
    uint64_t status_va;         /* 256B-aligned GPU VA of nvdec_status_s (56 B) */
    uint64_t luma_va;           /* 256B-aligned GPU VA of NV12 luma plane (slot 0) */
    uint64_t chroma_va;         /* 256B-aligned GPU VA of NV12 chroma plane (slot 0) */
    uint32_t frame_idx;         /* Picture index */
    uint32_t all_intra;         /* 1 for all-intra I-frame */
} NVGPUNvdecH264Job;

/* Generic multi-codec NVDEC0 (0xCFB0) decode job: H.264 (3), HEVC (7), VP9 (9), AV1 (10)
 * with full 17-slot DPB + codec-specific auxiliary methods (clc9b0.h). */
typedef struct NVGPUNvdecJob {
    uint32_t app_id;            /* SET_APPLICATION_ID: 3=H264, 7=HEVC, 9=VP9, 0x12=AV1 */
    uint32_t control_params;    /* SET_CONTROL_PARAMS: codec | gptimer | err_conceal | ... */
    uint32_t frame_idx;         /* SET_PICTURE_INDEX */
    uint32_t num_extra;         /* Number of entries in extra_method/extra_val (0..24) */
    uint64_t pic_setup_va;      /* 256B-aligned drv_pic_setup GPU VA */
    uint64_t bitstream_va;      /* 256B-aligned input bitstream GPU VA */
    uint64_t slice_offsets_va;  /* Optional (0 to skip) */
    uint64_t coloc_va;          /* Optional (0 to skip) */
    uint64_t history_va;        /* Optional (0 to skip) */
    uint64_t status_va;         /* 256B-aligned nvdec_status_s GPU VA */
    uint64_t luma_va[17];       /* 17-slot DPB luma GPU VAs (0 = unused slot) */
    uint64_t chroma_va[17];     /* 17-slot DPB chroma GPU VAs (0 = unused slot) */
    uint32_t extra_method[24];  /* Extra NVC9B0 method offsets (e.g., 0x500, 0x580..0x670) */
    uint32_t extra_is_raw[24];  /* 0 = push (extra_val >> 8), 1 = push (uint32_t)extra_val */
    uint64_t extra_val[24];     /* GPU VA or raw 32-bit method value */
} NVGPUNvdecJob;

/* Hardware NVJPEG0 (0xCFD1 / clc9d1.h) JPEG decode/encode job. */
typedef struct NVGPUNvjpgJob {
    uint32_t app_id;            /* 1 = NVJPG_DECODER, 2 = NVJPG_ENCODER */
    uint32_t control_params;    /* bit0=gptimer_on, bit1=dump_cycle_count */
    uint32_t total_core_num;    /* SET_TOTAL_CORE_NUM (0 or 1) */
    uint32_t core_index;        /* SET_PER_CORE_SET_CORE_INDEX(0) (0) */
    uint64_t pic_setup_va;      /* 256B-aligned nvjpg_drv_pic_param_s GPU VA */
    uint64_t status_va;         /* 256B-aligned nvjpg_dec_status / nvjpg_enc_status GPU VA */
    uint64_t bitstream_va;      /* 256B-aligned JPEG bitstream GPU VA */
    uint64_t cur_pic_va;        /* 256B-aligned luma / interleaved output/input GPU VA */
    uint64_t chroma_u_va;       /* 256B-aligned chroma U (or UV) plane GPU VA (0 if unused) */
    uint64_t chroma_v_va;       /* 256B-aligned chroma V plane GPU VA (0 if unused) */
} NVGPUNvjpgJob;

/* Hardware 9th-Gen NVENC0 (0xCFB7 / clc9b7.h) encode job (H.264 / HEVC / AV1). */
typedef struct NVGPUNvencJob {
    uint32_t app_id;            /* 1=H264, 3=H265, 7=AV1 */
    uint32_t control_params;    /* SET_CONTROL_PARAMS (codec | gptimer | dump_cycle_count | rcmode) */
    uint32_t frame_idx;         /* SET_PICTURE_INDEX */
    uint32_t num_extra;         /* Number of extra NVC9B7 methods (0..24) */
    uint64_t pic_setup_va;      /* 256B-aligned nvenc_h264_pic_setup_s GPU VA */
    uint64_t status_va;         /* 256B-aligned enc_status GPU VA */
    uint64_t bitstream_va;      /* 256B-aligned output bitstream GPU VA */
    uint64_t history_va;        /* 256B-aligned iohistory GPU VA (0 to skip) */
    uint64_t in_luma_va;        /* 256B-aligned input luma surface GPU VA */
    uint64_t in_chroma_u_va;    /* 256B-aligned input chroma U/UV surface GPU VA */
    uint64_t in_chroma_v_va;    /* 256B-aligned input chroma V surface GPU VA (0 to skip) */
    uint64_t recon_luma_va;     /* 256B-aligned reconstructed reference luma GPU VA (0 to skip) */
    uint64_t recon_chroma_va;   /* 256B-aligned reconstructed reference chroma GPU VA (0 to skip) */
    uint32_t extra_method[24];  /* Extra NVC9B7 method offsets (refs, coloc, per-core, etc.) */
    uint32_t extra_is_raw[24];  /* 0 = push (extra_val >> 8), 1 = push (uint32_t)extra_val */
    uint64_t extra_val[24];
} NVGPUNvencJob;

/* Bring up NVDEC0 (0xCFB0), NVENC0 (0xCFB7), NVJPEG0 (0xCFD1), and OFA0 (0xCFFA) channels. */
int nvgpu_video_init(NVGPUContext *ctx, NVGPUVideoCaps *out_caps);

/* Execute a hardware semaphore NOP on media engine (0=NVDEC0, 1=NVENC0, 2=NVJPEG0, 3=OFA0). */
int nvgpu_video_sync_nop(NVGPUContext *ctx, uint32_t engine_idx, uint32_t timeout_ms, double *out_gpu_us);

/* Submit an H.264 hardware decode frame on 6th-Gen NVDEC0 (0xCFB0) and wait for completion. */
int nvgpu_nvdec_decode_h264(NVGPUContext *ctx, const NVGPUNvdecH264Job *job,
                            uint32_t timeout_ms, double *out_gpu_us, uint32_t *out_nvdec_seq);

/* Submit an async H.264 hardware decode frame on NVDEC0 (returns immediately with semaphore ticket). */
int nvgpu_nvdec_decode_h264_async(NVGPUContext *ctx, const NVGPUNvdecH264Job *job,
                                  uint32_t *out_nvdec_seq);

/* Submit a generic multi-codec (H.264 DPB / HEVC / VP9 / AV1) hardware decode frame on NVDEC0. */
int nvgpu_nvdec_decode(NVGPUContext *ctx, const NVGPUNvdecJob *job,
                       uint32_t timeout_ms, double *out_gpu_us, uint32_t *out_nvdec_seq);

/* Submit a hardware JPEG decode/encode job on NVJPEG0 (0xCFD1) and wait for completion. */
int nvgpu_nvjpg_execute(NVGPUContext *ctx, const NVGPUNvjpgJob *job,
                        uint32_t timeout_ms, double *out_gpu_us);

/* Submit a hardware video encode job on 9th-Gen NVENC0 (0xCFB7) and wait for completion. */
int nvgpu_nvenc_encode(NVGPUContext *ctx, const NVGPUNvencJob *job,
                       uint32_t timeout_ms, double *out_gpu_us);

/* Zero-CPU-stall GPU cross-channel hardware semaphore: GR0 Compute waits for NVDEC0 frame ticket. */
int nvgpu_gr_wait_nvdec(NVGPUContext *ctx, uint32_t nvdec_seq);

#ifdef __cplusplus
}
#endif

#endif /* NVGPU_COMPUTE_H */
