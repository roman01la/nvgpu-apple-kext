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

/* Wait for a specific GR0 semaphore ticket (or all queued work via nvgpu_sync). */
int nvgpu_wait_ticket(NVGPUContext *ctx, uint32_t ticket, uint32_t timeout_ms);
int nvgpu_sync(NVGPUContext *ctx, uint32_t timeout_ms);

#ifdef __cplusplus
}
#endif

#endif /* NVGPU_COMPUTE_H */
