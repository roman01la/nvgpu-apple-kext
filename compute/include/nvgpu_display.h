/*
 * nvgpu_display.h
 *
 * Direct RTX 5070 (GB205) HDMI / DisplayPort hardware display engine
 * interface (NV04_DISPLAY_COMMON 0x0073 + Blackwell NvDisplay 0xCA70/0xC970/0xCC70/0xCE70)
 * via GSP-RM.
 *
 * Supports:
 *   - Probing physical connectors (HDMI / DisplayPort) & hotplug mask
 *   - Reading display EDID, multi-mode DTD timings, VRR/Adaptive-Sync, HDR10
 *   - Hardware Core (*7D) modesetting & OR/SOR routing
 *   - Window (*7E) uncompressed block-linear & pitch GDDR7 VRAM scanout flips
 *   - 64-bit hardware Acquire & Release semaphores (zero-CPU-stall flip fences)
 *   - DisplayPort Adaptive-Sync & HDMI 2.1 VTEM VRR enable/disable
 *   - CTA-861.3 HDR10 Static Metadata InfoFrame + BT.2020 colorimetry packet
 */

#ifndef NVGPU_DISPLAY_H
#define NVGPU_DISPLAY_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "nvgpu_compute.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NVGPU_DISP_MAX_OUTPUTS 8U
#define NVGPU_DISP_MAX_MODES   8U

enum NVGPUDisplayFormat {
    NVGPU_DISP_FMT_B8G8R8A8           = 0,
    NVGPU_DISP_FMT_R8G8B8A8           = 1,
    NVGPU_DISP_FMT_A2B10G10R10        = 2,
    NVGPU_DISP_FMT_R16G16B16A16_SFLOAT = 3,
};

typedef struct NVGPUDisplayMode {
    uint32_t width;
    uint32_t height;
    uint32_t refresh_mhz;
    uint64_t pixel_clock_hz;
    uint16_t h_blank;
    uint16_t h_sync_offset;
    uint16_t h_sync_width;
    uint16_t v_blank;
    uint16_t v_sync_offset;
    uint16_t v_sync_width;
    uint8_t  h_sync_neg;
    uint8_t  v_sync_neg;
    uint8_t  pad[6];
} NVGPUDisplayMode;

typedef struct NVGPUDisplayOutput {
    uint32_t display_id;
    uint32_t display_type; /* 0=UNKNOWN, 1=CRT, 2=TV, 3=DFP(HDMI/DP) */
    uint32_t connector_type;
    bool     connected;
    bool     edid_valid;
    uint32_t edid_size;
    uint8_t  edid[512];
    uint32_t pref_width;
    uint32_t pref_height;
    uint32_t pref_refresh_hz;
    /* Parsed EDID VRR / Adaptive-Sync capabilities */
    bool     vrr_capable;
    uint32_t vrr_min_hz;
    uint32_t vrr_max_hz;
    /* Parsed CTA-861.3 HDR10 Static Metadata capabilities */
    bool     hdr10_supported;
    uint32_t hdr_max_lum_nits;
    uint32_t hdr_min_lum_nits;
    /* OR / SOR routing and enumerated non-interlaced DTD modes */
    uint32_t or_index;
    uint32_t or_type;          /* 2 = SOR */
    uint32_t or_protocol;      /* 1=SINGLE_TMDS_A, 2=SINGLE_TMDS_B, 5=DUAL_TMDS, 8=DP_A, 9=DP_B, 0xC=HDMI_FRL */
    bool     dp_adaptive_sync;
    bool     is_hdmi_sink;
    bool     audio_supported;
    uint8_t  audio_pcm_rates;  /* CTA-861 LPCM sample rate bitmask (bit 2 = 48 kHz) */
    uint8_t  audio_pcm_bits;   /* CTA-861 LPCM bit-depth mask (bit 0 = 16-bit) */
    uint8_t  audio_speakers;   /* CTA-861 Speaker Allocation byte */
    uint8_t  dp_max_rate;      /* DP link rate in 0.27 Gbps units (0x06/0x0A/0x14) */
    uint8_t  dp_max_lanes;     /* DP lane count (1, 2, 4) */
    uint8_t  dp_repeaters;     /* LTTPR repeater count */
    bool     dp_enhanced_frame;
    uint16_t edid_mfg_id;
    uint16_t edid_product_id;
    uint32_t edid_serial;
    uint16_t width_mm;
    uint16_t height_mm;
    char     monitor_name[32];
    uint32_t num_modes;
    NVGPUDisplayMode modes[NVGPU_DISP_MAX_MODES];
} NVGPUDisplayOutput;

typedef struct NVGPUDisplayVrrConfig {
    uint32_t display_id;
    bool     enable;
    uint32_t min_refresh_hz;
    uint32_t max_refresh_hz;
} NVGPUDisplayVrrConfig;

typedef struct NVGPUDisplayHdr10Metadata {
    uint32_t display_id;
    bool     enable;
    uint32_t eotf;              /* 0=SDR, 2=ST2084 PQ, 3=HLG */
    float    primaries_x[3];    /* R, G, B CIE 1931 x */
    float    primaries_y[3];    /* R, G, B CIE 1931 y */
    float    white_x;
    float    white_y;
    float    max_mastering_lum; /* nits */
    float    min_mastering_lum; /* nits */
    uint16_t max_cll;           /* nits */
    uint16_t max_fall;          /* nits */
    bool     bt2020;
} NVGPUDisplayHdr10Metadata;

typedef struct NVGPUDisplayFlipParams {
    uint32_t display_id;
    uint32_t mode_index;
    uint64_t vram_pa;
    uint32_t width;
    uint32_t height;
    uint32_t stride_bytes;
    uint32_t format;                /* enum NVGPUDisplayFormat */
    uint8_t  is_block_linear;       /* 1 = BLOCK_LINEAR, 0 = PITCH */
    uint8_t  log2_gobs_per_block_y; /* 0..5 for TuringColor2D GOBs */
    uint8_t  tearing_immediate;     /* 1 = IMMEDIATE, 0 = NON_TEARING */
    uint8_t  pad;
    uint64_t acq_sem_iova;          /* 16B-aligned DART IOVA of 64-bit GPU render semaphore, or 0 */
    uint64_t acq_sem_val;           /* 64-bit payload to wait for before scanout */
} NVGPUDisplayFlipParams;

typedef struct NVGPUDisplayInfo {
    uint32_t disp_class;          /* e.g. 0xCA70 / 0xC970 / 0xCC70 / 0xCE70 */
    uint32_t num_heads;
    uint32_t num_windows;
    uint32_t supported_mask;
    uint32_t connected_mask;
    uint32_t num_outputs;
    NVGPUDisplayOutput outputs[NVGPU_DISP_MAX_OUTPUTS];
    bool     core_chan_ready;
    bool     win_chan_ready;
} NVGPUDisplayInfo;

typedef struct NVGPUDisplay NVGPUDisplay;

/* Initialize NV_DISPLAY (NV04_DISPLAY_COMMON + Blackwell NV_DISPLAY) on a live NVGPUContext. */
int  nvgpu_disp_init(NVGPUContext *ctx, NVGPUDisplay **out_disp, NVGPUDisplayInfo *out_info);
void nvgpu_disp_destroy(NVGPUDisplay *disp);

/* DART-safe two-phase teardown: free RM handles before FLR, DMA pages after BusMaster=0. */
void nvgpu_disp_shutdown_rm(NVGPUDisplay *disp);
void nvgpu_disp_free_dma(NVGPUDisplay *disp);

/* Re-probe connected physical monitors & EDIDs. */
int  nvgpu_disp_probe(NVGPUDisplay *disp, NVGPUDisplayInfo *out_info);

/* Program Core (*7D) mode timings, tile/phywin ownership, viewport, and OR/SOR routing. */
int  nvgpu_disp_modeset(NVGPUDisplay *disp, uint32_t display_id, uint32_t mode_index);

/* Queue a Window (*7E) scanout flip with optional 64-bit GPU acquire semaphore & release fence. */
int  nvgpu_disp_flip(NVGPUDisplay *disp, const NVGPUDisplayFlipParams *flip, uint64_t *out_flip_seq);

/* Wait for a flip sequence to complete via the 64-bit hardware release semaphore. */
int  nvgpu_disp_wait_flip(NVGPUDisplay *disp, uint32_t display_id,
                          uint64_t flip_seq, uint64_t timeout_ns);

/* Lock-free read of the latest completed flip sequence for display_id. */
uint64_t nvgpu_disp_get_completed_flip(NVGPUDisplay *disp, uint32_t display_id);

/* Convenience synchronous pitch B8G8R8A8 scanout wrapper (returns -ENOTSUP when uninitialized). */
int  nvgpu_disp_scanout_vram(NVGPUDisplay *disp, uint32_t display_id,
                             uint64_t vram_pa, uint32_t width, uint32_t height,
                             uint32_t stride_bytes);

/* Enable/disable DisplayPort Adaptive-Sync or HDMI 2.1 VTEM VRR. */
int  nvgpu_disp_set_vrr(NVGPUDisplay *disp, const NVGPUDisplayVrrConfig *cfg);

/* Send CTA-861.3 HDR10 Static Metadata InfoFrame + BT.2020 colorimetry packet. */
int  nvgpu_disp_set_hdr10_metadata(NVGPUDisplay *disp, const NVGPUDisplayHdr10Metadata *meta);

/* Hardware 128x128 ARGB8888 premultiplied cursor configuration & PIO position update. */
#define NVGPU_DISP_CURSOR_SIDE 128U

typedef struct NVGPUDisplayCursorParams {
    uint32_t display_id;
    uint32_t visible;     /* 1 = show at (x, y), 0 = hide */
    int32_t  x;
    int32_t  y;
    uint64_t vram_pa;     /* 4 KB-aligned VRAM PA of 128x128 A8R8G8B8 surface (0 = keep previous) */
} NVGPUDisplayCursorParams;

int  nvgpu_disp_set_cursor(NVGPUDisplay *disp, const NVGPUDisplayCursorParams *cursor);

#ifdef __cplusplus
}
#endif

#endif /* NVGPU_DISPLAY_H */
