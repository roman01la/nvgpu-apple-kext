/*
 * nvgpu_display.h
 *
 * Direct RTX 5070 (GB205) HDMI / DisplayPort hardware display engine
 * interface (NV04_DISPLAY_COMMON 0x0073 + Blackwell NvDisplay 0xC970/0xCC70/0xCE70)
 * via GSP-RM.
 *
 * Supports:
 *   - Probing physical connectors (HDMI / DisplayPort) & hotplug mask
 *   - Reading display EDID & supported display IDs from GSP-RM
 *   - Allocating Display Core (0xC97D/0xCE7D) & Window (0xC97E/0xCE7E) channels
 *   - Direct zero-readback GDDR7 VRAM framebuffer scanout flip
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

typedef struct NVGPUDisplayInfo {
    uint32_t disp_class;          /* e.g. 0xC970 / 0xCC70 / 0xCE70 */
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

/* Re-probe connected physical monitors & EDIDs. */
int  nvgpu_disp_probe(NVGPUDisplay *disp, NVGPUDisplayInfo *out_info);

/* Allocate Display Core + Window channel and scan out a GDDR7 VRAM linear/tiled framebuffer. */
int  nvgpu_disp_scanout_vram(NVGPUDisplay *disp, uint32_t display_id,
                             uint64_t vram_pa, uint32_t width, uint32_t height,
                             uint32_t stride_bytes);

/* Configure VRR / G-Sync / Adaptive-Sync dynamic refresh on a connected display. */
int  nvgpu_disp_set_vrr(NVGPUDisplay *disp, const NVGPUDisplayVrrConfig *cfg);

/* Send CTA-861.3 HDR10 Static Metadata InfoFrame + BT.2020 colorimetry packet. */
int  nvgpu_disp_set_hdr10_metadata(NVGPUDisplay *disp, const NVGPUDisplayHdr10Metadata *meta);

#ifdef __cplusplus
}
#endif

#endif /* NVGPU_DISPLAY_H */
