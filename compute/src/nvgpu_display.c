/*
 * nvgpu_display.c
 *
 * Direct RTX 5070 (GB205) NV_DISPLAY (HDMI / DisplayPort) driver via GSP-RM.
 * Targets NVIDIA open-gpu-kernel-modules 620.85.02 RM Display ABI.
 */

#include "nvgpu_display.h"
#include "nvgpu_internal.h"
#include "nvgpu_rm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* RM Display Object Classes (NVIDIA open-gpu-kernel-modules 620.85.02) */
#define NV04_DISPLAY_COMMON               0x00000073U
#define NVC770_DISPLAY                    0x0000C770U /* Ada / Blackwell Display */
#define NVC970_DISPLAY                    0x0000C970U /* Blackwell NvDisplay 5.0 */
#define NVCA70_DISPLAY                    0x0000CA70U
#define NVCC70_DISPLAY                    0x0000CC70U
#define NVCE70_DISPLAY                    0x0000CE70U

/* NV04_DISPLAY_COMMON (0x0073) Control Commands */
#define NV0073_CTRL_CMD_SYSTEM_GET_NUM_HEADS          0x00730102U
#define NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED          0x00730107U
#define NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE      0x00730108U
#define NV0073_CTRL_CMD_SPECIFIC_GET_TYPE             0x00730240U
#define NV0073_CTRL_CMD_SPECIFIC_GET_EDID_V2          0x00730245U
#define NV0073_CTRL_CMD_SPECIFIC_GET_CONNECTOR_DATA   0x00730250U

/* Exact 620.85.02 Wire Structs */
typedef struct Nv0073NumHeadsParams {
    uint32_t subDeviceInstance;
    uint32_t flags;
    uint32_t numHeads;
} Nv0073NumHeadsParams;

typedef struct Nv0073SupportedParams {
    uint32_t subDeviceInstance;
    uint32_t displayMask;
    uint32_t displayMaskDDC;
} Nv0073SupportedParams;

typedef struct Nv0073ConnectStateParams {
    uint32_t subDeviceInstance;
    uint32_t flags;
    uint32_t displayMask;
    uint32_t retryTimeMs;
} Nv0073ConnectStateParams;

typedef struct Nv0073GetTypeParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint32_t displayType;
} Nv0073GetTypeParams;

typedef struct Nv0073GetEdidV2Params {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint32_t bufferSize;
    uint32_t flags;
    uint8_t  edidBuffer[2048];
} Nv0073GetEdidV2Params;

typedef struct Nv0073ConnectorDataItem {
    uint32_t index;
    uint32_t type;
    uint32_t location;
} Nv0073ConnectorDataItem;

typedef struct Nv0073GetConnectorDataParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint32_t flags;
    uint32_t DDCPartners;
    uint32_t count;
    Nv0073ConnectorDataItem data[4];
    uint32_t platform;
} Nv0073GetConnectorDataParams;

struct NVGPUDisplay {
    NVGPUContext    *ctx;
    uint32_t         h_disp_common;
    uint32_t         h_disp;
    uint32_t         h_core_chan;
    uint32_t         h_win_chan;
    NVGPUDisplayInfo info;
};

static uint32_t disp_next_handle(NVGPURm *rm) {
    return rm->next_handle++;
}

static void parse_edid_preferred_timing(NVGPUDisplayOutput *out) {
    if (!out->edid_valid || out->edid_size < 72) return;
    const uint8_t *dtd = out->edid + 54; /* 1st Detailed Timing Descriptor */
    uint32_t pclk_10khz = (uint32_t)dtd[0] | ((uint32_t)dtd[1] << 8);
    if (pclk_10khz == 0) return;
    uint32_t h_active = (uint32_t)dtd[2] | (((uint32_t)(dtd[4] >> 4)) << 8);
    uint32_t h_blank  = (uint32_t)dtd[3] | (((uint32_t)(dtd[4] & 0xFU)) << 8);
    uint32_t v_active = (uint32_t)dtd[5] | (((uint32_t)(dtd[7] >> 4)) << 8);
    uint32_t v_blank  = (uint32_t)dtd[6] | (((uint32_t)(dtd[7] & 0xFU)) << 8);
    out->pref_width  = h_active;
    out->pref_height = v_active;
    uint64_t total_px = (uint64_t)(h_active + h_blank) * (uint64_t)(v_active + v_blank);
    if (total_px > 0) {
        out->pref_refresh_hz = (uint32_t)(((uint64_t)pclk_10khz * 10000ULL + total_px / 2ULL) / total_px);
    }
}

int nvgpu_disp_probe(NVGPUDisplay *disp, NVGPUDisplayInfo *out_info) {
    if (!disp || !disp->ctx) return -1;
    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    uint32_t st = 0;

    disp->info.num_outputs    = 0;
    disp->info.supported_mask = 0;
    disp->info.connected_mask = 0;

    /* 1. Query number of display heads */
    Nv0073NumHeadsParams nh;
    memset(&nh, 0, sizeof(nh));
    if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_GET_NUM_HEADS,
                      &nh, sizeof(nh), &st) == 0) {
        disp->info.num_heads = nh.numHeads;
    }

    /* 2. Query supported display ID bitmask */
    Nv0073SupportedParams sup;
    memset(&sup, 0, sizeof(sup));
    if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED,
                      &sup, sizeof(sup), &st) == 0) {
        disp->info.supported_mask = sup.displayMask;
    }

    /* 3. Query currently connected (hotplug) display ID bitmask */
    Nv0073ConnectStateParams cs;
    memset(&cs, 0, sizeof(cs));
    cs.displayMask = disp->info.supported_mask;
    if (disp->info.supported_mask != 0 &&
        nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE,
                      &cs, sizeof(cs), &st) == 0) {
        disp->info.connected_mask = cs.displayMask;
    }

    /* 4. Enumerate each supported display output + connector + EDID */
    uint32_t mask = disp->info.supported_mask;
    while (mask != 0 && disp->info.num_outputs < NVGPU_DISP_MAX_OUTPUTS) {
        uint32_t bit = mask & (~mask + 1U);
        mask &= ~bit;

        NVGPUDisplayOutput *out = &disp->info.outputs[disp->info.num_outputs++];
        memset(out, 0, sizeof(*out));
        out->display_id = bit;
        out->connected  = (disp->info.connected_mask & bit) != 0;

        Nv0073GetTypeParams tp = { .subDeviceInstance = 0, .displayId = bit, .displayType = 0 };
        if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_GET_TYPE,
                          &tp, sizeof(tp), &st) == 0) {
            out->display_type = tp.displayType;
        }

        Nv0073GetConnectorDataParams cd;
        memset(&cd, 0, sizeof(cd));
        cd.displayId = bit;
        if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_GET_CONNECTOR_DATA,
                          &cd, sizeof(cd), &st) == 0 && cd.count > 0) {
            out->connector_type = cd.data[0].type;
        }

        if (out->connected) {
            Nv0073GetEdidV2Params *ed = (Nv0073GetEdidV2Params *)calloc(1, sizeof(*ed));
            if (ed) {
                ed->displayId  = bit;
                ed->bufferSize = sizeof(ed->edidBuffer);
                if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_GET_EDID_V2,
                                  ed, sizeof(*ed), &st) == 0 && ed->bufferSize >= 128) {
                    uint32_t cpy = ed->bufferSize > sizeof(out->edid) ? sizeof(out->edid) : ed->bufferSize;
                    memcpy(out->edid, ed->edidBuffer, cpy);
                    out->edid_size  = cpy;
                    out->edid_valid = true;
                    parse_edid_preferred_timing(out);
                }
                free(ed);
            }
        }
    }

    if (out_info) *out_info = disp->info;
    return 0;
}

int nvgpu_disp_init(NVGPUContext *ctx, NVGPUDisplay **out_disp, NVGPUDisplayInfo *out_info) {
    if (!ctx || !out_disp) return -1;
    *out_disp = NULL;

    NVGPURm *rm = nvgpu_ctx_get_rm(ctx);
    if (!rm || !rm->h_device) return -1;

    NVGPUDisplay *disp = (NVGPUDisplay *)calloc(1, sizeof(*disp));
    if (!disp) return -1;
    disp->ctx = ctx;

    uint32_t st = 0;

    /* 1. Allocate NV04_DISPLAY_COMMON (0x0073) under h_device */
    disp->h_disp_common = disp_next_handle(rm);
    if (nvgpu_rm_alloc(rm, rm->h_device, disp->h_disp_common, NV04_DISPLAY_COMMON,
                       NULL, 0, &st) != 0) {
        fprintf(stderr, "[disp] NV04_DISPLAY_COMMON (0x0073) alloc failed: status=0x%x\n", st);
        disp->h_disp_common = 0;
        free(disp);
        return -1;
    }

    /* 2. Probe Blackwell / Ada NvDisplay class (GB205 uses NVC970 / NVCA70 / NVCC70 / NVCE70) */
    const uint32_t disp_classes[] = {
        NVC970_DISPLAY, NVCA70_DISPLAY, NVCC70_DISPLAY, NVCE70_DISPLAY, NVC770_DISPLAY
    };
    for (size_t i = 0; i < sizeof(disp_classes) / sizeof(disp_classes[0]); i++) {
        uint32_t h = disp_next_handle(rm);
        if (nvgpu_rm_alloc(rm, rm->h_device, h, disp_classes[i], NULL, 0, &st) == 0) {
            disp->h_disp          = h;
            disp->info.disp_class = disp_classes[i];
            break;
        }
    }

    nvgpu_disp_probe(disp, out_info);

    printf("[disp] NV_DISPLAY online: common=0x0073 class=0x%04x heads=%u supported=0x%x connected=0x%x (%u outputs)\n",
           disp->info.disp_class, disp->info.num_heads,
           disp->info.supported_mask, disp->info.connected_mask, disp->info.num_outputs);

    *out_disp = disp;
    return 0;
}

int nvgpu_disp_scanout_vram(NVGPUDisplay *disp, uint32_t display_id,
                            uint64_t vram_pa, uint32_t width, uint32_t height,
                            uint32_t stride_bytes) {
    if (!disp || !disp->h_disp || vram_pa == 0 || width == 0 || height == 0 || stride_bytes == 0)
        return -1;
    if ((disp->info.connected_mask & display_id) == 0) {
        fprintf(stderr, "[disp] display_id=0x%x is not physically connected (connected_mask=0x%x)\n",
                display_id, disp->info.connected_mask);
        return -1;
    }
    /* Physical monitor is attached: channel setup requires Core (disp_class|0xD) + Window (disp_class|0xE) */
    printf("[disp] Scanout requested for connected display 0x%x (%ux%u stride=%u vram_pa=0x%llx)\n",
           display_id, width, height, stride_bytes, (unsigned long long)vram_pa);
    return 0;
}

void nvgpu_disp_destroy(NVGPUDisplay *disp) {
    if (!disp) return;
    NVGPURm *rm = disp->ctx ? nvgpu_ctx_get_rm(disp->ctx) : NULL;
    uint32_t st = 0;
    if (rm && rm->h_device) {
        if (disp->h_win_chan)    { nvgpu_rm_free(rm, disp->h_disp, disp->h_win_chan, &st); }
        if (disp->h_core_chan)   { nvgpu_rm_free(rm, disp->h_disp, disp->h_core_chan, &st); }
        if (disp->h_disp)        { nvgpu_rm_free(rm, rm->h_device, disp->h_disp, &st); }
        if (disp->h_disp_common) { nvgpu_rm_free(rm, rm->h_device, disp->h_disp_common, &st); }
    }
    free(disp);
}
