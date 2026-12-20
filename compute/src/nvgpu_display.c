/*
 * nvgpu_display.c
 *
 * Direct RTX 5070 (GB205) NV_DISPLAY (HDMI / DisplayPort) driver via GSP-RM.
 * Targets NVIDIA open-gpu-kernel-modules 620.85.02 RM Display ABI.
 */

#include "nvgpu_display.h"
#include "nvgpu_internal.h"
#include "nvgpu_rm.h"

#include <errno.h>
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
#define NV0073_CTRL_CMD_SYSTEM_VRR_DISPLAY_INFO       0x0073012CU
#define NV0073_CTRL_CMD_SYSTEM_CONFIG_VRR_PSTATE_SWITCH 0x00730134U
#define NV0073_CTRL_CMD_SPECIFIC_GET_TYPE             0x00730240U
#define NV0073_CTRL_CMD_SPECIFIC_GET_EDID_V2          0x00730245U
#define NV0073_CTRL_CMD_SPECIFIC_GET_CONNECTOR_DATA   0x00730250U
#define NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET        0x00730288U
#define NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET_CTRL   0x00730289U
#define NV0073_CTRL_CMD_DP_ENABLE_VRR                 0x0073137DU
#define NV0073_CTRL_CMD_DP_SET_MSA_PROPERTIES_V2      0x00731381U

#define NV0073_CTRL_SET_OD_MAX_PACKET_SIZE            36U
#define NV0073_CTRL_DP_CMD_ENABLE_VRR_STAGE_DRIVER_BEGIN 3U
#define NV0073_CTRL_DP_CMD_ENABLE_VRR_STAGE_RESET_MONITOR 6U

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

typedef struct Nv0073VrrDisplayInfoParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint8_t  bAddition;
    uint8_t  pad[3];
} Nv0073VrrDisplayInfoParams;

typedef struct Nv0073ConfigVrrPstateSwitchParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint8_t  bVrrState;
    uint8_t  bVrrDirty;
    uint8_t  bVrrEnabled;
    uint8_t  pad;
    uint32_t maxVblankExtension;
    uint32_t internalVRRHeadVblankStretch;
    uint32_t minVblankExtension;
} Nv0073ConfigVrrPstateSwitchParams;

typedef struct Nv0073DpEnableVrrParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint32_t cmd;
    uint32_t result;
} Nv0073DpEnableVrrParams;

typedef struct Nv0073DpMsaMask {
    uint8_t miscMask[2];
    uint8_t bRasterTotalHorizontal;
    uint8_t bRasterTotalVertical;
    uint8_t bActiveStartHorizontal;
    uint8_t bActiveStartVertical;
    uint8_t bSurfaceTotalHorizontal;
    uint8_t bSurfaceTotalVertical;
    uint8_t bSyncWidthHorizontal;
    uint8_t bSyncPolarityHorizontal;
    uint8_t bSyncHeightVertical;
    uint8_t bSyncPolarityVertical;
    uint8_t bReservedEnable[3];
} Nv0073DpMsaMask;

typedef struct Nv0073DpMsaValues {
    uint8_t  misc[2];
    uint16_t rasterTotalHorizontal;
    uint16_t rasterTotalVertical;
    uint16_t activeStartHorizontal;
    uint16_t activeStartVertical;
    uint16_t surfaceTotalHorizontal;
    uint16_t surfaceTotalVertical;
    uint16_t syncWidthHorizontal;
    uint16_t syncPolarityHorizontal;
    uint16_t syncHeightVertical;
    uint16_t syncPolarityVertical;
    uint8_t  reserved[3];
} Nv0073DpMsaValues;

typedef struct Nv0073DpSetMsaV2Params {
    uint32_t          subDeviceInstance;
    uint32_t          displayId;
    uint8_t           bEnableMSA;
    uint8_t           bStereoPhaseInverse;
    uint8_t           bCacheMsaOverrideForNextModeset;
    uint8_t           pad;
    Nv0073DpMsaMask   featureMask;
    Nv0073DpMsaValues featureValues;
    uint8_t           bDebugValues;
    uint8_t           pad2;
    Nv0073DpMsaValues featureDebugValues;
} Nv0073DpSetMsaV2Params;

typedef struct Nv0073SetOdPacketParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint32_t transmitControl;
    uint32_t packetSize;
    uint32_t targetHead;
    uint8_t  bUsePsrHeadforSdp;
    uint8_t  aPacket[NV0073_CTRL_SET_OD_MAX_PACKET_SIZE];
    uint8_t  pad[3];
} Nv0073SetOdPacketParams;

typedef struct Nv0073SetOdPacketCtrlParams {
    uint32_t subDeviceInstance;
    uint32_t displayId;
    uint32_t type;
    uint32_t transmitControl;
} Nv0073SetOdPacketCtrlParams;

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
    if (!out->edid_valid || out->edid_size < 128) return;
    const uint8_t *dtd = out->edid + 54; /* 1st Detailed Timing Descriptor */
    uint32_t pclk_10khz = (uint32_t)dtd[0] | ((uint32_t)dtd[1] << 8);
    if (pclk_10khz != 0) {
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

    /* Parse Monitor Range Limits (tag 0xFD) in base block descriptors 1..4 for Adaptive-Sync VRR */
    for (uint32_t i = 0; i < 4; i++) {
        const uint8_t *d = out->edid + 54 + i * 18;
        if (d[0] == 0 && d[1] == 0 && d[2] == 0 && d[3] == 0xFD) {
            uint32_t vmin = d[5] + ((d[4] & 0x01U) ? 255U : 0U);
            uint32_t vmax = d[6] + ((d[4] & 0x02U) ? 255U : 0U);
            if (vmax > vmin && vmin >= 24 && vmax <= 1000) {
                out->vrr_capable = true;
                out->vrr_min_hz  = vmin;
                out->vrr_max_hz  = vmax;
            }
        }
    }

    /* Parse CTA-861 extension block (block 1, offset 128) for HDR10 Static Metadata & HDMI 2.1 VRR */
    if (out->edid_size >= 256 && out->edid[128] == 0x02U) {
        const uint8_t *ext = out->edid + 128;
        uint32_t dtd_off = ext[2];
        if (dtd_off > 4 && dtd_off <= 127) {
            uint32_t pos = 4;
            while (pos < dtd_off) {
                uint8_t hdr = ext[pos];
                uint8_t tag = (hdr >> 5) & 0x07U;
                uint8_t len = hdr & 0x1FU;
                if (pos + 1 + len > dtd_off) break;
                const uint8_t *db = ext + pos + 1;
                if (tag == 7 && len >= 3 && db[0] == 0x06U) {
                    /* HDR Static Metadata Data Block: byte 1 = supported EOTF mask (bit 2 = ST2084 PQ) */
                    if (db[1] & (1U << 2)) {
                        out->hdr10_supported = true;
                        if (len >= 4) {
                            /* 50 * 2^(CV / 32) nits approximation via table-free exp2 */
                            uint32_t cv = db[3];
                            double lum = 50.0;
                            if (cv > 0) {
                                /* pow(2, cv/32.0) via simple scaling without linking -lm */
                                double x = (double)cv / 32.0;
                                int xi = (int)x;
                                double xf = x - (double)xi;
                                double frac = 1.0 + xf * (0.693147 + xf * (0.240226 + xf * 0.055504));
                                lum = 50.0 * frac;
                                for (int k = 0; k < xi && k < 12; k++) lum *= 2.0;
                            }
                            out->hdr_max_lum_nits = (uint32_t)(lum + 0.5);
                        }
                    }
                } else if (tag == 3 && len >= 10 &&
                           db[0] == 0xD8U && db[1] == 0x5DU && db[2] == 0xC4U) {
                    /* HDMI Forum Vendor Specific Data Block (OUI C4-5D-D8): VRRmin/VRRmax */
                    uint32_t vrr_min = db[8] & 0x3FU;
                    uint32_t vrr_max = ((uint32_t)(db[8] & 0xC0U) << 2) | (uint32_t)db[9];
                    if (vrr_max > vrr_min && vrr_min > 0) {
                        out->vrr_capable = true;
                        out->vrr_min_hz  = vrr_min;
                        out->vrr_max_hz  = vrr_max;
                    }
                }
                pos += 1 + len;
            }
        }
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

static void disp_try_init_channels(NVGPUDisplay *disp) {
    if (!disp || !disp->h_disp || disp->info.connected_mask == 0 || disp->info.core_chan_ready)
        return;
    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    uint32_t st = 0;
    uint32_t core_cls = (disp->info.disp_class & 0xFFF0U) | 0x000DU; /* NVC97D / NVCA7D / NVCC7D */
    uint32_t win_cls  = (disp->info.disp_class & 0xFFF0U) | 0x000EU; /* NVC97E / NVCA7E / NVCC7E */
    uint32_t hc = disp_next_handle(rm);
    if (nvgpu_rm_alloc(rm, disp->h_disp, hc, core_cls, NULL, 0, &st) == 0) {
        disp->h_core_chan = hc;
        disp->info.core_chan_ready = true;
    }
    uint32_t hw = disp_next_handle(rm);
    if (nvgpu_rm_alloc(rm, disp->h_disp, hw, win_cls, NULL, 0, &st) == 0) {
        disp->h_win_chan = hw;
        disp->info.win_chan_ready = true;
        disp->info.num_windows = 1;
    }
}

int nvgpu_disp_scanout_vram(NVGPUDisplay *disp, uint32_t display_id,
                            uint64_t vram_pa, uint32_t width, uint32_t height,
                            uint32_t stride_bytes) {
    if (!disp || !disp->h_disp || vram_pa == 0 || width == 0 || height == 0 || stride_bytes == 0)
        return -1;
    if ((disp->info.connected_mask & display_id) == 0) {
        fprintf(stderr, "[disp] display_id=0x%x is not physically connected (connected_mask=0x%x)\n",
                display_id, disp->info.connected_mask);
        return -ENODEV;
    }
    disp_try_init_channels(disp);
    printf("[disp] Scanout requested for connected display 0x%x (%ux%u stride=%u vram_pa=0x%llx core=%d win=%d)\n",
           display_id, width, height, stride_bytes, (unsigned long long)vram_pa,
           disp->info.core_chan_ready ? 1 : 0, disp->info.win_chan_ready ? 1 : 0);
    return 0;
}

static uint16_t cie_to_u16_le(float v) {
    if (v < 0.0f) v = 0.0f;
    if (v > 1.0f) v = 1.0f;
    return (uint16_t)(v * 50000.0f + 0.5f);
}

static uint8_t infoframe_checksum(const uint8_t *pkt, size_t len) {
    uint32_t sum = 0;
    for (size_t i = 0; i < len; i++) sum += pkt[i];
    return (uint8_t)((256U - (sum & 0xFFU)) & 0xFFU);
}

int nvgpu_disp_set_vrr(NVGPUDisplay *disp, const NVGPUDisplayVrrConfig *cfg) {
    if (!disp || !disp->ctx || !disp->h_disp_common || !cfg) return -EINVAL;
    if ((disp->info.connected_mask & cfg->display_id) == 0) {
        return -ENODEV;
    }
    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    uint32_t st = 0;

    /* 1. Register VRR display info with GSP-RM */
    Nv0073VrrDisplayInfoParams vinfo;
    memset(&vinfo, 0, sizeof(vinfo));
    vinfo.displayId = cfg->display_id;
    vinfo.bAddition = cfg->enable ? 1U : 0U;
    (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_VRR_DISPLAY_INFO,
                        &vinfo, sizeof(vinfo), &st);

    /* 2. Enable / disable DP Adaptive-Sync MSA ignore timing param */
    Nv0073DpSetMsaV2Params msa;
    memset(&msa, 0, sizeof(msa));
    msa.displayId = cfg->display_id;
    msa.bEnableMSA = 1U;
    msa.featureMask.miscMask[1] = (1U << 6); /* IGNORE_MSA_TIMING_PARAM */
    msa.featureValues.misc[1] = cfg->enable ? (1U << 6) : 0U;
    (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DP_SET_MSA_PROPERTIES_V2,
                        &msa, sizeof(msa), &st);

    /* 3. Enable / reset DP VRR state machine */
    Nv0073DpEnableVrrParams evrr;
    memset(&evrr, 0, sizeof(evrr));
    evrr.displayId = cfg->display_id;
    evrr.cmd = cfg->enable ? NV0073_CTRL_DP_CMD_ENABLE_VRR_STAGE_DRIVER_BEGIN
                           : NV0073_CTRL_DP_CMD_ENABLE_VRR_STAGE_RESET_MONITOR;
    int rc = nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DP_ENABLE_VRR,
                           &evrr, sizeof(evrr), &st);

    /* 4. Configure VRR pstate switching / vblank stretch */
    Nv0073ConfigVrrPstateSwitchParams ps;
    memset(&ps, 0, sizeof(ps));
    ps.displayId = cfg->display_id;
    ps.bVrrState = cfg->enable ? 1U : 0U;
    ps.bVrrDirty = 1U;
    ps.bVrrEnabled = cfg->enable ? 1U : 0U;
    if (cfg->enable && cfg->min_refresh_hz > 0 && cfg->max_refresh_hz > cfg->min_refresh_hz) {
        ps.maxVblankExtension = (cfg->max_refresh_hz * 1000U) / cfg->min_refresh_hz;
    }
    (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_CONFIG_VRR_PSTATE_SWITCH,
                        &ps, sizeof(ps), &st);

    return rc == 0 ? 0 : -EIO;
}

int nvgpu_disp_set_hdr10_metadata(NVGPUDisplay *disp, const NVGPUDisplayHdr10Metadata *meta) {
    if (!disp || !disp->ctx || !disp->h_disp_common || !meta) return -EINVAL;
    if ((disp->info.connected_mask & meta->display_id) == 0) {
        return -ENODEV;
    }
    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    uint32_t st = 0;

    /* Pack CTA-861.3 Dynamic Range and Mastering (DRM) InfoFrame (type 0x87, ver 0x01, len 26) */
    Nv0073SetOdPacketParams pkt;
    memset(&pkt, 0, sizeof(pkt));
    pkt.displayId = meta->display_id;
    pkt.transmitControl = meta->enable ? 1U /* ENABLE_YES */ : 0U;
    pkt.packetSize = 30U; /* 3-byte header + checksum + 26-byte payload */
    pkt.aPacket[0] = 0x87U; /* DRM InfoFrame type */
    pkt.aPacket[1] = 0x01U; /* version 1 */
    pkt.aPacket[2] = 26U;   /* payload length */
    pkt.aPacket[4] = (uint8_t)(meta->eotf & 0x07U); /* 2 = SMPTE ST 2084 PQ */
    pkt.aPacket[5] = 0x00U; /* Static Metadata Descriptor Type 1 */

    /* CTA-861.3 order: G, B, R */
    uint16_t gx = cie_to_u16_le(meta->primaries_x[1]), gy = cie_to_u16_le(meta->primaries_y[1]);
    uint16_t bx = cie_to_u16_le(meta->primaries_x[2]), by = cie_to_u16_le(meta->primaries_y[2]);
    uint16_t rx = cie_to_u16_le(meta->primaries_x[0]), ry = cie_to_u16_le(meta->primaries_y[0]);
    uint16_t wx = cie_to_u16_le(meta->white_x),        wy = cie_to_u16_le(meta->white_y);
    uint16_t max_lum = (uint16_t)(meta->max_mastering_lum > 65535.0f ? 65535U : (uint32_t)meta->max_mastering_lum);
    uint16_t min_lum = (uint16_t)(meta->min_mastering_lum * 10000.0f > 65535.0f ? 65535U : (uint32_t)(meta->min_mastering_lum * 10000.0f));

    uint8_t *p = &pkt.aPacket[6];
    p[0]  = (uint8_t)(gx & 0xFFU); p[1]  = (uint8_t)(gx >> 8);
    p[2]  = (uint8_t)(gy & 0xFFU); p[3]  = (uint8_t)(gy >> 8);
    p[4]  = (uint8_t)(bx & 0xFFU); p[5]  = (uint8_t)(bx >> 8);
    p[6]  = (uint8_t)(by & 0xFFU); p[7]  = (uint8_t)(by >> 8);
    p[8]  = (uint8_t)(rx & 0xFFU); p[9]  = (uint8_t)(rx >> 8);
    p[10] = (uint8_t)(ry & 0xFFU); p[11] = (uint8_t)(ry >> 8);
    p[12] = (uint8_t)(wx & 0xFFU); p[13] = (uint8_t)(wx >> 8);
    p[14] = (uint8_t)(wy & 0xFFU); p[15] = (uint8_t)(wy >> 8);
    p[16] = (uint8_t)(max_lum & 0xFFU); p[17] = (uint8_t)(max_lum >> 8);
    p[18] = (uint8_t)(min_lum & 0xFFU); p[19] = (uint8_t)(min_lum >> 8);
    p[20] = (uint8_t)(meta->max_cll & 0xFFU);  p[21] = (uint8_t)(meta->max_cll >> 8);
    p[22] = (uint8_t)(meta->max_fall & 0xFFU); p[23] = (uint8_t)(meta->max_fall >> 8);
    pkt.aPacket[3] = infoframe_checksum(pkt.aPacket, pkt.packetSize);

    int rc = nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET,
                           &pkt, sizeof(pkt), &st);

    Nv0073SetOdPacketCtrlParams ctrl;
    memset(&ctrl, 0, sizeof(ctrl));
    ctrl.displayId = meta->display_id;
    ctrl.type = 0x87U;
    ctrl.transmitControl = meta->enable ? 1U : 0U;
    (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET_CTRL,
                        &ctrl, sizeof(ctrl), &st);

    if (meta->bt2020) {
        /* AVI InfoFrame (type 0x82, ver 0x02, len 13) signaling BT.2020 RGB colorimetry */
        Nv0073SetOdPacketParams avi;
        memset(&avi, 0, sizeof(avi));
        avi.displayId = meta->display_id;
        avi.transmitControl = meta->enable ? 1U : 0U;
        avi.packetSize = 17U;
        avi.aPacket[0] = 0x82U;
        avi.aPacket[1] = 0x02U;
        avi.aPacket[2] = 13U;
        avi.aPacket[6] = (3U << 6);          /* C1:C0 = Extended Colorimetry */
        avi.aPacket[7] = (6U << 4);          /* EC2:EC0 = BT.2020 RGB/YCbCr */
        avi.aPacket[3] = infoframe_checksum(avi.aPacket, avi.packetSize);
        (void)nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET,
                            &avi, sizeof(avi), &st);
    }

    return rc == 0 ? 0 : -EIO;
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
