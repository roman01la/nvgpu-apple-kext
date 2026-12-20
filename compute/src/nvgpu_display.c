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
#include <math.h>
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

static bool edid_block_valid(const uint8_t *block) {
    unsigned sum = 0;
    for (size_t i = 0; i < 128; i++) sum += block[i];
    return (sum & 255U) == 0;
}

static void parse_edid_preferred_timing(NVGPUDisplayOutput *out) {
    static const uint8_t header[8] = { 0, 255, 255, 255, 255, 255, 255, 0 };
    out->edid_valid = out->edid_size >= 128 &&
                      !memcmp(out->edid, header, sizeof(header)) &&
                      edid_block_valid(out->edid);
    if (!out->edid_valid) return;
    const uint8_t *dtd = out->edid + 54; /* 1st Detailed Timing Descriptor */
    uint32_t pclk_10khz = (uint32_t)dtd[0] | ((uint32_t)dtd[1] << 8);
    if (pclk_10khz != 0 && !(dtd[17] & 0x80)) {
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

    /* A generic vertical range descriptor does not prove variable refresh.
     * Only use explicit capability data in complete, checksummed CTA blocks. */
    for (uint32_t i = 1; i <= out->edid[126] && (i + 1) * 128 <= out->edid_size; i++) {
        const uint8_t *ext = out->edid + i * 128;
        if (ext[0] != 0x02 || !edid_block_valid(ext)) continue;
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
                    if ((db[1] & (1U << 2)) && (db[2] & 1U)) {
                        out->hdr10_supported = true;
                        if (len >= 4 && db[3]) {
                            double lum = 50.0 * exp2((double)db[3] / 32.0);
                            out->hdr_max_lum_nits = (uint32_t)(lum + 0.5);
                            if (len >= 6 && db[5]) {
                                double fraction = db[5] / 255.0;
                                out->hdr_min_lum_nits =
                                    (uint32_t)(lum * fraction * fraction / 100.0 + 0.5);
                            }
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
    if (!rm) return -ENODEV;
    uint32_t st = 0;

    if (out_info) memset(out_info, 0, sizeof(*out_info));
    memset(disp->info.outputs, 0, sizeof(disp->info.outputs));
    disp->info.num_heads = 0;
    disp->info.num_outputs    = 0;
    disp->info.supported_mask = 0;
    disp->info.connected_mask = 0;

    /* 1. Query number of display heads */
    Nv0073NumHeadsParams nh;
    memset(&nh, 0, sizeof(nh));
    if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_GET_NUM_HEADS,
                      &nh, sizeof(nh), &st) == 0 && !st) {
        disp->info.num_heads = nh.numHeads;
    }

    /* 2. Query supported display ID bitmask */
    Nv0073SupportedParams sup;
    memset(&sup, 0, sizeof(sup));
    if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED,
                      &sup, sizeof(sup), &st) == 0 && !st) {
        disp->info.supported_mask = sup.displayMask;
    } else return -EIO;

    /* 3. Query currently connected (hotplug) display ID bitmask */
    Nv0073ConnectStateParams cs;
    memset(&cs, 0, sizeof(cs));
    cs.displayMask = disp->info.supported_mask;
    if (disp->info.supported_mask != 0) {
        if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE,
                      &cs, sizeof(cs), &st) != 0 || st) return -EIO;
        disp->info.connected_mask = cs.displayMask & disp->info.supported_mask;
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
                          &tp, sizeof(tp), &st) == 0 && !st) {
            out->display_type = tp.displayType;
        }

        Nv0073GetConnectorDataParams cd;
        memset(&cd, 0, sizeof(cd));
        cd.displayId = bit;
        if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_GET_CONNECTOR_DATA,
                          &cd, sizeof(cd), &st) == 0 && !st && cd.count > 0) {
            out->connector_type = cd.data[0].type;
        }

        if (out->connected) {
            Nv0073GetEdidV2Params *ed = (Nv0073GetEdidV2Params *)calloc(1, sizeof(*ed));
            if (ed) {
                ed->displayId  = bit;
                ed->bufferSize = sizeof(ed->edidBuffer);
                if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_GET_EDID_V2,
                                  ed, sizeof(*ed), &st) == 0 && !st && ed->bufferSize >= 128) {
                    uint32_t cpy = ed->bufferSize > sizeof(out->edid) ? sizeof(out->edid) : ed->bufferSize;
                    memcpy(out->edid, ed->edidBuffer, cpy);
                    out->edid_size  = cpy;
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
                       NULL, 0, &st) != 0 || st) {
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
        if (nvgpu_rm_alloc(rm, rm->h_device, h, disp_classes[i], NULL, 0, &st) == 0 && !st) {
            disp->h_disp          = h;
            disp->info.disp_class = disp_classes[i];
            break;
        }
    }

    int rc = nvgpu_disp_probe(disp, out_info);
    if (rc != 0) {
        nvgpu_disp_destroy(disp);
        return rc;
    }

    printf("[disp] NV_DISPLAY online: common=0x0073 class=0x%04x heads=%u supported=0x%x connected=0x%x (%u outputs)\n",
           disp->info.disp_class, disp->info.num_heads,
           disp->info.supported_mask, disp->info.connected_mask, disp->info.num_outputs);

    *out_disp = disp;
    return 0;
}

static const NVGPUDisplayOutput *connected_output(const NVGPUDisplay *disp, uint32_t id) {
    for (uint32_t i = 0; i < disp->info.num_outputs; ++i) {
        const NVGPUDisplayOutput *out = &disp->info.outputs[i];
        if (out->connected && out->display_id == id) return out;
    }
    return NULL;
}

int nvgpu_disp_scanout_vram(NVGPUDisplay *disp, uint32_t display_id,
                            uint64_t vram_pa, uint32_t width, uint32_t height,
                            uint32_t stride_bytes) {
    if (!disp || !display_id || !vram_pa || !width || !height || !stride_bytes)
        return -EINVAL;
    if (!connected_output(disp, display_id)) return -ENODEV;
    /* RM channel allocation alone cannot flip an image.  Until a modeset,
     * pitch/format selection and flip completion exist, leave the GPU alone. */
    return -ENOTSUP;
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
    if (!connected_output(disp, cfg->display_id)) return -ENODEV;
    /* DRIVER_ENABLE_BEGIN alone does not complete link negotiation. Do
     * not change monitor state until the complete modeset path exists.
     * Keep the reset path available for cleanup. */
    if (cfg->enable) return -ENOTSUP;
    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    if (!rm) return -ENODEV;
    uint32_t st = 0;

    Nv0073DpEnableVrrParams evrr = {
        .displayId = cfg->display_id,
        .cmd = NV0073_CTRL_DP_CMD_ENABLE_VRR_STAGE_RESET_MONITOR,
    };
    int rc = nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DP_ENABLE_VRR,
                           &evrr, sizeof(evrr), &st);
    if (rc || st || evrr.result) return -EIO;
    Nv0073DpSetMsaV2Params msa = { .displayId = cfg->display_id, .bEnableMSA = 1 };
    msa.featureMask.miscMask[1] = (1U << 6);
    if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_DP_SET_MSA_PROPERTIES_V2,
                      &msa, sizeof(msa), &st) || st) return -EIO;
    Nv0073ConfigVrrPstateSwitchParams ps = { .displayId = cfg->display_id, .bVrrDirty = 1 };
    if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_CONFIG_VRR_PSTATE_SWITCH,
                      &ps, sizeof(ps), &st) || st) return -EIO;
    Nv0073VrrDisplayInfoParams vinfo = { .displayId = cfg->display_id };
    rc = nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SYSTEM_VRR_DISPLAY_INFO,
                       &vinfo, sizeof(vinfo), &st);
    return !rc && !st ? 0 : -EIO;
}

int nvgpu_disp_set_hdr10_metadata(NVGPUDisplay *disp, const NVGPUDisplayHdr10Metadata *meta) {
    if (!disp || !disp->ctx || !disp->h_disp_common || !meta) return -EINVAL;
    const NVGPUDisplayOutput *out = connected_output(disp, meta->display_id);
    if (!out) return -ENODEV;
    if (meta->enable && (!out->hdr10_supported || meta->eotf != 2)) return -ENOTSUP;
    if (!isfinite(meta->max_mastering_lum) || !isfinite(meta->min_mastering_lum) ||
        meta->min_mastering_lum < 0 || meta->max_mastering_lum < meta->min_mastering_lum ||
        !isfinite(meta->white_x) || !isfinite(meta->white_y)) return -EINVAL;
    for (int i = 0; i < 3; i++)
        if (!isfinite(meta->primaries_x[i]) || !isfinite(meta->primaries_y[i])) return -EINVAL;
    NVGPURm *rm = nvgpu_ctx_get_rm(disp->ctx);
    if (!rm) return -ENODEV;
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
    if (rc || st) return -EIO;

    Nv0073SetOdPacketCtrlParams ctrl;
    memset(&ctrl, 0, sizeof(ctrl));
    ctrl.displayId = meta->display_id;
    ctrl.type = 0x87U;
    ctrl.transmitControl = meta->enable ? 1U : 0U;
    if (nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET_CTRL,
                        &ctrl, sizeof(ctrl), &st) || st) return -EIO;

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
        avi.aPacket[5] = (3U << 6);          /* C1:C0 = Extended Colorimetry */
        avi.aPacket[6] = (6U << 4);          /* EC2:EC0 = BT.2020 RGB/YCbCr */
        avi.aPacket[3] = infoframe_checksum(avi.aPacket, avi.packetSize);
        rc = nvgpu_rm_ctrl(rm, disp->h_disp_common, NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET,
                            &avi, sizeof(avi), &st);
    }

    return !rc && !st ? 0 : -EIO;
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
