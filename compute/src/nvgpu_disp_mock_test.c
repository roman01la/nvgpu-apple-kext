/* Offline display tests. From compute/ run
 * cc -std=c11 -Iinclude -Isrc -I../include -I../userspace src/nvgpu_disp_mock_test.c -o /tmp/disp_mock
 * No driver, GPU, or active display required. */
#define NVGPU_DISP_MOCK 1
#include "nvgpu_display.c"
#include <assert.h>

static NVGPURm mock_rm;
static int calls, fail_at, frees;
static uint32_t last_alloc_cls[8];
static int alloc_count;
static uint32_t pb_register_calls;
static uint32_t pb_unregister_calls;
static uint32_t lwsv_arm_calls, lwsv_disarm_calls;
static uint32_t clear_elv_calls;
static uint32_t vrr_stage_cmds[8];
static int vrr_stage_count;

/* Pushbuffer decode stats */
static bool saw_ssdm, saw_tile_mask, saw_phywin, saw_tile_size, saw_sor_ctrl;
static bool saw_core_update, saw_core_disarm;
static bool saw_win_update, saw_bl_iso, saw_pitch_iso, saw_acq_sem64, saw_rel_sem64;
static bool saw_immediate, saw_non_tearing, saw_stall_lock_on, saw_one_shot;
static bool saw_stall_lock_off, saw_continuous, saw_hdmi_vtem;
static bool saw_ring_wrap;
static uint32_t last_storage, last_planar_pitch, last_params_fmt;
static uint64_t last_acq_val, last_rel_val, last_rel_iova;
static bool auto_complete_rel_sem = true;
static uint32_t last_core_raster_size, last_core_sync_end, last_core_blank_end, last_core_blank_start;
static uint32_t last_core_pclk_lo;
static uint32_t last_core_notif_lo;
static uint8_t mock_edid_blocks[3][128];
static uint32_t mock_connector_type = 0x45U; /* DP */

NVGPURm *nvgpu_ctx_get_rm(NVGPUContext *ctx) { (void)ctx; return &mock_rm; }

int nvgpu_rm_alloc(NVGPURm *rm, uint32_t parent, uint32_t handle,
                   uint32_t cls, void *data, uint32_t size, uint32_t *status) {
    (void)rm; (void)parent; (void)handle;
    if (alloc_count < 8) last_alloc_cls[alloc_count++] = cls;
    if (cls == 0xCA7DU || cls == 0xCA7EU) {
        assert(data && size == sizeof(Nv50VaioChannelDmaAllocParams));
        const Nv50VaioChannelDmaAllocParams *ap = data;
        assert(ap->hObjectBuffer != 0 && ap->channelPBSize == 2U && ap->subDeviceId == 1U);
    }
    *status = 0;
    return 0;
}

int nvgpu_rm_free(NVGPURm *rm, uint32_t parent, uint32_t handle, uint32_t *status) {
    (void)rm; (void)parent; (void)handle;
    ++frees;
    *status = 0;
    return 0;
}

int nvgpu_rm_ctrl(NVGPURm *rm, uint32_t handle, uint32_t cmd, void *data,
                  uint32_t size, uint32_t *status) {
    (void)rm; (void)handle; (void)size;
    *status = ++calls == fail_at;
    if (cmd == NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET) {
        const Nv0073SetOdPacketParams *pkt = data;
        assert(pkt->packetSize == pkt->aPacket[2] + 4U);
        assert(infoframe_checksum(pkt->aPacket, pkt->packetSize) == 0);
        if (pkt->aPacket[0] == 0x82)
            assert(pkt->aPacket[5] == 0xc0 && pkt->aPacket[6] == 0x60);
    } else if (cmd == NV2080_CTRL_CMD_INTERNAL_DISPLAY_CHANNEL_PUSHBUFFER) {
        assert(size == sizeof(Nv2080InternalDispChanPushbufferParams));
        const Nv2080InternalDispChanPushbufferParams *pb = data;
        if (pb->valid) {
            assert(pb->addressSpace == 1U && pb->limit == NVGPU_DISP_PB_BYTES - 1U);
            assert(pb->pbTargetAperture == 3U && pb->channelPBSize == 2U);
            ++pb_register_calls;
        } else {
            ++pb_unregister_calls;
        }
    } else if (cmd == NV0073_CTRL_CMD_SYSTEM_GET_NUM_HEADS) {
        ((Nv0073NumHeadsParams *)data)->numHeads = 4;
    } else if (cmd == NV0073_CTRL_CMD_SYSTEM_GET_SUPPORTED) {
        ((Nv0073SupportedParams *)data)->displayMask = 0x2U;
    } else if (cmd == NV0073_CTRL_CMD_SYSTEM_GET_CONNECT_STATE) {
        ((Nv0073ConnectStateParams *)data)->displayMask = 0x2U;
    } else if (cmd == NV0073_CTRL_CMD_SPECIFIC_GET_CONNECTOR_DATA) {
        Nv0073GetConnectorDataParams *cd = data;
        cd->count = 1;
        cd->data[0].type = mock_connector_type;
    } else if (cmd == NV0073_CTRL_CMD_SPECIFIC_OR_GET_INFO) {
        Nv0073OrGetInfoParams *ori = data;
        ori->index = 1;
        ori->type = 2; /* SOR */
        ori->protocol = (mock_connector_type == 0x61U) ? 2U : 8U;
    } else if (cmd == NV0073_CTRL_CMD_DFP_ASSIGN_SOR) {
        Nv0073DfpAssignSorParams *asor = data;
        asor->sorAssignListWithTag[1].displayMask = asor->displayId;
        asor->sorAssignListWithTag[1].sorType = 2U;
    } else if (cmd == NV0073_CTRL_CMD_SPECIFIC_GET_EDID_V2) {
        Nv0073GetEdidV2Params *ed = data;
        memcpy(ed->edidBuffer, mock_edid_blocks, sizeof(mock_edid_blocks));
        ed->bufferSize = sizeof(mock_edid_blocks);
    } else if (cmd == NV0073_CTRL_CMD_SYSTEM_ARM_LIGHTWEIGHT_SUPERVISOR) {
        const Nv0073ArmLwsvParams *lp = data;
        if (lp->bArmLWSV) ++lwsv_arm_calls;
        else ++lwsv_disarm_calls;
    } else if (cmd == NV0073_CTRL_CMD_SYSTEM_CLEAR_ELV_BLOCK) {
        ++clear_elv_calls;
    } else if (cmd == NV0073_CTRL_CMD_DP_ENABLE_VRR) {
        const Nv0073DpEnableVrrParams *ev = data;
        if (vrr_stage_count < 8) vrr_stage_cmds[vrr_stage_count++] = ev->cmd;
    }
    return 0;
}

static void mock_kickoff(NVGPUDisplay *disp, bool is_core, uint32_t head,
                         const uint32_t *pb, uint32_t start_dw, uint32_t end_dw) {
    if (start_dw == 0 && end_dw > 0) {
        for (uint32_t k = 0; k < NVGPU_DISP_PB_DWORDS; k++) {
            if (pb[k] == EVO_DMA_JUMP_TO_ZERO) {
                saw_ring_wrap = true;
                break;
            }
        }
    }
    uint32_t rel_hi = 0, rel_lo = 0;
    uint32_t acq_hi = 0, acq_lo = 0;
    uint32_t rel_addr_hi = 0, rel_addr_lo = 0;
    for (uint32_t i = start_dw; i < end_dw; ) {
        uint32_t w = pb[i++];
        if (w == EVO_DMA_SSDM_SUBDEV0) {
            saw_ssdm = true;
            continue;
        }
        assert(((w >> 18) & 0x3FFU) == 1U);
        uint32_t mthd = w & 0xFFFCU;
        uint32_t val = pb[i++];
        if (is_core) {
            if (mthd == NVCA7D_HEAD_SET_TILE_MASK(head) && val == (1U << head)) saw_tile_mask = true;
            if (mthd == NVCA7D_WINDOW_SET_PHYSICAL(head * 2U) && val == (1U << (head * 2U))) saw_phywin = true;
            if (mthd == NVCA7D_TILE_SET_TILE_SIZE(head) && val != 0) saw_tile_size = true;
            if (mthd == NVCA7D_SOR_SET_CONTROL(1U) && (val & 0xFFU) == (1U << head)) saw_sor_ctrl = true;
            if (mthd == NVCA7D_HEAD_SET_RASTER_SIZE(head)) last_core_raster_size = val;
            if (mthd == NVCA7D_HEAD_SET_RASTER_SYNC_END(head)) last_core_sync_end = val;
            if (mthd == NVCA7D_HEAD_SET_RASTER_BLANK_END(head)) last_core_blank_end = val;
            if (mthd == NVCA7D_HEAD_SET_RASTER_BLANK_START(head)) last_core_blank_start = val;
            if (mthd == NVCA7D_HEAD_SET_PIXEL_CLOCK_FREQUENCY(head)) last_core_pclk_lo = val;
            if (mthd == NVCA7D_SET_SURFACE_ADDRESS_LO_NOTIFIER) {
                last_core_notif_lo = val;
                if (val == 0) saw_core_disarm = true;
            }
            if (mthd == NVCA7D_HEAD_SET_STALL_LOCK(head)) {
                if (val & 1U) saw_stall_lock_on = true;
                else saw_stall_lock_off = true;
            }
            if (mthd == NVCA7D_HEAD_SET_DISPLAY_RATE(head)) {
                if ((val & 3U) == 1U) saw_one_shot = true;
                else if ((val & 3U) == 0U) saw_continuous = true;
            }
            if (mthd == NVCA7D_HEAD_SET_INFOFRAME_CTRL(head) && (val & 3U) == 2U)
                saw_hdmi_vtem = true;
            if (mthd == NVCA7D_UPDATE && val == 1U) {
                saw_core_update = true;
                if (last_core_notif_lo & 1U) {
                    __atomic_store_n((uint32_t *)disp_core_notif_ptr(disp),
                                     NV_DISP_NOTIFIER_STATUS_FINISHED << NV_DISP_NOTIFIER_STATUS_SHIFT,
                                     __ATOMIC_RELEASE);
                }
            }
        } else {
            if (mthd == NVCA7E_SET_SURFACE_ADDRESS_LO_ISO(0)) {
                if (val & (1U << 1)) saw_bl_iso = true;
                else saw_pitch_iso = true;
            }
            if (mthd == NVCA7E_SET_STORAGE) last_storage = val;
            if (mthd == NVCA7E_SET_PLANAR_STORAGE(0)) last_planar_pitch = val;
            if (mthd == NVCA7E_SET_PARAMS) last_params_fmt = val;
            if (mthd == NVCA7E_SET_PRESENT_CONTROL) {
                if ((val >> 4) & 1U) saw_immediate = true;
                else saw_non_tearing = true;
            }
            if (mthd == NVCA7E_SET_ACQ_SEMAPHORE_CONTROL && (val & (1U << 15))) saw_acq_sem64 = true;
            if (mthd == NVCA7E_SET_ACQ_SEMAPHORE_VALUE_HI) acq_hi = val;
            if (mthd == NVCA7E_SET_ACQ_SEMAPHORE_VALUE) acq_lo = val;
            if (mthd == NVCA7E_SET_SEMAPHORE_CONTROL && (val & (1U << 15))) saw_rel_sem64 = true;
            if (mthd == NVCA7E_SET_SEMAPHORE_RELEASE_HI) rel_hi = val;
            if (mthd == NVCA7E_SET_SEMAPHORE_RELEASE) rel_lo = val;
            if (mthd == NVCA7E_SET_SURFACE_ADDRESS_HI_SEMAPHORE) rel_addr_hi = val;
            if (mthd == NVCA7E_SET_SURFACE_ADDRESS_LO_SEMAPHORE) rel_addr_lo = val;
            if (mthd == NVCA7E_UPDATE && val == 1U) {
                saw_win_update = true;
                last_acq_val = ((uint64_t)acq_hi << 32) | acq_lo;
                last_rel_val = ((uint64_t)rel_hi << 32) | rel_lo;
                last_rel_iova = ((uint64_t)rel_addr_hi << 32) | (rel_addr_lo & ~0xFU);
                if (auto_complete_rel_sem && (rel_addr_lo & 1U)) {
                    __atomic_store_n((uint64_t *)disp_win_rel_sem_ptr(disp, head),
                                     last_rel_val, __ATOMIC_RELEASE);
                }
            }
        }
    }
    uint32_t ctrl = is_core ? NVGPU_DISP_BAR0_CORE_BASE : NVGPU_DISP_BAR0_WIN_BASE(head * 2U);
    disp_bar0_wr32(disp, ctrl + 4U, end_dw * 4U);
}

static void checksum(uint8_t *b) {
    b[127] = infoframe_checksum(b, 127);
}

static void encode_dtd(uint8_t *dtd, uint32_t pclk_hz,
                       uint32_t h_act, uint32_t h_blk, uint32_t h_so, uint32_t h_sw,
                       uint32_t v_act, uint32_t v_blk, uint32_t v_so, uint32_t v_sw,
                       bool h_pos, bool v_pos) {
    memset(dtd, 0, 18);
    uint32_t pclk_10k = pclk_hz / 10000U;
    dtd[0] = (uint8_t)(pclk_10k & 0xFFU);
    dtd[1] = (uint8_t)((pclk_10k >> 8) & 0xFFU);
    dtd[2] = (uint8_t)(h_act & 0xFFU);
    dtd[3] = (uint8_t)(h_blk & 0xFFU);
    dtd[4] = (uint8_t)(((h_act >> 8) << 4) | ((h_blk >> 8) & 0xFU));
    dtd[5] = (uint8_t)(v_act & 0xFFU);
    dtd[6] = (uint8_t)(v_blk & 0xFFU);
    dtd[7] = (uint8_t)(((v_act >> 8) << 4) | ((v_blk >> 8) & 0xFU));
    dtd[8] = (uint8_t)(h_so & 0xFFU);
    dtd[9] = (uint8_t)(h_sw & 0xFFU);
    dtd[10] = (uint8_t)(((v_so & 0xFU) << 4) | (v_sw & 0xFU));
    dtd[11] = (uint8_t)((((h_so >> 8) & 3U) << 6) |
                        (((h_sw >> 8) & 3U) << 4) |
                        (((v_so >> 4) & 3U) << 2) |
                        ((v_sw >> 4) & 3U));
    dtd[17] = 0x18U | (h_pos ? 0x02U : 0U) | (v_pos ? 0x04U : 0U);
}

static void build_test_edid(bool with_continuous_freq, bool with_hdmi_vrr) {
    memset(mock_edid_blocks, 0, sizeof(mock_edid_blocks));
    uint8_t *b0 = (uint8_t *)mock_edid_blocks[0];
    memset(b0 + 1, 255, 6);
    b0[24] = with_continuous_freq ? 0x01U : 0x00U;
    b0[126] = 2;
    /* DTD 0: 1920x1080@60Hz (148.5 MHz) */
    encode_dtd(b0 + 54, 148500000U, 1920, 280, 88, 44, 1080, 45, 4, 5, true, true);
    /* Descriptor 1: Monitor Range Limits 48..144 Hz */
    b0[72 + 3] = 0xFDU;
    b0[72 + 5] = 48;
    b0[72 + 6] = 144;
    checksum(b0);

    uint8_t *ext = (uint8_t *)mock_edid_blocks[1];
    ext[0] = 0x02;
    uint32_t pos = 4;
    if (with_hdmi_vrr) {
        /* HDMI Forum VSDB (OUI C4-5D-D8), len=10, VRRmin=48, VRRmax=120 */
        const uint8_t vsdb[] = { (3U << 5) | 10U, 0xD8, 0x5D, 0xC4, 0x01, 0, 0, 0, 0, 48, 120 };
        memcpy(ext + pos, vsdb, sizeof(vsdb));
        pos += sizeof(vsdb);
    }
    /* HDR10 Static Metadata Data Block */
    const uint8_t hdr[] = { (7U << 5) | 4U, 0x06, 0x04, 0x01, 32 };
    memcpy(ext + pos, hdr, sizeof(hdr));
    pos += sizeof(hdr);
    ext[2] = (uint8_t)pos;
    /* Extension DTD: 2560x1440@60Hz (241.5 MHz) */
    encode_dtd(ext + pos, 241500000U, 2560, 160, 48, 32, 1440, 41, 3, 5, true, false);
    checksum(ext);
    checksum((uint8_t *)mock_edid_blocks[2]);
}

static void test_modeset_flip_vrr(bool is_hdmi) {
    mock_connector_type = is_hdmi ? 0x61U : 0x45U;
    build_test_edid(!is_hdmi, is_hdmi);
    calls = fail_at = frees = alloc_count = 0;
    pb_register_calls = pb_unregister_calls = lwsv_arm_calls = lwsv_disarm_calls = clear_elv_calls = 0;
    vrr_stage_count = 0;
    saw_ssdm = saw_tile_mask = saw_phywin = saw_tile_size = saw_sor_ctrl = false;
    saw_core_update = saw_core_disarm = saw_win_update = false;
    saw_bl_iso = saw_pitch_iso = saw_acq_sem64 = saw_rel_sem64 = false;
    saw_immediate = saw_non_tearing = saw_stall_lock_on = saw_one_shot = false;
    saw_stall_lock_off = saw_continuous = saw_hdmi_vtem = saw_ring_wrap = false;
    auto_complete_rel_sem = true;

    NVGPUContext *ctx = (NVGPUContext *)&mock_rm;
    mock_rm.h_device = 1;
    mock_rm.next_handle = 1;
    NVGPUDisplay *d = NULL;
    NVGPUDisplayInfo info;
    assert(nvgpu_disp_init(ctx, &d, &info) == 0 && d != NULL);
    assert(info.disp_class == NVCA70_DISPLAY);
    assert(info.num_outputs == 1);
    assert(info.outputs[0].num_modes == 2);
    assert(info.outputs[0].modes[0].width == 1920 && info.outputs[0].modes[0].height == 1080);
    assert(info.outputs[0].modes[1].width == 2560 && info.outputs[0].modes[1].height == 1440);
    assert(info.outputs[0].vrr_capable && info.outputs[0].vrr_min_hz == 48);
    assert(info.outputs[0].dp_adaptive_sync == !is_hdmi);

    /* Attach simulated 16 MB BAR0 & pushbuffer decoder */
    d->mock_bar0 = (uint8_t *)calloc(1, 0x01000000U);
    assert(d->mock_bar0 != NULL);
    d->mock_kickoff_cb = mock_kickoff;

    /* 1. Core (*7D) modeset */
    assert(nvgpu_disp_modeset(d, 2U, 0U) == 0);
    assert(pb_register_calls == 2U); /* Core + Window */
    assert(saw_ssdm && saw_tile_mask && saw_phywin && saw_tile_size && saw_sor_ctrl);
    assert(saw_core_update && saw_core_disarm);
    assert(last_core_raster_size == ((1125U << 16) | 2200U));
    assert(last_core_sync_end == ((4U << 16) | 43U));
    assert(last_core_blank_end == ((40U << 16) | 191U));
    assert(last_core_blank_start == ((1120U << 16) | 2111U));
    assert(last_core_pclk_lo == 148500000U);

    /* 2. Block-linear flip with 64-bit Acquire & Release semaphores */
    NVGPUDisplayFlipParams fp = {
        .display_id = 2U,
        .mode_index = 0U,
        .vram_pa = 0x10000000ULL,
        .width = 1920U,
        .height = 1080U,
        .stride_bytes = 7680U,
        .format = NVGPU_DISP_FMT_B8G8R8A8,
        .is_block_linear = 1U,
        .log2_gobs_per_block_y = 4U,
        .tearing_immediate = 0U,
        .acq_sem_iova = 0x20000000ULL,
        .acq_sem_val = 0x100000005ULL,
    };
    uint64_t seq1 = 0;
    assert(nvgpu_disp_flip(d, &fp, &seq1) == 0 && seq1 == 1ULL);
    assert(saw_win_update && saw_bl_iso && saw_non_tearing);
    assert(saw_acq_sem64 && saw_rel_sem64);
    assert(last_storage == 4U && last_planar_pitch == (7680U >> 6));
    assert(last_params_fmt == NVCA7E_FMT_A8R8G8B8);
    assert(last_acq_val == 0x100000005ULL && last_rel_val == 1ULL);
    assert(last_rel_iova == d->notif_dma.segments[0].iova + NVGPU_DISP_WIN_REL_SEM_OFF(0));
    assert(nvgpu_disp_get_completed_flip(d, 2U) == 1ULL);
    assert(nvgpu_disp_wait_flip(d, 2U, 1ULL, 0ULL) == 0);

    /* 3. Pitch IMMEDIATE flip + wait timeout/busy check */
    auto_complete_rel_sem = false;
    fp.is_block_linear = 0U;
    fp.tearing_immediate = 1U;
    fp.format = NVGPU_DISP_FMT_R16G16B16A16_SFLOAT;
    fp.acq_sem_iova = 0ULL;
    uint64_t seq2 = 0;
    assert(nvgpu_disp_flip(d, &fp, &seq2) == 0 && seq2 == 2ULL);
    assert(saw_pitch_iso && saw_immediate && last_storage == 0U);
    assert(last_params_fmt == NVCA7E_FMT_RF16_GF16_BF16_AF16);
    assert(nvgpu_disp_wait_flip(d, 2U, 2ULL, 0ULL) == -EBUSY);
    assert(nvgpu_disp_wait_flip(d, 2U, 2ULL, 2000000ULL) == -ETIMEDOUT);

    /* Complete seq2 manually and verify wait succeeds */
    __atomic_store_n((uint64_t *)disp_win_rel_sem_ptr(d, 0U), 2ULL, __ATOMIC_RELEASE);
    assert(nvgpu_disp_wait_flip(d, 2U, 2ULL, 1000000ULL) == 0);

    /* 4. Ring wrap check (>= 200 flips) */
    auto_complete_rel_sem = true;
    for (int i = 0; i < 200; i++) {
        uint64_t sq = 0;
        assert(nvgpu_disp_flip(d, &fp, &sq) == 0 && sq == (uint64_t)(3 + i));
    }
    assert(saw_ring_wrap);

    /* 5. VRR enable & disable on active modeset head */
    NVGPUDisplayVrrConfig vrr = { .display_id = 2U, .enable = true, .min_refresh_hz = 48U };
    assert(nvgpu_disp_set_vrr(d, &vrr) == 0);
    assert(saw_stall_lock_on && saw_one_shot && lwsv_arm_calls == 1 && lwsv_disarm_calls == 1);
    if (is_hdmi) {
        assert(saw_hdmi_vtem);
    } else {
        assert(vrr_stage_count == 3 &&
               vrr_stage_cmds[0] == NV0073_CTRL_DP_CMD_ENABLE_VRR_STAGE_DRIVER_BEGIN &&
               vrr_stage_cmds[1] == NV0073_CTRL_DP_CMD_ENABLE_VRR_STAGE_DRIVER_CHALLENGE &&
               vrr_stage_cmds[2] == NV0073_CTRL_DP_CMD_ENABLE_VRR_STAGE_DRIVER_CHECK);
    }
    vrr.enable = false;
    assert(nvgpu_disp_set_vrr(d, &vrr) == 0);
    assert(saw_stall_lock_off && saw_continuous && clear_elv_calls == 1);

    /* 6. Two-phase teardown */
    nvgpu_disp_shutdown_rm(d);
    assert(pb_unregister_calls == 2U);
    assert(d->h_disp == 0 && d->h_disp_common == 0 && d->h_core_chan == 0);
    assert(d->notif_ready); /* DMA pages stay pinned until phase 3 */
    free(d->mock_bar0);
    d->mock_bar0 = NULL;
    nvgpu_disp_free_dma(d);
    assert(!d->notif_ready);
    free(d);
}

int main(void) {
    /* Legacy mock assertions (must stay intact) */
    NVGPUDisplayOutput out = { .edid_size = 384, .display_id = 2, .connected = true };
    memset(out.edid + 1, 255, 6);
    out.edid[126] = 2;
    /* Generic range limits must not imply VRR. */
    out.edid[57] = 0xfd;
    out.edid[59] = 48;
    out.edid[60] = 144;
    checksum(out.edid);
    uint8_t *ext = out.edid + 256;
    const uint8_t hdr[] = {2, 3, 9, 0, 0xe4, 6, 4, 1, 32};
    memcpy(ext, hdr, sizeof(hdr));
    parse_edid_preferred_timing(&out);
    assert(out.edid_valid && !out.hdr10_supported && !out.vrr_capable);
    checksum(ext);
    out.edid[10]++;
    parse_edid_preferred_timing(&out);
    assert(!out.edid_valid && !out.hdr10_supported);
    out.edid[10]--;
    parse_edid_preferred_timing(&out);
    assert(out.edid_valid && out.hdr10_supported && out.hdr_max_lum_nits == 100);

    NVGPUContext *ctx = (NVGPUContext *)&mock_rm;
    mock_rm.h_device = mock_rm.next_handle = 1;
    NVGPUDisplay *d = NULL;
    fail_at = 2; /* GET_SUPPORTED reports an RM error on a successful transport. */
    assert(nvgpu_disp_init(ctx, &d, NULL) == -EIO && !d && frees == 2);
    calls = fail_at = 0;
    NVGPUDisplay disp = { .ctx = ctx, .h_disp_common = 1,
                          .info = { .num_outputs = 1, .outputs = { out } } };
    assert(nvgpu_disp_scanout_vram(&disp, 2, 1, 1, 1, 4) == -ENOTSUP);
    assert(nvgpu_disp_scanout_vram(&disp, 4, 1, 1, 1, 4) == -ENODEV);
    NVGPUDisplayVrrConfig cfg = { .enable = true, .display_id = 2 };
    assert(nvgpu_disp_set_vrr(&disp, &cfg) == -ENOTSUP && !calls);
    cfg.enable = false;
    for (fail_at = 1; fail_at <= 4; ++fail_at) {
        calls = 0;
        assert(nvgpu_disp_set_vrr(&disp, &cfg) == -EIO && calls == fail_at);
    }
    NVGPUDisplayHdr10Metadata meta = { .enable = true, .display_id = 2, .eotf = 2,
                                        .bt2020 = true, .max_mastering_lum = 1000 };
    for (fail_at = 1; fail_at <= 3; ++fail_at) {
        calls = 0;
        assert(nvgpu_disp_set_hdr10_metadata(&disp, &meta) == -EIO && calls == fail_at);
    }
    calls = fail_at = 0;
    assert(!nvgpu_disp_set_hdr10_metadata(&disp, &meta) && calls == 3);
    meta.white_x = NAN;
    assert(nvgpu_disp_set_hdr10_metadata(&disp, &meta) == -EINVAL && calls == 3);

    /* Full Blackwell modeset / tiled+pitch flip / 64-bit semaphores / ring wrap / VRR tests */
    test_modeset_flip_vrr(false); /* DisplayPort Adaptive-Sync */
    test_modeset_flip_vrr(true);  /* HDMI 2.1 VTEM VRR */

    puts("display mock tests passed");
}
