/* Offline display tests. From compute/ run
 * cc -std=c11 -Iinclude -Isrc -I../include -I../userspace src/nvgpu_disp_mock_test.c -o /tmp/disp_mock
 * No driver, GPU, or active display required. */
#include "nvgpu_display.c"
#include <assert.h>

static NVGPURm mock_rm;
static int calls, fail_at, frees;
NVGPURm *nvgpu_ctx_get_rm(NVGPUContext *ctx) { return &mock_rm; }

int nvgpu_rm_alloc(NVGPURm *rm, uint32_t parent, uint32_t handle,
                   uint32_t cls, void *data, uint32_t size, uint32_t *status) {
    *status = 0;
    return 0;
}

int nvgpu_rm_free(NVGPURm *rm, uint32_t parent, uint32_t handle, uint32_t *status) {
    ++frees;
    *status = 0;
    return 0;
}

int nvgpu_rm_ctrl(NVGPURm *rm, uint32_t handle, uint32_t cmd, void *data,
                  uint32_t size, uint32_t *status) {
    *status = ++calls == fail_at;
    if (cmd == NV0073_CTRL_CMD_SPECIFIC_SET_OD_PACKET) {
        const Nv0073SetOdPacketParams *pkt = data;
        assert(pkt->packetSize == pkt->aPacket[2] + 4U);
        assert(infoframe_checksum(pkt->aPacket, pkt->packetSize) == 0);
        if (pkt->aPacket[0] == 0x82)
            assert(pkt->aPacket[5] == 0xc0 && pkt->aPacket[6] == 0x60);
    }
    return 0;
}

static void checksum(uint8_t *b) {
    b[127] = infoframe_checksum(b, 127);
}

int main(void) {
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
    puts("display mock tests passed");
}
