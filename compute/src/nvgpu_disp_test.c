/*
 * nvgpu_disp_test.c — Live RTX 5070 (GB205) NV_DISPLAY (HDMI/DisplayPort) probe
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "nvgpu_compute.h"
#include "nvgpu_display.h"

static const char *disp_type_str(uint32_t t) {
    switch (t) {
    case 1: return "CRT";
    case 2: return "TV";
    case 3: return "DFP(HDMI/DP)";
    default: return "UNKNOWN";
    }
}

static const char *conn_type_str(uint32_t c) {
    switch (c) {
    case 0x30: return "VGA";
    case 0x45: return "DVI-D";
    case 0x46: return "DP-EXT";
    case 0x47: return "DP-INT";
    case 0x61: return "HDMI-A";
    case 0x63: return "HDMI-C";
    case 0x70: return "USB-C";
    default:   return "DP/HDMI";
    }
}

int main(int argc, char **argv) {
    const char *env_fw = getenv("NVGPU_FW_DIR");
    const char *fw_dir = (argc > 1) ? argv[1] : ((env_fw && env_fw[0]) ? env_fw : "./firmware");
    printf("================================================================\n");
    printf(" RTX 5070 (GB205) Direct NV_DISPLAY (HDMI/DP) Hardware Probe\n");
    printf("================================================================\n");

    NVGPUContext *ctx = NULL;
    int rc = nvgpu_ctx_create(fw_dir, &ctx);
    if (rc != 0) {
        fprintf(stderr, "nvgpu_ctx_create failed: %d\n", rc);
        return 1;
    }

    NVGPUDisplay *disp = NULL;
    NVGPUDisplayInfo info;
    memset(&info, 0, sizeof(info));
    rc = nvgpu_disp_init(ctx, &disp, &info);
    if (rc != 0) {
        fprintf(stderr, "nvgpu_disp_init failed: %d\n", rc);
        nvgpu_ctx_destroy(ctx);
        return 1;
    }

    printf("[disp-test] NV_DISPLAY class    : 0x%04x\n", info.disp_class);
    printf("[disp-test] Heads / Windows     : %u / %u\n", info.num_heads, info.num_windows);
    printf("[disp-test] Supported mask      : 0x%08x\n", info.supported_mask);
    printf("[disp-test] Connected mask      : 0x%08x\n", info.connected_mask);
    printf("[disp-test] Outputs discovered  : %u\n", info.num_outputs);

    for (uint32_t i = 0; i < info.num_outputs; i++) {
        const NVGPUDisplayOutput *o = &info.outputs[i];
        printf("  Output[%u]: display_id=0x%08x type=%s(%u) conn=%s(0x%x) connected=%s",
               i, o->display_id, disp_type_str(o->display_type), o->display_type,
               conn_type_str(o->connector_type), o->connector_type,
               o->connected ? "YES" : "no");
        if (o->edid_valid) {
            printf(" EDID=%uB preferred=%ux%u@%uHz name='%s' audio=%s vrr=%s",
                   o->edid_size, o->pref_width, o->pref_height, o->pref_refresh_hz,
                   o->monitor_name[0] ? o->monitor_name : "Monitor",
                   o->audio_supported ? "yes" : "no",
                   o->vrr_capable ? "yes" : "no");
        }
        printf("\n");
    }

    printf("[disp-test] Probe complete (use `nvgpu desktop --test-pattern` or `nvgpu desktop` for live HDMI/DP scanout).\n");

    nvgpu_disp_destroy(disp);
    nvgpu_ctx_destroy(ctx);
    printf("NV_DISPLAY PROBE COMPLETE!\n");
    return 0;
}
