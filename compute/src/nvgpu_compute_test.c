/*
 * nvgpu_compute_test.c
 *
 * Milestone 6A live hardware verification for Blackwell Compute (0xCEC0) + QMD v5.00.
 * Launches a Mesa-NAK-compiled sm_120 SASS `exit` kernel on RTX 5070 and verifies
 * hardware completion via QMD v5.00 release0 semaphore.
 */

#include "nvgpu_compute.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* Native sm_120 SASS compiled by Mesa NAK (libtinymesa.dylib):
 *   block.u 0 L0 [] -> { exit // delay=1 } -> []
 */
static const uint8_t SM120_EXIT_SASS[16] = {
    0x4d, 0x79, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x80, 0x03, 0x00, 0xc2, 0x0f, 0x00
};

int main(int argc, char **argv) {
    const char *fw_dir = (argc > 1) ? argv[1] : "compute/firmware";

    printf("=== Blackwell Compute (0xCEC0 / QMD v5.00) Smoke Test ===\n");
    NVGPUContext *ctx = NULL;
    if (nvgpu_ctx_create(fw_dir, &ctx) != 0) {
        fprintf(stderr, "FAIL: nvgpu_ctx_create failed\n");
        return 1;
    }

    NVGPUDeviceProps props;
    nvgpu_ctx_get_props(ctx, &props);
    printf("[test] Device 0x%04x:0x%04x, %u SMs, sm_version=0x%04x\n",
           props.vendor_id, props.device_id, props.total_sms, props.sm_version);

    int rc = 0;

    /* 1. Verify host NOP semaphore on GR0 */
    if (nvgpu_compute_sync_nop(ctx, 5000) != 0) {
        fprintf(stderr, "FAIL: GR0 sync NOP failed\n");
        rc = 1;
        goto done;
    }
    printf("[test] PASS: GR0 host sync NOP\n");

    /* 2. Upload sm_120 EXIT SASS kernel & launch via QMD v5.00 across 48 blocks x 32 threads */
    NVGPUKernel k;
    if (nvgpu_kernel_load_sass(ctx, SM120_EXIT_SASS, sizeof(SM120_EXIT_SASS),
                               19, 0, 0, 1, &k) != 0) {
        fprintf(stderr, "FAIL: nvgpu_kernel_load_sass failed\n");
        rc = 1;
        goto done;
    }

    double us = 0.0;
    if (nvgpu_kernel_launch(ctx, &k, 48, 1, 1, 32, 1, 1, NULL, 0, 5000, &us) != 0) {
        fprintf(stderr, "FAIL: QMD v5.00 launch #1 failed\n");
        rc = 1;
        goto done;
    }
    printf("[test] PASS: First sm_120 QMD v5.00 kernel executed across 48 blocks x 32 threads in %.1f us!\n", us);

    /* 3. Second back-to-back QMD launch to confirm clean repeat dispatch */
    if (nvgpu_kernel_launch(ctx, &k, 256, 1, 1, 128, 1, 1, NULL, 0, 5000, &us) != 0) {
        fprintf(stderr, "FAIL: QMD v5.00 launch #2 failed\n");
        rc = 1;
        goto done;
    }
    printf("[test] PASS: Second sm_120 QMD v5.00 kernel (256x128 = 32768 threads) in %.1f us!\n", us);

done:
    nvgpu_ctx_destroy(ctx);
    return rc;
}
