/*
 * nvgpu_boot_test.c
 *
 * Milestone 1 live hardware verification:
 *   Cold-boot RTX 5070 (Blackwell GB205) GSP-RM via FSP COT over NVGPUDirect.kext,
 *   complete GMCAPI_CMD_GSP_INIT, print live hardware config, and cleanly suspend GSP.
 */

#include <stdio.h>
#include <string.h>

#include "nvgpu_gsp.h"

int main(int argc, char **argv) {
    const char *fw_dir = "compute/firmware";
    bool keep_alive = false;

    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--keep-alive") == 0) {
            keep_alive = true;
        } else {
            fw_dir = argv[i];
        }
    }

    NVGPUClient client;
    int rc = nvgpu_open(&client, 0);
    if (rc != 0) {
        fprintf(stderr, "nvgpu_open failed: 0x%x\n", rc);
        return 1;
    }

    NVGPUGsp gsp;
    rc = nvgpu_gsp_boot(&gsp, &client, fw_dir);
    if (rc != 0) {
        fprintf(stderr, "GSP-RM boot failed!\n");
        nvgpu_close(&client);
        return 1;
    }

    nvgpu_gsp_print_info(&gsp);

    if (!keep_alive) {
        rc = nvgpu_gsp_shutdown(&gsp);
    } else {
        printf("\n[--keep-alive set: leaving GSP-RM running]\n");
    }

    nvgpu_close(&client);
    return rc != 0;
}
