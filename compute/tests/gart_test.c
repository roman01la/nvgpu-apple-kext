// SPDX-License-Identifier: MIT
// Compare shared and lease-free GART telemetry from independent processes.
#include "nvgpu_vk.h"
#include <inttypes.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;

static int check_probe(char *self) {
    char usage[32], largest[32], cap[32];
    snprintf(usage, sizeof usage, "%" PRIu64, nvgpu_vk_get_gart_used_active());
    snprintf(largest, sizeof largest, "%" PRIu64, nvgpu_vk_get_gart_available_active());
    snprintf(cap, sizeof cap, "%" PRIu64, nvgpu_vk_get_gart_budget_active());
    char *args[] = {self, usage, largest, cap, NULL};
    pid_t pid;
    int status;
    if (posix_spawn(&pid, self, NULL, NULL, args, environ) ||
        waitpid(pid, &status, 0) != pid || !WIFEXITED(status)) return 1;
    return WEXITSTATUS(status);
}

int main(int argc, char **argv) {
    if (!getenv("NVGPU_BROKER_SOCK") || !*getenv("NVGPU_BROKER_SOCK") ||
        getenv("NVGPU_NO_BROKER")) return 2;
    if (argc == 4) {
        uint64_t used = nvgpu_vk_get_gart_used_active();
        uint64_t free_range = nvgpu_vk_get_gart_available_active();
        uint64_t cap = nvgpu_vk_get_gart_budget_active();
        printf("Pre-device snapshot used=%" PRIu64 " contiguous=%" PRIu64 " cap=%" PRIu64 "\n",
               used, free_range, cap);
        return used != strtoull(argv[1], NULL, 10) || free_range != strtoull(argv[2], NULL, 10) ||
               cap != strtoull(argv[3], NULL, 10) || used > cap || free_range > cap - used;
    }
    NVGPUContext *ctx = NULL;
    if (nvgpu_vk_open(NULL, &ctx) || !nvgpu_vk_is_broker_client(ctx)) return 1;
    const uint64_t size = 48ULL << 20;
    uint64_t base = nvgpu_vk_get_gart_used_active(), addr = 0;
    void *cpu = NULL;
    int rc = 1;
    if (check_probe(argv[0]) || nvgpu_vk_alloc_gart(ctx, size, 65536, &addr, &cpu)) goto done;
    if (!cpu || nvgpu_vk_get_gart_used_active() != base + size || check_probe(argv[0]))
        goto done;
    nvgpu_vk_free_gart(ctx, addr, size);
    addr = 0;
    for (int spin = 0; spin < 1000 && nvgpu_vk_get_gart_used_active() != base; ++spin)
        usleep(100);
    if (nvgpu_vk_get_gart_used_active() != base || check_probe(argv[0])) goto done;
    puts("PASS cross-process GART accounting before device creation");
    rc = 0;
done:
    if (addr) nvgpu_vk_free_gart(ctx, addr, size);
    nvgpu_vk_close(ctx);
    return rc;
}
