/* Broker-only capture. The listener owns samples. Each queue reserves records
 * atomically and writes its own records under the existing channel lock.
 * The writer never runs until all workers and the GPU have shut down. */
#ifndef NVGPU_PROFILE_H
#define NVGPU_PROFILE_H

#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "nvgpu_internal.h"

#define PROFILE_MAX_SAMPLES 36000U
#define PROFILE_MAX_SUBMITS 524288U
#define PROFILE_INTERVAL_NS 100000000ULL

typedef struct {
    uint64_t mono_ns, wall_ns, gpu_ns, read_ns, clock_stamp, util_stamp;
    int64_t graphics_khz, sm_khz, memory_khz, graphics_target_mhz;
    int gpu_pct, fb_pct;
} ProfileSample;

typedef struct {
    uint64_t host_ns, start_ns, end_ns;
    uint32_t client, channel, engines, waits, execs, signals;
    int failed;
} ProfileSubmit;

typedef struct NVGPUProfile {
    ProfileSample *samples;
    ProfileSubmit *submits;
    uint64_t sample_count;
    _Atomic uint64_t submit_count, ring_full;
} NVGPUProfile;

/* Offsets verified against the vendored class/cl00de.h NV00DE_SHARED_DATA.
 * Both blocks are polled. Reject invalid, sequential or torn observations.
 * Firmware timestamps are opaque freshness tokens, not host or GPU times. */
static inline uint64_t profile_block(const volatile uint8_t *page, size_t offset,
                                     uint32_t *dst, size_t words) {
    if (!page) return 0;
    const volatile uint64_t *stamp = (const volatile uint64_t *)(page + offset);
    const volatile uint32_t *data = (const volatile uint32_t *)(page + offset + 8);
    for (unsigned attempt = 0; attempt < 4; ++attempt) {
        uint64_t before = *stamp;
        if (!before || before >= 0xff00000000000000ULL) continue;
        __sync_synchronize();
        for (size_t i = 0; i < words; ++i) dst[i] = data[i];
        __sync_synchronize();
        if (*stamp == before) return before;
    }
    return 0;
}

static inline int64_t profile_clock(uint32_t value) {
    return value && value != UINT32_MAX ? (int64_t)value : -1;
}

static inline void profile_decode(ProfileSample *s, const volatile uint8_t *page) {
    uint32_t clk[8], util[2];
    s->graphics_khz = s->sm_khz = s->memory_khz = s->graphics_target_mhz = -1;
    s->gpu_pct = s->fb_pct = -1;
    s->clock_stamp = profile_block(page, 72, clk, 8);
    if (s->clock_stamp) {
        s->graphics_target_mhz = profile_clock(clk[0]);
        s->graphics_khz = profile_clock(clk[1]);
        s->memory_khz = profile_clock(clk[3]);
        s->sm_khz = profile_clock(clk[7]);
    }
    s->util_stamp = profile_block(page, 1992, util, 2);
    if (s->util_stamp) {
        if (util[0] <= 100) s->gpu_pct = (int)util[0];
        if (util[1] <= 100) s->fb_pct = (int)util[1];
    }
}

void nvgpu_ctx_profile_sample(NVGPUContext *ctx, ProfileSample *s);
void nvgpu_vk_profile_attach(NVGPUVkChannel *ch, NVGPUProfile *profile,
                             uint32_t client, uint32_t channel);
#endif
