/* Included once by the broker executable. Only the listener touches the FILE.
 * Capture to bounded memory, then flush after the checked hardware shutdown. */
#include "nvgpu_profile.h"
#include <inttypes.h>

static NVGPUProfile g_profile;
static FILE *g_profile_file;

static int profile_open(void) {
    const char *path = getenv("NVGPU_PROFILE_PATH");
    if (!path || !*path) return 0;
    const char *queues = getenv("NVGPU_PROFILE_QUEUES");
    if (queues && !strcmp(queues, "1")) {
        g_profile.submits = calloc(PROFILE_MAX_SUBMITS, sizeof(ProfileSubmit));
        if (!g_profile.submits) return -1;
    }
    g_profile.samples = calloc(PROFILE_MAX_SAMPLES, sizeof(ProfileSample));
    if (!g_profile.samples) return -1;
    int fd = open(path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    g_profile_file = fdopen(fd, "w");
    if (!g_profile_file) {
        close(fd);
        return -1;
    }
    return 0;
}

static void profile_sample(NVGPUContext *ctx) {
    uint64_t index = g_profile.sample_count++;
    if (index < PROFILE_MAX_SAMPLES)
        nvgpu_ctx_profile_sample(ctx, &g_profile.samples[index]);
}

static int profile_close(bool clean) {
    FILE *f = g_profile_file;
    if (!f) return 0;
    uint64_t samples = g_profile.sample_count, submits = g_profile.submit_count;
    uint64_t ns = samples < PROFILE_MAX_SAMPLES ? samples : PROFILE_MAX_SAMPLES;
    uint64_t nq = submits < PROFILE_MAX_SUBMITS ? submits : PROFILE_MAX_SUBMITS;
    for (uint64_t i = 0; i < ns; ++i) {
        ProfileSample *s = &g_profile.samples[i];
        fprintf(f, "{\"type\":\"sample\",\"mono_ns\":%" PRIu64 ",\"wall_ns\":%" PRIu64
                ",\"gpu_ns\":%" PRIu64 ",\"read_ns\":%" PRIu64
                ",\"clock_stamp\":%" PRIu64 ",\"util_stamp\":%" PRIu64
                ",\"graphics_khz\":%" PRId64 ",\"sm_khz\":%" PRId64
                ",\"memory_khz\":%" PRId64 ",\"graphics_target_mhz\":%" PRId64
                ",\"gpu_pct\":%d,\"fb_pct\":%d}\n",
                s->mono_ns, s->wall_ns, s->gpu_ns, s->read_ns,
                s->clock_stamp, s->util_stamp, s->graphics_khz, s->sm_khz,
                s->memory_khz, s->graphics_target_mhz, s->gpu_pct, s->fb_pct);
    }
    for (uint64_t i = 0; i < nq; ++i) {
        ProfileSubmit *r = &g_profile.submits[i];
        fprintf(f, "{\"type\":\"queue\",\"id\":%" PRIu64 ",\"client\":%u,\"channel\":%u,"
                "\"engines\":%u,\"waits\":%u,\"execs\":%u,\"signals\":%u,"
                "\"host_ns\":%" PRIu64 ",\"start_ns\":%" PRIu64 ",\"end_ns\":%" PRIu64
                ",\"failed\":%d}\n", i + 1, r->client, r->channel, r->engines,
                r->waits, r->execs, r->signals, r->host_ns, r->start_ns, r->end_ns, r->failed);
    }
    fprintf(f, "{\"type\":\"end\",\"version\":1,\"clean\":%d,\"queues\":%d,"
            "\"samples\":%" PRIu64 ",\"submits\":%" PRIu64 ",\"samples_dropped\":%" PRIu64
            ",\"submits_dropped\":%" PRIu64 ",\"ring_full\":%" PRIu64 "}\n",
            clean, !!g_profile.submits, ns, nq, samples - ns, submits - nq,
            atomic_load(&g_profile.ring_full));
    int failed = ferror(f);
    if (fclose(f)) failed = 1;
    free(g_profile.samples);
    free(g_profile.submits);
    return failed ? -1 : 0;
}
