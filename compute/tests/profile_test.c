/* Host-only. Exercise real submit ordering with a fake pushbuffer and DMA page. */
#include <assert.h>
#include "nvgpu_internal.h"
#include "nvgpu_profile.h"
#include <fcntl.h>
#include <stdio.h>
#include <unistd.h>
#include "nvgpu_profile_writer.h"

static NVGPUVkState *state;
static uint32_t packets[6][8], count;
static int words(const uint32_t *p, uint32_t n) {
    assert(count < 6 && n <= 8);
    memcpy(packets[count++], p, 4 * n);
    return 0;
}
#define nvgpu_ctx_vk_state_slot(ctx) (&state)
#define nvgpu_ctx_get_rm(ctx) ((NVGPURm *)0)
#define nvgpu_channel_push_words(rm, ch, p, n, kick) ((void)(ch), words(p, n))
#define nvgpu_channel_push_gpfifo(rm, ch, execs, n, kick) words((uint32_t[]){9}, 1)
#define nvgpu_channel_kick(rm, ch) ((void)words((uint32_t[]){10}, 1))
#include "nvgpu_vk.c"

int main(int argc, char **argv) {
    assert(argc == 2);
    unsetenv("NVGPU_PROFILE_PATH");
    assert(!profile_open() && !g_profile_file);
    setenv("NVGPU_PROFILE_PATH", argv[1], 1);
    setenv("NVGPU_PROFILE_QUEUES", "1", 1);
    assert(!profile_open() && g_profile_file);
    struct stat st;
    assert(!fstat(fileno(g_profile_file), &st) && !(st.st_mode & 077));
    assert(0 == g_profile.sample_count);
    (void)profile_sample; /* never call a hardware hook */

    uint64_t page[512] = {0};
    ProfileSample *s = g_profile.samples;
    profile_decode(s, NULL);
    assert(s->gpu_pct == -1 && s->sm_khz == -1);
    page[72/8] = UINT64_MAX;
    page[1992/8] = 0xff00000000000002ULL;
    profile_decode(s, (uint8_t *)page);
    assert(!s->util_stamp && !s->clock_stamp);
    page[72/8] = 25;
    page[80/8] = (2800000ULL << 32) | 2900;
    page[88/8] = UINT64_MAX;
    page[104/8] = 2700000ULL << 32;
    page[1992/8] = 30;
    page[2000/8] = 101ULL << 32;
    profile_decode(s, (uint8_t *)page);
    assert(s->graphics_khz == 2800000 && s->graphics_target_mhz == 2900);
    assert(s->sm_khz == 2700000 && s->memory_khz == -1);
    assert(s->gpu_pct == 0 && s->fb_pct == -1);
    s->mono_ns = 1000;
    s->gpu_ns = 5000;
    s[1] = *s;
    s[1].mono_ns += PROFILE_INTERVAL_NS;
    s[1].gpu_ns += PROFILE_INTERVAL_NS;
    g_profile.sample_count = 2;

    uint64_t sem[512] = {0}, cookie = 0;
    NVGPUContext *ctx = (NVGPUContext *)&cookie;
    NVGPUVkChannel ch = { .rm_alive = true, .engines_mask = NVGPU_VK_ENG_3D };
    ch.ch_ptr = &ch.ch;
    ch.ch.sem_cpu = (volatile uint32_t *)sem;
    ch.ch.sem_gpu_va = 0x200001000ULL;
    assert(!pthread_mutex_init(&ch.lock, NULL));
    state = calloc(1, sizeof(*state));
    assert(state);
    NVGPUVkSemOp op = {.sem_id = 1, .value = 2};
    NVGPUGpfifoEntry exec = {.addr = 64, .size_bytes = 4};
    assert(!nvgpu_vk_chan_submit(ctx, &ch, &op, 1, &exec, 1, &op, 1));
    assert(count == 4 && packets[1][0] == 9 && packets[3][0] == 10);
    count = 0;
    nvgpu_vk_profile_attach(&ch, &g_profile, 4, 5);
    assert(!nvgpu_vk_chan_submit(ctx, &ch, &op, 1, &exec, 1, &op, 1));
    assert(count == 6 && packets[0][5] == 0x1001002 && packets[1][5] == 0x2100001);
    assert(packets[1][1] == 0x1200 && packets[1][2] == 2 && packets[1][3] == 1);
    assert(packets[2][0] == 9 && packets[3][1] == 0x1210 && packets[3][5] == 0x2100001);
    assert(packets[4][5] == 0x1100001 && packets[5][0] == 10);
    volatile uint64_t *p = profile_slot(&ch, 0);
    p[0] = p[2] = 1;
    p[1] = 6000;
    profile_collect(&ch);
    assert(ch.profile->count == 1);
    p[3] = 3006000;
    profile_collect(&ch);
    assert(!ch.profile->count && g_profile.submits[0].end_ns == 3006000);
    for (unsigned i = 0; i < PROFILE_SLOTS; ++i)
        assert(profile_reserve(&ch, 0, 1, 0));
    assert(!profile_reserve(&ch, 0, 1, 0) && g_profile.ring_full == 1);
    assert(!p[0] && !p[1] && !p[2] && !p[3]);
    free(ch.profile);
    free(state);
    pthread_mutex_destroy(&ch.lock);
    assert(!profile_close(true));
    assert(open(argv[1], O_WRONLY | O_CREAT | O_EXCL, 0600) < 0 && errno == EEXIST);
    puts("profile host tests passed");
}
