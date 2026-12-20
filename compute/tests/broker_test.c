/* Host-only tests. No driver connection, broker process or hardware boot.
 * See run_broker_tests.sh for how to build and run this fixture.
 */
#ifdef NDEBUG
#error These tests require assertions
#endif
#include <assert.h>
#include "nvgpu_broker_proto.h"
#include "nvgpu_internal.h"

static NVGPUVkState *test_state;
static unsigned vram_frees;
static void mock_free_phys(NVGPURm *rm, uint64_t phys, uint64_t size) {
    assert(phys == 0x40000 && size == 16384);
    ++vram_frees;
}
#define nvgpu_ctx_vk_state_slot(ctx) (&test_state)
#define nvgpu_vram_free_phys(rm, phys, size) mock_free_phys(NULL, phys, size)
#include "nvgpu_vk.c"
#undef nvgpu_ctx_vk_state_slot
#undef nvgpu_vram_free_phys

static unsigned health_checks;
static int fake_info(NVGPUContext *ctx, NVGPUVkDeviceInfo *info) {
    *info = (NVGPUVkDeviceInfo){ .gart_budget_bytes = 1024 };
    return 0;
}
static int fake_channel(NVGPUContext *ctx, uint32_t mask, NVGPUVkChannel **ch) {
    *ch = (NVGPUVkChannel *)(uintptr_t)1;
    return 0;
}
static _Atomic bool allow_submit;
static _Atomic uint32_t ok_submit_count;
static _Atomic uint64_t ok_submit_last_exec_addr;
static int fail_submit(NVGPUContext *ctx, NVGPUVkChannel *ch,
                       const NVGPUVkSemOp *waits, uint32_t nw,
                       const NVGPUGpfifoEntry *execs, uint32_t ne,
                       const NVGPUVkSemOp *signals, uint32_t ns) {
    if (allow_submit) {
        if (ne > 0 && execs)
            ok_submit_last_exec_addr = execs[ne - 1].addr;
        ++ok_submit_count;
        return 0;
    }
    return -1;
}

/* Use the actual wire protocol, dispatcher, client wait path and shutdown
 * sequence. Replace the hardware calls exercised by the tests. */
#define nvgpu_vk_get_info fake_info
#define nvgpu_vk_chan_create fake_channel
#define nvgpu_vk_chan_destroy(ctx, ch) ((void)0)
#define nvgpu_vk_chan_submit fail_submit
static _Atomic bool timeout_sync;
#define nvgpu_vk_chan_sync(ctx, ch, ms) ((ms) > 10000U || timeout_sync ? -1 : 0)
#define nvgpu_vk_device_lost(ctx) (++health_checks == 2)
#define main unused_daemon_entrypoint
#include "nvgpu_brokerd.c"
#undef main
#include "nvgpu_vk_remote.c"

typedef struct Peer {
    NVGPUVkRemoteCtx client;
    pthread_t thread;
} Peer;

static void start_peer(Peer *p, unsigned id) {
    int s[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, s) == 0);
    ClientState *cs = calloc(1, sizeof(*cs));
    assert(cs);
    cs->sock = s[1];
    cs->client_id = id;
    cs->va_slot = -1;
    p->client.sock = s[0];
    p->client.ring_fd = -1;
    assert(pthread_mutex_init(&p->client.rpc_lock, NULL) == 0);
    assert(active_client_register(cs->sock));
    assert(pthread_create(&p->thread, NULL, client_thread_main, cs) == 0);
}

static void stop_peer(Peer *p) {
    close(p->client.sock);
    assert(pthread_join(p->thread, NULL) == 0);
    if (p->client.ring_cpu)
        assert(munmap(p->client.ring_cpu, p->client.ring_size) == 0);
    if (p->client.ring_fd >= 0)
        close(p->client.ring_fd);
    if (p->client.submit_ring_lock_init)
        assert(pthread_mutex_destroy(&p->client.submit_ring_lock) == 0);
    if (p->client.sem_cpu)
        assert(munmap(p->client.sem_cpu, p->client.sem_size) == 0);
    assert(pthread_mutex_destroy(&p->client.rpc_lock) == 0);
}

static void lease(Peer *p, unsigned slot) {
    NVGPUBrokerHelloResp hr;
    NVGPUVkRemoteCtx *r = &p->client;
    int fd;
    assert(remote_hello(r, &hr, &fd) == 0 && fd >= 0);
    assert(hr.info.client_va_base == (slot + 1ULL) * NVGPU_BROKER_VA_SIZE);
    assert(hr.info.client_va_size == NVGPU_BROKER_VA_SIZE);
    if (!r->sem_cpu) {
        r->sem_size = g_sem_size;
        r->sem_cpu = mmap(NULL, r->sem_size, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        assert(r->sem_cpu != MAP_FAILED);
        r->submit_error = (uint16_t *)(r->sem_cpu + NVGPU_VK_SUBMIT_ERROR_OFFSET(slot));
        assert(!submit_failed(r));
    }
    close(fd);
}

static int ping(NVGPUVkRemoteCtx *r) {
    return remote_rpc(r, NVGPU_BOP_PING, NULL, 0, -1, NULL, 0, NULL, NULL);
}

static void check_exports(void) {
    static NVGPUVkState state;
    test_state = &state;
    state.next_export_id = 1;
    g_ctx = (NVGPUContext *)&state;
    assert(!pthread_mutex_init(&state.ext_lock, NULL));
    assert(!pthread_mutex_init(&state.rm_lock, NULL));
    assert(!pthread_mutex_init(&state.gart_lock, NULL));
    Peer sender = {0}, receiver = {0};
    start_peer(&sender, 70);
    start_peer(&receiver, 71);
    lease(&sender, 0);
    lease(&receiver, 1);
    NVGPUContext *src = (NVGPUContext *)&sender.client;
    NVGPUContext *dst = (NVGPUContext *)&receiver.client;
    int fd, second;
    assert(!nvgpu_vk_remote_mem_export_fd(src, 0x40000, 16384, false, &fd));
    assert(!nvgpu_vk_remote_mem_export_fd(src, 0x40000, 16384, false, &second));
    int copy = dup(fd);
    assert(copy >= 0);
    close(fd);
    close(second);
    nvgpu_vk_free_vram(g_ctx, 0x40000, 16384);
    stop_peer(&sender);
    nvgpu_vk_broker_reap_exports(g_ctx);
    assert(!vram_frees && state.live_exports == 1);
    NVGPUVkImportedMem imp;
    NVGPUExtMemToken token;
    assert(pread(copy, &token, sizeof(token), 0) == sizeof(token));
    FILE *stale = tmpfile();
    assert(stale && pwrite(fileno(stale), &token, sizeof(token), 0) == sizeof(token));
    assert(nvgpu_vk_remote_mem_import_fd(dst, fileno(stale), &imp) != 0);
    fclose(stale);
    assert(!nvgpu_vk_remote_mem_import_fd(dst, copy, &imp));
    close(copy);
    assert(imp.phys_or_iova == 0x40000 && imp.size == 16384);
    nvgpu_vk_broker_reap_exports(g_ctx);
    assert(!vram_frees && state.live_exports == 1);
    nvgpu_vk_remote_mem_release_imported(dst, &imp);
    nvgpu_vk_remote_mem_release_imported(dst, &imp);
    stop_peer(&receiver);
    assert(vram_frees == 1 && state.live_exports == 0 && !state.observers);

    /* A closed, never imported token must eventually release its range. */
    state.num_slabs = 1;
    state.slabs[0].iova = 0x80000;
    state.slabs[0].size = 16384;
    assert(!nvgpu_vk_mem_export_fd(g_ctx, 0x80000, 16384, true, &fd));
    nvgpu_vk_free_gart(g_ctx, 0x80000, 16384);
    assert(!state.gart_free_count);
    close(fd);
    nvgpu_vk_broker_reap_exports(g_ctx);
    assert(state.gart_free_count == 1 && state.gart_free[0].iova == 0x80000);
    assert(!state.live_exports && !state.observers);
    free(state.gart_free);
    pthread_mutex_destroy(&state.ext_lock);
    pthread_mutex_destroy(&state.gart_lock);
    pthread_mutex_destroy(&state.rm_lock);
    g_ctx = NULL;
    test_state = NULL;
}

static void check_protocol(void) {
    Peer p = {0};
    start_peer(&p, 100);
    assert(!ping(&p.client));
    NVGPUBrokerHelloReq old = { .version = NVGPU_BROKER_PROTO_VER - 1 };
    assert(remote_rpc(&p.client, NVGPU_BOP_HELLO, &old, sizeof(old), -1,
                      NULL, 0, NULL, NULL) == -EPROTONOSUPPORT);
    assert(remote_rpc(&p.client, NVGPU_BOP_HELLO, NULL, 0, -1,
                      NULL, 0, NULL, NULL) == -EPROTONOSUPPORT);
    assert(remote_rpc(&p.client, NVGPU_BOP_GET_VRAM_USED, NULL, 0, -1,
                      NULL, 0, NULL, NULL) == -EPROTO);
    stop_peer(&p);

    Peer bad = {0};
    start_peer(&bad, 101);
    lease(&bad, 0);
    NVGPUBrokerChanSubmitReq truncated = { .wait_count = UINT32_MAX };
    assert(remote_rpc(&bad.client, NVGPU_BOP_CHAN_SUBMIT, &truncated, sizeof(truncated),
                      -1, NULL, 0, NULL, NULL) == -EPROTO);
    stop_peer(&bad);
}

static void check_slab_mapping(void) {
    NVGPUVkRemoteCtx r = { .slab_lock = PTHREAD_MUTEX_INITIALIZER };
    pthread_mutex_lock(&r.slab_lock);
    assert(!remote_map_slab_locked(&r, 0, g_sem_size, 0, 16, -1));
    uint8_t *cpu = remote_map_slab_locked(&r, 0, g_sem_size, 0, 16, dup(g_sem_fd));
    assert(cpu && remote_map_slab_locked(&r, 0, g_sem_size, 32, 16, -1) == cpu + 32);
    assert(!remote_map_slab_locked(&r, 0, g_sem_size, g_sem_size - 8, 16, -1));
    assert(!remote_map_slab_locked(&r, 0, g_sem_size, UINT64_MAX, 16, -1));
    assert(munmap(cpu, g_sem_size) == 0);
    close(r.slabs[0].fd);
    pthread_mutex_unlock(&r.slab_lock);
    pthread_mutex_destroy(&r.slab_lock);
}

static void check_submit_ring(void) {
    Peer p = {0};
    start_peer(&p, 200);
    lease(&p, 0);
    NVGPUContext *ctx = (NVGPUContext *)&p.client;
    assert(remote_setup_submit_ring(&p.client) == 0);
    assert(p.client.ring_cpu != NULL);

    NVGPUVkChannel *ch = NULL;
    assert(nvgpu_vk_remote_chan_create(ctx, 1, &ch) == 0 && ch);

    /* Burst 4000 submits (~480 KB > 256 KB ring) to exercise wrap-around + skip pad + FIFO drain */
    allow_submit = true;
    ok_submit_count = 0;
    ok_submit_last_exec_addr = 0;
    for (uint32_t i = 0; i < 4000; i++) {
        NVGPUVkSemOp w = { .sem_id = 1, .value = i };
        NVGPUGpfifoEntry e[2] = {
            { .addr = 0x100000ULL + (uint64_t)i * 64ULL, .size_bytes = 64, .no_prefetch = false },
            { .addr = 0x200000ULL + (uint64_t)i * 64ULL, .size_bytes = 64, .no_prefetch = true },
        };
        NVGPUVkSemOp s = { .sem_id = 2, .value = i + 1 };
        assert(nvgpu_vk_remote_chan_submit(ctx, ch, &w, 1, e, 2, &s, 1) == 0);
    }
    /* PING acts as strict FIFO drain barrier behind all 4000 ring submits */
    assert(ping(&p.client) == 0);
    assert(ok_submit_count == 4000);
    assert(ok_submit_last_exec_addr == 0x200000ULL + 3999ULL * 64ULL);
    NVGPUSubmitRingHdr *hdr = (NVGPUSubmitRingHdr *)p.client.ring_cpu;
    assert(__atomic_load_n(&hdr->total_submits, __ATOMIC_ACQUIRE) == 4000ULL);

    /* Now force submit failure through the ring and verify sticky error propagation */
    allow_submit = false;
    assert(nvgpu_vk_remote_chan_submit(ctx, ch, NULL, 0, NULL, 0, NULL, 0) == 0);
    assert(ping(&p.client) == 0);
    assert(*p.client.submit_error == EIO);
    assert(nvgpu_vk_remote_chan_submit(ctx, ch, NULL, 0, NULL, 0, NULL, 0) == -1);
    nvgpu_vk_remote_chan_destroy(ctx, ch);
    stop_peer(&p);
}

static void check_submission(Peer *p, bool sync) {
    NVGPUContext *ctx = (NVGPUContext *)&p->client;
    NVGPUVkChannel *ch = NULL;
    assert(nvgpu_vk_remote_chan_create(ctx, 1, &ch) == 0 && ch);
    assert(nvgpu_vk_remote_chan_sync(ctx, ch, UINT32_MAX) == 0);
    p->client.sync_submit = sync;
    int rc = nvgpu_vk_remote_chan_submit(ctx, ch, NULL, 0, NULL, 0, NULL, 0);
    if (sync) assert(rc == -1);
    assert(!ping(&p->client)); /* FIFO barrier behind async submit */
    assert(*p->client.submit_error == EIO);
    assert(nvgpu_vk_remote_chan_sync(ctx, ch, 1) == -1);
    assert(nvgpu_vk_remote_chan_submit(ctx, ch, NULL, 0, NULL, 0, NULL, 0) == -1);
    uint32_t id = 1;
    uint64_t value = 1;
    assert(nvgpu_vk_remote_sem_wait(ctx, &id, &value, 1, false, UINT64_MAX) == -EIO);
    nvgpu_vk_remote_chan_destroy(ctx, ch);
}

static void *slow_cleanup(void *arg) {
    int sock = *(int *)arg;
    char b;
    assert(read(sock, &b, 1) == 0);
    usleep(3200000);
    active_client_unregister(sock);
    return NULL;
}

static void check_va_tracker(void) {
    ClientState cs = {.va_slot = 1};
    const uint64_t base = 2 * NVGPU_BROKER_VA_SIZE;
    assert(!va_prepare(&cs, base - 4096, 8192));
    assert(!va_prepare(&cs, base + NVGPU_BROKER_VA_SIZE, 4096));
    assert(!va_prepare(&cs, UINT64_MAX - 1, 2));
    unsigned char pages[256] = {0};
    unsigned seed = 1;
    for (int k = 0; k < 10000; ++k) {
        unsigned start = rand_r(&seed) % 256;
        unsigned count = 1 + rand_r(&seed) % (256 - start);
        bool bind = rand_r(&seed) % 2;
        assert(va_prepare(&cs, base + start * 4096, count * 4096));
        va_update(&cs, base + start * 4096, count * 4096, bind);
        memset(pages + start, bind, count);
        unsigned char actual[256] = {0};
        for (uint32_t i = 0; i < cs.va_cnt; ++i) {
            TrackedRange r = cs.vas[i];
            assert(r.size && r.addr >= base && r.addr + r.size <= base + 256 * 4096);
            assert(!i || cs.vas[i-1].addr + cs.vas[i-1].size <= r.addr);
            memset(actual + (r.addr - base) / 4096, 1, r.size / 4096);
        }
        assert(!memcmp(actual, pages, 256));
    }
    free(cs.vas);
}

#include "nvgpu_gsp_suspend.h"
static void test_suspend_ack(void) {
    bool last = false;
    const uint32_t ack = 0x80000000U;
    assert(!nvgpu_gsp_suspend_sample(0, 0x2a0, 0, &last));
    assert(!nvgpu_gsp_suspend_sample(0, 0x180, 0, &last));
    assert(!nvgpu_gsp_suspend_sample(0, 0x410, 0, &last));
    assert(!nvgpu_gsp_suspend_sample(0, 0x410, ack, &last));
    assert(!nvgpu_gsp_suspend_sample(0, 0x2a0, ack, &last));
    assert(!nvgpu_gsp_suspend_sample(0, 0x410, ack, &last));
    assert(!nvgpu_gsp_suspend_sample(ack, 0x410, ack, &last));
    assert(!nvgpu_gsp_suspend_sample(0, UINT32_MAX, UINT32_MAX, &last));
    assert(!nvgpu_gsp_suspend_sample(0, 0x410, ack, &last));
    assert(nvgpu_gsp_suspend_sample(0, 0x410, ack, &last));
}

int main(void) {
    test_suspend_ack();
    check_va_tracker();
    alarm(15);
    signal(SIGPIPE, SIG_IGN);
    char tmp[] = "/tmp/nvgpu-test-XXXXXX";
    g_sem_fd = mkstemp(tmp);
    assert(g_sem_fd >= 0 && unlink(tmp) == 0);
    g_sem_size = 1048576U;
    assert(ftruncate(g_sem_fd, g_sem_size) == 0);
    g_sem_cpu = mmap(NULL, g_sem_size, PROT_READ | PROT_WRITE, MAP_SHARED, g_sem_fd, 0);
    assert(g_sem_cpu != MAP_FAILED);
    *(uint64_t *)(g_sem_cpu + NVGPU_VK_GART_USED_OFFSET) = 500;
    *(uint64_t *)(g_sem_cpu + NVGPU_VK_GART_AVAILABLE_OFFSET) = 256;
    static NVGPURm rm;
    rm.mmu.next_gpu_va = BROKER_RM_VA_LIMIT - 4096;
    assert(broker_va_candidate(&rm, 4096, 4096) == rm.mmu.next_gpu_va);
    assert(!broker_va_candidate(&rm, 8192, 4096));
    assert(!broker_va_candidate(&rm, 4096, 65536));
    NVGPUVramRange hole = { .base = 65536, .size = 8192 };
    rm.va_free_list = &hole;
    rm.va_free_count = 1;
    assert(broker_va_candidate(&rm, 8192, 65536) == 65536);
    check_exports();
    check_protocol();
    check_slab_mapping();
    check_submit_ring();

    Peer peers[NVGPU_BROKER_VA_SLOTS + 1] = {0};
    for (unsigned i = 0; i < NVGPU_BROKER_VA_SLOTS; i++) {
        start_peer(&peers[i], i);
        lease(&peers[i], i);
        lease(&peers[i], i); /* repeated HELLO must retain the same VA lease */
    }
    Peer *extra = &peers[NVGPU_BROKER_VA_SLOTS];
    start_peer(extra, 99);
    NVGPUBrokerHelloResp hr;
    int fd;
    assert(remote_hello(&extra->client, &hr, &fd) == -ENOSPC && fd < 0);
    assert(remote_hello(&extra->client, &hr, NULL) == 0);
    assert(hr.gart_used == 500 && hr.gart_available == 256 && hr.info.gart_budget_bytes == 1024);
    g_rem_singleton = &peers[0].client;
    assert(nvgpu_vk_remote_get_gart_used_active() == 500);
    assert(nvgpu_vk_remote_get_gart_available_active() == 256);
    g_rem_singleton = NULL;
    NVGPUContext *ctx = (NVGPUContext *)&peers[2].client;
    NVGPUVkChannel *ch = NULL;
    assert(!nvgpu_vk_remote_chan_create(ctx, 1, &ch));
    timeout_sync = true;
    assert(nvgpu_vk_remote_chan_sync(ctx, ch, 1) == -1);
    assert(!submit_failed(&peers[2].client));
    assert(!ping(&peers[2].client));
    assert(nvgpu_vk_remote_chan_sync(ctx, ch, 10000) == -1);
    assert(submit_failed(&peers[2].client));
    timeout_sync = false;
    check_submission(&peers[0], false);
    assert(!submit_failed(&peers[1].client));
    check_submission(&peers[1], true);
    stop_peer(&peers[0]);
    lease(extra, 0); /* a new lease clears the previous client's error */

    int idle[2], slow[2];
    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, idle) == 0);
    g_listen_fd = idle[0];
    assert(serve_clients() == 1 && health_checks == 2);
    close(idle[0]);
    close(idle[1]);

    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, slow) == 0);
    assert(active_client_register(slow[0]));
    pthread_t cleanup;
    assert(pthread_create(&cleanup, NULL, slow_cleanup, &slow[0]) == 0);
    g_stop = 1;
    drain_clients();
    assert(g_active_clients == 0 && g_va_slot_mask == 0);
    assert(pthread_join(cleanup, NULL) == 0);
    close(slow[1]);

    /* The pool still maps valid memory after the broker has gone away. */
    uint32_t id = 1;
    uint64_t value = 1;
    assert(nvgpu_vk_remote_sem_wait((NVGPUContext *)&extra->client, &id, &value, 1,
                                    false, UINT64_MAX) == -EIO);
    for (unsigned i = 1; i <= NVGPU_BROKER_VA_SLOTS; i++) stop_peer(&peers[i]);
    assert(munmap(g_sem_cpu, g_sem_size) == 0);
    close(g_sem_fd);
    puts("broker host tests passed");
    return 0;
}
