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
static _Atomic uint32_t mock_va_bind_count;
static _Atomic uint32_t mock_va_unbind_count;
static _Atomic uint32_t mock_tlb_inv_count;
static _Atomic uint32_t mock_free_vram_count;
static _Atomic uint32_t mock_free_gart_count;
static _Atomic uint32_t mock_free_bar1_count;
static _Atomic bool mock_signal_sems_on_submit;
static uint8_t *mock_sem_cpu_ptr;
static int fail_submit(NVGPUContext *ctx, NVGPUVkChannel *ch,
                       const NVGPUVkSemOp *waits, uint32_t nw,
                       const NVGPUGpfifoEntry *execs, uint32_t ne,
                       const NVGPUVkSemOp *signals, uint32_t ns) {
    if (allow_submit) {
        if (ne > 0 && execs)
            ok_submit_last_exec_addr = execs[ne - 1].addr;
        ++ok_submit_count;
        if (mock_signal_sems_on_submit && ns > 0 && signals) {
            for (uint32_t i = 0; i < ns; i++) {
                uint64_t *p = (uint64_t *)(mock_sem_cpu_ptr + (size_t)signals[i].sem_id * 16U);
                __atomic_store_n(p, signals[i].value, __ATOMIC_RELEASE);
            }
            uint32_t *ep = (uint32_t *)(mock_sem_cpu_ptr + NVGPU_VK_IRQ_EPOCH_OFFSET);
            __atomic_add_fetch(ep, 1U, __ATOMIC_RELEASE);
            os_sync_wake_by_address_all(ep, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_SHARED);
        }
        return 0;
    }
    return -1;
}

static int mock_va_bind_mode(NVGPUContext *ctx, uint64_t va, uint64_t pa, uint64_t sz,
                             bool gart, uint8_t mode, uint8_t kind, bool inv) {
    (void)ctx; (void)va; (void)pa; (void)sz; (void)gart; (void)mode; (void)kind; (void)inv;
    ++mock_va_bind_count;
    return 0;
}
static int mock_va_unbind(NVGPUContext *ctx, uint64_t va, uint64_t sz, bool sparse, bool inv) {
    (void)ctx; (void)va; (void)sz; (void)sparse; (void)inv;
    ++mock_va_unbind_count;
    return 0;
}
static int mock_tlb_inv(NVGPUContext *ctx) {
    (void)ctx;
    ++mock_tlb_inv_count;
    return 0;
}
static void mock_broker_free_vram(NVGPUContext *ctx, uint64_t phys, uint64_t size) {
    (void)ctx; (void)phys; (void)size;
    ++mock_free_vram_count;
}
static void mock_broker_free_gart(NVGPUContext *ctx, uint64_t iova, uint64_t size) {
    (void)ctx; (void)iova; (void)size;
    ++mock_free_gart_count;
}
static void mock_broker_free_bar1(NVGPUContext *ctx, uint64_t pa, uint64_t size) {
    (void)ctx; (void)pa; (void)size;
    ++mock_free_bar1_count;
}
static int mock_sem_alloc(NVGPUContext *ctx, uint64_t init, NVGPUVkSem *out) {
    (void)ctx;
    static uint32_t s_id = 10;
    uint32_t id = __atomic_fetch_add(&s_id, 1U, __ATOMIC_RELAXED);
    uint64_t *p = (uint64_t *)(mock_sem_cpu_ptr + (size_t)id * 16U);
    __atomic_store_n(p, init, __ATOMIC_RELEASE);
    out->id = id;
    out->gpu_va = 0x10000ULL + (uint64_t)id * 16ULL;
    out->cpu_ptr = p;
    return 0;
}
static void mock_sem_free(NVGPUContext *ctx, uint32_t id) {
    (void)ctx; (void)id;
}

/* Use the actual wire protocol, dispatcher, client wait path and shutdown
 * sequence. Replace the hardware calls exercised by the tests. */
#define nvgpu_vk_get_info fake_info
#define nvgpu_vk_chan_create fake_channel
#define nvgpu_vk_chan_destroy(ctx, ch) ((void)0)
#define nvgpu_vk_chan_submit fail_submit
#define nvgpu_vk_chan_try_submit fail_submit
#define nvgpu_vk_chan_dump_timeout_diag(ctx, ch, ne) ((void)0)
static _Atomic bool timeout_sync;
#define nvgpu_vk_chan_sync(ctx, ch, ms) ((ms) > 10000U || timeout_sync ? -1 : 0)
#define nvgpu_vk_device_lost(ctx) (++health_checks == 2)
#define nvgpu_vk_va_bind_mode mock_va_bind_mode
#define nvgpu_vk_va_unbind mock_va_unbind
#define nvgpu_vk_tlb_invalidate mock_tlb_inv
#define nvgpu_vk_free_vram mock_broker_free_vram
#define nvgpu_vk_free_gart mock_broker_free_gart
#define nvgpu_vk_free_bar1 mock_broker_free_bar1
#define nvgpu_vk_sem_alloc mock_sem_alloc
#define nvgpu_vk_sem_free mock_sem_free
#define main unused_daemon_entrypoint
#include "nvgpu_brokerd.c"
#undef main
#undef nvgpu_vk_va_bind_mode
#undef nvgpu_vk_va_unbind
#undef nvgpu_vk_tlb_invalidate
#undef nvgpu_vk_free_vram
#undef nvgpu_vk_free_gart
#undef nvgpu_vk_free_bar1
#undef nvgpu_vk_sem_alloc
#undef nvgpu_vk_sem_free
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
    p->client.magic = NVGPU_VK_REMOTE_MAGIC;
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
    if (p->client.chan_sync_lock_init)
        assert(pthread_mutex_destroy(&p->client.chan_sync_lock) == 0);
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

    /* Exercise implicit short-tail wrap (tail_room = 8 B < sizeof(NVGPUSubmitRingRec)):
     * place a synthetic pad record leaving an 8-byte tail, then enqueue a submit. */
    {
        uint32_t data_size = hdr->data_size;
        uint32_t wp = __atomic_load_n(&hdr->write_pos, __ATOMIC_ACQUIRE);
        uint32_t off = wp & (data_size - 1U);
        uint32_t fill = (data_size - 8U >= off) ? (data_size - 8U - off)
                                                : (data_size - off + data_size - 8U);
        uint8_t *ring_data = p.client.ring_cpu + NVGPU_SUBMIT_RING_HDR_BYTES;
        if (fill >= sizeof(NVGPUSubmitRingRec) && off + fill <= data_size) {
            NVGPUSubmitRingRec pad = { .rec_bytes = fill, .pad = NVGPU_RING_OP_PAD };
            memcpy(ring_data + off, &pad, sizeof(pad));
            NVGPUSubmitRingRec rec = { .rec_bytes = sizeof(NVGPUSubmitRingRec), .chan_id = 1U };
            memcpy(ring_data, &rec, sizeof(rec));
            __atomic_store_n(&hdr->write_pos, wp + fill + 8U + sizeof(NVGPUSubmitRingRec), __ATOMIC_SEQ_CST);
            os_sync_wake_by_address_any(&hdr->write_pos, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_SHARED);
            assert(ping(&p.client) == 0);
            assert(*p.client.submit_error == 0);
            assert(ok_submit_count == 4001);
        }
    }

    /* Now force submit failure through the ring and verify sticky error propagation */
    allow_submit = false;
    assert(nvgpu_vk_remote_chan_submit(ctx, ch, NULL, 0, NULL, 0, NULL, 0) == 0);
    assert(ping(&p.client) == 0);
    assert(*p.client.submit_error == EIO);
    assert(nvgpu_vk_remote_chan_submit(ctx, ch, NULL, 0, NULL, 0, NULL, 0) == -1);
    nvgpu_vk_remote_chan_destroy(ctx, ch);
    stop_peer(&p);
}

static void *delayed_signal_thread(void *arg) {
    NVGPUVkRemoteCtx *r = (NVGPUVkRemoteCtx *)arg;
    usleep(5000);
    nvgpu_vk_remote_sem_signal_cpu((NVGPUContext *)r, 7, 42);
    return NULL;
}

static void check_ring_ctrl_and_zero_rpc(void) {
    Peer p = {0};
    start_peer(&p, 201);
    assert(pthread_mutex_init(&p.client.chan_sync_lock, NULL) == 0);
    p.client.chan_sync_lock_init = true;
    lease(&p, 0);
    assert((p.client.broker_caps & NVGPU_BROKER_CAP_RING_CTRL) != 0U);
    NVGPUContext *ctx = (NVGPUContext *)&p.client;
    assert(remote_setup_submit_ring(&p.client) == 0);

    NVGPUVkChannel *ch = NULL;
    assert(nvgpu_vk_remote_chan_create(ctx, 1, &ch) == 0 && ch);

    /* 1. Shared-memory telemetry reads (0 RPCs) */
    __atomic_store_n((uint64_t *)(g_sem_cpu + NVGPU_VK_SHARED_IRQ_COUNT_OFFSET),
                     NVGPU_VK_TELEM_VALID_BIT | 1234ULL, __ATOMIC_RELEASE);
    __atomic_store_n((uint64_t *)(g_sem_cpu + NVGPU_VK_SHARED_VRAM_USED_OFFSET),
                     NVGPU_VK_TELEM_VALID_BIT | 987654321ULL, __ATOMIC_RELEASE);
    assert(nvgpu_vk_remote_get_irq_count(ctx) == 1234ULL);
    assert(nvgpu_vk_remote_get_vram_used(ctx) == 987654321ULL);

    /* 2. Zero-RPC ring-pipelined control ops */
    mock_va_bind_count = mock_va_unbind_count = mock_tlb_inv_count = 0;
    mock_free_vram_count = mock_free_gart_count = mock_free_bar1_count = 0;
    uint64_t base = p.client.info.client_va_base;
    assert(nvgpu_vk_remote_va_bind_mode(ctx, base + 0x10000ULL, 0x200000ULL, 0x10000ULL,
                                        true, NVGPU_VK_GART_CACHED_RO, 0, false) == 0);
    assert(nvgpu_vk_remote_va_unbind(ctx, base + 0x10000ULL, 0x10000ULL, false, false) == 0);
    assert(nvgpu_vk_remote_tlb_invalidate(ctx) == 0);
    nvgpu_vk_remote_free_vram(ctx, 0x300000ULL, 0x10000ULL);
    nvgpu_vk_remote_free_gart(ctx, 0x400000ULL, 0x10000ULL);
    nvgpu_vk_remote_free_bar1(ctx, 0x500000ULL, 0x10000ULL);
    assert(nvgpu_vk_remote_flush_binds(ctx) == 0);
    assert(mock_va_bind_count == 1 && mock_va_unbind_count == 1 && mock_tlb_inv_count == 1);
    assert(mock_free_vram_count == 1 && mock_free_gart_count == 1 && mock_free_bar1_count == 1);
    NVGPUSubmitRingHdr *hdr = (NVGPUSubmitRingHdr *)p.client.ring_cpu;
    assert(__atomic_load_n(&hdr->total_ctrl_ops, __ATOMIC_ACQUIRE) == 6ULL);

    /* Out-of-window VA bind falls back synchronously and fails cleanly */
    assert(nvgpu_vk_remote_va_bind_mode(ctx, base - 0x1000ULL, 0x200000ULL, 0x1000ULL,
                                        false, NVGPU_VK_GART_UNCACHED, 0, true) == -1);

    /* 3. Zero-RPC sem_signal_cpu + cross-thread sem_wait */
    *(uint64_t *)(g_sem_cpu + 7U * 16U) = 0ULL;
    pthread_t sig_th;
    assert(pthread_create(&sig_th, NULL, delayed_signal_thread, &p.client) == 0);
    uint32_t sid = 7;
    uint64_t sval = 42;
    assert(nvgpu_vk_remote_sem_wait(ctx, &sid, &sval, 1, false, 1000000000ULL) == 0);
    assert(pthread_join(sig_th, NULL) == 0);

    /* 4. Zero-RPC ring chan_sync (0-exec signal + shared-memory sem_wait) */
    allow_submit = true;
    mock_signal_sems_on_submit = true;
    ok_submit_count = 0;
    assert(nvgpu_vk_remote_chan_sync(ctx, ch, 1000) == 0);
    assert(nvgpu_vk_remote_chan_sync(ctx, ch, 1000) == 0);
    assert(ok_submit_count == 2U);
    mock_signal_sems_on_submit = false;
    allow_submit = false;

    nvgpu_vk_remote_chan_destroy(ctx, ch);
    stop_peer(&p);
}

static void check_standalone_shm_and_direct_env(void) {
    static NVGPUVkState state;
    memset(&state, 0, sizeof(state));
    state.sem_pool_fd = g_sem_fd;
    state.num_slabs = 1;
    state.slabs[0].iova = 0xF000000000000000ULL;
    state.slabs[0].size = g_sem_size;
    state.slabs[0].shm_fd = g_sem_fd;
    state.slabs[0].is_pinned_shm = true;
    test_state = &state;

    uint64_t sem_sz = 0;
    int sfd = nvgpu_vk_dup_sem_pool_fd((NVGPUContext *)&state, &sem_sz);
    assert(sfd >= 0 && sem_sz == NVGPU_VK_SEM_POOL_BYTES);
    assert((fcntl(sfd, F_GETFD) & FD_CLOEXEC) != 0);
    close(sfd);

    uint32_t sid = 99;
    uint64_t soff = 0, ssz = 0;
    int gfd = -1;
    assert(nvgpu_vk_export_gart_shm((NVGPUContext *)&state, 0xF000000000001000ULL,
                                    &sid, &soff, &ssz, &gfd) == 0);
    assert(sid == 0 && soff == 0x1000ULL && ssz == g_sem_size && gfd >= 0);
    assert((fcntl(gfd, F_GETFD) & FD_CLOEXEC) != 0);
    close(gfd);
    test_state = NULL;

    setenv("NVGPU_DIRECT", "1", 1);
    assert(connect_broker_sock() == NVGPU_REMOTE_ABSENT);
    unsetenv("NVGPU_DIRECT");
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

static void check_gart_reclaim_policy(void) {
    static NVGPUVkState state;
    memset(&state, 0, sizeof(state));
    test_state = &state;
    assert(!pthread_mutex_init(&state.rm_lock, NULL));
    assert(!pthread_mutex_init(&state.gart_lock, NULL));
    assert(!pthread_mutex_init(&state.ext_lock, NULL));
    assert(!pthread_mutex_init(&state.irq_lock, NULL));

    state.ctx = (NVGPUContext *)&state;
    state.num_slabs = 2;
    state.slabs[1].iova = 0xF000000100000000ULL;
    state.slabs[1].size = 16384;
    state.gart_allocated_bytes = 16384;
    gart_freelist_insert(&state, state.slabs[1].iova, state.slabs[1].size);

    /* Default (NVGPU_GART_RECLAIM unset): never unpin idle GART slabs mid-session. */
    unsetenv("NVGPU_GART_RECLAIM");
    assert(gart_reclaim_idle_slabs_locked(&state, 4096) == 0ULL);
    assert(state.slabs[1].size == 16384 && state.gart_allocated_bytes == 16384);

    /* Even with opt-in NVGPU_GART_RECLAIM=1, never unpin after device_lost. */
    setenv("NVGPU_GART_RECLAIM", "1", 1);
    state.device_lost = true;
    assert(gart_reclaim_idle_slabs_locked(&state, 4096) == 0ULL);
    assert(state.slabs[1].size == 16384 && state.gart_allocated_bytes == 16384);
    unsetenv("NVGPU_GART_RECLAIM");

    free(state.gart_free);
    pthread_mutex_destroy(&state.irq_lock);
    pthread_mutex_destroy(&state.ext_lock);
    pthread_mutex_destroy(&state.gart_lock);
    pthread_mutex_destroy(&state.rm_lock);
    test_state = NULL;
}

static void *trigger_device_lost_thread(void *arg) {
    (void)arg;
    usleep(5000);
    nvgpu_vk_shared_device_lost_store(g_sem_cpu, g_sem_size, 1U);
    uint32_t *epoch = (uint32_t *)(void *)(g_sem_cpu + NVGPU_VK_IRQ_EPOCH_OFFSET);
    __atomic_add_fetch(epoch, 1U, __ATOMIC_RELEASE);
    os_sync_wake_by_address_all(epoch, sizeof(uint32_t), OS_SYNC_WAKE_BY_ADDRESS_SHARED);
    return NULL;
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
    mock_sem_cpu_ptr = g_sem_cpu;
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
    check_gart_reclaim_policy();
    check_protocol();
    check_slab_mapping();
    check_submit_ring();
    check_ring_ctrl_and_zero_rpc();
    check_standalone_shm_and_direct_env();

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

    /* Verify broker published shared device_lost flag and wakes waiting clients with -EIO. */
    assert(nvgpu_vk_shared_device_lost_load(g_sem_cpu, g_sem_size));
    assert(nvgpu_vk_remote_device_lost((NVGPUContext *)&extra->client));
    nvgpu_vk_shared_device_lost_store(g_sem_cpu, g_sem_size, 0U);
    *(uint64_t *)(g_sem_cpu + 1U * 16U) = 0ULL;
    {
        pthread_t lost_th;
        assert(pthread_create(&lost_th, NULL, trigger_device_lost_thread, NULL) == 0);
        uint32_t lid = 1;
        uint64_t lval = 1;
        assert(nvgpu_vk_remote_sem_wait((NVGPUContext *)&extra->client, &lid, &lval, 1,
                                        false, 1000000000ULL) == -EIO);
        assert(pthread_join(lost_th, NULL) == 0);
    }

    assert(socketpair(AF_UNIX, SOCK_STREAM, 0, slow) == 0);
    assert(active_client_register(slow[0]));
    pthread_t cleanup;
    assert(pthread_create(&cleanup, NULL, slow_cleanup, &slow[0]) == 0);
    g_stop = 1;
    drain_clients();
    assert(g_active_clients == 0 && g_va_slot_mask == 0);
    assert(pthread_join(cleanup, NULL) == 0);
    close(slow[1]);

    /* Clear shared device_lost so the orphaned-socket POLLHUP wait path is still exercised. */
    nvgpu_vk_shared_device_lost_store(g_sem_cpu, g_sem_size, 0U);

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
