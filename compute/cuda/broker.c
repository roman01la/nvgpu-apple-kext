// Native macuda tinynv transport for the GB205 broker. No local GPU open path.
#include "nvgpu_vk_remote.h"
#include "internal.h"
#include "cubin.h"
#include "qmd.h"
#include <pthread.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdatomic.h>

#define SLOTS 128
#define CB_SIZE 65536
#define PB_OFF (TINYNV_QMD_SLOT_BYTES + CB_SIZE)
#define STRIDE (PB_OFF + 256)
#define STAGING (8u << 20)
#define LOCAL_WINDOW 0x729300000000ULL
#define SHARED_WINDOW 0x729400000000ULL
typedef tinynv_status_t Status;
typedef struct Buffer {
    uint64_t va, phys, size, requested;
    unsigned char *cpu;
    struct Buffer *next;
} Buffer;
struct tinynv_device {
    NVGPUContext *ctx;
    NVGPUVkDeviceInfo info;
    NVGPUVkChannel *chan;
    NVGPUVkSem timeline;
    uint64_t seq;
    bool failed;
    uint32_t stack;
    Buffer ring, stage, scratch;
    Buffer *allocs;
    tinynv_module_t modules;
};
struct tinynv_module {
    size_t graph_refs;
    tinynv_cubin_t elf;
    void *file;
    Buffer image;
    tinynv_kernel_t kernels;
    tinynv_module_t next;
};
struct tinynv_kernel {
    tinynv_module_t mod;
    const tinynv_kernel_desc_t *desc;
    tinynv_image_t layout;
};
struct tinynv_stream {
    unsigned char token;
};
struct tinynv_event {
    uint64_t seq;
    NVGPUVkSem stamp;
};
static struct tinynv_device gpu;
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static void unlock(pthread_mutex_t **p) {
    pthread_mutex_unlock(*p);
}
#define LOCK                                                                                       \
    pthread_mutex_t *guard __attribute__((cleanup(unlock))) = &lock;                               \
    pthread_mutex_lock(guard)
#define READY(d) ((d) == &gpu && gpu.ctx && !gpu.failed)
#define INVALID TINYNV_ERR_INVALID
#define DRIVER TINYNV_ERR_DRIVER
#define OK TINYNV_OK
#define UNSUPPORTED TINYNV_ERR_UNSUPPORTED
#define OOM TINYNV_ERR_OOM
const char *tinynv_build_id(void) {
    return "nvgpu-brokerd/arm64/sm_120";
}
const char *tinynv_status_str(Status s) {
    static const char *names[] = {"ok",
                                  "no broker device",
                                  "allocation failed",
                                  "launch failed",
                                  "invalid argument",
                                  "broker failure",
                                  "unsupported"};
    return (unsigned)s < sizeof(names) / sizeof(*names) ? names[s] : "unknown";
}

static void release(Buffer *b) {
    if (!b->size || gpu.failed)
        return;
    if (nvgpu_vk_va_unbind(gpu.ctx, b->va, b->size, b->cpu != NULL, true)) {
        gpu.failed = true;
        return; // retain backing until the broker drains this client
    }
    nvgpu_vk_va_free(gpu.ctx, b->va, b->size);
    if (b->cpu)
        nvgpu_vk_free_gart(gpu.ctx, b->phys, b->size);
    else
        nvgpu_vk_free_vram(gpu.ctx, b->phys, b->size);
    *b = (Buffer){0};
}
static Status allocate(Buffer *b, size_t n, bool host) {
    if (!n || n > SIZE_MAX - 65535 || gpu.failed)
        return INVALID;
    uint64_t size = (n + 65535) & ~65535ULL, phys, va;
    void *cpu = NULL;
    int rc = host ? nvgpu_vk_alloc_gart(gpu.ctx, size, 65536, &phys, &cpu)
                  : nvgpu_vk_alloc_vram(gpu.ctx, size, 65536, &phys);
    if (rc)
        goto fail;
    if (!nvgpu_vk_va_alloc(gpu.ctx, size, 65536, 0, false, &va)) {
        if (!nvgpu_vk_va_bind(gpu.ctx, va, phys, size, host, 0, true)) {
            *b = (Buffer){va, phys, size, n, cpu, NULL};
            return OK;
        }
        nvgpu_vk_va_free(gpu.ctx, va, size);
    }
    if (host)
        nvgpu_vk_free_gart(gpu.ctx, phys, size);
    else
        nvgpu_vk_free_vram(gpu.ctx, phys, size);
fail:
    tinynv_fail("broker allocation of %zu bytes failed", n);
    return OOM;
}
static bool contains(const Buffer *b, uint64_t addr, size_t n) {
    return n <= b->requested && addr >= b->va && addr - b->va <= b->requested - n;
}
static bool device_range(uint64_t addr, size_t n) {
    for (Buffer *b = gpu.allocs; b; b = b->next)
        if (!b->cpu && contains(b, addr, n))
            return true;
    for (tinynv_module_t m = gpu.modules; m; m = m->next)
        if (contains(&m->image, addr, n))
            return true;
    return false;
}
static Status wait_for(uint64_t seq) {
    if (!READY(&gpu))
        return DRIVER;
    if (seq && nvgpu_vk_sem_wait(gpu.ctx, &gpu.timeline.id, &seq, 1, false, 30000000000ULL)) {
        gpu.failed = true;
        tinynv_fail("broker completion failed at ticket %llu", (unsigned long long)seq);
        return DRIVER;
    }
    atomic_thread_fence(memory_order_acquire);
    return OK;
}
// All logical streams share a single ordered channel. Each ticket protects its own
// push buffer, QMD and constant bank zero, including when the CPU laps the GPU.
typedef struct {
    uint64_t va;
    unsigned char *cpu;
    uint32_t *pb;
} Slot;
static Status reserve(Slot *s) {
    if (!READY(&gpu) || (gpu.seq >= SLOTS && wait_for(gpu.seq - SLOTS + 1)))
        return DRIVER;
    size_t off = (gpu.seq % SLOTS) * STRIDE;
    s->va = gpu.ring.va + off;
    s->cpu = gpu.ring.cpu + off;
    s->pb = (void *)(s->cpu + PB_OFF);
    return OK;
}
static uint32_t method(unsigned sub, unsigned addr, unsigned n) {
    return (1u << 29) | (n << 16) | (sub << 13) | (addr >> 2);
}
static Status submit_pb(uint64_t addr, unsigned n) {
    NVGPUGpfifoEntry e = {.addr = addr, .size_bytes = n * 4};
    NVGPUVkSemOp sig = {.sem_id = gpu.timeline.id, .value = gpu.seq + 1};
    atomic_thread_fence(memory_order_seq_cst);
    if (nvgpu_vk_chan_submit(gpu.ctx, gpu.chan, NULL, 0, &e, 1, &sig, 1)) {
        gpu.failed = true;
        tinynv_fail("broker channel submit failed");
        return DRIVER;
    }
    gpu.seq++;
    return OK;
}
static Status submit(tinynv_stream_t stream, Slot *s, unsigned n) {
    return submit_pb(s->va + PB_OFF, n);
}
#include "chain.h"

static Status drain(void) {
    return flush_batch() ? DRIVER : wait_for(gpu.seq);
}
static Status copy(tinynv_stream_t s, uint64_t dst, uint64_t src, size_t n) {
    if (flush_batch())
        return DRIVER;
    while (n) {
        Slot slot;
        if (reserve(&slot))
            return DRIVER;
        uint32_t z = n > 0x10000000 ? 0x10000000 : (uint32_t)n;
        uint32_t pb[] = {method(4, 0x400, 8), src >> 32, src, dst >> 32, dst, z, z, z, 1,
                         method(4, 0x300, 1), 0x186};
        memcpy(slot.pb, pb, sizeof(pb));
        if (submit(s, &slot, sizeof(pb) / 4))
            return DRIVER;
        dst += z;
        src += z;
        n -= z;
    }
    return OK;
}
// Pageable transfers are staged. Wait before reusing either the staging page or
// the caller's destination. Pinned ranges bypass the CPU copy altogether.
static Status transfer(tinynv_stream_t s, uint64_t va, void *ptr, size_t n, bool upload, bool fill,
                       int value) {
    if (!n)
        return OK;
    if (!ptr && !fill)
        return INVALID;
    for (Buffer *b = gpu.allocs; b && !fill; b = b->next) {
        if (!b->cpu || (uintptr_t)ptr < (uintptr_t)b->cpu)
            continue;
        size_t off = (uintptr_t)ptr - (uintptr_t)b->cpu;
        if (off >= b->requested)
            continue;
        if (n > b->requested - off)
            return INVALID;
        uint64_t host = b->va + off;
        return copy(s, upload ? va : host, upload ? host : va, n);
    }
    while (n) {
        size_t z = n > STAGING ? STAGING : n;
        if (fill)
            memset(gpu.stage.cpu, value, z);
        else if (upload)
            memcpy(gpu.stage.cpu, ptr, z);
        if (copy(s, upload ? va : gpu.stage.va, upload ? gpu.stage.va : va, z) || wait_for(gpu.seq))
            return DRIVER;
        if (!upload)
            memcpy(ptr, gpu.stage.cpu, z);
        if (!fill)
            ptr = (unsigned char *)ptr + z;
        n -= z;
        va += z;
    }
    return OK;
}
#include "resident.h"

static Status new_alloc(tinynv_device_t d, size_t n, bool host, uint64_t *out) {
    if (!READY(d) || !out)
        return INVALID;
    Buffer *b = calloc(1, sizeof(*b));
    if (!b)
        return OOM;
    Status r = allocate(b, n, host);
    if (r) {
        free(b);
        return r;
    }
    b->next = gpu.allocs;
    gpu.allocs = b;
    *out = host ? (uintptr_t)b->cpu : b->va;
    return OK;
}
static Status drop(tinynv_device_t d, uint64_t ptr, bool host) {
    if (!ptr)
        return OK;
    if (!READY(d))
        return DRIVER;
    for (Buffer **it = &gpu.allocs; *it; it = &(*it)->next) {
        Buffer *b = *it;
        if ((b->cpu != NULL) != host || ptr != (host ? (uintptr_t)b->cpu : b->va))
            continue;
        if (drain())
            return DRIVER;
        *it = b->next;
        release(b);
        free(b);
        return gpu.failed ? DRIVER : OK;
    }
    return INVALID;
}
Status tinynv_malloc(tinynv_device_t d, size_t n, uint64_t *p) {
    LOCK;
    return new_alloc(d, n, false, p);
}
Status tinynv_host_alloc(tinynv_device_t d, size_t n, void **p) {
    LOCK;
    uint64_t v = 0;
    if (!p)
        return INVALID;
    Status r = new_alloc(d, n, true, &v);
    *p = (void *)v;
    return r;
}
Status tinynv_free(tinynv_device_t d, uint64_t p) {
    LOCK;
    return drop(d, p, false);
}
Status tinynv_host_free(tinynv_device_t d, void *p) {
    LOCK;
    return drop(d, (uintptr_t)p, true);
}
Status tinynv_memcpy_htod(tinynv_stream_t s, uint64_t d, const void *p, size_t n) {
    LOCK;
    return !n || device_range(d, n) ? transfer(s, d, (void *)p, n, true, false, 0) : INVALID;
}
Status tinynv_memcpy_dtoh(tinynv_stream_t s, void *p, uint64_t d, size_t n) {
    LOCK;
    return !n || device_range(d, n) ? transfer(s, d, p, n, false, false, 0) : INVALID;
}
Status tinynv_memcpy_dtod(tinynv_stream_t s, uint64_t d, uint64_t a, size_t n) {
    LOCK;
    return !n || (device_range(d, n) && device_range(a, n)) ? copy(s, d, a, n) : INVALID;
}
Status tinynv_memset(tinynv_stream_t s, uint64_t d, int v, size_t n) {
    LOCK;
    return !n || device_range(d, n) ? transfer(s, d, NULL, n, true, true, v) : INVALID;
}
static void discard_module(tinynv_module_t m) {
    if (m->kernels) {
        for (int i = 0; i < m->elf.nkernels; i++)
            tinynv_image_free(&m->kernels[i].layout);
        free(m->kernels);
    }
    release(&m->image);
    tinynv_cubin_free(&m->elf);
    free(m->file);
    free(m);
}
static void shutdown_client(void) {
    LOCK;
    if (!gpu.ctx)
        return;
    if (gpu.chan) {
        drain();
        if (recording)
            destroy_graph(recording);
        while (graphs) {
            tinynv_graph_t g = graphs;
            graphs = g->next;
            destroy_graph(g);
        }
        if (getenv("TINYCUDART_STATS"))
            fprintf(stderr, "[nvgpu-cuda] submits=%llu batches=%llu grids=%llu records=%llu "
                    "resident_submits=%llu resident_grids=%llu\n", gpu.seq, stats.batches,
                    stats.grids, stats.records, stats.launches, stats.resident_grids);
        nvgpu_vk_chan_destroy(gpu.ctx, gpu.chan);
    }
    if (!gpu.failed && gpu.timeline.cpu_ptr)
        nvgpu_vk_sem_free(gpu.ctx, gpu.timeline.id);
    while (gpu.modules) {
        tinynv_module_t m = gpu.modules;
        gpu.modules = m->next;
        discard_module(m);
    }
    while (gpu.allocs) {
        Buffer *b = gpu.allocs;
        gpu.allocs = b->next;
        release(b);
        free(b);
    }
    release(&gpu.scratch);
    release(&gpu.stage);
    release(&gpu.ring);
    nvgpu_vk_close(gpu.ctx);
    gpu = (struct tinynv_device){0};
}
Status tinynv_init(void) {
    LOCK;
    if (gpu.ctx)
        return gpu.failed ? DRIVER : OK;
    if (nvgpu_vk_remote_open(&gpu.ctx) || !gpu.ctx) {
        tinynv_fail("nvgpu-brokerd unavailable");
        return TINYNV_ERR_NODEV;
    }
    if (atexit(shutdown_client)) {
        nvgpu_vk_close(gpu.ctx);
        gpu.ctx = NULL;
        return DRIVER;
    }
    const char *mode = getenv("TINYNV_GRAPH_RESIDENT");
    resident = !mode || strcmp(mode, "0");
    const char *depth = getenv("TINYNV_CHAIN_DEPTH");
    if (depth) {
        unsigned long n = strtoul(depth, NULL, 10);
        if (n && n <= MAX_BATCH_GRIDS)
            batch_limit = (unsigned)n;
    }
    NVGPUVkDeviceInfo *i = &gpu.info;
    if (nvgpu_vk_get_info(gpu.ctx, i) || i->sm != 120 || i->cls_compute != 0xcec0 ||
        !i->tpc_count || !i->mp_count || !i->max_warps_per_mp || !i->client_va_size ||
        allocate(&gpu.ring, SLOTS * STRIDE, true) || allocate(&gpu.stage, STAGING, true) ||
        nvgpu_vk_sem_alloc(gpu.ctx, 0, &gpu.timeline) ||
        nvgpu_vk_chan_create(gpu.ctx, NVGPU_VK_ENG_COMPUTE | NVGPU_VK_ENG_M2MF | NVGPU_VK_ENG_COPY,
                             &gpu.chan)) {
        tinynv_fail("broker initialization failed (SM %u, class %#x)", i->sm, i->cls_compute);
        gpu.failed = true;
        return DRIVER;
    }
    return OK;
}
int tinynv_device_count(void) {
    return tinynv_init() == OK;
}
Status tinynv_device_get(tinynv_device_t *d, int n) {
    if (n || !d)
        return INVALID;
    Status r = tinynv_init();
    *d = r ? NULL : &gpu;
    return r;
}
Status tinynv_device_props(tinynv_device_t d, tinynv_device_props_t *p) {
    LOCK;
    if (!READY(d) || !p)
        return INVALID;
    *p = (tinynv_device_props_t){.cc_major = 12,
                                 .cc_minor = 0,
                                 .sm_count = d->info.mp_count,
                                 .warp_size = 32,
                                 .total_mem = d->info.vram_size_bytes,
                                 .max_threads_per_block = 1024,
                                 .max_shared_per_block = 48 * 1024,
                                 .max_shared_per_sm = 100 * 1024};
    snprintf(p->name, sizeof p->name, "%s", d->info.device_name);
    return OK;
}
Status tinynv_mem_info(tinynv_device_t d, uint64_t *avail, uint64_t *total) {
    LOCK;
    if (!READY(d))
        return DRIVER;
    uint64_t size = d->info.vram_size_bytes, used = nvgpu_vk_get_vram_used(d->ctx);
    if (total)
        *total = size;
    if (avail)
        *avail = used < size ? size - used : 0;
    return OK;
}
Status tinynv_stream_create(tinynv_device_t d, tinynv_stream_t *s) {
    LOCK;
    if (!READY(d) || !s)
        return INVALID;
    *s = calloc(1, sizeof(**s));
    return *s ? OK : OOM;
}
Status tinynv_stream_sync(tinynv_stream_t s) {
    LOCK;
    return drain();
}
Status tinynv_stream_destroy(tinynv_stream_t s) {
    LOCK;
    if ((uintptr_t)s <= 2)
        return INVALID;
    Status r = drain();
    free(s);
    return r;
}
int tinynv_stream_needs_wait(tinynv_stream_t s) {
    LOCK;
    return !READY(&gpu) || flush_batch() || nvgpu_vk_sem_get(gpu.ctx, gpu.timeline.id) < gpu.seq;
}
Status tinynv_stream_flush(tinynv_stream_t s) {
    LOCK;
    return READY(&gpu) ? flush_batch() : DRIVER;
}
Status tinynv_event_create(tinynv_device_t d, tinynv_event_t *out) {
    LOCK;
    if (!READY(d) || !out)
        return INVALID;
    tinynv_event_t e = calloc(1, sizeof(*e));
    if (!e)
        return OOM;
    if (nvgpu_vk_sem_alloc(d->ctx, 0, &e->stamp)) {
        free(e);
        return OOM;
    }
    *out = e;
    return OK;
}
Status tinynv_event_record(tinynv_event_t e, tinynv_stream_t s) {
    LOCK;
    if (!e)
        return INVALID;
    Slot slot;
    if (flush_batch() || reserve(&slot))
        return DRIVER;
    uint64_t va = e->stamp.gpu_va;
    // Four-word semaphore release with WFI and a GPU nanosecond timestamp.
    uint32_t pb[] = {method(0, 0x5c, 5), va, va >> 32, 1, 0, 1u | (1u << 20) | (1u << 25)};
    memcpy(slot.pb, pb, sizeof pb);
    if (submit(s, &slot, sizeof(pb) / 4))
        return DRIVER;
    e->seq = gpu.seq;
    return OK;
}
Status tinynv_event_query(tinynv_event_t e, int *done) {
    LOCK;
    if (!e || !done || !READY(&gpu))
        return INVALID;
    *done = nvgpu_vk_sem_get(gpu.ctx, gpu.timeline.id) >= e->seq;
    return OK;
}
Status tinynv_event_sync(tinynv_event_t e) {
    LOCK;
    return e ? wait_for(e->seq) : INVALID;
}
Status tinynv_stream_wait_event(tinynv_stream_t s, tinynv_event_t e) {
    // Work recorded on this shared channel is already ordered after the event.
    LOCK;
    return e && READY(&gpu) ? OK : INVALID;
}
Status tinynv_event_destroy(tinynv_event_t e) {
    LOCK;
    if (!e)
        return INVALID;
    Status r = wait_for(e->seq);
    if (!r)
        nvgpu_vk_sem_free(gpu.ctx, e->stamp.id);
    free(e);
    return r;
}
Status tinynv_event_elapsed(float *ms, tinynv_event_t a, tinynv_event_t b) {
    LOCK;
    if (!ms || !a || !b || !a->seq || !b->seq)
        return INVALID;
    if (wait_for(a->seq > b->seq ? a->seq : b->seq))
        return DRIVER;
    *ms = (float)(((double)b->stamp.cpu_ptr[1] - (double)a->stamp.cpu_ptr[1]) / 1e6);
    return OK;
}
Status tinynv_set_download_kernel(tinynv_device_t d, tinynv_kernel_t k, unsigned threads,
                                  unsigned bytes) {
    tinynv_fail("broker uses the copy engine");
    return UNSUPPORTED;
}
Status tinynv_set_keepalive_kernel(tinynv_device_t d, tinynv_kernel_t k) {
    tinynv_fail("broker owns scheduling");
    return UNSUPPORTED;
}

extern size_t checked_cubin(const void *, size_t);
Status tinynv_module_load(tinynv_device_t d, const void *data, size_t n, tinynv_module_t *out) {
    LOCK;
    if (!READY(d) || !out || !checked_cubin(data, n))
        return INVALID;
    *out = NULL;
    tinynv_module_t m = calloc(1, sizeof(*m));
    if (!m)
        return OOM;
    m->file = malloc(n);
    if (!m->file) {
        free(m);
        return OOM;
    }
    memcpy(m->file, data, n);
    tinynv_image_t im = {0};
    Status r = INVALID;
    if (tinynv_cubin_parse(m->file, n, &m->elf) || m->elf.sm_arch != 120 || !m->elf.nkernels)
        goto fail;
    m->kernels = calloc(m->elf.nkernels, sizeof(*m->kernels));
    if (!m->kernels) {
        r = OOM;
        goto fail;
    }
    if (tinynv_cubin_image(&m->elf, m->elf.kernels[0].name, 1, &im))
        goto fail;
    if (im.unresolved) {
        tinynv_fail("unresolved CUDA device runtime symbol");
        r = UNSUPPORTED;
        goto fail;
    }
    r = allocate(&m->image, im.len, false);
    if (r)
        goto fail;
    if (tinynv_image_relocate(&im, m->image.va)) {
        r = INVALID;
        goto fail;
    }
    r = transfer(NULL, m->image.va, im.bytes, im.len, true, false, 0);
    if (r)
        goto fail;
    tinynv_image_free(&im);
    m->next = gpu.modules;
    gpu.modules = m;
    *out = m;
    return OK;
fail:
    tinynv_image_free(&im);
    discard_module(m);
    return r;
}
Status tinynv_module_unload(tinynv_module_t m) {
    LOCK;
    for (tinynv_module_t *p = &gpu.modules; *p; p = &(*p)->next)
        if (*p == m) {
            if (m->graph_refs)
                return INVALID;
            if (drain())
                return DRIVER;
            *p = m->next;
            discard_module(m);
            return gpu.failed ? DRIVER : OK;
        }
    return INVALID;
}
Status tinynv_get_global(tinynv_module_t m, const char *name, uint64_t *addr, size_t *size) {
    LOCK;
    uint64_t offset, len;
    if (!m || !name || !addr || !size || tinynv_cubin_global(&m->elf, name, &offset, &len) ||
        len > m->image.requested || offset > m->image.requested - len)
        return INVALID;
    *addr = m->image.va + offset;
    *size = len;
    return OK;
}
Status tinynv_get_kernel(tinynv_module_t m, const char *name, tinynv_kernel_t *out) {
    LOCK;
    if (!m || !name || !out)
        return INVALID;
    const tinynv_kernel_desc_t *d = tinynv_cubin_kernel(&m->elf, name);
    if (!d)
        return INVALID;
    tinynv_kernel_t k = &m->kernels[d - m->elf.kernels];
    if (!k->mod) {
        if (tinynv_cubin_image(&m->elf, name, 0, &k->layout))
            return INVALID;
        k->mod = m;
        k->desc = d;
    }
    *out = k;
    return OK;
}
Status tinynv_kernel_info(tinynv_kernel_t k, tinynv_kernel_info_t *i) {
    LOCK;
    if (!k || !i)
        return INVALID;
    const tinynv_kernel_desc_t *d = k->desc;
    const tinynv_cubin_t *c = &k->mod->elf;
    if (d->nparams > 64 || !tinynv_kernel_thread_limit(d))
        return UNSUPPORTED;
    *i = (tinynv_kernel_info_t){.num_params = d->nparams,
                                .param_base = d->param_base,
                                .regs = d->regs,
                                .max_threads = tinynv_kernel_thread_limit(d),
                                .static_smem = d->static_smem,
                                .local_size_bytes = d->min_stack,
                                .const_size_bytes = c->const3_size,
                                .ptx_version = c->ptx_version,
                                .cluster_size_must_be_set = d->explicit_cluster,
                                .attr_reported = 0x3c8c | (c->ptx_version >= 0 ? 32 : 0)};
    for (int j = 0; j < 3; j++)
        i->required_cluster[j] = d->cluster_dim[j];
    for (int j = 0; j < d->nparams; j++) {
        i->params[j].offset = d->params[j].offset;
        i->params[j].size = d->params[j].size;
    }
    return OK;
}
// GB205 has two SMs per TPC. Allocate for the physical topology, including
// disabled units. Replace scratch only after older grids have retired.
static Status ensure_stack(uint32_t minimum) {
    if (minimum > 1024 * 1024)
        return UNSUPPORTED;
    uint32_t stack = (minimum + 0x240 + 31) & ~31u;
    if (stack <= gpu.stack)
        return OK;
    uint64_t per = ((uint64_t)stack * 32 * gpu.info.max_warps_per_mp * 2 + 32767) & ~32767ULL;
    uint64_t bytes = (per * gpu.info.tpc_count + 131071) & ~131071ULL;
    if (drain())
        return DRIVER;
    Buffer next = {0};
    Status r = allocate(&next, bytes, false);
    if (r)
        return r;
    Slot slot;
    if (reserve(&slot)) {
        release(&next);
        return DRIVER;
    }
    uint32_t pb[] = {method(1, 0x7b0, 2),
                     LOCAL_WINDOW >> 32,
                     (uint32_t)LOCAL_WINDOW,
                     method(1, 0x2a0, 2),
                     SHARED_WINDOW >> 32,
                     (uint32_t)SHARED_WINDOW,
                     method(1, 0x790, 2),
                     next.va >> 32,
                     next.va,
                     method(1, 0x2e4, 3),
                     per >> 32,
                     per,
                     0xff};
    memcpy(slot.pb, pb, sizeof pb);
    if (submit(NULL, &slot, sizeof(pb) / 4) || wait_for(gpu.seq))
        return DRIVER;
    release(&gpu.scratch);
    gpu.scratch = next;
    gpu.stack = stack;
    return OK;
}
Status tinynv_launch(tinynv_stream_t s, tinynv_kernel_t k, unsigned gx, unsigned gy, unsigned gz,
                     unsigned bx, unsigned by, unsigned bz, unsigned dyn, const void *params,
                     size_t n) {
    LOCK;
    if (!k || !READY(&gpu) || (!params && n))
        return INVALID;
    const tinynv_kernel_desc_t *d = k->desc;
    if (!gx || gx > 0x7fffffff || !gy || gy > 65535 || !gz || gz > 65535 || !bx || !by || !bz ||
        bx > 1024 || by > 1024 || bz > 64 || bx * by * bz > tinynv_kernel_thread_limit(d) ||
        (uint64_t)d->static_smem + dyn > 99 * 1024 || d->num_barriers > 31)
        return INVALID;
    if (d->explicit_cluster || d->cluster_dim[0] || d->cluster_dim[1] || d->cluster_dim[2])
        return UNSUPPORTED;
    if ((n && d->param_base < 0x380) || d->param_base > CB_SIZE || n > CB_SIZE - d->param_base)
        return INVALID;
    for (int i = 0; i < d->nparams; i++) {
        if (d->params[i].offset > n || d->params[i].size > n - d->params[i].offset)
            return INVALID;
    }
    Status r = ensure_stack(d->min_stack);
    if (r)
        return r;
    tinynv_qmd_program_t prog = {.regs = d->regs,
                                 .shmem = (1024 + d->static_smem + dyn + 127) & ~127u,
                                 .slm_per_thread = gpu.stack,
                                 .prog_size = d->text_size,
                                 .sass_version =
                                     tinynv_sass_version(0xa04), // GB205 GR_INFO_SM_VERSION
                                 .barriers = d->num_barriers};
    uint64_t base = k->mod->image.va;
    tinynv_qmd_launch_t l = {
        .grid = {gx, gy, gz}, .block = {bx, by, bz}, .program_addr = base + k->layout.text_off};
    size_t cb = d->param_base + n;
    if (cb < 0x380)
        cb = 0x380;
    for (unsigned i = 0; i < TINYNV_QMD_CONSTBUFS; i++) {
        if (i && !k->layout.constbuf[i].used)
            continue;
        uint64_t size = k->layout.constbuf[i].size;
        if (!i && size < cb)
            size = cb;
        if (size > CB_SIZE)
            return UNSUPPORTED;
        prog.constbuf_used[i] = l.constbuf_set[i] = 1;
        prog.constbuf_size[i] = size;
        l.constbuf_addr[i] = i ? base + k->layout.constbuf[i].off : 0;
    }
    Grid grid = {.prog = prog, .launch = l,
                 .bytes = TINYNV_QMD_SLOT_BYTES + ((prog.constbuf_size[0] + 255) & ~255u),
                 .param_base = d->param_base, .params = params, .n = n};
    return capturing(s) ? record_grid(&grid, k->mod) : enqueue(&grid);
}
int nvgpu_threads_per_sm(void) {
    LOCK;
    return 32 * gpu.info.max_warps_per_mp;
}
int nvgpu_copy_kind(const void *dst, const void *src) {
    LOCK;
    return (device_range((uintptr_t)dst, 1) ? 1 : 0) | (device_range((uintptr_t)src, 1) ? 2 : 0);
}
