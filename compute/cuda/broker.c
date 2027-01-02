// Native macuda tinynv transport for the GB205 broker. No local GPU open path.
#include "nvgpu_vk_remote.h"
#include "internal.h"
#include "cubin.h"
#include "qmd.h"
#include <cuda.h>
#include <pthread.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <stdatomic.h>

#define SLOTS 128
#define CB_SIZE 65536
#define PB_OFF (TINYNV_QMD_SLOT_BYTES + CB_SIZE)
#define STRIDE (PB_OFF + 256)
#define STAGING_CHUNK (8u << 20)
#define STAGING_SLOTS 2u
#define STAGING_TOTAL (STAGING_CHUNK * STAGING_SLOTS)
#define MAX_PENDING_WAITS 32u
#define LOCAL_WINDOW 0x729300000000ULL
#define SHARED_WINDOW 0x729400000000ULL

enum { BUF_VRAM = 0, BUF_GART = 1, BUF_BAR1 = 2 };

typedef tinynv_status_t Status;
typedef struct PhysSpan {
    uint64_t phys, size;
} PhysSpan;

typedef struct Buffer {
    uint64_t va, phys, size, requested;
    unsigned char *cpu;
    uint8_t mem_kind;
    uint32_t nspans;
    PhysSpan *spans;
    struct Buffer *next;
} Buffer;

typedef struct {
    uint32_t sem_id;
    uint64_t seq;
} SlotFence;

struct tinynv_stream {
    NVGPUVkSem timeline;
    uint64_t seq;
    NVGPUVkChannel *last_chan;
    bool is_default;
    bool non_blocking;
    NVGPUVkSemOp waits[MAX_PENDING_WAITS];
    uint32_t nwaits;
    struct tinynv_stream *next;
};

struct tinynv_event {
    uint32_t sem_id;
    uint64_t seq;
    NVGPUVkSem stamp;
};

struct tinynv_device {
    NVGPUContext *ctx;
    NVGPUVkDeviceInfo info;
    NVGPUVkChannel *chan;     /* GR0 compute + M2MF + GRCE */
    NVGPUVkChannel *copy_h2d; /* COPY5 async H2D/D2D */
    NVGPUVkChannel *copy_d2h; /* COPY4 async D2H (full-duplex) */
    bool own_copy_h2d;
    bool own_copy_d2h;
    struct tinynv_stream boot_stream;
    tinynv_stream_t default_stream;
    tinynv_stream_t streams;
    bool default_claimed;
    uint64_t total_submits;
    uint32_t slot_cursor;
    SlotFence slot_fence[SLOTS];
    uint32_t stage_cursor;
    SlotFence stage_fence[STAGING_SLOTS];
    bool failed;
    bool no_bar1;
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
    return "nvgpu-brokerd/arm64/sm_120-bar1-dualce";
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

static tinynv_stream_t resolve_stream(tinynv_stream_t s) {
    return (uintptr_t)s > 2 ? s : gpu.default_stream;
}

static void release(Buffer *b) {
    if (!b->size || gpu.failed)
        return;
    bool is_gart = (b->mem_kind == BUF_GART);
    if (nvgpu_vk_va_unbind(gpu.ctx, b->va, b->size, is_gart, true)) {
        gpu.failed = true;
        return; // retain backing until the broker drains this client
    }
    nvgpu_vk_va_free(gpu.ctx, b->va, b->size);
    if (b->mem_kind == BUF_BAR1) {
        /* Balance the -1 direct adjustment done on BAR1 allocation. */
        nvgpu_vk_bar1_adjust_direct(gpu.ctx, 1);
        nvgpu_vk_free_bar1(gpu.ctx, b->phys, b->size);
    } else if (is_gart) {
        nvgpu_vk_free_gart(gpu.ctx, b->phys, b->size);
    } else if (b->nspans > 0 && b->spans) {
        for (uint32_t i = 0; i < b->nspans; i++)
            nvgpu_vk_free_vram(gpu.ctx, b->spans[i].phys, b->spans[i].size);
        free(b->spans);
    } else {
        nvgpu_vk_free_vram(gpu.ctx, b->phys, b->size);
    }
    *b = (Buffer){0};
}

static Status allocate_bar1(Buffer *b, size_t n) {
    if (gpu.no_bar1 || !n || n > SIZE_MAX - 65535 || gpu.failed)
        return OOM;
    uint64_t size = (n + 65535) & ~65535ULL, phys = 0, va = 0;
    void *cpu = NULL;
    if (nvgpu_vk_alloc_bar1(gpu.ctx, size, 65536, &phys, &cpu) != 0 || !cpu)
        return OOM;
    /* We explicitly call nvgpu_vk_bar1_mark_dirty() whenever CPU writes to BAR1
     * so resident graph replays that don't touch BAR1 incur zero MMIO readbacks. */
    nvgpu_vk_bar1_adjust_direct(gpu.ctx, -1);
    if (!nvgpu_vk_va_alloc(gpu.ctx, size, 65536, 0, false, &va)) {
        if (!nvgpu_vk_va_bind(gpu.ctx, va, phys, size, false, 0, true)) {
            *b = (Buffer){.va = va,
                          .phys = phys,
                          .size = size,
                          .requested = n,
                          .cpu = (unsigned char *)cpu,
                          .mem_kind = BUF_BAR1,
                          .next = NULL};
            return OK;
        }
        nvgpu_vk_va_free(gpu.ctx, va, size);
    }
    nvgpu_vk_bar1_adjust_direct(gpu.ctx, 1);
    nvgpu_vk_free_bar1(gpu.ctx, phys, size);
    return OOM;
}

static Status allocate_chunked_vram(Buffer *b, size_t n, uint64_t size) {
    uint64_t used = nvgpu_vk_get_vram_used(gpu.ctx);
    if (used >= gpu.info.vram_size_bytes || gpu.info.vram_size_bytes - used < size)
        return OOM;
    uint64_t va = 0;
    if (nvgpu_vk_va_alloc(gpu.ctx, size, 65536, 0, false, &va) != 0 || !va)
        return OOM;
    uint32_t cap = 32, nspans = 0;
    PhysSpan *spans = calloc(cap, sizeof(*spans));
    if (!spans) {
        nvgpu_vk_va_free(gpu.ctx, va, size);
        return OOM;
    }
    uint64_t off = 0, step = 512ULL << 20;
    while (off < size) {
        uint64_t rem = size - off;
        uint64_t chunk = rem < step ? rem : step;
        chunk &= ~65535ULL;
        uint64_t cphys = 0;
        while (chunk >= 65536ULL && nvgpu_vk_alloc_vram(gpu.ctx, chunk, 65536, &cphys) != 0) {
            step = (chunk >> 1) & ~65535ULL;
            chunk = step;
        }
        if (chunk < 65536ULL)
            goto fail;
        if (nspans == cap) {
            uint32_t ncap = cap * 2;
            PhysSpan *ns = realloc(spans, (size_t)ncap * sizeof(*ns));
            if (!ns) {
                nvgpu_vk_free_vram(gpu.ctx, cphys, chunk);
                goto fail;
            }
            spans = ns;
            cap = ncap;
        }
        bool last = (off + chunk == size);
        if (nvgpu_vk_va_bind(gpu.ctx, va + off, cphys, chunk, false, 0, last) != 0) {
            nvgpu_vk_free_vram(gpu.ctx, cphys, chunk);
            goto fail;
        }
        spans[nspans++] = (PhysSpan){.phys = cphys, .size = chunk};
        off += chunk;
    }
    *b = (Buffer){.va = va,
                  .phys = spans[0].phys,
                  .size = size,
                  .requested = n,
                  .cpu = NULL,
                  .mem_kind = BUF_VRAM,
                  .nspans = nspans,
                  .spans = spans,
                  .next = NULL};
    return OK;
fail:
    if (off > 0)
        nvgpu_vk_va_unbind(gpu.ctx, va, off, false, true);
    nvgpu_vk_va_free(gpu.ctx, va, size);
    for (uint32_t i = 0; i < nspans; i++)
        nvgpu_vk_free_vram(gpu.ctx, spans[i].phys, spans[i].size);
    free(spans);
    return OOM;
}

static Status allocate(Buffer *b, size_t n, uint8_t kind) {
    if (!n || n > SIZE_MAX - 65535 || gpu.failed)
        return INVALID;
    if (kind == BUF_BAR1)
        return allocate_bar1(b, n);
    bool host = (kind == BUF_GART);
    uint64_t size = (n + 65535) & ~65535ULL, phys = 0, va = 0;
    void *cpu = NULL;
    int rc = host ? nvgpu_vk_alloc_gart(gpu.ctx, size, 65536, &phys, &cpu)
                  : nvgpu_vk_alloc_vram(gpu.ctx, size, 65536, &phys);
    if (rc) {
        if (!host && size > 65536ULL && allocate_chunked_vram(b, n, size) == OK)
            return OK;
        goto fail;
    }
    if (!nvgpu_vk_va_alloc(gpu.ctx, size, 65536, 0, false, &va)) {
        if (!nvgpu_vk_va_bind(gpu.ctx, va, phys, size, host, 0, true)) {
            *b = (Buffer){.va = va,
                          .phys = phys,
                          .size = size,
                          .requested = n,
                          .cpu = (unsigned char *)cpu,
                          .mem_kind = kind,
                          .next = NULL};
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

static bool vmm_range_mapped(uint64_t addr, size_t n);

static bool contains(const Buffer *b, uint64_t addr, size_t n) {
    return n <= b->requested && addr >= b->va && addr - b->va <= b->requested - n;
}

static bool device_range(uint64_t addr, size_t n) {
    for (Buffer *b = gpu.allocs; b; b = b->next)
        if (b->mem_kind != BUF_GART && contains(b, addr, n))
            return true;
    for (tinynv_module_t m = gpu.modules; m; m = m->next)
        if (contains(&m->image, addr, n))
            return true;
    return vmm_range_mapped(addr, n);
}

static bool find_pinned_host(const void *ptr, size_t n, uint64_t *out_va) {
    for (Buffer *b = gpu.allocs; b; b = b->next) {
        if (b->mem_kind != BUF_GART || !b->cpu || (uintptr_t)ptr < (uintptr_t)b->cpu)
            continue;
        size_t off = (uintptr_t)ptr - (uintptr_t)b->cpu;
        if (off >= b->requested)
            continue;
        if (n > b->requested - off)
            return false;
        *out_va = b->va + off;
        return true;
    }
    return false;
}

static Status wait_sem(uint32_t sem_id, uint64_t seq) {
    if (!READY(&gpu))
        return DRIVER;
    if (!seq)
        return OK;
    if (nvgpu_vk_sem_wait(gpu.ctx, &sem_id, &seq, 1, false, 30000000000ULL)) {
        gpu.failed = true;
        tinynv_fail("broker completion failed at sem %u ticket %llu", sem_id,
                    (unsigned long long)seq);
        return DRIVER;
    }
    atomic_thread_fence(memory_order_acquire);
    return OK;
}

static Status wait_stream(tinynv_stream_t s) {
    tinynv_stream_t st = resolve_stream(s);
    if (!READY(&gpu) || !st)
        return DRIVER;
    return wait_sem(st->timeline.id, st->seq);
}

typedef struct {
    uint32_t idx;
    uint64_t va;
    unsigned char *cpu;
    uint32_t *pb;
} Slot;

static Status reserve(Slot *s) {
    if (!READY(&gpu))
        return DRIVER;
    uint32_t idx = gpu.slot_cursor++ % SLOTS;
    SlotFence f = gpu.slot_fence[idx];
    if (f.seq && wait_sem(f.sem_id, f.seq))
        return DRIVER;
    size_t off = (size_t)idx * STRIDE;
    s->idx = idx;
    s->va = gpu.ring.va + off;
    s->cpu = gpu.ring.cpu + off;
    s->pb = (uint32_t *)(s->cpu + PB_OFF);
    return OK;
}

static uint32_t method(unsigned sub, unsigned addr, unsigned n) {
    return (1u << 29) | (n << 16) | (sub << 13) | (addr >> 2);
}

/* ARM64 Device-GRE / Write-Combining BAR1 faults (SIGBUS) on DC ZVA (libc memset)
 * or unaligned overlapping 16B SIMD stores (libc memcpy). Stream naturally aligned
 * 64-bit/32-bit stores instead so WC buffers coalesce safely at full bandwidth. */
static void wc_copy(void *dst_p, const void *src_p, size_t n) {
    volatile uint8_t *d = (volatile uint8_t *)dst_p;
    const uint8_t *s = (const uint8_t *)src_p;
    while (n && ((uintptr_t)d & 7u)) {
        *d++ = *s++;
        n--;
    }
    while (n >= 8) {
        uint64_t v;
        memcpy(&v, s, 8);
        *(volatile uint64_t *)d = v;
        d += 8;
        s += 8;
        n -= 8;
    }
    while (n >= 4) {
        uint32_t v;
        memcpy(&v, s, 4);
        *(volatile uint32_t *)d = v;
        d += 4;
        s += 4;
        n -= 4;
    }
    while (n--)
        *d++ = *s++;
}

static void add_wait_dedup(NVGPUVkSemOp *waits, uint32_t *nw, uint32_t cap,
                           uint32_t sem_id, uint64_t val) {
    if (!val)
        return;
    if (nvgpu_vk_sem_get(gpu.ctx, sem_id) >= val)
        return;
    for (uint32_t i = 0; i < *nw; i++) {
        if (waits[i].sem_id == sem_id) {
            if (val > waits[i].value)
                waits[i].value = val;
            return;
        }
    }
    if (*nw < cap)
        waits[(*nw)++] = (NVGPUVkSemOp){.sem_id = sem_id, .value = val};
}

static Status submit_pb_chan(tinynv_stream_t s, NVGPUVkChannel *ch, uint64_t addr,
                             unsigned n, uint32_t slot_idx) {
    tinynv_stream_t st = resolve_stream(s);
    if (!READY(&gpu) || !st || !ch)
        return DRIVER;

    NVGPUVkSemOp waits[64];
    uint32_t nw = 0;

    /* Preserve strict in-stream ordering across engine hops (GR0 <-> COPY5 <-> COPY4). */
    if (st->seq > 0 && st->last_chan && st->last_chan != ch)
        add_wait_dedup(waits, &nw, 64, st->timeline.id, st->seq);

    /* Standard CUDA legacy default-stream implicit ordering (pure GPU semaphore waits). */
    if (st->is_default) {
        for (tinynv_stream_t o = gpu.streams; o; o = o->next) {
            if (o != st && !o->non_blocking && o->seq > 0)
                add_wait_dedup(waits, &nw, 64, o->timeline.id, o->seq);
        }
    } else if (!st->non_blocking && gpu.default_stream && gpu.default_stream != st &&
               gpu.default_stream->seq > 0) {
        add_wait_dedup(waits, &nw, 64, gpu.default_stream->timeline.id, gpu.default_stream->seq);
    }

    /* Explicit cross-stream cudaStreamWaitEvent dependencies. */
    for (uint32_t i = 0; i < st->nwaits; i++)
        add_wait_dedup(waits, &nw, 64, st->waits[i].sem_id, st->waits[i].value);
    st->nwaits = 0;

    NVGPUGpfifoEntry e = {.addr = addr, .size_bytes = n * 4};
    uint64_t next_seq = st->seq + 1;
    NVGPUVkSemOp sig = {.sem_id = st->timeline.id, .value = next_seq};
    atomic_thread_fence(memory_order_seq_cst);
    if (nvgpu_vk_chan_submit(gpu.ctx, ch, nw ? waits : NULL, nw, &e, 1, &sig, 1)) {
        gpu.failed = true;
        tinynv_fail("broker channel submit failed");
        return DRIVER;
    }
    st->seq = next_seq;
    st->last_chan = ch;
    gpu.total_submits++;
    if (slot_idx < SLOTS)
        gpu.slot_fence[slot_idx] = (SlotFence){.sem_id = st->timeline.id, .seq = next_seq};
    return OK;
}

static Status submit_slot(tinynv_stream_t s, NVGPUVkChannel *ch, Slot *slot, unsigned n) {
    if (gpu.ring.mem_kind == BUF_BAR1)
        nvgpu_vk_bar1_mark_dirty(gpu.ctx);
    return submit_pb_chan(s, ch, slot->va + PB_OFF, n, slot->idx);
}

#include "chain.h"

static Status drain_all(void) {
    if (flush_batch())
        return DRIVER;
    for (tinynv_stream_t st = gpu.streams; st; st = st->next) {
        if (st->seq && wait_sem(st->timeline.id, st->seq))
            return DRIVER;
    }
    return OK;
}

static Status drain_stream(tinynv_stream_t s) {
    tinynv_stream_t st = resolve_stream(s);
    if (!READY(&gpu) || !st)
        return DRIVER;
    if (pending.count && (pending_stream == st || st->is_default || !st->non_blocking)) {
        if (flush_batch())
            return DRIVER;
    }
    if (st->is_default)
        return drain_all();
    return wait_stream(st);
}

static Status copy_on(tinynv_stream_t s, NVGPUVkChannel *ch, uint64_t dst, uint64_t src, size_t n) {
    tinynv_stream_t st = resolve_stream(s);
    if (pending.count && (pending_stream == st || st->is_default || !st->non_blocking) &&
        flush_batch())
        return DRIVER;
    while (n) {
        Slot slot;
        if (reserve(&slot))
            return DRIVER;
        uint32_t z = n > 0x10000000 ? 0x10000000 : (uint32_t)n;
        uint32_t pb[] = {method(4, 0x400, 8), src >> 32, src, dst >> 32, dst, z, z, z, 1,
                         method(4, 0x300, 1), 0x186};
        wc_copy(slot.pb, pb, sizeof(pb));
        if (submit_slot(st, ch, &slot, sizeof(pb) / 4))
            return DRIVER;
        dst += z;
        src += z;
        n -= z;
    }
    return OK;
}

/* Native 0xCAB5 Copy Engine hardware inline constant fill (SET_REMAP_CONST_A).
 * Runs 100% asynchronously at GDDR7 speed with zero USB4 traffic and zero host stall. */
static Status fill_chunk(tinynv_stream_t st, NVGPUVkChannel *ch, uint64_t dst, uint32_t fill32,
                         uint32_t bytes, bool use_u32) {
    Slot slot;
    if (reserve(&slot))
        return DRIVER;
    uint32_t elems = use_u32 ? (bytes >> 2) : bytes;
    uint32_t remap = use_u32 ? 0x00034444u : 0x00004444u;
    uint32_t pb[] = {
        method(4, 0x400, 8),
        (uint32_t)(dst >> 32), (uint32_t)dst,
        (uint32_t)(dst >> 32), (uint32_t)dst,
        bytes, bytes, elems, 1u,
        method(4, 0x700, 1), fill32,
        method(4, 0x708, 1), remap,
        method(4, 0x300, 1), 0x00000586u,
    };
    wc_copy(slot.pb, pb, sizeof(pb));
    return submit_slot(st, ch, &slot, sizeof(pb) / 4);
}

static Status fill_device(tinynv_stream_t s, uint64_t dst, int value, size_t n) {
    tinynv_stream_t st = resolve_stream(s);
    if (!READY(&gpu) || !st)
        return DRIVER;
    if (pending.count && (pending_stream == st || st->is_default || !st->non_blocking) &&
        flush_batch())
        return DRIVER;
    /* Keep compute-stream memsets on GR0's GRCE subch 4 to avoid cross-channel
     * semaphore bounces inside interleaved CUDA Graphs (e.g. llama.cpp FA=off). */
    NVGPUVkChannel *ch = (st->last_chan == gpu.chan) ? gpu.chan : gpu.copy_h2d;
    uint32_t fill32 = (uint32_t)(uint8_t)value * 0x01010101u;
    while (n) {
        if ((dst & 3ULL) != 0 || n < 4) {
            uint32_t lead = (dst & 3ULL) ? (uint32_t)(4ULL - (dst & 3ULL)) : (uint32_t)n;
            if (lead > n)
                lead = (uint32_t)n;
            if (fill_chunk(st, ch, dst, fill32, lead, false))
                return DRIVER;
            dst += lead;
            n -= lead;
        } else {
            size_t aligned = n & ~(size_t)3;
            uint32_t z = aligned > 0x10000000 ? 0x10000000 : (uint32_t)aligned;
            if (fill_chunk(st, ch, dst, fill32, z, true))
                return DRIVER;
            dst += z;
            n -= z;
        }
    }
    return OK;
}

// Pageable transfers use 2 x 8 MiB ping-pong staging to overlap CPU memcpy with USB4 DMA.
// Pinned GART allocations bypass CPU staging completely on dedicated COPY5/COPY4 engines.
static Status transfer(tinynv_stream_t s, uint64_t va, void *ptr, size_t n, bool upload, bool fill,
                       int value) {
    if (!n)
        return OK;
    if (fill)
        return fill_device(s, va, value, n);
    if (!ptr)
        return INVALID;
    tinynv_stream_t st = resolve_stream(s);
    NVGPUVkChannel *ch = upload ? gpu.copy_h2d : gpu.copy_d2h;

    uint64_t host_va = 0;
    if (find_pinned_host(ptr, n, &host_va))
        return copy_on(st, ch, upload ? va : host_va, upload ? host_va : va, n);

    if (upload) {
        uint64_t last_seq = 0;
        uint32_t last_sem = 0;
        while (n) {
            size_t z = n > STAGING_CHUNK ? STAGING_CHUNK : n;
            uint32_t si = gpu.stage_cursor++ % STAGING_SLOTS;
            if (gpu.stage_fence[si].seq &&
                wait_sem(gpu.stage_fence[si].sem_id, gpu.stage_fence[si].seq))
                return DRIVER;
            unsigned char *scpu = gpu.stage.cpu + (size_t)si * STAGING_CHUNK;
            uint64_t sva = gpu.stage.va + (uint64_t)si * STAGING_CHUNK;
            memcpy(scpu, ptr, z);
            if (copy_on(st, ch, va, sva, z))
                return DRIVER;
            gpu.stage_fence[si] = (SlotFence){.sem_id = st->timeline.id, .seq = st->seq};
            last_sem = st->timeline.id;
            last_seq = st->seq;
            ptr = (unsigned char *)ptr + z;
            va += z;
            n -= z;
        }
        /* Wait for staging copy to finish before caller can mutate pageable src. */
        return wait_sem(last_sem, last_seq);
    } else {
        /* Ping-pong D2H: overlap CE DMA into slot s with CPU memcpy out of slot s^1. */
        struct {
            bool busy;
            uint32_t si;
            uint32_t sem_id;
            uint64_t seq;
            unsigned char *dst;
            size_t len;
        } inflight[STAGING_SLOTS] = {0};
        uint32_t q = 0;
        while (n) {
            uint32_t p = q & 1u;
            if (inflight[p].busy) {
                if (wait_sem(inflight[p].sem_id, inflight[p].seq))
                    return DRIVER;
                memcpy(inflight[p].dst, gpu.stage.cpu + (size_t)inflight[p].si * STAGING_CHUNK,
                       inflight[p].len);
                inflight[p].busy = false;
            }
            size_t z = n > STAGING_CHUNK ? STAGING_CHUNK : n;
            uint32_t si = gpu.stage_cursor++ % STAGING_SLOTS;
            if (gpu.stage_fence[si].seq &&
                wait_sem(gpu.stage_fence[si].sem_id, gpu.stage_fence[si].seq))
                return DRIVER;
            uint64_t sva = gpu.stage.va + (uint64_t)si * STAGING_CHUNK;
            if (copy_on(st, ch, sva, va, z))
                return DRIVER;
            gpu.stage_fence[si] = (SlotFence){.sem_id = st->timeline.id, .seq = st->seq};
            inflight[p].busy = true;
            inflight[p].si = si;
            inflight[p].sem_id = st->timeline.id;
            inflight[p].seq = st->seq;
            inflight[p].dst = (unsigned char *)ptr;
            inflight[p].len = z;
            ptr = (unsigned char *)ptr + z;
            va += z;
            n -= z;
            q++;
        }
        for (uint32_t k = 0; k < STAGING_SLOTS; k++) {
            uint32_t p = (q + k) & 1u;
            if (inflight[p].busy) {
                if (wait_sem(inflight[p].sem_id, inflight[p].seq))
                    return DRIVER;
                memcpy(inflight[p].dst, gpu.stage.cpu + (size_t)inflight[p].si * STAGING_CHUNK,
                       inflight[p].len);
                inflight[p].busy = false;
            }
        }
        return OK;
    }
}

#include "resident.h"
#include "vmm.h"

static Status new_alloc(tinynv_device_t d, size_t n, bool host, uint64_t *out) {
    if (!READY(d) || !out)
        return INVALID;
    Buffer *b = calloc(1, sizeof(*b));
    if (!b)
        return OOM;
    Status r = allocate(b, n, host ? BUF_GART : BUF_VRAM);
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
        if ((b->mem_kind == BUF_GART) != host || ptr != (host ? (uintptr_t)b->cpu : b->va))
            continue;
        if (drain_all())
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
    if (!n)
        return OK;
    if (!device_range(d, n) || !device_range(a, n))
        return INVALID;
    tinynv_stream_t st = resolve_stream(s);
    NVGPUVkChannel *ch = (st && st->last_chan == gpu.chan) ? gpu.chan : gpu.copy_h2d;
    return copy_on(st, ch, d, a, n);
}

Status tinynv_memset(tinynv_stream_t s, uint64_t d, int v, size_t n) {
    LOCK;
    return !n || device_range(d, n) ? fill_device(s, d, v, n) : INVALID;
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
        drain_all();
        if (recording)
            destroy_graph(recording);
        while (graphs) {
            tinynv_graph_t g = graphs;
            graphs = g->next;
            destroy_graph(g);
        }
        if (getenv("TINYCUDART_STATS"))
            fprintf(stderr,
                    "[nvgpu-cuda] submits=%llu batches=%llu grids=%llu records=%llu "
                    "resident_submits=%llu resident_grids=%llu ring=%s dual_ce=%d\n",
                    gpu.total_submits, stats.batches, stats.grids, stats.records, stats.launches,
                    stats.resident_grids, gpu.ring.mem_kind == BUF_BAR1 ? "bar1" : "gart",
                    (int)(gpu.own_copy_h2d && gpu.own_copy_d2h));
        if (gpu.own_copy_d2h && gpu.copy_d2h)
            nvgpu_vk_chan_destroy(gpu.ctx, gpu.copy_d2h);
        if (gpu.own_copy_h2d && gpu.copy_h2d)
            nvgpu_vk_chan_destroy(gpu.ctx, gpu.copy_h2d);
        nvgpu_vk_chan_destroy(gpu.ctx, gpu.chan);
    }
    while (gpu.streams) {
        tinynv_stream_t st = gpu.streams;
        gpu.streams = st->next;
        if (!gpu.failed && st->timeline.cpu_ptr)
            nvgpu_vk_sem_free(gpu.ctx, st->timeline.id);
        if (st != &gpu.boot_stream)
            free(st);
    }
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
    vmm_teardown_locked();
    release(&gpu.scratch);
    release(&gpu.stage);
    release(&gpu.ring);
    nvgpu_vk_close(gpu.ctx);
    gpu = (struct tinynv_device){0};
}

static Status tinynv_init_locked(void) {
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
    const char *nb = getenv("TINYNV_NO_BAR1");
    gpu.no_bar1 = (nb && nb[0] != '\0' && nb[0] != '0');
    const char *depth = getenv("TINYNV_CHAIN_DEPTH");
    if (depth) {
        unsigned long n = strtoul(depth, NULL, 10);
        if (n && n <= MAX_BATCH_GRIDS)
            batch_limit = (unsigned)n;
    }
    NVGPUVkDeviceInfo *i = &gpu.info;
    if (nvgpu_vk_get_info(gpu.ctx, i) || i->sm != 120 || i->cls_compute != 0xcec0 ||
        !i->tpc_count || !i->mp_count || !i->max_warps_per_mp || !i->client_va_size) {
        tinynv_fail("broker initialization failed (SM %u, class %#x)", i->sm, i->cls_compute);
        gpu.failed = true;
        return DRIVER;
    }

    /* Prefer ReBAR BAR1 WC VRAM for QMD/CB0/PB ring; fall back cleanly to GART. */
    if (allocate_bar1(&gpu.ring, SLOTS * STRIDE) != OK &&
        allocate(&gpu.ring, SLOTS * STRIDE, BUF_GART) != OK) {
        gpu.failed = true;
        return DRIVER;
    }
    if (allocate(&gpu.stage, STAGING_TOTAL, BUF_GART) != OK ||
        nvgpu_vk_sem_alloc(gpu.ctx, 0, &gpu.boot_stream.timeline) ||
        nvgpu_vk_chan_create(gpu.ctx,
                             NVGPU_VK_ENG_COMPUTE | NVGPU_VK_ENG_M2MF | NVGPU_VK_ENG_COPY |
                                 NVGPU_VK_CHAN_FLAG_NO_L2_COH,
                             &gpu.chan)) {
        tinynv_fail("broker channel/staging initialization failed");
        gpu.failed = true;
        return DRIVER;
    }

    /* Dedicated async COPY5 (H2D) and COPY4 (D2H) channels for full-duplex USB4 DMA. */
    if (nvgpu_vk_chan_create(gpu.ctx, NVGPU_VK_ENG_COPY | NVGPU_VK_CHAN_FLAG_NO_L2_COH,
                             &gpu.copy_h2d) == 0 &&
        gpu.copy_h2d) {
        gpu.own_copy_h2d = true;
    } else {
        gpu.copy_h2d = gpu.chan;
    }
    if (nvgpu_vk_chan_create(gpu.ctx, NVGPU_VK_ENG_COPY | NVGPU_VK_CHAN_FLAG_NO_L2_COH,
                             &gpu.copy_d2h) == 0 &&
        gpu.copy_d2h) {
        gpu.own_copy_d2h = true;
    } else {
        gpu.copy_d2h = gpu.copy_h2d;
    }

    gpu.boot_stream.is_default = true;
    gpu.boot_stream.next = NULL;
    gpu.streams = &gpu.boot_stream;
    gpu.default_stream = &gpu.boot_stream;
    return OK;
}

Status tinynv_init(void) {
    LOCK;
    return tinynv_init_locked();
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
    tinynv_stream_t st = calloc(1, sizeof(*st));
    if (!st)
        return OOM;
    if (nvgpu_vk_sem_alloc(d->ctx, 0, &st->timeline)) {
        free(st);
        return OOM;
    }
    if (!gpu.default_claimed) {
        gpu.default_claimed = true;
        st->is_default = true;
        gpu.default_stream = st;
    }
    st->next = gpu.streams;
    gpu.streams = st;
    *s = st;
    return OK;
}

void nvgpu_stream_set_nonblocking(tinynv_stream_t s, int non_blocking) {
    LOCK;
    if ((uintptr_t)s > 2 && !s->is_default)
        s->non_blocking = non_blocking != 0;
}

Status tinynv_stream_sync(tinynv_stream_t s) {
    LOCK;
    return drain_stream(s);
}

Status tinynv_stream_destroy(tinynv_stream_t s) {
    LOCK;
    if ((uintptr_t)s <= 2 || s == &gpu.boot_stream)
        return INVALID;
    Status r = drain_stream(s);
    for (tinynv_stream_t *it = &gpu.streams; *it; it = &(*it)->next) {
        if (*it == s) {
            *it = s->next;
            break;
        }
    }
    if (gpu.default_stream == s)
        gpu.default_stream = &gpu.boot_stream;
    if (!gpu.failed && s->timeline.cpu_ptr)
        nvgpu_vk_sem_free(gpu.ctx, s->timeline.id);
    free(s);
    return r;
}

int tinynv_stream_needs_wait(tinynv_stream_t s) {
    LOCK;
    tinynv_stream_t st = resolve_stream(s);
    if (!READY(&gpu) || !st)
        return 1;
    if (pending.count && (pending_stream == st || st->is_default) && flush_batch())
        return 1;
    if (st->is_default) {
        for (tinynv_stream_t o = gpu.streams; o; o = o->next)
            if (o->seq && nvgpu_vk_sem_get(gpu.ctx, o->timeline.id) < o->seq)
                return 1;
        return 0;
    }
    return st->seq && nvgpu_vk_sem_get(gpu.ctx, st->timeline.id) < st->seq;
}

Status tinynv_stream_flush(tinynv_stream_t s) {
    (void)s;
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
    tinynv_stream_t st = resolve_stream(s);
    if (!e || !st || !READY(&gpu))
        return INVALID;
    Slot slot;
    if (flush_batch() || reserve(&slot))
        return DRIVER;
    uint64_t va = e->stamp.gpu_va;
    // Four-word semaphore release with WFI and a GPU nanosecond timestamp.
    uint32_t pb[] = {method(0, 0x5c, 5), va, va >> 32, 1, 0, 1u | (1u << 20) | (1u << 25)};
    wc_copy(slot.pb, pb, sizeof pb);
    NVGPUVkChannel *ch = st->last_chan ? st->last_chan : gpu.chan;
    if (submit_slot(st, ch, &slot, sizeof(pb) / 4))
        return DRIVER;
    e->sem_id = st->timeline.id;
    e->seq = st->seq;
    return OK;
}

Status tinynv_event_query(tinynv_event_t e, int *done) {
    LOCK;
    if (!e || !done || !READY(&gpu))
        return INVALID;
    *done = (!e->seq) || (nvgpu_vk_sem_get(gpu.ctx, e->sem_id) >= e->seq);
    return OK;
}

Status tinynv_event_sync(tinynv_event_t e) {
    LOCK;
    if (!e)
        return INVALID;
    return e->seq ? wait_sem(e->sem_id, e->seq) : OK;
}

Status tinynv_stream_wait_event(tinynv_stream_t s, tinynv_event_t e) {
    LOCK;
    tinynv_stream_t st = resolve_stream(s);
    if (!e || !st || !READY(&gpu))
        return INVALID;
    if (!e->seq || e->sem_id == st->timeline.id)
        return OK;
    if (nvgpu_vk_sem_get(gpu.ctx, e->sem_id) >= e->seq)
        return OK;
    /* Flush any pending batch on st first so the wait applies strictly before future work. */
    if (pending.count && pending_stream == st && flush_batch())
        return DRIVER;
    if (st->nwaits >= MAX_PENDING_WAITS) {
        if (wait_sem(e->sem_id, e->seq))
            return DRIVER;
        return OK;
    }
    st->waits[st->nwaits++] = (NVGPUVkSemOp){.sem_id = e->sem_id, .value = e->seq};
    return OK;
}

Status tinynv_event_destroy(tinynv_event_t e) {
    LOCK;
    if (!e)
        return INVALID;
    Status r = e->seq ? wait_sem(e->sem_id, e->seq) : OK;
    if (!r)
        nvgpu_vk_sem_free(gpu.ctx, e->stamp.id);
    free(e);
    return r;
}

Status tinynv_event_elapsed(float *ms, tinynv_event_t a, tinynv_event_t b) {
    LOCK;
    if (!ms || !a || !b || !a->seq || !b->seq)
        return INVALID;
    if (wait_sem(a->sem_id, a->seq) || wait_sem(b->sem_id, b->seq))
        return DRIVER;
    *ms = (float)(((double)b->stamp.cpu_ptr[1] - (double)a->stamp.cpu_ptr[1]) / 1e6);
    return OK;
}

Status tinynv_set_download_kernel(tinynv_device_t d, tinynv_kernel_t k, unsigned threads,
                                  unsigned bytes) {
    (void)d; (void)k; (void)threads; (void)bytes;
    tinynv_fail("broker uses the copy engine");
    return UNSUPPORTED;
}

Status tinynv_set_keepalive_kernel(tinynv_device_t d, tinynv_kernel_t k) {
    (void)d; (void)k;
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
    r = allocate(&m->image, im.len, BUF_VRAM);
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
            if (drain_all())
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
    if (drain_all())
        return DRIVER;
    Buffer next = {0};
    Status r = allocate(&next, bytes, BUF_VRAM);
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
    wc_copy(slot.pb, pb, sizeof pb);
    if (submit_slot(NULL, gpu.chan, &slot, sizeof(pb) / 4) || drain_all())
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
    Grid grid = {.prog = prog,
                 .launch = l,
                 .bytes = TINYNV_QMD_SLOT_BYTES + ((prog.constbuf_size[0] + 255) & ~255u),
                 .param_base = d->param_base,
                 .params = params,
                 .n = n};
    return capturing(s) ? record_grid(&grid, k->mod) : enqueue(s, &grid);
}

int nvgpu_threads_per_sm(void) {
    LOCK;
    return 32 * gpu.info.max_warps_per_mp;
}

int nvgpu_copy_kind(const void *dst, const void *src) {
    LOCK;
    return (device_range((uintptr_t)dst, 1) ? 1 : 0) | (device_range((uintptr_t)src, 1) ? 2 : 0);
}

int nvgpu_host_devptr(const void *host, uint64_t *out_va) {
    LOCK;
    if (!READY(&gpu) || !host || !out_va)
        return -1;
    return find_pinned_host(host, 1, out_va) ? 0 : -1;
}

int nvgpu_pointer_info(const void *ptr, uint64_t *out_dev_va, void **out_host_ptr) {
    LOCK;
    if (out_dev_va)
        *out_dev_va = 0;
    if (out_host_ptr)
        *out_host_ptr = NULL;
    if (!READY(&gpu) || !ptr)
        return 0;
    if (device_range((uintptr_t)ptr, 1)) {
        if (out_dev_va)
            *out_dev_va = (uintptr_t)ptr;
        return 2;
    }
    uint64_t va = 0;
    if (find_pinned_host(ptr, 1, &va)) {
        if (out_dev_va)
            *out_dev_va = va;
        if (out_host_ptr)
            *out_host_ptr = (void *)ptr;
        return 1;
    }
    return 0;
}

void nvgpu_cuda_batch_begin(void) {
    LOCK;
    if (READY(&gpu))
        nvgpu_vk_ring_batch_begin(gpu.ctx);
}

void nvgpu_cuda_batch_end(void) {
    LOCK;
    if (READY(&gpu))
        nvgpu_vk_ring_batch_end(gpu.ctx);
}
