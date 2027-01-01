// A chain fits either a ticketed ring slot or a dedicated VRAM/BAR1 allocation.
// The broker appends a WFI timeline release after each head dispatch.
#define MAX_CHAIN_GRIDS 1024u
#define MAX_GRAPH_SEGS 16u
#define MAX_GRAPH_GRIDS (MAX_CHAIN_GRIDS * MAX_GRAPH_SEGS)
#define MAX_GRAPH_BYTES (64u << 20)
#define MAX_BATCH_GRIDS 32u
#define DISPATCH_WORDS 6

typedef struct {
    tinynv_qmd_program_t prog;
    tinynv_qmd_launch_t launch;
    size_t bytes, param_base, n;
    const void *params;
} Grid;

typedef struct {
    uint64_t va;
    unsigned char *cpu;
    size_t used, tail_off;
    unsigned count, prev_shmem;
    tinynv_qmd_t tail;
} Chain;

static Status append_grid(Chain *c, Grid *g) {
    uint64_t addr = c->va + c->used;
    if (addr >> 40 || (addr & 255))
        return UNSUPPORTED; // PCAS and dependent QMD addresses are 32 bits in units of 256.
    tinynv_qmd_t q = {0};
    g->launch.constbuf_addr[0] = addr + TINYNV_QMD_SLOT_BYTES;
    if (tinynv_qmd_program(&q, &g->prog) || tinynv_qmd_launch(&q, &g->launch) || q.overlaps)
        return TINYNV_ERR_LAUNCH;
    unsigned char *bank = c->cpu + c->used + TINYNV_QMD_SLOT_BYTES;
    if (!tinynv_qmd_cbuf0((void *)bank, (g->bytes - TINYNV_QMD_SLOT_BYTES) / 4, 0,
                          SHARED_WINDOW, LOCAL_WINDOW, g->launch.grid, g->launch.block))
        return INVALID;
    if (g->n)
        memcpy(bank + g->param_base, g->params, g->n);
    if (c->count) {
        // Only the tail crosses the device boundary. Keep the per-grid
        // invalidations and device ordering for producer/consumer pairs.
        // Prefetch the next QMD when both grids stay within <= 16 KiB SMEM.
        tinynv_qmd_t prev = c->tail;
        if (tinynv_qmd_chain(&prev, addr, c->prev_shmem <= 16384 && g->prog.shmem <= 16384) ||
            prev.overlaps || tinynv_qmd_link_check(&prev, 0, 0, addr, NULL) ||
            tinynv_qmd_membar(&prev, TINYNV_QMD_MEMBAR_GPU))
            return TINYNV_ERR_LAUNCH;
        memcpy(c->cpu + c->tail_off, prev.b, sizeof prev.b);
    }
    c->prev_shmem = g->prog.shmem;
    c->tail = q;
    c->tail_off = c->used;
    c->used += g->bytes;
    c->count++;
    return OK;
}

static Status seal_chain(Chain *c, uint32_t *pb) {
    if (!c->count || tinynv_qmd_link_check(&c->tail, 0, 0, 0, NULL))
        return INVALID;
    memcpy(c->cpu + c->tail_off, c->tail.b, sizeof c->tail.b);
    uint32_t launch[DISPATCH_WORDS] = {method(1, 0x1698, 1), 0x1011,
                                       method(1, 0x2b4, 1), c->va >> 8,
                                       method(1, 0x2c0, 1), 9};
    memcpy(pb, launch, sizeof launch);
    return OK;
}

static Chain pending;
static unsigned char pending_shadow[PB_OFF] __attribute__((aligned(64)));
static unsigned char *pending_slot_cpu;
static tinynv_stream_t pending_stream;
static uint32_t pending_slot_idx;
static unsigned batch_limit = MAX_BATCH_GRIDS;
static bool resident = true;
static struct {
    uint64_t batches, grids, records, launches, resident_grids;
} stats;

static Status flush_batch(void) {
    if (!pending.count)
        return OK;
    uint32_t pb_words[DISPATCH_WORDS];
    tinynv_stream_t st = pending_stream;
    uint32_t slot_idx = pending_slot_idx;
    unsigned ngrids = pending.count;
    size_t used = pending.used;
    unsigned char *slot_cpu = pending_slot_cpu;
    if (!READY(&gpu) || seal_chain(&pending, pb_words)) {
        gpu.failed = true;
        pending.count = 0;
        pending_stream = NULL;
        return DRIVER;
    }
    if (gpu.ring.mem_kind == BUF_BAR1) {
        wc_copy(slot_cpu, pending_shadow, used);
        wc_copy(slot_cpu + PB_OFF, pb_words, sizeof(pb_words));
        nvgpu_vk_bar1_mark_dirty(gpu.ctx);
    } else {
        memcpy(slot_cpu + PB_OFF, pb_words, sizeof(pb_words));
    }
    pending.count = 0;
    pending_stream = NULL;
    if (submit_pb_chan(st, gpu.chan, pending.va + PB_OFF, DISPATCH_WORDS, slot_idx)) {
        gpu.failed = true;
        return DRIVER;
    }
    stats.batches++;
    stats.grids += ngrids;
    return OK;
}

static Status enqueue(tinynv_stream_t s, Grid *grid) {
    tinynv_stream_t st = resolve_stream(s);
    if (pending.count && (pending_stream != st || grid->bytes > PB_OFF - pending.used) &&
        flush_batch())
        return DRIVER;
    if (!pending.count) {
        Slot slot;
        if (reserve(&slot))
            return DRIVER;
        pending_slot_cpu = slot.cpu;
        pending = (Chain){.va = slot.va,
                          .cpu = (gpu.ring.mem_kind == BUF_BAR1) ? pending_shadow : slot.cpu};
        pending_stream = st;
        pending_slot_idx = slot.idx;
    }
    Status r = append_grid(&pending, grid);
    if (r)
        return r;
    return pending.count >= batch_limit ? flush_batch() : OK;
}
