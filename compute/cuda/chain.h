// A chain fits either a ticketed ring slot or a dedicated VRAM allocation.
// The broker appends a WFI timeline release after the one head dispatch.
#define MAX_GRAPH_GRIDS 1024u
#define MAX_GRAPH_BYTES (16u << 20)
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
    unsigned count;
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
        tinynv_qmd_t prev = c->tail;
        if (tinynv_qmd_chain(&prev, addr, 0) || prev.overlaps ||
            tinynv_qmd_link_check(&prev, 0, 0, addr, NULL) ||
            tinynv_qmd_membar(&prev, TINYNV_QMD_MEMBAR_GPU))
            return TINYNV_ERR_LAUNCH;
        memcpy(c->cpu + c->tail_off, prev.b, sizeof prev.b);
    }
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
static unsigned batch_limit = MAX_BATCH_GRIDS;
static bool resident = true;
static struct {
    uint64_t batches, grids, records, launches, resident_grids;
} stats;

static Status flush_batch(void) {
    if (!pending.count)
        return OK;
    uint32_t *pb = (void *)(pending.cpu + PB_OFF);
    if (!READY(&gpu) || seal_chain(&pending, pb) ||
        submit_pb(pending.va + PB_OFF, DISPATCH_WORDS)) {
        gpu.failed = true;
        return DRIVER;
    }
    stats.batches++;
    stats.grids += pending.count;
    pending.count = 0;
    return OK;
}

static Status enqueue(Grid *grid) {
    if (pending.count && grid->bytes > PB_OFF - pending.used && flush_batch())
        return DRIVER;
    if (!pending.count) {
        Slot slot;
        if (reserve(&slot))
            return DRIVER;
        pending = (Chain){.va = slot.va, .cpu = slot.cpu};
    }
    Status r = append_grid(&pending, grid);
    if (r)
        return r;
    return pending.count >= batch_limit ? flush_batch() : OK;
}
