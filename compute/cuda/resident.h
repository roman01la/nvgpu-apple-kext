// The recording owns argument bytes until upload. The executable retains the
// code modules until its final GPU ticket retires, even after an update.
typedef struct {
    Grid grid;
    tinynv_module_t module;
} RecordedGrid;

struct tinynv_graph {
    Buffer image;
    uint32_t last_sem_id;
    uint64_t last_seq;
    unsigned count, cap, nchains;
    size_t bytes, pb_off;
    RecordedGrid *nodes;
    tinynv_stream_t stream;
    pthread_t owner;
    Status rejected;
    tinynv_graph_t next;
};
static tinynv_graph_t recording, graphs;

static bool capturing(tinynv_stream_t s) {
    return recording && recording->stream == resolve_stream(s) &&
           pthread_equal(recording->owner, pthread_self());
}

static void destroy_graph(tinynv_graph_t g) {
    if (g->last_seq)
        wait_sem(g->last_sem_id, g->last_seq);
    release(&g->image);
    for (unsigned i = 0; i < g->count; i++) {
        free((void *)g->nodes[i].grid.params);
        g->nodes[i].module->graph_refs--;
    }
    free(g->nodes);
    free(g);
}

static Status record_grid(Grid *grid, tinynv_module_t m) {
    tinynv_graph_t g = recording;
    // Refusal is reported at end so cudart can replay the whole recording
    // once. Never submit a prefix of an unsealed recording.
    if (g->rejected)
        return OK;
    if (g->count == MAX_GRAPH_GRIDS || grid->bytes > MAX_GRAPH_BYTES - g->bytes) {
        g->rejected = UNSUPPORTED;
        return OK;
    }
    if (g->count == g->cap) {
        unsigned cap = g->cap ? g->cap * 2 : 16;
        RecordedGrid *more = realloc(g->nodes, cap * sizeof(*more));
        if (!more) {
            g->rejected = OOM;
            return OK;
        }
        g->nodes = more;
        g->cap = cap;
    }
    void *params = NULL;
    if (grid->n) {
        params = malloc(grid->n);
        if (!params) {
            g->rejected = OOM;
            return OK;
        }
        memcpy(params, grid->params, grid->n);
    }
    grid->params = params;
    g->nodes[g->count++] = (RecordedGrid){*grid, m};
    m->graph_refs++;
    g->bytes += grid->bytes;
    return OK;
}

Status tinynv_graph_begin(tinynv_stream_t s) {
    LOCK;
    if (!resident || recording)
        return UNSUPPORTED;
    if (!READY(&gpu) || flush_batch())
        return DRIVER;
    recording = calloc(1, sizeof(*recording));
    if (!recording)
        return OOM;
    recording->stream = resolve_stream(s);
    recording->owner = pthread_self();
    return OK;
}

static Status replay(tinynv_stream_t s, tinynv_graph_t g) {
    tinynv_stream_t st = resolve_stream(s);
    if (!READY(&gpu) || !st || flush_batch())
        return DRIVER;
    bool batched = g->nchains > 1;
    if (batched)
        nvgpu_vk_ring_batch_begin(gpu.ctx);
    for (unsigned c = 0; c < g->nchains; c++) {
        uint64_t addr = g->image.va + g->pb_off + (uint64_t)c * DISPATCH_WORDS * sizeof(uint32_t);
        if (submit_pb_chan(st, gpu.chan, addr, DISPATCH_WORDS, UINT32_MAX)) {
            if (batched)
                nvgpu_vk_ring_batch_end(gpu.ctx);
            return DRIVER;
        }
        g->last_sem_id = st->timeline.id;
        g->last_seq = st->seq;
        unsigned rem = g->count - c * MAX_CHAIN_GRIDS;
        stats.launches++;
        stats.resident_grids += rem > MAX_CHAIN_GRIDS ? MAX_CHAIN_GRIDS : rem;
    }
    if (batched)
        nvgpu_vk_ring_batch_end(gpu.ctx);
    return OK;
}

static Status upload_graph(tinynv_graph_t g) {
    if (g->rejected || !g->count) {
        tinynv_fail("resident graph refused after %u grids", g->count);
        return g->rejected ? g->rejected : UNSUPPORTED;
    }
    unsigned nchains = (g->count + MAX_CHAIN_GRIDS - 1u) / MAX_CHAIN_GRIDS;
    if (nchains > MAX_GRAPH_SEGS)
        return UNSUPPORTED;
    g->nchains = nchains;
    g->pb_off = (g->bytes + 15u) & ~15u;
    size_t bytes = g->pb_off + (size_t)nchains * DISPATCH_WORDS * sizeof(uint32_t);

    /* Prefer ReBAR BAR1 direct WC VRAM so QMD/CB0 upload needs zero staging DMA
     * and replays incur zero USB4 reads; fall back cleanly to VRAM + CE copy. */
    Status r = allocate_bar1(&g->image, bytes);
    if (r)
        r = allocate(&g->image, bytes, BUF_VRAM);
    if (r)
        return r;

    unsigned char *buf = calloc(1, bytes);
    if (!buf)
        return OOM;

    Chain chain = {.va = g->image.va, .cpu = buf};
    uint32_t *pb = (uint32_t *)(buf + g->pb_off);
    for (unsigned i = 0; i < g->count && !r; i++) {
        if (i > 0 && (i % MAX_CHAIN_GRIDS) == 0) {
            r = seal_chain(&chain, pb);
            if (r)
                break;
            pb += DISPATCH_WORDS;
            chain.va += chain.used;
            chain.cpu += chain.used;
            chain.used = 0;
            chain.tail_off = 0;
            chain.count = 0;
            chain.prev_shmem = 0;
        }
        Grid *grid = &g->nodes[i].grid;
        grid->prog.slm_per_thread = gpu.stack;
        r = append_grid(&chain, grid);
        free((void *)grid->params);
        grid->params = NULL;
    }
    if (!r)
        r = seal_chain(&chain, pb);
    if (!r) {
        if (g->image.mem_kind == BUF_BAR1) {
            wc_copy(g->image.cpu, buf, bytes);
            atomic_thread_fence(memory_order_seq_cst);
            nvgpu_vk_bar1_mark_dirty(gpu.ctx);
        } else {
            r = transfer(g->stream, g->image.va, buf, bytes, true, false, 0);
        }
    }
    free(buf);
    return r;
}

Status tinynv_graph_end(tinynv_stream_t s, tinynv_graph_t *out) {
    LOCK;
    if (out)
        *out = NULL;
    if (!capturing(s))
        return INVALID;
    tinynv_graph_t g = recording;
    recording = NULL;
    // A failed node cancels capture. No dispatch or partial replay.
    if (!out) {
        destroy_graph(g);
        return OK;
    }
    Status r = READY(&gpu) ? upload_graph(g) : DRIVER;
    if (!r)
        r = replay(s, g);
    if (r) {
        destroy_graph(g);
        return gpu.failed ? DRIVER : r;
    }
    g->next = graphs;
    graphs = g;
    stats.records++;
    *out = g;
    return OK;
}

Status tinynv_graph_launch(tinynv_stream_t s, tinynv_graph_t g) {
    LOCK;
    for (tinynv_graph_t p = graphs; p; p = p->next)
        if (p == g)
            return replay(s, g);
    return INVALID;
}

void tinynv_graph_free(tinynv_stream_t s, tinynv_graph_t g) {
    (void)s;
    LOCK;
    for (tinynv_graph_t *p = &graphs; *p; p = &(*p)->next)
        if (*p == g) {
            *p = g->next;
            destroy_graph(g);
            return;
        }
}
