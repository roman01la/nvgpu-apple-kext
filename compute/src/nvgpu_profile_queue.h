/* Included by nvgpu_vk.c after the pushbuffer helpers. Each channel already
 * has 4 KiB of private semaphore storage. Engine fences use bytes 0..31 and
 * the software GPGet counter uses 256..263. No new DMA or client mappings. */
#define PROFILE_OFFSET 512U
#define PROFILE_SLOTS 64U
#define PROFILE_SLOT_BYTES 32U
_Static_assert(PROFILE_OFFSET + PROFILE_SLOTS * PROFILE_SLOT_BYTES <= 4096,
               "queue timestamps exceed semaphore page");

typedef struct ProfileQueue {
    NVGPUProfile *capture;
    uint32_t client, channel, head, count;
    uint32_t tags[PROFILE_SLOTS];
} ProfileQueue;

void nvgpu_vk_profile_attach(NVGPUVkChannel *ch, NVGPUProfile *profile,
                             uint32_t client, uint32_t channel) {
    ProfileQueue *q = calloc(1, sizeof(*q));
    if (!q) {
        fprintf(stderr, "[profile] queue allocation failed, skipping channel\n");
        return;
    }
    q->capture = profile;
    q->client = client;
    q->channel = channel;
    pthread_mutex_lock(&ch->lock);
    ch->profile = q;
    pthread_mutex_unlock(&ch->lock);
}

static volatile uint64_t *profile_slot(NVGPUVkChannel *ch, uint32_t slot) {
    return (volatile uint64_t *)((volatile uint8_t *)ch->ch_ptr->sem_cpu +
                                 PROFILE_OFFSET + slot * PROFILE_SLOT_BYTES);
}

/* Never wait or reuse a slot before the GPU completes both timestamp writes.
 * A missing or malformed pair remains visible as an incomplete record. */
static void profile_collect(NVGPUVkChannel *ch) {
    ProfileQueue *q = ch->profile;
    while (q->count) {
        uint32_t tag = q->tags[q->head];
        volatile uint64_t *p = profile_slot(ch, q->head);
        if ((uint32_t)p[2] != tag) break;
        __sync_synchronize();
        if ((uint32_t)p[0] != tag || !p[1] || !p[3]) break;
        ProfileSubmit *r = &q->capture->submits[tag - 1];
        r->start_ns = p[1];
        r->end_ns = p[3];
        q->head = (q->head + 1) % PROFILE_SLOTS;
        --q->count;
    }
}

static ProfileSubmit *profile_reserve(NVGPUVkChannel *ch, uint32_t waits,
                                      uint32_t execs, uint32_t signals) {
    ProfileQueue *q = ch->profile;
    NVGPUProfile *cap = q->capture;
    if (q->count == PROFILE_SLOTS) {
        atomic_fetch_add_explicit(&cap->ring_full, 1, memory_order_relaxed);
        return NULL;
    }
    uint64_t index = atomic_fetch_add_explicit(&cap->submit_count, 1, memory_order_relaxed);
    if (index >= PROFILE_MAX_SUBMITS) return NULL;

    uint32_t slot = (q->head + q->count++) % PROFILE_SLOTS;
    q->tags[slot] = (uint32_t)index + 1;
    volatile uint64_t *p = profile_slot(ch, slot);
    p[0] = p[1] = p[2] = p[3] = 0;
    ProfileSubmit *record = &cap->submits[index];
    *record = (ProfileSubmit){ .host_ns = clock_gettime_nsec_np(CLOCK_MONOTONIC),
        .client = q->client, .channel = q->channel, .engines = ch->engines_mask,
        .waits = waits, .execs = execs, .signals = signals };
    return record;
}

/* Same 32-bit payload + PTIMER timestamp release as nvgpu_kernel_launch_async.
 * WFI at both ends brackets the execution entries after all explicit waits. */
static int profile_marker(NVGPURm *rm, NVGPUVkChannel *ch, bool end) {
    ProfileQueue *q = ch->profile;
    uint32_t slot = (q->head + q->count - 1) % PROFILE_SLOTS;
    uint64_t addr = ch->ch_ptr->sem_gpu_va + PROFILE_OFFSET +
                    slot * PROFILE_SLOT_BYTES + (end ? 16 : 0);
    uint32_t pb[] = { vk_pb_hdr_incr(0, HOST_SEM_ADDR_LO, 5),
                      (uint32_t)addr, (uint32_t)(addr >> 32), q->tags[slot], 0,
                      SEM_EXEC_OP_RELEASE | SEM_EXEC_RELEASE_WFI_EN | (1U << 25) };
    return nvgpu_channel_push_words(rm, ch->ch_ptr, pb, 6, false);
}
