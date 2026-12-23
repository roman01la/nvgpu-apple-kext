/*
 * nvgpu_internal.h
 *
 * Internal cross-TU hooks shared between nvgpu_compute.c and nvgpu_vk.c.
 */

#ifndef NVGPU_INTERNAL_H
#define NVGPU_INTERNAL_H

#include "nvgpu_compute.h"
#include "nvgpu_gsp.h"
#include "nvgpu_rm.h"
#include "nvgpu_vk.h"

/* The broker must propagate a reset fallback to the launcher. */
int nvgpu_ctx_destroy_checked(NVGPUContext *ctx);
int nvgpu_vk_close_checked(NVGPUContext *ctx);
void nvgpu_try_auto_rebar(NVGPUClient *c);

/* Opaque Vulkan KMD runtime state attached to NVGPUContext */
typedef struct NVGPUVkState NVGPUVkState;

/* Accessors exposed by nvgpu_compute.c to nvgpu_vk.c */
NVGPUClient      *nvgpu_ctx_get_client(NVGPUContext *ctx);
NVGPUGsp         *nvgpu_ctx_get_gsp(NVGPUContext *ctx);
NVGPURm          *nvgpu_ctx_get_rm(NVGPUContext *ctx);
const NVGPUChannel *nvgpu_ctx_get_gr_chan(const NVGPUContext *ctx);
const NVGPUDeviceProps *nvgpu_ctx_get_props_ptr(const NVGPUContext *ctx);
uint64_t          nvgpu_ctx_read_ptimer_ns(NVGPUContext *ctx);
int               nvgpu_ctx_promote_gr_channel(NVGPURm *rm, NVGPUChannel *ch, NVGPUContext *ctx);
int               nvgpu_ctx_create_nvdec_channel(NVGPUContext *ctx, NVGPUChannel *out_ch, uint32_t *out_cls_eng_id);
int               nvgpu_ctx_create_nvenc_channel(NVGPUContext *ctx, NVGPUChannel *out_ch, uint32_t *out_cls_eng_id);
int               nvgpu_ctx_create_ofa_channel(NVGPUContext *ctx, NVGPUChannel *out_ch, uint32_t *out_cls_eng_id);
NVGPUVkState    **nvgpu_ctx_vk_state_slot(NVGPUContext *ctx);

/* Broker-server internal helpers exported by nvgpu_vk.c to nvgpu_brokerd.c */
int nvgpu_vk_broker_get_sem_pool(NVGPUContext *ctx, int *out_fd, uint64_t *out_size, uint64_t *out_gpu_va);
int nvgpu_vk_broker_get_gart_slab(NVGPUContext *ctx, uint64_t iova, uint64_t size,
                                  uint32_t *out_slab_id, uint64_t *out_slab_off,
                                  uint64_t *out_slab_size, int *out_shm_fd);
uint32_t nvgpu_vk_broker_get_gart_slab_gen(NVGPUContext *ctx, uint32_t slab_id);
int nvgpu_vk_broker_export_mem(NVGPUContext *ctx, uint64_t phys_or_iova, uint64_t size,
                               bool is_gart, uint64_t *out_export_id,
                               uint32_t *out_slab_id, uint64_t *out_slab_off, uint64_t *out_slab_size);
int nvgpu_vk_broker_import_mem(NVGPUContext *ctx, int token_fd, uint64_t export_id,
                               uint64_t *out_phys_or_iova, uint64_t *out_size, bool *out_is_gart,
                               uint32_t *out_slab_id, uint64_t *out_slab_off,
                               uint64_t *out_slab_size, int *out_shm_fd);
int nvgpu_vk_broker_va_alloc(NVGPUContext *ctx, uint64_t size, uint64_t align,
                              uint64_t fixed_va, bool sparse, uint64_t *out_va);
void nvgpu_vk_broker_reap_exports(NVGPUContext *ctx);
void nvgpu_vk_broker_release_export(NVGPUContext *ctx, uint64_t export_id);
void nvgpu_vk_diag_log_line(NVGPUContext *ctx);

/* Teardown hooks called by nvgpu_ctx_destroy() in strict DART-safe 3-phase order */
void nvgpu_vk_teardown_phase1_rm(NVGPUContext *ctx, bool channels_clean);
void nvgpu_vk_teardown_phase2_pre_flr(NVGPUContext *ctx);
void nvgpu_vk_teardown_phase3_dma(NVGPUContext *ctx);
int nvgpu_vk_sync_all_channels(NVGPUContext *ctx, uint32_t timeout_ms);

#endif /* NVGPU_INTERNAL_H */
