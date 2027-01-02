/*
 * nvgpu_vk_remote.h
 *
 * Internal header for the zero-copy multi-process GPU broker client inside
 * libnvgpu_compute.dylib.
 */

#ifndef NVGPU_VK_REMOTE_H
#define NVGPU_VK_REMOTE_H

#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "nvgpu_vk.h"

#define NVGPU_VK_REMOTE_MAGIC 0x4E5642524B524354ULL /* "NVBRKRCT" */

typedef struct NVGPUVkRemoteCtx NVGPUVkRemoteCtx;

bool nvgpu_vk_is_remote_ptr(const void *ctx);
bool nvgpu_vk_remote_device_lost(NVGPUContext *ctx);

/* Only an absent or explicitly disabled broker permits direct IOKit fallback.
 * A refused lease, ABI mismatch or broken transport must never start another owner. */
#define NVGPU_REMOTE_ABSENT (-ENOENT)
int  nvgpu_vk_remote_probe(NVGPUVkDeviceInfo *out_info);
int  nvgpu_vk_remote_open(NVGPUContext **out_ctx);
void nvgpu_vk_remote_close(NVGPUContext *ctx);

int      nvgpu_vk_remote_get_info(NVGPUContext *ctx, NVGPUVkDeviceInfo *out_info);
uint64_t nvgpu_vk_remote_get_vram_used(NVGPUContext *ctx);
uint64_t nvgpu_vk_remote_get_vram_used_active(void);
uint64_t nvgpu_vk_remote_get_gart_used_active(void);
uint64_t nvgpu_vk_remote_get_gart_available_active(void);
uint64_t nvgpu_vk_remote_get_gart_budget_active(void);
uint64_t nvgpu_vk_remote_get_bar1_used_active(void);
uint64_t nvgpu_vk_remote_get_gpu_timestamp(NVGPUContext *ctx);
uint64_t nvgpu_vk_remote_get_irq_count(NVGPUContext *ctx);

int  nvgpu_vk_remote_alloc_vram(NVGPUContext *ctx, uint64_t size, uint64_t align, uint64_t *out_phys);
void nvgpu_vk_remote_free_vram(NVGPUContext *ctx, uint64_t phys, uint64_t size);
int  nvgpu_vk_remote_alloc_gart(NVGPUContext *ctx, uint64_t size, uint64_t align,
                                uint64_t *out_iova, void **out_cpu_ptr);
void nvgpu_vk_remote_free_gart(NVGPUContext *ctx, uint64_t iova, uint64_t size);

int  nvgpu_vk_remote_va_alloc(NVGPUContext *ctx, uint64_t size, uint64_t align,
                              uint64_t fixed_va, bool sparse, uint64_t *out_va);
void nvgpu_vk_remote_va_free(NVGPUContext *ctx, uint64_t gpu_va, uint64_t size);
int  nvgpu_vk_remote_va_bind(NVGPUContext *ctx, uint64_t gpu_va, uint64_t phys_or_iova,
                             uint64_t size, bool is_gart, uint8_t pte_kind, bool invalidate_tlb);
int  nvgpu_vk_remote_va_bind_ex(NVGPUContext *ctx, uint64_t gpu_va, uint64_t phys_or_iova,
                                uint64_t size, bool is_gart, bool gart_cached,
                                uint8_t pte_kind, bool invalidate_tlb);
int  nvgpu_vk_remote_va_bind_mode(NVGPUContext *ctx, uint64_t gpu_va, uint64_t phys_or_iova,
                                  uint64_t size, bool is_gart, uint8_t gart_cache_mode,
                                  uint8_t pte_kind, bool invalidate_tlb);
int  nvgpu_vk_remote_va_unbind(NVGPUContext *ctx, uint64_t gpu_va, uint64_t size,
                               bool sparse, bool invalidate_tlb);
int  nvgpu_vk_remote_tlb_invalidate(NVGPUContext *ctx);
int  nvgpu_vk_remote_flush_binds(NVGPUContext *ctx);

int      nvgpu_vk_remote_sem_alloc(NVGPUContext *ctx, uint64_t initial_val, NVGPUVkSem *out_sem);
void     nvgpu_vk_remote_sem_free(NVGPUContext *ctx, uint32_t sem_id);
uint64_t nvgpu_vk_remote_sem_get(NVGPUContext *ctx, uint32_t sem_id);
void     nvgpu_vk_remote_sem_signal_cpu(NVGPUContext *ctx, uint32_t sem_id, uint64_t value);
int      nvgpu_vk_remote_sem_wait(NVGPUContext *ctx, const uint32_t *sem_ids,
                                  const uint64_t *values, uint32_t count,
                                  bool wait_any, uint64_t timeout_ns);

int  nvgpu_vk_remote_chan_create(NVGPUContext *ctx, uint32_t engines_mask, NVGPUVkChannel **out_chan);
void nvgpu_vk_remote_chan_destroy(NVGPUContext *ctx, NVGPUVkChannel *chan);
int  nvgpu_vk_remote_chan_submit(NVGPUContext *ctx, NVGPUVkChannel *chan,
                                 const NVGPUVkSemOp *waits, uint32_t wait_count,
                                 const NVGPUGpfifoEntry *execs, uint32_t exec_count,
                                 const NVGPUVkSemOp *signals, uint32_t signal_count);
int  nvgpu_vk_remote_chan_sync(NVGPUContext *ctx, NVGPUVkChannel *chan, uint32_t timeout_ms);

int  nvgpu_vk_remote_mem_export_fd(NVGPUContext *ctx, uint64_t phys_or_iova, uint64_t size,
                                   bool is_gart, int *out_fd);
int  nvgpu_vk_remote_mem_import_fd(NVGPUContext *ctx, int fd, NVGPUVkImportedMem *out_mem);
void nvgpu_vk_remote_mem_release_imported(NVGPUContext *ctx, const NVGPUVkImportedMem *mem);

int  nvgpu_vk_remote_export_gart_shm(NVGPUContext *ctx, uint64_t iova,
                                     uint32_t *out_slab_id, uint64_t *out_slab_off,
                                     uint64_t *out_slab_size, int *out_dup_fd);
int  nvgpu_vk_remote_get_bar1_offset(NVGPUContext *ctx, const void *bar1_cpu_ptr,
                                     uint64_t *out_bar1_off);
int  nvgpu_vk_remote_dup_sem_pool_fd(NVGPUContext *ctx, uint64_t *out_sem_size);

int  nvgpu_vk_remote_alloc_bar1(NVGPUContext *ctx, uint64_t size, uint64_t align,
                                uint64_t *out_vram_pa, void **out_cpu_ptr);
void nvgpu_vk_remote_free_bar1(NVGPUContext *ctx, uint64_t vram_pa, uint64_t size);
void nvgpu_vk_remote_bar1_adjust_direct(NVGPUContext *ctx, int32_t delta);
void nvgpu_vk_remote_bar1_mark_dirty(NVGPUContext *ctx);
void nvgpu_vk_remote_ring_batch_begin(NVGPUContext *ctx);
void nvgpu_vk_remote_ring_batch_end(NVGPUContext *ctx);

int  nvgpu_vk_remote_disp_probe(NVGPUContext *ctx, NVGPUDisplayInfo *out_info);
int  nvgpu_vk_remote_disp_modeset(NVGPUContext *ctx, uint32_t display_id, uint32_t mode_index);
int  nvgpu_vk_remote_disp_flip(NVGPUContext *ctx, const NVGPUDisplayFlipParams *flip,
                               uint32_t wait_sem_id, uint64_t wait_sem_val,
                               uint64_t *out_flip_seq);
int  nvgpu_vk_remote_disp_wait_flip(NVGPUContext *ctx, uint32_t display_id,
                                    uint64_t flip_seq, uint64_t timeout_ns);
int  nvgpu_vk_remote_disp_scanout(NVGPUContext *ctx, uint32_t display_id,
                                  uint64_t vram_pa, uint32_t width, uint32_t height,
                                  uint32_t stride_bytes);
int  nvgpu_vk_remote_disp_set_vrr(NVGPUContext *ctx, const NVGPUDisplayVrrConfig *cfg);
int  nvgpu_vk_remote_disp_set_hdr10_metadata(NVGPUContext *ctx, const NVGPUDisplayHdr10Metadata *meta);
int  nvgpu_vk_remote_disp_set_cursor(NVGPUContext *ctx, const NVGPUDisplayCursorParams *cursor);

#endif /* NVGPU_VK_REMOTE_H */
