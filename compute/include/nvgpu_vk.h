/*
 * nvgpu_vk.h
 *
 * Native macOS Blackwell (GB205 / RTX 5070) Vulkan Kernel-Mode Driver (KMD)
 * bridge exported by libnvgpu_compute.dylib for Mesa NVK (`nvkmd_nvgpu`).
 *
 * Provides:
 *   - Multi-engine GR0 channels (BLACKWELL_A 0xCE97 3D, BLACKWELL_COMPUTE_B 0xCEC0,
 *     FERMI_TWOD_A 0x902D, KEPLER_INLINE_TO_MEMORY_B 0xA140, BLACKWELL_DMA_COPY_B 0xCAB5)
 *     and async Copy Engine channels (COPY5 0xCAB5)
 *   - Zero-copy raw GPFIFO pushbuffer execution (addr, size_bytes, no_prefetch)
 *   - 57-bit MMU v3 arbitrary VA alloc/free/bind/unbind with Blackwell PTE kinds & sparse PTEs
 *   - Decoupled physical GDDR7 VRAM allocator + Apple-DART-safe persistent GART slab allocator
 *   - 64-bit GPU hardware timeline semaphores + MSI-X interrupt-driven host waits
 */

#ifndef NVGPU_VK_H
#define NVGPU_VK_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "nvgpu_compute.h"
#include "nvgpu_display.h"
#include "nvgpu_rm.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Engine bitmask matching Mesa NVK nvkmd_engines */
#define NVGPU_VK_ENG_COPY     (1U << 0)
#define NVGPU_VK_ENG_2D       (1U << 1)
#define NVGPU_VK_ENG_3D       (1U << 2)
#define NVGPU_VK_ENG_M2MF     (1U << 3)
#define NVGPU_VK_ENG_COMPUTE  (1U << 4)
#define NVGPU_VK_ENG_VDEC     (1U << 5)
#define NVGPU_VK_ENG_VENC     (1U << 6)
#define NVGPU_VK_ENG_OFA      (1U << 7)

/* Optional flag OR'd into engines_mask for nvgpu_vk_chan_create():
 * Channel only touches uncached-coherent GART (PCF=0x11/0x19) and/or VRAM,
 * so skip per-submit L2_SYSMEM_INVALIDATE (0x0E) and WFI+L2_FLUSH_DIRTY (0x10). */
#define NVGPU_VK_CHAN_FLAG_NO_L2_COH  (1U << 31)

/* GART L2 caching modes for nvgpu_vk_va_bind_mode():
 *   UNCACHED  (0): PCF=0x19 uncached coherent (GPFIFO, semaphores, WSI, READBACK)
 *   CACHED_RW (1): PCF=0x18 L2-cached, GPU-writable (needs 0x0E inv + WFI/0x10 flush)
 *   CACHED_RO (2): PCF=0x18 L2-cached, GPU-read-only (needs 0x0E inv only; NO WFI/0x10 flush) */
#define NVGPU_VK_GART_UNCACHED   0U
#define NVGPU_VK_GART_CACHED_RW  1U
#define NVGPU_VK_GART_CACHED_RO  2U

/* Hardware device info for populating Mesa `struct nv_device_info` */
typedef struct NVGPUVkDeviceInfo {
    uint16_t pci_vendor_id;
    uint16_t pci_device_id;
    uint16_t pci_subsys_vendor_id;
    uint16_t pci_subsys_id;
    uint8_t  pci_bus;
    uint8_t  pci_dev;
    uint8_t  pci_func;
    uint8_t  pci_revision_id;

    uint16_t chipset;        /* 0x1b5 for GB205 (RTX 5070) */
    uint8_t  sm;             /* 120 for sm_120 (Blackwell) */
    uint8_t  gpc_count;      /* 4 */
    uint16_t tpc_count;      /* 24 */
    uint16_t mp_count;       /* 48 */
    uint16_t max_warps_per_mp; /* 48 */
    uint16_t cls_copy;       /* 0xCAB5 */
    uint16_t cls_eng2d;      /* 0x902D */
    uint16_t cls_eng3d;      /* 0xCE97 */
    uint16_t cls_m2mf;       /* 0xA140 */
    uint16_t cls_compute;    /* 0xCEC0 */

    uint64_t vram_size_bytes;
    uint64_t bar1_size_bytes;
    uint64_t gart_budget_bytes;
    uint32_t num_irq_vectors;
    uint32_t irq_type;       /* 3 = MSI-X */
    bool     msix_enabled;
    char     device_name[64];
    /* Non-zero when connected to nvgpu-brokerd: isolated per-process GPU VA window */
    uint64_t       client_va_base;
    uint64_t       client_va_size;
    /* Hardware ZCULL geometry (Early-Z / Hi-Z occlusion culling) */
    bool           has_zcull_info;
    NVGPUZcullInfo zcull_info;
    /* Hardware media / optical flow class IDs */
    uint32_t       cls_vdec;       /* 0xCFB0 */
    uint32_t       cls_venc;       /* 0xCFB7 */
    uint32_t       cls_ofa;        /* 0xCFFA / 0xD1FA */
} NVGPUVkDeviceInfo;

typedef struct NVGPUVkSem {
    uint32_t           id;
    uint64_t           gpu_va;
    volatile uint64_t *cpu_ptr;
} NVGPUVkSem;

typedef struct NVGPUVkSemOp {
    uint32_t sem_id;
    uint64_t value;
} NVGPUVkSemOp;

typedef struct NVGPUVkChannel NVGPUVkChannel;

/* Probe presence of NVGPUDirect.kext PCIe NVIDIA GPU without booting GSP. */
int nvgpu_vk_probe(NVGPUVkDeviceInfo *out_info);

/* Open/boot RTX 5070 for Vulkan (or reuse an existing NVGPUContext).
 * If fw_dir == NULL, searches NVGPU_FW_DIR env var and default firmware paths. */
int  nvgpu_vk_open(const char *fw_dir, NVGPUContext **out_ctx);
void nvgpu_vk_close(NVGPUContext *ctx);
int  nvgpu_vk_close_checked(NVGPUContext *ctx);
/* Force-destroy the persistent in-process singleton context (if any), verifying
 * clean GSP RISC-V halt and releasing the exclusive hardware ownership lock. */
int  nvgpu_vk_shutdown_checked(void);

/* Query live device geometry, VRAM usage, and 64-bit GPU PTIMER timestamp (ns). */
int      nvgpu_vk_get_info(NVGPUContext *ctx, NVGPUVkDeviceInfo *out_info);
uint64_t nvgpu_vk_get_vram_used(NVGPUContext *ctx);
uint64_t nvgpu_vk_get_vram_used_active(void);
uint64_t nvgpu_vk_get_gart_used_active(void);
uint64_t nvgpu_vk_get_gart_budget_active(void);
/* Largest existing range or new slab before reclamation, in bytes. */
uint64_t nvgpu_vk_get_gart_available_active(void);
uint32_t nvgpu_vk_get_active_context_refs(void);
uint64_t nvgpu_vk_get_gpu_timestamp(NVGPUContext *ctx);

/* Physical GDDR7 VRAM allocation (not VA-mapped; bind with nvgpu_vk_va_bind). */
int  nvgpu_vk_alloc_vram(NVGPUContext *ctx, uint64_t size, uint64_t align, uint64_t *out_phys);
void nvgpu_vk_free_vram(NVGPUContext *ctx, uint64_t phys, uint64_t size);

/* Apple-DART-safe persistent GART slab allocation (CPU-coherent, directly mappable,
 * never unmapped from DART until GPU is halted/FLR'd during nvgpu_vk_close). */
int  nvgpu_vk_alloc_gart(NVGPUContext *ctx, uint64_t size, uint64_t align,
                         uint64_t *out_iova, void **out_cpu_ptr);
void nvgpu_vk_free_gart(NVGPUContext *ctx, uint64_t iova, uint64_t size);

/* Virtual Address Space management (57-bit MMU v3) */
int  nvgpu_vk_va_alloc(NVGPUContext *ctx, uint64_t size, uint64_t align,
                       uint64_t fixed_va, bool sparse, uint64_t *out_va);
void nvgpu_vk_va_free(NVGPUContext *ctx, uint64_t gpu_va, uint64_t size);
int  nvgpu_vk_va_bind(NVGPUContext *ctx, uint64_t gpu_va, uint64_t phys_or_iova,
                      uint64_t size, bool is_gart, uint8_t pte_kind, bool invalidate_tlb);
int  nvgpu_vk_va_bind_ex(NVGPUContext *ctx, uint64_t gpu_va, uint64_t phys_or_iova,
                         uint64_t size, bool is_gart, bool gart_cached,
                         uint8_t pte_kind, bool invalidate_tlb);
int  nvgpu_vk_va_bind_mode(NVGPUContext *ctx, uint64_t gpu_va, uint64_t phys_or_iova,
                           uint64_t size, bool is_gart, uint8_t gart_cache_mode,
                           uint8_t pte_kind, bool invalidate_tlb);
int  nvgpu_vk_va_unbind(NVGPUContext *ctx, uint64_t gpu_va, uint64_t size,
                        bool sparse, bool invalidate_tlb);
int  nvgpu_vk_tlb_invalidate(NVGPUContext *ctx);
/* Wait until all ring-pipelined bind/unbind/TLB ops submitted so far have been
 * applied on the hardware owner (no-op returning 0 in local direct mode). */
int  nvgpu_vk_flush_binds(NVGPUContext *ctx);

/* 64-bit GPU hardware timeline semaphores + MSI-X interrupt-driven host waits */
int      nvgpu_vk_sem_alloc(NVGPUContext *ctx, uint64_t initial_val, NVGPUVkSem *out_sem);
void     nvgpu_vk_sem_free(NVGPUContext *ctx, uint32_t sem_id);
uint64_t nvgpu_vk_sem_get(NVGPUContext *ctx, uint32_t sem_id);
void     nvgpu_vk_sem_signal_cpu(NVGPUContext *ctx, uint32_t sem_id, uint64_t value);
int      nvgpu_vk_sem_wait(NVGPUContext *ctx, const uint32_t *sem_ids,
                           const uint64_t *values, uint32_t count,
                           bool wait_any, uint64_t timeout_ns);
/* Returns total MSI-X interrupts delivered to userspace since open (for telemetry/tests). */
uint64_t nvgpu_vk_get_irq_count(NVGPUContext *ctx);

/* Vulkan GPU execution channels (GR0 3D+Compute+2D+I2M+GRCE or async COPY5) */
int  nvgpu_vk_chan_create(NVGPUContext *ctx, uint32_t engines_mask, NVGPUVkChannel **out_chan);
void nvgpu_vk_chan_destroy(NVGPUContext *ctx, NVGPUVkChannel *chan);

/* Submit hardware semaphore waits -> zero-copy raw GPFIFO pushbuffers -> semaphore signals + MSI-X */
int  nvgpu_vk_chan_submit(NVGPUContext *ctx, NVGPUVkChannel *chan,
                          const NVGPUVkSemOp *waits, uint32_t wait_count,
                          const NVGPUGpfifoEntry *execs, uint32_t exec_count,
                          const NVGPUVkSemOp *signals, uint32_t signal_count);
/* Non-blocking variant of nvgpu_vk_chan_submit: returns 0 on success,
 * EAGAIN if the channel's hardware GPFIFO lacks space right now, or -1 on error. */
int  nvgpu_vk_chan_try_submit(NVGPUContext *ctx, NVGPUVkChannel *chan,
                              const NVGPUVkSemOp *waits, uint32_t wait_count,
                              const NVGPUGpfifoEntry *execs, uint32_t exec_count,
                              const NVGPUVkSemOp *signals, uint32_t signal_count);
void nvgpu_vk_chan_dump_timeout_diag(NVGPUContext *ctx, NVGPUVkChannel *chan,
                                     uint32_t needed);

/* Synchronize all prior work on a Vulkan channel (MSI-X backed). */
int  nvgpu_vk_chan_sync(NVGPUContext *ctx, NVGPUVkChannel *chan, uint32_t timeout_ms);

/* Returns true if ctx is connected to nvgpu-brokerd (multi-process sharing mode). */
bool nvgpu_vk_is_broker_client(NVGPUContext *ctx);
/* Hardware owner (PCIe/IRQ termination check) or broker client (lock-free shared telemetry check). */
bool nvgpu_vk_device_lost(NVGPUContext *ctx);

/* Cross-process & in-process external memory FD export/import (VK_KHR_external_memory_fd). */
typedef struct NVGPUVkImportedMem {
    uint64_t export_id;
    uint64_t phys_or_iova;
    uint64_t size;
    void    *cpu_ptr;    /* Non-NULL if GART (zero-copy mmap'd shared RAM pages) */
    bool     is_gart;
} NVGPUVkImportedMem;

int  nvgpu_vk_mem_export_fd(NVGPUContext *ctx, uint64_t phys_or_iova, uint64_t size,
                            bool is_gart, int *out_fd);
int  nvgpu_vk_mem_import_fd(NVGPUContext *ctx, int fd, NVGPUVkImportedMem *out_mem);
void nvgpu_vk_mem_release_imported(NVGPUContext *ctx, const NVGPUVkImportedMem *mem);

/* Cross-process zero-copy share introspection helpers (for native arm64 Vulkan thunk). */
int  nvgpu_vk_export_gart_shm(NVGPUContext *ctx, uint64_t iova,
                              uint32_t *out_slab_id, uint64_t *out_slab_off,
                              uint64_t *out_slab_size, int *out_dup_fd);
int  nvgpu_vk_get_bar1_offset(NVGPUContext *ctx, const void *bar1_cpu_ptr,
                              uint64_t *out_bar1_off);
int  nvgpu_vk_dup_sem_pool_fd(NVGPUContext *ctx, uint64_t *out_sem_size);

/* 256 MB Write-Combining BAR1 direct VRAM mapping (DEVICE_LOCAL | HOST_VISIBLE). */
int      nvgpu_vk_alloc_bar1(NVGPUContext *ctx, uint64_t size, uint64_t align,
                             uint64_t *out_vram_pa, void **out_cpu_ptr);
int      nvgpu_vk_alloc_bar1_ex(NVGPUContext *ctx, uint64_t size, uint64_t align,
                                uint64_t *out_vram_pa, uint64_t *out_bar1_off, void **out_cpu_ptr);
void     nvgpu_vk_free_bar1(NVGPUContext *ctx, uint64_t vram_pa, uint64_t size);
uint64_t nvgpu_vk_get_bar1_used_active(void);
void     nvgpu_vk_bar1_adjust_direct(NVGPUContext *ctx, int32_t delta);
void     nvgpu_vk_bar1_mark_dirty(NVGPUContext *ctx);
void     nvgpu_vk_ring_batch_begin(NVGPUContext *ctx);
void     nvgpu_vk_ring_batch_end(NVGPUContext *ctx);
void     nvgpu_vk_set_broker_mode(NVGPUContext *ctx, bool enabled);

/* Direct CPU-to-VRAM / VRAM-to-CPU fallback helpers (via PRAMIN) for BAR1-less VRAM map if needed */
void nvgpu_vk_vram_write_pramin(NVGPUContext *ctx, uint64_t vram_pa, const void *src, uint64_t size);
void nvgpu_vk_vram_read_pramin(NVGPUContext *ctx, void *dst, uint64_t vram_pa, uint64_t size);

/* Direct NV_DISPLAY (VK_KHR_display) WSI Bridge */
int nvgpu_vk_disp_probe(NVGPUContext *ctx, NVGPUDisplayInfo *out_info);
int nvgpu_vk_disp_probe_singleton(NVGPUDisplayInfo *out_info);
int nvgpu_vk_disp_modeset(NVGPUContext *ctx, uint32_t display_id, uint32_t mode_index);
int nvgpu_vk_disp_flip(NVGPUContext *ctx, const NVGPUDisplayFlipParams *flip,
                       uint32_t wait_sem_id, uint64_t wait_sem_val,
                       uint64_t *out_flip_seq);
int nvgpu_vk_disp_wait_flip(NVGPUContext *ctx, uint32_t display_id,
                            uint64_t flip_seq, uint64_t timeout_ns);
int nvgpu_vk_disp_scanout(NVGPUContext *ctx, uint32_t display_id,
                          uint64_t vram_pa, uint32_t width, uint32_t height,
                          uint32_t stride_bytes);
int nvgpu_vk_disp_set_vrr(NVGPUContext *ctx, const NVGPUDisplayVrrConfig *cfg);
/* Send CTA-861.3 HDR10 Static Metadata InfoFrame + BT.2020 colorimetry packet. */
int nvgpu_vk_disp_set_hdr10_metadata(NVGPUContext *ctx, const NVGPUDisplayHdr10Metadata *meta);
int nvgpu_vk_disp_set_cursor(NVGPUContext *ctx, const NVGPUDisplayCursorParams *cursor);

#ifdef __cplusplus
}
#endif

#endif /* NVGPU_VK_H */
