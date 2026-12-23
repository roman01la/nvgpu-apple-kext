/*
 * nvgpu_client.h
 *
 * Userspace C SDK for NVGPUDirect.kext.
 */

#ifndef NVGPU_CLIENT_H
#define NVGPU_CLIENT_H

#include <IOKit/IOKitLib.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../include/nvgpu_shared.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct NVGPUClient {
    io_service_t service;
    io_connect_t conn;
    NVGPUDeviceInfo info;
    void *bar_ptrs[NVGPU_MAX_BARS];
    size_t bar_sizes[NVGPU_MAX_BARS];
    NVGPUSharedIRQPage *irq_page;
    size_t irq_page_size;
    IONotificationPortRef notify_port;
} NVGPUClient;

typedef struct NVGPUDMABuffer {
    NVGPUDMABufferInfo info;
    void *mapped_ptr;        /* Valid if allocated via AllocDMA and mapped, or user ptr for PinUserDMA */
    size_t mapped_size;
    bool is_kernel_mapped;
    NVGPUDMASegment *segments;
} NVGPUDMABuffer;

/* Connection lifecycle */
int nvgpu_open(NVGPUClient *client, uint32_t device_index);
void nvgpu_close(NVGPUClient *client);
int nvgpu_refresh_info(NVGPUClient *client);

/* PCIe Configuration Space (0x000..0xFFF) */
int nvgpu_cfg_read(NVGPUClient *client, uint32_t offset, uint32_t width, uint32_t *out_val);
int nvgpu_cfg_write(NVGPUClient *client, uint32_t offset, uint32_t width, uint32_t val);

/* BAR mapping & MMIO */
int nvgpu_map_bar(NVGPUClient *client, uint32_t bar_idx, bool write_combine, void **out_ptr, size_t *out_size);
void nvgpu_unmap_bar(NVGPUClient *client, uint32_t bar_idx);
int nvgpu_mmio_read(NVGPUClient *client, uint32_t bar_idx, uint64_t offset, uint32_t width, uint64_t *out_val);
int nvgpu_mmio_write(NVGPUClient *client, uint32_t bar_idx, uint64_t offset, uint32_t width, uint64_t val);

/* Kernel-space DMA (bypasses DriverKit ~1.5 GB cap) */
int nvgpu_dma_alloc(NVGPUClient *client, uint64_t size, uint64_t flags, bool map_to_user, NVGPUDMABuffer *out_buf);
int nvgpu_dma_pin_user(NVGPUClient *client, void *user_ptr, uint64_t size, uint64_t flags, NVGPUDMABuffer *out_buf);
int nvgpu_dma_sync(NVGPUClient *client, uint32_t handle, uint64_t offset, uint64_t length, uint32_t sync_dir);
int nvgpu_dma_free(NVGPUClient *client, NVGPUDMABuffer *buf);
int nvgpu_dma_free_handle(NVGPUClient *client, uint32_t handle);

/* Low-latency MSI/MSI-X Interrupts */
int nvgpu_map_irq_page(NVGPUClient *client, NVGPUSharedIRQPage **out_page);
int nvgpu_configure_irq(NVGPUClient *client, const NVGPUIRQConfig *cfg);
typedef void (*nvgpu_irq_callback_t)(uint32_t vector, uint64_t count, uint64_t ts_ticks, void *ctx);
int nvgpu_register_irq_async(NVGPUClient *client, uint32_t vector_mask, nvgpu_irq_callback_t cb, void *ctx);

/* PCIe reset, bus control & MPS/MRRS tuning */
int nvgpu_reset(NVGPUClient *client, uint32_t reset_type);
int nvgpu_set_bus_control(NVGPUClient *client, bool mem_en, bool bus_master_en);
int nvgpu_get_pcie_path(NVGPUClient *client, NVGPUPCIePathInfo *out_path);
int nvgpu_tune_pcie(NVGPUClient *client, uint32_t req_mps_bytes, uint32_t req_mrrs_bytes, NVGPUPCIePathInfo *out_path);
int nvgpu_resize_bar1(NVGPUClient *client, uint64_t target_size_mb);

#ifdef __cplusplus
}
#endif

#endif /* NVGPU_CLIENT_H */
