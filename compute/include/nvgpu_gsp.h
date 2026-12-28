/*
 * nvgpu_gsp.h
 *
 * Standalone macOS userspace Blackwell (GB20x / RTX 50-series) GSP-RM booter
 * and lock-free RPC/GMCAPI client built directly on libnvgpudirect.dylib.
 *
 * Targets NVIDIA open-gpu-kernel-modules 620.85.02 firmware ABI.
 */

#ifndef NVGPU_GSP_H
#define NVGPU_GSP_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "../../userspace/nvgpu_client.h"

#ifdef __cplusplus
extern "C" {
#endif

#define NVGPU_MAX_FB_REGIONS 16

typedef struct NVGPUFbRegion {
    uint64_t base;
    uint64_t limit;
    uint64_t reserved;
    uint32_t performance;
    uint32_t flags;
    uint32_t tag;
} NVGPUFbRegion;

typedef struct NVGPUGspStaticInfo {
    char     gpu_name[128];
    char     gpu_short_name[64];
    char     chip_sku[16];
    uint64_t fb_length;
    uint64_t bar1_pde_base;
    uint64_t bar2_pde_base;
    uint64_t non_wpr_heap_offset;
    uint64_t frts_offset;
    uint32_t num_fb_regions;
    NVGPUFbRegion fb_regions[NVGPU_MAX_FB_REGIONS];
    uint32_t internal_client_handle;
    uint32_t internal_device_handle;
    uint32_t internal_subdevice_handle;
    uint32_t num_engines;
    uint32_t vbios_revision;
    uint32_t vbios_oem_revision;
    uint32_t sku_board_id;
} NVGPUGspStaticInfo;

typedef struct NVGPUGsp {
    NVGPUClient *client;
    volatile uint8_t *bar0;
    size_t bar0_size;

    bool booted;
    bool force_flr;
    uint64_t gmc_seq;
    uint32_t rpc_seq;

    /* Pinned DART DMA allocations for GSP lifecycle */
    NVGPUDMABuffer dma_fmc_image;
    NVGPUDMABuffer dma_boot_image;
    NVGPUDMABuffer dma_signature;
    NVGPUDMABuffer dma_fw_radix3;
    NVGPUDMABuffer dma_ucodes_radix3;
    NVGPUDMABuffer dma_frts_sysmem;
    NVGPUDMABuffer dma_wpr_meta;
    NVGPUDMABuffer dma_fmc_boot_params;
    NVGPUDMABuffer dma_libos_args;
    NVGPUDMABuffer dma_gsp_args;
    NVGPUDMABuffer dma_msgq;
    NVGPUDMABuffer dma_crashcat;
    NVGPUDMABuffer dma_notify_op;
    NVGPUDMABuffer dma_rm_state_mon;
    NVGPUDMABuffer dma_sysmem_flush;
    NVGPUDMABuffer dma_logs[8]; /* LOGINIT, LOGINTR, LOGRM, LOGMNOC, LOGDBG, LOGROOT, LOGRMON, LOGKRNL */
    uint32_t       num_dma_logs;

    /* MSGQ v2.0 CPU-side ring tracking */
    uint8_t *tx_entries;
    uint32_t tx_msg_size;
    uint32_t tx_msg_count;
    uint32_t tx_write_ptr;

    const uint8_t *rx_entries;
    uint32_t rx_msg_size;
    uint32_t rx_msg_count;
    uint32_t rx_read_ptr;
    bool     rx_linked;

    /* Decoded static hardware info from GMCAPI_CMD_GSP_INIT */
    NVGPUGspStaticInfo static_info;
} NVGPUGsp;

/*
 * Cold-boot Blackwell GB205/GB202 GSP-RM via FSP Chain-of-Trust (COT)
 * and complete GMCAPI_CMD_GSP_INIT handshake.
 *
 * fw_dir: directory containing:
 *   - gb202_fmc_image.bin, gb202_fmc_hash.bin, gb202_fmc_sig.bin, gb202_fmc_pkey.bin
 *   - gb202_boot_image.bin, gb202_boot_desc.bin
 *   - gsp_ga10x.bin
 *   - ucodes_ga10x.bin
 */
int nvgpu_gsp_boot(NVGPUGsp *gsp, NVGPUClient *client, const char *fw_dir);

/*
 * Send a synchronous GMCAPI command (NVDM_TYPE_GMCAPI = 0x26) to GSP-RM.
 * Returns 0 on transport success (check *out_nv_status for NV_OK == 0).
 */
int nvgpu_gsp_gmcapi(NVGPUGsp *gsp,
                     uint32_t command,
                     const void *in_buf, uint32_t in_size,
                     void *out_buf, uint32_t max_out_size,
                     uint32_t *out_size, uint32_t *out_nv_status,
                     uint32_t timeout_ms);

/*
 * Send a synchronous RM vGPU-style RPC (NVDM_TYPE_RM_RPC = 0x25) to GSP-RM.
 * Handles multi-element messages and CONTINUATION_RECORD automatically.
 */
int nvgpu_gsp_rm_rpc(NVGPUGsp *gsp,
                     uint32_t function,
                     const void *in_payload, uint32_t in_len,
                     void *out_payload, uint32_t max_out_len,
                     uint32_t *out_len, uint32_t *out_rpc_result,
                     uint32_t timeout_ms);

/*
 * Cleanly suspend/unload GSP-RM (GMCAPI_CMD_GSP_SUSPEND), wait for RISC-V halt,
 * and release all pinned DART DMA buffers.
 */
int nvgpu_gsp_shutdown(NVGPUGsp *gsp);

/* Drain and log any pending asynchronous GSP-RM events */
void nvgpu_gsp_drain_events(NVGPUGsp *gsp);

/* Dump GSP-RM status queue pointers and save LOGINTR/LOGRM buffers on fault */
void nvgpu_gsp_dump_logs(NVGPUGsp *gsp, const char *tag);

/* Print human-readable summary of decoded static info */
void nvgpu_gsp_print_info(const NVGPUGsp *gsp);

#ifdef __cplusplus
}
#endif

#endif /* NVGPU_GSP_H */
