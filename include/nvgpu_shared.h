/*
 * nvgpu_shared.h
 *
 * Shared kernel <-> userspace ABI for NVGPUDirect.kext
 * Targets NVIDIA PCIe GPUs (e.g. RTX 5070 Blackwell 0x10de:0x2f04)
 * connected over USB4/Thunderbolt to Apple Silicon Macs.
 */

#ifndef NVGPU_SHARED_H
#define NVGPU_SHARED_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NVGPU_DRIVER_CLASS_NAME     "NVGPUDriver"
#define NVGPU_HDA_DRIVER_CLASS_NAME "NVGPUHDADriver"
#define NVGPU_ABI_VERSION           2

/* NVIDIA PCIe Function .1 High Definition Audio (HDA) user-client ABI */
#define NVGPU_HDA_RAM_BYTES         0x00012000ULL /* 64 KiB PCM ring + 8 KiB BDL/CORB/RIRB */
#define NVGPU_HDA_MEM_REGS          0U            /* BAR0 HDA MMIO registers (uncached) */
#define NVGPU_HDA_MEM_DMA           1U            /* DART-mapped contiguous DMA ring */

enum NVGPUHDAMethodSelector {
    kNVGPUHDAMethodAcquire = 0, /* structOut: NVGPUHDAInfo (enables BusMaster) */
    kNVGPUHDAMethodRelease = 1, /* stops stream & clears BusMaster */
    kNVGPUHDAMethodGetInfo = 2, /* structOut: NVGPUHDAInfo (read-only probe) */
    kNVGPUHDAMethodCount   = 3
};

typedef struct NVGPUHDAInfo {
    uint64_t dma_bus_addr; /* DART IOVA programmed into CORB/RIRB/BDL */
    uint64_t dma_bytes;    /* NVGPU_HDA_RAM_BYTES */
    uint64_t reg_bytes;    /* BAR0 size (typically 16 KiB) */
    uint32_t vendor_id;    /* 0x10de */
    uint32_t device_id;    /* e.g. 0x2f80 on GB205 */
    uint32_t pci_bus;
    uint32_t pci_device;
    uint32_t pci_function;
    uint32_t is_acquired;
} NVGPUHDAInfo;

/* Desktop & Workstation Blackwell (GB20x) PCIe device IDs sharing the GB202 GSP firmware family */
#define NVGPU_IOPCI_PRIMARY_MATCH_GB20X \
    "0x2b8510de 0x2b8710de 0x2bb110de 0x2bb410de 0x2bb310de " \
    "0x2c0210de 0x2c0510de 0x2c3110de 0x2c3410de " \
    "0x2f0410de " \
    "0x2d0410de 0x2d0510de 0x2d3010de " \
    "0x2d8310de"

static inline int nvgpu_is_blackwell_gb20x_device(uint32_t device_id) {
    switch (device_id) {
        case 0x2b85U: /* GeForce RTX 5090 (GB202) */
        case 0x2b87U: /* GeForce RTX 5090 D (GB202) */
        case 0x2bb1U: /* RTX PRO 6000 Blackwell (GB202) */
        case 0x2bb4U: /* RTX PRO 6000 Blackwell Max-Q (GB202) */
        case 0x2bb3U: /* RTX PRO 5000 Blackwell (GB202) */
        case 0x2c02U: /* GeForce RTX 5080 (GB203) */
        case 0x2c05U: /* GeForce RTX 5070 Ti (GB203) */
        case 0x2c31U: /* RTX PRO 4500 Blackwell (GB203) */
        case 0x2c34U: /* RTX PRO 4000 Blackwell (GB203) */
        case 0x2f04U: /* GeForce RTX 5070 (GB205) */
        case 0x2d04U: /* GeForce RTX 5060 Ti (GB206) */
        case 0x2d05U: /* GeForce RTX 5060 (GB206) */
        case 0x2d30U: /* RTX PRO 2000 Blackwell (GB206) */
        case 0x2d83U: /* GeForce RTX 5050 (GB207) */
            return 1;
        default:
            return 0;
    }
}

static inline uint16_t nvgpu_blackwell_chipset_for_device(uint32_t device_id) {
    switch (device_id) {
        case 0x2b85U:
        case 0x2b87U:
        case 0x2bb1U:
        case 0x2bb4U:
        case 0x2bb3U:
            return 0x01b2U; /* GB202 */
        case 0x2c02U:
        case 0x2c05U:
        case 0x2c31U:
        case 0x2c34U:
            return 0x01b3U; /* GB203 */
        case 0x2f04U:
            return 0x01b5U; /* GB205 */
        case 0x2d04U:
        case 0x2d05U:
        case 0x2d30U:
            return 0x01b6U; /* GB206 */
        case 0x2d83U:
            return 0x01b7U; /* GB207 */
        default:
            return 0x01b5U;
    }
}

static inline const char *nvgpu_blackwell_device_name(uint32_t device_id) {
    switch (device_id) {
        case 0x2b85U: return "NVIDIA GeForce RTX 5090 (GB202)";
        case 0x2b87U: return "NVIDIA GeForce RTX 5090 D (GB202)";
        case 0x2bb1U: return "NVIDIA RTX PRO 6000 Blackwell (GB202)";
        case 0x2bb4U: return "NVIDIA RTX PRO 6000 Blackwell Max-Q (GB202)";
        case 0x2bb3U: return "NVIDIA RTX PRO 5000 Blackwell (GB202)";
        case 0x2c02U: return "NVIDIA GeForce RTX 5080 (GB203)";
        case 0x2c05U: return "NVIDIA GeForce RTX 5070 Ti (GB203)";
        case 0x2c31U: return "NVIDIA RTX PRO 4500 Blackwell (GB203)";
        case 0x2c34U: return "NVIDIA RTX PRO 4000 Blackwell (GB203)";
        case 0x2f04U: return "NVIDIA GeForce RTX 5070 (GB205)";
        case 0x2d04U: return "NVIDIA GeForce RTX 5060 Ti (GB206)";
        case 0x2d05U: return "NVIDIA GeForce RTX 5060 (GB206)";
        case 0x2d30U: return "NVIDIA RTX PRO 2000 Blackwell (GB206)";
        case 0x2d83U: return "NVIDIA GeForce RTX 5050 (GB207)";
        default:      return "NVIDIA Blackwell (GB20x)";
    }
}
#define NVGPU_MAX_BARS          8
#define NVGPU_MAX_IRQ_VECTORS   32
#define NVGPU_IRQ_RING_SIZE     256
#define NVGPU_MAX_DMA_BUFFERS   512
#define NVGPU_MAX_PCIE_HOPS     8
#define NVGPU_IRQ_PAGE_MAGIC    0x4E56495251504731ULL /* "NVIRQPG1" */

/* External method selectors */
enum NVGPUMethodSelector {
    kNVGPUMethodGetDeviceInfo   = 0,  /* structOut: NVGPUDeviceInfo */
    kNVGPUMethodConfigRead      = 1,  /* scalarIn: [offset, width(1/2/4)] -> scalarOut: [value] */
    kNVGPUMethodConfigWrite     = 2,  /* scalarIn: [offset, width(1/2/4), value] */
    kNVGPUMethodMMIORead        = 3,  /* scalarIn: [bar_idx, offset, width(4/8)] -> scalarOut: [value] */
    kNVGPUMethodMMIOWrite       = 4,  /* scalarIn: [bar_idx, offset, width(4/8), value] */
    kNVGPUMethodAllocDMA        = 5,  /* scalarIn: [size, flags] -> structOut: NVGPUDMABufferInfo */
    kNVGPUMethodPinUserDMA      = 6,  /* scalarIn: [user_va, size, flags] -> structOut: NVGPUDMABufferInfo */
    kNVGPUMethodFreeDMA         = 7,  /* scalarIn: [handle] */
    kNVGPUMethodGetDMASegments  = 8,  /* scalarIn: [handle, start_index] -> structOut: NVGPUDMASegment[] */
    kNVGPUMethodSyncDMA         = 9,  /* scalarIn: [handle, offset, length, sync_dir] */
    kNVGPUMethodConfigureIRQ    = 10, /* structIn: NVGPUIRQConfig */
    kNVGPUMethodRegisterIRQPort = 11, /* async! scalarIn: [vector_mask] */
    kNVGPUMethodResetDevice     = 12, /* scalarIn: [reset_type] */
    kNVGPUMethodSetBusControl   = 13, /* scalarIn: [mem_en, bus_master_en] */
    kNVGPUMethodGetPCIePath     = 14, /* structOut: NVGPUPCIePathInfo */
    kNVGPUMethodTunePCIe        = 15, /* scalarIn: [req_mps_bytes(0=keep), req_mrrs_bytes(0=keep)] -> structOut: NVGPUPCIePathInfo */
    kNVGPUMethodResizeBar       = 16, /* scalarIn: [target_size_mb] -> structOut: NVGPUDeviceInfo */
    kNVGPUMethodCount           = 17
};

/* clientMemoryForType encodings */
#define NVGPU_MEM_TYPE_MASK           0x00FFFFFFU
#define NVGPU_MEM_FLAG_WRITE_COMBINE  0x01000000U
#define NVGPU_MEM_FLAG_UNCACHED       0x02000000U
#define NVGPU_MEM_FLAG_DEFAULT_CACHE  0x00000000U

/* Types 0..7 map PCIe device memory index 0..7 (BAR0, BAR1, BAR3, ROM, etc.) */
#define NVGPU_MEM_TYPE_BAR(idx)      ((uint32_t)(idx))
/* Type 0x1000 maps the shared kernel<->user low-latency IRQ telemetry page */
#define NVGPU_MEM_TYPE_IRQ_PAGE      0x00001000U
/* Types 0x10000 + handle map a kernel-allocated DMA buffer (from AllocDMA) */
#define NVGPU_MEM_TYPE_DMA_BASE      0x00010000U
#define NVGPU_MEM_TYPE_DMA(handle)   (NVGPU_MEM_TYPE_DMA_BASE + ((uint32_t)(handle)))

/* DMA flags */
#define NVGPU_DMA_DIR_INOUT          0x00000000ULL /* Bidirectional (default) */
#define NVGPU_DMA_DIR_TO_DEVICE      0x00000001ULL /* Host -> GPU (kIODirectionOut) */
#define NVGPU_DMA_DIR_FROM_DEVICE    0x00000002ULL /* GPU -> Host (kIODirectionIn) */
#define NVGPU_DMA_FLAG_CONTIGUOUS    0x00000010ULL /* Request physically contiguous kernel alloc */
#define NVGPU_DMA_FLAG_32BIT_IOVA    0x00000020ULL /* Restrict IOVA to 32-bit addresses */

/* DMA cache sync directions */
#define NVGPU_SYNC_TO_DEVICE         0
#define NVGPU_SYNC_FROM_DEVICE       1
#define NVGPU_SYNC_BIDIRECTIONAL     2

/* PCIe reset types */
#define NVGPU_RESET_FLR              0 /* Function-Level Reset */
#define NVGPU_RESET_HOT              1 /* Secondary Bus Hot Reset */

typedef struct NVGPUBarInfo {
    uint64_t phys_addr;
    uint64_t length;
    uint32_t index;
    uint32_t flags;      /* bit0: valid, bit1: 64-bit/prefetchable hint */
} NVGPUBarInfo;

typedef struct NVGPUPCIeHopInfo {
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t bus;
    uint32_t device;
    uint32_t function;
    uint32_t dev_cap;
    uint32_t dev_ctl;
    uint32_t mpss_bytes; /* Max Payload Size Supported */
    uint32_t mps_bytes;  /* Active Max Payload Size */
    uint32_t mrrs_bytes; /* Active Max Read Request Size */
    uint32_t link_speed;
    uint32_t link_width;
} NVGPUPCIeHopInfo;

typedef struct NVGPUPCIePathInfo {
    uint32_t num_hops;           /* hop[0] = endpoint (GPU), hop[num_hops-1] = root bridge */
    uint32_t path_max_mps_bytes; /* min(mpss_bytes) across entire root->GPU chain */
    uint32_t active_mps_bytes;
    uint32_t active_mrrs_bytes;
    NVGPUPCIeHopInfo hops[NVGPU_MAX_PCIE_HOPS];
} NVGPUPCIePathInfo;

typedef struct NVGPUDeviceInfo {
    uint32_t abi_version;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t subsys_vendor_id;
    uint32_t subsys_id;
    uint32_t revision_id;
    uint32_t class_code;
    uint32_t pci_bus;
    uint32_t pci_device;
    uint32_t pci_function;
    uint32_t link_speed;        /* PCIe Link Status speed field (1=2.5, 2=5, 3=8, 4=16, 5=32 GT/s) */
    uint32_t link_width;        /* PCIe Link Status width field (1, 2, 4, 8, 16) */
    uint32_t num_bars;
    uint32_t num_irq_vectors;
    uint32_t irq_type;          /* 0=none, 1=legacy, 2=MSI, 3=MSI-X */
    uint32_t msix_table_size;   /* Advertised MSI-X vectors in hardware capability */
    uint64_t dart_page_size;    /* IOMapper page size (16384 on Apple Silicon) */
    uint64_t total_dma_bytes;   /* Currently pinned/mapped DMA bytes across this client */
    uint32_t active_dma_count;
    uint32_t pcie_mps_bytes;    /* Active Max Payload Size on GPU */
    uint32_t pcie_mpss_bytes;   /* GPU Max Payload Size Supported */
    uint32_t pcie_path_mpss_bytes; /* Min supported MPS across root->USB4->GPU path */
    uint32_t pcie_mrrs_bytes;   /* Active Max Read Request Size on GPU */
    uint32_t pcie_dev_ctl;      /* Raw PCIe Device Control register */
    NVGPUBarInfo bars[NVGPU_MAX_BARS];
} NVGPUDeviceInfo;

typedef struct NVGPUDMASegment {
    uint64_t iova;              /* DART bus address to program into GPU page tables / CE / GSP */
    uint64_t length;            /* Segment length in bytes */
} NVGPUDMASegment;

typedef struct NVGPUDMABufferInfo {
    uint32_t handle;            /* Handle for FreeDMA / GetDMASegments / MapMemory */
    uint32_t num_segments;      /* Total number of scatter-gather segments */
    uint64_t size;              /* Actual allocated/pinned size in bytes */
    uint64_t first_iova;        /* Convenience: segments[0].iova */
    uint64_t first_length;      /* Convenience: segments[0].length */
    uint64_t flags;             /* Effective flags */
    uint64_t total_dma_bytes;   /* Client total DMA bytes after this operation */
} NVGPUDMABufferInfo;

typedef struct NVGPUIRQConfig {
    uint32_t vector;            /* 0 .. num_irq_vectors-1 */
    uint32_t enable;            /* 1 = enable vector, 0 = disable */
    uint32_t notify_userspace;  /* 1 = forward async Mach notification to userspace */
    uint32_t mmio_ack_enable;   /* 1 = write mmio_ack_value to BAR0+mmio_ack_offset in primary ISR */
    uint32_t mmio_ack_offset;   /* 4-byte aligned offset inside BAR0 */
    uint32_t mmio_ack_value;    /* 32-bit value written in primary ISR */
} NVGPUIRQConfig;

typedef struct NVGPUIRQEvent {
    uint32_t vector;
    uint32_t seq;
    uint64_t timestamp_ticks;   /* mach_absolute_time() captured directly in primary ISR */
} NVGPUIRQEvent;

typedef struct NVGPUIRQVectorState {
    volatile uint64_t count;
    volatile uint64_t last_timestamp_ticks;
    volatile uint32_t enabled;
    volatile uint32_t notify_userspace;
} NVGPUIRQVectorState;

/*
 * Mapped directly into userspace via IOConnectMapMemory64(NVGPU_MEM_TYPE_IRQ_PAGE).
 * Updated lock-free inside the primary kernel interrupt filter (IOFilterInterruptEventSource)
 * for sub-microsecond IRQ visibility without userspace dispatch latency.
 */
typedef struct NVGPUSharedIRQPage {
    uint64_t magic;
    uint32_t version;
    uint32_t num_vectors;
    volatile uint64_t total_irqs;
    volatile uint32_t ring_head;
    volatile uint32_t device_terminated;
    NVGPUIRQVectorState vectors[NVGPU_MAX_IRQ_VECTORS];
    NVGPUIRQEvent ring[NVGPU_IRQ_RING_SIZE];
} NVGPUSharedIRQPage;

#ifdef __cplusplus
}
#endif

#endif /* NVGPU_SHARED_H */
