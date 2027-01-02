/*
 * nvgpu_gsp.c
 *
 * Standalone Blackwell (GB202/GB205) FSP Chain-of-Trust (COT) + GSP-FMC +
 * GSP-RM (v620.85.02) cold-boot and MSGQ v2.0 / GMCAPI / RM-RPC engine.
 */

#include "nvgpu_gsp.h"
#include "nvgpu_gsp_suspend.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* =========================================================================
 * Blackwell GB202 / GB205 BAR0 Register Map (NVIDIA 620.85.02 headers)
 * ========================================================================= */
#define REG_NV_PMC_BOOT_0                  0x00000000U
#define REG_NV_PMC_BOOT_42                 0x00000A00U
#define REG_NV_PBUS_SW_SCRATCH(i)          (0x00001400U + (i) * 4U)
#define REG_NV_PBUS_SW_GSP_FMC_ERROR       REG_NV_PBUS_SW_SCRATCH(0x37U)
#define REG_NV_PBUS_SW_FRTS_ADDR_LO        REG_NV_PBUS_SW_SCRATCH(0x3DU)
#define REG_NV_PBUS_SW_FRTS_ADDR_HI        REG_NV_PBUS_SW_SCRATCH(0x3EU)
#define REG_NV_PBUS_SW_FRTS_CONFIG         REG_NV_PBUS_SW_SCRATCH(0x3FU)

#define REG_NV_THERM_I2CS_SCRATCH_GB202    0x00AD00BCU /* 0xFF = FSP boot complete */

#define REG_NV_PFSP_COMMON_SCRATCH_2(i)    (0x008F0320U + (i) * 4U)
#define REG_NV_PFSP_COMMON_SCRATCH_3(i)    (0x008F0330U + (i) * 4U)
#define REG_NV_PFSP_EMEMC(i)               (0x008F2AC0U + (i) * 8U)
#define REG_NV_PFSP_EMEMD(i)               (0x008F2AC4U + (i) * 8U)
#define REG_NV_PFSP_QUEUE_HEAD(i)          (0x008F2C00U + (i) * 8U)
#define REG_NV_PFSP_QUEUE_TAIL(i)          (0x008F2C04U + (i) * 8U)
#define REG_NV_PFSP_MSGQ_HEAD(i)           (0x008F2C80U + (i) * 8U)
#define REG_NV_PFSP_MSGQ_TAIL(i)           (0x008F2C84U + (i) * 8U)

#define REG_NV_PGSP_FALCON_MAILBOX0        0x00110040U
#define REG_NV_PGSP_FALCON_MAILBOX1        0x00110044U
#define REG_NV_PGSP_FALCON_OS              0x00110080U
#define REG_NV_PGSP_FALCON_HWCFG2          0x001100F4U
#define REG_NV_PGSP_QUEUE_HEAD(i)          (0x00110C00U + (i) * 8U)
#define REG_NV_PGSP_QUEUE_TAIL(i)          (0x00110C04U + (i) * 8U)
#define REG_NV_PGSP_MSGQ_HEAD(i)           (0x00110C80U + (i) * 8U)
#define REG_NV_PGSP_MSGQ_TAIL(i)           (0x00110C84U + (i) * 8U)
#define REG_NV_PGSP_RISCV_CPUCTL           0x00111388U

#define REG_NV_PFB_PRI_MMU_WPR2_LO         0x001FA824U
#define REG_NV_PFB_PRI_MMU_WPR2_HI         0x001FA828U

/* Blackwell GB20x/GB10B FBHUB PCIe Sysmem Flush Buffer (NV_FBHUB0_PRI_BASE = 0x8A0000) */
#define REG_NV_FBHUB_PCIE_FLUSH_SYSMEM_LO  0x008A1D58U
#define REG_NV_FBHUB_PCIE_FLUSH_SYSMEM_HI  0x008A1D5CU

#define HWCFG2_RISCV_BR_PRIV_LOCKDOWN_BIT  (1U << 13)
#define RISCV_CPUCTL_STOPPED_BIT           (1U << 5)
#define RISCV_CPUCTL_ACTIVE_STAT_BIT       (1U << 7)

/* MCTP / NVDM constants */
#define MCTP_MAGIC                         0x4D435450U /* "MCTP" */
#define MCTP_MAGIC_SEEN                    0x5345454EU /* "SEEN" */
#define MCTP_MSG_TYPE_VENDOR_PCI           0x7EU
#define MCTP_VENDOR_ID_NV                  0x10DEU

#define NVDM_TYPE_COT                      0x14U
#define NVDM_TYPE_FSP_RESPONSE             0x15U
#define NVDM_TYPE_RM_RPC                   0x25U
#define NVDM_TYPE_GMCAPI                   0x26U

/* GMCAPI commands */
#define GMCAPI_CMD_GSP_INIT                0x00010001U
#define GMCAPI_CMD_GSP_SUSPEND             0x00010004U
#define GMCAPI_HEADER_CMD_ID_MASK          0x00FFFFFFU
#define GMCAPI_HEADER_CMD_FLAG_RESPONSE    0x01000000U

/* RM RPC constants */
#define RM_RPC_HDR_VERSION                 0x03000000U /* MAJOR=3 in bits 31:24 */
#define RM_RPC_SIGNATURE                   0x43505256U /* 'V''R''P''C' */
#define RM_RPC_RESULT_PENDING              0xFFFFFFFFU
#define RM_RPC_FUNC_CONTINUATION_RECORD    73U

/* =========================================================================
 * Exact ABI-Stable Wire Structs (verified against open-gpu-kernel-modules 620.85.02)
 * ========================================================================= */
#pragma pack(push, 1)
typedef struct NvdmPayloadCot {
    uint16_t version;
    uint16_t size;
    uint64_t gspFmcSysmemOffset;
    uint64_t frtsSysmemOffset;
    uint32_t frtsSysmemSize;
    uint64_t frtsVidmemOffset;
    uint32_t frtsVidmemSize;
    uint32_t hash384[12];
    uint32_t publicKey[96];
    uint32_t signature[96];
    uint64_t gspBootArgsSysmemOffset;
} NvdmPayloadCot;

typedef struct NvdmPayloadCmdResponse {
    uint32_t taskId;
    uint32_t commandNvdmType;
    uint32_t errorCode;
} NvdmPayloadCmdResponse;
#pragma pack(pop)

_Static_assert(sizeof(NvdmPayloadCot) == 860, "NvdmPayloadCot must be 860 bytes");

typedef struct GspFwWprMeta {
    uint64_t magic;
    uint64_t revision;
    uint64_t sysmemAddrOfRadix3Elf;
    uint64_t sizeOfRadix3Elf;
    uint64_t sysmemAddrOfBootloader;
    uint64_t sizeOfBootloader;
    uint64_t bootloaderCodeOffset;
    uint64_t bootloaderDataOffset;
    uint64_t bootloaderManifestOffset;
    uint64_t sysmemAddrOfSignature;
    uint64_t sizeOfSignature;
    uint64_t gspFwRsvdStart;
    uint64_t nonWprHeapOffset;
    uint64_t nonWprHeapSize;
    uint64_t gspFwWprStart;
    uint64_t gspFwHeapOffset;
    uint64_t gspFwHeapSize;
    uint64_t gspFwOffset;
    uint64_t bootBinOffset;
    uint64_t frtsOffset;
    uint64_t frtsSize;
    uint64_t gspFwWprEnd;
    uint64_t fbSize;
    uint64_t vgaWorkspaceOffset;
    uint64_t vgaWorkspaceSize;
    uint64_t bootCount;
    uint32_t partitionRpcPadding[4];
    uint64_t sysmemAddrOfCrashReportQueue;
    uint32_t sizeOfCrashReportQueue;
    uint32_t lsUcodeVersionPadding;
    uint8_t  gspFwHeapVfPartitionCount;
    uint8_t  flags;
    uint16_t pagingConfig;
    uint32_t pmuReservedSize;
    uint64_t verified;
} GspFwWprMeta;

_Static_assert(sizeof(GspFwWprMeta) == 256, "GspFwWprMeta must be 256 bytes");

typedef struct GspFmcBootParams {
    uint32_t magic;            /* ' CMF' = 0x20434D46 */
    uint16_t size;             /* 256 */
    uint16_t reserved0;
    uint64_t reserved1[3];

    /* GSP_FMC_INIT_PARAMS */
    uint32_t initRegkeys;
    uint32_t initReserved;
    uint64_t reserved2[3];

    /* GSP_ACR_BOOT_GSP_RM_PARAMS */
    uint32_t bootTarget;       /* GSP_DMA_TARGET_COHERENT_SYSTEM = 1 */
    uint32_t gspRmDescSize;
    uint64_t gspRmDescOffset;
    uint64_t wprCarveoutOffset;
    uint32_t wprCarveoutSize;
    uint8_t  bIsGspRmBoot;
    uint8_t  bInstInSysMode;
    uint8_t  bIcuEnabled;
    uint8_t  bScrubCbcSr;
    uint32_t bootFlags;
    uint32_t bootReserved;
    uint64_t reserved3[3];

    /* GSP_RM_PARAMS */
    uint32_t rmTarget;
    uint32_t rmReserved;
    uint64_t bootArgsOffset;
    uint64_t reserved4[2];

    /* GSP_SPDM_PARAMS */
    uint32_t spdmTarget;
    uint32_t spdmPayloadSize;
    uint64_t spdmPayloadOffset;
    uint64_t reserved5[2];

    /* GSP_RM_MEM_PARAMS */
    uint32_t flushSysmemAddrValLo;
    uint32_t flushSysmemAddrValHi;
    uint64_t reserved6[6];

    /* GSP_TDISP_PARAMS (1 byte + 7 trailing struct align pad = 8 bytes) */
    uint8_t  bTdispEnabled;
    uint8_t  pad[7];
} GspFmcBootParams;

_Static_assert(sizeof(GspFmcBootParams) == 256, "GspFmcBootParams must be 256 bytes");

typedef struct LibosMemoryRegionInitArgument {
    uint64_t id8;
    uint64_t pa;
    uint64_t size;
    uint8_t  kind; /* 0=NONE, 1=CONTIGUOUS, 2=RADIX3 */
    uint8_t  loc;  /* 0=NONE, 1=SYSMEM, 2=FB */
    uint8_t  pad[6];
} LibosMemoryRegionInitArgument;

_Static_assert(sizeof(LibosMemoryRegionInitArgument) == 32, "LibosMemoryRegionInitArgument must be 32 bytes");

typedef struct MessageQueueInitArguments {
    uint64_t flags;
    uint64_t sharedMemPhysAddr;
    uint64_t cmdQueueOffset;
    uint64_t statQueueOffset;
    uint32_t queueElementHdrSize;
    uint32_t queueElementSizeMin;
    uint32_t queueElementSizeMax;
    uint32_t queueHeaderAlign;
    uint32_t queueElementAlign;
    uint32_t pageTableEntryCount;
    uint8_t  reserved[8];
} MessageQueueInitArguments;

typedef struct GspArgumentsCached {
    uint32_t magic; /* ' PSG' = 0x20505347 */
    uint16_t size;
    uint8_t  reserved[2];
    uint64_t flags;
    MessageQueueInitArguments mqArgs;
    uint32_t srOldLevel;
    uint32_t srFlags;
    uint8_t  srReserved[8];
    uint8_t  reserved2[4];
    uint32_t gpuInstance;
    uint64_t profilerPa, profilerSize;
    uint64_t sysmemHeapPa, sysmemHeapSize;
    uint64_t rmStateMonPa, rmStateMonSize;
    uint64_t bindataRadix3, bindataSize;
    uint64_t vbiosOverridePa, vbiosOverrideSize;
    uint64_t ctxswDumpRadix3, ctxswDumpSize;
} GspArgumentsCached;

_Static_assert(sizeof(GspArgumentsCached) <= 4096, "GspArgumentsCached <= 4096");

typedef struct MsgqTxHeader {
    uint16_t versionMajor;
    uint16_t versionMinor;
    uint32_t size;
    uint32_t msgSize;
    uint32_t msgCount;
    uint32_t entryOff;
    uint32_t reserved[3];
} MsgqTxHeader;

_Static_assert(sizeof(MsgqTxHeader) == 32, "MsgqTxHeader must be 32 bytes");

typedef struct GspMsgQueueElementNoEnc {
    uint32_t mctpMagic;
    uint32_t mctpPayloadSize;
    uint32_t mctpHeader;
    uint32_t nvdmHeader;
    uint32_t nvdmPayloadSize;
    uint32_t reserved;
    uint8_t  payload[];
} GspMsgQueueElementNoEnc;

_Static_assert(sizeof(GspMsgQueueElementNoEnc) == 24, "GspMsgQueueElementNoEnc hdr must be 24 bytes");

typedef struct GmcapiHeader {
    uint32_t command;
    uint32_t size;
    uint64_t sequence;
    uint32_t param; /* request: max_response_size; response: NV_STATUS */
    uint32_t reserved[5];
    uint8_t  data[];
} GmcapiHeader;

_Static_assert(sizeof(GmcapiHeader) == 40, "GmcapiHeader must be 40 bytes");

typedef struct RpcMessageHeaderV03 {
    uint32_t header_version;
    uint32_t signature;
    uint32_t length;
    uint32_t function;
    uint32_t rpc_result;
    uint32_t rpc_result_private;
    uint32_t sequence;
    uint32_t spare;
    uint8_t  data[];
} RpcMessageHeaderV03;

_Static_assert(sizeof(RpcMessageHeaderV03) == 32, "RpcMessageHeaderV03 must be 32 bytes");

typedef struct RmRiscvUcodeDesc {
    uint32_t version;
    uint32_t bootloaderOffset;
    uint32_t bootloaderSize;
    uint32_t bootloaderParamOffset;
    uint32_t bootloaderParamSize;
    uint32_t riscvElfOffset;
    uint32_t riscvElfSize;
    uint32_t appVersion;
    uint32_t manifestOffset;
    uint32_t manifestSize;
    uint32_t monitorDataOffset;
    uint32_t monitorDataSize;
    uint32_t monitorCodeOffset;
    uint32_t monitorCodeSize;
    uint32_t bIsMonitorEnabled;
    uint32_t swbromCodeOffset;
    uint32_t swbromCodeSize;
    uint32_t swbromDataOffset;
    uint32_t swbromDataSize;
    uint32_t fbReservedSize;
    uint32_t bSignedAsCode;
    uint32_t bIsSmp;
    uint32_t bIsPlicEnabled;
    uint32_t numDebugBuffers;
} RmRiscvUcodeDesc;

/* =========================================================================
 * Low-level Helpers
 * ========================================================================= */
static inline uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

static inline uint64_t now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

static inline uint32_t bar0_rd32(const NVGPUGsp *gsp, uint32_t off) {
    uint32_t v = *(volatile const uint32_t *)(gsp->bar0 + off);
    __sync_synchronize();
    return v;
}

static inline void bar0_wr32(NVGPUGsp *gsp, uint32_t off, uint32_t val) {
    __sync_synchronize();
    *(volatile uint32_t *)(gsp->bar0 + off) = val;
    __sync_synchronize();
}

static inline uint32_t mctp_transport_hdr(uint8_t som, uint8_t eom, uint8_t seid, uint8_t deid, uint8_t seq) {
    return (0x1U) |
           ((uint32_t)deid << 8) |
           ((uint32_t)seid << 16) |
           ((uint32_t)(seq & 3U) << 28) |
           ((uint32_t)(eom & 1U) << 30) |
           ((uint32_t)(som & 1U) << 31);
}

static inline uint32_t mctp_nvdm_hdr(uint8_t nvdm_type) {
    return (uint32_t)MCTP_MSG_TYPE_VENDOR_PCI |
           ((uint32_t)MCTP_VENDOR_ID_NV << 8) |
           ((uint32_t)nvdm_type << 24);
}

static uint64_t libos_id8(const char *name) {
    uint64_t id = 0;
    for (int i = 0; i < 8 && name[i] != '\0'; i++) {
        id = (id << 8) | (uint8_t)name[i];
    }
    return id;
}

static uint8_t *read_file_all(const char *path, size_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "[gsp] failed to open %s: %s\n", path, strerror(errno));
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0) {
        fclose(f);
        return NULL;
    }
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf) {
        fclose(f);
        return NULL;
    }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_size = (size_t)sz;
    return buf;
}

/* Parse ELF64 section by name from gsp_ga10x.bin */
static bool elf64_find_section(const uint8_t *elf, size_t elf_sz, const char *sec_name,
                               const uint8_t **out_data, size_t *out_size) {
    if (elf_sz < 64 || memcmp(elf, "\x7f""ELF", 4) != 0) return false;
    uint64_t shoff;
    uint16_t shentsize, shnum, shstrndx;
    memcpy(&shoff, elf + 40, 8);
    memcpy(&shentsize, elf + 58, 2);
    memcpy(&shnum, elf + 60, 2);
    memcpy(&shstrndx, elf + 62, 2);
    if (shstrndx >= shnum || shoff + (uint64_t)shnum * shentsize > elf_sz) return false;

    uint64_t strtab_off;
    memcpy(&strtab_off, elf + shoff + (uint64_t)shstrndx * shentsize + 24, 8);
    for (uint16_t i = 0; i < shnum; i++) {
        const uint8_t *sh = elf + shoff + (uint64_t)i * shentsize;
        uint32_t name_off;
        uint64_t sec_off, sec_sz;
        memcpy(&name_off, sh + 0, 4);
        memcpy(&sec_off, sh + 24, 8);
        memcpy(&sec_sz, sh + 32, 8);
        if (strtab_off + name_off >= elf_sz) continue;
        const char *name = (const char *)(elf + strtab_off + name_off);
        if (strcmp(name, sec_name) == 0 && sec_off + sec_sz <= elf_sz) {
            *out_data = elf + sec_off;
            *out_size = (size_t)sec_sz;
            return true;
        }
    }
    return false;
}

/* Allocate a single-segment contiguous DART DMA buffer and zero-fill it */
static int alloc_dma_zero(NVGPUClient *c, uint64_t size, NVGPUDMABuffer *out) {
    memset(out, 0, sizeof(*out));
    int rc = nvgpu_dma_alloc(c, size, NVGPU_DMA_DIR_INOUT, true, out);
    if (rc != 0) {
        fprintf(stderr, "[gsp] nvgpu_dma_alloc(0x%llx) failed: 0x%x\n",
                (unsigned long long)size, rc);
        return rc;
    }
    if (out->info.num_segments != 1) {
        fprintf(stderr, "[gsp] expected single contiguous DART segment, got %u\n",
                out->info.num_segments);
        nvgpu_dma_free(c, out);
        return -1;
    }
    memset(out->mapped_ptr, 0, out->mapped_size);
    return 0;
}

/* Build a 4 KB-page Radix-3 tree + data inside one contiguous DART DMA buffer */
static int build_radix3_dma(NVGPUClient *c, const void *src, size_t src_size, NVGPUDMABuffer *out) {
    const uint64_t page_sz = 4096ULL;
    const uint64_t entries_log2 = 9ULL; /* 512 entries per 4 KB page */
    uint64_t npages[4];
    uint64_t offs[4] = {0};

    npages[3] = (src_size + page_sz - 1ULL) >> 12;
    for (int i = 3; i > 0; i--) {
        npages[i - 1] = ((npages[i] - 1ULL) >> entries_log2) + 1ULL;
    }
    if (npages[0] != 1) {
        fprintf(stderr, "[gsp] radix3 overflow: level0=%llu\n", (unsigned long long)npages[0]);
        return -1;
    }

    uint64_t pt_pages = 0;
    for (int i = 1; i < 4; i++) {
        pt_pages += npages[i - 1];
        offs[i] = pt_pages << 12;
    }
    uint64_t total_size = (pt_pages + npages[3]) << 12;

    int rc = alloc_dma_zero(c, total_size, out);
    if (rc != 0) return rc;

    uint8_t *va = (uint8_t *)out->mapped_ptr;
    uint64_t base_iova = out->info.first_iova;

    /* Fill L0 -> L1, L1 -> L2, L2 -> L3 (data pages) */
    for (int lvl = 0; lvl < 3; lvl++) {
        uint64_t *pt = (uint64_t *)(va + offs[lvl]);
        for (uint64_t p = 0; p < npages[lvl + 1]; p++) {
            pt[p] = base_iova + offs[lvl + 1] + p * page_sz;
        }
    }

    if (src && src_size > 0) {
        memcpy(va + offs[3], src, src_size);
    }
    __sync_synchronize();
    return 0;
}

/* =========================================================================
 * FSP EMEM MCTP/NVDM Transport (Channel 0 = RM)
 * ========================================================================= */
static void fsp_config_ememc(NVGPUGsp *gsp, uint32_t dword_off, bool aincw, bool aincr) {
    uint32_t blk = dword_off / 64U;
    uint32_t off = dword_off % 64U;
    uint32_t reg = ((off & 0x3FU) << 2) | ((blk & 0xFFU) << 8);
    if (aincw) reg |= (1U << 24);
    if (aincr) reg |= (1U << 25);
    bar0_wr32(gsp, REG_NV_PFSP_EMEMC(0), reg);
}

static int fsp_send_and_recv_cot(NVGPUGsp *gsp, const NvdmPayloadCot *cot) {
    /* 1. Wait until FSP command/message queues are idle */
    uint64_t deadline = now_ms() + 5000;
    while (now_ms() < deadline) {
        uint32_t ch = bar0_rd32(gsp, REG_NV_PFSP_QUEUE_HEAD(0));
        uint32_t ct = bar0_rd32(gsp, REG_NV_PFSP_QUEUE_TAIL(0));
        uint32_t mh = bar0_rd32(gsp, REG_NV_PFSP_MSGQ_HEAD(0));
        uint32_t mt = bar0_rd32(gsp, REG_NV_PFSP_MSGQ_TAIL(0));
        if (ch == ct && mh == mt) break;
        usleep(1000);
    }

    /* 2. Build single-packet MCTP + NVDM + NVDM_PAYLOAD_COT (8 + 860 = 868 bytes <= 1024) */
    uint8_t pkt[1024];
    memset(pkt, 0, sizeof(pkt));
    uint32_t hdr[2];
    hdr[0] = mctp_transport_hdr(/*som*/1, /*eom*/1, /*seid*/0, /*deid*/0, /*seq*/0);
    hdr[1] = mctp_nvdm_hdr(NVDM_TYPE_COT);
    memcpy(pkt, hdr, 8);
    memcpy(pkt + 8, cot, sizeof(*cot));
    uint32_t pkt_size = (uint32_t)(8 + sizeof(*cot));
    uint32_t padded_size = (pkt_size + 3U) & ~3U;
    uint32_t ndwords = padded_size / 4U;

    /* 3. Write to FSP EMEM channel 0 */
    fsp_config_ememc(gsp, 0, /*aincw*/true, /*aincr*/false);
    const uint32_t *w = (const uint32_t *)pkt;
    for (uint32_t i = 0; i < ndwords; i++) {
        bar0_wr32(gsp, REG_NV_PFSP_EMEMD(0), w[i]);
    }

    /* Verify EMEMC autoincrement */
    uint32_t ememc_end = bar0_rd32(gsp, REG_NV_PFSP_EMEMC(0));
    uint32_t end_dw = ((ememc_end >> 2) & 0x3FU) + (((ememc_end >> 8) & 0xFFU) * 64U);
    if (end_dw != ndwords) {
        fprintf(stderr, "[fsp] EMEM write offset mismatch: expected %u, got %u\n", ndwords, end_dw);
        return -1;
    }

    /* 4. Ring FSP queue: TAIL = last DWORD byte offset, then HEAD = 0 (triggers FSP IRQ) */
    bar0_wr32(gsp, REG_NV_PFSP_QUEUE_TAIL(0), padded_size - 4U);
    bar0_wr32(gsp, REG_NV_PFSP_QUEUE_HEAD(0), 0);

    /* 5. Wait for FSP response in MSGQ */
    deadline = now_ms() + 5000;
    uint32_t mh = 0, mt = 0;
    while (now_ms() < deadline) {
        mh = bar0_rd32(gsp, REG_NV_PFSP_MSGQ_HEAD(0));
        mt = bar0_rd32(gsp, REG_NV_PFSP_MSGQ_TAIL(0));
        if (mh != mt) break;
        usleep(1000);
    }
    if (mh == mt) {
        fprintf(stderr, "[fsp] timeout waiting for FSP COT response (scratch2=%x,%x,%x,%x)\n",
                bar0_rd32(gsp, REG_NV_PFSP_COMMON_SCRATCH_2(0)),
                bar0_rd32(gsp, REG_NV_PFSP_COMMON_SCRATCH_2(1)),
                bar0_rd32(gsp, REG_NV_PFSP_COMMON_SCRATCH_2(2)),
                bar0_rd32(gsp, REG_NV_PFSP_COMMON_SCRATCH_2(3)));
        return -1;
    }

    uint32_t resp_size = (mt - mh) + 4U;
    if (resp_size > sizeof(pkt)) resp_size = sizeof(pkt);
    fsp_config_ememc(gsp, 0, /*aincw*/false, /*aincr*/true);
    uint32_t *rw = (uint32_t *)pkt;
    for (uint32_t i = 0; i < resp_size / 4U; i++) {
        rw[i] = bar0_rd32(gsp, REG_NV_PFSP_EMEMD(0));
    }
    /* Ack response: TAIL = HEAD */
    bar0_wr32(gsp, REG_NV_PFSP_MSGQ_TAIL(0), mh);
    bar0_wr32(gsp, REG_NV_PFSP_MSGQ_HEAD(0), mh);

    uint32_t r_mctp = rw[0];
    uint32_t r_nvdm = rw[1];
    uint8_t r_type = (uint8_t)(r_nvdm >> 24);
    printf("[fsp] COT response (%u B): mctp=0x%08x nvdm=0x%08x (type=0x%02x)\n",
           resp_size, r_mctp, r_nvdm, r_type);

    if (r_type == NVDM_TYPE_FSP_RESPONSE && resp_size >= 8 + sizeof(NvdmPayloadCmdResponse)) {
        NvdmPayloadCmdResponse cr;
        memcpy(&cr, pkt + 8, sizeof(cr));
        printf("[fsp]   taskId=0x%x cmdNvdmType=0x%x errorCode=0x%x\n",
               cr.taskId, cr.commandNvdmType, cr.errorCode);
        if (cr.errorCode != 0) {
            fprintf(stderr, "[fsp] FSP rejected COT payload with errorCode=0x%x\n", cr.errorCode);
            return -1;
        }
    }
    return 0;
}

/* =========================================================================
 * GSP MSGQ v2.0 Ring Transport (CPU <-> GSP)
 * ========================================================================= */
#define GSP_CMDQ_SIZE        0x40000U /* 256 KB */
#define GSP_STATQ_SIZE       0x80000U /* 512 KB */
#define GSP_MSG_ELEM_SIZE    0x1000U  /* 4 KB */
#define GSP_MSG_ELEM_MAX     0x10000U /* 64 KB (16 elements) */
#define GSP_MSG_HDR_SIZE     24U      /* GspMsgQueueElementNoEnc */

static int msgq_setup_tx(NVGPUGsp *gsp) {
    uint32_t q_pages = (GSP_CMDQ_SIZE + GSP_STATQ_SIZE) >> 12; /* 192 */
    uint32_t pt_pages = (q_pages * 8U + 4095U) >> 12;          /* 1 */
    uint32_t total_ptes = q_pages + pt_pages;                  /* 193 */
    uint32_t pt_bytes = pt_pages << 12;                        /* 4096 */
    uint32_t shared_bytes = pt_bytes + GSP_CMDQ_SIZE + GSP_STATQ_SIZE; /* 0xC1000 */

    int rc = alloc_dma_zero(gsp->client, shared_bytes, &gsp->dma_msgq);
    if (rc != 0) return rc;

    uint8_t *va = (uint8_t *)gsp->dma_msgq.mapped_ptr;
    uint64_t base_iova = gsp->dma_msgq.info.first_iova;

    /* Populate flat 4 KB page table for entire shared queue buffer */
    uint64_t *pt = (uint64_t *)va;
    for (uint32_t i = 0; i < total_ptes; i++) {
        pt[i] = base_iova + (uint64_t)i * 4096ULL;
    }

    /* Initialize TX (Command) queue header at offset pt_bytes */
    MsgqTxHeader *tx_hdr = (MsgqTxHeader *)(va + pt_bytes);
    tx_hdr->versionMajor = 2;
    tx_hdr->versionMinor = 0;
    tx_hdr->size         = GSP_CMDQ_SIZE;
    tx_hdr->msgSize      = GSP_MSG_ELEM_SIZE;
    tx_hdr->entryOff     = GSP_MSG_ELEM_SIZE;
    tx_hdr->msgCount     = (GSP_CMDQ_SIZE - tx_hdr->entryOff) / GSP_MSG_ELEM_SIZE; /* 63 */

    gsp->tx_entries   = va + pt_bytes + tx_hdr->entryOff;
    gsp->tx_msg_size  = tx_hdr->msgSize;
    gsp->tx_msg_count = tx_hdr->msgCount;
    gsp->tx_write_ptr = 0;
    gsp->rx_linked    = false;
    __sync_synchronize();
    return 0;
}

static int msgq_link_rx(NVGPUGsp *gsp, uint32_t timeout_ms) {
    /* Reset CPU TX head register now that GSP PRIV target mask is unlocked */
    bar0_wr32(gsp, REG_NV_PGSP_QUEUE_HEAD(0), 0);

    uint8_t *va = (uint8_t *)gsp->dma_msgq.mapped_ptr;
    const volatile MsgqTxHeader *rx_hdr =
        (const volatile MsgqTxHeader *)(va + 4096U + GSP_CMDQ_SIZE);

    uint64_t deadline = now_ms() + timeout_ms;
    while (now_ms() < deadline) {
        __sync_synchronize();
        if (rx_hdr->versionMajor == 2 &&
            rx_hdr->size == GSP_STATQ_SIZE &&
            rx_hdr->msgSize == GSP_MSG_ELEM_SIZE &&
            rx_hdr->entryOff >= sizeof(MsgqTxHeader) &&
            rx_hdr->entryOff <= GSP_STATQ_SIZE - GSP_MSG_ELEM_SIZE) {
            gsp->rx_entries   = ((const uint8_t *)rx_hdr) + rx_hdr->entryOff;
            gsp->rx_msg_size  = rx_hdr->msgSize;
            gsp->rx_msg_count = rx_hdr->msgCount;
            gsp->rx_read_ptr  = 0;
            gsp->rx_linked    = true;
            bar0_wr32(gsp, REG_NV_PGSP_MSGQ_TAIL(0), 0);
            printf("[gsp] Status queue linked! (v%u.%u, msgSize=%u, msgCount=%u)\n",
                   rx_hdr->versionMajor, rx_hdr->versionMinor,
                   rx_hdr->msgSize, rx_hdr->msgCount);
            return 0;
        }
        usleep(1000);
    }

    fprintf(stderr, "[gsp] timeout linking RX status queue (rx_hdr ver=%u size=0x%x mbox0=0x%x mbox1=0x%x fmc_err=0x%x cpuctl=0x%x)\n",
            rx_hdr->versionMajor, rx_hdr->size,
            bar0_rd32(gsp, REG_NV_PGSP_FALCON_MAILBOX0),
            bar0_rd32(gsp, REG_NV_PGSP_FALCON_MAILBOX1),
            bar0_rd32(gsp, REG_NV_PBUS_SW_GSP_FMC_ERROR),
            bar0_rd32(gsp, REG_NV_PGSP_RISCV_CPUCTL));
    /* Dump CrashCat scratch groups & crashcat queue header */
    for (uint32_t g = 0; g < 4; g++) {
        uint32_t base = 0x00110180U + g * 16U;
        fprintf(stderr, "[gsp]   SCRATCH_GRP_%u: %08x %08x %08x %08x\n", g,
                bar0_rd32(gsp, base), bar0_rd32(gsp, base + 4),
                bar0_rd32(gsp, base + 8), bar0_rd32(gsp, base + 12));
    }
    const uint64_t *cc = (const uint64_t *)gsp->dma_crashcat.mapped_ptr;
    size_t cc_nz = 0;
    for (size_t i = 0; i < 65536 / 8; i++) {
        if (cc[i] != 0) cc_nz++;
    }
    fprintf(stderr, "[gsp]   crashcat_iova=0x%llx non_zero_qwords=%zu first4=[%016llx %016llx %016llx %016llx]\n",
            (unsigned long long)gsp->dma_crashcat.info.first_iova, cc_nz,
            (unsigned long long)cc[0], (unsigned long long)cc[1],
            (unsigned long long)cc[2], (unsigned long long)cc[3]);
    fprintf(stderr, "[gsp]   msgq_iova=0x%llx gsp_args_iova=0x%llx libos_args_iova=0x%llx\n",
            (unsigned long long)gsp->dma_msgq.info.first_iova,
            (unsigned long long)gsp->dma_gsp_args.info.first_iova,
            (unsigned long long)gsp->dma_libos_args.info.first_iova);
    fprintf(stderr, "[gsp]   QUEUE_HEAD=%u TAIL=%u MSGQ_HEAD=%u TAIL=%u\n",
            bar0_rd32(gsp, REG_NV_PGSP_QUEUE_HEAD(0)),
            bar0_rd32(gsp, REG_NV_PGSP_QUEUE_TAIL(0)),
            bar0_rd32(gsp, REG_NV_PGSP_MSGQ_HEAD(0)),
            bar0_rd32(gsp, REG_NV_PGSP_MSGQ_TAIL(0)));
    const char *lnames[8] = {"LOGINIT","LOGINTR","LOGRM","LOGMNOC","LOGDBG","LOGROOT","LOGRMON","LOGKRNL"};
    for (uint32_t i = 0; i < gsp->num_dma_logs && i < 8; i++) {
        const uint64_t *p = (const uint64_t *)gsp->dma_logs[i].mapped_ptr;
        size_t nq = gsp->dma_logs[i].mapped_size / 8;
        /* For radix3 buffers, data starts at page 3 (offset 0x3000) */
        size_t start = (i <= 3 || i == 6) ? (0x3000 / 8) : 0;
        size_t nz = 0;
        for (size_t k = start; k < nq; k++) if (p[k] != 0) nz++;
        fprintf(stderr, "[gsp]   %-8s iova=0x%llx data_nz=%zu put=%llu\n",
                lnames[i], (unsigned long long)gsp->dma_logs[i].info.first_iova, nz,
                (unsigned long long)p[start]);
        if (nz > 0) {
            size_t lim = (size_t)p[start] + 2;
            if (lim > 96) lim = 96;
            if (start + lim > nq) lim = nq - start;
            for (size_t k = 1; k < lim; k++) {
                fprintf(stderr, "    [%2zu] 0x%016llx\n", k, (unsigned long long)p[start + k]);
            }
        }
    }
    return -1;
}

static int msgq_send_raw(NVGPUGsp *gsp, uint8_t nvdm_type, const void *payload, uint32_t payload_size) {
    uint32_t total = GSP_MSG_HDR_SIZE + payload_size;
    if (total > GSP_MSG_ELEM_MAX) {
        fprintf(stderr, "[gsp] msgq_send_raw: message too large (%u > %u)\n", total, GSP_MSG_ELEM_MAX);
        return -1;
    }
    uint32_t n_elems = (total + gsp->tx_msg_size - 1U) / gsp->tx_msg_size;

    uint8_t *staging = (uint8_t *)calloc(n_elems, gsp->tx_msg_size);
    if (!staging) return -1;

    GspMsgQueueElementNoEnc *elem = (GspMsgQueueElementNoEnc *)staging;
    elem->mctpMagic       = MCTP_MAGIC;
    elem->mctpPayloadSize = total;
    elem->mctpHeader      = mctp_transport_hdr(1, 1, 0, 0, 0);
    elem->nvdmHeader      = mctp_nvdm_hdr(nvdm_type);
    elem->nvdmPayloadSize = payload_size;
    elem->reserved        = 0;
    if (payload_size > 0) {
        memcpy(elem->payload, payload, payload_size);
    }

    /* Never overwrite outstanding commands when the GSP stops consuming. */
    bool space = false;
    uint64_t deadline = now_ms() + 2000;
    while (now_ms() < deadline) {
        uint32_t rd = bar0_rd32(gsp, REG_NV_PGSP_QUEUE_TAIL(0));
        uint32_t used = gsp->tx_write_ptr - rd;
        if (used <= gsp->tx_msg_count && (gsp->tx_msg_count - used) >= n_elems) {
            space = true;
            break;
        }
        usleep(100);
    }

    if (!space) {
        free(staging);
        fprintf(stderr, "[gsp] TX queue timeout at head=%u\n", gsp->tx_write_ptr);
        return -1;
    }
    for (uint32_t i = 0; i < n_elems; i++) {
        uint32_t slot = (gsp->tx_write_ptr + i) % gsp->tx_msg_count;
        memcpy(gsp->tx_entries + (size_t)slot * gsp->tx_msg_size,
               staging + (size_t)i * gsp->tx_msg_size,
               gsp->tx_msg_size);
    }
    free(staging);

    __sync_synchronize();
    gsp->tx_write_ptr += n_elems;
    bar0_wr32(gsp, REG_NV_PGSP_QUEUE_HEAD(0), gsp->tx_write_ptr);
    return 0;
}

/* Receive one raw NVDM message from RX status queue. Returns 1 if got msg, 0 if empty, <0 on error. */
static int msgq_recv_raw(NVGPUGsp *gsp, uint8_t *out_nvdm_type,
                         uint8_t *out_payload, uint32_t max_payload, uint32_t *out_payload_size) {
    uint32_t wr = bar0_rd32(gsp, REG_NV_PGSP_MSGQ_HEAD(0));
    __sync_synchronize();
    uint32_t avail = wr - gsp->rx_read_ptr;
    if (avail == 0 || avail > gsp->rx_msg_count) {
        return 0;
    }

    uint32_t first_slot = gsp->rx_read_ptr % gsp->rx_msg_count;
    volatile GspMsgQueueElementNoEnc *first =
        (volatile GspMsgQueueElementNoEnc *)(gsp->rx_entries + (size_t)first_slot * gsp->rx_msg_size);

    uint32_t magic = first->mctpMagic;
    uint32_t mctp_sz = first->mctpPayloadSize;
    uint32_t nvdm_hdr = first->nvdmHeader;
    uint32_t nvdm_sz = first->nvdmPayloadSize;

    if (mctp_sz < GSP_MSG_HDR_SIZE || mctp_sz > GSP_MSG_ELEM_MAX) {
        fprintf(stderr, "[gsp] bad RX mctpPayloadSize=%u (magic=0x%x)\n", mctp_sz, magic);
        return -1;
    }

    uint32_t n_elems = (mctp_sz + gsp->rx_msg_size - 1U) / gsp->rx_msg_size;
    if (avail < n_elems) {
        return 0; /* wait for remaining elements */
    }

    if (magic == MCTP_MAGIC_SEEN) {
        /* Skip stale message */
        gsp->rx_read_ptr += n_elems;
        bar0_wr32(gsp, REG_NV_PGSP_MSGQ_TAIL(0), gsp->rx_read_ptr);
        return 0;
    }

    uint8_t *tmp = (uint8_t *)malloc((size_t)n_elems * gsp->rx_msg_size);
    if (!tmp) return -1;
    for (uint32_t i = 0; i < n_elems; i++) {
        uint32_t slot = (gsp->rx_read_ptr + i) % gsp->rx_msg_count;
        memcpy(tmp + (size_t)i * gsp->rx_msg_size,
               gsp->rx_entries + (size_t)slot * gsp->rx_msg_size,
               gsp->rx_msg_size);
    }

    first->mctpMagic = MCTP_MAGIC_SEEN;
    __sync_synchronize();
    gsp->rx_read_ptr += n_elems;
    bar0_wr32(gsp, REG_NV_PGSP_MSGQ_TAIL(0), gsp->rx_read_ptr);

    *out_nvdm_type = (uint8_t)(nvdm_hdr >> 24);
    uint32_t copy_len = nvdm_sz;
    if (copy_len > mctp_sz - GSP_MSG_HDR_SIZE) {
        copy_len = mctp_sz - GSP_MSG_HDR_SIZE;
    }
    if (copy_len > max_payload) {
        copy_len = max_payload;
    }
    if (out_payload && copy_len > 0) {
        memcpy(out_payload, tmp + GSP_MSG_HDR_SIZE, copy_len);
    }
    *out_payload_size = copy_len;
    free(tmp);
    return 1;
}

/* =========================================================================
 * NVKV Encoder & Static Info Decoder (620.85.02 GMCAPI_CMD_GSP_INIT)
 * ========================================================================= */
typedef struct NvkvWriter {
    uint64_t *buf;
    size_t idx;
    size_t cap;
} NvkvWriter;

static inline uint64_t nvkv_hdr(uint32_t op, uint32_t arr_idx, uint16_t key, uint32_t val_or_cnt) {
    return ((uint64_t)key) |
           (((uint64_t)(arr_idx & 0xFFFU)) << 16) |
           (((uint64_t)(op & 0xFU)) << 28) |
           (((uint64_t)val_or_cnt) << 32);
}

static void nvkv_u32(NvkvWriter *w, uint16_t key, uint32_t v) {
    if (w->idx < w->cap) w->buf[w->idx++] = nvkv_hdr(0 /*IMM32*/, 0, key, v);
}

static void nvkv_u64(NvkvWriter *w, uint16_t key, uint64_t v) {
    if (w->idx + 2 <= w->cap) {
        w->buf[w->idx++] = nvkv_hdr(2 /*SEQ64*/, 0, key, 1);
        w->buf[w->idx++] = v;
    }
}

static void nvkv_str8(NvkvWriter *w, uint16_t key, const char *s) {
    size_t len = strlen(s) + 1; /* include NUL */
    size_t qwords = (len + 7) / 8;
    if (w->idx + 1 + qwords <= w->cap) {
        w->buf[w->idx++] = nvkv_hdr(3 /*ARRAY8*/, 0, key, (uint32_t)len);
        memset(&w->buf[w->idx], 0, qwords * 8);
        memcpy(&w->buf[w->idx], s, len);
        w->idx += qwords;
    }
}

static size_t encode_system_info_nvkv(const NVGPUGsp *gsp, uint64_t *out, size_t cap) {
    const NVGPUDeviceInfo *di = &gsp->client->info;
    NvkvWriter w = { out, 0, cap };

    uint32_t pci_dev_id = (di->device_id << 16) | (di->vendor_id & 0xFFFFU);
    uint32_t pci_sub_id = (di->subsys_id << 16) | (di->subsys_vendor_id & 0xFFFFU);
    nvkv_u32(&w, 0x0001 /* PCI_DEVICE_ID */, pci_dev_id);
    nvkv_u32(&w, 0x0002 /* PCI_SUB_DEVICE_ID */, pci_sub_id);
    nvkv_u32(&w, 0x0003 /* PCI_REVISION_ID */, di->revision_id);

    /* BAR physical addresses */
    nvkv_u64(&w, 0x1010 /* GPU_PHYS_ADDR (BAR0) */, di->bars[0].phys_addr);
    nvkv_u64(&w, 0x1011 /* GPU_PHYS_FB_ADDR (BAR1) */, di->bars[1].phys_addr);
    nvkv_u64(&w, 0x1012 /* GPU_PHYS_INST_ADDR (BAR2/3) */, di->bars[2].phys_addr);
    nvkv_u64(&w, 0x1013 /* GPU_PHYS_IO_ADDR */, 0);

    uint64_t dbdf = ((uint64_t)di->pci_bus << 8) | ((uint64_t)di->pci_device << 3) | di->pci_function;
    nvkv_u64(&w, 0x1020 /* NV_DOMAIN_BUS_DEVICE_FUNC */, dbdf);

    nvkv_u32(&w, 0x0070 /* HOST_ARCH */, 4 /* AARCH64 */);
    nvkv_u32(&w, 0x0071 /* HOST_OS_TYPE */, 1 /* UNIX */);
    nvkv_u32(&w, 0x0010 /* PCI_CONFIG_MIRROR_BASE */, 0x00092000U); /* NV_EP_PCFGM */
    nvkv_u32(&w, 0x0011 /* PCI_CONFIG_MIRROR_SIZE */, 0x00001000U); /* 4 KB */
    nvkv_u32(&w, 0x0031 /* CHIPSET_L1SS_ENABLE */, 0);

    uint32_t link_cap = 0, dev_ctl2 = 0;
    nvgpu_cfg_read(gsp->client, 0x6C, 4, &link_cap);
    nvgpu_cfg_read(gsp->client, 0x88, 2, &dev_ctl2);
    nvkv_u32(&w, 0x0050 /* PCIE_POWER_CONTROL_VALUE */, 0);
    nvkv_u32(&w, 0x0051 /* PF0_DEVICE_CONTROL2_REG */, dev_ctl2);
    nvkv_u32(&w, 0x0052 /* PCIE_LINK_CAP */, link_cap);

    nvkv_u64(&w, 0x1030 /* PCIE_ATOMICS_OP_MASK */, 0);
    nvkv_u32(&w, 0x0020 /* PCIE_ATOMICS_CPL_DEV_CAP_MASK */, 0);

    if (gsp->dma_notify_op.info.first_iova) {
        nvkv_u64(&w, 0x1022 /* NOTIFY_OP_SHARED_SURF_PHYS_ADDR */, gsp->dma_notify_op.info.first_iova);
    }

    nvkv_u64(&w, 0x1031 /* CONSOLE_MEM_SIZE */, 0);
    nvkv_u64(&w, 0x1032 /* MAX_USER_VA */, (1ULL << 48));
    nvkv_u32(&w, 0x0078 /* HOST_PAGE_SIZE */, 4096);

    nvkv_u32(&w, 0x00A0 /* DEFAULT_TIMEOUT_US_VGPU */, 1800000);
    nvkv_u32(&w, 0x00A1 /* DEFAULT_TIMEOUT_US_GRAPHICS_MODE */, 4000000);
    nvkv_u32(&w, 0x00A2 /* DEFAULT_TIMEOUT_US_COMPUTE_MODE */, 30000000);

    nvkv_u32(&w, 0x0040 /* HYPERVISOR_TYPE */, 0);
    nvkv_u32(&w, 0x0041 /* VIRTUAL_CONFIG_BITS */, 0);
    nvkv_u32(&w, 0x0080 /* VF_TOTAL_VFS */, 0);
    nvkv_u32(&w, 0x0081 /* VF_FIRST_VF_OFFSET */, 0);
    nvkv_u64(&w, 0x1040 /* SYS_TIMER_OFFSET_NS */, 0);

    uint64_t pcie_flags = (1ULL << 0) /* GPU_BEHIND_BRIDGE */ | (1ULL << 1) /* FLR_SUPPORTED */;
    uint64_t platform_flags = 0;
    uint64_t feature_flags = (1ULL << 8) /* DEFAULT_CHANNEL_INTERLEAVED_SCHED */;
    uint64_t vf_flags = 0;
    nvkv_u64(&w, 0x1000 /* PCIE_FLAGS */, pcie_flags);
    nvkv_u64(&w, 0x1001 /* PLATFORM_FLAGS */, platform_flags);
    nvkv_u64(&w, 0x1002 /* FEATURE_FLAGS */, feature_flags);
    nvkv_u64(&w, 0x1003 /* VF_FLAGS */, vf_flags);

    nvkv_str8(&w, 0x1100 /* KERNEL_DRIVER_NAME */, "NVRM");
    nvkv_str8(&w, 0x1101 /* KERNEL_DRIVER_VERSION_STRING */, "620.85.02");
    nvkv_u32(&w, 0x1102 /* KERNEL_DRIVER_CHANGELIST */, 39540525U);
    nvkv_u32(&w, 0x1110 /* UNSTABLE_INTERFACE_SUPPORT */, 0x3U /* RPC | EVENTS */);

    return w.idx;
}

static void apply_static_kv32(NVGPUGspStaticInfo *si, uint16_t key, uint32_t idx, uint32_t v) {
    switch (key) {
        case 0x0001: si->sku_board_id = v; break;
        case 0x0010: si->num_fb_regions = (v > NVGPU_MAX_FB_REGIONS) ? NVGPU_MAX_FB_REGIONS : v; break;
        case 0x0011: if (idx < NVGPU_MAX_FB_REGIONS) si->fb_regions[idx].performance = v; break;
        case 0x0012: if (idx < NVGPU_MAX_FB_REGIONS) si->fb_regions[idx].flags = v; break;
        case 0x0013: if (idx < NVGPU_MAX_FB_REGIONS) si->fb_regions[idx].tag = v; break;
        case 0x0052: si->vbios_revision = v; break;
        case 0x0053: si->vbios_oem_revision = v; break;
        case 0x0500: si->num_engines = v; break;
        case 0x0FF0: si->internal_client_handle = v; break;
        case 0x0FF1: si->internal_device_handle = v; break;
        case 0x0FF2: si->internal_subdevice_handle = v; break;
        default: break;
    }
}

static void apply_static_kv64(NVGPUGspStaticInfo *si, uint16_t key, uint32_t idx, uint64_t v) {
    switch (key) {
        case 0x1010: si->fb_length = v; break;
        case 0x1011: if (idx < NVGPU_MAX_FB_REGIONS) si->fb_regions[idx].base = v; break;
        case 0x1012: if (idx < NVGPU_MAX_FB_REGIONS) si->fb_regions[idx].limit = v; break;
        case 0x1013: if (idx < NVGPU_MAX_FB_REGIONS) si->fb_regions[idx].reserved = v; break;
        case 0x1020: si->bar1_pde_base = v; break;
        case 0x1021: si->bar2_pde_base = v; break;
        case 0x1080: si->non_wpr_heap_offset = v; break;
        case 0x1081: si->frts_offset = v; break;
        default: break;
    }
}

static void decode_static_info_nvkv(NVGPUGspStaticInfo *si, const uint64_t *kv, size_t count) {
    memset(si, 0, sizeof(*si));
    size_t i = 0;
    while (i < count) {
        uint64_t ins = kv[i++];
        uint16_t key = (uint16_t)(ins & 0xFFFFU);
        uint32_t idx = (uint32_t)((ins >> 16) & 0xFFFU);
        uint32_t op  = (uint32_t)((ins >> 28) & 0xFU);
        uint32_t val = (uint32_t)(ins >> 32);

        if (op == 0 /* IMM32 */) {
            apply_static_kv32(si, key, idx, val);
        } else if (op == 1 /* SEQ32 */) {
            size_t qwords = (val + 1U) / 2U;
            if (i + qwords > count) break;
            const uint32_t *p32 = (const uint32_t *)&kv[i];
            for (uint32_t k = 0; k < val; k++) {
                apply_static_kv32(si, (uint16_t)(key + k), idx, p32[k]);
            }
            i += qwords;
        } else if (op == 2 /* SEQ64 */) {
            if (i + val > count) break;
            for (uint32_t k = 0; k < val; k++) {
                apply_static_kv64(si, (uint16_t)(key + k), idx, kv[i + k]);
            }
            i += val;
        } else if (op == 3 /* ARRAY8 */) {
            size_t qwords = (val + 7U) / 8U;
            if (i + qwords > count) break;
            const char *s = (const char *)&kv[i];
            if (key == 0x2000) {
                size_t n = val < sizeof(si->gpu_name) - 1 ? val : sizeof(si->gpu_name) - 1;
                memcpy(si->gpu_name, s, n);
                si->gpu_name[n] = '\0';
            } else if (key == 0x2001) {
                size_t n = val < sizeof(si->gpu_short_name) - 1 ? val : sizeof(si->gpu_short_name) - 1;
                memcpy(si->gpu_short_name, s, n);
                si->gpu_short_name[n] = '\0';
            } else if (key == 0x2003) {
                size_t n = val < sizeof(si->chip_sku) - 1 ? val : sizeof(si->chip_sku) - 1;
                memcpy(si->chip_sku, s, n);
                si->chip_sku[n] = '\0';
            }
            i += qwords;
        } else if (op == 4 /* ARRAY32 */) {
            size_t qwords = (val + 1U) / 2U;
            if (i + qwords > count) break;
            i += qwords;
        } else if (op == 5 /* ARRAY64 */) {
            if (i + val > count) break;
            i += val;
        } else {
            break;
        }
    }
}

/* =========================================================================
 * Public RPC Functions
 * ========================================================================= */
int nvgpu_gsp_gmcapi(NVGPUGsp *gsp,
                     uint32_t command,
                     const void *in_buf, uint32_t in_size,
                     void *out_buf, uint32_t max_out_size,
                     uint32_t *out_size, uint32_t *out_nv_status,
                     uint32_t timeout_ms) {
    uint32_t req_len = (uint32_t)sizeof(GmcapiHeader) + in_size;
    uint8_t *req = (uint8_t *)calloc(1, req_len);
    if (!req) return -1;

    uint64_t seq = gsp->gmc_seq++;
    GmcapiHeader *hdr = (GmcapiHeader *)req;
    hdr->command  = command;
    hdr->size     = in_size;
    hdr->sequence = seq;
    hdr->param    = max_out_size;
    if (in_size > 0 && in_buf) {
        memcpy(hdr->data, in_buf, in_size);
    }

    int rc = msgq_send_raw(gsp, NVDM_TYPE_GMCAPI, req, req_len);
    free(req);
    if (rc != 0) return rc;

    if (timeout_ms == 0) {
        /* Fire-and-forget */
        if (out_size) *out_size = 0;
        if (out_nv_status) *out_nv_status = 0;
        return 0;
    }

    uint8_t *rx_buf = (uint8_t *)malloc(GSP_MSG_ELEM_MAX);
    if (!rx_buf) return -1;

    uint64_t deadline = now_ms() + timeout_ms;
    while (now_ms() < deadline) {
        uint8_t nvdm_type = 0;
        uint32_t rx_sz = 0;
        int got = msgq_recv_raw(gsp, &nvdm_type, rx_buf, GSP_MSG_ELEM_MAX, &rx_sz);
        if (got < 0) {
            free(rx_buf);
            return -1;
        }
        if (got == 0) {
            usleep(200);
            continue;
        }
        if (nvdm_type == NVDM_TYPE_GMCAPI && rx_sz >= sizeof(GmcapiHeader)) {
            const GmcapiHeader *rh = (const GmcapiHeader *)rx_buf;
            uint32_t rcmd = rh->command & GMCAPI_HEADER_CMD_ID_MASK;
            bool is_resp = (rh->command & GMCAPI_HEADER_CMD_FLAG_RESPONSE) != 0;
            if (is_resp && rcmd == command && rh->sequence == seq) {
                uint32_t copy_sz = rh->size;
                if (copy_sz > rx_sz - sizeof(GmcapiHeader)) {
                    copy_sz = rx_sz - (uint32_t)sizeof(GmcapiHeader);
                }
                if (copy_sz > max_out_size) copy_sz = max_out_size;
                if (out_buf && copy_sz > 0) {
                    memcpy(out_buf, rh->data, copy_sz);
                }
                if (out_size) *out_size = copy_sz;
                if (out_nv_status) *out_nv_status = rh->param;
                free(rx_buf);
                return 0;
            }
            printf("[gsp] async GMCAPI event: cmd=0x%08x seq=%llu size=%u\n",
                   rh->command, (unsigned long long)rh->sequence, rh->size);
        } else if (nvdm_type == NVDM_TYPE_RM_RPC && rx_sz >= sizeof(RpcMessageHeaderV03)) {
            const RpcMessageHeaderV03 *rh = (const RpcMessageHeaderV03 *)rx_buf;
            /* Silence routine boot LOCKDOWN_NOTICE (4124) & UCODE_LIBOS_PRINT (4108) */
            if (rh->function != 4124U && rh->function != 4108U) {
                printf("[gsp] async RM_RPC event: func=%u (0x%x) len=%u rx_sz=%u status=0x%x\n",
                       rh->function, rh->function, rh->length, rx_sz, rh->rpc_result);
            }
        } else {
            printf("[gsp] unexpected RX msg: nvdm_type=0x%02x rx_sz=%u\n", nvdm_type, rx_sz);
        }
    }

    free(rx_buf);
    fprintf(stderr, "[gsp] timeout waiting for GMCAPI cmd=0x%08x seq=%llu\n",
            command, (unsigned long long)seq);
    fprintf(stderr, "[gsp]   CPUCTL=0x%08x MBOX0=0x%08x MBOX1=0x%08x HWCFG2=0x%08x\n",
            bar0_rd32(gsp, REG_NV_PGSP_RISCV_CPUCTL),
            bar0_rd32(gsp, REG_NV_PGSP_FALCON_MAILBOX0),
            bar0_rd32(gsp, REG_NV_PGSP_FALCON_MAILBOX1),
            bar0_rd32(gsp, REG_NV_PGSP_FALCON_HWCFG2));
    fprintf(stderr, "[gsp]   QUEUE_HEAD=%u TAIL=%u MSGQ_HEAD=%u TAIL=%u (rx_read_ptr=%u)\n",
            bar0_rd32(gsp, REG_NV_PGSP_QUEUE_HEAD(0)),
            bar0_rd32(gsp, REG_NV_PGSP_QUEUE_TAIL(0)),
            bar0_rd32(gsp, REG_NV_PGSP_MSGQ_HEAD(0)),
            bar0_rd32(gsp, REG_NV_PGSP_MSGQ_TAIL(0)),
            gsp->rx_read_ptr);
    for (uint32_t g = 0; g < 4; g++) {
        uint32_t base = 0x00110180U + g * 16U;
        fprintf(stderr, "[gsp]   SCRATCH_GRP_%u: %08x %08x %08x %08x\n", g,
                bar0_rd32(gsp, base), bar0_rd32(gsp, base + 4),
                bar0_rd32(gsp, base + 8), bar0_rd32(gsp, base + 12));
    }
    const uint64_t *cc = (const uint64_t *)gsp->dma_crashcat.mapped_ptr;
    size_t cc_nz = 0;
    for (size_t i = 0; i < 65536 / 8; i++) if (cc[i] != 0) cc_nz++;
    fprintf(stderr, "[gsp]   crashcat non_zero_qwords=%zu first4=[%016llx %016llx %016llx %016llx]\n",
            cc_nz, (unsigned long long)cc[0], (unsigned long long)cc[1],
            (unsigned long long)cc[2], (unsigned long long)cc[3]);
    const char *lnames[8] = {"LOGINIT","LOGINTR","LOGRM","LOGMNOC","LOGDBG","LOGROOT","LOGRMON","LOGKRNL"};
    for (uint32_t i = 0; i < gsp->num_dma_logs && i < 8; i++) {
        const uint64_t *p = (const uint64_t *)gsp->dma_logs[i].mapped_ptr;
        size_t nq = gsp->dma_logs[i].mapped_size / 8;
        size_t start = (i <= 3 || i == 6) ? (0x3000 / 8) : 0;
        size_t nz = 0;
        for (size_t k = start; k < nq; k++) if (p[k] != 0) nz++;
        fprintf(stderr, "[gsp]   %-8s put=%llu data_nz=%zu\n", lnames[i], (unsigned long long)p[start], nz);
        if (i == 0 || i == 2) {
            const char *dump_dir = getenv("NVGPU_LOG_DUMP_DIR");
            if (!dump_dir || !dump_dir[0]) dump_dir = "/tmp";
            char lpath[256];
            snprintf(lpath, sizeof(lpath), "%s/nvgpu_%s.bin", dump_dir, lnames[i]);
            FILE *lf = fopen(lpath, "wb");
            if (lf) {
                fwrite(&p[start], 1, 0x10000, lf);
                fclose(lf);
                fprintf(stderr, "[gsp]   saved %s -> %s\n", lnames[i], lpath);
            }
        }
    }
    return -1;
}

static void gsp_log_async_event(uint8_t nvdm_type, const uint8_t *rx_buf,
                                uint32_t rx_sz, bool include_routine) {
    if (nvdm_type == NVDM_TYPE_RM_RPC && rx_sz >= sizeof(RpcMessageHeaderV03)) {
        const RpcMessageHeaderV03 *rh = (const RpcMessageHeaderV03 *)rx_buf;
        if (!include_routine && (rh->function == 4124U || rh->function == 4108U))
            return;
        fprintf(stderr, "[gsp-event] RM_RPC func=%u (0x%x) len=%u res=0x%x seq=%u\n",
                rh->function, rh->function, rh->length, rh->rpc_result, rh->sequence);
        uint32_t pay = (rx_sz > sizeof(RpcMessageHeaderV03))
                       ? (rx_sz - (uint32_t)sizeof(RpcMessageHeaderV03)) : 0U;
        const uint32_t *w = (const uint32_t *)rh->data;
        uint32_t nw = pay / 4U;
        uint32_t show_nw = nw > 32U ? 32U : nw;
        if (show_nw > 0) {
            fprintf(stderr, "            words:");
            for (uint32_t k = 0; k < show_nw; k++) fprintf(stderr, " 0x%08x", w[k]);
            fprintf(stderr, "\n");
        }
        /* Scan entire payload for NVDEC/NVENC error codes (0x30000000..0x3000ffff) or Falcon mailbox info */
        for (uint32_t k = 0; k < nw; k++) {
            if ((w[k] & 0xFFFF0000U) == 0x30000000U) {
                fprintf(stderr, "            [rc-err] word[%u] (off=0x%x): 0x%08x\n", k, k * 4U, w[k]);
            }
        }
        /* Print any printable ASCII runs (>= 8 chars) anywhere in the payload */
        uint32_t run = 0;
        for (uint32_t k = 0; k <= pay; k++) {
            bool ok = (k < pay) && (rh->data[k] >= 0x20 && rh->data[k] < 0x7f);
            if (ok) {
                run++;
            } else {
                if (run >= 8) {
                    fprintf(stderr, "            ascii[0x%x]: \"%.*s\"\n", k - run, (int)run, (const char *)(rh->data + k - run));
                }
                run = 0;
            }
        }
    } else {
        fprintf(stderr, "[gsp-event] nvdm_type=0x%02x rx_sz=%u\n", nvdm_type, rx_sz);
    }
    fflush(stderr);
}

int nvgpu_gsp_rm_rpc(NVGPUGsp *gsp,
                     uint32_t function,
                     const void *in_payload, uint32_t in_len,
                     void *out_payload, uint32_t max_out_len,
                     uint32_t *out_len, uint32_t *out_rpc_result,
                     uint32_t timeout_ms) {
    uint32_t total = (uint32_t)sizeof(RpcMessageHeaderV03) + in_len;
    uint8_t *req = (uint8_t *)calloc(1, total);
    if (!req) return -1;

    uint32_t seq = gsp->rpc_seq++;
    RpcMessageHeaderV03 *hdr = (RpcMessageHeaderV03 *)req;
    hdr->header_version     = RM_RPC_HDR_VERSION;
    hdr->signature          = RM_RPC_SIGNATURE;
    hdr->length             = total;
    hdr->function           = function;
    hdr->rpc_result         = RM_RPC_RESULT_PENDING;
    hdr->rpc_result_private = RM_RPC_RESULT_PENDING;
    hdr->sequence           = seq;
    if (in_len > 0 && in_payload) {
        memcpy(hdr->data, in_payload, in_len);
    }

    int rc = msgq_send_raw(gsp, NVDM_TYPE_RM_RPC, req, total);
    free(req);
    if (rc != 0) return rc;

    uint8_t *rx_buf = (uint8_t *)malloc(GSP_MSG_ELEM_MAX);
    if (!rx_buf) return -1;

    uint64_t deadline = now_ms() + timeout_ms;
    while (now_ms() < deadline) {
        uint8_t nvdm_type = 0;
        uint32_t rx_sz = 0;
        int got = msgq_recv_raw(gsp, &nvdm_type, rx_buf, GSP_MSG_ELEM_MAX, &rx_sz);
        if (got < 0) {
            free(rx_buf);
            return -1;
        }
        if (got == 0) {
            usleep(200);
            continue;
        }
        if (nvdm_type == NVDM_TYPE_RM_RPC && rx_sz >= sizeof(RpcMessageHeaderV03)) {
            const RpcMessageHeaderV03 *rh = (const RpcMessageHeaderV03 *)rx_buf;
            if (rh->function == function) {
                uint32_t pay = (rh->length > sizeof(RpcMessageHeaderV03))
                               ? (rh->length - (uint32_t)sizeof(RpcMessageHeaderV03)) : 0;
                uint32_t avail_pay = (rx_sz > sizeof(RpcMessageHeaderV03))
                                     ? (rx_sz - (uint32_t)sizeof(RpcMessageHeaderV03)) : 0;
                uint32_t copied = (avail_pay < max_out_len) ? avail_pay : max_out_len;
                if (out_payload && copied > 0) {
                    memcpy(out_payload, rh->data, copied);
                }
                /* Drain continuation records if payload spans multiple queue messages */
                uint32_t total_got = avail_pay;
                while (total_got < pay && now_ms() < deadline) {
                    uint8_t ct = 0;
                    uint32_t csz = 0;
                    int cg = msgq_recv_raw(gsp, &ct, rx_buf, GSP_MSG_ELEM_MAX, &csz);
                    if (cg <= 0) { usleep(100); continue; }
                    if (ct == NVDM_TYPE_RM_RPC && csz >= sizeof(RpcMessageHeaderV03)) {
                        const RpcMessageHeaderV03 *ch = (const RpcMessageHeaderV03 *)rx_buf;
                        if (ch->function == RM_RPC_FUNC_CONTINUATION_RECORD) {
                            uint32_t cpay = csz - (uint32_t)sizeof(RpcMessageHeaderV03);
                            if (out_payload && total_got < max_out_len) {
                                uint32_t rem = max_out_len - total_got;
                                uint32_t n = cpay < rem ? cpay : rem;
                                memcpy((uint8_t *)out_payload + total_got, ch->data, n);
                            }
                            total_got += cpay;
                        }
                    }
                }
                if (out_len) *out_len = (total_got < max_out_len) ? total_got : max_out_len;
                if (out_rpc_result) *out_rpc_result = rh->rpc_result;
                free(rx_buf);
                return 0;
            }
            gsp_log_async_event(nvdm_type, rx_buf, rx_sz, false);
        } else {
            gsp_log_async_event(nvdm_type, rx_buf, rx_sz, false);
        }
    }

    free(rx_buf);
    fprintf(stderr, "[gsp] timeout waiting for RM_RPC func=%u (QH=%u QT=%u MH=%u MT=%u CPUCTL=0x%x)\n",
            function,
            bar0_rd32(gsp, REG_NV_PGSP_QUEUE_HEAD(0)),
            bar0_rd32(gsp, REG_NV_PGSP_QUEUE_TAIL(0)),
            bar0_rd32(gsp, REG_NV_PGSP_MSGQ_HEAD(0)),
            bar0_rd32(gsp, REG_NV_PGSP_MSGQ_TAIL(0)),
            bar0_rd32(gsp, REG_NV_PGSP_RISCV_CPUCTL));
    return -1;
}

void nvgpu_gsp_drain_events(NVGPUGsp *gsp) {
    if (!gsp || !gsp->rx_linked) return;
    uint8_t *rx_buf = (uint8_t *)malloc(GSP_MSG_ELEM_MAX);
    if (!rx_buf) return;
    for (int i = 0; i < 64; i++) {
        uint8_t nvdm_type = 0;
        uint32_t rx_sz = 0;
        int got = msgq_recv_raw(gsp, &nvdm_type, rx_buf, GSP_MSG_ELEM_MAX, &rx_sz);
        if (got <= 0) break;
        gsp_log_async_event(nvdm_type, rx_buf, rx_sz, true);
    }
    free(rx_buf);
}

void nvgpu_gsp_dump_logs(NVGPUGsp *gsp, const char *tag) {
    if (!gsp) return;
    static bool dumped = false;
    const char *lbl = tag ? tag : "fault";
    if (gsp->bar0) {
        fprintf(stderr,
                "[gsp-log] (%s) MSGQ_HEAD=%u TAIL=%u rx_read=%u QUEUE_HEAD=%u TAIL=%u CPUCTL=0x%08x\n",
                lbl,
                bar0_rd32(gsp, REG_NV_PGSP_MSGQ_HEAD(0)),
                bar0_rd32(gsp, REG_NV_PGSP_MSGQ_TAIL(0)),
                gsp->rx_read_ptr,
                bar0_rd32(gsp, REG_NV_PGSP_QUEUE_HEAD(0)),
                bar0_rd32(gsp, REG_NV_PGSP_QUEUE_TAIL(0)),
                bar0_rd32(gsp, REG_NV_PGSP_RISCV_CPUCTL));
    }
    const char *lnames[8] = {"LOGINIT","LOGINTR","LOGRM","LOGMNOC","LOGDBG","LOGROOT","LOGRMON","LOGKRNL"};
    uint32_t n = gsp->num_dma_logs < 8U ? gsp->num_dma_logs : 8U;
    for (uint32_t i = 0; i < n; i++) {
        if (!gsp->dma_logs[i].mapped_ptr || gsp->dma_logs[i].mapped_size < 0x1000)
            continue;
        const size_t sz = gsp->dma_logs[i].mapped_size;
        const size_t start = ((i <= 3 || i == 6) && sz > 0x3000) ? (0x3000 / 8) : 0;
        const uint64_t *p = (const uint64_t *)gsp->dma_logs[i].mapped_ptr;
        if (i == 1 || i == 2 || i == 4) {
            fprintf(stderr, "[gsp-log] (%s) %-8s put=%llu mapped=%zu\n",
                    lbl, lnames[i], (unsigned long long)p[start], sz);
        }
        if (!dumped && (i == 1 || i == 2)) {
            char lpath[128];
            snprintf(lpath, sizeof(lpath), "/tmp/nvgpu_fault_%s.bin", lnames[i]);
            FILE *lf = fopen(lpath, "wb");
            if (lf) {
                fwrite(gsp->dma_logs[i].mapped_ptr, 1, sz, lf);
                fclose(lf);
                fprintf(stderr, "[gsp-log] (%s) saved %s (%zu B) -> %s\n", lbl, lnames[i], sz, lpath);
            }
        }
    }
    dumped = true;
    fflush(stderr);
}

/* =========================================================================
 * Main Blackwell GB205/GB202 Cold-Boot Sequence
 * ========================================================================= */
/*
 * CRITICAL (Apple Silicon DART safety):
 * Clear PCIe Command Bus Master Enable (bit 2) so the GPU endpoint is hardware-
 * prohibited from issuing ANY upstream PCIe Memory Read/Write or MSI/MSI-X TLP,
 * serialize via config-space readback across the USB4 bridges, and wait 25 ms
 * for any in-flight upstream TLPs in the USB4 tunnel to drain completely before
 * IODARTMapper unmaps any DART IOVA pages.
 */
static bool pci_quiesce_bus_master(NVGPUClient *client) {
    if (!client) return false;
    nvgpu_set_bus_control(client, /* mem_en */ true, /* bus_master_en */ false);
    uint32_t pci_cmd = 0xFFFFU;
    int rc = nvgpu_cfg_read(client, 0x04U, 2U, &pci_cmd);
    if (!rc && (pci_cmd & 0xffffU) != 0xffffU && (pci_cmd & 4U)) {
        nvgpu_cfg_write(client, 0x04U, 2U, pci_cmd & ~4U);
        rc = nvgpu_cfg_read(client, 0x04U, 2U, &pci_cmd);
    }
    usleep(25000);
    return !rc && !(pci_cmd & 4U);
}

static void free_all_dma(NVGPUGsp *gsp) {
    NVGPUDMABuffer *list[] = {
        &gsp->dma_fmc_image, &gsp->dma_boot_image, &gsp->dma_signature,
        &gsp->dma_fw_radix3, &gsp->dma_ucodes_radix3, &gsp->dma_frts_sysmem,
        &gsp->dma_wpr_meta, &gsp->dma_fmc_boot_params, &gsp->dma_libos_args,
        &gsp->dma_gsp_args, &gsp->dma_msgq, &gsp->dma_crashcat,
        &gsp->dma_notify_op, &gsp->dma_rm_state_mon, &gsp->dma_sysmem_flush
    };
    for (size_t i = 0; i < sizeof(list) / sizeof(list[0]); i++) {
        if (list[i]->mapped_ptr || list[i]->info.size > 0) {
            nvgpu_dma_free(gsp->client, list[i]);
        }
    }
    for (uint32_t i = 0; i < gsp->num_dma_logs && i < 8; i++) {
        if (gsp->dma_logs[i].mapped_ptr || gsp->dma_logs[i].info.size > 0) {
            nvgpu_dma_free(gsp->client, &gsp->dma_logs[i]);
        }
    }
    gsp->num_dma_logs = 0;
}

int nvgpu_gsp_boot(NVGPUGsp *gsp, NVGPUClient *client, const char *fw_dir) {
    if (!gsp || !client || client->info.vendor_id != 0x10de ||
        !nvgpu_is_blackwell_gb20x_device(client->info.device_id)) {
        fprintf(stderr, "[gsp] Unsupported device %04x:%04x (expected Blackwell GB20x)\n",
                client ? client->info.vendor_id : 0U,
                client ? client->info.device_id : 0U);
        return -1;
    }
    memset(gsp, 0, sizeof(*gsp));
    gsp->client = client;

    void *b0 = NULL;
    size_t b0_sz = 0;
    if (nvgpu_map_bar(client, 0, false, &b0, &b0_sz) != 0) {
        fprintf(stderr, "[gsp] failed to map BAR0\n");
        return -1;
    }
    gsp->bar0 = (volatile uint8_t *)b0;
    gsp->bar0_size = b0_sz;

    /* Ensure Memory Space is enabled for BAR0 MMIO inspection */
    nvgpu_set_bus_control(client, /* mem_en */ true, /* bus_master_en */ false);

    uint32_t boot0 = bar0_rd32(gsp, REG_NV_PMC_BOOT_0);
    uint32_t boot42 = bar0_rd32(gsp, REG_NV_PMC_BOOT_42);
    printf("[gsp] GPU BOOT_0=0x%08x BOOT_42=0x%08x\n", boot0, boot42);

    /* Step 1: Wait for FSP boot complete (0xFF in NV_THERM_I2CS_SCRATCH) */
    uint32_t fsp_status = 0;
    uint64_t fsp_dl = now_ms() + 5000;
    while (now_ms() < fsp_dl) {
        fsp_status = bar0_rd32(gsp, REG_NV_THERM_I2CS_SCRATCH_GB202);
        if (fsp_status == 0xFFU) break;
        usleep(10000);
    }
    uint32_t fsp_ver    = bar0_rd32(gsp, REG_NV_PFSP_COMMON_SCRATCH_3(1)) & 0xFFFU;
    printf("[gsp] FSP boot status=0x%08x (expect 0xFF), FSP ucode v%u.%u\n",
           fsp_status, (fsp_ver >> 8) & 0xFU, fsp_ver & 0xFFU);
    if (fsp_status != 0xFFU) {
        fprintf(stderr, "[gsp] FSP not ready! Try PCIe reset or check GPU power.\n");
        return -1;
    }

    uint32_t wpr2_lo = bar0_rd32(gsp, REG_NV_PFB_PRI_MMU_WPR2_LO);
    uint32_t wpr2_hi = bar0_rd32(gsp, REG_NV_PFB_PRI_MMU_WPR2_HI);
    if (wpr2_hi > wpr2_lo) {
        printf("[gsp] WPR2 is already up (lo=0x%x hi=0x%x) — issuing PCIe FLR for clean cold boot...\n",
               wpr2_lo, wpr2_hi);
        if (nvgpu_reset(client, NVGPU_RESET_FLR) != 0) {
            fprintf(stderr, "[gsp] PCIe FLR failed!\n");
            return -1;
        }
        usleep(100000);
        fsp_status = 0;
        fsp_dl = now_ms() + 5000;
        while (now_ms() < fsp_dl) {
            fsp_status = bar0_rd32(gsp, REG_NV_THERM_I2CS_SCRATCH_GB202);
            if (fsp_status == 0xFFU) break;
            usleep(10000);
        }
        printf("[gsp] Post-FLR FSP boot status=0x%08x\n", fsp_status);
        if (fsp_status != 0xFFU) return -1;
    }

    /* Step 2: Load all firmware files from fw_dir */
    bool gsp_launched = false;
    char path[512];
    size_t fmc_sz = 0, hash_sz = 0, sig_sz = 0, pkey_sz = 0;
    size_t boot_img_sz = 0, boot_desc_sz = 0, gsp_elf_sz = 0, ucodes_sz = 0;

    snprintf(path, sizeof(path), "%s/gb202_fmc_image.bin", fw_dir);
    uint8_t *fmc_img = read_file_all(path, &fmc_sz);
    snprintf(path, sizeof(path), "%s/gb202_fmc_hash.bin", fw_dir);
    uint8_t *fmc_hash = read_file_all(path, &hash_sz);
    snprintf(path, sizeof(path), "%s/gb202_fmc_sig.bin", fw_dir);
    uint8_t *fmc_sig = read_file_all(path, &sig_sz);
    snprintf(path, sizeof(path), "%s/gb202_fmc_pkey.bin", fw_dir);
    uint8_t *fmc_pkey = read_file_all(path, &pkey_sz);
    snprintf(path, sizeof(path), "%s/gb202_boot_image.bin", fw_dir);
    uint8_t *boot_img = read_file_all(path, &boot_img_sz);
    snprintf(path, sizeof(path), "%s/gb202_boot_desc.bin", fw_dir);
    uint8_t *boot_desc_raw = read_file_all(path, &boot_desc_sz);
    snprintf(path, sizeof(path), "%s/gsp_ga10x.bin", fw_dir);
    uint8_t *gsp_elf = read_file_all(path, &gsp_elf_sz);
    snprintf(path, sizeof(path), "%s/ucodes_ga10x.bin", fw_dir);
    uint8_t *ucodes_bin = read_file_all(path, &ucodes_sz);

    if (!fmc_img || !fmc_hash || !fmc_sig || !fmc_pkey ||
        !boot_img || !boot_desc_raw || !gsp_elf || !ucodes_bin) {
        fprintf(stderr, "[gsp] missing required firmware file(s) in %s\n", fw_dir);
        goto fail_files;
    }

    const uint8_t *fw_image_data = NULL, *fw_sig_data = NULL;
    size_t fw_image_sz = 0, fw_sig_sz = 0;
    if (!elf64_find_section(gsp_elf, gsp_elf_sz, ".fwimage", &fw_image_data, &fw_image_sz) ||
        !elf64_find_section(gsp_elf, gsp_elf_sz, ".fwsignature_gb20x", &fw_sig_data, &fw_sig_sz)) {
        fprintf(stderr, "[gsp] failed to find .fwimage or .fwsignature_gb20x in gsp_ga10x.bin\n");
        goto fail_files;
    }
    printf("[gsp] loaded firmware: .fwimage=%zu B, .fwsignature_gb20x=%zu B, ucodes=%zu B\n",
           fw_image_sz, fw_sig_sz, ucodes_sz);

    RmRiscvUcodeDesc boot_desc;
    memcpy(&boot_desc, boot_desc_raw, sizeof(boot_desc));

    /* Step 3: Allocate & populate pinned DART DMA buffers */
    if (alloc_dma_zero(client, align_up(fmc_sz, 4096), &gsp->dma_fmc_image) != 0) goto fail_files;
    memcpy(gsp->dma_fmc_image.mapped_ptr, fmc_img, fmc_sz);

    if (alloc_dma_zero(client, align_up(boot_img_sz, 4096), &gsp->dma_boot_image) != 0) goto fail_files;
    memcpy(gsp->dma_boot_image.mapped_ptr, boot_img, boot_img_sz);

    if (alloc_dma_zero(client, align_up(fw_sig_sz, 4096), &gsp->dma_signature) != 0) goto fail_files;
    memcpy(gsp->dma_signature.mapped_ptr, fw_sig_data, fw_sig_sz);

    if (build_radix3_dma(client, fw_image_data, fw_image_sz, &gsp->dma_fw_radix3) != 0) goto fail_files;
    if (build_radix3_dma(client, ucodes_bin, ucodes_sz, &gsp->dma_ucodes_radix3) != 0) goto fail_files;

    const uint32_t frts_size = 0x100000U; /* 1 MB */
    if (alloc_dma_zero(client, frts_size, &gsp->dma_frts_sysmem) != 0) goto fail_files;
    if (alloc_dma_zero(client, 4096, &gsp->dma_wpr_meta) != 0) goto fail_files;
    if (alloc_dma_zero(client, 4096, &gsp->dma_fmc_boot_params) != 0) goto fail_files;
    if (alloc_dma_zero(client, 4096, &gsp->dma_libos_args) != 0) goto fail_files;
    if (alloc_dma_zero(client, 4096, &gsp->dma_gsp_args) != 0) goto fail_files;
    if (alloc_dma_zero(client, 65536, &gsp->dma_crashcat) != 0) goto fail_files;
    if (alloc_dma_zero(client, 4096, &gsp->dma_notify_op) != 0) goto fail_files;
    if (alloc_dma_zero(client, 4096, &gsp->dma_rm_state_mon) != 0) goto fail_files;
    if (alloc_dma_zero(client, 4096, &gsp->dma_sysmem_flush) != 0) goto fail_files;

    /* Program Blackwell FBHUB PCIe sysmem flush buffer before booting GSP-RM
     * (matches kmemsysInitFlushSysmemBuffer_GA100 + kmemsysProgramSysmemFlushBuffer_GB10B) */
    uint64_t flush_pa = gsp->dma_sysmem_flush.info.first_iova;
    bar0_wr32(gsp, REG_NV_FBHUB_PCIE_FLUSH_SYSMEM_HI, (uint32_t)((flush_pa >> 32) & 0xFFFFFU));
    bar0_wr32(gsp, REG_NV_FBHUB_PCIE_FLUSH_SYSMEM_LO, (uint32_t)(flush_pa & 0xFFFFFF00U));
    printf("[gsp] Programmed FBHUB sysmem flush buffer: pa=0x%llx (readback hi=0x%x lo=0x%x)\n",
           (unsigned long long)flush_pa,
           bar0_rd32(gsp, REG_NV_FBHUB_PCIE_FLUSH_SYSMEM_HI),
           bar0_rd32(gsp, REG_NV_FBHUB_PCIE_FLUSH_SYSMEM_LO));

    /* Allocate Libos3 log regions matching kernel_gsp.c (620.85.02):
     * U-mode tasks use LIBOS_MEMORY_REGION_RADIX3 (kind=2);
     * kernel (LOGKRNL, LOGDBG) and root partition (LOGROOT) stay CONTIGUOUS (kind=1). */
    const struct {
        const char *id;
        uint32_t size;
        bool radix3;
    } log_specs[8] = {
        { "LOGINIT", 0x10000, true  },
        { "LOGINTR", 0x10000, true  },
        { "LOGRM",   0x10000, true  },
        { "LOGMNOC", 0x10000, true  },
        { "LOGDBG",  0x10000, false },
        { "LOGROOT", 0x01000, false },
        { "LOGRMON", 0x01000, true  },
        { "LOGKRNL", 0x10000, false },
    };
    gsp->num_dma_logs = 8;
    for (uint32_t i = 0; i < 8; i++) {
        if (log_specs[i].radix3) {
            if (build_radix3_dma(client, NULL, log_specs[i].size, &gsp->dma_logs[i]) != 0) goto fail_files;
        } else {
            if (alloc_dma_zero(client, log_specs[i].size, &gsp->dma_logs[i]) != 0) goto fail_files;
        }
    }
    if (msgq_setup_tx(gsp) != 0) goto fail_files;

    /* Step 4: Populate GSP_ARGUMENTS_CACHED */
    GspArgumentsCached *gsp_args = (GspArgumentsCached *)gsp->dma_gsp_args.mapped_ptr;
    gsp_args->magic = 0x20505347U; /* ' PSG' */
    gsp_args->size  = sizeof(GspArgumentsCached);
    gsp_args->flags = 0x2ULL; /* GSP_ARGUMENTS_FLAG_STACK_IN_DMEM */
    gsp_args->mqArgs.flags               = 0;
    gsp_args->mqArgs.sharedMemPhysAddr   = gsp->dma_msgq.info.first_iova;
    gsp_args->mqArgs.cmdQueueOffset      = 4096U;
    gsp_args->mqArgs.statQueueOffset     = 4096U + GSP_CMDQ_SIZE;
    gsp_args->mqArgs.queueElementHdrSize = GSP_MSG_HDR_SIZE;
    gsp_args->mqArgs.queueElementSizeMin = GSP_MSG_ELEM_SIZE;
    gsp_args->mqArgs.queueElementSizeMax = GSP_MSG_ELEM_MAX;
    gsp_args->mqArgs.queueHeaderAlign    = 4;
    gsp_args->mqArgs.queueElementAlign   = 12; /* RM_PAGE_SHIFT */
    gsp_args->mqArgs.pageTableEntryCount = 193;
    gsp_args->gpuInstance                = 0;
    gsp_args->rmStateMonPa               = gsp->dma_rm_state_mon.info.first_iova;
    gsp_args->rmStateMonSize             = 4096;
    gsp_args->bindataRadix3              = gsp->dma_ucodes_radix3.info.first_iova;
    gsp_args->bindataSize                = ucodes_sz;

    /* Step 5: Populate LibosMemoryRegionInitArgument array */
    LibosMemoryRegionInitArgument *libos =
        (LibosMemoryRegionInitArgument *)gsp->dma_libos_args.mapped_ptr;
    for (uint32_t i = 0; i < 8; i++) {
        libos[i] = (LibosMemoryRegionInitArgument){
            .id8  = libos_id8(log_specs[i].id),
            .pa   = gsp->dma_logs[i].info.first_iova,
            .size = log_specs[i].size,
            .kind = log_specs[i].radix3 ? 2 /* RADIX3 */ : 1 /* CONTIGUOUS */,
            .loc  = 1 /* SYSMEM */
        };
    }
    libos[8] = (LibosMemoryRegionInitArgument){
        .id8  = libos_id8("RMARGS"),
        .pa   = gsp->dma_gsp_args.info.first_iova,
        .size = 4096,
        .kind = 1 /* CONTIGUOUS */,
        .loc  = 1 /* SYSMEM */
    };

    /* Step 6: Populate GspFwWprMeta (exact GB205 sizes from open-gpu-kernel-modules 620.85.02) */
    const uint32_t pmu_rsvd_size = 9437184U; /* 9 MB (kpmuReservedMemoryBackingStoreSizeGet_bdab1d) */
    const uint64_t non_wpr_heap  = align_up(3145728ULL + 17039360ULL + 4096ULL, 65536ULL); /* ~19.25 MB */
    const uint64_t gsp_fw_heap   = (7ULL + 18ULL + 2ULL + 96ULL + 55ULL) << 20; /* 178 MB for 12 GB GB205 */

    GspFwWprMeta *wpr = (GspFwWprMeta *)gsp->dma_wpr_meta.mapped_ptr;
    wpr->magic                     = 0xdc3aae21371a60b3ULL;
    wpr->revision                  = 1;
    wpr->sysmemAddrOfRadix3Elf     = gsp->dma_fw_radix3.info.first_iova;
    wpr->sizeOfRadix3Elf           = fw_image_sz;
    wpr->sysmemAddrOfBootloader    = gsp->dma_boot_image.info.first_iova;
    wpr->sizeOfBootloader          = boot_img_sz;
    wpr->bootloaderCodeOffset      = boot_desc.monitorCodeOffset;
    wpr->bootloaderDataOffset      = boot_desc.monitorDataOffset;
    wpr->bootloaderManifestOffset  = boot_desc.manifestOffset;
    wpr->sysmemAddrOfSignature     = gsp->dma_signature.info.first_iova;
    wpr->sizeOfSignature           = fw_sig_sz;
    wpr->nonWprHeapSize            = non_wpr_heap;
    wpr->gspFwHeapSize             = gsp_fw_heap;
    wpr->frtsSize                  = frts_size;
    wpr->vgaWorkspaceSize          = 128U * 1024U;
    wpr->pmuReservedSize           = pmu_rsvd_size;
    wpr->sysmemAddrOfCrashReportQueue = gsp->dma_crashcat.info.first_iova;
    wpr->sizeOfCrashReportQueue    = 65536U;

    /* Step 7: Populate GSP_FMC_BOOT_PARAMS */
    GspFmcBootParams *fmc_bp = (GspFmcBootParams *)gsp->dma_fmc_boot_params.mapped_ptr;
    fmc_bp->magic           = 0x20434D46U; /* ' CMF' */
    fmc_bp->size            = sizeof(GspFmcBootParams);
    fmc_bp->bootTarget      = 1; /* GSP_DMA_TARGET_COHERENT_SYSTEM */
    fmc_bp->gspRmDescSize   = sizeof(GspFwWprMeta);
    fmc_bp->gspRmDescOffset = gsp->dma_wpr_meta.info.first_iova;
    fmc_bp->bIsGspRmBoot    = 1;
    fmc_bp->bInstInSysMode  = 0;
    fmc_bp->bIcuEnabled     = 0;
    fmc_bp->bScrubCbcSr     = 0;
    fmc_bp->rmTarget        = 1; /* GSP_DMA_TARGET_COHERENT_SYSTEM */
    fmc_bp->bootArgsOffset  = gsp->dma_libos_args.info.first_iova;

    /* Step 8: Program insecure FRTS sysmem scratch registers (kfspFrtsSysmemLocationProgram_GH100) */
    uint64_t frts_pa = gsp->dma_frts_sysmem.info.first_iova;
    bar0_wr32(gsp, REG_NV_PBUS_SW_FRTS_ADDR_LO, (uint32_t)(frts_pa & 0xFFFFFFFFULL));
    bar0_wr32(gsp, REG_NV_PBUS_SW_FRTS_ADDR_HI, (uint32_t)(frts_pa >> 32));
    bar0_wr32(gsp, REG_NV_PBUS_SW_FRTS_CONFIG, (1U << 16) | ((frts_size >> 12) & 0xFFFFU));

    /* Step 9: Build & send NVDM_PAYLOAD_COT (version 2, ECDSA-384) to FSP */
    NvdmPayloadCot cot;
    memset(&cot, 0, sizeof(cot));
    cot.version                 = 2;
    cot.size                    = sizeof(NvdmPayloadCot);
    cot.gspFmcSysmemOffset      = gsp->dma_fmc_image.info.first_iova;
    cot.frtsSysmemOffset        = frts_pa;
    cot.frtsSysmemSize          = frts_size;
    /* frtsOffsetFromEnd = ALIGN_UP(VGA(128K) + extra(4K) + PMU(9MB), 128K) */
    cot.frtsVidmemOffset        = align_up(128ULL * 1024ULL + 4096ULL + pmu_rsvd_size, 128ULL * 1024ULL);
    cot.frtsVidmemSize          = frts_size;
    memcpy(cot.hash384, fmc_hash, hash_sz <= sizeof(cot.hash384) ? hash_sz : sizeof(cot.hash384));
    memcpy(cot.publicKey, fmc_pkey, pkey_sz <= sizeof(cot.publicKey) ? pkey_sz : sizeof(cot.publicKey));
    memcpy(cot.signature, fmc_sig, sig_sz <= sizeof(cot.signature) ? sig_sz : sizeof(cot.signature));
    cot.gspBootArgsSysmemOffset = gsp->dma_fmc_boot_params.info.first_iova;

    /* Clear stale FMC error scratch before boot */
    bar0_wr32(gsp, REG_NV_PBUS_SW_GSP_FMC_ERROR, 0);
    __sync_synchronize();

    printf("[gsp] Sending FSP Chain-of-Trust (COT v2) boot command...\n");
    printf("[gsp]   fmc=0x%llx boot_args=0x%llx wpr_meta=0x%llx fw_r3=0x%llx frts_vid_off=0x%llx\n",
           (unsigned long long)cot.gspFmcSysmemOffset,
           (unsigned long long)cot.gspBootArgsSysmemOffset,
           (unsigned long long)fmc_bp->gspRmDescOffset,
           (unsigned long long)wpr->sysmemAddrOfRadix3Elf,
           (unsigned long long)cot.frtsVidmemOffset);

    /* Re-enable PCIe Bus Master now that all DART boot DMA buffers are mapped & ready */
    nvgpu_set_bus_control(client, /* mem_en */ true, /* bus_master_en */ true);
    {
        uint32_t pci_cmd = 0;
        nvgpu_cfg_read(client, 0x04U, 2U, &pci_cmd);
    }

    gsp_launched = true;
    if (fsp_send_and_recv_cot(gsp, &cot) != 0) {
        goto fail_files;
    }

    /* Step 10: Wait for FSP to release GSP PRIV target mask (HWCFG2 != 0xBADF41xx) */
    uint64_t deadline = now_ms() + 8000;
    uint32_t hwcfg2 = 0;
    while (now_ms() < deadline) {
        hwcfg2 = bar0_rd32(gsp, REG_NV_PGSP_FALCON_HWCFG2);
        if (hwcfg2 != 0 && (hwcfg2 & 0xFFFFFF00U) != 0xBADF4100U) {
            break;
        }
        usleep(1000);
    }
    if (hwcfg2 == 0 || (hwcfg2 & 0xFFFFFF00U) == 0xBADF4100U) {
        fprintf(stderr, "[gsp] timeout waiting for GSP target mask release (hwcfg2=0x%08x fmc_err=0x%08x)\n",
                hwcfg2, bar0_rd32(gsp, REG_NV_PBUS_SW_GSP_FMC_ERROR));
        goto fail_files;
    }
    printf("[gsp] GSP PRIV target mask released! (HWCFG2=0x%08x)\n", hwcfg2);

    /* Step 11: Wait for GSP-FMC lockdown release (or error in MAILBOX0) */
    deadline = now_ms() + 8000;
    uint32_t mbox0 = 0;
    while (now_ms() < deadline) {
        mbox0 = bar0_rd32(gsp, REG_NV_PGSP_FALCON_MAILBOX0);
        hwcfg2 = bar0_rd32(gsp, REG_NV_PGSP_FALCON_HWCFG2);
        if ((hwcfg2 & HWCFG2_RISCV_BR_PRIV_LOCKDOWN_BIT) == 0) {
            break;
        }
        if (mbox0 != 0 && mbox0 != (uint32_t)(cot.gspBootArgsSysmemOffset & 0xFFFFFFFFULL)) {
            break;
        }
        usleep(1000);
    }
    uint32_t fmc_err = bar0_rd32(gsp, REG_NV_PBUS_SW_GSP_FMC_ERROR);
    mbox0 = bar0_rd32(gsp, REG_NV_PGSP_FALCON_MAILBOX0);
    uint32_t cpuctl = bar0_rd32(gsp, REG_NV_PGSP_RISCV_CPUCTL);
    printf("[gsp] Lockdown check: HWCFG2=0x%08x MAILBOX0=0x%08x FMC_ERR=0x%08x RISCV_CPUCTL=0x%08x\n",
           hwcfg2, mbox0, fmc_err, cpuctl);

    if ((hwcfg2 & HWCFG2_RISCV_BR_PRIV_LOCKDOWN_BIT) != 0 || fmc_err != 0 || mbox0 != 0) {
        fprintf(stderr, "[gsp] GSP-FMC boot failed! (lockdown=%u mbox0=0x%x fmc_err=0x%x)\n",
                !!(hwcfg2 & HWCFG2_RISCV_BR_PRIV_LOCKDOWN_BIT), mbox0, fmc_err);
        goto fail_files;
    }

    bar0_wr32(gsp, REG_NV_PGSP_FALCON_OS, boot_desc.appVersion);
    printf("[gsp] GSP RISC-V ACTIVE! WPR2=[0x%08x .. 0x%08x]\n",
           bar0_rd32(gsp, REG_NV_PFB_PRI_MMU_WPR2_LO),
           bar0_rd32(gsp, REG_NV_PFB_PRI_MMU_WPR2_HI));

    /* Step 12: Link GSP RX status queue */
    if (msgq_link_rx(gsp, 8000) != 0) {
        goto fail_files;
    }

    /* Step 13: Send GMCAPI_CMD_GSP_INIT (system info NVKV in -> static info NVKV out) */
    uint64_t sysinfo_kv[256];
    size_t sysinfo_cnt = encode_system_info_nvkv(gsp, sysinfo_kv, 256);
    uint64_t static_kv[6144]; /* 48 KB */
    uint32_t static_out_bytes = 0;
    uint32_t nv_status = 0xFFFFFFFFU;

    printf("[gsp] Sending GMCAPI_CMD_GSP_INIT (%zu NVKV qwords = %zu B)...\n",
           sysinfo_cnt, sysinfo_cnt * 8);
    if (nvgpu_gsp_gmcapi(gsp, GMCAPI_CMD_GSP_INIT,
                         sysinfo_kv, (uint32_t)(sysinfo_cnt * 8),
                         static_kv, sizeof(static_kv),
                         &static_out_bytes, &nv_status, 15000) != 0) {
        goto fail_files;
    }
    if (nv_status != 0) {
        fprintf(stderr, "[gsp] GMCAPI_CMD_GSP_INIT returned NV_STATUS=0x%08x\n", nv_status);
        goto fail_files;
    }

    printf("[gsp] GMCAPI_CMD_GSP_INIT SUCCEEDED! Received %u bytes of static GPU config!\n",
           static_out_bytes);
    decode_static_info_nvkv(&gsp->static_info, static_kv, static_out_bytes / 8U);

    /* DART SAFETY: Keep dma_ucodes_radix3 and dma_fw_radix3 pinned until shutdown
     * (never unmap GSP DMA buffers while GSP-RM is live & BusMaster is enabled;
     * free_all_dma() reclaims them safely in Phase 3 with BusMaster=0). */

    gsp->booted = true;

    free(fmc_img); free(fmc_hash); free(fmc_sig); free(fmc_pkey);
    free(boot_img); free(boot_desc_raw); free(gsp_elf); free(ucodes_bin);
    return 0;

fail_files:
    if (gsp_launched) {
        /*
         * CRITICAL (Apple Silicon DART safety):
         * Never unmap DART DMA buffers while GSP RISC-V or BusMaster is active!
         * Disable BusMaster, FLR the GPU, then disable BusMaster AGAIN (since
         * NVGPUDriver::resetDevice() re-enables BusMaster after FLR) before
         * unmapping any DART IOVA.
         */
        fprintf(stderr, "[gsp] Quiescing BusMaster + FLR before unmapping DART DMA buffers...\n");
        pci_quiesce_bus_master(client);
        nvgpu_reset(client, NVGPU_RESET_FLR);
        usleep(120000);
        if (!pci_quiesce_bus_master(client)) {
            /* Let the dirty-close kernel path quiesce before freeing any DMA. */
            nvgpu_close(client);
        }
    }
    free(fmc_img); free(fmc_hash); free(fmc_sig); free(fmc_pkey);
    free(boot_img); free(boot_desc_raw); free(gsp_elf); free(ucodes_bin);
    if (client->conn) free_all_dma(gsp);
    return -1;
}

int nvgpu_gsp_shutdown(NVGPUGsp *gsp) {
    if (!gsp) return 0;
    bool halted = false;
    if (gsp->booted && gsp->rx_linked) {
        printf("[gsp] Sending GMCAPI_CMD_GSP_SUSPEND...\n");
        uint64_t suspend_flags = 0; /* regular unload */
        /* All RM users have drained. Service pending messages before
         * suspend and while waiting so the firmware can finish posting. */
        nvgpu_gsp_drain_events(gsp);
        const uint32_t before = bar0_rd32(gsp, REG_NV_PGSP_FALCON_MAILBOX0);
        int send_rc = nvgpu_gsp_gmcapi(gsp, GMCAPI_CMD_GSP_SUSPEND,
                         &suspend_flags, sizeof(suspend_flags),
                         NULL, 0, NULL, NULL, /* fire-and-forget */ 0);

        uint64_t start = now_ms();
        uint32_t cpuctl = 0, mailbox = before;
        bool previous = false, saw_idle = false;
        while (!send_rc && now_ms() - start < 5000) {
            cpuctl = bar0_rd32(gsp, REG_NV_PGSP_RISCV_CPUCTL);
            if (cpuctl == UINT32_MAX || (cpuctl & 0xffffff00U) == 0xbadf4100U)
                break;
            mailbox = bar0_rd32(gsp, REG_NV_PGSP_FALCON_MAILBOX0);
            if (cpuctl == 0x2a0U && !saw_idle) {
                printf("[gsp] Pre-halt sample CPUCTL=0x%08x MAILBOX0=0x%08x\n",
                       cpuctl, mailbox);
                saw_idle = true;
            }
            if (nvgpu_gsp_suspend_sample(before, cpuctl, mailbox, &previous)) {
                printf("[gsp] GSP RISC-V halted cleanly (CPUCTL=0x%08x MAILBOX0=0x%08x)\n",
                       cpuctl, mailbox);
                halted = true;
                break;
            }
            if (mailbox != 0x80000000U &&
                bar0_rd32(gsp, REG_NV_PGSP_MSGQ_HEAD(0)) != gsp->rx_read_ptr)
                nvgpu_gsp_drain_events(gsp);
            usleep(2000);
        }
        if (!halted)
            fprintf(stderr, "[gsp] Suspend incomplete: send=%d elapsed=%llums CPUCTL=0x%08x "
                    "MAILBOX0=0x%08x->0x%08x tx=%u rx=%u\n",
                    send_rc, (unsigned long long)(now_ms() - start), cpuctl,
                    before, mailbox, gsp->tx_write_ptr, gsp->rx_read_ptr);
    }

    /* CRITICAL (Apple Silicon DART safety):
     * Always disable PCIe BusMaster + drain USB4 upstream TLPs BEFORE unmapping
     * ANY DART DMA buffer (prevents PMU/RUSD/FBHUB/FSP/CE/GR from faulting DART). */
    bool quiescent = pci_quiesce_bus_master(gsp->client);
    bool recovery = gsp->booted && (!halted || gsp->force_flr || !quiescent);
    if (recovery && gsp->client) {
        fprintf(stderr, "[gsp] %s; issuing FLR + BusMaster quiesce before unmapping DMA...\n",
                !halted ? "GSP did not halt cleanly" : "Channel fault/timeout detected");
        nvgpu_reset(gsp->client, NVGPU_RESET_FLR);
        usleep(120000);
        /* Verify BME again after reset, before DART unmap. */
        quiescent = pci_quiesce_bus_master(gsp->client);
    }

    gsp->booted = false;
    gsp->force_flr = false;
    gsp->rx_linked = false;
    if (!quiescent) {
        fprintf(stderr, "[gsp] BME clear unconfirmed, deferring DMA release to kernel dirty close\n");
        nvgpu_close(gsp->client);
        return -1;
    }
    free_all_dma(gsp);
    return recovery ? -1 : 0;
}

void nvgpu_gsp_print_info(const NVGPUGsp *gsp) {
    const NVGPUGspStaticInfo *si = &gsp->static_info;
    printf("\n=== Blackwell GSP-RM Static GPU Info ===\n");
    printf("  GPU Name        : %s (%s, SKU=%s)\n",
           si->gpu_name[0] ? si->gpu_name : "<unknown>",
           si->gpu_short_name[0] ? si->gpu_short_name : "-",
           si->chip_sku[0] ? si->chip_sku : "-");
    printf("  VRAM Total      : %.2f GB (0x%llx bytes)\n",
           (double)si->fb_length / (1024.0 * 1024.0 * 1024.0),
           (unsigned long long)si->fb_length);
    printf("  VBIOS Rev       : 0x%08x (OEM 0x%08x), BoardID=0x%04x\n",
           si->vbios_revision, si->vbios_oem_revision, si->sku_board_id);
    printf("  BAR1 PDE Base   : 0x%016llx\n", (unsigned long long)si->bar1_pde_base);
    printf("  BAR2 PDE Base   : 0x%016llx\n", (unsigned long long)si->bar2_pde_base);
    printf("  Engines         : %u\n", si->num_engines);
    printf("  Internal Handles: client=0x%x device=0x%x subdevice=0x%x\n",
           si->internal_client_handle, si->internal_device_handle, si->internal_subdevice_handle);
    printf("  FB Regions (%u):\n", si->num_fb_regions);
    for (uint32_t i = 0; i < si->num_fb_regions; i++) {
        const NVGPUFbRegion *r = &si->fb_regions[i];
        double mb = (r->limit >= r->base) ? (double)(r->limit - r->base + 1ULL) / (1024.0 * 1024.0) : 0.0;
        printf("    [%u] 0x%010llx .. 0x%010llx (%8.2f MB) reserved=%llu tag=%u flags=0x%x\n",
               i, (unsigned long long)r->base, (unsigned long long)r->limit,
               mb, (unsigned long long)r->reserved, r->tag, r->flags);
    }
}
