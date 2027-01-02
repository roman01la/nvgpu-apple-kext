/*
 * nvgpu_broker_proto.h
 *
 * Local Unix-domain socket (AF_UNIX + SCM_RIGHTS) IPC protocol between
 * nvgpu-brokerd (single GSP-RM + DART owner) and concurrent
 * Vulkan client processes on macOS ARM64.
 *
 * Data-plane memory (1 MB 64-bit hardware timeline semaphore pool and all
 * DART-pinned GART slabs) is shared ZERO-COPY via POSIX shm FDs passed
 * over SCM_RIGHTS and mmap(MAP_SHARED) directly into each client process.
 */

#ifndef NVGPU_BROKER_PROTO_H
#define NVGPU_BROKER_PROTO_H

#include <errno.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <unistd.h>

#include "nvgpu_vk.h"

#define NVGPU_BROKER_DEFAULT_SOCK  "/tmp/nvgpu_rtx5070.sock"
#define NVGPU_BROKER_MAGIC         0x4E56424BU /* "NVBK" */
#define NVGPU_BROKER_PROTO_VER     3U
#define NVGPU_BROKER_VA_SLOTS      14U
#define NVGPU_BROKER_VA_SIZE       (64ULL << 30)
#define NVGPU_BROKER_CAP_GART        (1U << 0)
#define NVGPU_BROKER_CAP_SUBMIT_ERROR (1U << 1)
#define NVGPU_BROKER_CAP_SUBMIT_RING (1U << 2)
#define NVGPU_BROKER_CAP_RING_CTRL   (1U << 3)
#define NVGPU_BROKER_REQUIRED_CAPS (NVGPU_BROKER_CAP_GART | NVGPU_BROKER_CAP_SUBMIT_ERROR | NVGPU_BROKER_CAP_SUBMIT_RING)
#define NVGPU_BROKER_CAPS (NVGPU_BROKER_REQUIRED_CAPS | NVGPU_BROKER_CAP_RING_CTRL)
#define NVGPU_EXT_MEM_MAGIC        0x4E56454D58543031ULL /* "NVEMXT01" */
/* Shared telemetry slots in the 1 MB semaphore pool:
 *   [1048576 - 80 .. 1048576 - 65]: IRQ count & VRAM used (tagged with TELEM_VALID_BIT)
 *   [1048576 - 64 .. 1048576 -  1]: cross-process MSI-X epoch + live BAR1/GART telemetry */
#define NVGPU_VK_TELEM_VALID_BIT       (1ULL << 63)
#define NVGPU_VK_SEM_WAITERS_OFFSET    (1048576U - 84U)
#define NVGPU_VK_SHARED_IRQ_COUNT_OFFSET (1048576U - 80U)
#define NVGPU_VK_SHARED_VRAM_USED_OFFSET (1048576U - 72U)
#define NVGPU_VK_IRQ_EPOCH_OFFSET      (1048576U - 64U)
#define NVGPU_VK_BAR1_USED_64K_OFFSET  (NVGPU_VK_IRQ_EPOCH_OFFSET + 4U)
#define NVGPU_VK_GART_USED_OFFSET      (NVGPU_VK_IRQ_EPOCH_OFFSET + 8U)
#define NVGPU_VK_GART_BUDGET_OFFSET  (NVGPU_VK_IRQ_EPOCH_OFFSET + 16U)

#define NVGPU_VK_GART_AVAILABLE_OFFSET (NVGPU_VK_IRQ_EPOCH_OFFSET + 24U)
/* Sticky positive errno per active lease. Never recycled until its worker drains. */
#define NVGPU_VK_SUBMIT_ERROR_OFFSET(i) (NVGPU_VK_IRQ_EPOCH_OFFSET + 32U + 2U * (i))
/* Cross-process sticky GPU link-loss / device-lost flag (4-byte aligned at +60). */
#define NVGPU_VK_SHARED_DEVICE_LOST_OFFSET (NVGPU_VK_IRQ_EPOCH_OFFSET + 60U)
_Static_assert(NVGPU_VK_SUBMIT_ERROR_OFFSET(NVGPU_BROKER_VA_SLOTS) <= NVGPU_VK_SHARED_DEVICE_LOST_OFFSET &&
               NVGPU_VK_SHARED_DEVICE_LOST_OFFSET + sizeof(uint32_t) <= 1048576U,
               "shared telemetry must fit the reserved tail");

static inline bool nvgpu_vk_shared_device_lost_load(const uint8_t *sem_cpu, uint64_t sem_size) {
    if (!sem_cpu || sem_size < NVGPU_VK_SHARED_DEVICE_LOST_OFFSET + sizeof(uint32_t))
        return false;
    const uint32_t *flag = (const uint32_t *)(const void *)(sem_cpu + NVGPU_VK_SHARED_DEVICE_LOST_OFFSET);
    return __atomic_load_n(flag, __ATOMIC_ACQUIRE) != 0U;
}

static inline void nvgpu_vk_shared_device_lost_store(uint8_t *sem_cpu, uint64_t sem_size, uint32_t val) {
    if (!sem_cpu || sem_size < NVGPU_VK_SHARED_DEVICE_LOST_OFFSET + sizeof(uint32_t))
        return;
    uint32_t *flag = (uint32_t *)(void *)(sem_cpu + NVGPU_VK_SHARED_DEVICE_LOST_OFFSET);
    __atomic_store_n(flag, val, __ATOMIC_RELEASE);
}

static inline bool nvgpu_direct_mode_requested(void) {
    const char *nb = getenv("NVGPU_NO_BROKER");
    if (nb && nb[0] != '\0' && nb[0] != '0') return true;
    const char *dm = getenv("NVGPU_DIRECT");
    if (dm && dm[0] != '\0' && dm[0] != '0') return true;
    return false;
}

enum NVGPUBrokerOp {
    NVGPU_BOP_HELLO           = 1,
    NVGPU_BOP_GET_VRAM_USED   = 2,
    NVGPU_BOP_GET_TIMESTAMP   = 3,
    NVGPU_BOP_GET_IRQ_COUNT   = 4,
    NVGPU_BOP_ALLOC_VRAM      = 5,
    NVGPU_BOP_FREE_VRAM       = 6,
    NVGPU_BOP_ALLOC_GART      = 7,
    NVGPU_BOP_FREE_GART       = 8,
    NVGPU_BOP_VA_ALLOC        = 9,
    NVGPU_BOP_VA_FREE         = 10,
    NVGPU_BOP_VA_BIND         = 11,
    NVGPU_BOP_VA_UNBIND       = 12,
    NVGPU_BOP_TLB_INV         = 13,
    NVGPU_BOP_SEM_ALLOC       = 14,
    NVGPU_BOP_SEM_FREE        = 15,
    NVGPU_BOP_SEM_SIGNAL_CPU  = 16,
    NVGPU_BOP_SEM_WAIT        = 17,
    NVGPU_BOP_CHAN_CREATE      = 18,
    NVGPU_BOP_CHAN_DESTROY     = 19,
    NVGPU_BOP_CHAN_SUBMIT      = 20,
    NVGPU_BOP_CHAN_SYNC        = 21,
    NVGPU_BOP_MEM_EXPORT       = 22,
    NVGPU_BOP_MEM_IMPORT       = 23,
    NVGPU_BOP_MEM_RELEASE_EXT  = 24,
    NVGPU_BOP_PING             = 25,
    NVGPU_BOP_CHAN_SUBMIT_ASYNC = 26,
    NVGPU_BOP_BAR1_ALLOC       = 27,
    NVGPU_BOP_BAR1_FREE        = 28,
    NVGPU_BOP_DISP_PROBE       = 29,
    NVGPU_BOP_DISP_SCANOUT     = 30,
    NVGPU_BOP_DISP_SET_VRR     = 31,
    NVGPU_BOP_DISP_SET_HDR_METADATA = 32,
    NVGPU_BOP_SUBMIT_RING_SETUP = 33,
    NVGPU_BOP_DISP_MODESET     = 34,
    NVGPU_BOP_DISP_FLIP        = 35,
    NVGPU_BOP_DISP_WAIT_FLIP   = 36,
    NVGPU_BOP_DISP_SET_CURSOR  = 37,
};

typedef struct NVGPUBrokerHdr {
    uint32_t magic;
    uint32_t op;
    uint32_t payload_len;
    int32_t  status; /* 0 = OK, else negative errno/error */
} NVGPUBrokerHdr;

typedef struct NVGPUBrokerHelloReq {
    uint32_t version;
    uint32_t required_caps;
    uint32_t probe_only; /* No VA lease or shared FD required. */
    uint32_t reserved;
} NVGPUBrokerHelloReq;

typedef struct NVGPUBrokerHelloResp {
    uint32_t version;
    uint32_t caps;
    uint64_t gart_used;
    uint64_t gart_available;
    NVGPUVkDeviceInfo info;
    uint64_t          sem_pool_size;
    uint64_t          sem_pool_gpu_va;
} NVGPUBrokerHelloResp;

typedef struct NVGPUBrokerAllocReq {
    uint64_t size;
    uint64_t align;
    uint64_t fixed_va;
    uint32_t flags; /* bit0=sparse */
    uint32_t pad;
} NVGPUBrokerAllocReq;

typedef struct NVGPUBrokerAllocGartResp {
    uint64_t iova;
    uint64_t slab_off;
    uint64_t slab_size;
    uint32_t slab_id;
    uint32_t has_fd; /* 1 if shm_fd attached via SCM_RIGHTS */
} NVGPUBrokerAllocGartResp;

typedef struct NVGPUBrokerBar1AllocResp {
    uint64_t vram_pa;
    uint64_t bar1_off;
    uint64_t size;
} NVGPUBrokerBar1AllocResp;

typedef struct NVGPUBrokerDispScanoutReq {
    uint64_t vram_pa;
    uint32_t display_id;
    uint32_t width;
    uint32_t height;
    uint32_t stride_bytes;
} NVGPUBrokerDispScanoutReq;

typedef struct NVGPUBrokerDispModesetReq {
    uint32_t display_id;
    uint32_t mode_index;
} NVGPUBrokerDispModesetReq;

typedef struct NVGPUBrokerDispFlipReq {
    NVGPUDisplayFlipParams flip;
    uint32_t               wait_sem_id;
    uint32_t               pad;
    uint64_t               wait_sem_val;
} NVGPUBrokerDispFlipReq;

typedef struct NVGPUBrokerDispFlipResp {
    uint64_t flip_seq;
} NVGPUBrokerDispFlipResp;

typedef struct NVGPUBrokerDispWaitFlipReq {
    uint32_t display_id;
    uint32_t pad;
    uint64_t flip_seq;
    uint64_t timeout_ns;
} NVGPUBrokerDispWaitFlipReq;

typedef struct NVGPUBrokerDispVrrReq {
    uint32_t display_id;
    uint32_t enable;
    uint32_t min_refresh_hz;
    uint32_t max_refresh_hz;
} NVGPUBrokerDispVrrReq;

typedef struct NVGPUBrokerDispHdrReq {
    uint32_t display_id;
    uint32_t enable;
    uint32_t eotf;
    uint32_t bt2020;
    float    primaries_x[3];
    float    primaries_y[3];
    float    white_x;
    float    white_y;
    float    max_mastering_lum;
    float    min_mastering_lum;
    uint16_t max_cll;
    uint16_t max_fall;
} NVGPUBrokerDispHdrReq;

typedef struct NVGPUBrokerDispCursorReq {
    NVGPUDisplayCursorParams cursor;
} NVGPUBrokerDispCursorReq;

typedef struct NVGPUBrokerFreeReq {
    uint64_t addr;
    uint64_t size;
    uint32_t flags; /* bit0=sparse, bit1=invalidate_tlb */
    uint32_t pad;
} NVGPUBrokerFreeReq;

typedef struct NVGPUBrokerVaBindReq {
    uint64_t gpu_va;
    uint64_t phys_or_iova;
    uint64_t size;
    uint8_t  is_gart;
    uint8_t  pte_kind;
    uint8_t  invalidate_tlb;
    uint8_t  gart_cached;
    uint8_t  pad[4];
} NVGPUBrokerVaBindReq;

typedef struct NVGPUBrokerSemAllocResp {
    uint32_t id;
    uint32_t pad;
    uint64_t gpu_va;
} NVGPUBrokerSemAllocResp;

typedef struct NVGPUBrokerSemWaitReq {
    uint64_t timeout_ns;
    uint32_t count;
    uint32_t wait_any;
    /* Followed by count x uint32_t sem_ids, then count x uint64_t values */
} NVGPUBrokerSemWaitReq;

typedef struct NVGPUBrokerChanSubmitReq {
    uint32_t chan_id;
    uint32_t wait_count;
    uint32_t exec_count;
    uint32_t signal_count;
    /* Followed by waits[wait_count], execs[exec_count], signals[signal_count] */
} NVGPUBrokerChanSubmitReq;

typedef struct NVGPUBrokerChanSyncReq {
    uint32_t chan_id;
    uint32_t timeout_ms;
} NVGPUBrokerChanSyncReq;

/* Lock-free per-client shared-memory submit ring (eliminates per-submit AF_UNIX
 * socket syscalls and r->rpc_lock contention on hot vkQueueSubmit paths). */
#define NVGPU_SUBMIT_RING_MAGIC      0x4E565352U /* "NVSR" */
#define NVGPU_SUBMIT_RING_HDR_BYTES  16384U      /* 1 Apple Silicon 16 KB page */
#define NVGPU_SUBMIT_RING_DATA_SIZE  (256U * 1024U)
#define NVGPU_SUBMIT_RING_TOTAL_SIZE (NVGPU_SUBMIT_RING_HDR_BYTES + NVGPU_SUBMIT_RING_DATA_SIZE)

typedef struct NVGPUSubmitRingHdr {
    /* Cache line 0 (0..63): Producer-written */
    uint32_t magic;
    uint32_t data_size;
    uint32_t write_pos;
    uint32_t producer_waiting;
    uint8_t  _pad0[48];

    /* Cache line 1 (64..127): Consumer-written */
    uint32_t read_pos;
    uint32_t consumer_sleeping;
    uint32_t consumer_closed;
    uint32_t _pad1;
    uint64_t total_submits;
    uint64_t wake_syscalls;
    uint64_t total_ctrl_ops;
    uint8_t  _pad2[24];
} NVGPUSubmitRingHdr;
_Static_assert(sizeof(NVGPUSubmitRingHdr) == 128U, "submit ring header must be 2 cache lines");

enum NVGPURingCtrlOp {
    NVGPU_RING_OP_PAD       = 0U,
    NVGPU_RING_OP_VA_BIND   = 1U,
    NVGPU_RING_OP_VA_UNBIND = 2U,
    NVGPU_RING_OP_TLB_INV   = 3U,
    NVGPU_RING_OP_FREE_VRAM = 4U,
    NVGPU_RING_OP_FREE_GART = 5U,
    NVGPU_RING_OP_BAR1_FREE = 6U,
};

typedef struct NVGPUSubmitRingRec {
    uint32_t rec_bytes;    /* Total 8-byte aligned bytes in ring (including header) */
    uint32_t chan_id;      /* 0 = pad or control op (see pad), >0 = channel submit */
    uint32_t wait_count;
    uint32_t exec_count;
    uint32_t signal_count;
    uint32_t pad;          /* When chan_id == 0: enum NVGPURingCtrlOp */
} NVGPUSubmitRingRec;
_Static_assert(sizeof(NVGPUSubmitRingRec) == 24U, "submit ring record header must be 8-byte aligned");

typedef struct NVGPUBrokerSubmitRingResp {
    uint32_t total_size;
    uint32_t hdr_size;
    uint32_t data_size;
    uint32_t pad;
} NVGPUBrokerSubmitRingResp;

/* Token written into a tiny unlinked shm FD for cross-process VK_KHR_external_memory_fd */
typedef struct NVGPUExtMemToken {
    uint64_t magic;
    uint64_t export_id;
    uint64_t phys_or_iova;
    uint64_t size;
    uint64_t slab_off;
    uint64_t slab_size;
    uint32_t slab_id;
    uint32_t is_gart;
    uint32_t owner_pid;
    uint32_t pad;
} NVGPUExtMemToken;

typedef struct NVGPUBrokerMemExportReq {
    uint64_t phys_or_iova;
    uint64_t size;
    uint32_t is_gart;
    uint32_t pad;
} NVGPUBrokerMemExportReq;

typedef struct NVGPUBrokerMemImportResp {
    uint64_t export_id;
    uint64_t phys_or_iova;
    uint64_t size;
    uint64_t slab_off;
    uint64_t slab_size;
    uint32_t slab_id;
    uint32_t is_gart;
    uint32_t has_fd; /* 1 if GART slab shm_fd attached via SCM_RIGHTS */
    uint32_t pad;
} NVGPUBrokerMemImportResp;

/* =========================================================================
 * Socket Framing Helpers (exact-byte read/write + optional SCM_RIGHTS FD)
 * ========================================================================= */
static inline int broker_write_all(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    while (len > 0) {
        ssize_t n = send(fd, p, len, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

static inline int broker_read_all(int fd, void *buf, size_t len) {
    uint8_t *p = (uint8_t *)buf;
    while (len > 0) {
        ssize_t n = recv(fd, p, len, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (n == 0) return -1;
        p += (size_t)n;
        len -= (size_t)n;
    }
    return 0;
}

static inline int broker_send_msg(int sock, const NVGPUBrokerHdr *hdr,
                                  const void *payload, int pass_fd) {
    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));

    struct iovec iov[2];
    iov[0].iov_base = (void *)hdr;
    iov[0].iov_len  = sizeof(*hdr);
    msg.msg_iov     = iov;
    msg.msg_iovlen  = 1;

    uint8_t cbuf[CMSG_SPACE(sizeof(int))];
    memset(cbuf, 0, sizeof(cbuf));
    if (pass_fd >= 0) {
        msg.msg_control    = cbuf;
        msg.msg_controllen = sizeof(cbuf);
        struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
        cm->cmsg_level = SOL_SOCKET;
        cm->cmsg_type  = SCM_RIGHTS;
        cm->cmsg_len   = CMSG_LEN(sizeof(int));
        memcpy(CMSG_DATA(cm), &pass_fd, sizeof(int));
    }

    /* Send header (+ optional SCM_RIGHTS FD) atomically first */
    ssize_t n;
    do {
        n = sendmsg(sock, &msg, 0);
    } while (n < 0 && errno == EINTR);
    if (n <= 0) return -1;
    if ((size_t)n < sizeof(*hdr)) {
        if (broker_write_all(sock, (const uint8_t *)hdr + n, sizeof(*hdr) - (size_t)n) != 0)
            return -1;
    }
    if (hdr->payload_len > 0 && payload) {
        if (broker_write_all(sock, payload, hdr->payload_len) != 0)
            return -1;
    }
    return 0;
}

static inline int broker_recv_hdr(int sock, NVGPUBrokerHdr *hdr, int *out_fd) {
    if (out_fd) *out_fd = -1;

    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    struct iovec iov = { .iov_base = hdr, .iov_len = sizeof(*hdr) };
    uint8_t cbuf[CMSG_SPACE(sizeof(int))];
    memset(cbuf, 0, sizeof(cbuf));

    msg.msg_iov        = &iov;
    msg.msg_iovlen     = 1;
    msg.msg_control    = cbuf;
    msg.msg_controllen = sizeof(cbuf);

    ssize_t n;
    do {
        n = recvmsg(sock, &msg, 0);
    } while (n < 0 && errno == EINTR);
    if (n <= 0) return -1;

    if (out_fd) {
        for (struct cmsghdr *cm = CMSG_FIRSTHDR(&msg); cm != NULL; cm = CMSG_NXTHDR(&msg, cm)) {
            if (cm->cmsg_level == SOL_SOCKET && cm->cmsg_type == SCM_RIGHTS &&
                cm->cmsg_len >= CMSG_LEN(sizeof(int))) {
                int rfd = -1;
                memcpy(&rfd, CMSG_DATA(cm), sizeof(int));
                *out_fd = rfd;
                break;
            }
        }
    }

    if ((size_t)n < sizeof(*hdr)) {
        if (broker_read_all(sock, (uint8_t *)hdr + n, sizeof(*hdr) - (size_t)n) != 0)
            return -1;
    }
    if (hdr->magic != NVGPU_BROKER_MAGIC) return -1;
    return 0;
}

#endif /* NVGPU_BROKER_PROTO_H */
