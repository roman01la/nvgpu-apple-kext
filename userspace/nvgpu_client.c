/*
 * nvgpu_client.c
 *
 * Userspace IOKit wrapper library for NVGPUDirect.kext.
 */

#include "nvgpu_client.h"

#include <CoreFoundation/CoreFoundation.h>
#include <mach/mach.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct NVGPUAsyncCtx {
    nvgpu_irq_callback_t cb;
    void *user_ctx;
} NVGPUAsyncCtx;

static NVGPUAsyncCtx g_async_ctx = { NULL, NULL };

static void nvgpu_async_trampoline(void *refcon, IOReturn result, void **args, uint32_t numArgs) {
    (void)refcon;
    if (result != kIOReturnSuccess || numArgs < 3 || !g_async_ctx.cb) {
        return;
    }
    uint32_t vec = (uint32_t)(uintptr_t)args[0];
    uint64_t count = (uint64_t)(uintptr_t)args[1];
    uint64_t ts = (uint64_t)(uintptr_t)args[2];
    g_async_ctx.cb(vec, count, ts, g_async_ctx.user_ctx);
}

int nvgpu_open(NVGPUClient *client, uint32_t device_index) {
    if (!client) {
        return -1;
    }
    memset(client, 0, sizeof(*client));

    CFMutableDictionaryRef matching = IOServiceMatching(NVGPU_DRIVER_CLASS_NAME);
    if (!matching) {
        return -1;
    }

    io_iterator_t iter = IO_OBJECT_NULL;
    kern_return_t kr = IOServiceGetMatchingServices(kIOMainPortDefault, matching, &iter);
    if (kr != KERN_SUCCESS) {
        return (int)kr;
    }

    io_service_t svc = IO_OBJECT_NULL;
    uint32_t idx = 0;
    while ((svc = IOIteratorNext(iter)) != IO_OBJECT_NULL) {
        if (idx == device_index) {
            break;
        }
        IOObjectRelease(svc);
        idx++;
    }
    IOObjectRelease(iter);

    if (svc == IO_OBJECT_NULL) {
        return kIOReturnNotFound;
    }

    io_connect_t conn = IO_OBJECT_NULL;
    kr = IOServiceOpen(svc, mach_task_self(), 0, &conn);
    if (kr != KERN_SUCCESS) {
        IOObjectRelease(svc);
        return (int)kr;
    }

    client->service = svc;
    client->conn = conn;

    int rc = nvgpu_refresh_info(client);
    if (rc != 0) {
        nvgpu_close(client);
        return rc;
    }
    return 0;
}

void nvgpu_close(NVGPUClient *client) {
    if (!client) {
        return;
    }
    for (uint32_t i = 0; i < NVGPU_MAX_BARS; i++) {
        nvgpu_unmap_bar(client, i);
    }
    if (client->irq_page && client->conn) {
        IOConnectUnmapMemory64(client->conn, NVGPU_MEM_TYPE_IRQ_PAGE,
                               mach_task_self(), (mach_vm_address_t)client->irq_page);
        client->irq_page = NULL;
        client->irq_page_size = 0;
    }
    if (client->notify_port) {
        IONotificationPortDestroy(client->notify_port);
        client->notify_port = NULL;
    }
    if (client->conn != IO_OBJECT_NULL) {
        IOServiceClose(client->conn);
        client->conn = IO_OBJECT_NULL;
    }
    if (client->service != IO_OBJECT_NULL) {
        IOObjectRelease(client->service);
        client->service = IO_OBJECT_NULL;
    }
}

int nvgpu_refresh_info(NVGPUClient *client) {
    size_t outSize = sizeof(NVGPUDeviceInfo);
    kern_return_t kr = IOConnectCallStructMethod(
        client->conn, kNVGPUMethodGetDeviceInfo,
        NULL, 0, &client->info, &outSize);
    return (kr == KERN_SUCCESS) ? 0 : (int)kr;
}

int nvgpu_cfg_read(NVGPUClient *client, uint32_t offset, uint32_t width, uint32_t *out_val) {
    uint64_t in[2] = { offset, width };
    uint64_t out[1] = { 0 };
    uint32_t outCount = 1;
    kern_return_t kr = IOConnectCallScalarMethod(
        client->conn, kNVGPUMethodConfigRead, in, 2, out, &outCount);
    if (kr != KERN_SUCCESS) {
        return (int)kr;
    }
    if (out_val) {
        *out_val = (uint32_t)out[0];
    }
    return 0;
}

int nvgpu_cfg_write(NVGPUClient *client, uint32_t offset, uint32_t width, uint32_t val) {
    uint64_t in[3] = { offset, width, val };
    kern_return_t kr = IOConnectCallScalarMethod(
        client->conn, kNVGPUMethodConfigWrite, in, 3, NULL, NULL);
    return (kr == KERN_SUCCESS) ? 0 : (int)kr;
}

int nvgpu_map_bar(NVGPUClient *client, uint32_t bar_idx, bool write_combine, void **out_ptr, size_t *out_size) {
    if (bar_idx >= NVGPU_MAX_BARS) {
        return kIOReturnBadArgument;
    }
    if (client->bar_ptrs[bar_idx]) {
        if (out_ptr) *out_ptr = client->bar_ptrs[bar_idx];
        if (out_size) *out_size = client->bar_sizes[bar_idx];
        return 0;
    }

    uint32_t memType = NVGPU_MEM_TYPE_BAR(bar_idx);
    if (write_combine) {
        memType |= NVGPU_MEM_FLAG_WRITE_COMBINE;
    }

    mach_vm_address_t addr = 0;
    mach_vm_size_t size = 0;
    kern_return_t kr = IOConnectMapMemory64(
        client->conn, memType, mach_task_self(), &addr, &size, kIOMapAnywhere);
    if (kr != KERN_SUCCESS) {
        return (int)kr;
    }

    client->bar_ptrs[bar_idx] = (void *)(uintptr_t)addr;
    client->bar_sizes[bar_idx] = (size_t)size;
    if (out_ptr) *out_ptr = client->bar_ptrs[bar_idx];
    if (out_size) *out_size = client->bar_sizes[bar_idx];
    return 0;
}

void nvgpu_unmap_bar(NVGPUClient *client, uint32_t bar_idx) {
    if (bar_idx >= NVGPU_MAX_BARS || !client->bar_ptrs[bar_idx]) {
        return;
    }
    IOConnectUnmapMemory64(client->conn, NVGPU_MEM_TYPE_BAR(bar_idx),
                           mach_task_self(), (mach_vm_address_t)(uintptr_t)client->bar_ptrs[bar_idx]);
    client->bar_ptrs[bar_idx] = NULL;
    client->bar_sizes[bar_idx] = 0;
}

int nvgpu_mmio_read(NVGPUClient *client, uint32_t bar_idx, uint64_t offset, uint32_t width, uint64_t *out_val) {
    uint64_t in[3] = { bar_idx, offset, width };
    uint64_t out[1] = { 0 };
    uint32_t outCount = 1;
    kern_return_t kr = IOConnectCallScalarMethod(
        client->conn, kNVGPUMethodMMIORead, in, 3, out, &outCount);
    if (kr != KERN_SUCCESS) {
        return (int)kr;
    }
    if (out_val) {
        *out_val = out[0];
    }
    return 0;
}

int nvgpu_mmio_write(NVGPUClient *client, uint32_t bar_idx, uint64_t offset, uint32_t width, uint64_t val) {
    uint64_t in[4] = { bar_idx, offset, width, val };
    kern_return_t kr = IOConnectCallScalarMethod(
        client->conn, kNVGPUMethodMMIOWrite, in, 4, NULL, NULL);
    return (kr == KERN_SUCCESS) ? 0 : (int)kr;
}

static int fetch_dma_segments(NVGPUClient *client, uint32_t handle, uint32_t num_segments, NVGPUDMASegment **out_segs) {
    NVGPUDMASegment *segs = (NVGPUDMASegment *)calloc(num_segments, sizeof(NVGPUDMASegment));
    if (!segs) {
        return kIOReturnNoMemory;
    }

    uint32_t fetched = 0;
    const uint32_t chunkMax = 256; /* 256 * 16B = 4096B inline per call */
    while (fetched < num_segments) {
        uint32_t want = num_segments - fetched;
        if (want > chunkMax) want = chunkMax;
        uint64_t in[2] = { handle, fetched };
        uint64_t outScalar[1] = { 0 };
        uint32_t outScalarCount = 1;
        size_t outStructSize = (size_t)want * sizeof(NVGPUDMASegment);
        kern_return_t kr = IOConnectCallMethod(
            client->conn, kNVGPUMethodGetDMASegments,
            in, 2, NULL, 0,
            outScalar, &outScalarCount,
            &segs[fetched], &outStructSize);
        if (kr != KERN_SUCCESS || outScalar[0] == 0) {
            free(segs);
            return (kr != KERN_SUCCESS) ? (int)kr : kIOReturnInternalError;
        }
        fetched += (uint32_t)outScalar[0];
    }

    *out_segs = segs;
    return 0;
}

int nvgpu_dma_alloc(NVGPUClient *client, uint64_t size, uint64_t flags, bool map_to_user, NVGPUDMABuffer *out_buf) {
    if (!client || !out_buf) {
        return kIOReturnBadArgument;
    }
    memset(out_buf, 0, sizeof(*out_buf));

    uint64_t in[2] = { size, flags };
    size_t outSize = sizeof(NVGPUDMABufferInfo);
    kern_return_t kr = IOConnectCallMethod(
        client->conn, kNVGPUMethodAllocDMA,
        in, 2, NULL, 0,
        NULL, NULL,
        &out_buf->info, &outSize);
    if (kr != KERN_SUCCESS) {
        return (int)kr;
    }

    int rc = fetch_dma_segments(client, out_buf->info.handle, out_buf->info.num_segments, &out_buf->segments);
    if (rc != 0) {
        uint64_t h = out_buf->info.handle;
        IOConnectCallScalarMethod(client->conn, kNVGPUMethodFreeDMA, &h, 1, NULL, NULL);
        return rc;
    }

    if (map_to_user) {
        mach_vm_address_t addr = 0;
        mach_vm_size_t mappedSize = 0;
        kr = IOConnectMapMemory64(
            client->conn, NVGPU_MEM_TYPE_DMA(out_buf->info.handle),
            mach_task_self(), &addr, &mappedSize, kIOMapAnywhere);
        if (kr != KERN_SUCCESS) {
            nvgpu_dma_free(client, out_buf);
            return (int)kr;
        }
        out_buf->mapped_ptr = (void *)(uintptr_t)addr;
        out_buf->mapped_size = (size_t)mappedSize;
        out_buf->is_kernel_mapped = true;
    }

    return 0;
}

int nvgpu_dma_pin_user(NVGPUClient *client, void *user_ptr, uint64_t size, uint64_t flags, NVGPUDMABuffer *out_buf) {
    if (!client || !user_ptr || !out_buf) {
        return kIOReturnBadArgument;
    }
    memset(out_buf, 0, sizeof(*out_buf));

    uint64_t in[3] = { (uint64_t)(uintptr_t)user_ptr, size, flags };
    size_t outSize = sizeof(NVGPUDMABufferInfo);
    kern_return_t kr = IOConnectCallMethod(
        client->conn, kNVGPUMethodPinUserDMA,
        in, 3, NULL, 0,
        NULL, NULL,
        &out_buf->info, &outSize);
    if (kr != KERN_SUCCESS) {
        return (int)kr;
    }

    int rc = fetch_dma_segments(client, out_buf->info.handle, out_buf->info.num_segments, &out_buf->segments);
    if (rc != 0) {
        uint64_t h = out_buf->info.handle;
        IOConnectCallScalarMethod(client->conn, kNVGPUMethodFreeDMA, &h, 1, NULL, NULL);
        return rc;
    }

    out_buf->mapped_ptr = user_ptr;
    out_buf->mapped_size = (size_t)size;
    out_buf->is_kernel_mapped = false;
    return 0;
}

int nvgpu_dma_sync(NVGPUClient *client, uint32_t handle, uint64_t offset, uint64_t length, uint32_t sync_dir) {
    uint64_t in[4] = { handle, offset, length, sync_dir };
    kern_return_t kr = IOConnectCallScalarMethod(
        client->conn, kNVGPUMethodSyncDMA, in, 4, NULL, NULL);
    return (kr == KERN_SUCCESS) ? 0 : (int)kr;
}

int nvgpu_dma_free(NVGPUClient *client, NVGPUDMABuffer *buf) {
    if (!client || !buf) {
        return kIOReturnBadArgument;
    }
    if (buf->is_kernel_mapped && buf->mapped_ptr) {
        IOConnectUnmapMemory64(client->conn, NVGPU_MEM_TYPE_DMA(buf->info.handle),
                               mach_task_self(), (mach_vm_address_t)(uintptr_t)buf->mapped_ptr);
    }
    free(buf->segments);
    uint64_t h = buf->info.handle;
    kern_return_t kr = IOConnectCallScalarMethod(
        client->conn, kNVGPUMethodFreeDMA, &h, 1, NULL, NULL);
    memset(buf, 0, sizeof(*buf));
    return (kr == KERN_SUCCESS) ? 0 : (int)kr;
}

int nvgpu_dma_free_handle(NVGPUClient *client, uint32_t handle) {
    if (!client) {
        return kIOReturnBadArgument;
    }
    uint64_t h = handle;
    kern_return_t kr = IOConnectCallScalarMethod(
        client->conn, kNVGPUMethodFreeDMA, &h, 1, NULL, NULL);
    return (kr == KERN_SUCCESS) ? 0 : (int)kr;
}

int nvgpu_map_irq_page(NVGPUClient *client, NVGPUSharedIRQPage **out_page) {
    if (client->irq_page) {
        if (out_page) *out_page = client->irq_page;
        return 0;
    }
    mach_vm_address_t addr = 0;
    mach_vm_size_t size = 0;
    kern_return_t kr = IOConnectMapMemory64(
        client->conn, NVGPU_MEM_TYPE_IRQ_PAGE,
        mach_task_self(), &addr, &size, kIOMapAnywhere);
    if (kr != KERN_SUCCESS) {
        return (int)kr;
    }
    client->irq_page = (NVGPUSharedIRQPage *)(uintptr_t)addr;
    client->irq_page_size = (size_t)size;
    if (out_page) *out_page = client->irq_page;
    return 0;
}

int nvgpu_configure_irq(NVGPUClient *client, const NVGPUIRQConfig *cfg) {
    kern_return_t kr = IOConnectCallStructMethod(
        client->conn, kNVGPUMethodConfigureIRQ,
        cfg, sizeof(*cfg), NULL, NULL);
    return (kr == KERN_SUCCESS) ? 0 : (int)kr;
}

int nvgpu_register_irq_async(NVGPUClient *client, uint32_t vector_mask, nvgpu_irq_callback_t cb, void *ctx) {
    if (!client->notify_port) {
        client->notify_port = IONotificationPortCreate(kIOMainPortDefault);
        if (!client->notify_port) {
            return kIOReturnNoMemory;
        }
        CFRunLoopSourceRef src = IONotificationPortGetRunLoopSource(client->notify_port);
        CFRunLoopAddSource(CFRunLoopGetCurrent(), src, kCFRunLoopDefaultMode);
    }

    g_async_ctx.cb = cb;
    g_async_ctx.user_ctx = ctx;

    io_async_ref64_t asyncRef;
    memset(asyncRef, 0, sizeof(asyncRef));
    asyncRef[kIOAsyncCalloutFuncIndex] = (uint64_t)(uintptr_t)&nvgpu_async_trampoline;
    asyncRef[kIOAsyncCalloutRefconIndex] = (uint64_t)(uintptr_t)client;

    mach_port_t wakePort = IONotificationPortGetMachPort(client->notify_port);
    uint64_t in[1] = { vector_mask };
    kern_return_t kr = IOConnectCallAsyncScalarMethod(
        client->conn, kNVGPUMethodRegisterIRQPort,
        wakePort, asyncRef, kIOAsyncCalloutCount,
        in, 1, NULL, NULL);
    return (kr == KERN_SUCCESS) ? 0 : (int)kr;
}

int nvgpu_reset(NVGPUClient *client, uint32_t reset_type) {
    uint64_t in[1] = { reset_type };
    kern_return_t kr = IOConnectCallScalarMethod(
        client->conn, kNVGPUMethodResetDevice, in, 1, NULL, NULL);
    return (kr == KERN_SUCCESS) ? 0 : (int)kr;
}

int nvgpu_set_bus_control(NVGPUClient *client, bool mem_en, bool bus_master_en) {
    uint64_t in[2] = { mem_en ? 1ULL : 0ULL, bus_master_en ? 1ULL : 0ULL };
    kern_return_t kr = IOConnectCallScalarMethod(
        client->conn, kNVGPUMethodSetBusControl, in, 2, NULL, NULL);
    return (kr == KERN_SUCCESS) ? 0 : (int)kr;
}

int nvgpu_get_pcie_path(NVGPUClient *client, NVGPUPCIePathInfo *out_path) {
    if (!client || !out_path) {
        return kIOReturnBadArgument;
    }
    size_t outSize = sizeof(NVGPUPCIePathInfo);
    kern_return_t kr = IOConnectCallStructMethod(
        client->conn, kNVGPUMethodGetPCIePath,
        NULL, 0, out_path, &outSize);
    return (kr == KERN_SUCCESS) ? 0 : (int)kr;
}

int nvgpu_tune_pcie(NVGPUClient *client, uint32_t req_mps_bytes, uint32_t req_mrrs_bytes, NVGPUPCIePathInfo *out_path) {
    if (!client) {
        return kIOReturnBadArgument;
    }
    NVGPUPCIePathInfo localPath;
    NVGPUPCIePathInfo *dst = out_path ? out_path : &localPath;
    uint64_t in[2] = { req_mps_bytes, req_mrrs_bytes };
    size_t outSize = sizeof(NVGPUPCIePathInfo);
    kern_return_t kr = IOConnectCallMethod(
        client->conn, kNVGPUMethodTunePCIe,
        in, 2, NULL, 0,
        NULL, NULL,
        dst, &outSize);
    return (kr == KERN_SUCCESS) ? 0 : (int)kr;
}

int nvgpu_resize_bar1(NVGPUClient *client, uint64_t target_size_mb) {
    if (!client) {
        return kIOReturnBadArgument;
    }
    nvgpu_unmap_bar(client, 1);
    nvgpu_unmap_bar(client, 2);
    uint64_t in[1] = { target_size_mb };
    size_t outSize = sizeof(NVGPUDeviceInfo);
    kern_return_t kr = IOConnectCallMethod(
        client->conn, kNVGPUMethodResizeBar,
        in, 1, NULL, 0,
        NULL, NULL,
        &client->info, &outSize);
    return (kr == KERN_SUCCESS) ? 0 : (int)kr;
}
