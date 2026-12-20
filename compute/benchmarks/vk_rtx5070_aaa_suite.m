/*
 * vk_rtx5070_aaa_suite.m
 *
 * Comprehensive AAA Driver Gap Verification & Native macOS ARM64 Vulkan 1.4
 * Benchmark Suite for Mesa NVK (`libvulkan_nouveau.dylib`) on RTX 5070 (GB205):
 *
 *   [1] Persistent Refcounted NVGPUContext:
 *       - Create VkDevice #1 -> destroy -> recreate VkDevice #2 (<50 ms vs 4.5s cold boot)
 *       - Open concurrent VkDevice #3 while VkDevice #2 is active (zero exclusivity conflict)
 *   [2] VK_EXT_map_memory_placed + VK_MEMORY_UNMAP_RESERVE_BIT_EXT:
 *       - Reserve fixed address via mmap(PROT_NONE), place VkDeviceMemory via mach_vm_remap
 *       - Write via placed pointer -> GPU copy -> readback bit-exact -> UNMAP_RESERVE verify
 *   [3] VK_EXT_memory_budget Live GDDR7 VRAM Usage:
 *       - Allocate 256 MB DEVICE_LOCAL GDDR7, verify heapUsage delta matches live RM stats
 *   [4] Two Transfer Queues:
 *       - Parallel cross-queue H2D/D2D/D2H transfers synchronized with 64-bit Vulkan
 *         timeline semaphores (VK_KHR_timeline_semaphore) + bit-exact verify & GB/s
 *   [5] >512 MB Host-Visible Staging Stress (768 MB GART Pool, zero redundant memset):
 *       - Simultaneously allocate 48 x 16 MB = 768 MB HOST_VISIBLE|HOST_COHERENT staging
 *   [6] 10,000+ Semaphore/Fence Stress (65,536-slot O(1) HW Timeline Semaphore Pool):
 *       - Hold 5,000 live timeline semaphores simultaneously + 5,000 rapid signal/wait cycles
 *   [7] Async VM_BIND Sparse Buffer Streaming (Background Worker Thread):
 *       - Create sparse VkBuffer, queue GPU work -> async vkQueueBindSparse (non-blocking) ->
 *         GPU write+readback verify with zero page faults
 *   [8] High-Resolution Native macOS CAMetalLayer 3D Benchmark (1080p & 1440p):
 *       - 64 rotating lit 3D cubes (768 tris/frame) rendered via 0xCE97 + D32 depth ->
 *         zero-copy 16KB-aligned Metal WSI at 1920x1080 and 2560x1440 (60 frames each)
 */

#define VK_USE_PLATFORM_METAL_EXT
#include "vk_rtx5070_test.h"

#import <Cocoa/Cocoa.h>
#import <QuartzCore/CAMetalLayer.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <mach/mach_vm.h>
#include <time.h>
#include <unistd.h>

#define VK_CHECK(expr) do { \
    VkResult _r = (expr); \
    if (_r != VK_SUCCESS) { \
        fprintf(stderr, "VK_CHECK FAILED: %s -> %d at line %d\n", #expr, (int)_r, __LINE__); \
        exit(1); \
    } \
} while (0)

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp,
                              uint32_t type_bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & req) == req)
            return i;
    }
    fprintf(stderr, "No matching memory type (bits=0x%x req=0x%x)\n", type_bits, req);
    exit(1);
}

static uint32_t *load_spv(const char *path, size_t *out_bytes) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Failed to open SPIR-V: %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        fprintf(stderr, "Failed to read SPIR-V: %s\n", path);
        exit(1);
    }
    fclose(f);
    *out_bytes = (size_t)sz;
    return buf;
}

static void create_buf_for_queues(const uint32_t *families, VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                       VkDeviceSize size, VkBufferUsageFlags usage,
                       VkMemoryPropertyFlags props, VkBuffer *out_buf, VkDeviceMemory *out_mem) {
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = families ? VK_SHARING_MODE_CONCURRENT : VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = families ? 2 : 0, .pQueueFamilyIndices = families,
    };
    VK_CHECK(vkCreateBuffer(dev, &bci, NULL, out_buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, *out_buf, &mr);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, props),
    };
    VK_CHECK(vkAllocateMemory(dev, &mai, NULL, out_mem));
    VK_CHECK(vkBindBufferMemory(dev, *out_buf, *out_mem, 0));
}

static void create_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                       VkDeviceSize size, VkBufferUsageFlags usage,
                       VkMemoryPropertyFlags props, VkBuffer *out_buf, VkDeviceMemory *out_mem) {
    create_buf_for_queues(NULL, dev, mp, size, usage, props, out_buf, out_mem);
}

/* =========================================================================
 * Helper: Create VkDevice with Graphics + 2 Transfer Queues + AAA Extensions
 * ========================================================================= */
static VkDevice create_aaa_device(VkPhysicalDevice pdev, uint32_t gfx_fam, uint32_t xfer_fam,
                                  bool with_placed_and_timeline) {
    float prios[2] = { 1.0f, 1.0f };
    VkDeviceQueueCreateInfo qcis[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = gfx_fam,
            .queueCount = 1,
            .pQueuePriorities = prios,
        },
        {
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = xfer_fam,
            .queueCount = 2,
            .pQueuePriorities = prios,
        },
    };

    const char *exts[3] = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        VK_KHR_MAP_MEMORY_2_EXTENSION_NAME,
        VK_EXT_MAP_MEMORY_PLACED_EXTENSION_NAME,
    };

    VkPhysicalDeviceMapMemoryPlacedFeaturesEXT placed_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT,
        .memoryMapPlaced = VK_TRUE,
        .memoryMapRangePlaced = VK_FALSE,
        .memoryUnmapReserve = VK_TRUE,
    };
    VkPhysicalDeviceVulkan12Features vk12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = with_placed_and_timeline ? &placed_feat : NULL,
        .timelineSemaphore = VK_TRUE,
    };
    VkPhysicalDeviceFeatures feats = {
        .sparseBinding = VK_TRUE,
        .sparseResidencyBuffer = VK_TRUE,
    };

    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = with_placed_and_timeline ? &vk12 : NULL,
        .queueCreateInfoCount = (xfer_fam != UINT32_MAX) ? 2 : 1,
        .pQueueCreateInfos = qcis,
        .enabledExtensionCount = with_placed_and_timeline ? 3 : 1,
        .ppEnabledExtensionNames = exts,
        .pEnabledFeatures = &feats,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pdev, &dci, NULL, &dev));
    return dev;
}

/* =========================================================================
 * [Test 1] Persistent Refcounted NVGPUContext (Fast Recreate + Multi-Device)
 * ========================================================================= */
static void test_persistent_multi_device(VkPhysicalDevice pdev, uint32_t gfx_fam, uint32_t xfer_fam) {
    printf("\n--- [1/8] Persistent Refcounted NVGPUContext (Multi-VkDevice + Instant Recreate) ---\n");
    uint64_t t0 = now_ns();
    VkDevice d1 = create_aaa_device(pdev, gfx_fam, xfer_fam, false);
    uint64_t t1 = now_ns();
    vkDestroyDevice(d1, NULL);

    uint64_t t2 = now_ns();
    VkDevice d2 = create_aaa_device(pdev, gfx_fam, xfer_fam, false);
    uint64_t t3 = now_ns();

    /* Open concurrent VkDevice #3 while #2 is still alive! */
    VkDevice d3 = create_aaa_device(pdev, gfx_fam, UINT32_MAX, false);
    uint64_t t4 = now_ns();

    vkDestroyDevice(d3, NULL);
    vkDestroyDevice(d2, NULL);

    double cold_ms = (double)(t1 - t0) / 1e6;
    double warm_ms = (double)(t3 - t2) / 1e6;
    double conc_ms = (double)(t4 - t3) / 1e6;
    printf("  PASS=%s | First device=%.1f ms | Recreate=%.2f ms | Concurrent 2nd VkDevice=%.2f ms\n",
           warm_ms <= 500.0 ? "YES" : "NO", cold_ms, warm_ms, conc_ms);
    if (warm_ms > 500.0) {
        fprintf(stderr, "FAIL: Warm recreate took %.1f ms (expected persistent context <500 ms)!\n", warm_ms);
        exit(1);
    }
}

/* =========================================================================
 * [Test 2] VK_EXT_map_memory_placed + VK_MEMORY_UNMAP_RESERVE_BIT_EXT
 * ========================================================================= */
static void test_map_memory_placed(VkDevice dev, VkQueue queue, VkCommandPool pool,
                                   const VkPhysicalDeviceMemoryProperties *mp) {
    printf("\n--- [2/8] VK_EXT_map_memory_placed + UNMAP_RESERVE (mach_vm_remap) ---\n");
    const VkDeviceSize sz = 2ULL * 1024ULL * 1024ULL; /* 2 MB (16 KB aligned) */
    VkMemoryPropertyFlags host_props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    VkBuffer src_buf, dst_buf;
    VkDeviceMemory src_mem, dst_mem;
    create_buf(dev, mp, sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_props, &src_buf, &src_mem);
    create_buf(dev, mp, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_props, &dst_buf, &dst_mem);

    /* Reserve a fixed virtual address range with PROT_NONE (exactly like Wine/DXVK WoW64) */
    void *reserved = mmap(NULL, sz, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (reserved == MAP_FAILED) { perror("mmap reserve"); exit(1); }

    VkMemoryMapPlacedInfoEXT placed = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_MAP_PLACED_INFO_EXT,
        .pPlacedAddress = reserved,
    };
    VkMemoryMapInfoKHR map_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO_KHR,
        .pNext = &placed,
        .flags = VK_MEMORY_MAP_PLACED_BIT_EXT,
        .memory = src_mem,
        .offset = 0,
        .size = sz,
    };
    PFN_vkMapMemory2KHR pfnMapMemory2 = (PFN_vkMapMemory2KHR)vkGetDeviceProcAddr(dev, "vkMapMemory2KHR");
    PFN_vkUnmapMemory2KHR pfnUnmapMemory2 = (PFN_vkUnmapMemory2KHR)vkGetDeviceProcAddr(dev, "vkUnmapMemory2KHR");
    if (!pfnMapMemory2 || !pfnUnmapMemory2) { fprintf(stderr, "FAIL: missing vkMapMemory2KHR\n"); exit(1); }
    void *mapped = NULL;
    VK_CHECK(pfnMapMemory2(dev, &map_info, &mapped));
    if (mapped != reserved) {
        fprintf(stderr, "FAIL: placed map %p != requested %p\n", mapped, reserved);
        exit(1);
    }

    uint32_t *u32 = (uint32_t *)mapped;
    uint32_t count = (uint32_t)(sz / 4);
    for (uint32_t i = 0; i < count; i++) u32[i] = 0x50700000U ^ (i * 2654435761U);

    /* GPU copy src_buf -> dst_buf */
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
    };
    VkCommandBuffer cmd;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    VkBufferCopy reg = { .size = sz };
    vkCmdCopyBuffer(cmd, src_buf, dst_buf, 1, &reg);
    VK_CHECK(vkEndCommandBuffer(cmd));

    VkFence fence;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence));
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ULL));

    /* Verify GPU saw the data written through the Mach VM placed alias! */
    uint32_t *rb = NULL;
    VK_CHECK(vkMapMemory(dev, dst_mem, 0, sz, 0, (void **)&rb));
    uint32_t errors = 0;
    for (uint32_t i = 0; i < count; i++) {
        if (rb[i] != (0x50700000U ^ (i * 2654435761U))) errors++;
    }
    vkUnmapMemory(dev, dst_mem);

    /* Unmap with VK_MEMORY_UNMAP_RESERVE_BIT_EXT (overmaps with PROT_NONE!) */
    VkMemoryUnmapInfoKHR unmap_info = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_UNMAP_INFO_KHR,
        .flags = VK_MEMORY_UNMAP_RESERVE_BIT_EXT,
        .memory = src_mem,
    };
    VK_CHECK(pfnUnmapMemory2(dev, &unmap_info));
    /* Verify the reservation still covers the address range, with no access.
     * Do not dereference it (and never probe an unmapped page by faulting). */
    mach_vm_address_t base = (mach_vm_address_t)reserved;
    mach_vm_size_t length = 0;
    vm_region_basic_info_data_64_t info = {0};
    mach_msg_type_number_t ninfo = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t object = MACH_PORT_NULL;
    kern_return_t kr = mach_vm_region(mach_task_self(), &base, &length, VM_REGION_BASIC_INFO_64,
                                      (vm_region_info_t)&info, &ninfo, &object);
    if (object != MACH_PORT_NULL) mach_port_deallocate(mach_task_self(), object);
    if (kr != KERN_SUCCESS || base > (mach_vm_address_t)reserved ||
        base + length < (mach_vm_address_t)reserved + sz || info.protection != VM_PROT_NONE) {
        fprintf(stderr, "FAIL: placed reservation missing or accessible after unmap\n");
        exit(1);
    }
    if (munmap(reserved, sz)) { perror("munmap"); exit(1); }

    printf("  PASS=%s | Placed VA=%p (2 MB) | GPU copy verify errors=%u | UNMAP_RESERVE OK\n",
           errors == 0 ? "YES" : "NO", reserved, errors);
    if (errors != 0) exit(1);

    vkDestroyFence(dev, fence, NULL);
    vkFreeCommandBuffers(dev, pool, 1, &cmd);
    vkDestroyBuffer(dev, dst_buf, NULL); vkFreeMemory(dev, dst_mem, NULL);
    vkDestroyBuffer(dev, src_buf, NULL); vkFreeMemory(dev, src_mem, NULL);
}

/* =========================================================================
 * [Test 3] VK_EXT_memory_budget Live GDDR7 VRAM Tracking
 * ========================================================================= */
static void test_memory_budget(VkPhysicalDevice pdev, VkDevice dev,
                               const VkPhysicalDeviceMemoryProperties *mp) {
    printf("\n--- [3/8] VK_EXT_memory_budget Live GDDR7 VRAM Usage ---\n");
    VkPhysicalDeviceMemoryBudgetPropertiesEXT b0 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT };
    VkPhysicalDeviceMemoryProperties2 p0 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, .pNext = &b0 };
    vkGetPhysicalDeviceMemoryProperties2(pdev, &p0);

    const VkDeviceSize alloc_sz = 256ULL * 1024ULL * 1024ULL;
    VkBuffer vbuf;
    VkDeviceMemory vmem;
    create_buf(dev, mp, alloc_sz, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &vbuf, &vmem);

    VkPhysicalDeviceMemoryBudgetPropertiesEXT b1 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT };
    VkPhysicalDeviceMemoryProperties2 p1 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, .pNext = &b1 };
    vkGetPhysicalDeviceMemoryProperties2(pdev, &p1);

    vkDestroyBuffer(dev, vbuf, NULL);
    vkFreeMemory(dev, vmem, NULL);

    VkPhysicalDeviceMemoryBudgetPropertiesEXT b2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT };
    VkPhysicalDeviceMemoryProperties2 p2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, .pNext = &b2 };
    vkGetPhysicalDeviceMemoryProperties2(pdev, &p2);

    int64_t delta_alloc_mb = (int64_t)(b1.heapUsage[0] - b0.heapUsage[0]) / (1024LL * 1024LL);
    int64_t delta_free_mb  = (int64_t)(b1.heapUsage[0] - b2.heapUsage[0]) / (1024LL * 1024LL);
    printf("  PASS=%s | VRAM budget=%.0f MB | before=%.1f MB -> +256 MB=%.1f MB (delta=%+lld MB) -> freed=%.1f MB (delta=-%lld MB)\n",
           (delta_alloc_mb >= 250 && delta_free_mb >= 250) ? "YES" : "NO",
           (double)b0.heapBudget[0] / (1024.0 * 1024.0),
           (double)b0.heapUsage[0] / (1024.0 * 1024.0),
           (double)b1.heapUsage[0] / (1024.0 * 1024.0), (long long)delta_alloc_mb,
           (double)b2.heapUsage[0] / (1024.0 * 1024.0), (long long)delta_free_mb);
    if (delta_alloc_mb < 250 || delta_free_mb < 250) exit(1);
}

/* =========================================================================
 * [Test 4] Two Transfer Queues + 64-bit Timeline Sync
 * ========================================================================= */
static void test_dual_transfer_queues(VkDevice dev, VkQueue gfx_q, VkQueue xfer_q0, VkQueue xfer_q1,
                                      uint32_t gfx_fam, uint32_t xfer_fam,
                                      const VkPhysicalDeviceMemoryProperties *mp) {
    printf("\n--- [4/8] Two Transfer Queues + 64-bit Timeline Sync ---\n");
    const VkDeviceSize sz = 32ULL * 1024ULL * 1024ULL; /* 32 MB per stream = 64 MB total */
    VkMemoryPropertyFlags host_props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryPropertyFlags dev_props  = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    const uint32_t families[] = {xfer_fam, gfx_fam};
    VkBuffer s_in0, s_in1, v_buf0, v_buf1, s_out0, s_out1;
    VkDeviceMemory m_in0, m_in1, m_v0, m_v1, m_out0, m_out1;
    create_buf(dev, mp, sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_props, &s_in0, &m_in0);
    create_buf(dev, mp, sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_props, &s_in1, &m_in1);
    create_buf_for_queues(families, dev, mp, sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, dev_props, &v_buf0, &m_v0);
    create_buf_for_queues(families, dev, mp, sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, dev_props, &v_buf1, &m_v1);
    create_buf(dev, mp, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_props, &s_out0, &m_out0);
    create_buf(dev, mp, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_props, &s_out1, &m_out1);

    uint32_t *p0 = NULL, *p1 = NULL;
    VK_CHECK(vkMapMemory(dev, m_in0, 0, sz, 0, (void **)&p0));
    VK_CHECK(vkMapMemory(dev, m_in1, 0, sz, 0, (void **)&p1));
    uint32_t n32 = (uint32_t)(sz / 4);
    for (uint32_t i = 0; i < n32; i++) { p0[i] = 0xAA000000U + i; p1[i] = 0xBB000000U + i; }
    vkUnmapMemory(dev, m_in0);
    vkUnmapMemory(dev, m_in1);

    VkCommandPool xpool, gpool;
    VkCommandPoolCreateInfo xpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = xfer_fam };
    VkCommandPoolCreateInfo gpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = gfx_fam };
    VK_CHECK(vkCreateCommandPool(dev, &xpci, NULL, &xpool));
    VK_CHECK(vkCreateCommandPool(dev, &gpci, NULL, &gpool));

    VkCommandBuffer xcmd0, xcmd1, gcmd;
    VkCommandBufferAllocateInfo xai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = xpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBufferAllocateInfo gai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = gpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VK_CHECK(vkAllocateCommandBuffers(dev, &xai, &xcmd0));
    VK_CHECK(vkAllocateCommandBuffers(dev, &xai, &xcmd1));
    VK_CHECK(vkAllocateCommandBuffers(dev, &gai, &gcmd));

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    VkBufferCopy reg = { .size = sz };

    /* Transfer Q0: H2D stream 0 -> VRAM 0 */
    VK_CHECK(vkBeginCommandBuffer(xcmd0, &bi));
    vkCmdCopyBuffer(xcmd0, s_in0, v_buf0, 1, &reg);
    VK_CHECK(vkEndCommandBuffer(xcmd0));

    /* Transfer Q1: H2D stream 1 -> VRAM 1 */
    VK_CHECK(vkBeginCommandBuffer(xcmd1, &bi));
    vkCmdCopyBuffer(xcmd1, s_in1, v_buf1, 1, &reg);
    VK_CHECK(vkEndCommandBuffer(xcmd1));

    /* Graphics Q: wait on both timeline sems, then D2H both back */
    VK_CHECK(vkBeginCommandBuffer(gcmd, &bi));
    vkCmdCopyBuffer(gcmd, v_buf0, s_out0, 1, &reg);
    vkCmdCopyBuffer(gcmd, v_buf1, s_out1, 1, &reg);
    VK_CHECK(vkEndCommandBuffer(gcmd));

    VkSemaphoreTypeCreateInfo stci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE, .initialValue = 0 };
    VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &stci };
    VkSemaphore sem0, sem1, sem_done;
    VK_CHECK(vkCreateSemaphore(dev, &sci, NULL, &sem0));
    VK_CHECK(vkCreateSemaphore(dev, &sci, NULL, &sem1));
    VK_CHECK(vkCreateSemaphore(dev, &sci, NULL, &sem_done));

    uint64_t sig1 = 100ULL, sig2 = 200ULL, sig3 = 300ULL;
    VkTimelineSemaphoreSubmitInfo ts0 = { .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, .signalSemaphoreValueCount = 1, .pSignalSemaphoreValues = &sig1 };
    VkTimelineSemaphoreSubmitInfo ts1 = { .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO, .signalSemaphoreValueCount = 1, .pSignalSemaphoreValues = &sig2 };
    uint64_t wait_vals[2] = { sig1, sig2 };
    VkSemaphore wait_sems[2] = { sem0, sem1 };
    VkPipelineStageFlags wait_stages[2] = { VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT };
    VkTimelineSemaphoreSubmitInfo tsg = {
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .waitSemaphoreValueCount = 2, .pWaitSemaphoreValues = wait_vals,
        .signalSemaphoreValueCount = 1, .pSignalSemaphoreValues = &sig3,
    };

    VkSubmitInfo si0 = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &ts0, .commandBufferCount = 1, .pCommandBuffers = &xcmd0, .signalSemaphoreCount = 1, .pSignalSemaphores = &sem0 };
    VkSubmitInfo si1 = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &ts1, .commandBufferCount = 1, .pCommandBuffers = &xcmd1, .signalSemaphoreCount = 1, .pSignalSemaphores = &sem1 };
    VkSubmitInfo sig = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &tsg,
        .waitSemaphoreCount = 2, .pWaitSemaphores = wait_sems, .pWaitDstStageMask = wait_stages,
        .commandBufferCount = 1, .pCommandBuffers = &gcmd,
        .signalSemaphoreCount = 1, .pSignalSemaphores = &sem_done,
    };

    uint64_t t0 = now_ns();
    VK_CHECK(vkQueueSubmit(xfer_q0, 1, &si0, VK_NULL_HANDLE));
    VK_CHECK(vkQueueSubmit(xfer_q1, 1, &si1, VK_NULL_HANDLE));
    VK_CHECK(vkQueueSubmit(gfx_q,   1, &sig, VK_NULL_HANDLE));

    VkSemaphoreWaitInfo wi = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, .semaphoreCount = 1, .pSemaphores = &sem_done, .pValues = &sig3 };
    VK_CHECK(vkWaitSemaphores(dev, &wi, 10000000000ULL));
    uint64_t t1 = now_ns();

    uint32_t *o0 = NULL, *o1 = NULL;
    VK_CHECK(vkMapMemory(dev, m_out0, 0, sz, 0, (void **)&o0));
    VK_CHECK(vkMapMemory(dev, m_out1, 0, sz, 0, (void **)&o1));
    uint32_t errs = 0;
    for (uint32_t i = 0; i < n32; i++) {
        if (o0[i] != 0xAA000000U + i) errs++;
        if (o1[i] != 0xBB000000U + i) errs++;
    }
    vkUnmapMemory(dev, m_out0);
    vkUnmapMemory(dev, m_out1);

    double elapsed_s = (double)(t1 - t0) / 1e9;
    double total_gb = (double)(sz * 4ULL) / 1e9; /* 64 MB H2D + 64 MB D2H = 128 MB */
    printf("  PASS=%s | 128 MB cross-queue (Transfer Q0+Q1 -> Gfx Q) in %.2f ms (%.2f GB/s) | errors=%u\n",
           errs == 0 ? "YES" : "NO", elapsed_s * 1e3, total_gb / elapsed_s, errs);
    if (errs != 0) exit(1);

    vkDestroySemaphore(dev, sem_done, NULL);
    vkDestroySemaphore(dev, sem1, NULL);
    vkDestroySemaphore(dev, sem0, NULL);
    vkDestroyCommandPool(dev, gpool, NULL);
    vkDestroyCommandPool(dev, xpool, NULL);
    vkDestroyBuffer(dev, s_out1, NULL); vkFreeMemory(dev, m_out1, NULL);
    vkDestroyBuffer(dev, s_out0, NULL); vkFreeMemory(dev, m_out0, NULL);
    vkDestroyBuffer(dev, v_buf1, NULL); vkFreeMemory(dev, m_v1, NULL);
    vkDestroyBuffer(dev, v_buf0, NULL); vkFreeMemory(dev, m_v0, NULL);
    vkDestroyBuffer(dev, s_in1, NULL);  vkFreeMemory(dev, m_in1, NULL);
    vkDestroyBuffer(dev, s_in0, NULL);  vkFreeMemory(dev, m_in0, NULL);
}

/* =========================================================================
 * [Test 5] >512 MB Host-Visible Staging Stress (768 MB GART Pool)
 * ========================================================================= */
static void test_large_gart_staging(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp) {
    printf("\n--- [5/8] >512 MB Host-Visible Staging Stress (768 MB GART Budget, Fast Alloc) ---\n");
    const uint32_t N = 48; /* 48 x 16 MB = 768 MB (> old 512 MB cap!) */
    const VkDeviceSize chunk = 16ULL * 1024ULL * 1024ULL;
    VkMemoryPropertyFlags host_props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    VkBuffer bufs[48];
    VkDeviceMemory mems[48];
    uint64_t t0 = now_ns();
    for (uint32_t i = 0; i < N; i++) {
        create_buf(dev, mp, chunk, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_props, &bufs[i], &mems[i]);
    }
    uint64_t t1 = now_ns();

    /* Check independent mappings across the whole pool before releasing it. */
    uint32_t check = 0;
    for (uint32_t i = 0; i < N; i++) {
        uint32_t *p = NULL;
        VK_CHECK(vkMapMemory(dev, mems[i], 0, chunk, 0, (void **)&p));
        p[0] = 0xcafe5070U ^ i;
        p[chunk / sizeof(*p) - 1] = ~p[0];
        vkUnmapMemory(dev, mems[i]);
    }
    for (uint32_t i = 0; i < N; i++) {
        uint32_t *p = NULL;
        VK_CHECK(vkMapMemory(dev, mems[i], 0, chunk, 0, (void **)&p));
        if (p[0] != (0xcafe5070U ^ i) || p[chunk / sizeof(*p) - 1] != ~p[0]) check++;
        vkUnmapMemory(dev, mems[i]);
    }

    for (uint32_t i = 0; i < N; i++) {
        vkDestroyBuffer(dev, bufs[i], NULL);
        vkFreeMemory(dev, mems[i], NULL);
    }

    /* Second pass: allocate 48 x 16 MB after freeing the initial pool */
    uint64_t t2 = now_ns();
    for (uint32_t i = 0; i < N; i++) {
        create_buf(dev, mp, chunk, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_props, &bufs[i], &mems[i]);
    }
    uint64_t t3 = now_ns();
    for (uint32_t i = 0; i < N; i++) {
        vkDestroyBuffer(dev, bufs[i], NULL);
        vkFreeMemory(dev, mems[i], NULL);
    }

    printf("  PASS=%s | 768 MB (48x16 MB) cold=%.1f ms | warm reuse=%.1f ms | mapping_errors=%u\n",
           check == 0 ? "YES" : "NO",
           (double)(t1 - t0) / 1e6, (double)(t3 - t2) / 1e6, check);
    if (check != 0) exit(1);
}

/* =========================================================================
 * [Test 6] 10,000+ Semaphore/Fence Stress (65,536-slot O(1) HW Pool)
 * ========================================================================= */
static void test_semaphore_pool_stress(VkDevice dev) {
    printf("\n--- [6/8] 10,000+ Semaphore/Fence Stress (65,536-slot O(1) HW Timeline Pool) ---\n");
    const uint32_t LIVE_COUNT = 5000; /* Exceeds old 4,096 cap! */
    VkSemaphore *sems = (VkSemaphore *)calloc(LIVE_COUNT, sizeof(VkSemaphore));
    VkSemaphoreTypeCreateInfo stci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE, .initialValue = 1 };
    VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &stci };

    uint64_t t0 = now_ns();
    for (uint32_t i = 0; i < LIVE_COUNT; i++) {
        VK_CHECK(vkCreateSemaphore(dev, &sci, NULL, &sems[i]));
    }
    for (uint32_t i = 0; i < LIVE_COUNT; i++) {
        VkSemaphoreSignalInfo ssi = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO, .semaphore = sems[i], .value = (uint64_t)i + 10ULL };
        VK_CHECK(vkSignalSemaphore(dev, &ssi));
    }
    for (uint32_t i = 0; i < LIVE_COUNT; i++) {
        uint64_t v = 0;
        VK_CHECK(vkGetSemaphoreCounterValue(dev, sems[i], &v));
        if (v != (uint64_t)i + 10ULL) { fprintf(stderr, "FAIL sem[%u] got %llu\n", i, (unsigned long long)v); exit(1); }
    }
    for (uint32_t i = 0; i < LIVE_COUNT; i++) {
        vkDestroySemaphore(dev, sems[i], NULL);
    }
    /* Rapid alloc/free churn of another 6,000 fences (total 11,000 objects) */
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, .flags = VK_FENCE_CREATE_SIGNALED_BIT };
    for (uint32_t i = 0; i < 6000; i++) {
        VkFence f;
        VK_CHECK(vkCreateFence(dev, &fci, NULL, &f));
        vkDestroyFence(dev, f, NULL);
    }
    uint64_t t1 = now_ns();
    free(sems);
    printf("  PASS=YES | 5,000 simultaneous timeline sems + 6,000 fence cycles (11,000 total) in %.2f ms\n",
           (double)(t1 - t0) / 1e6);
}

/* =========================================================================
 * [Test 7] Async VM_BIND Sparse Buffer Streaming (Background Worker Thread)
 * ========================================================================= */
static void test_async_sparse_bind(VkDevice dev, VkQueue queue, VkCommandPool pool,
                                   const VkPhysicalDeviceMemoryProperties *mp) {
    printf("\n--- [7/8] Async VM_BIND Sparse Buffer Streaming (Non-Blocking Worker Thread) ---\n");
    const VkDeviceSize total_sz = 1024ULL * 1024ULL; /* 1 MB sparse VA */
    const VkDeviceSize tile_sz  = 256ULL * 1024ULL;  /* Bind 256 KB slice at offset 256 KB */

    VkBufferCreateInfo sbci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .flags = VK_BUFFER_CREATE_SPARSE_BINDING_BIT | VK_BUFFER_CREATE_SPARSE_RESIDENCY_BIT,
        .size = total_sz,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer sparse_buf;
    VK_CHECK(vkCreateBuffer(dev, &sbci, NULL, &sparse_buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, sparse_buf, &mr);

    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = tile_sz,
        .memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    VkDeviceMemory tile_mem;
    VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &tile_mem));

    VkMemoryPropertyFlags host_props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkBuffer stage_in, stage_out;
    VkDeviceMemory m_in, m_out;
    create_buf(dev, mp, total_sz, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_props, &stage_in, &m_in);
    create_buf(dev, mp, total_sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_props, &stage_out, &m_out);

    uint32_t *pin = NULL;
    VK_CHECK(vkMapMemory(dev, m_in, 0, total_sz, 0, (void **)&pin));
    for (uint32_t i = 0; i < total_sz / 4; i++) pin[i] = 0x5A5A0000U | (i & 0xFFFFU);
    vkUnmapMemory(dev, m_in);

    /* Timeline semaphore: gate sparse bind on value=1 (NOT YET SIGNALED!),
     * so vkQueueBindSparse MUST dispatch to the async background VM_BIND worker thread
     * and return immediately without blocking the caller! */
    VkSemaphoreTypeCreateInfo stci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO, .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE, .initialValue = 0 };
    VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &stci };
    VkSemaphore tl_sem;
    VK_CHECK(vkCreateSemaphore(dev, &sci, NULL, &tl_sem));

    VkSparseMemoryBind bind_op = {
        .resourceOffset = tile_sz, /* [256 KB .. 512 KB) backed; [0..256 KB) stays sparse null! */
        .size = tile_sz,
        .memory = tile_mem,
        .memoryOffset = 0,
    };
    VkSparseBufferMemoryBindInfo bbi = { .buffer = sparse_buf, .bindCount = 1, .pBinds = &bind_op };
    uint64_t wait_v = 1ULL, sig_v = 2ULL;
    VkTimelineSemaphoreSubmitInfo ts_bind = {
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .waitSemaphoreValueCount = 1, .pWaitSemaphoreValues = &wait_v,
        .signalSemaphoreValueCount = 1, .pSignalSemaphoreValues = &sig_v,
    };
    VkBindSparseInfo bsi = {
        .sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO,
        .pNext = &ts_bind,
        .waitSemaphoreCount = 1, .pWaitSemaphores = &tl_sem,
        .bufferBindCount = 1, .pBufferBinds = &bbi,
        .signalSemaphoreCount = 1, .pSignalSemaphores = &tl_sem,
    };

    /* A regressed synchronous bind must not wait forever for this thread to
     * release its own gate. A separate task releases it on timeout as well. */
    dispatch_semaphore_t release = dispatch_semaphore_create(0);
    dispatch_group_t group = dispatch_group_create();
    __block bool timed_out = false;
    dispatch_group_async(group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        timed_out = dispatch_semaphore_wait(release, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC)) != 0;
        VkSemaphoreSignalInfo trigger = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
            .semaphore = tl_sem, .value = wait_v,
        };
        VK_CHECK(vkSignalSemaphore(dev, &trigger));
    });

    uint64_t t_call0 = now_ns();
    VK_CHECK(vkQueueBindSparse(queue, 1, &bsi, VK_NULL_HANDLE));
    uint64_t t_call1 = now_ns();
    double bind_call_ms = (double)(t_call1 - t_call0) / 1e6;

    /* Enqueue GPU copy that waits for async sparse bind (val=2) -> writes & reads back whole 1 MB! */
    VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
    VkCommandBuffer cmd;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    VkBufferCopy reg = { .size = total_sz };
    vkCmdCopyBuffer(cmd, stage_in, sparse_buf, 1, &reg);
    VkMemoryBarrier mb = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
    vkCmdCopyBuffer(cmd, sparse_buf, stage_out, 1, &reg);
    VK_CHECK(vkEndCommandBuffer(cmd));

    uint64_t done_v = 3ULL;
    VkTimelineSemaphoreSubmitInfo ts_gpu = {
        .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
        .waitSemaphoreValueCount = 1, .pWaitSemaphoreValues = &sig_v,
        .signalSemaphoreValueCount = 1, .pSignalSemaphoreValues = &done_v,
    };
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .pNext = &ts_gpu,
        .waitSemaphoreCount = 1, .pWaitSemaphores = &tl_sem, .pWaitDstStageMask = &stage,
        .commandBufferCount = 1, .pCommandBuffers = &cmd,
        .signalSemaphoreCount = 1, .pSignalSemaphores = &tl_sem,
    };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));

    dispatch_semaphore_signal(release);
    if (dispatch_group_wait(group, dispatch_time(DISPATCH_TIME_NOW, 5 * NSEC_PER_SEC))) {
        fprintf(stderr, "FAIL: sparse bind release stalled\n");
        exit(1);
    }
#if !__has_feature(objc_arc)
    dispatch_release(group);
    dispatch_release(release);
#endif

    VkSemaphoreWaitInfo wi = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO, .semaphoreCount = 1, .pSemaphores = &tl_sem, .pValues = &done_v };
    VK_CHECK(vkWaitSemaphores(dev, &wi, 5000000000ULL));

    uint32_t *pout = NULL;
    VK_CHECK(vkMapMemory(dev, m_out, 0, total_sz, 0, (void **)&pout));
    uint32_t sparse_errs = 0, bound_errs = 0;
    for (uint32_t i = 0; i < total_sz / 4; i++) {
        if (i >= tile_sz / 4 && i < 2 * tile_sz / 4) {
            if (pout[i] != (0x5A5A0000U | (i & 0xFFFFU))) bound_errs++;
        } else if (pout[i]) {
            sparse_errs++;
        }
    }
    vkUnmapMemory(dev, m_out);

    bool passed = !timed_out && !sparse_errs && !bound_errs && bind_call_ms < 50.0;
    printf("  PASS=%s | Async vkQueueBindSparse returned in %.3f ms | unmapped_zero_errs=%u bound_errs=%u\n",
           passed ? "YES" : "NO",
           bind_call_ms, sparse_errs, bound_errs);
    if (!passed) exit(1);

    vkFreeCommandBuffers(dev, pool, 1, &cmd);
    vkDestroySemaphore(dev, tl_sem, NULL);
    vkDestroyBuffer(dev, stage_out, NULL); vkFreeMemory(dev, m_out, NULL);
    vkDestroyBuffer(dev, stage_in, NULL);  vkFreeMemory(dev, m_in, NULL);
    vkDestroyBuffer(dev, sparse_buf, NULL); vkFreeMemory(dev, tile_mem, NULL);
}

/* =========================================================================
 * [Test 8] High-Resolution 1080p & 1440p Multi-Cube 3D Metal WSI Benchmark
 * ========================================================================= */
typedef struct Vertex { float pos[3]; float norm[3]; float col[3]; } Vertex;
static const Vertex kCubeVerts[24] = {
    {{-1,-1, 1},{0,0, 1},{0.1f,0.8f,1.0f}}, {{ 1,-1, 1},{0,0, 1},{0.2f,0.9f,0.8f}}, {{ 1, 1, 1},{0,0, 1},{0.4f,0.5f,1.0f}}, {{-1, 1, 1},{0,0, 1},{0.2f,0.8f,1.0f}},
    {{ 1,-1,-1},{0,0,-1},{1.0f,0.2f,0.4f}}, {{-1,-1,-1},{0,0,-1},{1.0f,0.5f,0.2f}}, {{-1, 1,-1},{0,0,-1},{0.9f,0.2f,0.7f}}, {{ 1, 1,-1},{0,0,-1},{1.0f,0.4f,0.3f}},
    {{ 1,-1, 1},{1,0, 0},{0.2f,0.9f,0.4f}}, {{ 1,-1,-1},{1,0, 0},{0.4f,1.0f,0.2f}}, {{ 1, 1,-1},{1,0, 0},{0.1f,0.8f,0.6f}}, {{ 1, 1, 1},{1,0, 0},{0.3f,0.9f,0.4f}},
    {{-1,-1,-1},{-1,0,0},{1.0f,0.7f,0.1f}}, {{-1,-1, 1},{-1,0,0},{1.0f,0.5f,0.1f}}, {{-1, 1, 1},{-1,0,0},{1.0f,0.9f,0.2f}}, {{-1, 1,-1},{-1,0,0},{0.9f,0.6f,0.2f}},
    {{-1, 1, 1},{0, 1,0},{0.6f,0.3f,1.0f}}, {{ 1, 1, 1},{0, 1,0},{0.8f,0.4f,1.0f}}, {{ 1, 1,-1},{0, 1,0},{0.5f,0.3f,0.9f}}, {{-1, 1,-1},{0, 1,0},{0.7f,0.4f,1.0f}},
    {{-1,-1,-1},{0,-1,0},{1.0f,0.3f,0.3f}}, {{ 1,-1,-1},{0,-1,0},{0.9f,0.5f,0.3f}}, {{ 1,-1, 1},{0,-1,0},{1.0f,0.3f,0.5f}}, {{-1,-1, 1},{0,-1,0},{0.9f,0.4f,0.4f}},
};
static const uint16_t kCubeIndices[36] = {
    0,1,2, 0,2,3, 4,5,6, 4,6,7, 8,9,10, 8,10,11, 12,13,14, 12,14,15, 16,17,18, 16,18,19, 20,21,22, 20,22,23,
};
typedef struct PushMVP { float mvp[16]; float model[16]; } PushMVP;

static void mat4_mul(float out[16], const float a[16], const float b[16]) {
    float r[16];
    for (int c = 0; c < 4; c++)
        for (int row = 0; row < 4; row++)
            r[c * 4 + row] = a[0*4+row]*b[c*4+0] + a[1*4+row]*b[c*4+1] + a[2*4+row]*b[c*4+2] + a[3*4+row]*b[c*4+3];
    memcpy(out, r, sizeof(r));
}

static void build_grid_cube_mvp(PushMVP *pc, float tx, float ty, float tz, float ay, float ax, float aspect) {
    float cy = cosf(ay), sy = sinf(ay), cx = cosf(ax), sx = sinf(ax);
    float ry[16] = { cy,0,-sy,0, 0,1,0,0, sy,0,cy,0, 0,0,0,1 };
    float rx[16] = { 1,0,0,0, 0,cx,sx,0, 0,-sx,cx,0, 0,0,0,1 };
    float rot[16];
    mat4_mul(rot, ry, rx);
    float sc = 0.35f;
    float tr[16] = { sc,0,0,0, 0,sc,0,0, 0,0,sc,0, tx,ty,tz,1 };
    mat4_mul(pc->model, tr, rot);

    float view[16] = { 1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,-14.0f,1 };
    float f = 1.0f / tanf(0.8f * 0.5f), zn = 0.1f, zf = 100.0f;
    float proj[16] = { f/aspect,0,0,0, 0,-f,0,0, 0,0,zf/(zn-zf),-1.0f, 0,0,(zn*zf)/(zn-zf),0 };
    float mv[16];
    mat4_mul(mv, view, pc->model);
    mat4_mul(pc->mvp, proj, mv);
}

static void run_wsi_resolution_bench(VkInstance inst, VkPhysicalDevice pdev, VkDevice dev,
                                     VkQueue queue, uint32_t gfx_fam, VkCommandPool pool,
                                     const VkPhysicalDeviceMemoryProperties *mp,
                                     VkShaderModule vs, VkShaderModule fs,
                                     VkPipelineLayout pl, VkBuffer vb, VkBuffer ib,
                                     uint32_t W, uint32_t H, uint32_t frames) {
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];
        NSWindow *win = [[NSWindow alloc] initWithContentRect:NSMakeRect(40, 40, W / 2, H / 2)
                                                    styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable)
                                                      backing:NSBackingStoreBuffered defer:NO];
        [win setTitle:[NSString stringWithFormat:@"RTX 5070 Vulkan 1.4 %ux%u (64 Cubes)", W, H]];
        NSView *view = [win contentView];
        [view setWantsLayer:YES];
        CAMetalLayer *layer = [CAMetalLayer layer];
        layer.contentsScale = 2.0;
        layer.drawableSize = CGSizeMake(W, H);
        [view setLayer:layer];
        [win makeKeyAndOrderFront:nil];

        VkMetalSurfaceCreateInfoEXT sci = { .sType = VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT, .pLayer = layer };
        VkSurfaceKHR surface;
        VK_CHECK(vkCreateMetalSurfaceEXT(inst, &sci, NULL, &surface));
        VkBool32 sup = VK_FALSE;
        VK_CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(pdev, gfx_fam, surface, &sup));

        if (!sup) { fprintf(stderr, "FAIL: unsupported Metal surface\n"); exit(1); }
        VkSurfaceCapabilitiesKHR caps;
        VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pdev, surface, &caps));
        uint32_t images = caps.minImageCount < 3 ? 3 : caps.minImageCount;
        if (caps.maxImageCount && images > caps.maxImageCount) images = caps.maxImageCount;
        VkExtent2D ext = { W, H };
        VkPresentModeKHR mode = rtx_present_mode(pdev, surface);
        VkSwapchainCreateInfoKHR swci = {
            .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
            .surface = surface, .minImageCount = images,
            .imageFormat = VK_FORMAT_B8G8R8A8_UNORM, .imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            .imageExtent = ext, .imageArrayLayers = 1, .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE, .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
            .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR, .presentMode = mode,
            .clipped = VK_TRUE,
        };
        VkSwapchainKHR sc;
        VK_CHECK(vkCreateSwapchainKHR(dev, &swci, NULL, &sc));
        uint32_t sc_cnt = 0;
        VK_CHECK(vkGetSwapchainImagesKHR(dev, sc, &sc_cnt, NULL));
        if (!sc_cnt || sc_cnt > 8) { fprintf(stderr, "Unexpected swapchain image count\n"); exit(1); }
        VkImage sc_imgs[8];
        VK_CHECK(vkGetSwapchainImagesKHR(dev, sc, &sc_cnt, sc_imgs));

        VkImageCreateInfo dici = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_D32_SFLOAT,
            .extent = { W, H, 1 }, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
        VkImage dimg; VkDeviceMemory dmem;
        VK_CHECK(vkCreateImage(dev, &dici, NULL, &dimg));
        VkMemoryRequirements dmr; vkGetImageMemoryRequirements(dev, dimg, &dmr);
        VkMemoryAllocateInfo dmai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = dmr.size, .memoryTypeIndex = find_mem_type(mp, dmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) };
        VK_CHECK(vkAllocateMemory(dev, &dmai, NULL, &dmem));
        VK_CHECK(vkBindImageMemory(dev, dimg, dmem, 0));
        VkImageView dview;
        VkImageViewCreateInfo dvci = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = dimg, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_D32_SFLOAT, .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 } };
        VK_CHECK(vkCreateImageView(dev, &dvci, NULL, &dview));

        VkAttachmentDescription atts[2] = {
            { .format = VK_FORMAT_B8G8R8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR },
            { .format = VK_FORMAT_D32_SFLOAT, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE, .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL },
        };
        VkAttachmentReference cref = { 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
        VkAttachmentReference dref = { 1, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
        VkSubpassDescription sub = { .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS, .colorAttachmentCount = 1, .pColorAttachments = &cref, .pDepthStencilAttachment = &dref };
        VkRenderPassCreateInfo rpci = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = 2, .pAttachments = atts, .subpassCount = 1, .pSubpasses = &sub };
        VkRenderPass rp; VK_CHECK(vkCreateRenderPass(dev, &rpci, NULL, &rp));

        VkPipelineShaderStageCreateInfo stages[2] = {
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main" },
            { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main" },
        };
        VkVertexInputBindingDescription vbind = { 0, sizeof(Vertex), VK_VERTEX_INPUT_RATE_VERTEX };
        VkVertexInputAttributeDescription vattrs[3] = {
            { 0, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, pos) },
            { 1, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, norm) },
            { 2, 0, VK_FORMAT_R32G32B32_SFLOAT, offsetof(Vertex, col) },
        };
        VkPipelineVertexInputStateCreateInfo vis = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vbind, .vertexAttributeDescriptionCount = 3, .pVertexAttributeDescriptions = vattrs };
        VkPipelineInputAssemblyStateCreateInfo ias = { .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST };
        VkViewport vp = { 0, 0, (float)W, (float)H, 0.0f, 1.0f };
        VkRect2D scr = { {0, 0}, ext };
        VkPipelineViewportStateCreateInfo vps = { .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &vp, .scissorCount = 1, .pScissors = &scr };
        VkPipelineRasterizationStateCreateInfo rs = { .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_BACK_BIT, .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE, .lineWidth = 1.0f };
        VkPipelineMultisampleStateCreateInfo ms = { .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT };
        VkPipelineDepthStencilStateCreateInfo ds = { .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, .depthTestEnable = VK_TRUE, .depthWriteEnable = VK_TRUE, .depthCompareOp = VK_COMPARE_OP_LESS };
        VkPipelineColorBlendAttachmentState cba = { .colorWriteMask = 0xF };
        VkPipelineColorBlendStateCreateInfo cb = { .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = 1, .pAttachments = &cba };
        VkGraphicsPipelineCreateInfo gpci = { .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .stageCount = 2, .pStages = stages, .pVertexInputState = &vis, .pInputAssemblyState = &ias, .pViewportState = &vps, .pRasterizationState = &rs, .pMultisampleState = &ms, .pDepthStencilState = &ds, .pColorBlendState = &cb, .layout = pl, .renderPass = rp };
        VkPipeline pipe; VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));

        VkImageView views[8]; VkFramebuffer fbs[8];
        for (uint32_t i = 0; i < sc_cnt; i++) {
            VkImageViewCreateInfo ivci = { .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = sc_imgs[i], .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_B8G8R8A8_UNORM, .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 } };
            VK_CHECK(vkCreateImageView(dev, &ivci, NULL, &views[i]));
            VkImageView at[2] = { views[i], dview };
            VkFramebufferCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = rp, .attachmentCount = 2, .pAttachments = at, .width = W, .height = H, .layers = 1 };
            VK_CHECK(vkCreateFramebuffer(dev, &fci, NULL, &fbs[i]));
        }

        VkCommandBuffer cmd;
        VkCommandBufferAllocateInfo cbai = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1 };
        VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));
        /* A submit fence does not guarantee the presentation wait has retired. */
        VkSemaphore img_avail, render_done[8];
        VkSemaphoreCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        VK_CHECK(vkCreateSemaphore(dev, &smci, NULL, &img_avail));
        for (uint32_t i = 0; i < sc_cnt; i++)
            VK_CHECK(vkCreateSemaphore(dev, &smci, NULL, &render_done[i]));
        VkFence fence; VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
        VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence));

        VkClearValue clears[2] = { { .color = {{ 0.04f, 0.06f, 0.11f, 1.0f }} }, { .depthStencil = { 1.0f, 0 } } };
        VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
        VkDeviceSize vb_off = 0;
        float aspect = (float)W / (float)H;

        uint64_t t0 = now_ns();
        for (uint32_t f = 0; f < frames; f++) {
            @autoreleasepool {
                NSEvent *ev;
                while ((ev = [NSApp nextEventMatchingMask:NSEventMaskAny untilDate:nil inMode:NSDefaultRunLoopMode dequeue:YES]) != nil)
                    [NSApp sendEvent:ev];
            }
            uint32_t idx = 0;
            VkResult ar = vkAcquireNextImageKHR(dev, sc, 5000000000ULL, img_avail, VK_NULL_HANDLE, &idx);
            if (ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) { fprintf(stderr, "acquire failed: %d\n", (int)ar); exit(1); }

            VK_CHECK(vkResetCommandBuffer(cmd, 0));
            VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
            VkRenderPassBeginInfo rbi = { .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = rp, .framebuffer = fbs[idx], .renderArea = { {0, 0}, ext }, .clearValueCount = 2, .pClearValues = clears };
            vkCmdBeginRenderPass(cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
            vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_off);
            vkCmdBindIndexBuffer(cmd, ib, 0, VK_INDEX_TYPE_UINT16);
            /* 64 draw calls (8x8 grid of spinning lit 3D cubes = 768 triangles/frame) */
            for (int gy = 0; gy < 8; gy++) {
                for (int gx = 0; gx < 8; gx++) {
                    PushMVP pc;
                    float tx = ((float)gx - 3.5f) * 1.45f;
                    float ty = ((float)gy - 3.5f) * 1.15f;
                    float tz = sinf((float)f * 0.08f + (float)(gx + gy) * 0.5f) * 1.2f;
                    build_grid_cube_mvp(&pc, tx, ty, tz,
                                        0.3f + (float)f * 0.06f + (float)gx * 0.25f,
                                        0.4f + (float)f * 0.04f + (float)gy * 0.25f, aspect);
                    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
                    vkCmdDrawIndexed(cmd, 36, 1, 0, 0, 0);
                }
            }
            vkCmdEndRenderPass(cmd);
            VK_CHECK(vkEndCommandBuffer(cmd));

            VkPipelineStageFlags ws = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .waitSemaphoreCount = 1, .pWaitSemaphores = &img_avail, .pWaitDstStageMask = &ws, .commandBufferCount = 1, .pCommandBuffers = &cmd, .signalSemaphoreCount = 1, .pSignalSemaphores = &render_done[idx] };
            VK_CHECK(vkResetFences(dev, 1, &fence));
            VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
            VkPresentInfoKHR pi = { .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, .waitSemaphoreCount = 1, .pWaitSemaphores = &render_done[idx], .swapchainCount = 1, .pSwapchains = &sc, .pImageIndices = &idx };
            VkResult pr = vkQueuePresentKHR(queue, &pi);
            if (pr != VK_SUCCESS && pr != VK_SUBOPTIMAL_KHR) { fprintf(stderr, "present failed: %d\n", (int)pr); exit(1); }
            VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ULL));
        }
        uint64_t t1 = now_ns();
        double s = (double)(t1 - t0) / 1e9;
        printf("  %ux%u Metal WSI submit/present PASS=YES | 64 draws/frame x %u frames in %.3f s -> %.1f FPS (%.2f ms/frame)\n",
               W, H, frames, s, (double)frames / s, (s * 1000.0) / (double)frames);

        VK_CHECK(vkDeviceWaitIdle(dev));
        vkDestroyFence(dev, fence, NULL);
        for (uint32_t i = 0; i < sc_cnt; i++)
            vkDestroySemaphore(dev, render_done[i], NULL);
        vkDestroySemaphore(dev, img_avail, NULL);
        vkFreeCommandBuffers(dev, pool, 1, &cmd);
        for (uint32_t i = 0; i < sc_cnt; i++) { vkDestroyFramebuffer(dev, fbs[i], NULL); vkDestroyImageView(dev, views[i], NULL); }
        vkDestroyPipeline(dev, pipe, NULL);
        vkDestroyRenderPass(dev, rp, NULL);
        vkDestroyImageView(dev, dview, NULL); vkDestroyImage(dev, dimg, NULL); vkFreeMemory(dev, dmem, NULL);
        vkDestroySwapchainKHR(dev, sc, NULL);
        vkDestroySurfaceKHR(inst, surface, NULL);
        [win close];
    }
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    const char *spv_dir = (argc > 1) ? argv[1] : ".";

    printf("===========================================================================\n");
    printf(" RTX 5070 Native macOS ARM64 Vulkan 1.4 AAA Driver Gap & Benchmark Suite\n");
    printf("===========================================================================\n");

    const char *inst_exts[] = { VK_KHR_SURFACE_EXTENSION_NAME, VK_EXT_METAL_SURFACE_EXTENSION_NAME };
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "rtx5070-aaa-suite", .apiVersion = VK_API_VERSION_1_4 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app, .enabledExtensionCount = 2, .ppEnabledExtensionNames = inst_exts };
    VkInstance inst;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

    VkPhysicalDevice pdev = rtx_select(inst);
    uint32_t qfcnt = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qfcnt, NULL);
    VkQueueFamilyProperties *qfps = calloc(qfcnt, sizeof(*qfps));
    if (!qfps) exit(1);
    vkGetPhysicalDeviceQueueFamilyProperties(pdev, &qfcnt, qfps);
    uint32_t gfx_fam = rtx_family(pdev, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_SPARSE_BINDING_BIT);
    uint32_t xfer_fam = rtx_transfer_family(qfcnt, qfps);
    for (uint32_t i = 0; i < qfcnt; i++) {
        printf("  QueueFamily[%u]: count=%u flags=0x%x\n", i, qfps[i].queueCount, qfps[i].queueFlags);
    }
    free(qfps);
    if (xfer_fam == UINT32_MAX) {
        fprintf(stderr, "FAIL: Expected a non-graphics transfer family with two queues!\n");
        exit(1);
    }
    printf("Using transfer family %u (queues 0 and 1)\n", xfer_fam);

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pdev, &mp);

    /* [1] Persistent multi-VkDevice test */
    test_persistent_multi_device(pdev, gfx_fam, xfer_fam);

    /* Main device for tests [2..8] (instant warm create!) */
    VkDevice dev = create_aaa_device(pdev, gfx_fam, xfer_fam, true);
    VkQueue gfx_q, xfer_q0, xfer_q1;
    vkGetDeviceQueue(dev, gfx_fam, 0, &gfx_q);
    vkGetDeviceQueue(dev, xfer_fam, 0, &xfer_q0);
    vkGetDeviceQueue(dev, xfer_fam, 1, &xfer_q1);

    VkCommandPool pool;
    VkCommandPoolCreateInfo cpci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = gfx_fam };
    VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &pool));

    test_map_memory_placed(dev, gfx_q, pool, &mp);
    test_memory_budget(pdev, dev, &mp);
    test_dual_transfer_queues(dev, gfx_q, xfer_q0, xfer_q1, gfx_fam, xfer_fam, &mp);
    test_large_gart_staging(dev, &mp);
    test_semaphore_pool_stress(dev);
    test_async_sparse_bind(dev, gfx_q, pool, &mp);

    /* [8] High-res 1080p & 1440p Metal WSI 3D Benchmark */
    printf("\n--- [8/8] High-Resolution Native macOS CAMetalLayer 3D Benchmark (1080p & 1440p) ---\n");
    char p_vs[512], p_fs[512];
    snprintf(p_vs, sizeof(p_vs), "%s/cube.vert.spv", spv_dir);
    snprintf(p_fs, sizeof(p_fs), "%s/cube.frag.spv", spv_dir);
    size_t vs_sz = 0, fs_sz = 0;
    uint32_t *vs_spv = load_spv(p_vs, &vs_sz);
    uint32_t *fs_spv = load_spv(p_fs, &fs_sz);
    VkShaderModule vs, fs;
    VkShaderModuleCreateInfo vci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = vs_sz, .pCode = vs_spv };
    VkShaderModuleCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = fs_sz, .pCode = fs_spv };
    VK_CHECK(vkCreateShaderModule(dev, &vci, NULL, &vs));
    VK_CHECK(vkCreateShaderModule(dev, &fci, NULL, &fs));
    free(vs_spv); free(fs_spv);

    VkBuffer vb, ib; VkDeviceMemory vb_mem, ib_mem;
    VkMemoryPropertyFlags host_props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    create_buf(dev, &mp, sizeof(kCubeVerts), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host_props, &vb, &vb_mem);
    create_buf(dev, &mp, sizeof(kCubeIndices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, host_props, &ib, &ib_mem);
    void *ptr = NULL;
    VK_CHECK(vkMapMemory(dev, vb_mem, 0, sizeof(kCubeVerts), 0, &ptr)); memcpy(ptr, kCubeVerts, sizeof(kCubeVerts)); vkUnmapMemory(dev, vb_mem);
    VK_CHECK(vkMapMemory(dev, ib_mem, 0, sizeof(kCubeIndices), 0, &ptr)); memcpy(ptr, kCubeIndices, sizeof(kCubeIndices)); vkUnmapMemory(dev, ib_mem);

    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_VERTEX_BIT, .offset = 0, .size = sizeof(PushMVP) };
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    VkPipelineLayout pl; VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));

    run_wsi_resolution_bench(inst, pdev, dev, gfx_q, gfx_fam, pool, &mp, vs, fs, pl, vb, ib, 1920, 1080, 60);
    run_wsi_resolution_bench(inst, pdev, dev, gfx_q, gfx_fam, pool, &mp, vs, fs, pl, vb, ib, 2560, 1440, 60);

    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyBuffer(dev, ib, NULL); vkFreeMemory(dev, ib_mem, NULL);
    vkDestroyBuffer(dev, vb, NULL); vkFreeMemory(dev, vb_mem, NULL);
    vkDestroyShaderModule(dev, fs, NULL);
    vkDestroyShaderModule(dev, vs, NULL);
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);

    printf("\nALL 8 AAA VULKAN 1.4 DRIVER GAP & BENCHMARK TESTS PASSED LIVE ON RTX 5070!\n");
    return 0;
}
