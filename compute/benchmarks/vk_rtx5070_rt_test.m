/*
 * vk_rtx5070_rt_test.m
 *
 * Live RTX 5070 Native macOS ARM64 Vulkan 1.4 Ray Tracing Verification
 * Build three BLASes and one TLAS, round-trip the scene, dispatch an RT
 * pipeline with a known hit and miss, then verify one ray query per pixel.
 */
#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/time.h>

#include "vk_rtx5070_test.h"

static double now_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1000.0 + (double)tv.tv_usec / 1000.0;
}

#define VK_CHECK(x) do { \
    VkResult _r = (x); \
    if (_r != VK_SUCCESS) { \
        fprintf(stderr, "VK_CHECK failed at %s:%d: %d (%s)\n", __FILE__, __LINE__, _r, #x); \
        exit(1); \
    } \
} while (0)

static uint32_t *load_spv(const char *path, size_t *out_sz) {
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "Cannot open %s\n", path); exit(1); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { fprintf(stderr, "Read err\n"); exit(1); }
    fclose(f);
    *out_sz = (size_t)sz;
    return buf;
}

static uint32_t find_mem(const VkPhysicalDeviceMemoryProperties *mp, uint32_t bits,
                         VkMemoryPropertyFlags req, VkMemoryPropertyFlags forbid) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if (!(bits & (1u << i))) continue;
        VkMemoryPropertyFlags f = mp->memoryTypes[i].propertyFlags;
        if ((f & req) == req && (f & forbid) == 0) return i;
    }
    fprintf(stderr, "No matching memory type!\n");
    exit(1);
}

typedef struct GpuBuf {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceAddress addr;
    VkDeviceSize size;
    void *mapped;
} GpuBuf;

static GpuBuf create_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                         VkDeviceSize sz, VkBufferUsageFlags usage,
                         bool host_visible, const void *init_data) {
    GpuBuf b = { .size = sz };
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = sz,
        .usage = usage | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &b.buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, b.buf, &mr);
    uint32_t mt = host_visible
        ? find_mem(mp, mr.memoryTypeBits,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                   VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
        : find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                   VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    VkMemoryAllocateFlagsInfo afi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &afi,
        .allocationSize = mr.size,
        .memoryTypeIndex = mt,
    };
    VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &b.mem));
    VK_CHECK(vkBindBufferMemory(dev, b.buf, b.mem, 0));
    VkBufferDeviceAddressInfo bdai = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
        .buffer = b.buf,
    };
    b.addr = vkGetBufferDeviceAddress(dev, &bdai);
    if (host_visible) {
        VK_CHECK(vkMapMemory(dev, b.mem, 0, sz, 0, &b.mapped));
        if (init_data) memcpy(b.mapped, init_data, sz);
    }
    return b;
}

static void save_png_rgba8(const char *path, const uint8_t *rgba, uint32_t w, uint32_t h) {
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGDataProviderRef dp = CGDataProviderCreateWithData(NULL, rgba, (size_t)w * h * 4, NULL);
    CGImageRef img = CGImageCreate(w, h, 8, 32, w * 4, cs,
                                   kCGBitmapByteOrderDefault | kCGImageAlphaLast,
                                   dp, NULL, false, kCGRenderingIntentDefault);
    NSURL *url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    CGImageDestinationRef dest = CGImageDestinationCreateWithURL((__bridge CFURLRef)url,
                                                                 (__bridge CFStringRef)UTTypePNG.identifier,
                                                                 1, NULL);
    if (!dest || !img) exit(1);
    CGImageDestinationAddImage(dest, img, NULL);
    if (!CGImageDestinationFinalize(dest)) exit(1);
    CFRelease(dest);
    CGImageRelease(img);
    CGDataProviderRelease(dp);
    CGColorSpaceRelease(cs);
}

#include "nvk_as_roundtrip_test.h"
#include "vk_rtx5070_pipeline.h"

int main(int argc, char **argv) {
    const char *spv_path = (argc > 1) ? argv[1] : "./raytrace.comp.spv";
    const char *out_png = (argc > 2) ? argv[2] : "./rtx5070_nvk_vulkan_rayquery_1024.png";

    printf("==========================================================================\n");
    printf(" RTX 5070 Native macOS ARM64 Vulkan 1.4 Ray Tracing (NVK Ray Query + BVH)\n");
    printf("==========================================================================\n");

    VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_4 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

    VkPhysicalDevice pd = rtx_select(inst);
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR rt_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
    };
    VkPhysicalDeviceRayQueryFeaturesKHR rq_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR, .pNext = &rt_feat,
    };
    VkPhysicalDeviceAccelerationStructureFeaturesKHR as_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
        .pNext = &rq_feat,
    };
    VkPhysicalDeviceVulkan12Features vk12_feat = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &as_feat,
    };
    VkPhysicalDeviceFeatures2 feat2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &vk12_feat };
    vkGetPhysicalDeviceFeatures2(pd, &feat2);
    printf("  accelerationStructure=%d rayQuery=%d bufferDeviceAddress=%d\n",
           as_feat.accelerationStructure, rq_feat.rayQuery, vk12_feat.bufferDeviceAddress);
    if (!as_feat.accelerationStructure || !rq_feat.rayQuery || !rt_feat.rayTracingPipeline || !vk12_feat.bufferDeviceAddress) {
        fprintf(stderr, "FAIL: RT features not exposed!\n");
        return 1;
    }

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);

    uint32_t family = rtx_family(pd, VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT);
    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &prio,
    };
    const char *exts[] = {
        "VK_KHR_deferred_host_operations",
        "VK_KHR_acceleration_structure",
        "VK_KHR_ray_query",
        "VK_KHR_ray_tracing_pipeline",
    };
    VkPhysicalDeviceRayTracingPipelineFeaturesKHR en_rt = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR,
        .rayTracingPipeline = VK_TRUE,
    };
    VkPhysicalDeviceRayQueryFeaturesKHR en_rq = {
        .pNext = &en_rt,
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR,
        .rayQuery = VK_TRUE,
    };
    VkPhysicalDeviceAccelerationStructureFeaturesKHR en_as = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR,
        .pNext = &en_rq,
        .accelerationStructure = VK_TRUE,
    };
    VkPhysicalDeviceVulkan12Features en_12 = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES,
        .pNext = &en_as,
        .bufferDeviceAddress = VK_TRUE,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &en_12,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 4, .ppEnabledExtensionNames = exts,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));

    PFN_vkGetAccelerationStructureBuildSizesKHR fn_get_sizes =
        (PFN_vkGetAccelerationStructureBuildSizesKHR)vkGetDeviceProcAddr(dev, "vkGetAccelerationStructureBuildSizesKHR");
    PFN_vkCreateAccelerationStructureKHR fn_create_as =
        (PFN_vkCreateAccelerationStructureKHR)vkGetDeviceProcAddr(dev, "vkCreateAccelerationStructureKHR");
    PFN_vkDestroyAccelerationStructureKHR fn_destroy_as =
        (PFN_vkDestroyAccelerationStructureKHR)vkGetDeviceProcAddr(dev, "vkDestroyAccelerationStructureKHR");
    PFN_vkGetAccelerationStructureDeviceAddressKHR fn_get_as_addr =
        (PFN_vkGetAccelerationStructureDeviceAddressKHR)vkGetDeviceProcAddr(dev, "vkGetAccelerationStructureDeviceAddressKHR");
    PFN_vkCmdBuildAccelerationStructuresKHR fn_cmd_build_as =
        (PFN_vkCmdBuildAccelerationStructuresKHR)vkGetDeviceProcAddr(dev, "vkCmdBuildAccelerationStructuresKHR");

    if (!fn_get_sizes || !fn_create_as || !fn_destroy_as || !fn_get_as_addr || !fn_cmd_build_as) return 1;
    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, family, 0, &q);
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = family,
    };
    VK_CHECK(vkCreateCommandPool(dev, &pci, NULL, &pool));

    /* Geometry 0: Floor plane (2 triangles) */
    const float floor_v[12] = {
        -8.0f, 0.0f, -8.0f,   8.0f, 0.0f, -8.0f,
         8.0f, 0.0f,  8.0f,  -8.0f, 0.0f,  8.0f,
    };
    const uint32_t floor_i[6] = { 0, 2, 1,  0, 3, 2 };

    /* Geometry 1: Unit Cube (12 triangles) */
    const float cube_v[24] = {
        -0.75f, -0.75f, -0.75f,   0.75f, -0.75f, -0.75f,
         0.75f,  0.75f, -0.75f,  -0.75f,  0.75f, -0.75f,
        -0.75f, -0.75f,  0.75f,   0.75f, -0.75f,  0.75f,
         0.75f,  0.75f,  0.75f,  -0.75f,  0.75f,  0.75f,
    };
    const uint32_t cube_i[36] = {
        4,5,6, 4,6,7,   1,0,3, 1,3,2,
        0,4,7, 0,7,3,   5,1,2, 5,2,6,
        7,6,2, 7,2,3,   0,1,5, 0,5,4,
    };

    /* Geometry 2: Crystal Octahedron (8 triangles) */
    const float oct_v[18] = {
         0.0f,  1.05f,  0.0f,   0.0f, -1.05f,  0.0f,
         0.85f, 0.0f,   0.0f,  -0.85f, 0.0f,   0.0f,
         0.0f,  0.0f,   0.85f,  0.0f,  0.0f,  -0.85f,
    };
    const uint32_t oct_i[24] = {
        0,4,2,  0,2,5,  0,5,3,  0,3,4,
        1,2,4,  1,5,2,  1,3,5,  1,4,3,
    };

    const float *verts[3] = { floor_v, cube_v, oct_v };
    const uint32_t *inds[3] = { floor_i, cube_i, oct_i };
    const uint32_t vcounts[3] = { 4, 8, 6 };
    const uint32_t tcounts[3] = { 2, 12, 8 };

    GpuBuf vb[3], ib[3], blas_buf[3], blas_scratch[3];
    VkAccelerationStructureKHR blas[3];
    VkDeviceAddress blas_addr[3];

    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
    };
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));

    for (int g = 0; g < 3; g++) {
        vb[g] = create_buf(dev, &mp, vcounts[g] * 3 * sizeof(float),
                           VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                           true, verts[g]);
        ib[g] = create_buf(dev, &mp, tcounts[g] * 3 * sizeof(uint32_t),
                           VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                           true, inds[g]);

        VkAccelerationStructureGeometryKHR geom = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
            .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
            .geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR,
            .geometry.triangles = {
                .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR,
                .vertexFormat = VK_FORMAT_R32G32B32_SFLOAT,
                .vertexData.deviceAddress = vb[g].addr,
                .vertexStride = 3 * sizeof(float),
                .maxVertex = vcounts[g] - 1,
                .indexType = VK_INDEX_TYPE_UINT32,
                .indexData.deviceAddress = ib[g].addr,
            },
        };
        VkAccelerationStructureBuildGeometryInfoKHR bgi = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
            .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
            .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR,
            .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
            .geometryCount = 1,
            .pGeometries = &geom,
        };
        VkAccelerationStructureBuildSizesInfoKHR bsi = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
        };
        fn_get_sizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &bgi, &tcounts[g], &bsi);
        blas_buf[g] = create_buf(dev, &mp, bsi.accelerationStructureSize,
                                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, false, NULL);
        blas_scratch[g] = create_buf(dev, &mp, bsi.buildScratchSize + 256,
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, NULL);
        VkAccelerationStructureCreateInfoKHR asci = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
            .buffer = blas_buf[g].buf,
            .size = bsi.accelerationStructureSize,
            .type = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        };
        VK_CHECK(fn_create_as(dev, &asci, NULL, &blas[g]));
        VkAccelerationStructureDeviceAddressInfoKHR dai = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR,
            .accelerationStructure = blas[g],
        };
        blas_addr[g] = fn_get_as_addr(dev, &dai);

        bgi.dstAccelerationStructure = blas[g];
        bgi.scratchData.deviceAddress = (blas_scratch[g].addr + 127ULL) & ~127ULL;
        VkAccelerationStructureBuildRangeInfoKHR rng = { .primitiveCount = tcounts[g] };
        const VkAccelerationStructureBuildRangeInfoKHR *prng = &rng;
        fn_cmd_build_as(cb, 1, &bgi, &prng);
    }

    /* Submit BLAS[0..2] first and verify completion! */
    VK_CHECK(vkEndCommandBuffer(cb));
    double b0 = now_ms();
    VkFence bfence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &bfence));
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    VK_CHECK(vkQueueSubmit(q, 1, &si, bfence));
    VkResult wr0 = vkWaitForFences(dev, 1, &bfence, VK_TRUE, 3000000000ULL);
    printf("  [diag] BLAS[0..2] submit wr=%d (%.2f ms)\n", wr0, now_ms() - b0);
    fflush(stdout);
    VK_CHECK(wr0);
    VK_CHECK(vkResetFences(dev, 1, &bfence));
    VK_CHECK(vkResetCommandBuffer(cb, 0));
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));

    /* TLAS: 4 instances (floor, rotated copper cube, cyan crystal left, magenta crystal right) */
    float a1 = 0.55f, c1 = cosf(a1), s1 = sinf(a1);
    float a2 = -0.4f, c2 = cosf(a2), s2 = sinf(a2);
    VkAccelerationStructureInstanceKHR instances[4] = {
        { /* 0: Floor */
            .transform = {{ {1,0,0,0}, {0,1,0,0}, {0,0,1,0} }},
            .instanceCustomIndex = 0, .mask = 0xFF,
            .flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR,
            .accelerationStructureReference = blas_addr[0],
        },
        { /* 1: Center rotated copper cube */
            .transform = {{ {c1,0,s1,0.0f}, {0,1,0,0.75f}, {-s1,0,c1,-0.1f} }},
            .instanceCustomIndex = 1, .mask = 0xFF,
            .flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR,
            .accelerationStructureReference = blas_addr[1],
        },
        { /* 2: Left cyan crystal */
            .transform = {{ {c2,0,s2,-1.95f}, {0,1,0,1.08f}, {-s2,0,c2,0.55f} }},
            .instanceCustomIndex = 2, .mask = 0xFF,
            .flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR,
            .accelerationStructureReference = blas_addr[2],
        },
        { /* 3: Right violet crystal */
            .transform = {{ {c1,0,-s1,1.95f}, {0,1,0,1.08f}, {s1,0,c1,0.35f} }},
            .instanceCustomIndex = 3, .mask = 0xFF,
            .flags = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR,
            .accelerationStructureReference = blas_addr[2],
        },
    };
    GpuBuf inst_buf = create_buf(dev, &mp, sizeof(instances),
                                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
                                 true, instances);

    VkAccelerationStructureGeometryKHR tlas_geom = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR,
        .flags = VK_GEOMETRY_OPAQUE_BIT_KHR,
        .geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR,
        .geometry.instances = {
            .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR,
            .arrayOfPointers = VK_FALSE,
            .data.deviceAddress = inst_buf.addr,
        },
    };
    VkAccelerationStructureBuildGeometryInfoKHR tlas_bgi = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        .flags = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR |
                 VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR,
        .mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR,
        .geometryCount = 1,
        .pGeometries = &tlas_geom,
    };
    uint32_t inst_cnt = 4;
    VkAccelerationStructureBuildSizesInfoKHR tlas_bsi = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR,
    };
    fn_get_sizes(dev, VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR, &tlas_bgi, &inst_cnt, &tlas_bsi);
    GpuBuf tlas_buf = create_buf(dev, &mp, tlas_bsi.accelerationStructureSize,
                                 VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR, false, NULL);
    GpuBuf tlas_scratch = create_buf(dev, &mp, tlas_bsi.buildScratchSize + 256,
                                     VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, false, NULL);
    VkAccelerationStructureCreateInfoKHR tlas_ci = {
        .sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR,
        .buffer = tlas_buf.buf,
        .size = tlas_bsi.accelerationStructureSize,
        .type = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
    };
    VkAccelerationStructureKHR tlas = VK_NULL_HANDLE;
    VK_CHECK(fn_create_as(dev, &tlas_ci, NULL, &tlas));

    tlas_bgi.dstAccelerationStructure = tlas;
    tlas_bgi.scratchData.deviceAddress = (tlas_scratch.addr + 127ULL) & ~127ULL;
    VkAccelerationStructureBuildRangeInfoKHR tlas_rng = { .primitiveCount = inst_cnt };
    const VkAccelerationStructureBuildRangeInfoKHR *ptlas_rng = &tlas_rng;
    fn_cmd_build_as(cb, 1, &tlas_bgi, &ptlas_rng);
    VK_CHECK(vkEndCommandBuffer(cb));

    VK_CHECK(vkQueueSubmit(q, 1, &si, bfence));
    VkResult wr = vkWaitForFences(dev, 1, &bfence, VK_TRUE, 3000000000ULL);
    VK_CHECK(wr);
    vkDestroyFence(dev, bfence, NULL);
    double bvh_ms = now_ms() - b0;
    printf("  GPU BVH Build (3 BLAS + 1 TLAS via vkCmdBuildAccelerationStructuresKHR): %.2f ms\n", bvh_ms);

    nvk_test_tlas_roundtrip(dev, q, cb, &mp, tlas, inst_cnt, tlas_bsi.accelerationStructureSize,
                            blas[0], blas_buf[0].size);

    /* Create Ray Query compute pipeline */
    size_t spv_sz = 0;
    uint32_t *spv = load_spv(spv_path, &spv_sz);
    VkShaderModule sm = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci = { .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_sz, .pCode = spv };
    VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm));
    free(spv);

    VkDescriptorSetLayoutBinding bindings[2] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR },
        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_RAYGEN_BIT_KHR },
    };
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2, .pBindings = bindings,
    };
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1, .pSetLayouts = &dsl,
    };
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));
    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = sm, .pName = "main" },
        .layout = pl,
    };
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

    const uint32_t W = 1024, H = 1024;
    GpuBuf out_buf = create_buf(dev, &mp, (VkDeviceSize)W * H * 4,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, false, NULL);
    GpuBuf stage_buf = create_buf(dev, &mp, (VkDeviceSize)W * H * 4,
                                  VK_BUFFER_USAGE_TRANSFER_DST_BIT, true, NULL);

    VkDescriptorPoolSize psizes[2] = {
        { .type = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, .descriptorCount = 1 },
        { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1 },
    };
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1, .poolSizeCount = 2, .pPoolSizes = psizes,
    };
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));
    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &dsl,
    };
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));

    VkWriteDescriptorSetAccelerationStructureKHR asw = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR,
        .accelerationStructureCount = 1,
        .pAccelerationStructures = &tlas,
    };
    VkDescriptorBufferInfo obi = { .buffer = out_buf.buf, .offset = 0, .range = (VkDeviceSize)W * H * 4 };
    VkWriteDescriptorSet writes[2] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .pNext = &asw, .dstSet = ds, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &obi },
    };
    vkUpdateDescriptorSets(dev, 2, writes, 0, NULL);

    test_trace_pipeline(pd, dev, q, cb, &mp, pl, ds, out_buf, stage_buf, spv_path);
    bi.flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT;
    /* Each iteration traces one primary ray per pixel. */
    VK_CHECK(vkResetCommandBuffer(cb, 0));
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    VkMemoryBarrier memory = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_WRITE_BIT_KHR | VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_ACCELERATION_STRUCTURE_READ_BIT_KHR | VK_ACCESS_SHADER_WRITE_BIT,
    };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &memory, 0, NULL, 0, NULL);
    vkCmdDispatch(cb, W / 8, H / 8, 1);
    VK_CHECK(vkEndCommandBuffer(cb));

    VK_CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(q));

    const int ITERS = 50;
    double r0 = now_ms();
    for (int it = 0; it < ITERS; it++) {
        VK_CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
    }
    VK_CHECK(vkQueueWaitIdle(q));
    double rt_ms = (now_ms() - r0) / (double)ITERS;
    double mrays = ((double)W * H) / (rt_ms * 1000.0);

    /* Copy GDDR7 ray-traced output to staging buffer for PNG verification */
    VK_CHECK(vkResetCommandBuffer(cb, 0));
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    VkBufferCopy reg = { .size = (VkDeviceSize)W * H * 4 };
    memory.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &memory, 0, NULL, 0, NULL);
    vkCmdCopyBuffer(cb, out_buf.buf, stage_buf.buf, 1, &reg);
    memory.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    memory.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &memory, 0, NULL, 0, NULL);
    VK_CHECK(vkEndCommandBuffer(cb));
    VK_CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(q));

    const uint8_t *px = (const uint8_t *)stage_buf.mapped;
    /* Classify all pixels, including alpha, then check fixed rays into the
     * sky, center, floor, and both octahedra. Matches raytrace.comp. */
    uint32_t sky = 0, floor = 0, cube = 0, left = 0, right = 0, bad = 0;
    for (uint32_t i = 0; i < W * H; i++) {
        int r = px[4*i], g = px[4*i+1], b = px[4*i+2];
        if (px[4*i+3] != 255) bad++;
        else if (r == 30 && g == 50 && b == 78) sky++;
        else if (r == g && g == b && (r == 132 || r == 193)) floor++;
        else if (r >= 166 && r <= 230 && abs(230*g - 74*r) <= 160 && abs(230*b - 38*r) <= 160) cube++;
        else if (b >= 196 && b <= 235 && abs(235*r - 45*b) <= 160 && abs(235*g - 146*b) <= 200) {
            if (i % W < W/2) left++;
            else right++;
        } else bad++;
    }
    const uint8_t *mid = px + 4 * W * (H/2);
    const uint8_t *bottom = px + 4 * ((H-1)*W + W/2);
    bool passed = !bad && sky > 10000 && floor > 10000 && cube > 10000 &&
        left > 1000 && right > 1000 && px[0] == 30 && mid[4*(W/2)] >= 166 &&
        mid[4*(W/2)+2] <= 38 && bottom[0] == bottom[1] &&
        mid[4*170+2] >= 196 && mid[4*845+2] >= 196;
    save_png_rgba8(out_png, px, W, H);
    printf("  1024x1024 Vulkan Ray Query PASS=%s | %.2f ms/frame (%.1f FPS, %.1f MRays/s)\n",
           passed ? "YES" : "NO", rt_ms, 1000.0 / rt_ms, mrays);
    printf("  Pixels: sky=%u floor=%u cube=%u left=%u right=%u invalid=%u\n",
           sky, floor, cube, left, right, bad);
    printf("  Saved Ray-Traced PNG: %s\n", out_png);

    vkDestroyDescriptorPool(dev, dp, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    fn_destroy_as(dev, tlas, NULL);
    for (int g = 0; g < 3; g++) fn_destroy_as(dev, blas[g], NULL);
    for (int g = 0; g < 3; g++) {
        free_gpu_buf(dev, vb[g]);
        free_gpu_buf(dev, ib[g]);
        free_gpu_buf(dev, blas_buf[g]);
        free_gpu_buf(dev, blas_scratch[g]);
    }
    free_gpu_buf(dev, inst_buf);
    free_gpu_buf(dev, tlas_buf);
    free_gpu_buf(dev, tlas_scratch);
    free_gpu_buf(dev, out_buf);
    free_gpu_buf(dev, stage_buf);
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    return passed ? 0 : 1;
}
