/*
 * vk_rtx5070_verify.m
 *
 * End-to-end native macOS ARM64 Vulkan 1.4 live silicon verification for
 * Mesa NVK (`libvulkan_nouveau.dylib`) -> libnvgpu_compute -> NVGPUDirect.kext -> RTX 5070:
 *   1. Vulkan Compute Shader (SPIR-V -> Mesa NAK -> sm_120 -> 0xCEC0) on 65,536 floats in GDDR7
 *   2. Vulkan 3D Hardware Rasterization (SPIR-V VS+FS -> 0xCE97 BLACKWELL_B) with depth buffer
 *      into 1024x1024 tiled GDDR7 VRAM + detile readback + PNG proof output
 *   3. Native macOS VK_EXT_metal_surface (NSWindow + CAMetalLayer + VkSwapchainKHR)
 *      rendering & presenting 60 live animated 3D frames on the RTX 5070!
 */

#define VK_USE_PLATFORM_METAL_EXT
#include "vk_rtx5070_test.h"

#import <Cocoa/Cocoa.h>
#import <QuartzCore/CAMetalLayer.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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

static uint32_t find_mem_type(const VkPhysicalDeviceMemoryProperties *mp,
                              uint32_t type_bits, VkMemoryPropertyFlags req) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) && (mp->memoryTypes[i].propertyFlags & req) == req)
            return i;
    }
    fprintf(stderr, "No matching Vulkan memory type (bits=0x%x req=0x%x)\n", type_bits, req);
    exit(1);
}

static void create_buf(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                       VkDeviceSize size, VkBufferUsageFlags usage,
                       VkMemoryPropertyFlags props, VkBuffer *out_buf, VkDeviceMemory *out_mem) {
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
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

static void save_bgra_png(const char *path, const uint8_t *bgra, uint32_t w, uint32_t h) {
    uint8_t *rgba = (uint8_t *)malloc((size_t)w * h * 4);
    for (size_t i = 0; i < (size_t)w * h; i++) {
        rgba[i * 4 + 0] = bgra[i * 4 + 2];
        rgba[i * 4 + 1] = bgra[i * 4 + 1];
        rgba[i * 4 + 2] = bgra[i * 4 + 0];
        rgba[i * 4 + 3] = 255;
    }
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef cg = CGBitmapContextCreate(rgba, w, h, 8, w * 4, cs,
                                            kCGImageAlphaPremultipliedLast | kCGBitmapByteOrder32Big);
    CGImageRef img = CGBitmapContextCreateImage(cg);
    CFURLRef url = CFURLCreateFromFileSystemRepresentation(NULL, (const UInt8 *)path, (CFIndex)strlen(path), false);
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL(url, CFSTR("public.png"), 1, NULL);
    if (!dst || !img) exit(1);
    CGImageDestinationAddImage(dst, img, NULL);
    if (!CGImageDestinationFinalize(dst)) exit(1);
    CFRelease(dst);
    CFRelease(url);
    CGImageRelease(img);
    CGContextRelease(cg);
    CGColorSpaceRelease(cs);
    free(rgba);
}

/* =========================================================================
 * Test 1: Vulkan 1.4 Compute Pipeline (SPIR-V -> NAK -> sm_120 -> 0xCEC0)
 * ========================================================================= */
static void run_compute_test(VkDevice dev, VkQueue queue, VkCommandPool pool,
                             const VkPhysicalDeviceMemoryProperties *mp, const char *spv_dir) {
    printf("\n--- [1/3] Vulkan 1.4 Compute Test (65,536-elem FMA in GDDR7 via 0xCEC0) ---\n");
    const uint32_t N = 65536;
    const VkDeviceSize bytes = (VkDeviceSize)N * sizeof(float);

    VkBuffer stage_a, stage_b, stage_out, dev_a, dev_b, dev_out;
    VkDeviceMemory m_sa, m_sb, m_so, m_da, m_db, m_do;
    VkMemoryPropertyFlags host_props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    VkMemoryPropertyFlags dev_props  = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    create_buf(dev, mp, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_props, &stage_a, &m_sa);
    create_buf(dev, mp, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host_props, &stage_b, &m_sb);
    create_buf(dev, mp, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_props, &stage_out, &m_so);

    create_buf(dev, mp, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, dev_props, &dev_a, &m_da);
    create_buf(dev, mp, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, dev_props, &dev_b, &m_db);
    create_buf(dev, mp, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, dev_props, &dev_out, &m_do);

    float *pa = NULL, *pb = NULL, *po = NULL;
    VK_CHECK(vkMapMemory(dev, m_sa, 0, bytes, 0, (void **)&pa));
    VK_CHECK(vkMapMemory(dev, m_sb, 0, bytes, 0, (void **)&pb));
    for (uint32_t i = 0; i < N; i++) {
        pa[i] = (float)(i % 251) * 0.25f + 1.0f;
        pb[i] = (float)((i * 7) % 199) * 0.5f - 10.0f;
    }
    vkUnmapMemory(dev, m_sa);
    vkUnmapMemory(dev, m_sb);

    char path[512];
    snprintf(path, sizeof(path), "%s/fma.comp.spv", spv_dir);
    size_t spv_sz = 0;
    uint32_t *spv = load_spv(path, &spv_sz);
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_sz,
        .pCode = spv,
    };
    VkShaderModule sm;
    VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm));
    free(spv);

    VkDescriptorSetLayoutBinding bindings[3] = {
        { .binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
        { .binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT },
    };
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = bindings,
    };
    VkDescriptorSetLayout dsl;
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));

    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
    };
    VkPipelineLayout pl;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));

    VkComputePipelineCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT,
            .module = sm,
            .pName = "main",
        },
        .layout = pl,
    };
    VkPipeline pipe;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

    VkDescriptorPoolSize dps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 3 };
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &dps,
    };
    VkDescriptorPool dp;
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));

    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dp,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    VkDescriptorSet ds;
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));

    VkDescriptorBufferInfo dbis[3] = {
        { .buffer = dev_a, .offset = 0, .range = bytes },
        { .buffer = dev_b, .offset = 0, .range = bytes },
        { .buffer = dev_out, .offset = 0, .range = bytes },
    };
    VkWriteDescriptorSet writes[3] = {
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 0, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[0] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 1, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[1] },
        { .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = ds, .dstBinding = 2, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &dbis[2] },
    };
    vkUpdateDescriptorSets(dev, 3, writes, 0, NULL);

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    VkBufferCopy reg = { .srcOffset = 0, .dstOffset = 0, .size = bytes };
    vkCmdCopyBuffer(cmd, stage_a, dev_a, 1, &reg);
    vkCmdCopyBuffer(cmd, stage_b, dev_b, 1, &reg);

    VkMemoryBarrier mb1 = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb1, 0, NULL, 0, NULL);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    vkCmdDispatch(cmd, N / 256, 1, 1);

    VkMemoryBarrier mb2 = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &mb2, 0, NULL, 0, NULL);

    vkCmdCopyBuffer(cmd, dev_out, stage_out, 1, &reg);
    VK_CHECK(vkEndCommandBuffer(cmd));

    VkFence fence;
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    VK_CHECK(vkCreateFence(dev, &fci, NULL, &fence));

    uint64_t t0 = now_ns();
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ULL));
    uint64_t t1 = now_ns();

    VK_CHECK(vkMapMemory(dev, m_so, 0, bytes, 0, (void **)&po));
    uint32_t errors = 0;
    float max_err = 0.0f;
    for (uint32_t i = 0; i < N; i++) {
        float a = (float)(i % 251) * 0.25f + 1.0f;
        float b = (float)((i * 7) % 199) * 0.5f - 10.0f;
        float expect = a * b + (float)i * 0.125f;
        float err = fabsf(po[i] - expect);
        if (err > max_err) max_err = err;
        if (!isfinite(err) || err > 1e-3f) errors++;
    }
    printf("  Compute PASS=%s | N=%u | errors=%u | max_err=%.6g | sample[0]=%.2f sample[1000]=%.2f | elapsed=%.2f ms\n",
           errors == 0 ? "YES" : "NO", N, errors, max_err, po[0], po[1000], (double)(t1 - t0) / 1e6);
    vkUnmapMemory(dev, m_so);
    if (errors != 0) exit(1);

    vkDestroyFence(dev, fence, NULL);
    vkFreeCommandBuffers(dev, pool, 1, &cmd);
    vkDestroyDescriptorPool(dev, dp, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    vkDestroyBuffer(dev, dev_out, NULL); vkFreeMemory(dev, m_do, NULL);
    vkDestroyBuffer(dev, dev_b, NULL);   vkFreeMemory(dev, m_db, NULL);
    vkDestroyBuffer(dev, dev_a, NULL);   vkFreeMemory(dev, m_da, NULL);
    vkDestroyBuffer(dev, stage_out, NULL); vkFreeMemory(dev, m_so, NULL);
    vkDestroyBuffer(dev, stage_b, NULL);   vkFreeMemory(dev, m_sb, NULL);
    vkDestroyBuffer(dev, stage_a, NULL);   vkFreeMemory(dev, m_sa, NULL);
}

/* =========================================================================
 * 3D Cube Geometry + Push-Constant MVP Matrix Helper
 * ========================================================================= */
typedef struct Vertex {
    float pos[3];
    float norm[3];
    float col[3];
} Vertex;

static const Vertex kCubeVerts[24] = {
    /* +Z front (cyan-blue) */
    {{-1,-1, 1}, { 0, 0, 1}, {0.10f, 0.78f, 0.98f}},
    {{ 1,-1, 1}, { 0, 0, 1}, {0.15f, 0.90f, 0.75f}},
    {{ 1, 1, 1}, { 0, 0, 1}, {0.40f, 0.55f, 1.00f}},
    {{-1, 1, 1}, { 0, 0, 1}, {0.20f, 0.85f, 1.00f}},
    /* -Z back (magenta-orange) */
    {{ 1,-1,-1}, { 0, 0,-1}, {0.98f, 0.25f, 0.45f}},
    {{-1,-1,-1}, { 0, 0,-1}, {1.00f, 0.55f, 0.15f}},
    {{-1, 1,-1}, { 0, 0,-1}, {0.95f, 0.20f, 0.75f}},
    {{ 1, 1,-1}, { 0, 0,-1}, {1.00f, 0.40f, 0.30f}},
    /* +X right (emerald-lime) */
    {{ 1,-1, 1}, { 1, 0, 0}, {0.15f, 0.92f, 0.45f}},
    {{ 1,-1,-1}, { 1, 0, 0}, {0.45f, 0.98f, 0.20f}},
    {{ 1, 1,-1}, { 1, 0, 0}, {0.10f, 0.80f, 0.60f}},
    {{ 1, 1, 1}, { 1, 0, 0}, {0.30f, 0.95f, 0.40f}},
    /* -X left (gold-amber) */
    {{-1,-1,-1}, {-1, 0, 0}, {1.00f, 0.75f, 0.10f}},
    {{-1,-1, 1}, {-1, 0, 0}, {1.00f, 0.50f, 0.10f}},
    {{-1, 1, 1}, {-1, 0, 0}, {1.00f, 0.88f, 0.25f}},
    {{-1, 1,-1}, {-1, 0, 0}, {0.95f, 0.60f, 0.15f}},
    /* +Y top (violet-indigo) */
    {{-1, 1, 1}, { 0, 1, 0}, {0.65f, 0.35f, 1.00f}},
    {{ 1, 1, 1}, { 0, 1, 0}, {0.85f, 0.45f, 1.00f}},
    {{ 1, 1,-1}, { 0, 1, 0}, {0.50f, 0.30f, 0.95f}},
    {{-1, 1,-1}, { 0, 1, 0}, {0.75f, 0.40f, 1.00f}},
    /* -Y bottom (coral) */
    {{-1,-1,-1}, { 0,-1, 0}, {1.00f, 0.35f, 0.35f}},
    {{ 1,-1,-1}, { 0,-1, 0}, {0.95f, 0.50f, 0.30f}},
    {{ 1,-1, 1}, { 0,-1, 0}, {1.00f, 0.30f, 0.55f}},
    {{-1,-1, 1}, { 0,-1, 0}, {0.95f, 0.45f, 0.45f}},
};

static const uint16_t kCubeIndices[36] = {
     0, 1, 2,  0, 2, 3,
     4, 5, 6,  4, 6, 7,
     8, 9,10,  8,10,11,
    12,13,14, 12,14,15,
    16,17,18, 16,18,19,
    20,21,22, 20,22,23,
};

typedef struct PushMVP {
    float mvp[16];
    float model[16];
} PushMVP;

static void mat4_mul(float out[16], const float a[16], const float b[16]) {
    float r[16];
    for (int c = 0; c < 4; c++) {
        for (int row = 0; row < 4; row++) {
            r[c * 4 + row] = a[0 * 4 + row] * b[c * 4 + 0] +
                             a[1 * 4 + row] * b[c * 4 + 1] +
                             a[2 * 4 + row] * b[c * 4 + 2] +
                             a[3 * 4 + row] * b[c * 4 + 3];
        }
    }
    memcpy(out, r, sizeof(r));
}

static void build_cube_mvp(PushMVP *pc, float angle_y, float angle_x, float aspect) {
    float cy = cosf(angle_y), sy = sinf(angle_y);
    float cx = cosf(angle_x), sx = sinf(angle_x);
    float ry[16] = { cy,0,-sy,0,  0,1,0,0,  sy,0,cy,0,  0,0,0,1 };
    float rx[16] = { 1,0,0,0,  0,cx,sx,0,  0,-sx,cx,0,  0,0,0,1 };
    mat4_mul(pc->model, ry, rx);

    float view[16] = { 1,0,0,0,  0,1,0,0,  0,0,1,0,  0,0,-4.2f,1 };
    float f = 1.0f / tanf(0.75f * 0.5f);
    float zn = 0.1f, zf = 50.0f;
    /* Vulkan clip space: Y down, Z in [0, 1] */
    float proj[16] = {
        f / aspect, 0, 0, 0,
        0, -f, 0, 0,
        0, 0, zf / (zn - zf), -1.0f,
        0, 0, (zn * zf) / (zn - zf), 0
    };
    float mv[16];
    mat4_mul(mv, view, pc->model);
    mat4_mul(pc->mvp, proj, mv);
}

static void create_image_2d(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                            uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage,
                            VkImage *out_img, VkDeviceMemory *out_mem) {
    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = { w, h, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VK_CHECK(vkCreateImage(dev, &ici, NULL, out_img));
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(dev, *out_img, &mr);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
    };
    VK_CHECK(vkAllocateMemory(dev, &mai, NULL, out_mem));
    VK_CHECK(vkBindImageMemory(dev, *out_img, *out_mem, 0));
}

static VkPipeline create_3d_pipeline(VkDevice dev, VkRenderPass rp, VkPipelineLayout pl,
                                     VkShaderModule vs, VkShaderModule fs, uint32_t w, uint32_t h) {
    VkPipelineShaderStageCreateInfo stages[2] = {
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = vs, .pName = "main" },
        { .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = fs, .pName = "main" },
    };
    VkVertexInputBindingDescription vbind = { .binding = 0, .stride = sizeof(Vertex), .inputRate = VK_VERTEX_INPUT_RATE_VERTEX };
    VkVertexInputAttributeDescription vattrs[3] = {
        { .location = 0, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, pos) },
        { .location = 1, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, norm) },
        { .location = 2, .binding = 0, .format = VK_FORMAT_R32G32B32_SFLOAT, .offset = offsetof(Vertex, col) },
    };
    VkPipelineVertexInputStateCreateInfo vis = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1, .pVertexBindingDescriptions = &vbind,
        .vertexAttributeDescriptionCount = 3, .pVertexAttributeDescriptions = vattrs,
    };
    VkPipelineInputAssemblyStateCreateInfo ias = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    VkViewport vp = { .x = 0, .y = 0, .width = (float)w, .height = (float)h, .minDepth = 0.0f, .maxDepth = 1.0f };
    VkRect2D sc = { .offset = {0, 0}, .extent = {w, h} };
    VkPipelineViewportStateCreateInfo vps = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
        .viewportCount = 1, .pViewports = &vp,
        .scissorCount = 1, .pScissors = &sc,
    };
    VkPipelineRasterizationStateCreateInfo rs = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .polygonMode = VK_POLYGON_MODE_FILL,
        .cullMode = VK_CULL_MODE_BACK_BIT,
        .frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE,
        .lineWidth = 1.0f,
    };
    VkPipelineMultisampleStateCreateInfo ms = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkPipelineDepthStencilStateCreateInfo ds = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO,
        .depthTestEnable = VK_TRUE,
        .depthWriteEnable = VK_TRUE,
        .depthCompareOp = VK_COMPARE_OP_LESS,
    };
    VkPipelineColorBlendAttachmentState cba = {
        .colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT,
    };
    VkPipelineColorBlendStateCreateInfo cb = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &cba,
    };
    VkGraphicsPipelineCreateInfo gpci = {
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2, .pStages = stages,
        .pVertexInputState = &vis,
        .pInputAssemblyState = &ias,
        .pViewportState = &vps,
        .pRasterizationState = &rs,
        .pMultisampleState = &ms,
        .pDepthStencilState = &ds,
        .pColorBlendState = &cb,
        .layout = pl,
        .renderPass = rp,
        .subpass = 0,
    };
    VkPipeline pipe;
    VK_CHECK(vkCreateGraphicsPipelines(dev, VK_NULL_HANDLE, 1, &gpci, NULL, &pipe));
    return pipe;
}

/* =========================================================================
 * Test 2 + Test 3: 3D Offscreen PNG Proof + Live macOS CAMetalLayer Swapchain
 * ========================================================================= */
static void run_3d_and_metal_wsi_tests(VkInstance inst, VkPhysicalDevice pdev,
                                       VkDevice dev, VkQueue queue, uint32_t qfam,
                                       VkCommandPool pool,
                                       const VkPhysicalDeviceMemoryProperties *mp,
                                       const char *spv_dir, const char *png_out,
                                       bool run_3d, bool run_wsi) {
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

    /* Upload vertex & index buffers into 12 GB GDDR7 VRAM */
    VkBuffer vb, ib;
    VkDeviceMemory vb_mem, ib_mem;
    VkMemoryPropertyFlags host_props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    create_buf(dev, mp, sizeof(kCubeVerts), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host_props, &vb, &vb_mem);
    create_buf(dev, mp, sizeof(kCubeIndices), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, host_props, &ib, &ib_mem);
    void *ptr = NULL;
    VK_CHECK(vkMapMemory(dev, vb_mem, 0, sizeof(kCubeVerts), 0, &ptr));
    memcpy(ptr, kCubeVerts, sizeof(kCubeVerts));
    vkUnmapMemory(dev, vb_mem);
    VK_CHECK(vkMapMemory(dev, ib_mem, 0, sizeof(kCubeIndices), 0, &ptr));
    memcpy(ptr, kCubeIndices, sizeof(kCubeIndices));
    vkUnmapMemory(dev, ib_mem);

    VkPushConstantRange pcr = { .stageFlags = VK_SHADER_STAGE_VERTEX_BIT, .offset = 0, .size = sizeof(PushMVP) };
    VkPipelineLayoutCreateInfo plci = { .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr };
    VkPipelineLayout pl;
    VK_CHECK(vkCreatePipelineLayout(dev, &plci, NULL, &pl));

    VkAttachmentReference cref = { .attachment = 0, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkAttachmentReference dref = { .attachment = 1, .layout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL };
    VkSubpassDescription sub = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1, .pColorAttachments = &cref,
        .pDepthStencilAttachment = &dref,
    };
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
    };
    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT };
    VkClearValue clears[2] = {
        { .color = {{ 0.05f, 0.07f, 0.13f, 1.0f }} },
        { .depthStencil = { 1.0f, 0 } },
    };
    VkDeviceSize vb_off = 0;
    VkFenceCreateInfo fence_ci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };

    if (run_3d) {
    /* ---- TEST 2: 1024x1024 Offscreen Tiled GDDR7 3D Hardware Rasterization ---- */
    printf("\n--- [2/3] Vulkan 1.4 3D Graphics Render Pass (1024x1024 Tiled GDDR7 via 0xCE97) ---\n");
    const uint32_t W = 1024, H = 1024;
    VkImage color_img, depth_img;
    VkDeviceMemory color_mem, depth_mem;
    create_image_2d(dev, mp, W, H, VK_FORMAT_B8G8R8A8_UNORM,
                    VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                    &color_img, &color_mem);
    create_image_2d(dev, mp, W, H, VK_FORMAT_D32_SFLOAT,
                    VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT,
                    &depth_img, &depth_mem);

    VkImageView color_view, depth_view;
    VkImageViewCreateInfo cvci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = color_img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_B8G8R8A8_UNORM,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    VkImageViewCreateInfo dvci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = depth_img, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_D32_SFLOAT,
        .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
    };
    VK_CHECK(vkCreateImageView(dev, &cvci, NULL, &color_view));
    VK_CHECK(vkCreateImageView(dev, &dvci, NULL, &depth_view));

    VkAttachmentDescription atts[2] = {
        {
            .format = VK_FORMAT_B8G8R8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        },
        {
            .format = VK_FORMAT_D32_SFLOAT, .samples = VK_SAMPLE_COUNT_1_BIT,
            .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
        },
    };
    VkSubpassDependency to_readback = {
        .srcSubpass = 0, .dstSubpass = VK_SUBPASS_EXTERNAL,
        .srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_TRANSFER_BIT,
        .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT,
    };
    VkRenderPassCreateInfo rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .dependencyCount = 1, .pDependencies = &to_readback,
        .attachmentCount = 2, .pAttachments = atts,
        .subpassCount = 1, .pSubpasses = &sub,
    };
    VkRenderPass rp;
    VK_CHECK(vkCreateRenderPass(dev, &rpci, NULL, &rp));

    VkImageView fb_atts[2] = { color_view, depth_view };
    VkFramebufferCreateInfo fbci = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = rp, .attachmentCount = 2, .pAttachments = fb_atts,
        .width = W, .height = H, .layers = 1,
    };
    VkFramebuffer fb;
    VK_CHECK(vkCreateFramebuffer(dev, &fbci, NULL, &fb));

    VkPipeline pipe = create_3d_pipeline(dev, rp, pl, vs, fs, W, H);

    VkBuffer rb_buf;
    VkDeviceMemory rb_mem;
    VkDeviceSize img_bytes = (VkDeviceSize)W * H * 4;
    create_buf(dev, mp, img_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host_props, &rb_buf, &rb_mem);

    VkCommandBuffer cmd;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));

    PushMVP pc;
    build_cube_mvp(&pc, 0.65f, 0.45f, 1.0f);

    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    VkRenderPassBeginInfo rpbi = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
        .renderPass = rp, .framebuffer = fb,
        .renderArea = { {0, 0}, {W, H} },
        .clearValueCount = 2, .pClearValues = clears,
    };
    vkCmdBeginRenderPass(cmd, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindVertexBuffers(cmd, 0, 1, &vb, &vb_off);
    vkCmdBindIndexBuffer(cmd, ib, 0, VK_INDEX_TYPE_UINT16);
    vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(pc), &pc);
    vkCmdDrawIndexed(cmd, 36, 1, 0, 0, 0);
    vkCmdEndRenderPass(cmd);

    VkBufferImageCopy bic = {
        .bufferOffset = 0, .bufferRowLength = 0, .bufferImageHeight = 0,
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .imageOffset = {0, 0, 0}, .imageExtent = {W, H, 1},
    };
    vkCmdCopyImageToBuffer(cmd, color_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &bic);
    VK_CHECK(vkEndCommandBuffer(cmd));

    VkFence fence;
    VK_CHECK(vkCreateFence(dev, &fence_ci, NULL, &fence));

    uint64_t t0 = now_ns();
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    VK_CHECK(vkQueueSubmit(queue, 1, &si, fence));
    VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, 5000000000ULL));
    uint64_t t1 = now_ns();

    uint8_t *pixels = NULL;
    VK_CHECK(vkMapMemory(dev, rb_mem, 0, img_bytes, 0, (void **)&pixels));
    uint64_t lit_pixels = 0, bad_alpha = 0;
    uint32_t bg_b = pixels[0], bg_g = pixels[1], bg_r = pixels[2];
    uint32_t cx_b = pixels[(H/2 * W + W/2) * 4 + 0];
    uint32_t cx_g = pixels[(H/2 * W + W/2) * 4 + 1];
    uint32_t cx_r = pixels[(H/2 * W + W/2) * 4 + 2];
    for (size_t i = 0; i < (size_t)W * H; i++) {
        if (pixels[i * 4 + 3] != 255) bad_alpha++;
        uint8_t b = pixels[i * 4 + 0], g = pixels[i * 4 + 1], r = pixels[i * 4 + 2];
        if (abs((int)r - (int)bg_r) > 10 || abs((int)g - (int)bg_g) > 10 || abs((int)b - (int)bg_b) > 10)
            lit_pixels++;
    }
    bool valid_cube = !bad_alpha && lit_pixels > 50000 && lit_pixels < W * H * 3 / 4 &&
        bg_r == 13 && bg_g == 18 && bg_b == 33 &&
        (abs((int)cx_r - 13) > 10 || abs((int)cx_g - 18) > 10 || abs((int)cx_b - 33) > 10);
    printf("  3D Render PASS=%s | 1024x1024 tiled GDDR7 -> detile D2H in %.2f ms\n",
           valid_cube ? "YES" : "NO", (double)(t1 - t0) / 1e6);
    printf("  Corner BG RGB=(%u,%u,%u) | Center Cube RGB=(%u,%u,%u) | Shaded Cube Pixels=%llu (%.1f%%)\n",
           bg_r, bg_g, bg_b, cx_r, cx_g, cx_b, (unsigned long long)lit_pixels,
           100.0 * (double)lit_pixels / (double)(W * H));

    if (png_out && png_out[0]) {
        save_bgra_png(png_out, pixels, W, H);
        printf("  Saved 3D hardware render proof PNG: %s\n", png_out);
    }
    vkUnmapMemory(dev, rb_mem);
    if (!valid_cube) { fprintf(stderr, "FAIL: 3D cube not rendered!\n"); exit(1); }

    vkDestroyFence(dev, fence, NULL);
    vkFreeCommandBuffers(dev, pool, 1, &cmd);
    vkDestroyBuffer(dev, rb_buf, NULL); vkFreeMemory(dev, rb_mem, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyFramebuffer(dev, fb, NULL);
    vkDestroyRenderPass(dev, rp, NULL);
    vkDestroyImageView(dev, depth_view, NULL); vkDestroyImageView(dev, color_view, NULL);
    vkDestroyImage(dev, depth_img, NULL); vkFreeMemory(dev, depth_mem, NULL);
    vkDestroyImage(dev, color_img, NULL); vkFreeMemory(dev, color_mem, NULL);
    }

    if (run_wsi) {
    /* ---- TEST 3: Live macOS VK_EXT_metal_surface (CAMetalLayer) 60-Frame Swapchain ---- */
    printf("\n--- [3/3] Native macOS VK_EXT_metal_surface (CAMetalLayer) 60-Frame Swapchain Test ---\n");
    @autoreleasepool {
        [NSApplication sharedApplication];
        [NSApp setActivationPolicy:NSApplicationActivationPolicyAccessory];

        const uint32_t SW = 800, SH = 600;
        NSRect rect = NSMakeRect(100, 100, SW, SH);
        NSWindow *win = [[NSWindow alloc] initWithContentRect:rect
                                                    styleMask:(NSWindowStyleMaskTitled | NSWindowStyleMaskClosable)
                                                      backing:NSBackingStoreBuffered
                                                        defer:NO];
        [win setTitle:@"RTX 5070 Native Vulkan 1.4 (Mesa NVK + Metal WSI)"];
        NSView *view = [win contentView];
        [view setWantsLayer:YES];
        CAMetalLayer *layer = [CAMetalLayer layer];
        layer.contentsScale = 1.0;
        layer.drawableSize = CGSizeMake(SW, SH);
        [view setLayer:layer];
        [win makeKeyAndOrderFront:nil];

        VkMetalSurfaceCreateInfoEXT sci = {
            .sType = VK_STRUCTURE_TYPE_METAL_SURFACE_CREATE_INFO_EXT,
            .pLayer = layer,
        };
        VkSurfaceKHR surface = VK_NULL_HANDLE;
        VK_CHECK(vkCreateMetalSurfaceEXT(inst, &sci, NULL, &surface));

        VkBool32 supported = VK_FALSE;
        VK_CHECK(vkGetPhysicalDeviceSurfaceSupportKHR(pdev, qfam, surface, &supported));
        if (!supported) { fprintf(stderr, "FAIL: Surface not supported!\n"); exit(1); }

        VkSurfaceCapabilitiesKHR caps;
        VK_CHECK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(pdev, surface, &caps));
        printf("  Metal surface caps: current=%ux%u minImages=%u maxImages=%u\n",
               caps.currentExtent.width, caps.currentExtent.height, caps.minImageCount, caps.maxImageCount);

        VkExtent2D ext = { SW, SH };
        uint32_t img_cnt = caps.minImageCount < 3 ? 3 : caps.minImageCount;
        if (caps.maxImageCount > 0 && img_cnt > caps.maxImageCount) img_cnt = caps.maxImageCount;

        VkPresentModeKHR mode = rtx_present_mode(pdev, surface);
        VkSwapchainCreateInfoKHR swci = {
            .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
            .surface = surface,
            .minImageCount = img_cnt,
            .imageFormat = VK_FORMAT_B8G8R8A8_UNORM,
            .imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR,
            .imageExtent = ext,
            .imageArrayLayers = 1,
            .imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
            .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
            .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
            .presentMode = mode,
            .clipped = VK_TRUE,
        };
        VkSwapchainKHR swapchain;
        VK_CHECK(vkCreateSwapchainKHR(dev, &swci, NULL, &swapchain));

        uint32_t sc_count = 0;
        VK_CHECK(vkGetSwapchainImagesKHR(dev, swapchain, &sc_count, NULL));
        if (!sc_count || sc_count > 8) { fprintf(stderr, "Unexpected swapchain image count\n"); exit(1); }
        VkImage sc_imgs[8];
        VK_CHECK(vkGetSwapchainImagesKHR(dev, swapchain, &sc_count, sc_imgs));
        printf("  Created VkSwapchainKHR (%ux%u, %u images)\n",
               ext.width, ext.height, sc_count);

        VkImage sw_depth;
        VkDeviceMemory sw_depth_mem;
        create_image_2d(dev, mp, ext.width, ext.height, VK_FORMAT_D32_SFLOAT,
                        VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT, &sw_depth, &sw_depth_mem);
        VkImageView sw_depth_view;
        VkImageViewCreateInfo sdvci = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
            .image = sw_depth, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_D32_SFLOAT,
            .subresourceRange = { VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1 },
        };
        VK_CHECK(vkCreateImageView(dev, &sdvci, NULL, &sw_depth_view));

        VkAttachmentDescription sw_atts[2] = {
            {
                .format = VK_FORMAT_B8G8R8A8_UNORM, .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
                .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            },
            {
                .format = VK_FORMAT_D32_SFLOAT, .samples = VK_SAMPLE_COUNT_1_BIT,
                .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
            },
        };
        VkRenderPassCreateInfo sw_rpci = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
            .attachmentCount = 2, .pAttachments = sw_atts,
            .subpassCount = 1, .pSubpasses = &sub,
        };
        VkRenderPass sw_rp;
        VK_CHECK(vkCreateRenderPass(dev, &sw_rpci, NULL, &sw_rp));
        VkPipeline sw_pipe = create_3d_pipeline(dev, sw_rp, pl, vs, fs, ext.width, ext.height);

        VkImageView sc_views[8];
        VkFramebuffer sc_fbs[8];
        for (uint32_t i = 0; i < sc_count; i++) {
            VkImageViewCreateInfo ivci = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
                .image = sc_imgs[i], .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_B8G8R8A8_UNORM,
                .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
            };
            VK_CHECK(vkCreateImageView(dev, &ivci, NULL, &sc_views[i]));
            VkImageView at[2] = { sc_views[i], sw_depth_view };
            VkFramebufferCreateInfo fci2 = {
                .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
                .renderPass = sw_rp, .attachmentCount = 2, .pAttachments = at,
                .width = ext.width, .height = ext.height, .layers = 1,
            };
            VK_CHECK(vkCreateFramebuffer(dev, &fci2, NULL, &sc_fbs[i]));
        }

        VkCommandBuffer sc_cmd;
        VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &sc_cmd));
        /* A submit fence does not guarantee the presentation wait has retired. */
        VkSemaphore img_avail, render_done[8];
        VkSemaphoreCreateInfo sem_ci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
        VK_CHECK(vkCreateSemaphore(dev, &sem_ci, NULL, &img_avail));
        for (uint32_t i = 0; i < sc_count; i++)
            VK_CHECK(vkCreateSemaphore(dev, &sem_ci, NULL, &render_done[i]));
        VkFence frame_fence;
        VK_CHECK(vkCreateFence(dev, &fence_ci, NULL, &frame_fence));

        const uint32_t NUM_FRAMES = 60;
        uint64_t f_start = now_ns();
        for (uint32_t f = 0; f < NUM_FRAMES; f++) {
            /* Pump macOS RunLoop briefly so CoreAnimation recycles CAMetalDrawables */
            @autoreleasepool {
                NSEvent *ev;
                while ((ev = [NSApp nextEventMatchingMask:NSEventMaskAny
                                                untilDate:nil
                                                   inMode:NSDefaultRunLoopMode
                                                  dequeue:YES]) != nil) {
                    [NSApp sendEvent:ev];
                }
            }

            uint32_t idx = 0;
            VkResult ar = vkAcquireNextImageKHR(dev, swapchain, 5000000000ULL, img_avail, VK_NULL_HANDLE, &idx);
            if (ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) {
                fprintf(stderr, "FAIL: vkAcquireNextImageKHR -> %d at frame %u\n", (int)ar, f);
                exit(1);
            }

            VK_CHECK(vkResetCommandBuffer(sc_cmd, 0));
            VK_CHECK(vkBeginCommandBuffer(sc_cmd, &bi));
            VkRenderPassBeginInfo rbi = {
                .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
                .renderPass = sw_rp, .framebuffer = sc_fbs[idx],
                .renderArea = { {0, 0}, ext },
                .clearValueCount = 2, .pClearValues = clears,
            };
            vkCmdBeginRenderPass(sc_cmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdBindPipeline(sc_cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, sw_pipe);
            vkCmdBindVertexBuffers(sc_cmd, 0, 1, &vb, &vb_off);
            vkCmdBindIndexBuffer(sc_cmd, ib, 0, VK_INDEX_TYPE_UINT16);
            PushMVP fpc;
            build_cube_mvp(&fpc, 0.3f + (float)f * 0.08f, 0.4f + (float)f * 0.03f, (float)ext.width / (float)ext.height);
            vkCmdPushConstants(sc_cmd, pl, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(fpc), &fpc);
            vkCmdDrawIndexed(sc_cmd, 36, 1, 0, 0, 0);
            vkCmdEndRenderPass(sc_cmd);
            VK_CHECK(vkEndCommandBuffer(sc_cmd));

            VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            VkSubmitInfo fsi = {
                .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .waitSemaphoreCount = 1, .pWaitSemaphores = &img_avail, .pWaitDstStageMask = &wait_stage,
                .commandBufferCount = 1, .pCommandBuffers = &sc_cmd,
                .signalSemaphoreCount = 1, .pSignalSemaphores = &render_done[idx],
            };
            VK_CHECK(vkResetFences(dev, 1, &frame_fence));
            VK_CHECK(vkQueueSubmit(queue, 1, &fsi, frame_fence));

            VkPresentInfoKHR pi = {
                .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
                .waitSemaphoreCount = 1, .pWaitSemaphores = &render_done[idx],
                .swapchainCount = 1, .pSwapchains = &swapchain, .pImageIndices = &idx,
            };
            VkResult pr = vkQueuePresentKHR(queue, &pi);
            if (pr != VK_SUCCESS && pr != VK_SUBOPTIMAL_KHR) {
                fprintf(stderr, "FAIL: vkQueuePresentKHR -> %d at frame %u\n", (int)pr, f);
                exit(1);
            }
            VK_CHECK(vkWaitForFences(dev, 1, &frame_fence, VK_TRUE, 5000000000ULL));
        }
        uint64_t f_end = now_ns();
        double total_s = (double)(f_end - f_start) / 1e9;
        printf("  Metal WSI submit/present PASS=YES | Submitted %u 800x600 3D frames in %.3f s (%.1f FPS, %.2f ms/frame)\n",
               NUM_FRAMES, total_s, (double)NUM_FRAMES / total_s, (total_s * 1000.0) / (double)NUM_FRAMES);

        VK_CHECK(vkDeviceWaitIdle(dev));
        vkDestroyFence(dev, frame_fence, NULL);
        for (uint32_t i = 0; i < sc_count; i++)
            vkDestroySemaphore(dev, render_done[i], NULL);
        vkDestroySemaphore(dev, img_avail, NULL);
        vkFreeCommandBuffers(dev, pool, 1, &sc_cmd);
        for (uint32_t i = 0; i < sc_count; i++) {
            vkDestroyFramebuffer(dev, sc_fbs[i], NULL);
            vkDestroyImageView(dev, sc_views[i], NULL);
        }
        vkDestroyPipeline(dev, sw_pipe, NULL);
        vkDestroyRenderPass(dev, sw_rp, NULL);
        vkDestroyImageView(dev, sw_depth_view, NULL);
        vkDestroyImage(dev, sw_depth, NULL);
        vkFreeMemory(dev, sw_depth_mem, NULL);
        vkDestroySwapchainKHR(dev, swapchain, NULL);
        vkDestroySurfaceKHR(inst, surface, NULL);
        [win close];
    }
    }

    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyBuffer(dev, ib, NULL); vkFreeMemory(dev, ib_mem, NULL);
    vkDestroyBuffer(dev, vb, NULL); vkFreeMemory(dev, vb_mem, NULL);
    vkDestroyShaderModule(dev, fs, NULL);
    vkDestroyShaderModule(dev, vs, NULL);
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IONBF, 0);
    setvbuf(stderr, NULL, _IONBF, 0);
    const char *spv_dir = (argc > 1) ? argv[1] : ".";
    const char *png_out = (argc > 2) ? argv[2] : "";
    const char *mode    = (argc > 3) ? argv[3] : "--all";
    bool run_compute = (strcmp(mode, "--all") == 0 || strcmp(mode, "--compute-only") == 0);
    bool run_3d      = (strcmp(mode, "--all") == 0 || strcmp(mode, "--3d-only") == 0);
    bool run_wsi     = (strcmp(mode, "--all") == 0 || strcmp(mode, "--wsi-only") == 0);
    if (argc > 4 || (!run_compute && !run_3d && !run_wsi)) {
        fprintf(stderr, "Usage: %s [shader_dir [png [--all|--compute-only|--3d-only|--wsi-only]]]\n", argv[0]);
        return 2;
    }

    printf("=========================================================================\n");
    printf(" RTX 5070 Native macOS ARM64 Vulkan 1.4 End-to-End Verification (Mesa NVK)\n");
    printf("=========================================================================\n");

    const char *inst_exts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_EXT_METAL_SURFACE_EXTENSION_NAME,
    };
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "rtx5070-nvk-verify",
        .apiVersion = VK_API_VERSION_1_4,
    };
    VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
        .enabledExtensionCount = 2,
        .ppEnabledExtensionNames = inst_exts,
    };
    VkInstance inst;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

    VkPhysicalDevice pdev = rtx_select(inst);
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(pdev, &props);
    printf("Physical Device: %s (Vulkan %u.%u.%u, vendor=0x%04x device=0x%04x)\n",
           props.deviceName,
           VK_API_VERSION_MAJOR(props.apiVersion),
           VK_API_VERSION_MINOR(props.apiVersion),
           VK_API_VERSION_PATCH(props.apiVersion),
           props.vendorID, props.deviceID);

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pdev, &mp);
    for (uint32_t i = 0; i < mp.memoryHeapCount; i++) {
        printf("  Heap[%u]: %.1f MB (flags=0x%x)\n", i, (double)mp.memoryHeaps[i].size / (1024.0 * 1024.0), mp.memoryHeaps[i].flags);
    }

    uint32_t family = rtx_family(pdev, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT);
    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &qprio,
    };
    const char *dev_exts[] = { VK_KHR_SWAPCHAIN_EXTENSION_NAME };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 1, .ppEnabledExtensionNames = dev_exts,
    };
    VkDevice dev;
    VK_CHECK(vkCreateDevice(pdev, &dci, NULL, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, family, 0, &queue);

    VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = family,
    };
    VkCommandPool pool;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, NULL, &pool));

    if (run_compute)
        run_compute_test(dev, queue, pool, &mp, spv_dir);
    if (run_3d || run_wsi)
        run_3d_and_metal_wsi_tests(inst, pdev, dev, queue, family, pool, &mp, spv_dir, png_out, run_3d, run_wsi);

    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);
    printf("\nVULKAN 1.4 VERIFICATION (%s) PASSED LIVE ON RTX 5070 SILICON!\n", mode);
    return 0;
}
