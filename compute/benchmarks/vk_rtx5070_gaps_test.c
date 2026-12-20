/*
 * vk_rtx5070_gaps_test.c
 *
 * Live RTX 5070 hardware verification suite for:
 *   1. Host-visible coherent device-local memory (DEVICE_LOCAL | HOST_VISIBLE)
 *   2. Tiled color clear/readback correctness + fill-rate
 *   3. Vulkan Video H.264 Decode on 6th-Gen NVDEC0 (0xCFB0)
 *   4. Multi-Process GPU Sharing (nvgpu-brokerd) + Cross-Process VK_KHR_external_memory_fd
 *      + SIGKILL Client Crash Isolation (--multiprocess)
 */
#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

#include "vk_rtx5070_test.h"

static const char *g_self_exe = NULL;

static double now_ms(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1000.0 + (double)tv.tv_usec / 1000.0;
}

#define VK_CHECK(x) do { \
    VkResult _r = (x); \
    if (_r != VK_SUCCESS) { \
        fprintf(stderr, "VK_CHECK failed at %s:%d: %d (%s)\n", __FILE__, __LINE__, _r, #x); \
        return -1; \
    } \
} while (0)

static uint32_t *load_spv(const char *path, size_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "Failed to open SPIR-V: %s\n", path);
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (sz <= 0 || (sz & 3)) { fclose(f); return NULL; }
    uint32_t *buf = (uint32_t *)malloc((size_t)sz);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return NULL; }
    fclose(f);
    *out_size = (size_t)sz;
    return buf;
}

static int find_mem_type(const VkPhysicalDeviceMemoryProperties *mp, uint32_t type_bits,
                         VkMemoryPropertyFlags req, VkMemoryPropertyFlags forbid) {
    for (uint32_t i = 0; i < mp->memoryTypeCount; i++) {
        if (!(type_bits & (1u << i))) continue;
        VkMemoryPropertyFlags f = mp->memoryTypes[i].propertyFlags;
        if ((f & req) == req && (f & forbid) == 0) return (int)i;
    }
    return -1;
}

static int pick_rtx5070(VkInstance inst, VkPhysicalDevice *out_pd,
                        VkPhysicalDeviceMemoryProperties *out_mp,
                        uint32_t *out_gfx_qf, uint32_t *out_vdec_qf) {
    VkPhysicalDevice chosen = rtx_select(inst);
    *out_pd = chosen;
    vkGetPhysicalDeviceMemoryProperties(chosen, out_mp);

    uint32_t qfc = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(chosen, &qfc, NULL);
    VkQueueFamilyProperties *qfs = (VkQueueFamilyProperties *)calloc(qfc, sizeof(*qfs));
    if (!qfs) return -1;
    vkGetPhysicalDeviceQueueFamilyProperties(chosen, &qfc, qfs);
    *out_gfx_qf = UINT32_MAX;
    *out_vdec_qf = UINT32_MAX;
    for (uint32_t i = 0; i < qfc; i++) {
        if (*out_gfx_qf == UINT32_MAX &&
            (qfs[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            *out_gfx_qf = i;
        }
        if (*out_vdec_qf == UINT32_MAX &&
            (qfs[i].queueFlags & VK_QUEUE_VIDEO_DECODE_BIT_KHR)) {
            *out_vdec_qf = i;
        }
    }
    free(qfs);
    return (*out_gfx_qf != UINT32_MAX) ? 0 : -1;
}

/* Helper: run fma.comp.spv on three buffers A, B, C (C[i] = A[i] * B[i] + i * 0.125) */
static int run_fma_compute(VkDevice dev, VkQueue q, VkCommandPool pool,
                           const char *shader_dir,
                           VkBuffer bufA, VkBuffer bufB, VkBuffer bufC, uint32_t n) {
    char path[512];
    snprintf(path, sizeof(path), "%s/fma.comp.spv", shader_dir);
    size_t spv_sz = 0;
    uint32_t *spv = load_spv(path, &spv_sz);
    if (!spv) return -1;

    VkShaderModule sm = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci = {
        .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = spv_sz,
        .pCode = spv,
    };
    VK_CHECK(vkCreateShaderModule(dev, &smci, NULL, &sm));
    free(spv);

    VkDescriptorSetLayoutBinding bindings[3];
    memset(bindings, 0, sizeof(bindings));
    for (uint32_t i = 0; i < 3; i++) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo dslci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 3,
        .pBindings = bindings,
    };
    VK_CHECK(vkCreateDescriptorSetLayout(dev, &dslci, NULL, &dsl));

    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci = {
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .setLayoutCount = 1,
        .pSetLayouts = &dsl,
    };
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
    VkPipeline pipe = VK_NULL_HANDLE;
    VK_CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpci, NULL, &pipe));

    VkDescriptorPoolSize ps = { .type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 3 };
    VkDescriptorPool dp = VK_NULL_HANDLE;
    VkDescriptorPoolCreateInfo dpci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 1,
        .poolSizeCount = 1,
        .pPoolSizes = &ps,
    };
    VK_CHECK(vkCreateDescriptorPool(dev, &dpci, NULL, &dp));

    VkDescriptorSet ds = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo dsai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = dp,
        .descriptorSetCount = 1,
        .pSetLayouts = &dsl,
    };
    VK_CHECK(vkAllocateDescriptorSets(dev, &dsai, &ds));

    VkDescriptorBufferInfo bis[3] = {
        { .buffer = bufA, .offset = 0, .range = (VkDeviceSize)n * sizeof(float) },
        { .buffer = bufB, .offset = 0, .range = (VkDeviceSize)n * sizeof(float) },
        { .buffer = bufC, .offset = 0, .range = (VkDeviceSize)n * sizeof(float) },
    };
    VkWriteDescriptorSet writes[3];
    memset(writes, 0, sizeof(writes));
    for (uint32_t i = 0; i < 3; i++) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = ds;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &bis[i];
    }
    vkUpdateDescriptorSets(dev, 3, writes, 0, NULL);

    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &ds, 0, NULL);
    vkCmdDispatch(cb, (n + 255) / 256, 1, 1);
    VkMemoryBarrier host = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &host, 0, NULL, 0, NULL);
    VK_CHECK(vkEndCommandBuffer(cb));

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cb,
    };
    VK_CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(q));

    vkFreeCommandBuffers(dev, pool, 1, &cb);
    vkDestroyDescriptorPool(dev, dp, NULL);
    vkDestroyPipeline(dev, pipe, NULL);
    vkDestroyPipelineLayout(dev, pl, NULL);
    vkDestroyDescriptorSetLayout(dev, dsl, NULL);
    vkDestroyShaderModule(dev, sm, NULL);
    return 0;
}

/* =========================================================================
 * TEST 1: Host-visible coherent device-local memory (DEVICE_LOCAL | HOST_VISIBLE)
 * ========================================================================= */
static int test_bar1_vram(VkDevice dev, VkQueue q, VkCommandPool pool,
                          const VkPhysicalDeviceMemoryProperties *mp,
                          const char *shader_dir) {
    printf("\n--- [1/3] Host-visible coherent device-local memory (DEVICE_LOCAL|HOST_VISIBLE) ---\n");
    const uint32_t N = 65536; /* 256 KB per buffer; also test a 4 MB WC burst */
    const VkDeviceSize sz = (VkDeviceSize)N * sizeof(float);

    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = sz,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VkBuffer bufs[3];
    VkDeviceMemory mems[3];
    float *ptrs[3];
    for (int i = 0; i < 3; i++) {
        VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &bufs[i]));
        VkMemoryRequirements mr;
        vkGetBufferMemoryRequirements(dev, bufs[i], &mr);
        int mt = find_mem_type(mp, mr.memoryTypeBits,
                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                               0);
        if (mt < 0) {
            fprintf(stderr, "  FAIL: No DEVICE_LOCAL | HOST_VISIBLE BAR1 memory type!\n");
            return -1;
        }
        VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = mr.size,
            .memoryTypeIndex = (uint32_t)mt,
        };
        VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &mems[i]));
        VK_CHECK(vkBindBufferMemory(dev, bufs[i], mems[i], 0));
        VK_CHECK(vkMapMemory(dev, mems[i], 0, sz, 0, (void **)&ptrs[i]));
    }

    /* Write directly from ARM64 CPU into GDDR7 via BAR1 WC */
    for (uint32_t i = 0; i < N; i++) {
        ptrs[0][i] = (float)i * 0.25f;
        ptrs[1][i] = -10.0f + (float)(i & 127);
        ptrs[2][i] = 0.0f;
    }

    double t0 = now_ms();
    if (run_fma_compute(dev, q, pool, shader_dir, bufs[0], bufs[1], bufs[2], N) != 0)
        return -1;
    double elapsed = now_ms() - t0;

    /* Read back directly from GDDR7 via BAR1 */
    uint32_t errors = 0;
    float max_err = 0.0f;
    for (uint32_t i = 0; i < N; i++) {
        float a = (float)i * 0.25f;
        float b = -10.0f + (float)(i & 127);
        float expected = a * b + (float)i * 0.125f;
        float err = fabsf(ptrs[2][i] - expected);
        if (err > max_err) max_err = err;
        if (!isfinite(err) || err > 1e-2f) errors++;
    }

    /* 4 MB BAR1 WC write bandwidth microbench */
    VkBuffer bw_buf = VK_NULL_HANDLE;
    VkDeviceMemory bw_mem = VK_NULL_HANDLE;
    const size_t bw_sz = 4u * 1024u * 1024u;
    VkBufferCreateInfo bw_bci = bci;
    bw_bci.size = bw_sz;
    VK_CHECK(vkCreateBuffer(dev, &bw_bci, NULL, &bw_buf));
    VkMemoryRequirements bw_mr;
    vkGetBufferMemoryRequirements(dev, bw_buf, &bw_mr);
    int mt = find_mem_type(mp, bw_mr.memoryTypeBits,
                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    if (mt < 0) return -1;
    VkMemoryAllocateInfo bw_mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = bw_mr.size,
        .memoryTypeIndex = (uint32_t)mt,
    };
    VK_CHECK(vkAllocateMemory(dev, &bw_mai, NULL, &bw_mem));
    VK_CHECK(vkBindBufferMemory(dev, bw_buf, bw_mem, 0));
    void *bw_ptr = NULL;
    VK_CHECK(vkMapMemory(dev, bw_mem, 0, bw_sz, 0, &bw_ptr));
    void *src_buf = malloc(bw_sz);
    if (!src_buf) return -1;
    memset(src_buf, 0x5A, bw_sz);
    double w0 = now_ms();
    for (int it = 0; it < 16; it++) memcpy(bw_ptr, src_buf, bw_sz);
    double w_ms = now_ms() - w0;
    double wc_mbs = (16.0 * (double)bw_sz / (1024.0 * 1024.0)) / (w_ms / 1000.0);
    free(src_buf);
    vkUnmapMemory(dev, bw_mem);
    vkDestroyBuffer(dev, bw_buf, NULL);
    vkFreeMemory(dev, bw_mem, NULL);

    for (int i = 0; i < 3; i++) {
        vkUnmapMemory(dev, mems[i]);
        vkDestroyBuffer(dev, bufs[i], NULL);
        vkFreeMemory(dev, mems[i], NULL);
    }

    printf("  Mapped device-local memory PASS=%s | errors=%u max_err=%.6f | compute=%.2f ms | 64 MiB mapped writes=%.1f MB/s\n",
           errors == 0 ? "YES" : "NO", errors, max_err, elapsed, wc_mbs);
    return errors == 0 ? 0 : -1;
}

/* =========================================================================
 * TEST 2: Tiled render target clear and readback (2048x2048x40)
 * ========================================================================= */
static int test_tiled_clear(VkDevice dev, VkQueue q, VkCommandPool pool,
                                     const VkPhysicalDeviceMemoryProperties *mp) {
    printf("\n--- [2/3] 2048x2048 tiled RT clear and readback, 40 passes ---\n");
    const uint32_t W = 2048, H = 2048;

    VkImageCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .extent = { W, H, 1 },
        .mipLevels = 1,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    VkImage img = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImage(dev, &ici, NULL, &img));
    VkMemoryRequirements mr;
    vkGetImageMemoryRequirements(dev, img, &mr);
    int mt = find_mem_type(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                           VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size,
        .memoryTypeIndex = (uint32_t)mt,
    };
    VkDeviceMemory imem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &imem));
    VK_CHECK(vkBindImageMemory(dev, img, imem, 0));

    VkImageViewCreateInfo ivci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = img,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    VkImageView iv = VK_NULL_HANDLE;
    VK_CHECK(vkCreateImageView(dev, &ivci, NULL, &iv));

    /* Readback staging buffer */
    VkDeviceSize rsz = (VkDeviceSize)W * H * 4;
    VkBuffer rbuf = VK_NULL_HANDLE;
    VkBufferCreateInfo rbci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = rsz,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VK_CHECK(vkCreateBuffer(dev, &rbci, NULL, &rbuf));
    VkMemoryRequirements rmr;
    vkGetBufferMemoryRequirements(dev, rbuf, &rmr);
    int hmt = find_mem_type(mp, rmr.memoryTypeBits,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkMemoryAllocateInfo rmai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = rmr.size,
        .memoryTypeIndex = (uint32_t)hmt,
    };
    VkDeviceMemory rmem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(dev, &rmai, NULL, &rmem));
    VK_CHECK(vkBindBufferMemory(dev, rbuf, rmem, 0));

    VkAttachmentDescription att = {
        .format = VK_FORMAT_R8G8B8A8_UNORM,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR,
        .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
        .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE,
        .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
        .initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
    };
    VkAttachmentReference aref = { .attachment = 0, .layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkSubpassDescription sub = {
        .pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS,
        .colorAttachmentCount = 1,
        .pColorAttachments = &aref,
    };
    VkRenderPass rp = VK_NULL_HANDLE;
    VkRenderPassCreateInfo rpci = {
        .sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO,
        .attachmentCount = 1, .pAttachments = &att,
        .subpassCount = 1, .pSubpasses = &sub,
    };
    VK_CHECK(vkCreateRenderPass(dev, &rpci, NULL, &rp));

    VkFramebuffer fb = VK_NULL_HANDLE;
    VkFramebufferCreateInfo fbci = {
        .sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO,
        .renderPass = rp,
        .attachmentCount = 1, .pAttachments = &iv,
        .width = W, .height = H, .layers = 1,
    };
    VK_CHECK(vkCreateFramebuffer(dev, &fbci, NULL, &fb));

    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
    };
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cb));
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));

    VkImageMemoryBarrier b0 = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
        .srcAccessMask = 0,
        .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
        .image = img,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 },
    };
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         0, 0, NULL, 0, NULL, 1, &b0);

    const int PASSES = 40;
    for (int p = 0; p < PASSES; p++) {
        if (p > 0) {
            VkMemoryBarrier clear = {
                .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
            };
            vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 0, 1, &clear, 0, NULL, 0, NULL);
        }
        VkClearValue cv = { .color = { .float32 = { (p & 1) ? 1.0f : 0.0f, 0.5f, 0.75f, 1.0f } } };
        if (p == PASSES - 1) {
            cv.color.float32[0] = 64.0f / 255.0f;
            cv.color.float32[1] = 128.0f / 255.0f;
            cv.color.float32[2] = 192.0f / 255.0f;
            cv.color.float32[3] = 1.0f;
        }
        VkRenderPassBeginInfo rpbi = {
            .sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO,
            .renderPass = rp,
            .framebuffer = fb,
            .renderArea = { {0, 0}, {W, H} },
            .clearValueCount = 1,
            .pClearValues = &cv,
        };
        vkCmdBeginRenderPass(cb, &rpbi, VK_SUBPASS_CONTENTS_INLINE);
        vkCmdEndRenderPass(cb);
    }
    VK_CHECK(vkEndCommandBuffer(cb));

    double t0 = now_ms();
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb };
    VK_CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(q));
    double fill_ms = now_ms() - t0;

    /* Copy image to linear staging and verify pixels */
    VK_CHECK(vkResetCommandBuffer(cb, 0));
    VK_CHECK(vkBeginCommandBuffer(cb, &bi));
    VkImageMemoryBarrier b1 = b0;
    b1.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    b1.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    b1.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, NULL, 0, NULL, 1, &b1);
    VkBufferImageCopy bic = {
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .imageExtent = { W, H, 1 },
    };
    vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rbuf, 1, &bic);
    VK_CHECK(vkEndCommandBuffer(cb));
    VK_CHECK(vkQueueSubmit(q, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(q));

    uint8_t *px = NULL;
    VK_CHECK(vkMapMemory(dev, rmem, 0, rsz, 0, (void **)&px));
    uint32_t bad = 0;
    for (uint32_t i = 0; i < W * H; i++) {
        if (abs((int)px[i*4+0] - 64) > 1 || abs((int)px[i*4+1] - 128) > 1 ||
            abs((int)px[i*4+2] - 192) > 1 || px[i*4+3] != 255) {
            bad++;
        }
    }
    vkUnmapMemory(dev, rmem);

    double total_gb = (double)PASSES * (double)rsz / (1024.0 * 1024.0 * 1024.0);
    double gbs = total_gb / (fill_ms / 1000.0);
    const char *dbg = getenv("NVK_DEBUG");
    printf("  Tiled clear/readback PASS=%s (NVK_DEBUG=%s) | bad_px=%u | 40x 2048x2048 in %.2f ms (%.1f GB/s effective)\n",
           bad == 0 ? "YES" : "NO", dbg ? dbg : "none", bad, fill_ms, gbs);

    vkFreeCommandBuffers(dev, pool, 1, &cb);
    vkDestroyFramebuffer(dev, fb, NULL);
    vkDestroyRenderPass(dev, rp, NULL);
    vkDestroyBuffer(dev, rbuf, NULL);
    vkFreeMemory(dev, rmem, NULL);
    vkDestroyImageView(dev, iv, NULL);
    vkDestroyImage(dev, img, NULL);
    vkFreeMemory(dev, imem, NULL);
    return bad == 0 ? 0 : -1;
}

/* =========================================================================
 * TEST 3: Vulkan Video H.264 Decode on 6th-Gen NVDEC0 (0xCFB0)
 * ========================================================================= */
#include "vk_rtx5070_h264.h"

static int video_buffer(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                        VkDeviceSize size, VkBufferUsageFlags usage, const VkVideoProfileListInfoKHR *profiles,
                        VkBuffer *buf, VkDeviceMemory *memory, uint8_t **ptr) {
    VkBufferCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .pNext = profiles,
        .size = size, .usage = usage, .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    VK_CHECK(vkCreateBuffer(dev, &ci, NULL, buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, *buf, &mr);
    int index = find_mem_type(mp, mr.memoryTypeBits,
                              VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, 0);
    if (index < 0) return -1;
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = mr.size, .memoryTypeIndex = (uint32_t)index,
    };
    VK_CHECK(vkAllocateMemory(dev, &mai, NULL, memory));
    VK_CHECK(vkBindBufferMemory(dev, *buf, *memory, 0));
    VK_CHECK(vkMapMemory(dev, *memory, 0, size, 0, (void **)ptr));
    return 0;
}

static int test_vulkan_video_nvdec(VkInstance inst, VkPhysicalDevice pd, VkDevice dev,
                                   uint32_t gfx_qf, VkQueue gfx_queue, VkCommandPool gfx_pool,
                                   uint32_t vdec_qf, const VkPhysicalDeviceMemoryProperties *mp) {
    printf("\n--- [3/3] Vulkan Video H.264 Decode (6th-Gen NVDEC0 0xCFB0) ---\n");
    if (vdec_qf == UINT32_MAX) {
        fprintf(stderr, "  FAIL: No VK_QUEUE_VIDEO_DECODE_BIT_KHR queue family exposed!\n");
        return -1;
    }

    PFN_vkGetPhysicalDeviceVideoCapabilitiesKHR fn_get_caps =
        (PFN_vkGetPhysicalDeviceVideoCapabilitiesKHR)vkGetInstanceProcAddr(inst, "vkGetPhysicalDeviceVideoCapabilitiesKHR");
    PFN_vkCreateVideoSessionKHR fn_create_vs =
        (PFN_vkCreateVideoSessionKHR)vkGetDeviceProcAddr(dev, "vkCreateVideoSessionKHR");
    PFN_vkDestroyVideoSessionKHR fn_destroy_vs =
        (PFN_vkDestroyVideoSessionKHR)vkGetDeviceProcAddr(dev, "vkDestroyVideoSessionKHR");
    PFN_vkGetVideoSessionMemoryRequirementsKHR fn_get_vsmr =
        (PFN_vkGetVideoSessionMemoryRequirementsKHR)vkGetDeviceProcAddr(dev, "vkGetVideoSessionMemoryRequirementsKHR");
    PFN_vkBindVideoSessionMemoryKHR fn_bind_vsm =
        (PFN_vkBindVideoSessionMemoryKHR)vkGetDeviceProcAddr(dev, "vkBindVideoSessionMemoryKHR");
    PFN_vkCmdBeginVideoCodingKHR fn_begin_vc =
        (PFN_vkCmdBeginVideoCodingKHR)vkGetDeviceProcAddr(dev, "vkCmdBeginVideoCodingKHR");
    PFN_vkCmdControlVideoCodingKHR fn_ctrl_vc =
        (PFN_vkCmdControlVideoCodingKHR)vkGetDeviceProcAddr(dev, "vkCmdControlVideoCodingKHR");
    PFN_vkCmdEndVideoCodingKHR fn_end_vc =
        (PFN_vkCmdEndVideoCodingKHR)vkGetDeviceProcAddr(dev, "vkCmdEndVideoCodingKHR");

    if (!fn_get_caps || !fn_create_vs || !fn_destroy_vs || !fn_get_vsmr || !fn_bind_vsm ||
        !fn_begin_vc || !fn_ctrl_vc || !fn_end_vc) {
        fprintf(stderr, "  FAIL: Missing Vulkan Video entrypoints!\n");
        return -1;
    }

    VkVideoDecodeH264ProfileInfoKHR h264_prof = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PROFILE_INFO_KHR,
        .stdProfileIdc = STD_VIDEO_H264_PROFILE_IDC_MAIN,
        .pictureLayout = VK_VIDEO_DECODE_H264_PICTURE_LAYOUT_PROGRESSIVE_KHR,
    };
    VkVideoProfileInfoKHR prof = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_INFO_KHR,
        .pNext = &h264_prof,
        .videoCodecOperation = VK_VIDEO_CODEC_OPERATION_DECODE_H264_BIT_KHR,
        .chromaSubsampling = VK_VIDEO_CHROMA_SUBSAMPLING_420_BIT_KHR,
        .lumaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
        .chromaBitDepth = VK_VIDEO_COMPONENT_BIT_DEPTH_8_BIT_KHR,
    };
    VkVideoDecodeH264CapabilitiesKHR h264_caps = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_CAPABILITIES_KHR,
    };
    VkVideoDecodeCapabilitiesKHR dec_caps = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_CAPABILITIES_KHR,
        .pNext = &h264_caps,
    };
    VkVideoCapabilitiesKHR caps = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_CAPABILITIES_KHR,
        .pNext = &dec_caps,
    };
    VK_CHECK(fn_get_caps(pd, &prof, &caps));
    printf("  H.264 Decode Caps: min=%ux%u max=%ux%u maxDpb=%u maxLevel=%d\n",
           caps.minCodedExtent.width, caps.minCodedExtent.height,
           caps.maxCodedExtent.width, caps.maxCodedExtent.height,
           caps.maxDpbSlots, h264_caps.maxLevelIdc);

    if (!(dec_caps.flags & VK_VIDEO_DECODE_CAPABILITY_DPB_AND_OUTPUT_COINCIDE_BIT_KHR))
        return -1;
    VkVideoSessionCreateInfoKHR vsci = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_CREATE_INFO_KHR,
        .queueFamilyIndex = vdec_qf,
        .pVideoProfile = &prof,
        .pictureFormat = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
        .maxCodedExtent = { IDR_EDGE, IDR_EDGE },
        .referencePictureFormat = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM,
        .maxDpbSlots = 2,
        .maxActiveReferencePictures = 1,
        .pStdHeaderVersion = &caps.stdHeaderVersion,
    };
    VkVideoSessionKHR vs = VK_NULL_HANDLE;
    VK_CHECK(fn_create_vs(dev, &vsci, NULL, &vs));

    uint32_t mrc = 0;
    VK_CHECK(fn_get_vsmr(dev, vs, &mrc, NULL));
    VkVideoSessionMemoryRequirementsKHR *mrs =
        (VkVideoSessionMemoryRequirementsKHR *)calloc(mrc ? mrc : 1, sizeof(*mrs));
    if (!mrs) return -1;
    for (uint32_t i = 0; i < mrc; i++)
        mrs[i].sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_MEMORY_REQUIREMENTS_KHR;
    if (mrc > 0) VK_CHECK(fn_get_vsmr(dev, vs, &mrc, mrs));

    VkDeviceMemory *vmems = (VkDeviceMemory *)calloc(mrc ? mrc : 1, sizeof(*vmems));
    VkBindVideoSessionMemoryInfoKHR *binds =
        (VkBindVideoSessionMemoryInfoKHR *)calloc(mrc ? mrc : 1, sizeof(*binds));
    if (!vmems || !binds) return -1;
    for (uint32_t i = 0; i < mrc; i++) {
        int mt = find_mem_type(mp, mrs[i].memoryRequirements.memoryTypeBits,
                               VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
        if (mt < 0) return -1;
        VkMemoryAllocateInfo mai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = mrs[i].memoryRequirements.size,
            .memoryTypeIndex = (uint32_t)mt,
        };
        VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &vmems[i]));
        binds[i].sType = VK_STRUCTURE_TYPE_BIND_VIDEO_SESSION_MEMORY_INFO_KHR;
        binds[i].memoryBindIndex = mrs[i].memoryBindIndex;
        binds[i].memory = vmems[i];
        binds[i].memoryOffset = 0;
        binds[i].memorySize = mrs[i].memoryRequirements.size;
    }
    if (mrc > 0) VK_CHECK(fn_bind_vsm(dev, vs, mrc, binds));

    PFN_vkCreateVideoSessionParametersKHR create_params =
        (PFN_vkCreateVideoSessionParametersKHR)vkGetDeviceProcAddr(dev, "vkCreateVideoSessionParametersKHR");
    PFN_vkDestroyVideoSessionParametersKHR destroy_params =
        (PFN_vkDestroyVideoSessionParametersKHR)vkGetDeviceProcAddr(dev, "vkDestroyVideoSessionParametersKHR");
    PFN_vkCmdDecodeVideoKHR decode =
        (PFN_vkCmdDecodeVideoKHR)vkGetDeviceProcAddr(dev, "vkCmdDecodeVideoKHR");
    if (!create_params || !destroy_params || !decode) return -1;
    StdVideoH264SequenceParameterSet sps = {
        .flags = {.constraint_set1_flag = 1, .frame_mbs_only_flag = 1, .direct_8x8_inference_flag = 1},
        .profile_idc = STD_VIDEO_H264_PROFILE_IDC_MAIN, .level_idc = STD_VIDEO_H264_LEVEL_IDC_1_1,
        .chroma_format_idc = STD_VIDEO_H264_CHROMA_FORMAT_IDC_420, .pic_order_cnt_type = STD_VIDEO_H264_POC_TYPE_2,
        .max_num_ref_frames = 1, .pic_width_in_mbs_minus1 = 15, .pic_height_in_map_units_minus1 = 15,
    };
    StdVideoH264PictureParameterSet pps = {
        .flags = {.entropy_coding_mode_flag = 1, .deblocking_filter_control_present_flag = 1},
        .pic_init_qp_minus26 = -4, .chroma_qp_index_offset = -2, .second_chroma_qp_index_offset = -2,
    };
    VkVideoDecodeH264SessionParametersAddInfoKHR add = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_ADD_INFO_KHR,
        .stdSPSCount = 1, .pStdSPSs = &sps, .stdPPSCount = 1, .pStdPPSs = &pps,
    };
    VkVideoDecodeH264SessionParametersCreateInfoKHR h264 = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_SESSION_PARAMETERS_CREATE_INFO_KHR,
        .maxStdSPSCount = 1, .maxStdPPSCount = 1, .pParametersAddInfo = &add,
    };
    VkVideoSessionParametersCreateInfoKHR params_ci = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_SESSION_PARAMETERS_CREATE_INFO_KHR,
        .pNext = &h264, .videoSession = vs,
    };
    VkVideoSessionParametersKHR params;
    VK_CHECK(create_params(dev, &params_ci, NULL, &params));

    VkVideoProfileListInfoKHR profiles = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_PROFILE_LIST_INFO_KHR, .profileCount = 1, .pProfiles = &prof,
    };
    VkDeviceSize align = caps.minBitstreamBufferSizeAlignment;
    if (!align) return -1;
    VkDeviceSize size = sizeof(idr_slice) > sizeof(p_slice) ? sizeof(idr_slice) : sizeof(p_slice);
    VkDeviceSize range = (size + align - 1) / align * align;
    VkDeviceSize offset_align = caps.minBitstreamBufferOffsetAlignment;
    if (!offset_align) return -1;
    VkDeviceSize p_offset = (range + offset_align - 1) / offset_align * offset_align;
    VkBuffer src, dst;
    VkDeviceMemory src_mem, dst_mem;
    uint8_t *in, *out;
    if (video_buffer(dev, mp, p_offset + range, VK_BUFFER_USAGE_VIDEO_DECODE_SRC_BIT_KHR,
                     &profiles, &src, &src_mem, &in) != 0 ||
        video_buffer(dev, mp, 2 * IDR_BYTES, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                     NULL, &dst, &dst_mem, &out) != 0) return -1;
    memset(in, 0, p_offset + range);
    memcpy(in, idr_slice, sizeof(idr_slice));
    memcpy(in + p_offset, p_slice, sizeof(p_slice));
    memset(out, 0, 2 * IDR_BYTES);

    const uint32_t families[] = {vdec_qf, gfx_qf};
    VkImageCreateInfo image_ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .pNext = &profiles,
        .imageType = VK_IMAGE_TYPE_2D, .format = vsci.pictureFormat,
        .extent = {IDR_EDGE, IDR_EDGE, 1}, .mipLevels = 1, .arrayLayers = 2,
        .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_VIDEO_DECODE_DPB_BIT_KHR | VK_IMAGE_USAGE_VIDEO_DECODE_DST_BIT_KHR |
                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = gfx_qf == vdec_qf ? VK_SHARING_MODE_EXCLUSIVE : VK_SHARING_MODE_CONCURRENT,
        .queueFamilyIndexCount = gfx_qf == vdec_qf ? 0 : 2, .pQueueFamilyIndices = families,
    };
    VkImage image;
    VkDeviceMemory image_mem;
    VK_CHECK(vkCreateImage(dev, &image_ci, NULL, &image));
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(dev, image, &req);
    int mt = find_mem_type(mp, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0);
    if (mt < 0) return -1;
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size,
        .memoryTypeIndex = (uint32_t)mt,
    };
    VK_CHECK(vkAllocateMemory(dev, &mai, NULL, &image_mem));
    VK_CHECK(vkBindImageMemory(dev, image, image_mem, 0));
    VkImageViewCreateInfo view_ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = image, .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY,
        .format = image_ci.format, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 2},
    };
    VkImageView view;
    VK_CHECK(vkCreateImageView(dev, &view_ci, NULL, &view));

    VkQueue vq = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, vdec_qf, 0, &vq);
    VkCommandPool vpool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo vpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = vdec_qf,
    };
    VK_CHECK(vkCreateCommandPool(dev, &vpci, NULL, &vpool));

    VkCommandBuffer vcb = VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo vcbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = vpool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VK_CHECK(vkAllocateCommandBuffers(dev, &vcbai, &vcb));
    VkCommandBufferBeginInfo vbi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    VK_CHECK(vkBeginCommandBuffer(vcb, &vbi));
    VkImageMemoryBarrier barrier = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .image = image,
        .subresourceRange = view_ci.subresourceRange,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_VIDEO_DECODE_DPB_KHR,
        .dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
    };
    vkCmdPipelineBarrier(vcb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 0, NULL, 0, NULL, 1, &barrier);
    VkVideoPictureResourceInfoKHR picture = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_PICTURE_RESOURCE_INFO_KHR,
        .codedExtent = vsci.maxCodedExtent, .imageViewBinding = view,
    };
    VkVideoReferenceSlotInfoKHR unbound = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR, .slotIndex = -1,
        .pPictureResource = &picture,
    };
    VkVideoBeginCodingInfoKHR bci = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_BEGIN_CODING_INFO_KHR,
        .videoSession = vs, .videoSessionParameters = params,
        .referenceSlotCount = 1, .pReferenceSlots = &unbound,
    };
    fn_begin_vc(vcb, &bci);
    VkVideoCodingControlInfoKHR cci = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_CODING_CONTROL_INFO_KHR,
        .flags = VK_VIDEO_CODING_CONTROL_RESET_BIT_KHR,
    };
    fn_ctrl_vc(vcb, &cci);
    StdVideoDecodeH264ReferenceInfo ref = {0};
    VkVideoDecodeH264DpbSlotInfoKHR slot = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_DPB_SLOT_INFO_KHR, .pStdReferenceInfo = &ref,
    };
    VkVideoReferenceSlotInfoKHR setup = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR, .pNext = &slot,
        .slotIndex = 0, .pPictureResource = &picture,
    };
    StdVideoDecodeH264PictureInfo info = {
        .flags = {.IdrPicFlag = 1, .is_reference = 1, .is_intra = 1},
    };
    uint32_t offset = 0;
    VkVideoDecodeH264PictureInfoKHR idr = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_H264_PICTURE_INFO_KHR, .pStdPictureInfo = &info,
        .sliceCount = 1, .pSliceOffsets = &offset,
    };
    VkVideoDecodeInfoKHR di = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_DECODE_INFO_KHR, .pNext = &idr,
        .srcBuffer = src, .srcBufferRange = range, .dstPictureResource = picture,
        .pSetupReferenceSlot = &setup,
    };
    decode(vcb, &di);
    VkVideoEndCodingInfoKHR eci = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_END_CODING_INFO_KHR,
    };
    fn_end_vc(vcb, &eci);

    /* Make the IDR in DPB slot 0 visible before using it to predict layer 1.
     * The picture-order-count type is 2, so frame_num 1 has POC 2. */
    VkMemoryBarrier reference = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT, .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT,
    };
    vkCmdPipelineBarrier(vcb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 1, &reference, 0, NULL, 0, NULL);
    VkVideoPictureResourceInfoKHR p_frame = picture;
    p_frame.baseArrayLayer = 1;
    VkVideoReferenceSlotInfoKHR slots[2] = {setup, unbound};
    slots[1].pPictureResource = &p_frame;
    bci.pReferenceSlots = slots;
    bci.referenceSlotCount = 2;
    fn_begin_vc(vcb, &bci);
    StdVideoDecodeH264ReferenceInfo p_ref = {.FrameNum = 1, .PicOrderCnt = {2, 2}};
    VkVideoDecodeH264DpbSlotInfoKHR p_slot = slot;
    p_slot.pStdReferenceInfo = &p_ref;
    VkVideoReferenceSlotInfoKHR p_setup = {
        .sType = VK_STRUCTURE_TYPE_VIDEO_REFERENCE_SLOT_INFO_KHR, .pNext = &p_slot,
        .slotIndex = 1, .pPictureResource = &p_frame,
    };
    StdVideoDecodeH264PictureInfo p_info = {
        .flags = {.is_reference = 1}, .frame_num = 1, .PicOrderCnt = {2, 2},
    };
    VkVideoDecodeH264PictureInfoKHR predictive = idr;
    predictive.pStdPictureInfo = &p_info;
    VkVideoDecodeInfoKHR p_decode = di;
    p_decode.pNext = &predictive;
    p_decode.srcBufferOffset = p_offset;
    p_decode.dstPictureResource = p_frame;
    p_decode.pSetupReferenceSlot = &p_setup;
    p_decode.referenceSlotCount = 1;
    p_decode.pReferenceSlots = &setup;
    decode(vcb, &p_decode);
    fn_end_vc(vcb, &eci);
    VK_CHECK(vkEndCommandBuffer(vcb));

    // Use the graphics queue for the plane copies. A decode-only queue may
    // lack transfer support. Concurrent image sharing avoids ownership races.
    VkCommandBuffer copy;
    vcbai.commandPool = gfx_pool;
    VK_CHECK(vkAllocateCommandBuffers(dev, &vcbai, &copy));
    VK_CHECK(vkBeginCommandBuffer(copy, &vbi));
    barrier.oldLayout = barrier.newLayout;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(copy, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 0, NULL, 0, NULL, 1, &barrier);
    VkBufferImageCopy planes[2] = {
        {.imageSubresource = {VK_IMAGE_ASPECT_PLANE_0_BIT, 0, 0, 1},
         .imageExtent = {IDR_EDGE, IDR_EDGE, 1}},
        {.bufferOffset = IDR_LUMA, .imageSubresource = {VK_IMAGE_ASPECT_PLANE_1_BIT, 0, 0, 1},
         .imageExtent = {IDR_EDGE/2, IDR_EDGE/2, 1}},
    };
    vkCmdCopyImageToBuffer(copy, image, barrier.newLayout, dst, 2, planes);
    for (int plane = 0; plane < 2; plane++) {
        planes[plane].imageSubresource.baseArrayLayer = 1;
        planes[plane].bufferOffset += IDR_BYTES;
    }
    vkCmdCopyImageToBuffer(copy, image, barrier.newLayout, dst, 2, planes);
    VkMemoryBarrier host = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
    };
    vkCmdPipelineBarrier(copy, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &host, 0, NULL, 0, NULL);
    VK_CHECK(vkEndCommandBuffer(copy));
    VkSemaphoreCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore decoded;
    VK_CHECK(vkCreateSemaphore(dev, &sci, NULL, &decoded));
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &vcb,
        .signalSemaphoreCount = 1, .pSignalSemaphores = &decoded,
    };
    VkPipelineStageFlags stages = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo ci = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &copy,
        .waitSemaphoreCount = 1, .pWaitSemaphores = &decoded, .pWaitDstStageMask = &stages,
    };
    double t0 = now_ms();
    VK_CHECK(vkQueueSubmit(vq, 1, &si, VK_NULL_HANDLE));
    VK_CHECK(vkQueueSubmit(gfx_queue, 1, &ci, VK_NULL_HANDLE));
    VK_CHECK(vkQueueWaitIdle(gfx_queue));
    VK_CHECK(vkQueueWaitIdle(vq));
    double v_ms = now_ms() - t0;
    uint32_t idr_errors = h264_bad_bytes(out, 0);
    uint32_t p_errors = h264_bad_bytes(out + IDR_BYTES, 1);
    uint32_t errors = idr_errors + p_errors;
    printf("  H.264 Main IDR + P decode + NV12 readback PASS=%s | qf=%u | bad bytes IDR=%u P=%u | %.2f ms\n",
           errors ? "NO" : "YES", vdec_qf, idr_errors, p_errors, v_ms);
    vkDestroySemaphore(dev, decoded, NULL);
    vkFreeCommandBuffers(dev, gfx_pool, 1, &copy);
    vkUnmapMemory(dev, src_mem);
    vkUnmapMemory(dev, dst_mem);
    vkDestroyBuffer(dev, src, NULL);
    vkDestroyBuffer(dev, dst, NULL);
    vkFreeMemory(dev, src_mem, NULL);
    vkFreeMemory(dev, dst_mem, NULL);
    vkDestroyImageView(dev, view, NULL);
    vkDestroyImage(dev, image, NULL);
    vkFreeMemory(dev, image_mem, NULL);
    destroy_params(dev, params, NULL);
    vkDestroyCommandPool(dev, vpool, NULL);
    fn_destroy_vs(dev, vs, NULL);
    for (uint32_t i = 0; i < mrc; i++) vkFreeMemory(dev, vmems[i], NULL);
    free(vmems);
    free(binds);
    free(mrs);
    return errors ? -1 : 0;
}

/* =========================================================================
 * Helper: send/recv FD over AF_UNIX SCM_RIGHTS
 * ========================================================================= */
static int send_fd(int sock, int fd, uint64_t tag) {
    struct iovec iov = { .iov_base = &tag, .iov_len = sizeof(tag) };
    union { char buf[CMSG_SPACE(sizeof(int))]; struct cmsghdr align; } u;
    memset(&u, 0, sizeof(u));
    struct msghdr msg = {
        .msg_iov = &iov, .msg_iovlen = 1,
        .msg_control = u.buf, .msg_controllen = sizeof(u.buf),
    };
    struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
    cm->cmsg_level = SOL_SOCKET;
    cm->cmsg_type = SCM_RIGHTS;
    cm->cmsg_len = CMSG_LEN(sizeof(int));
    memcpy(CMSG_DATA(cm), &fd, sizeof(int));
    return (sendmsg(sock, &msg, 0) == (ssize_t)sizeof(tag)) ? 0 : -1;
}

static int recv_fd(int sock, int *out_fd, uint64_t *out_tag) {
    uint64_t tag = 0;
    struct iovec iov = { .iov_base = &tag, .iov_len = sizeof(tag) };
    union { char buf[CMSG_SPACE(sizeof(int))]; struct cmsghdr align; } u;
    memset(&u, 0, sizeof(u));
    struct msghdr msg = {
        .msg_iov = &iov, .msg_iovlen = 1,
        .msg_control = u.buf, .msg_controllen = sizeof(u.buf),
    };
    if (recvmsg(sock, &msg, 0) != (ssize_t)sizeof(tag)) return -1;
    struct cmsghdr *cm = CMSG_FIRSTHDR(&msg);
    if (!cm || msg.msg_flags & (MSG_TRUNC | MSG_CTRUNC) ||
        cm->cmsg_level != SOL_SOCKET || cm->cmsg_type != SCM_RIGHTS ||
        cm->cmsg_len != CMSG_LEN(sizeof(int))) return -1;
    memcpy(out_fd, CMSG_DATA(cm), sizeof(int));
    *out_tag = tag;
    return 0;
}

/* =========================================================================
 * TEST 4: Multi-Process GPU Sharing + Cross-Process VK_KHR_external_memory_fd
 *         + SIGKILL Crash Isolation (requires nvgpu-brokerd running!)
 * ========================================================================= */
static int test_multiprocess_broker(const char *shader_dir) {
    printf("\n=========================================================================\n");
    printf(" MULTI-PROCESS GPU SHARING + VK_KHR_external_memory_fd + SIGKILL ISOLATION\n");
    printf("=========================================================================\n");

    int sp[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sp) != 0) { perror("socketpair"); return -1; }

    pid_t child = fork();
    if (child < 0) { perror("fork"); return -1; }

    if (child == 0) {
        /* ---------- CHILD PROCESS: Separate OS process sharing RTX 5070 ---------- */
        close(sp[0]);
        double t0 = now_ms();
        VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_4 };
        VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
        VkInstance inst = VK_NULL_HANDLE;
        if (vkCreateInstance(&ici, NULL, &inst) != VK_SUCCESS) _exit(10);

        VkPhysicalDevice pd = VK_NULL_HANDLE;
        VkPhysicalDeviceMemoryProperties mp;
        uint32_t gfx_qf = 0, vdec_qf = 0;
        if (pick_rtx5070(inst, &pd, &mp, &gfx_qf, &vdec_qf) != 0) _exit(11);

        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = gfx_qf, .queueCount = 1, .pQueuePriorities = &prio,
        };
        const char *exts[] = { "VK_KHR_external_memory", "VK_KHR_external_memory_fd" };
        VkDeviceCreateInfo dci = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
            .enabledExtensionCount = 2, .ppEnabledExtensionNames = exts,
        };
        VkDevice dev = VK_NULL_HANDLE;
        if (vkCreateDevice(pd, &dci, NULL, &dev) != VK_SUCCESS) _exit(12);
        double child_boot_ms = now_ms() - t0;

        VkQueue q = VK_NULL_HANDLE;
        vkGetDeviceQueue(dev, gfx_qf, 0, &q);
        VkCommandPool pool = VK_NULL_HANDLE;
        VkCommandPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = gfx_qf };
        if (vkCreateCommandPool(dev, &pci, NULL, &pool) != VK_SUCCESS) _exit(13);

        /* Receive VRAM FD and GART FD from parent */
        int vram_fd = -1, gart_fd = -1;
        uint64_t vram_sz = 0, gart_sz = 0;
        if (recv_fd(sp[1], &vram_fd, &vram_sz) != 0) _exit(14);
        if (recv_fd(sp[1], &gart_fd, &gart_sz) != 0) _exit(15);

        /* Import shared GART buffer and verify CPU-visible magic pattern */
        VkExternalMemoryBufferCreateInfo embci = {
            .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
        };
        VkBufferCreateInfo gbci = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = &embci,
            .size = gart_sz,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        };
        VkBuffer gbuf = VK_NULL_HANDLE;
        if (vkCreateBuffer(dev, &gbci, NULL, &gbuf) != VK_SUCCESS) _exit(16);
        VkMemoryRequirements gmr;
        vkGetBufferMemoryRequirements(dev, gbuf, &gmr);
        int gmt = find_mem_type(&mp, gmr.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        VkImportMemoryFdInfoKHR gimp = {
            .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
            .fd = gart_fd,
        };
        VkMemoryAllocateInfo gmai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &gimp,
            .allocationSize = gmr.size,
            .memoryTypeIndex = (uint32_t)gmt,
        };
        VkDeviceMemory gmem = VK_NULL_HANDLE;
        if (vkAllocateMemory(dev, &gmai, NULL, &gmem) != VK_SUCCESS) _exit(17);
        if (vkBindBufferMemory(dev, gbuf, gmem, 0) != VK_SUCCESS) _exit(18);

        float *gptr = NULL;
        if (vkMapMemory(dev, gmem, 0, gart_sz, 0, (void **)&gptr) != VK_SUCCESS) _exit(19);
        uint32_t N = (uint32_t)(gart_sz / sizeof(float));
        uint32_t gart_err = 0;
        for (uint32_t i = 0; i < N; i++) {
            if (!isfinite(gptr[i]) || fabsf(gptr[i] - ((float)(i % 64) * 0.25f + 1.0f)) > 1e-4f) gart_err++;
        }

        /* Import shared DEVICE_LOCAL VRAM buffer and run child's own GPU compute shader:
         * C_gart[i] = VRAM_imported[i] * GART_imported[i] + i * 0.125 */
        VkBufferCreateInfo vbci = gbci;
        vbci.size = vram_sz;
        VkBuffer vbuf = VK_NULL_HANDLE;
        if (vkCreateBuffer(dev, &vbci, NULL, &vbuf) != VK_SUCCESS) _exit(20);
        VkMemoryRequirements vmr;
        vkGetBufferMemoryRequirements(dev, vbuf, &vmr);
        int vmt = find_mem_type(&mp, vmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        VkImportMemoryFdInfoKHR vimp = {
            .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
            .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
            .fd = vram_fd,
        };
        VkMemoryAllocateInfo vmai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &vimp,
            .allocationSize = vmr.size,
            .memoryTypeIndex = (uint32_t)vmt,
        };
        VkDeviceMemory vmem = VK_NULL_HANDLE;
        if (vkAllocateMemory(dev, &vmai, NULL, &vmem) != VK_SUCCESS) _exit(21);
        if (vkBindBufferMemory(dev, vbuf, vmem, 0) != VK_SUCCESS) _exit(22);

        /* Run GPU compute shader in child reading imported VRAM + imported GART -> writing imported GART */
        if (run_fma_compute(dev, q, pool, shader_dir, vbuf, gbuf, gbuf, N) != 0) _exit(23);

        printf("  [child pid=%d] Broker startup=%.2f ms | imported GART check err=%u | child GPU FMA on imported VRAM DONE!\n",
               (int)getpid(), child_boot_ms, gart_err);
        fflush(stdout);

        uint32_t status = gart_err;
        (void)write(sp[1], &status, sizeof(status));

        vkUnmapMemory(dev, gmem);
        vkDestroyBuffer(dev, vbuf, NULL);
        vkFreeMemory(dev, vmem, NULL);
        vkDestroyBuffer(dev, gbuf, NULL);
        vkFreeMemory(dev, gmem, NULL);
        vkDestroyCommandPool(dev, pool, NULL);
        vkDestroyDevice(dev, NULL);
        vkDestroyInstance(inst, NULL);
        close(sp[1]);
        _exit(gart_err == 0 ? 0 : 24);
    }

    /* ---------- PARENT PROCESS ---------- */
    close(sp[1]);
    double pt0 = now_ms();
    VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_4 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp;
    uint32_t gfx_qf = 0, vdec_qf = 0;
    if (pick_rtx5070(inst, &pd, &mp, &gfx_qf, &vdec_qf) != 0) return -1;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = gfx_qf, .queueCount = 1, .pQueuePriorities = &prio,
    };
    const char *exts[] = { "VK_KHR_external_memory", "VK_KHR_external_memory_fd" };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 2, .ppEnabledExtensionNames = exts,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
    double parent_boot_ms = now_ms() - pt0;

    PFN_vkGetMemoryFdKHR fn_get_fd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(dev, "vkGetMemoryFdKHR");
    if (!fn_get_fd) { fprintf(stderr, "Missing vkGetMemoryFdKHR!\n"); return -1; }

    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, gfx_qf, 0, &q);
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci = { .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = gfx_qf };
    VK_CHECK(vkCreateCommandPool(dev, &pci, NULL, &pool));

    const uint32_t N = 16384;
    const VkDeviceSize sz = (VkDeviceSize)N * sizeof(float);

    VkExternalMemoryBufferCreateInfo embci = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkExportMemoryAllocateInfo emai = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &embci,
        .size = sz,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };

    /* 1. Exportable GART buffer */
    VkBuffer gbuf = VK_NULL_HANDLE;
    VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &gbuf));
    VkMemoryRequirements gmr;
    vkGetBufferMemoryRequirements(dev, gbuf, &gmr);
    int gmt = find_mem_type(&mp, gmr.memoryTypeBits,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkMemoryAllocateInfo gmai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &emai,
        .allocationSize = gmr.size,
        .memoryTypeIndex = (uint32_t)gmt,
    };
    VkDeviceMemory gmem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(dev, &gmai, NULL, &gmem));
    VK_CHECK(vkBindBufferMemory(dev, gbuf, gmem, 0));

    float *gptr = NULL;
    VK_CHECK(vkMapMemory(dev, gmem, 0, sz, 0, (void **)&gptr));
    for (uint32_t i = 0; i < N; i++) gptr[i] = (float)(i % 64) * 0.25f + 1.0f;

    /* 2. Exportable DEVICE_LOCAL VRAM buffer filled by parent's GPU compute:
     * VRAM[i] = GART[i] * GART[i] + i * 0.125 */
    VkBuffer vbuf = VK_NULL_HANDLE;
    VK_CHECK(vkCreateBuffer(dev, &bci, NULL, &vbuf));
    VkMemoryRequirements vmr;
    vkGetBufferMemoryRequirements(dev, vbuf, &vmr);
    int vmt = find_mem_type(&mp, vmr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    VkMemoryAllocateInfo vmai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &emai,
        .allocationSize = vmr.size,
        .memoryTypeIndex = (uint32_t)vmt,
    };
    VkDeviceMemory vmem = VK_NULL_HANDLE;
    VK_CHECK(vkAllocateMemory(dev, &vmai, NULL, &vmem));
    VK_CHECK(vkBindBufferMemory(dev, vbuf, vmem, 0));

    if (run_fma_compute(dev, q, pool, shader_dir, gbuf, gbuf, vbuf, N) != 0) return -1;

    /* Export both FDs and send to child */
    int vram_fd = -1, gart_fd = -1;
    VkMemoryGetFdInfoKHR vfi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = vmem, .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkMemoryGetFdInfoKHR gfi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = gmem, .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VK_CHECK(fn_get_fd(dev, &vfi, &vram_fd));
    VK_CHECK(fn_get_fd(dev, &gfi, &gart_fd));

    /* The exported handle must retain the allocation even when the
     * exporter frees it before the receiver can import. */
    vkDestroyBuffer(dev, vbuf, NULL);
    vkFreeMemory(dev, vmem, NULL);
    vbuf = VK_NULL_HANDLE;
    vmem = VK_NULL_HANDLE;
    VkDeviceMemory pressure;
    VK_CHECK(vkAllocateMemory(dev, &vmai, NULL, &pressure));
    if (send_fd(sp[0], vram_fd, sz) != 0) return -1;
    if (send_fd(sp[0], gart_fd, sz) != 0) return -1;
    close(vram_fd);
    close(gart_fd);

    uint32_t child_err = 999;
    if (read(sp[0], &child_err, sizeof(child_err)) != (ssize_t)sizeof(child_err)) return -1;
    int cst = 0;
    if (waitpid(child, &cst, 0) != child) return -1;
    close(sp[0]);

    /* Parent verifies child's GPU write into shared GART:
     * parent computed VRAM[i] = orig * orig + i * 0.125
     * child computed  GART[i] = VRAM[i] * orig + i * 0.125 */
    uint32_t parent_err = 0;
    for (uint32_t i = 0; i < N; i++) {
        float orig = (float)(i % 64) * 0.25f + 1.0f;
        float vram_val = orig * orig + (float)i * 0.125f;
        float expected = vram_val * orig + (float)i * 0.125f;
        if (!isfinite(gptr[i]) || fabsf(gptr[i] - expected) > 0.5f) parent_err++;
    }
    printf("  [parent pid=%d] Broker startup=%.2f ms | Cross-Process VRAM+GART FD PASS=%s (child_err=%u parent_err=%u)\n",
           (int)getpid(), parent_boot_ms,
           (child_err == 0 && parent_err == 0 && WIFEXITED(cst) && WEXITSTATUS(cst) == 0) ? "YES" : "NO",
           child_err, parent_err);

    /* ---------- SIGKILL CLIENT CRASH ISOLATION TEST (real separate exec'd OS process!) ---------- */
    int pfd[2];
    if (pipe(pfd) != 0) return -1;
    pid_t victim = fork();
    if (victim < 0) { perror("fork"); close(pfd[0]); close(pfd[1]); return -1; }
    if (victim == 0) {
        close(pfd[0]);
        char fd_str[32];
        snprintf(fd_str, sizeof(fd_str), "%d", pfd[1]);
        execl(g_self_exe, g_self_exe, shader_dir, "--victim", fd_str, (char *)NULL);
        _exit(39);
    }
    close(pfd[1]);
    char ready = 0;
    if (read(pfd[0], &ready, 1) != 1 || ready != 'R') {
        fprintf(stderr, "  FAIL: Victim client failed to initialize!\n");
        kill(victim, SIGKILL);
        waitpid(victim, NULL, 0);
        return -1;
    }
    close(pfd[0]);
    if (kill(victim, SIGKILL) != 0) return -1;
    int vst = 0;
    if (waitpid(victim, &vst, 0) != victim || !WIFSIGNALED(vst) || WTERMSIG(vst) != SIGKILL)
        return -1;
    usleep(100000); /* give broker 100 ms to reclaim dead client */

    /* Verify parent can still submit live GPU work cleanly after victim's SIGKILL! */
    for (uint32_t i = 0; i < N; i++) gptr[i] = (float)(i % 64) * 0.25f + 1.0f;
    int post_rc = run_fma_compute(dev, q, pool, shader_dir, gbuf, gbuf, gbuf, N);
    uint32_t post_err = 0;
    for (uint32_t i = 0; i < N; i++) {
        float a = (float)(i % 64) * 0.25f + 1.0f;
        float exp = a * a + (float)i * 0.125f;
        if (!isfinite(gptr[i]) || fabsf(gptr[i] - exp) > 0.1f) post_err++;
    }
    printf("  [SIGKILL isolation] Killed client pid=%d (sig=%d) -> post-crash parent compute PASS=%s (err=%u, gptr[0..3]=%.2f,%.2f,%.2f,%.2f)\n",
           (int)victim, WIFSIGNALED(vst) ? WTERMSIG(vst) : -1,
           (post_rc == 0 && post_err == 0) ? "YES" : "NO", post_err,
           gptr[0], gptr[1], gptr[2], gptr[3]);

    vkUnmapMemory(dev, gmem);
    vkFreeMemory(dev, pressure, NULL);
    vkDestroyBuffer(dev, gbuf, NULL);
    vkFreeMemory(dev, gmem, NULL);
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);

    return (WIFEXITED(cst) && WEXITSTATUS(cst) == 0 && child_err == 0 && parent_err == 0 && post_rc == 0 && post_err == 0) ? 0 : -1;
}

int main(int argc, char **argv) {
    g_self_exe = argv[0];
    const char *shader_dir = (argc > 1) ? argv[1] : ".";
    if (argc > 3 && strcmp(argv[2], "--victim") == 0) {
        int wfd = atoi(argv[3]);
        VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_4 };
        VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
        VkInstance vi = VK_NULL_HANDLE;
        if (vkCreateInstance(&ici, NULL, &vi) != VK_SUCCESS) _exit(30);
        VkPhysicalDevice vpd = VK_NULL_HANDLE;
        VkPhysicalDeviceMemoryProperties vmp;
        uint32_t vgfx = 0, vvdec = 0;
        if (pick_rtx5070(vi, &vpd, &vmp, &vgfx, &vvdec) != 0) _exit(31);
        float prio = 1.0f;
        VkDeviceQueueCreateInfo qci = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = vgfx, .queueCount = 1, .pQueuePriorities = &prio,
        };
        VkDevice vdev = VK_NULL_HANDLE;
        VkDeviceCreateInfo vdci = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .queueCreateInfoCount = 1, .pQueueCreateInfos = &qci,
        };
        if (vkCreateDevice(vpd, &vdci, NULL, &vdev) != VK_SUCCESS) _exit(32);
        VkMemoryAllocateInfo vm1 = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = 16u * 1024u * 1024u,
            .memoryTypeIndex = 0,
        };
        VkDeviceMemory dm1 = VK_NULL_HANDLE;
        if (vkAllocateMemory(vdev, &vm1, NULL, &dm1) != VK_SUCCESS) _exit(33);
        char ok = 'R';
        if (write(wfd, &ok, 1) != 1) _exit(34);
        alarm(30); /* Also leave if the parent disappears. */
        for (;;) pause();
    }
    bool multiprocess = (argc > 2 && strcmp(argv[2], "--multiprocess") == 0);

    if (argc > 3 || (argc == 3 && !multiprocess)) return 2;
    if (multiprocess) {
        if (getenv("NVGPU_NO_BROKER") || !getenv("NVGPU_BROKER_SOCK") || !*getenv("NVGPU_BROKER_SOCK")) {
            fprintf(stderr, "--multiprocess requires an explicit NVGPU_BROKER_SOCK\n");
            return 2;
        }
        return test_multiprocess_broker(shader_dir) == 0 ? 0 : 1;
    }

    printf("=========================================================================\n");
    printf(" RTX 5070 Remaining Driver Gaps Live Verification (host-visible VRAM + tiled clear + H264)\n");
    printf("=========================================================================\n");

    VkApplicationInfo ai = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .apiVersion = VK_API_VERSION_1_4 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &ai };
    VkInstance inst = VK_NULL_HANDLE;
    VK_CHECK(vkCreateInstance(&ici, NULL, &inst));

    VkPhysicalDevice pd = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties mp;
    uint32_t gfx_qf = 0, vdec_qf = 0;
    if (pick_rtx5070(inst, &pd, &mp, &gfx_qf, &vdec_qf) != 0) return 1;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qcis[2];
    memset(qcis, 0, sizeof(qcis));
    qcis[0].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qcis[0].queueFamilyIndex = gfx_qf;
    qcis[0].queueCount = 1;
    qcis[0].pQueuePriorities = &prio;
    uint32_t qci_cnt = 1;
    if (vdec_qf != UINT32_MAX && vdec_qf != gfx_qf) {
        qcis[1].sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        qcis[1].queueFamilyIndex = vdec_qf;
        qcis[1].queueCount = 1;
        qcis[1].pQueuePriorities = &prio;
        qci_cnt = 2;
    }

    const char *exts[] = {
        "VK_KHR_external_memory",
        "VK_KHR_external_memory_fd",
        "VK_KHR_video_queue",
        "VK_KHR_video_decode_queue",
        "VK_KHR_video_decode_h264",
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = qci_cnt,
        .pQueueCreateInfos = qcis,
        .enabledExtensionCount = (vdec_qf != UINT32_MAX) ? 5 : 2,
        .ppEnabledExtensionNames = exts,
    };
    VkDevice dev = VK_NULL_HANDLE;
    VK_CHECK(vkCreateDevice(pd, &dci, NULL, &dev));

    VkQueue q = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, gfx_qf, 0, &q);
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = gfx_qf,
    };
    VK_CHECK(vkCreateCommandPool(dev, &pci, NULL, &pool));

    int fails = 0;
    if (test_bar1_vram(dev, q, pool, &mp, shader_dir) != 0) fails++;
    if (test_tiled_clear(dev, q, pool, &mp) != 0) fails++;
    if (test_vulkan_video_nvdec(inst, pd, dev, gfx_qf, q, pool, vdec_qf, &mp) != 0) fails++;

    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(inst, NULL);

    printf("\nRESULT: %s (fails=%d)\n", fails == 0 ? "ALL 3 DIRECT TESTS PASSED!" : "FAILED", fails);
    return fails == 0 ? 0 : 1;
}
