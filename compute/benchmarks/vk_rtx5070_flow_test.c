/* Deterministic NVK optical flow readback. Run only inside the broker harness.
 * FAST searches +/-2 then +/-1. A six-pixel translation is unreachable
 * without the hint. Each row has an x ramp and a four-row phase so the
 * unhinted optimum is uniquely (+3,0) with mean absolute error 3. */
#include "vk_rtx5070_test.h"
#include <string.h>

#define CHECK(x) do { VkResult rc = (x); if (rc != VK_SUCCESS) { \
    fprintf(stderr, "%s failed (%d) at %d\n", #x, rc, __LINE__); goto done; \
} } while (0)
#define REQUIRE(x) do { if (!(x)) { fprintf(stderr, "Failed: %s\n", #x); goto done; } } while (0)
#define LOAD(name) PFN_vk##name name = (PFN_vk##name)vkGetDeviceProcAddr(dev, "vk" #name)

enum { W = 64, GRID = W / 4, SLOT = W * W, SHIFT = 6 };
enum { INPUT, REFERENCE, HINT, FLOW0, COST0, FLOW1, COST1, COUNT };
struct image {
    VkImage image;
    VkImageView view;
    VkDeviceMemory memory;
    VkBufferImageCopy copy;
};

static VkResult allocate(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                         VkMemoryRequirements req, VkMemoryPropertyFlags flags,
                         VkDeviceMemory *out) {
    for (unsigned i = 0; i < mp->memoryTypeCount; i++) {
        if (!(req.memoryTypeBits & (1u << i)) ||
            (mp->memoryTypes[i].propertyFlags & flags) != flags) continue;
        VkMemoryAllocateInfo ai = {
            .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req.size, .memoryTypeIndex = i,
        };
        return vkAllocateMemory(dev, &ai, NULL, out);
    }
    return VK_ERROR_FEATURE_NOT_PRESENT;
}

int main(void) {
    int status = 1;
    VkInstance inst = VK_NULL_HANDLE;
    VkDevice dev = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkOpticalFlowSessionNV session[2] = {0};
    struct image im[COUNT] = {0};
    void *mapped = NULL;
    PFN_vkDestroyOpticalFlowSessionNV destroy = NULL;
    VkApplicationInfo app = { .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
                              .apiVersion = VK_API_VERSION_1_4 };
    VkInstanceCreateInfo ici = { .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
                                 .pApplicationInfo = &app };
    CHECK(vkCreateInstance(&ici, NULL, &inst));
    VkPhysicalDevice pd = rtx_select(inst);
    uint32_t family = rtx_family(pd, VK_QUEUE_OPTICAL_FLOW_BIT_NV | VK_QUEUE_COMPUTE_BIT);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    float priority = 1;
    VkDeviceQueueCreateInfo qi = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = family, .queueCount = 1, .pQueuePriorities = &priority,
    };
    VkPhysicalDeviceOpticalFlowFeaturesNV features = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV,
        .opticalFlow = VK_TRUE,
    };
    const char *ext = VK_NV_OPTICAL_FLOW_EXTENSION_NAME;
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &features,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi,
        .enabledExtensionCount = 1, .ppEnabledExtensionNames = &ext,
    };
    CHECK(vkCreateDevice(pd, &dci, NULL, &dev));
    LOAD(CreateOpticalFlowSessionNV);
    LOAD(BindOpticalFlowSessionImageNV);
    LOAD(CmdOpticalFlowExecuteNV);
    destroy = (PFN_vkDestroyOpticalFlowSessionNV)vkGetDeviceProcAddr(dev, "vkDestroyOpticalFlowSessionNV");
    REQUIRE(CreateOpticalFlowSessionNV && BindOpticalFlowSessionImageNV && CmdOpticalFlowExecuteNV && destroy);
    VkQueue queue;
    vkGetDeviceQueue(dev, family, 0, &queue);
    VkOpticalFlowSessionCreateInfoNV ci = {
        .sType = VK_STRUCTURE_TYPE_OPTICAL_FLOW_SESSION_CREATE_INFO_NV,
        .width = W, .height = W, .imageFormat = VK_FORMAT_R8_UNORM,
        .flowVectorFormat = VK_FORMAT_R16G16_SINT, .costFormat = VK_FORMAT_R8_UINT,
        .outputGridSize = VK_OPTICAL_FLOW_GRID_SIZE_4X4_BIT_NV,
        .performanceLevel = VK_OPTICAL_FLOW_PERFORMANCE_LEVEL_FAST_NV,
        .flags = VK_OPTICAL_FLOW_SESSION_CREATE_ENABLE_COST_BIT_NV,
    };
    /* NVK defensive checks, deliberately outside the advertised bounds. */
    for (unsigned j = 0; j < 2; j++) {
        VkOpticalFlowSessionCreateInfoNV bad = ci;
        if (j) bad.height = 4097;
        else bad.width = 31;
        REQUIRE(CreateOpticalFlowSessionNV(dev, &bad, NULL, &session[0]) ==
                VK_ERROR_INITIALIZATION_FAILED && !session[0]);
    }
    CHECK(CreateOpticalFlowSessionNV(dev, &ci, NULL, &session[0]));
    ci.flags |= VK_OPTICAL_FLOW_SESSION_CREATE_ENABLE_HINT_BIT_NV;
    ci.hintGridSize = VK_OPTICAL_FLOW_GRID_SIZE_4X4_BIT_NV;
    CHECK(CreateOpticalFlowSessionNV(dev, &ci, NULL, &session[1]));

    VkBufferCreateInfo bi = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = COUNT * SLOT,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    CHECK(vkCreateBuffer(dev, &bi, NULL, &buf));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, buf, &req);
    CHECK(allocate(dev, &mp, req, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &memory));
    CHECK(vkBindBufferMemory(dev, buf, memory, 0));
    CHECK(vkMapMemory(dev, memory, 0, VK_WHOLE_SIZE, 0, &mapped));
    uint8_t *bytes = mapped;
    memset(bytes, 0xcd, bi.size);
    for (unsigned y = 0; y < W; y++) {
        for (unsigned x = 0; x < W; x++) {
            unsigned p = y * W + x;
            bytes[p] = (y % 4) * 64 + x;
            bytes[SLOT + p] = (y % 4) * 64 + (x + W - SHIFT) % W;
        }
    }
    int16_t *hints = (int16_t *)(bytes + HINT * SLOT);
    for (unsigned i = 0; i < GRID * GRID; i++) {
        hints[2*i] = SHIFT * 32;
        hints[2*i+1] = 0;
    }

    VkCommandPoolCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .queueFamilyIndex = family,
    };
    CHECK(vkCreateCommandPool(dev, &pci, NULL, &pool));
    VkCommandBufferAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1,
    };
    VkCommandBuffer cmd;
    CHECK(vkAllocateCommandBuffers(dev, &ai, &cmd));
    VkCommandBufferBeginInfo begin = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    CHECK(vkBeginCommandBuffer(cmd, &begin));
    for (unsigned i = 0; i < COUNT; i++) {
        unsigned side = i < HINT ? W : GRID;
        int cost = i == COST0 || i == COST1;
        VkOpticalFlowImageFormatInfoNV usage = {
            .sType = VK_STRUCTURE_TYPE_OPTICAL_FLOW_IMAGE_FORMAT_INFO_NV,
            .usage = i < HINT ? VK_OPTICAL_FLOW_USAGE_INPUT_BIT_NV :
                     i == HINT ? VK_OPTICAL_FLOW_USAGE_HINT_BIT_NV :
                     cost ? VK_OPTICAL_FLOW_USAGE_COST_BIT_NV : VK_OPTICAL_FLOW_USAGE_OUTPUT_BIT_NV,
        };
        VkImageCreateInfo ii = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .pNext = &usage,
            .imageType = VK_IMAGE_TYPE_2D, .extent = {side, side, 1},
            .format = i < HINT ? ci.imageFormat : cost ? ci.costFormat : ci.flowVectorFormat,
            .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                     (i < HINT ? VK_IMAGE_USAGE_SAMPLED_BIT : VK_IMAGE_USAGE_STORAGE_BIT),
        };
        CHECK(vkCreateImage(dev, &ii, NULL, &im[i].image));
        vkGetImageMemoryRequirements(dev, im[i].image, &req);
        CHECK(allocate(dev, &mp, req, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &im[i].memory));
        CHECK(vkBindImageMemory(dev, im[i].image, im[i].memory, 0));
        VkImageViewCreateInfo vi = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = im[i].image,
            .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = ii.format,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
        };
        CHECK(vkCreateImageView(dev, &vi, NULL, &im[i].view));
        VkImageMemoryBarrier ib = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .image = im[i].image,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .subresourceRange = vi.subresourceRange,
        };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, NULL, 0, NULL, 1, &ib);
        im[i].copy = (VkBufferImageCopy){
            .bufferOffset = i * SLOT, .imageExtent = ii.extent,
            .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
        };
        /* Upload sentinels to outputs as well. A missing cost write must fail. */
        vkCmdCopyBufferToImage(cmd, buf, im[i].image, VK_IMAGE_LAYOUT_GENERAL, 1, &im[i].copy);
    }
    VkMemoryBarrier mb = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    };
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    for (unsigned j = 0; j < 2; j++) {
#define BIND(point, n) CHECK(BindOpticalFlowSessionImageNV(dev, session[j], \
    VK_OPTICAL_FLOW_SESSION_BINDING_POINT_##point##_NV, im[n].view, VK_IMAGE_LAYOUT_GENERAL))
        BIND(INPUT, INPUT);
        BIND(REFERENCE, REFERENCE);
        BIND(FLOW_VECTOR, FLOW0 + j * 2);
        BIND(COST, COST0 + j * 2);
        if (j) BIND(HINT, HINT);
#undef BIND
        VkOpticalFlowExecuteInfoNV execute = {
            .sType = VK_STRUCTURE_TYPE_OPTICAL_FLOW_EXECUTE_INFO_NV,
            .flags = VK_OPTICAL_FLOW_EXECUTE_DISABLE_TEMPORAL_HINTS_BIT_NV,
        };
        CmdOpticalFlowExecuteNV(cmd, session[j], &execute);
    }
    mb.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    for (unsigned i = FLOW0; i < COUNT; i++)
        vkCmdCopyImageToBuffer(cmd, im[i].image, VK_IMAGE_LAYOUT_GENERAL, buf, 1, &im[i].copy);
    mb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                         0, 1, &mb, 0, NULL, 0, NULL);
    CHECK(vkEndCommandBuffer(cmd));
    VkFenceCreateInfo fi = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    CHECK(vkCreateFence(dev, &fi, NULL, &fence));
    VkSubmitInfo submit = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                            .commandBufferCount = 1, .pCommandBuffers = &cmd };
    CHECK(vkQueueSubmit(queue, 1, &submit, fence));
    VkResult waited = vkWaitForFences(dev, 1, &fence, VK_TRUE, 10000000000ULL);
    if (waited == VK_TIMEOUT) {
        fprintf(stderr, "Timed out waiting for flow. Resources still in flight.\n");
        return 1;
    }
    CHECK(waited);
    for (unsigned j = 0; j < 2; j++) {
        int16_t *flow = (int16_t *)(bytes + (FLOW0 + 2*j) * SLOT);
        uint8_t *cost = bytes + (COST0 + 2*j) * SLOT;
        unsigned checked = 0;
        for (unsigned y = 2; y < GRID - 2; y++) {
            for (unsigned x = 2; x < GRID - 2; x++) {
                unsigned p = y * GRID + x;
                if (flow[2*p] != (j ? SHIFT : 3) * 32 || flow[2*p+1] ||
                    cost[p] != (j ? 0 : 3)) {
                    fprintf(stderr, "hint=%u cell %u,%u got (%d,%d)/32 cost %u\n",
                            j, x, y, flow[2*p], flow[2*p+1], cost[p]);
                    goto done;
                }
                checked++;
            }
        }
        printf("hint=%u checked %u vectors (%u,0), cost %u\n", j, checked, j ? SHIFT : 3, j ? 0 : 3);
    }
    status = 0;
done:
    if (dev) {
        vkDestroyFence(dev, fence, NULL);
        vkDestroyCommandPool(dev, pool, NULL);
        for (unsigned j = 0; j < 2; j++)
            if (session[j]) destroy(dev, session[j], NULL);
        for (unsigned i = 0; i < COUNT; i++) {
            vkDestroyImageView(dev, im[i].view, NULL);
            vkDestroyImage(dev, im[i].image, NULL);
            vkFreeMemory(dev, im[i].memory, NULL);
        }
        if (mapped) vkUnmapMemory(dev, memory);
        vkDestroyBuffer(dev, buf, NULL);
        vkFreeMemory(dev, memory, NULL);
        vkDestroyDevice(dev, NULL);
    }
    vkDestroyInstance(inst, NULL);
    return status;
}
