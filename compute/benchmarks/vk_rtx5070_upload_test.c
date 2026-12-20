// SPDX-License-Identifier: MIT
// Stress the private NVK upload stream, then read back every specialized
// shader's result and the untouched part of each zero-initialized allocation.
#include "vk_rtx5070_test.h"
#include <string.h>

#define CHECK(call) do { VkResult rc = (call); if (rc != VK_SUCCESS) { \
    fprintf(stderr, "%s failed (%d)\n", #call, rc); exit(1); } } while (0)

enum { BATCH = 1024, ROUNDS = 8, BYTES = 4 * 1024 * 1024 + 16384 };
typedef struct { VkBuffer buffer; VkDeviceMemory memory; } Allocation;

static Allocation allocate(VkDevice dev, const VkPhysicalDeviceMemoryProperties *mp,
                           VkBool32 local, const uint32_t families[2]) {
    Allocation a = {0};
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = BYTES, .sharingMode = VK_SHARING_MODE_CONCURRENT,
        .queueFamilyIndexCount = 2, .pQueueFamilyIndices = families,
        .usage = local ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT |
            VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
            VK_BUFFER_USAGE_TRANSFER_DST_BIT : VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    CHECK(vkCreateBuffer(dev, &bi, NULL, &a.buffer));
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(dev, a.buffer, &req);
    VkMemoryPropertyFlags required = local ? VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT :
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    uint32_t type = 0;
    for (; type < mp->memoryTypeCount; ++type) {
        VkMemoryPropertyFlags f = mp->memoryTypes[type].propertyFlags;
        if ((req.memoryTypeBits & (1u << type)) && (f & required) == required &&
            !(f & (local ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)))
            break;
    }
    if (type == mp->memoryTypeCount) {
        fprintf(stderr, "Missing separate VRAM or coherent GART memory\n");
        exit(1);
    }
    VkMemoryAllocateFlagsInfo flags = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT | VK_MEMORY_ALLOCATE_ZERO_INITIALIZE_BIT_EXT};
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = local ? &flags : NULL, .allocationSize = req.size, .memoryTypeIndex = type};
    CHECK(vkAllocateMemory(dev, &ai, NULL, &a.memory));
    CHECK(vkBindBufferMemory(dev, a.buffer, a.memory, 0));
    return a;
}

static void release(VkDevice dev, Allocation a) {
    vkDestroyBuffer(dev, a.buffer, NULL);
    vkFreeMemory(dev, a.memory, NULL);
}

static void barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags write,
                    VkPipelineStageFlags dst, VkAccessFlags read) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
        .srcAccessMask = write, .dstAccessMask = read};
    vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &b, 0, NULL, 0, NULL);
}

static VkPipeline specialize(VkDevice dev, VkPipelineLayout layout, VkShaderModule module,
                             uint32_t index) {
    VkPipeline result;
    VkSpecializationMapEntry entry = {0, 0, sizeof(index)};
    VkSpecializationInfo spec = {1, &entry, sizeof(index), &index};
    VkComputePipelineCreateInfo info = {
        .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, .layout = layout,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module,
            .pName = "main", .pSpecializationInfo = &spec}};
    CHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &info, NULL, &result));
    return result;
}

static VkCommandBuffer update_command(VkDevice dev, VkCommandPool pool, VkPipeline pipeline,
                                      VkPipelineLayout layout, VkDeviceAddress va) {
    VkCommandBufferAllocateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkCommandBuffer cmd;
    CHECK(vkAllocateCommandBuffers(dev, &ci, &cmd));
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    CHECK(vkBeginCommandBuffer(cmd, &begin));
    if (pipeline) {
        // NVK grows scratch at dispatch recording time. Run this dispatch
        // after the consumer's readback and fill on the same graphics queue.
        barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(va), &va);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdDispatch(cmd, 1, 1, 1);
    }
    CHECK(vkEndCommandBuffer(cmd));
    return cmd;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    uint32_t code[4096];
    FILE *file = fopen(argv[1], "rb");
    if (!file) return 2;
    size_t size = fread(code, 1, sizeof(code), file);
    if (!feof(file) || size < 20 || size % 4) return 2;
    fclose(file);
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion = VK_API_VERSION_1_4};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app};
    VkInstance instance;
    CHECK(vkCreateInstance(&ici, NULL, &instance));
    VkPhysicalDevice pd = rtx_select(instance);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    float priority = 1;
    VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = rtx_family(pd, VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT),
        .queueCount = 1, .pQueuePriorities = &priority};
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, NULL);
    VkQueueFamilyProperties *props = calloc(count, sizeof(*props));
    if (!props) return 1;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, props);
    uint32_t families[2] = {qi.queueFamilyIndex, UINT32_MAX};
    for (uint32_t i = 0; i < count; ++i) {
        if ((props[i].queueFlags & (VK_QUEUE_COMPUTE_BIT | VK_QUEUE_GRAPHICS_BIT)) ==
            VK_QUEUE_COMPUTE_BIT && props[i].queueCount) {
            families[1] = i;
            break;
        }
    }
    free(props);
    if (families[1] == UINT32_MAX) {
        fprintf(stderr, "No independent compute queue available\n");
        return 1;
    }
    VkDeviceQueueCreateInfo queues[2] = {qi, qi};
    queues[1].queueFamilyIndex = families[1];
    VkPhysicalDeviceZeroInitializeDeviceMemoryFeaturesEXT zero = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ZERO_INITIALIZE_DEVICE_MEMORY_FEATURES_EXT,
        .zeroInitializeDeviceMemory = VK_TRUE};
    VkPhysicalDeviceBufferDeviceAddressFeatures bda = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
        .pNext = &zero, .bufferDeviceAddress = VK_TRUE};
    VkPhysicalDeviceTimelineSemaphoreFeatures timeline = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
        .pNext = &bda, .timelineSemaphore = VK_TRUE};
    const char *ext = VK_EXT_ZERO_INITIALIZE_DEVICE_MEMORY_EXTENSION_NAME;
    VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = &timeline, .queueCreateInfoCount = 2, .pQueueCreateInfos = queues,
        .enabledExtensionCount = 1, .ppEnabledExtensionNames = &ext};
    VkDevice dev;
    CHECK(vkCreateDevice(pd, &di, NULL, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, qi.queueFamilyIndex, 0, &queue);
    VkQueue compute;
    vkGetDeviceQueue(dev, families[1], 0, &compute);
    VkSemaphoreTypeCreateInfo type = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE};
    VkSemaphoreCreateInfo sci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &type};
    VkSemaphore ready, gate;
    CHECK(vkCreateSemaphore(dev, &sci, NULL, &gate));
    CHECK(vkCreateSemaphore(dev, &sci, NULL, &ready));
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = size, .pCode = code};
    VkShaderModule module;
    CHECK(vkCreateShaderModule(dev, &mi, NULL, &module));
    VkPushConstantRange range = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(VkDeviceAddress)};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
        .pushConstantRangeCount = 1, .pPushConstantRanges = &range};
    VkPipelineLayout layout;
    CHECK(vkCreatePipelineLayout(dev, &li, NULL, &layout));
    VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = qi.queueFamilyIndex};
    VkCommandPool pool;
    CHECK(vkCreateCommandPool(dev, &pi, NULL, &pool));
    VkCommandBufferAllocateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkCommandBuffer cmd;
    CHECK(vkAllocateCommandBuffers(dev, &ci, &cmd));
    VkCommandPool compute_pool;
    pi.queueFamilyIndex = families[1];
    CHECK(vkCreateCommandPool(dev, &pi, NULL, &compute_pool));
    ci.commandPool = compute_pool;
    VkCommandBuffer dispatch;
    CHECK(vkAllocateCommandBuffers(dev, &ci, &dispatch));
    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence done[2];
    for (unsigned i = 0; i < 2; ++i)
        CHECK(vkCreateFence(dev, &fi, NULL, &done[i]));
    Allocation host = allocate(dev, &mp, VK_FALSE, families);
    void *map;
    CHECK(vkMapMemory(dev, host.memory, 0, BYTES, 0, &map));
    for (uint32_t r = 0; r < ROUNDS; ++r) {
        VkPipeline shaders[BATCH];
        uint32_t base = r * BATCH;
        for (uint32_t i = 0; i < BATCH; ++i) {
            uint32_t index = base + i;
            shaders[i] = specialize(dev, layout, module, index);
        }
        // Queue a split zero-fill immediately behind the shader upload burst.
        Allocation gpu = allocate(dev, &mp, VK_TRUE, families);
        memset(map, 0xdd, BYTES);
        VkBufferDeviceAddressInfo addr = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .buffer = gpu.buffer};
        VkDeviceAddress va = vkGetBufferDeviceAddress(dev, &addr);
        if (!va) return 1;
        VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        CHECK(vkBeginCommandBuffer(dispatch, &begin));
        vkCmdPushConstants(dispatch, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(va), &va);
        for (uint32_t i = 0; i < BATCH; ++i) {
            vkCmdBindPipeline(dispatch, VK_PIPELINE_BIND_POINT_COMPUTE, shaders[i]);
            vkCmdDispatch(dispatch, 1, 1, 1);
        }
        CHECK(vkEndCommandBuffer(dispatch));
        CHECK(vkBeginCommandBuffer(cmd, &begin));
        VkBufferCopy copy = {0, 0, BYTES};
        vkCmdCopyBuffer(cmd, gpu.buffer, host.buffer, 1, &copy);
        barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdFillBuffer(cmd, gpu.buffer, 0, BYTES, 0xccccccccu);
        barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        CHECK(vkEndCommandBuffer(cmd));
        // Exercise wait-before-signal on separate hardware queues. Completion
        // of the consumer covers the producer through the timeline dependency.
        uint64_t point = r + 1;
        VkPipelineStageFlags stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
        VkTimelineSemaphoreSubmitInfo wait = {
            .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .waitSemaphoreValueCount = 1, .pWaitSemaphoreValues = &point};
        VkTimelineSemaphoreSubmitInfo signal = {
            .sType = VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO,
            .signalSemaphoreValueCount = 1, .pSignalSemaphoreValues = &point};
        VkSubmitInfo consumer = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .pNext = &wait, .waitSemaphoreCount = 1, .pWaitSemaphores = &ready,
            .pWaitDstStageMask = &stage, .commandBufferCount = 1, .pCommandBuffers = &cmd};
        signal.waitSemaphoreValueCount = 1;
        signal.pWaitSemaphoreValues = &point;
        VkPipelineStageFlags gate_stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo producer = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1, .pWaitSemaphores = &gate, .pWaitDstStageMask = &gate_stage,
            .pNext = &signal, .signalSemaphoreCount = 1, .pSignalSemaphores = &ready,
            .commandBufferCount = 1, .pCommandBuffers = &dispatch};
        CHECK(vkQueueSubmit(queue, 1, &consumer, VK_NULL_HANDLE));
        CHECK(vkQueueSubmit(compute, 1, &producer, VK_NULL_HANDLE));
        // Keep both queues pending while the device grows scratch. Submit
        // replacement state on each queue before unblocking the old shader.
        VkPipeline next = specialize(dev, layout, module, base + BATCH);
        VkCommandBuffer update[2];
        update[0] = update_command(dev, pool, next, layout, va);
        update[1] = update_command(dev, compute_pool, VK_NULL_HANDLE, layout, va);
        for (unsigned i = 0; i < 2; ++i) {
            VkSubmitInfo submit = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .commandBufferCount = 1, .pCommandBuffers = &update[i]};
            CHECK(vkQueueSubmit(i ? compute : queue, 1, &submit, done[i]));
        }
        VkSemaphoreSignalInfo unlock = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
            .semaphore = gate, .value = point};
        CHECK(vkSignalSemaphore(dev, &unlock));
        CHECK(vkWaitForFences(dev, 2, done, VK_TRUE, 10000000000ull));
        vkFreeCommandBuffers(dev, pool, 1, &update[0]);
        vkFreeCommandBuffers(dev, compute_pool, 1, &update[1]);
        vkDestroyPipeline(dev, next, NULL);
        for (uint32_t j = 0; j < BYTES / 4; ++j) {
            uint32_t expect = (j >= base && j < base + BATCH) ? 0xa9870000u + j : 0;
            if (((uint32_t *)map)[j] != expect) {
                fprintf(stderr, "round %u word %u: got %08x expected %08x\n",
                        r, j, ((uint32_t *)map)[j], expect);
                return 1;
            }
        }
        CHECK(vkResetFences(dev, 2, done));
        CHECK(vkResetCommandPool(dev, pool, 0));
        CHECK(vkResetCommandPool(dev, compute_pool, 0));
        release(dev, gpu);
        for (uint32_t i = 0; i < BATCH; ++i) vkDestroyPipeline(dev, shaders[i], NULL);
    }
    vkUnmapMemory(dev, host.memory);
    release(dev, host);
    vkDestroySemaphore(dev, gate, NULL);
    for (unsigned i = 0; i < 2; ++i)
        vkDestroyFence(dev, done[i], NULL);
    vkDestroyCommandPool(dev, compute_pool, NULL);
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroySemaphore(dev, ready, NULL);
    vkDestroyPipelineLayout(dev, layout, NULL);
    vkDestroyShaderModule(dev, module, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroyInstance(instance, NULL);
    printf("PASS %u specialized shaders, %u cross-queue wait-before-signal, scratch growth, zero-fill and readback cycles (%u bytes each)\n",
           ROUNDS * BATCH, ROUNDS, BYTES);
    return 0;
}
