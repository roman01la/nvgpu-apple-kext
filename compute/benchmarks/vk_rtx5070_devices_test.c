// SPDX-License-Identifier: MIT
// Exercise two live logical devices in the same broker address window.
#include "vk_rtx5070_test.h"
#include <inttypes.h>

#define CHECK(call) do { VkResult rc = (call); if (rc != VK_SUCCESS) { \
    fprintf(stderr, "%s failed (%d)\n", #call, rc); goto done; } } while (0)

int main(void) {
    int result = 1;
    VkInstance instance = VK_NULL_HANDLE;
    VkDevice dev[2] = {0};
    VkDeviceMemory mem[2] = {0};
    VkBuffer buf[2] = {0};
    VkDeviceAddress va[2] = {0};
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .apiVersion = VK_API_VERSION_1_4};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app};
    CHECK(vkCreateInstance(&ici, NULL, &instance));
    VkPhysicalDevice pd = rtx_select(instance);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(pd, &mp);
    float priority = 1;
    VkDeviceQueueCreateInfo queue = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = rtx_family(pd, VK_QUEUE_GRAPHICS_BIT), .queueCount = 1,
        .pQueuePriorities = &priority};
    VkPhysicalDeviceBufferDeviceAddressFeatures bda = {
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
        .bufferDeviceAddress = VK_TRUE};
    const char *ext = VK_NVX_IMAGE_VIEW_HANDLE_EXTENSION_NAME;
    VkDeviceCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = &bda,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &queue,
        .enabledExtensionCount = 1, .ppEnabledExtensionNames = &ext};
    for (unsigned i = 0; i < 2; ++i) {
        CHECK(vkCreateDevice(pd, &dci, NULL, &dev[i]));
        PFN_vkGetDeviceCombinedImageSamplerIndexNVX combine =
            (PFN_vkGetDeviceCombinedImageSamplerIndexNVX)vkGetDeviceProcAddr(
                dev[i], "vkGetDeviceCombinedImageSamplerIndexNVX");
        if (!combine || combine(dev[i], 17, 19) != (17 | (19u << 20))) {
            fprintf(stderr, "NVX combined index mismatch\n");
            goto done;
        }
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = 65536, .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
        CHECK(vkCreateBuffer(dev[i], &bi, NULL, &buf[i]));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev[i], buf[i], &req);
        uint32_t type = 0;
        while (type < mp.memoryTypeCount && !(req.memoryTypeBits & (1u << type))) ++type;
        if (type == mp.memoryTypeCount) goto done;
        VkMemoryAllocateFlagsInfo flags = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT};
        VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .pNext = &flags, .allocationSize = req.size, .memoryTypeIndex = type};
        CHECK(vkAllocateMemory(dev[i], &ai, NULL, &mem[i]));
        CHECK(vkBindBufferMemory(dev[i], buf[i], mem[i], 0));
        VkBufferDeviceAddressInfo info = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            .buffer = buf[i]};
        va[i] = vkGetBufferDeviceAddress(dev[i], &info);
        printf("device %u buffer VA 0x%" PRIx64 "\n", i, va[i]);
        if (!va[i]) goto done;
    }
    if (va[0] < va[1] + 65536 && va[1] < va[0] + 65536) {
        fprintf(stderr, "overlapping address ranges\n");
        goto done;
    }
    result = 0;
done:
    for (unsigned i = 0; i < 2; ++i) {
        if (!dev[i]) continue;
        if (vkDeviceWaitIdle(dev[i]) != VK_SUCCESS) result = 1;
        vkDestroyBuffer(dev[i], buf[i], NULL);
        vkFreeMemory(dev[i], mem[i], NULL);
        vkDestroyDevice(dev[i], NULL);
    }
    vkDestroyInstance(instance, NULL);
    if (!result) puts("PASS dual-device VA and NVX index");
    return result;
}
