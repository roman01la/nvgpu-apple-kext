#pragma once
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <vulkan/vulkan.h>
#include "../../include/nvgpu_shared.h"

static inline int rtx_matches(const VkPhysicalDeviceProperties *p, VkDriverId driver) {
    return p->vendorID == 0x10de && nvgpu_is_blackwell_gb20x_device(p->deviceID) &&
           p->apiVersion >= VK_API_VERSION_1_4 && driver == VK_DRIVER_ID_MESA_NVK;
}

static inline VkPhysicalDevice rtx_select(VkInstance instance) {
    uint32_t count = 0;
    if (vkEnumeratePhysicalDevices(instance, &count, NULL) != VK_SUCCESS || !count)
        exit(1);
    VkPhysicalDevice *devices = calloc(count, sizeof(*devices));
    if (!devices || vkEnumeratePhysicalDevices(instance, &count, devices) != VK_SUCCESS)
        exit(1);
    VkPhysicalDevice selected = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < count; i++) {
        VkPhysicalDeviceDriverProperties driver = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES,
        };
        VkPhysicalDeviceProperties2 props = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &driver,
        };
        vkGetPhysicalDeviceProperties2(devices[i], &props);
        if (rtx_matches(&props.properties, driver.driverID)) {
            selected = devices[i];
            printf("Selected %s via %s (%s)\n", props.properties.deviceName,
                   driver.driverName, driver.driverInfo);
            break;
        }
    }
    free(devices);
    if (!selected) {
        fprintf(stderr, "Expected NVK Vulkan 1.4 on RTX 5070 (10de:2f04)\n");
        exit(1);
    }
    return selected;
}

static inline uint32_t rtx_family(VkPhysicalDevice pd, VkQueueFlags flags) {
    uint32_t count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, NULL);
    VkQueueFamilyProperties *families = calloc(count, sizeof(*families));
    if (!families) exit(1);
    vkGetPhysicalDeviceQueueFamilyProperties(pd, &count, families);
    for (uint32_t i = 0; i < count; i++) {
        if (families[i].queueCount && (families[i].queueFlags & flags) == flags) {
            free(families);
            return i;
        }
    }
    fprintf(stderr, "No queue family with flags 0x%x\n", flags);
    exit(1);
}

static inline uint32_t rtx_transfer_family(uint32_t count, const VkQueueFamilyProperties *q) {
    uint32_t fallback = UINT32_MAX;
    for (uint32_t i = 0; i < count; i++) {
        VkQueueFlags flags = q[i].queueFlags;
        if (q[i].queueCount < 2 || !(flags & VK_QUEUE_TRANSFER_BIT) ||
            (flags & VK_QUEUE_GRAPHICS_BIT)) continue;
        if (!(flags & VK_QUEUE_COMPUTE_BIT)) return i;
        if (fallback == UINT32_MAX) fallback = i;
    }
    return fallback;
}

static inline VkPresentModeKHR rtx_present_mode(VkPhysicalDevice pd, VkSurfaceKHR surface) {
    uint32_t n = 0;
    if (vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surface, &n, NULL) != VK_SUCCESS || !n) exit(1);
    VkPresentModeKHR *modes = calloc(n, sizeof(*modes));
    if (!modes || vkGetPhysicalDeviceSurfacePresentModesKHR(pd, surface, &n, modes) != VK_SUCCESS)
        exit(1);
    VkPresentModeKHR selected = VK_PRESENT_MODE_FIFO_KHR;
    for (uint32_t i = 0; i < n; i++) {
        if (modes[i] == VK_PRESENT_MODE_IMMEDIATE_KHR) selected = modes[i];
    }
    free(modes);
    printf("  Presentation mode %s\n", selected == VK_PRESENT_MODE_FIFO_KHR ? "FIFO" : "IMMEDIATE");
    return selected;
}
