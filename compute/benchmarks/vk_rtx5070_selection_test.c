// Host-only regression for NVK's graphics, async compute, copy and video families.
#include "vk_rtx5070_test.h"
#include "vk_rtx5070_h264.h"

int main(void) {
    VkQueueFamilyProperties q[] = {
        {.queueFlags = 0xf, .queueCount = 2}, {.queueFlags = 0x10e, .queueCount = 1},
        {.queueFlags = 0xc, .queueCount = 2}, {.queueFlags = 0x28, .queueCount = 1},
        {.queueFlags = 0x48, .queueCount = 1},
    };
    if (rtx_transfer_family(5, q) != 2) return 1;
    q[1].queueCount = 2;
    if (rtx_transfer_family(5, q) != 2) return 2;
    q[2].queueCount = 1;
    if (rtx_transfer_family(5, q) != 1) return 3;
    q[1].queueCount = 1;
    if (rtx_transfer_family(5, q) != UINT32_MAX) return 4;
    VkPhysicalDeviceProperties p = {
        .vendorID = 0x10de, .deviceID = 0x2f04, .apiVersion = VK_API_VERSION_1_4,
    };
    if (!rtx_matches(&p, VK_DRIVER_ID_MESA_NVK) || rtx_matches(&p, VK_DRIVER_ID_NVIDIA_PROPRIETARY)) return 5;
    p.apiVersion = VK_API_VERSION_1_3;
    if (rtx_matches(&p, VK_DRIVER_ID_MESA_NVK)) return 6;
    p.apiVersion = VK_API_VERSION_1_4;
    p.deviceID = 0x2d83; /* RTX 5050 (GB207) */
    if (!rtx_matches(&p, VK_DRIVER_ID_MESA_NVK)) return 7;
    p.deviceID = 0x2bb1; /* RTX PRO 6000 Blackwell (GB202) */
    if (!rtx_matches(&p, VK_DRIVER_ID_MESA_NVK)) return 7;
    p.deviceID = 0x2f05; /* Unmatched ID */
    if (rtx_matches(&p, VK_DRIVER_ID_MESA_NVK)) return 7;
    uint8_t frame[IDR_BYTES];
    for (unsigned i = 0; i < IDR_LUMA; i++) frame[i] = 81;
    for (unsigned i = IDR_LUMA; i < IDR_BYTES; i += 2) {
        frame[i] = 90;
        frame[i+1] = 240;
    }
    if (h264_bad_bytes(frame, 0)) return 8;
    if (h264_bad_bytes(frame, 1) != IDR_BYTES / 4) return 10;
    frame[IDR_LUMA-1] ^= 1;
    frame[IDR_LUMA] ^= 1;
    frame[IDR_BYTES-1] ^= 1;
    if (h264_bad_bytes(frame, 0) != 3) return 9;
    puts("RTX device, queue selection and H.264 readback checks passed");
    return 0;
}
