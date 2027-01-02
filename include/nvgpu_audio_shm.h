/* SPDX-License-Identifier: MIT */
/*
 * nvgpu_audio_shm.h — Lock-free POSIX shared-memory audio ring & monitor presence
 * protocol between NVGPUAudio.driver (loaded inside macOS coreaudiod) and
 * nvgpu-audiod (driving NVIDIA PCIe Function .1 HDA over HDMI / DisplayPort).
 *
 * Uses POSIX shm_open ("/nvgpu_audio_v1"), which is natively permitted by macOS's
 * com.apple.audio.coreaudiod.sb sandbox (`(allow ipc-posix-shm)`) even with SIP
 * enabled (`csrutil enable --without kext`).
 */
#ifndef NVGPU_AUDIO_SHM_H
#define NVGPU_AUDIO_SHM_H

#include <stdint.h>

#define NVGPU_AUDIO_SHM_NAME   "/nvgpu_audio_v1"
#define NVGPU_AUDIO_NOTIFY_KEY "com.local.nvgpu.audio.changed"
#define NVGPU_AUDIO_MAGIC      0x4E564155U /* "NVAU" */
#define NVGPU_AUDIO_VERSION    1U

#define NVGPU_AUDIO_RATE       48000U
#define NVGPU_AUDIO_FRAMES     16384U
#define NVGPU_AUDIO_LEAD       480U   /* 10 ms feeder lead ahead of HDA DMA pointer */
#define NVGPU_AUDIO_SAFETY     720U   /* 15 ms CoreAudio safety offset */

typedef struct NVGPUAudioShm {
    uint32_t magic;              /* NVGPU_AUDIO_MAGIC */
    uint32_t version;            /* NVGPU_AUDIO_VERSION */
    int32_t  server_pid;         /* nvgpu-audiod PID (0 if stopped) */
    uint32_t monitor_present;    /* 1 when an HDMI/DP monitor with ELD audio is active */
    uint32_t is_displayport;     /* 1 = DisplayPort, 0 = HDMI */
    uint32_t monitor_epoch;      /* incremented on every hotplug / name / transport change */
    uint64_t heartbeat_ns;       /* monotonic clock_gettime_nsec_np(CLOCK_UPTIME_RAW) */
    uint32_t io_active_clients;  /* atomic count of active CoreAudio StartIO streams */
    uint32_t sequence;           /* seqlock: odd while zero_frame/zero_time/seed update */
    uint32_t seed;               /* clock discontinuity generation */
    uint32_t _pad;
    uint64_t zero_frame;         /* ring wrap frame counter */
    uint64_t zero_time;          /* mach_absolute_time() corresponding to zero_frame */
    uint64_t consumed_frame;     /* frames <= consumed_frame have already been copied to HDA */
    char     monitor_name[64];   /* UTF-8 monitor name from EDID/ELD */
    float    ring[NVGPU_AUDIO_FRAMES * 2U]; /* 48 kHz interleaved stereo float32 [-1.0, 1.0] */
} NVGPUAudioShm;

#endif /* NVGPU_AUDIO_SHM_H */
