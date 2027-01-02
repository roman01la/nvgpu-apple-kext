/* SPDX-License-Identifier: MIT */
/*
 * nvgpu_audio_hal.c — macOS CoreAudio AudioServerPlugIn (NVGPUAudio.driver)
 *
 * Exposes NVIDIA Blackwell DisplayPort / HDMI audio sinks to macOS CoreAudio
 * (`coreaudiod` via /Library/Audio/Plug-Ins/HAL/NVGPUAudio.driver).
 *
 * Sandbox compatibility:
 *   macOS's `/System/Library/Sandbox/Profiles/com.apple.audio.coreaudiod.sb`
 *   permits POSIX shared memory (`(allow ipc-posix-shm)`) and distributed
 *   notifications (`com.apple.distributed_notifications@1v3`) under standard
 *   SIP (`csrutil enable --without kext`). Samples and zero-timestamp clock
 *   updates flow lock-free over `/nvgpu_audio_v1` (`NVGPUAudioShm`).
 *
 * Adapted in part from MIT-licensed Windfall CoreAudio HAL reference (`sound/plugin.c`).
 */

#include <CoreAudio/AudioServerPlugIn.h>
#include <CoreFoundation/CoreFoundation.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mach/mach_time.h>
#include <os/lock.h>
#include <os/log.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "nvgpu_audio_shm.h"

enum {
    kObjPlugIn = kAudioObjectPlugInObject,
    kObjDevice = 2,
    kObjStream = 3
};

#define NVGPU_AUDIO_DEVICE_UID "com.local.nvgpu.audio.output"
#define NVGPU_AUDIO_MODEL_UID  "com.local.nvgpu.audio.blackwell"
#define NVGPU_HEARTBEAT_STALE_NS 2500000000ULL /* 2.5 seconds */

static AudioServerPlugInHostRef g_host = NULL;
static dispatch_queue_t g_queue = NULL;
static dispatch_source_t g_timer = NULL;
static os_unfair_lock g_lock = OS_UNFAIR_LOCK_INIT;

static NVGPUAudioShm *_Atomic g_shm = NULL;
static bool g_present = false;
static bool g_is_dp = true;
static uint32_t g_epoch = 0;
static char g_name[64] = "NVIDIA Display";
static atomic_uint g_running = 0;

static void notify_props_changed(AudioObjectID obj, UInt32 count, const AudioObjectPropertySelector *sels) {
    if (!g_host || count == 0) return;
    AudioObjectPropertyAddress addrs[6];
    if (count > 6) count = 6;
    for (UInt32 i = 0; i < count; ++i) {
        addrs[i].mSelector = sels[i];
        addrs[i].mScope = kAudioObjectPropertyScopeGlobal;
        addrs[i].mElement = kAudioObjectPropertyElementMain;
    }
    g_host->PropertiesChanged(g_host, obj, count, addrs);
}

static NVGPUAudioShm *ensure_shm_mapped(void) {
    NVGPUAudioShm *cur = atomic_load_explicit(&g_shm, memory_order_acquire);
    if (cur) return cur;

    int fd = shm_open(NVGPU_AUDIO_SHM_NAME, O_RDWR, 0);
    if (fd < 0) return NULL;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(NVGPUAudioShm)) {
        close(fd);
        return NULL;
    }

    void *ptr = mmap(NULL, sizeof(NVGPUAudioShm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (ptr == MAP_FAILED) return NULL;

    cur = (NVGPUAudioShm *)ptr;
    atomic_store_explicit(&g_shm, cur, memory_order_release);
    return cur;
}

static void poll_shm_on_queue(void) {
    NVGPUAudioShm *s = ensure_shm_mapped();
    bool now_present = false;
    bool now_dp = true;
    uint32_t now_epoch = 0;
    char now_name[64];
    memset(now_name, 0, sizeof(now_name));

    if (s &&
        __atomic_load_n(&s->magic, __ATOMIC_ACQUIRE) == NVGPU_AUDIO_MAGIC &&
        __atomic_load_n(&s->version, __ATOMIC_RELAXED) == NVGPU_AUDIO_VERSION) {
        uint64_t hb = __atomic_load_n(&s->heartbeat_ns, __ATOMIC_ACQUIRE);
        uint64_t now_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
        uint64_t age = (now_ns >= hb) ? (now_ns - hb) : (hb - now_ns);
        bool alive = (hb != 0 && age <= NVGPU_HEARTBEAT_STALE_NS);
        if (alive && __atomic_load_n(&s->monitor_present, __ATOMIC_ACQUIRE) != 0) {
            now_present = true;
            now_dp = (__atomic_load_n(&s->is_displayport, __ATOMIC_RELAXED) != 0);
            now_epoch = __atomic_load_n(&s->monitor_epoch, __ATOMIC_ACQUIRE);
            memcpy(now_name, s->monitor_name, sizeof(now_name) - 1);
            now_name[sizeof(now_name) - 1] = '\0';
            if (now_name[0] == '\0') {
                strlcpy(now_name, now_dp ? "NVIDIA DisplayPort" : "NVIDIA HDMI", sizeof(now_name));
            }
        }
    }

    bool list_changed = false;
    bool meta_changed = false;

    os_unfair_lock_lock(&g_lock);
    if (now_present != g_present) {
        g_present = now_present;
        list_changed = true;
        if (now_present) {
            g_is_dp = now_dp;
            g_epoch = now_epoch;
            strlcpy(g_name, now_name, sizeof(g_name));
        }
    } else if (now_present) {
        if (now_epoch != g_epoch || now_dp != g_is_dp || strcmp(now_name, g_name) != 0) {
            g_is_dp = now_dp;
            g_epoch = now_epoch;
            strlcpy(g_name, now_name, sizeof(g_name));
            meta_changed = true;
        }
    }
    os_unfair_lock_unlock(&g_lock);

    if (list_changed) {
        if (!now_present) {
            atomic_store_explicit(&g_running, 0U, memory_order_release);
        }
        os_log(OS_LOG_DEFAULT, "NVGPUAudio: %{public}s (%{public}s)",
               now_present ? now_name : "monitor disconnected",
               now_present ? (now_dp ? "DisplayPort" : "HDMI") : "idle");
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            const AudioObjectPropertySelector sels[2] = {
                kAudioPlugInPropertyDeviceList,
                kAudioObjectPropertyOwnedObjects
            };
            notify_props_changed(kObjPlugIn, 2, sels);
        });
    } else if (meta_changed) {
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            const AudioObjectPropertySelector dev_sels[2] = {
                kAudioObjectPropertyName,
                kAudioDevicePropertyTransportType
            };
            const AudioObjectPropertySelector stm_sels[1] = {
                kAudioStreamPropertyTerminalType
            };
            notify_props_changed(kObjDevice, 2, dev_sels);
            notify_props_changed(kObjStream, 1, stm_sels);
        });
    }
}

static void on_distributed_notify(CFNotificationCenterRef center,
                                  void *observer,
                                  CFNotificationName name,
                                  const void *object,
                                  CFDictionaryRef userInfo) {
    (void)center;
    (void)observer;
    (void)name;
    (void)object;
    (void)userInfo;
    if (g_queue) {
        dispatch_async(g_queue, ^{
            poll_shm_on_queue();
        });
    }
}

static bool is_device_present(void) {
    os_unfair_lock_lock(&g_lock);
    bool p = g_present;
    os_unfair_lock_unlock(&g_lock);
    return p;
}

static bool is_device_dp(void) {
    os_unfair_lock_lock(&g_lock);
    bool dp = g_is_dp;
    os_unfair_lock_unlock(&g_lock);
    return dp;
}

static AudioStreamBasicDescription stream_format(void) {
    AudioStreamBasicDescription f;
    memset(&f, 0, sizeof(f));
    f.mSampleRate = (Float64)NVGPU_AUDIO_RATE;
    f.mFormatID = kAudioFormatLinearPCM;
    f.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagsNativeEndian | kAudioFormatFlagIsPacked;
    f.mBytesPerPacket = 8;
    f.mFramesPerPacket = 1;
    f.mBytesPerFrame = 8;
    f.mChannelsPerFrame = 2;
    f.mBitsPerChannel = 32;
    return f;
}

static int64_t prop_value(AudioObjectID object, const AudioObjectPropertyAddress *a, UInt32 room, void *out) {
    union {
        UInt32 u;
        UInt32 many[4];
        Float64 f;
        CFStringRef s;
        AudioValueRange range;
        AudioStreamBasicDescription format;
        AudioStreamRangedDescription ranged;
        struct {
            AudioChannelLayout layout;
            AudioChannelDescription second;
        } speakers;
    } v;
    memset(&v, 0, sizeof(v));
    size_t size = sizeof(UInt32);
    bool list = false;
    bool text = false;
    bool text_owned = false;
    const bool is_output = (a->mScope == kAudioObjectPropertyScopeOutput ||
                            a->mScope == kAudioObjectPropertyScopeGlobal);

    if (object != kObjPlugIn && (object < kObjDevice || object > kObjStream || !is_device_present())) {
        return -1;
    }

    switch (a->mSelector) {
        case kAudioObjectPropertyBaseClass:
            v.u = kAudioObjectClassID;
            goto done;
        case kAudioObjectPropertyClass:
            v.u = (object == kObjPlugIn) ? kAudioPlugInClassID
                : (object == kObjDevice) ? kAudioDeviceClassID
                                         : kAudioStreamClassID;
            goto done;
        case kAudioObjectPropertyOwner:
            v.u = (object == kObjPlugIn) ? kAudioObjectUnknown
                : (object == kObjDevice) ? kObjPlugIn
                                         : kObjDevice;
            goto done;
        default:
            break;
    }

    if (object == kObjPlugIn) {
        switch (a->mSelector) {
            case kAudioObjectPropertyManufacturer:
                text = true;
                v.s = CFSTR("NVIDIA (NVGPU)");
                break;
            case kAudioObjectPropertyOwnedObjects:
            case kAudioPlugInPropertyDeviceList:
                list = true;
                v.u = kObjDevice;
                size = is_device_present() ? sizeof(AudioObjectID) : 0;
                break;
            case kAudioPlugInPropertyResourceBundle:
                text = true;
                v.s = CFSTR("");
                break;
            case kAudioPlugInPropertyTranslateUIDToDevice:
                break;
            default:
                return -1;
        }
    } else if (object == kObjDevice) {
        switch (a->mSelector) {
            case kAudioObjectPropertyName:
                text = true;
                if (out) {
                    os_unfair_lock_lock(&g_lock);
                    v.s = CFStringCreateWithCString(NULL, g_name, kCFStringEncodingUTF8);
                    os_unfair_lock_unlock(&g_lock);
                    if (!v.s) v.s = CFSTR("NVIDIA Display");
                    else text_owned = true;
                }
                break;
            case kAudioObjectPropertyManufacturer:
                text = true;
                v.s = CFSTR("NVIDIA (NVGPU)");
                break;
            case kAudioDevicePropertyDeviceUID:
                text = true;
                v.s = CFSTR(NVGPU_AUDIO_DEVICE_UID);
                break;
            case kAudioDevicePropertyModelUID:
                text = true;
                v.s = CFSTR(NVGPU_AUDIO_MODEL_UID);
                break;
            case kAudioDevicePropertyTransportType:
                v.u = is_device_dp() ? kAudioDeviceTransportTypeDisplayPort : kAudioDeviceTransportTypeHDMI;
                break;
            case kAudioDevicePropertyRelatedDevices:
                list = true;
                v.u = kObjDevice;
                break;
            case kAudioDevicePropertyClockDomain:
                v.u = 0;
                break;
            case kAudioDevicePropertyDeviceIsAlive:
                v.u = 1;
                break;
            case kAudioDevicePropertyDeviceIsRunning:
                v.u = atomic_load_explicit(&g_running, memory_order_acquire) > 0 ? 1 : 0;
                break;
            case kAudioDevicePropertyDeviceCanBeDefaultDevice:
            case kAudioDevicePropertyDeviceCanBeDefaultSystemDevice:
                v.u = is_output ? 1 : 0;
                break;
            case kAudioDevicePropertyLatency:
                v.u = 0;
                break;
            case kAudioDevicePropertySafetyOffset:
                v.u = is_output ? NVGPU_AUDIO_SAFETY : 0;
                break;
            case kAudioObjectPropertyOwnedObjects:
            case kAudioDevicePropertyStreams:
                list = true;
                v.u = kObjStream;
                size = is_output ? sizeof(AudioObjectID) : 0;
                break;
            case kAudioObjectPropertyControlList:
                list = true;
                size = 0;
                break;
            case kAudioDevicePropertyNominalSampleRate:
                v.f = (Float64)NVGPU_AUDIO_RATE;
                size = sizeof(v.f);
                break;
            case kAudioDevicePropertyAvailableNominalSampleRates:
                list = true;
                v.range = (AudioValueRange){ (Float64)NVGPU_AUDIO_RATE, (Float64)NVGPU_AUDIO_RATE };
                size = sizeof(v.range);
                break;
            case kAudioDevicePropertyIsHidden:
                v.u = 0;
                break;
            case kAudioDevicePropertyZeroTimeStampPeriod:
                v.u = NVGPU_AUDIO_FRAMES;
                break;
            case kAudioDevicePropertyPreferredChannelsForStereo:
                v.many[0] = 1;
                v.many[1] = 2;
                size = 2 * sizeof(UInt32);
                break;
            case kAudioDevicePropertyPreferredChannelLayout:
                v.speakers.layout.mChannelLayoutTag = kAudioChannelLayoutTag_UseChannelDescriptions;
                v.speakers.layout.mNumberChannelDescriptions = 2;
                v.speakers.layout.mChannelDescriptions[0].mChannelLabel = kAudioChannelLabel_Left;
                v.speakers.layout.mChannelDescriptions[1].mChannelLabel = kAudioChannelLabel_Right;
                size = offsetof(AudioChannelLayout, mChannelDescriptions) + 2 * sizeof(AudioChannelDescription);
                break;
            default:
                return -1;
        }
    } else {
        switch (a->mSelector) {
            case kAudioObjectPropertyOwnedObjects:
                list = true;
                size = 0;
                break;
            case kAudioStreamPropertyIsActive:
                v.u = 1;
                break;
            case kAudioStreamPropertyDirection:
                v.u = 0; /* output */
                break;
            case kAudioStreamPropertyTerminalType:
                v.u = is_device_dp() ? kAudioStreamTerminalTypeDisplayPort : kAudioStreamTerminalTypeHDMI;
                break;
            case kAudioStreamPropertyStartingChannel:
                v.u = 1;
                break;
            case kAudioStreamPropertyLatency:
                v.u = 0;
                break;
            case kAudioStreamPropertyVirtualFormat:
            case kAudioStreamPropertyPhysicalFormat:
                v.format = stream_format();
                size = sizeof(v.format);
                break;
            case kAudioStreamPropertyAvailableVirtualFormats:
            case kAudioStreamPropertyAvailablePhysicalFormats:
                list = true;
                v.ranged.mFormat = stream_format();
                v.ranged.mSampleRateRange = (AudioValueRange){ (Float64)NVGPU_AUDIO_RATE, (Float64)NVGPU_AUDIO_RATE };
                size = sizeof(v.ranged);
                break;
            default:
                return -1;
        }
    }

done:
    if (text) size = sizeof(v.s);
    if (!out) return (int64_t)size;
    if (room < size) {
        if (text_owned && v.s) CFRelease(v.s);
        if (!list) return -2;
        size = 0;
    } else if (text && v.s && !text_owned) {
        CFRetain(v.s);
    }
    memcpy(out, &v, size);
    return (int64_t)size;
}

static Boolean hal_has_property(AudioServerPlugInDriverRef d, AudioObjectID object, pid_t p,
                                const AudioObjectPropertyAddress *a) {
    (void)d;
    (void)p;
    return a && prop_value(object, a, 0, NULL) >= 0;
}

static OSStatus hal_is_property_settable(AudioServerPlugInDriverRef d, AudioObjectID object, pid_t p,
                                         const AudioObjectPropertyAddress *a, Boolean *out) {
    if (!out || !hal_has_property(d, object, p, a)) return kAudioHardwareUnknownPropertyError;
    *out = (object == kObjDevice && a->mSelector == kAudioDevicePropertyNominalSampleRate) ||
           (object == kObjStream && (a->mSelector == kAudioStreamPropertyVirtualFormat ||
                                     a->mSelector == kAudioStreamPropertyPhysicalFormat ||
                                     a->mSelector == kAudioStreamPropertyIsActive));
    return kAudioHardwareNoError;
}

static OSStatus hal_get_property_data_size(AudioServerPlugInDriverRef d, AudioObjectID object, pid_t p,
                                           const AudioObjectPropertyAddress *a, UInt32 qs, const void *q, UInt32 *out) {
    (void)d;
    (void)p;
    (void)qs;
    (void)q;
    const int64_t n = (a && out) ? prop_value(object, a, 0, NULL) : -1;
    if (n < 0) return kAudioHardwareUnknownPropertyError;
    *out = (UInt32)n;
    return kAudioHardwareNoError;
}

static OSStatus hal_get_property_data(AudioServerPlugInDriverRef d, AudioObjectID object, pid_t p,
                                      const AudioObjectPropertyAddress *a, UInt32 qs, const void *q,
                                      UInt32 room, UInt32 *size, void *out) {
    (void)d;
    (void)p;
    if (!a || !size || !out) return kAudioHardwareIllegalOperationError;
    if (object == kObjPlugIn && a->mSelector == kAudioPlugInPropertyTranslateUIDToDevice) {
        if (qs != sizeof(CFStringRef) || !q || room < sizeof(AudioObjectID)) {
            return kAudioHardwareBadPropertySizeError;
        }
        const bool match = CFEqual(*(const CFStringRef *)q, CFSTR(NVGPU_AUDIO_DEVICE_UID)) && is_device_present();
        *(AudioObjectID *)out = match ? kObjDevice : kAudioObjectUnknown;
        *size = sizeof(AudioObjectID);
        return kAudioHardwareNoError;
    }
    const int64_t n = prop_value(object, a, room, out);
    if (n < 0) return (n == -2) ? kAudioHardwareBadPropertySizeError : kAudioHardwareUnknownPropertyError;
    *size = (UInt32)n;
    return kAudioHardwareNoError;
}

static OSStatus hal_set_property_data(AudioServerPlugInDriverRef d, AudioObjectID object, pid_t p,
                                      const AudioObjectPropertyAddress *a, UInt32 qs, const void *q,
                                      UInt32 size, const void *in) {
    (void)qs;
    (void)q;
    Boolean can = false;
    if (hal_is_property_settable(d, object, p, a, &can) != kAudioHardwareNoError || !can || !in) {
        return kAudioHardwareUnknownPropertyError;
    }
    if (a->mSelector == kAudioDevicePropertyNominalSampleRate) {
        return (size == sizeof(Float64) && *(const Float64 *)in == (Float64)NVGPU_AUDIO_RATE)
             ? kAudioHardwareNoError
             : kAudioHardwareIllegalOperationError;
    }
    if (a->mSelector == kAudioStreamPropertyIsActive) {
        return kAudioHardwareNoError;
    }
    const AudioStreamBasicDescription *f = (const AudioStreamBasicDescription *)in;
    const AudioStreamBasicDescription mine = stream_format();
    return (size == sizeof(*f) &&
            f->mSampleRate == mine.mSampleRate &&
            f->mFormatID == mine.mFormatID &&
            f->mChannelsPerFrame == 2 &&
            f->mBitsPerChannel == 32)
         ? kAudioHardwareNoError
         : kAudioDeviceUnsupportedFormatError;
}

static OSStatus hal_start_io(AudioServerPlugInDriverRef d, AudioObjectID device, UInt32 client) {
    (void)d;
    (void)client;
    if (device != kObjDevice || !is_device_present()) return kAudioHardwareBadObjectError;
    NVGPUAudioShm *s = atomic_load_explicit(&g_shm, memory_order_acquire);
    if (!s) return kAudioHardwareNotRunningError;

    unsigned prev = atomic_fetch_add_explicit(&g_running, 1U, memory_order_acq_rel);
    __atomic_fetch_add(&s->io_active_clients, 1U, __ATOMIC_ACQ_REL);
    if (prev == 0) {
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            const AudioObjectPropertySelector sel = kAudioDevicePropertyDeviceIsRunning;
            notify_props_changed(kObjDevice, 1, &sel);
        });
    }
    return kAudioHardwareNoError;
}

static OSStatus hal_stop_io(AudioServerPlugInDriverRef d, AudioObjectID device, UInt32 client) {
    (void)d;
    (void)client;
    if (device != kObjDevice) return kAudioHardwareBadObjectError;
    NVGPUAudioShm *s = atomic_load_explicit(&g_shm, memory_order_acquire);

    unsigned cur = atomic_load_explicit(&g_running, memory_order_acquire);
    while (cur > 0 && !atomic_compare_exchange_weak_explicit(&g_running, &cur, cur - 1U,
                                                             memory_order_acq_rel, memory_order_acquire)) {
    }
    if (s) {
        uint32_t sc = __atomic_load_n(&s->io_active_clients, __ATOMIC_ACQUIRE);
        while (sc > 0 && !__atomic_compare_exchange_n(&s->io_active_clients, &sc, sc - 1U,
                                                      true, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
        }
    }
    if (cur == 1) {
        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            const AudioObjectPropertySelector sel = kAudioDevicePropertyDeviceIsRunning;
            notify_props_changed(kObjDevice, 1, &sel);
        });
    }
    return kAudioHardwareNoError;
}

static OSStatus hal_get_zero_timestamp(AudioServerPlugInDriverRef d, AudioObjectID device, UInt32 client,
                                       Float64 *frame, UInt64 *time, UInt64 *seed) {
    (void)d;
    (void)client;
    const NVGPUAudioShm *s = atomic_load_explicit(&g_shm, memory_order_acquire);
    if (device != kObjDevice || !s || !frame || !time || !seed) return kAudioHardwareBadObjectError;

    for (unsigned spin = 0; spin < 64; ++spin) {
        const uint32_t seq = __atomic_load_n(&s->sequence, __ATOMIC_ACQUIRE);
        const uint64_t zf = __atomic_load_n(&s->zero_frame, __ATOMIC_RELAXED);
        const uint64_t zt = __atomic_load_n(&s->zero_time, __ATOMIC_RELAXED);
        const uint32_t sd = __atomic_load_n(&s->seed, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if ((seq & 1U) == 0U && __atomic_load_n(&s->sequence, __ATOMIC_RELAXED) == seq && zt != 0ULL) {
            *frame = (Float64)zf;
            *time = zt;
            *seed = (UInt64)(sd ? sd : 1U);
            return kAudioHardwareNoError;
        }
    }

    *frame = 0.0;
    *time = mach_absolute_time();
    *seed = 1ULL;
    return kAudioHardwareNoError;
}

static OSStatus hal_will_do_io(AudioServerPlugInDriverRef d, AudioObjectID device, UInt32 client,
                               UInt32 operation, Boolean *will, Boolean *in_place) {
    (void)d;
    (void)client;
    if (device != kObjDevice) return kAudioHardwareBadObjectError;
    if (will) *will = (operation == kAudioServerPlugInIOOperationWriteMix);
    if (in_place) *in_place = true;
    return kAudioHardwareNoError;
}

static OSStatus hal_io_nop(AudioServerPlugInDriverRef d, AudioObjectID device, UInt32 client,
                           UInt32 operation, UInt32 frames, const AudioServerPlugInIOCycleInfo *cycle) {
    (void)d;
    (void)device;
    (void)client;
    (void)operation;
    (void)frames;
    (void)cycle;
    return kAudioHardwareNoError;
}

static OSStatus hal_do_io(AudioServerPlugInDriverRef d, AudioObjectID device, AudioObjectID stream,
                          UInt32 client, UInt32 operation, UInt32 frames,
                          const AudioServerPlugInIOCycleInfo *cycle, void *main_buf, void *sec_buf) {
    (void)d;
    (void)client;
    (void)sec_buf;
    NVGPUAudioShm *s = atomic_load_explicit(&g_shm, memory_order_acquire);
    if (device != kObjDevice || stream != kObjStream) return kAudioHardwareBadObjectError;
    if (operation != kAudioServerPlugInIOOperationWriteMix || !s || !main_buf || !cycle ||
        frames > NVGPU_AUDIO_FRAMES / 2U) {
        return kAudioHardwareNoError;
    }

    const uint64_t first = (uint64_t)cycle->mOutputTime.mSampleTime;
    const uint64_t consumed = __atomic_load_n(&s->consumed_frame, __ATOMIC_ACQUIRE);
    const float *in = (const float *)main_buf;
    for (UInt32 i = 0; i < frames; ++i) {
        if (first + i < consumed) continue;
        const uint32_t idx = (uint32_t)((first + i) % NVGPU_AUDIO_FRAMES) * 2U;
        s->ring[idx]     = in[2U * i];
        s->ring[idx + 1] = in[2U * i + 1U];
    }
    return kAudioHardwareNoError;
}

static AudioServerPlugInDriverInterface g_interface;
static AudioServerPlugInDriverInterface *g_driver_ptr = &g_interface;

static HRESULT hal_query_interface(void *self, REFIID iid, LPVOID *out) {
    CFUUIDRef asked = CFUUIDCreateFromUUIDBytes(NULL, iid);
    if (!asked) return E_NOINTERFACE;
    const bool known = CFEqual(asked, IUnknownUUID) || CFEqual(asked, kAudioServerPlugInDriverInterfaceUUID);
    CFRelease(asked);
    if (!out || !known) return E_NOINTERFACE;
    *out = self;
    return S_OK;
}

static ULONG hal_ref(void *self) {
    (void)self;
    return 1;
}

static OSStatus hal_initialize(AudioServerPlugInDriverRef d, AudioServerPlugInHostRef host) {
    (void)d;
    g_host = host;
    g_queue = dispatch_queue_create("com.local.nvgpu.audio.hal", DISPATCH_QUEUE_SERIAL);

    CFNotificationCenterAddObserver(
        CFNotificationCenterGetDistributedCenter(),
        NULL,
        on_distributed_notify,
        CFSTR(NVGPU_AUDIO_NOTIFY_KEY),
        NULL,
        CFNotificationSuspensionBehaviorDeliverImmediately);

    g_timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, g_queue);
    dispatch_source_set_timer(g_timer, DISPATCH_TIME_NOW, 500ULL * NSEC_PER_MSEC, 100ULL * NSEC_PER_MSEC);
    dispatch_source_set_event_handler(g_timer, ^{
        poll_shm_on_queue();
    });
    dispatch_resume(g_timer);
    return kAudioHardwareNoError;
}

static OSStatus hal_create_device(AudioServerPlugInDriverRef d, CFDictionaryRef desc,
                                  const AudioServerPlugInClientInfo *client, AudioObjectID *out) {
    (void)d;
    (void)desc;
    (void)client;
    (void)out;
    return kAudioHardwareUnsupportedOperationError;
}

static OSStatus hal_destroy_device(AudioServerPlugInDriverRef d, AudioObjectID device) {
    (void)d;
    (void)device;
    return kAudioHardwareUnsupportedOperationError;
}

static OSStatus hal_client_op(AudioServerPlugInDriverRef d, AudioObjectID device,
                              const AudioServerPlugInClientInfo *client) {
    (void)d;
    (void)client;
    return (device == kObjDevice) ? kAudioHardwareNoError : kAudioHardwareBadObjectError;
}

static OSStatus hal_config_op(AudioServerPlugInDriverRef d, AudioObjectID device, UInt64 action, void *info) {
    (void)d;
    (void)action;
    (void)info;
    return (device == kObjDevice) ? kAudioHardwareNoError : kAudioHardwareBadObjectError;
}

__attribute__((visibility("default")))
void *nvgpu_audio_plugin_create(CFAllocatorRef allocator, CFUUIDRef requested_type) {
    (void)allocator;
    if (!requested_type || !CFEqual(requested_type, kAudioServerPlugInTypeUUID)) {
        return NULL;
    }
    g_interface = (AudioServerPlugInDriverInterface){
        NULL,
        hal_query_interface,
        hal_ref,
        hal_ref,
        hal_initialize,
        hal_create_device,
        hal_destroy_device,
        hal_client_op,
        hal_client_op,
        hal_config_op,
        hal_config_op,
        hal_has_property,
        hal_is_property_settable,
        hal_get_property_data_size,
        hal_get_property_data,
        hal_set_property_data,
        hal_start_io,
        hal_stop_io,
        hal_get_zero_timestamp,
        hal_will_do_io,
        hal_io_nop,
        hal_do_io,
        hal_io_nop
    };
    return &g_driver_ptr;
}
