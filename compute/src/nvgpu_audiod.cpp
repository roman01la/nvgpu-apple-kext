/* SPDX-License-Identifier: MIT */
/*
 * nvgpu_audiod.cpp — NVIDIA Blackwell PCIe Function .1 HDA Audio Daemon
 *
 * Bridges macOS CoreAudio (`NVGPUAudio.driver` over `/nvgpu_audio_v1`) to the
 * NVIDIA eGPU High Definition Audio controller (`NVGPUHDADriver`, PCI class
 * 0x040300, e.g. `0x10de:0x2f80` on RTX 5070 GB205) for 48 kHz stereo PCM audio
 * over DisplayPort and HDMI.
 *
 * HDA 1.0a CORB/RIRB/BDL & clock-tracking logic adapted from MIT-licensed
 * Windfall reference (`amdgpu/hda.hpp`, `amdgpu/sound_ring.hpp`).
 */

#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <mach/mach_time.h>
#include <mach/thread_policy.h>
#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>

#include "nvgpu_audio_shm.h"
#include "nvgpu_shared.h"

namespace {

static void dma_cache_clean(const volatile void *p, uint32_t bytes) {
    if (!p || bytes == 0) return;
#if defined(__aarch64__)
    const uintptr_t end = reinterpret_cast<uintptr_t>(p) + bytes;
    for (uintptr_t a = reinterpret_cast<uintptr_t>(p) & ~uintptr_t(63U); a < end; a += 64U) {
        __asm__ volatile("dc civac, %0" ::"r"(a) : "memory");
    }
    __asm__ volatile("dsb sy" ::: "memory");
#else
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

static void post_audio_changed_notification(void) {
    CFNotificationCenterPostNotificationWithOptions(
        CFNotificationCenterGetDistributedCenter(),
        CFSTR(NVGPU_AUDIO_NOTIFY_KEY),
        nullptr,
        nullptr,
        kCFNotificationDeliverImmediately | kCFNotificationPostToAllSessions);
}

/* =========================================================================
 * Intel HDA 1.0a + NVIDIA HDMI/DP Codec Controller
 * ========================================================================= */
struct HdaBus {
    volatile uint8_t *regs;
    volatile uint8_t *ram;
    uint64_t bus_iova;
};

class NvidiaHda {
public:
    static constexpr uint32_t kFrames = NVGPU_AUDIO_FRAMES;
    static constexpr uint32_t kFrameBytes = 4U; /* 16-bit stereo */
    static constexpr uint32_t kRingBytes = kFrames * kFrameBytes;
    static constexpr uint32_t kRamBytes = kRingBytes + 0x2000U;

    struct OutputPin {
        uint32_t pin;
        uint32_t converter;
        uint32_t choice;
        bool amplifier;
    };

    explicit NvidiaHda(const HdaBus &b, bool verbose = false)
        : bus_(b), verbose_(verbose) {}

    bool open() {
        const uint16_t cap = r16(kGcap);
        if (cap == 0xffffU) return fail("HDA controller BAR0 returned 0xffff");
        w32(kGctl, r32(kGctl) & ~1U);
        if (!wait([&] { return (r32(kGctl) & 1U) == 0U; })) return fail("HDA controller failed to enter reset");
        usleep(200);
        w32(kGctl, r32(kGctl) | 1U);
        if (!wait([&] { return (r32(kGctl) & 1U) != 0U; })) return fail("HDA controller failed to exit reset");
        usleep(2000);

        const uint16_t codecs = r16(kStatests);
        if (!codecs) return fail("HDA controller reported STATESTS=0 (no codec)");
        codec_ = static_cast<uint32_t>(__builtin_ctz(codecs));
        if ((cap >> 12) == 0U) return fail("HDA controller has no output streams");
        const uint32_t num_iss = (cap >> 8) & 0xfU;
        stream_ = 0x80U + 0x20U * num_iss;
        w32(kIntctl, 0U);
        start_rings();
        return find_outputs();
    }

    uint32_t output_count() const { return count_; }
    const OutputPin &output_at(uint32_t idx) const { return outputs_[idx]; }
    uint32_t vendor_device() const { return vendor_device_; }

    uint32_t pin_sense(uint32_t idx) {
        if (idx >= count_) return 0;
        return verb(outputs_[idx].pin, 0xf09U, 0U);
    }

    int find_active_monitor() {
        int fallback_pd = -1;
        for (uint32_t i = 0; i < count_; ++i) {
            const uint32_t sense = verb(outputs_[i].pin, 0xf09U, 0U);
            if (gone_) return -1;
            const bool pd  = (sense >> 31) != 0U;
            const bool eld_valid = ((sense >> 30) & 1U) != 0U;
            if (pd && eld_valid) return static_cast<int>(i);
            if (pd && fallback_pd < 0) fallback_pd = static_cast<int>(i);
        }
        return fallback_pd;
    }

    void read_monitor_info(int idx, char *out_name, size_t out_cap, bool &is_dp) {
        if (idx < 0 || static_cast<uint32_t>(idx) >= count_ || !out_name || out_cap == 0) return;
        const uint32_t pin = outputs_[idx].pin;
        const uint32_t port_byte = eld_byte(pin, 5U);
        is_dp = ((port_byte >> 2) & 3U) == 1U;

        const uint32_t mnl = eld_byte(pin, 4U) & 0x1fU;
        uint32_t pos = 0;
        for (uint32_t i = 0; i < mnl && (pos + 1) < out_cap && i < 31U; ++i) {
            const uint32_t c = eld_byte(pin, 20U + i);
            if (c == 0) break;
            out_name[pos++] = (c >= 0x20U && c <= 0x7eU) ? static_cast<char>(c) : '?';
        }
        /* Trim trailing whitespace */
        while (pos > 0 && out_name[pos - 1] == ' ') --pos;
        out_name[pos] = '\0';
        if (pos == 0) {
            snprintf(out_name, out_cap, "NVIDIA %s", is_dp ? "DisplayPort" : "HDMI");
        }
    }

    bool start_stream(int idx) {
        if (idx < 0 || static_cast<uint32_t>(idx) >= count_) return false;
        const OutputPin &o = outputs_[idx];
        stop_stream();

        w8(stream_, static_cast<uint8_t>(r8(stream_) | 1U)); /* SRST */
        if (!wait([&] { return (r8(stream_) & 1U) != 0U; })) return fail("stream SRST set timed out");
        w8(stream_, static_cast<uint8_t>(r8(stream_) & ~1U));
        if (!wait([&] { return (r8(stream_) & 1U) == 0U; })) return fail("stream SRST clear timed out");

        for (uint32_t i = 0; i < kParts; ++i) {
            const uint64_t seg_iova = bus_.bus_iova + i * (kRingBytes / kParts);
            put32(kBdl + 16U * i + 0U,  static_cast<uint32_t>(seg_iova));
            put32(kBdl + 16U * i + 4U,  static_cast<uint32_t>(seg_iova >> 32));
            put32(kBdl + 16U * i + 8U,  kRingBytes / kParts);
            put32(kBdl + 16U * i + 12U, 0U);
        }
        dma_cache_clean(bus_.ram, kRingBytes + 16U * kParts);

        w8(stream_ + 3U, 0x1cU); /* clear SDSTS */
        const uint32_t stripe_cap = parameter(o.converter, 9U) & 0x20U;
        const uint32_t lines = stripe_cap ? ((r16(kGcap) >> 1) & 3U) : 0U;
        w8(stream_ + 2U, static_cast<uint8_t>((kTag << 4) | lines));
        verb(o.converter, 0x724U, lines);
        w32(stream_ + 8U, kRingBytes);       /* SDCBL */
        w16(stream_ + 12U, kParts - 1U);     /* SDLVI */
        w16(stream_ + 18U, kFormat);         /* SDFMT: 48 kHz, 16-bit, 2ch */
        w32(stream_ + 24U, static_cast<uint32_t>(bus_.bus_iova + kBdl));
        w32(stream_ + 28U, static_cast<uint32_t>((bus_.bus_iova + kBdl) >> 32));

        connect_output(o);
        if (gone_) return false;
        w8(stream_, static_cast<uint8_t>(r8(stream_) | 2U)); /* RUN */
        playing_ = &o;
        return true;
    }

    void keep_alive() {
        if (!playing_) return;
        const bool conv_ok = (verb(playing_->converter, 0xf06U, 0U) == (kTag << 4));
        const bool pin_ok  = ((verb(playing_->pin, 0xf07U, 0U) & 0x40U) != 0U);
        if ((!conv_ok || !pin_ok) && !gone_) {
            if (verbose_) fprintf(stderr, "[nvgpu-audiod] restoring converter/pin stream binding\n");
            connect_output(*playing_);
        }
    }

    void stop_stream() {
        w8(stream_, static_cast<uint8_t>(r8(stream_) & ~2U));
        wait([&] { return (r8(stream_) & 2U) == 0U; });
        if (playing_) verb(playing_->converter, 0x706U, 0U);
        playing_ = nullptr;
    }

    uint32_t position_frames() const {
        return (r32(stream_ + 4U) / kFrameBytes) % kFrames;
    }

    volatile int16_t *pcm_ring() const {
        return reinterpret_cast<volatile int16_t *>(bus_.ram);
    }

    void flush_written(uint64_t from, uint64_t to) const {
        if (to <= from) return;
        if (to - from >= kFrames) {
            dma_cache_clean(bus_.ram, kRingBytes);
            return;
        }
        const uint32_t a = static_cast<uint32_t>(from % kFrames);
        const uint32_t b = static_cast<uint32_t>(to % kFrames);
        if (a > b) {
            dma_cache_clean(bus_.ram + a * kFrameBytes, (kFrames - a) * kFrameBytes);
            if (b > 0) dma_cache_clean(bus_.ram, b * kFrameBytes);
        } else if (b > a) {
            dma_cache_clean(bus_.ram + a * kFrameBytes, (b - a) * kFrameBytes);
        }
    }

    bool lost() const { return gone_; }

private:
    static constexpr uint32_t kGcap = 0x00U, kGctl = 0x08U, kStatests = 0x0eU, kIntctl = 0x20U;
    static constexpr uint32_t kCorbLow = 0x40U, kCorbWp = 0x48U, kCorbRp = 0x4aU, kCorbCtl = 0x4cU, kCorbSize = 0x4eU;
    static constexpr uint32_t kRirbLow = 0x50U, kRirbWp = 0x58U, kRirbCount = 0x5aU, kRirbCtl = 0x5cU, kRirbSts = 0x5dU, kRirbSize = 0x5eU;
    static constexpr uint32_t kBdl = kRingBytes, kCorb = kRingBytes + 0x800U, kRirb = kRingBytes + 0x1000U;
    static constexpr uint32_t kParts = 4U, kTag = 1U, kFormat = 0x0011U; /* 48 kHz, 16-bit, stereo */

    HdaBus bus_;
    bool verbose_ = false;
    uint32_t codec_ = 0;
    uint32_t stream_ = 0x80U;
    uint32_t count_ = 0;
    uint32_t asked_ = 0;
    uint32_t vendor_device_ = 0;
    OutputPin outputs_[8] = {};
    const OutputPin *playing_ = nullptr;
    bool gone_ = false;

    uint8_t r8(uint32_t r) const { return bus_.regs[r]; }
    uint16_t r16(uint32_t r) const { return *reinterpret_cast<volatile uint16_t *>(bus_.regs + r); }
    uint32_t r32(uint32_t r) const { return *reinterpret_cast<volatile uint32_t *>(bus_.regs + r); }
    void w8(uint32_t r, uint8_t v) { bus_.regs[r] = v; }
    void w16(uint32_t r, uint16_t v) { *reinterpret_cast<volatile uint16_t *>(bus_.regs + r) = v; }
    void w32(uint32_t r, uint32_t v) { *reinterpret_cast<volatile uint32_t *>(bus_.regs + r) = v; }
    void put32(uint32_t off, uint32_t v) { *reinterpret_cast<volatile uint32_t *>(bus_.ram + off) = v; }
    uint32_t get32(uint32_t off) const { return *reinterpret_cast<volatile uint32_t *>(bus_.ram + off); }

    template <class Pred>
    bool wait(Pred done) {
        for (unsigned i = 0; i < 1000U; ++i) {
            if (done()) return true;
            usleep(20);
        }
        return false;
    }

    bool fail(const char *msg) {
        fprintf(stderr, "[nvgpu-audiod] %s\n", msg);
        gone_ = true;
        return false;
    }

    void start_rings() {
        w8(kCorbCtl, 0);
        w8(kRirbCtl, 0);
        wait([&] { return !(r8(kCorbCtl) & 2U) && !(r8(kRirbCtl) & 2U); });

        w32(kCorbLow,     static_cast<uint32_t>(bus_.bus_iova + kCorb));
        w32(kCorbLow + 4, static_cast<uint32_t>((bus_.bus_iova + kCorb) >> 32));
        w32(kRirbLow,     static_cast<uint32_t>(bus_.bus_iova + kRirb));
        w32(kRirbLow + 4, static_cast<uint32_t>((bus_.bus_iova + kRirb) >> 32));
        w8(kCorbSize, 2U);
        w8(kRirbSize, 2U);
        w16(kCorbWp, 0U);
        w16(kCorbRp, 0x8000U);
        wait([&] { return (r16(kCorbRp) & 0x8000U) != 0U; });
        w16(kCorbRp, 0U);
        wait([&] { return (r16(kCorbRp) & 0x8000U) == 0U; });
        w16(kRirbWp, 0x8000U);
        w16(kRirbCount, 255U);
        w8(kRirbCtl, 3U);
        w8(kCorbCtl, 2U);
        asked_ = 0;
        gone_ = false;
        playing_ = nullptr;
    }

    uint32_t verb(uint32_t node, uint32_t id, uint32_t payload) {
        if (gone_) return 0;
        const uint32_t next = (asked_ + 1U) & 255U;
        const uint32_t cmd = (codec_ << 28) | (node << 20) | ((id > 15U) ? (id << 8) : (id << 16)) | payload;
        put32(kCorb + 4U * next, cmd);
        const uint32_t ans = kRirb + 8U * next;
        put32(ans + 4U, ~0U);
        dma_cache_clean(bus_.ram + ans, 8U);
        dma_cache_clean(bus_.ram + kCorb + 4U * next, 4U);
        w16(kCorbWp, static_cast<uint16_t>(next));

        const bool ok = wait([&] {
            if (r8(kRirbSts) & 5U) w8(kRirbSts, 5U);
            if ((r16(kRirbWp) & 255U) != next) return false;
            dma_cache_clean(bus_.ram + ans, 8U);
            return get32(ans + 4U) != ~0U;
        });
        if (!ok) {
            fprintf(stderr,
                    "[nvgpu-audiod] codec timeout cmd=%u (nid=%u verb=0x%x pay=0x%x) CORB=%u/%u RIRB=%u GCTL=0x%x IOVA=0x%llx\n",
                    next, node, id, payload, r16(kCorbRp), r16(kCorbWp), r16(kRirbWp), r32(kGctl),
                    static_cast<unsigned long long>(bus_.bus_iova));
            fail("HDA codec stopped responding");
            return 0;
        }
        asked_ = next;
        return get32(ans);
    }

    uint32_t parameter(uint32_t node, uint32_t which) {
        return verb(node, 0xf00U, which);
    }

    uint32_t eld_byte(uint32_t pin, uint32_t offset) {
        const uint32_t v = verb(pin, 0xf2fU, offset);
        return (v >> 31) ? (v & 0xffU) : 0U;
    }

    void write_audio_infoframe(const OutputPin &o) {
        const bool is_dp = ((eld_byte(o.pin, 5U) >> 2) & 3U) == 1U;
        /* NVIDIA HDA codecs require the checksum byte in byte[3] on both HDMI and DP */
        const uint8_t hdmi_if[14] = { 0x84, 0x01, 0x0a, 0x70, 0x01 };
        const uint8_t dp_if[14]   = { 0x84, 0x1b, 0x44, 0x1c, 0x01 };
        verb(o.converter, 0x72dU, 1U);     /* 2 channels (count - 1) */
        verb(o.pin, 0x734U, 0x00U);        /* slot 0 -> channel 0 (FL) */
        verb(o.pin, 0x734U, 0x11U);        /* slot 1 -> channel 1 (FR) */
        verb(o.pin, 0x730U, 0x00U);        /* DIP index 0, byte 0 */
        verb(o.pin, 0x732U, 0x00U);        /* stop DIP transmit during update */
        for (uint32_t i = 0; i < sizeof(hdmi_if); ++i) {
            verb(o.pin, 0x731U, is_dp ? dp_if[i] : hdmi_if[i]);
        }
        verb(o.pin, 0x730U, 0x00U);
        verb(o.pin, 0x732U, 0xc0U);        /* transmit every frame */
    }

    void connect_output(const OutputPin &o) {
        verb(o.pin, 0x705U, 0U);           /* power state D0 */
        verb(o.converter, 0x705U, 0U);     /* power state D0 */
        verb(o.pin, 0x701U, o.choice);     /* select converter */
        verb(o.converter, 0x2U, kFormat);  /* 48 kHz 16-bit stereo */
        verb(o.converter, 0x70dU, 1U);     /* digital converter enable */
        if (o.amplifier) {
            verb(o.pin, 0x3U, 0xb000U);    /* unmute output amp L+R */
        }
        write_audio_infoframe(o);
        verb(o.pin, 0x707U, 0x40U);        /* Pin Widget Control: OUT enable */
        verb(o.converter, 0x706U, kTag << 4); /* stream tag + channel 0 last */
    }

    bool find_outputs() {
        count_ = 0;
        vendor_device_ = parameter(0U, 0U);
        const uint32_t groups = parameter(0U, 4U);
        for (uint32_t g = (groups >> 16) & 0xffU, g_end = g + (groups & 0xffU); g < g_end && !gone_; ++g) {
            if ((parameter(g, 5U) & 0x7fU) != 1U) continue; /* Audio Function Group */
            verb(g, 0x705U, 0U); /* AFG power D0 */
            const uint32_t nodes = parameter(g, 4U);
            for (uint32_t n = (nodes >> 16) & 0xffU, n_end = n + (nodes & 0xffU); n < n_end && !gone_; ++n) {
                const uint32_t wcaps = parameter(n, 9U);
                const uint32_t wtype = (wcaps >> 20) & 0xfU;
                const bool is_digital = ((wcaps >> 9) & 1U) != 0U;
                if (wtype != 4U || !is_digital || count_ >= 8U) continue;
                const uint32_t clen_raw = parameter(n, 14U);
                const uint32_t clen = clen_raw & 0x7fU;
                if (clen == 0U || (clen_raw & 0x80U) != 0U) continue;
                uint32_t sel = (clen > 1U) ? (verb(n, 0xf01U, 0U) & 0xffU) : 0U;
                if (sel >= clen) sel = 0U;
                const uint32_t packed = verb(n, 0xf02U, sel & ~3U);
                const uint32_t conv_nid = (packed >> (8U * (sel & 3U))) & 0xffU;
                if (conv_nid == 0U) continue;
                outputs_[count_++] = OutputPin{
                    n,
                    conv_nid,
                    sel,
                    ((wcaps >> 2) & 1U) != 0U
                };
            }
        }
        if (!gone_ && count_ == 0U) {
            return fail("codec reported zero digital HDMI/DP pin widgets");
        }
        return !gone_;
    }
};

/* =========================================================================
 * Real-time Clock Tracker & Float32 -> Int16 Ring Feeder
 * ========================================================================= */
class AudioClockFeeder {
public:
    void start(NVGPUAudioShm &shm, double ticks_per_sec, uint64_t now_ticks) {
        shm_ = &shm;
        nominal_ = ticks_per_sec / static_cast<double>(NVGPU_AUDIO_RATE);
        per_frame_ = nominal_;
        last_pos_ = 0;
        played_ = 0;
        copied_ = 0;
        last_time_ = now_ticks;
        moved_time_ = now_ticks;
        zero_ticks_ = static_cast<double>(now_ticks);
        zero_frame_ = 0;
        __atomic_store_n(&shm.consumed_frame, 0ULL, __ATOMIC_RELEASE);
        publish(true);
    }

    bool tick(uint32_t hw_pos, uint64_t now_ticks, volatile int16_t *hw_ring) {
        uint64_t step = (hw_pos + NVGPU_AUDIO_FRAMES - last_pos_) % NVGPU_AUDIO_FRAMES;
        const double due = static_cast<double>(now_ticks - last_time_) / nominal_;
        if (due > NVGPU_AUDIO_FRAMES / 2.0) {
            const double wraps = std::max(0.0, std::round((due - static_cast<double>(step)) / NVGPU_AUDIO_FRAMES));
            step += static_cast<uint64_t>(wraps) * NVGPU_AUDIO_FRAMES;
        }
        last_pos_ = hw_pos;
        last_time_ = now_ticks;
        if (step > 0) moved_time_ = now_ticks;
        played_ += step;
        copy_samples(hw_ring);
        if (step > 0 && (played_ - zero_frame_) >= NVGPU_AUDIO_FRAMES) {
            follow_clock(now_ticks);
        }
        return static_cast<double>(now_ticks - moved_time_) < (nominal_ * NVGPU_AUDIO_RATE * 3.0);
    }

    uint64_t frames_played() const { return played_; }
    uint64_t frames_written() const { return copied_; }

private:
    NVGPUAudioShm *shm_ = nullptr;
    double nominal_ = 0.0;
    double per_frame_ = 0.0;
    double zero_ticks_ = 0.0;
    uint32_t last_pos_ = 0;
    uint64_t played_ = 0;
    uint64_t copied_ = 0;
    uint64_t zero_frame_ = 0;
    uint64_t last_time_ = 0;
    uint64_t moved_time_ = 0;

    void copy_samples(volatile int16_t *hw_ring) {
        const uint64_t end = played_ + NVGPU_AUDIO_LEAD;
        if (copied_ < played_) copied_ = played_;
        for (; copied_ < end; ++copied_) {
            const uint32_t idx = static_cast<uint32_t>(copied_ % NVGPU_AUDIO_FRAMES) * 2U;
            for (uint32_t c = 0; c < 2U; ++c) {
                const float v = shm_->ring[idx + c];
                const float clamped = (v == v) ? std::fmin(std::fmax(v, -1.0f), 1.0f) : 0.0f;
                hw_ring[idx + c] = static_cast<int16_t>(std::lrintf(clamped * 32767.0f));
                shm_->ring[idx + c] = 0.0f;
            }
        }
        __atomic_store_n(&shm_->consumed_frame, copied_, __ATOMIC_RELEASE);
    }

    void follow_clock(uint64_t now_ticks) {
        const uint64_t wrap_frame = played_ - (played_ % NVGPU_AUDIO_FRAMES);
        const double seen = static_cast<double>(now_ticks) - static_cast<double>(played_ - wrap_frame) * per_frame_;
        const double guess = zero_ticks_ + static_cast<double>(wrap_frame - zero_frame_) * per_frame_;
        const double err = seen - guess;
        const bool jump = (std::fabs(err) > (nominal_ * NVGPU_AUDIO_RATE / 200.0)) && (zero_frame_ > 0);
        if (jump || zero_frame_ == 0) {
            zero_ticks_ = seen;
            per_frame_ = nominal_;
        } else {
            zero_ticks_ = guess + err / 8.0;
            per_frame_ += err / 64.0 / NVGPU_AUDIO_FRAMES;
            per_frame_ = std::fmin(std::fmax(per_frame_, nominal_ * 0.999), nominal_ * 1.001);
        }
        zero_frame_ = wrap_frame;
        publish(jump);
    }

    void publish(bool jump) {
        const uint32_t seq = shm_->sequence;
        __atomic_store_n(&shm_->sequence, seq + 1U, __ATOMIC_RELAXED);
        __atomic_thread_fence(__ATOMIC_RELEASE);
        __atomic_store_n(&shm_->zero_frame, zero_frame_, __ATOMIC_RELAXED);
        __atomic_store_n(&shm_->zero_time, static_cast<uint64_t>(zero_ticks_), __ATOMIC_RELAXED);
        if (jump || shm_->seed == 0U) {
            __atomic_store_n(&shm_->seed, shm_->seed + 1U, __ATOMIC_RELAXED);
        }
        __atomic_store_n(&shm_->sequence, seq + 2U, __ATOMIC_RELEASE);
    }
};

/* =========================================================================
 * IOKit PCIe Discovery & Status Reporting
 * ========================================================================= */
struct PciHdaPresence {
    bool found = false;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint32_t class_code = 0;
    char name[64] = {};
};

static uint32_t cfdata_u32_le(CFTypeRef ref) {
    if (!ref || CFGetTypeID(ref) != CFDataGetTypeID()) return 0;
    CFDataRef d = static_cast<CFDataRef>(ref);
    const CFIndex len = CFDataGetLength(d);
    uint32_t val = 0;
    if (len > 0) {
        memcpy(&val, CFDataGetBytePtr(d), std::min<size_t>(sizeof(val), static_cast<size_t>(len)));
    }
    return val;
}

static PciHdaPresence find_nvidia_hda_in_ioreg() {
    PciHdaPresence res;
    io_iterator_t iter = IO_OBJECT_NULL;
    if (IOServiceGetMatchingServices(kIOMainPortDefault, IOServiceMatching("IOPCIDevice"), &iter) != KERN_SUCCESS) {
        return res;
    }
    io_service_t svc;
    while ((svc = IOIteratorNext(iter)) != IO_OBJECT_NULL) {
        CFTypeRef vid_ref = IORegistryEntryCreateCFProperty(svc, CFSTR("vendor-id"), kCFAllocatorDefault, 0);
        CFTypeRef did_ref = IORegistryEntryCreateCFProperty(svc, CFSTR("device-id"), kCFAllocatorDefault, 0);
        CFTypeRef cls_ref = IORegistryEntryCreateCFProperty(svc, CFSTR("class-code"), kCFAllocatorDefault, 0);
        const uint32_t vid = cfdata_u32_le(vid_ref) & 0xffffU;
        const uint32_t did = cfdata_u32_le(did_ref) & 0xffffU;
        const uint32_t cls = cfdata_u32_le(cls_ref) & 0xffffffU;
        if (vid_ref) CFRelease(vid_ref);
        if (did_ref) CFRelease(did_ref);
        if (cls_ref) CFRelease(cls_ref);

        if (vid == 0x10deU && (cls & 0xffff00U) == 0x040300U) {
            res.found = true;
            res.vendor_id = vid;
            res.device_id = did;
            res.class_code = cls;
            io_name_t nm = {};
            if (IORegistryEntryGetName(svc, nm) == KERN_SUCCESS) {
                snprintf(res.name, sizeof(res.name), "%s", nm);
            }
            IOObjectRelease(svc);
            break;
        }
        IOObjectRelease(svc);
    }
    IOObjectRelease(iter);
    return res;
}

static int run_status() {
    const PciHdaPresence pci = find_nvidia_hda_in_ioreg();
    printf("NVGPU HDMI / DisplayPort Audio Status\n");
    printf("  PCIe HDA Function (.1): ");
    if (pci.found) {
        printf("detected (%s, 0x%04x:0x%04x, class 0x%06x)\n",
               pci.name[0] ? pci.name : "IOPCIDevice", pci.vendor_id, pci.device_id, pci.class_code);
    } else {
        printf("not detected in IORegistry (eGPU unplugged?)\n");
    }

    io_service_t kext_svc = IOServiceGetMatchingService(kIOMainPortDefault,
                                                        IOServiceMatching(NVGPU_HDA_DRIVER_CLASS_NAME));
    printf("  NVGPUHDADriver Kext:    ");
    if (kext_svc != IO_OBJECT_NULL) {
        io_connect_t conn = IO_OBJECT_NULL;
        NVGPUHDAInfo info = {};
        size_t out_sz = sizeof(info);
        if (IOServiceOpen(kext_svc, mach_task_self(), 0, &conn) == KERN_SUCCESS &&
            IOConnectCallStructMethod(conn, kNVGPUHDAMethodGetInfo, nullptr, 0, &info, &out_sz) == KERN_SUCCESS) {
            printf("attached (%u:%u.%u, BAR0=0x%llxB, DART IOVA=0x%llx, owner=%s)\n",
                   info.pci_bus, info.pci_device, info.pci_function,
                   static_cast<unsigned long long>(info.reg_bytes),
                   static_cast<unsigned long long>(info.dma_bus_addr),
                   info.is_acquired ? "active" : "idle");
        } else {
            printf("attached\n");
        }
        if (conn != IO_OBJECT_NULL) IOServiceClose(conn);
        IOObjectRelease(kext_svc);
    } else if (pci.found) {
        printf("awaiting kext install/reboot (reinstall NVGPU.pkg & reboot to attach NVGPUHDADriver)\n");
    } else {
        printf("idle (waiting for eGPU)\n");
    }

    struct stat hal_st = {};
    const bool hal_installed = (stat("/Library/Audio/Plug-Ins/HAL/NVGPUAudio.driver/Contents/MacOS/NVGPUAudio", &hal_st) == 0);
    printf("  CoreAudio HAL Plug-In:  %s\n",
           hal_installed ? "installed (/Library/Audio/Plug-Ins/HAL/NVGPUAudio.driver)"
                         : "not installed (run `nvgpu sound on`)");

    int fd = shm_open(NVGPU_AUDIO_SHM_NAME, O_RDONLY, 0);
    printf("  nvgpu-audiod Feeder:    ");
    if (fd >= 0) {
        struct stat st = {};
        void *p = (fstat(fd, &st) == 0 && static_cast<size_t>(st.st_size) >= sizeof(NVGPUAudioShm))
                ? mmap(nullptr, sizeof(NVGPUAudioShm), PROT_READ, MAP_SHARED, fd, 0)
                : MAP_FAILED;
        close(fd);
        if (p != MAP_FAILED) {
            const auto *s = static_cast<const NVGPUAudioShm *>(p);
            const uint64_t hb = __atomic_load_n(&s->heartbeat_ns, __ATOMIC_ACQUIRE);
            const uint64_t now_ns = clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
            const bool alive = (s->magic == NVGPU_AUDIO_MAGIC && hb != 0 &&
                                ((now_ns >= hb && now_ns - hb <= 2500000000ULL) ||
                                 (hb > now_ns && hb - now_ns <= 2500000000ULL)));
            if (alive) {
                printf("running (pid %d) | sink: %s (%s) | active streams: %u | frames: %llu\n",
                       s->server_pid,
                       s->monitor_present ? s->monitor_name : "none",
                       s->monitor_present ? (s->is_displayport ? "DisplayPort" : "HDMI") : "waiting for ELD",
                       __atomic_load_n(&s->io_active_clients, __ATOMIC_RELAXED),
                       static_cast<unsigned long long>(__atomic_load_n(&s->consumed_frame, __ATOMIC_RELAXED)));
            } else {
                printf("stopped\n");
            }
            munmap(p, sizeof(NVGPUAudioShm));
        } else {
            printf("stopped\n");
        }
    } else {
        printf("stopped\n");
    }
    return 0;
}

/* =========================================================================
 * Daemon Controller
 * ========================================================================= */
class AudioDaemon {
public:
    explicit AudioDaemon(bool verbose) : verbose_(verbose) {
        mach_timebase_info_data_t tb = {};
        mach_timebase_info(&tb);
        ticks_per_sec_ = 1e9 * static_cast<double>(tb.denom) / static_cast<double>(tb.numer);
    }

    bool init_shm() {
        const mode_t old_umask = umask(0);
        int fd = shm_open(NVGPU_AUDIO_SHM_NAME, O_CREAT | O_RDWR, 0666);
        umask(old_umask);
        if (fd < 0) {
            perror("[nvgpu-audiod] shm_open");
            return false;
        }
        (void)fchmod(fd, 0666);
        if (ftruncate(fd, sizeof(NVGPUAudioShm)) != 0) {
            perror("[nvgpu-audiod] ftruncate");
            close(fd);
            return false;
        }
        void *p = mmap(nullptr, sizeof(NVGPUAudioShm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) {
            perror("[nvgpu-audiod] mmap");
            return false;
        }
        shm_ = static_cast<NVGPUAudioShm *>(p);
        memset(shm_->ring, 0, sizeof(shm_->ring));
        shm_->version = NVGPU_AUDIO_VERSION;
        shm_->server_pid = static_cast<int32_t>(getpid());
        shm_->monitor_present = 0;
        shm_->io_active_clients = 0;
        __atomic_store_n(&shm_->heartbeat_ns, clock_gettime_nsec_np(CLOCK_UPTIME_RAW), __ATOMIC_RELEASE);
        __atomic_store_n(&shm_->magic, NVGPU_AUDIO_MAGIC, __ATOMIC_RELEASE);
        post_audio_changed_notification();
        return true;
    }

    int probe_once() {
        if (!open_kext_client()) {
            const PciHdaPresence pci = find_nvidia_hda_in_ioreg();
            if (pci.found) {
                fprintf(stderr,
                        "[nvgpu-audiod] NVIDIA HDA PCIe device 0x%04x:0x%04x is present, "
                        "but NVGPUHDADriver is not loaded yet (install updated NVGPU.pkg and reboot).\n",
                        pci.vendor_id, pci.device_id);
            } else {
                fprintf(stderr, "[nvgpu-audiod] No NVIDIA HDA PCIe controller found.\n");
            }
            return 1;
        }

        NvidiaHda hda(HdaBus{regs_, ram_, info_.dma_bus_addr}, true);
        if (!hda.open()) {
            close_kext_client();
            return 1;
        }
        printf("[nvgpu-audiod] HDA codec 0x%08x opened (%u digital output pin(s)):\n",
               hda.vendor_device(), hda.output_count());
        for (uint32_t i = 0; i < hda.output_count(); ++i) {
            const auto &o = hda.output_at(i);
            const uint32_t sense = hda.pin_sense(i);
            char mname[64] = {};
            bool is_dp = false;
            if ((sense >> 31) != 0U) {
                hda.read_monitor_info(static_cast<int>(i), mname, sizeof(mname), is_dp);
            }
            printf("  [%u] pin=0x%02x -> conv=0x%02x (sel=%u, amp=%d) sense=0x%08x%s%s%s\n",
                   i, o.pin, o.converter, o.choice, o.amplifier ? 1 : 0, sense,
                   (sense >> 31) ? " [PD]" : "",
                   ((sense >> 30) & 1U) ? " [ELD]" : "",
                   mname[0] ? (std::string(" '") + mname + (is_dp ? "' (DP)" : "' (HDMI)")).c_str() : "");
        }
        close_kext_client();
        return 0;
    }

    void run() {
        fprintf(stderr, "[nvgpu-audiod] starting (pid=%d, shm=%s)\n",
                static_cast<int>(getpid()), NVGPU_AUDIO_SHM_NAME);

        dispatch_source_t timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, dispatch_get_main_queue());
        dispatch_source_set_timer(timer, DISPATCH_TIME_NOW, 500ULL * NSEC_PER_MSEC, 80ULL * NSEC_PER_MSEC);
        dispatch_source_set_event_handler(timer, ^{
            on_timer_tick();
        });
        dispatch_resume(timer);

        signal(SIGTERM, SIG_IGN);
        signal(SIGINT, SIG_IGN);
        dispatch_source_t sig_term = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, SIGTERM, 0, dispatch_get_main_queue());
        dispatch_source_t sig_int  = dispatch_source_create(DISPATCH_SOURCE_TYPE_SIGNAL, SIGINT,  0, dispatch_get_main_queue());
        auto clean_exit = ^{
            fprintf(stderr, "[nvgpu-audiod] shutting down cleanly\n");
            shutdown();
            exit(0);
        };
        dispatch_source_set_event_handler(sig_term, clean_exit);
        dispatch_source_set_event_handler(sig_int, clean_exit);
        dispatch_resume(sig_term);
        dispatch_resume(sig_int);

        dispatch_main();
    }

private:
    bool verbose_ = false;
    double ticks_per_sec_ = 0.0;
    NVGPUAudioShm *shm_ = nullptr;

    io_connect_t conn_ = IO_OBJECT_NULL;
    NVGPUHDAInfo info_ = {};
    mach_vm_address_t regs_addr_ = 0;
    mach_vm_size_t regs_size_ = 0;
    mach_vm_address_t ram_addr_ = 0;
    mach_vm_size_t ram_size_ = 0;
    volatile uint8_t *regs_ = nullptr;
    volatile uint8_t *ram_ = nullptr;

    NvidiaHda *hda_ = nullptr;
    bool hda_open_ = false;
    AudioClockFeeder clock_;

    uint64_t tick_counter_ = 0;
    uint32_t retry_cooldown_ = 0;
    uint32_t absent_ticks_ = 0;
    int active_output_ = -1;
    bool active_dp_ = true;
    std::string active_name_;
    bool warned_no_kext_ = false;

    pthread_t feeder_thread_{};
    bool feeder_running_ = false;
    std::atomic<bool> run_flag_{false};
    std::atomic<bool> stalled_flag_{false};

    bool open_kext_client() {
        if (conn_ != IO_OBJECT_NULL) return true;
        io_service_t svc = IOServiceGetMatchingService(kIOMainPortDefault,
                                                       IOServiceMatching(NVGPU_HDA_DRIVER_CLASS_NAME));
        if (svc == IO_OBJECT_NULL) return false;

        io_connect_t c = IO_OBJECT_NULL;
        kern_return_t kr = IOServiceOpen(svc, mach_task_self(), 0, &c);
        IOObjectRelease(svc);
        if (kr != KERN_SUCCESS || c == IO_OBJECT_NULL) return false;

        size_t out_sz = sizeof(info_);
        kr = IOConnectCallStructMethod(c, kNVGPUHDAMethodAcquire, nullptr, 0, &info_, &out_sz);
        if (kr != KERN_SUCCESS) {
            IOServiceClose(c);
            return false;
        }

        if (IOConnectMapMemory64(c, NVGPU_HDA_MEM_REGS, mach_task_self(),
                                 &regs_addr_, &regs_size_, kIOMapAnywhere) != KERN_SUCCESS ||
            IOConnectMapMemory64(c, NVGPU_HDA_MEM_DMA, mach_task_self(),
                                 &ram_addr_, &ram_size_, kIOMapAnywhere) != KERN_SUCCESS ||
            ram_size_ < NvidiaHda::kRamBytes) {
            if (regs_addr_) IOConnectUnmapMemory64(c, NVGPU_HDA_MEM_REGS, mach_task_self(), regs_addr_);
            if (ram_addr_) IOConnectUnmapMemory64(c, NVGPU_HDA_MEM_DMA, mach_task_self(), ram_addr_);
            regs_addr_ = ram_addr_ = 0;
            regs_size_ = ram_size_ = 0;
            IOConnectCallStructMethod(c, kNVGPUHDAMethodRelease, nullptr, 0, nullptr, nullptr);
            IOServiceClose(c);
            return false;
        }

        conn_ = c;
        regs_ = reinterpret_cast<volatile uint8_t *>(static_cast<uintptr_t>(regs_addr_));
        ram_  = reinterpret_cast<volatile uint8_t *>(static_cast<uintptr_t>(ram_addr_));
        hda_  = new NvidiaHda(HdaBus{regs_, ram_, info_.dma_bus_addr}, verbose_);
        warned_no_kext_ = false;
        fprintf(stderr, "[nvgpu-audiod] attached to NVGPUHDADriver (%04x:%04x at %u:%u.%u, IOVA=0x%llx)\n",
                info_.vendor_id, info_.device_id, info_.pci_bus, info_.pci_device, info_.pci_function,
                static_cast<unsigned long long>(info_.dma_bus_addr));
        return true;
    }

    void close_kext_client() {
        stop_feeder();
        if (hda_) {
            delete hda_;
            hda_ = nullptr;
        }
        hda_open_ = false;
        if (conn_ != IO_OBJECT_NULL) {
            if (regs_addr_) IOConnectUnmapMemory64(conn_, NVGPU_HDA_MEM_REGS, mach_task_self(), regs_addr_);
            if (ram_addr_) IOConnectUnmapMemory64(conn_, NVGPU_HDA_MEM_DMA, mach_task_self(), ram_addr_);
            regs_addr_ = ram_addr_ = 0;
            regs_size_ = ram_size_ = 0;
            regs_ = ram_ = nullptr;
            IOConnectCallStructMethod(conn_, kNVGPUHDAMethodRelease, nullptr, 0, nullptr, nullptr);
            IOServiceClose(conn_);
            conn_ = IO_OBJECT_NULL;
        }
    }

    void publish_monitor_leave() {
        if (active_name_.empty() && __atomic_load_n(&shm_->monitor_present, __ATOMIC_RELAXED) == 0U) return;
        fprintf(stderr, "[nvgpu-audiod] audio sink disconnected: %s\n",
                active_name_.empty() ? "monitor" : active_name_.c_str());
        active_name_.clear();
        active_output_ = -1;
        absent_ticks_ = 0;
        __atomic_store_n(&shm_->monitor_present, 0U, __ATOMIC_RELEASE);
        __atomic_fetch_add(&shm_->monitor_epoch, 1U, __ATOMIC_ACQ_REL);
        post_audio_changed_notification();
    }

    void publish_monitor_arrive(const std::string &name, bool is_dp) {
        memset(shm_->monitor_name, 0, sizeof(shm_->monitor_name));
        snprintf(shm_->monitor_name, sizeof(shm_->monitor_name), "%s", name.c_str());
        __atomic_store_n(&shm_->is_displayport, is_dp ? 1U : 0U, __ATOMIC_RELAXED);
        __atomic_fetch_add(&shm_->monitor_epoch, 1U, __ATOMIC_ACQ_REL);
        __atomic_store_n(&shm_->monitor_present, 1U, __ATOMIC_RELEASE);
        post_audio_changed_notification();
    }

    bool start_feeder(int output_idx) {
        stop_feeder();
        if (!hda_ || !hda_open_) return false;
        memset(shm_->ring, 0, sizeof(shm_->ring));
        memset(const_cast<int16_t *>(hda_->pcm_ring()), 0, NvidiaHda::kRingBytes);
        if (!hda_->start_stream(output_idx)) return false;

        clock_.start(*shm_, ticks_per_sec_, mach_absolute_time());
        run_flag_.store(true, std::memory_order_release);
        stalled_flag_.store(false, std::memory_order_release);
        if (pthread_create(&feeder_thread_, nullptr, &AudioDaemon::feeder_entry, this) != 0) {
            run_flag_.store(false, std::memory_order_release);
            hda_->stop_stream();
            return false;
        }
        feeder_running_ = true;
        return true;
    }

    void stop_feeder() {
        run_flag_.store(false, std::memory_order_release);
        if (feeder_running_) {
            pthread_join(feeder_thread_, nullptr);
            feeder_running_ = false;
            if (verbose_) {
                fprintf(stderr, "[nvgpu-audiod] stopped stream after %llu frames\n",
                        static_cast<unsigned long long>(clock_.frames_played()));
            }
        }
        if (hda_ && hda_open_) {
            hda_->stop_stream();
        }
    }

    static void *feeder_entry(void *arg) {
        static_cast<AudioDaemon *>(arg)->feeder_loop();
        return nullptr;
    }

    void feeder_loop() {
        pthread_setname_np("nvgpu-audiod-rt");
        auto ms_ticks = [&](double ms) -> uint32_t {
            return static_cast<uint32_t>(ms * ticks_per_sec_ / 1000.0);
        };
        thread_time_constraint_policy_data_t pol = {
            ms_ticks(2.0),
            ms_ticks(0.3),
            ms_ticks(1.0),
            1
        };
        (void)thread_policy_set(mach_thread_self(),
                                THREAD_TIME_CONSTRAINT_POLICY,
                                reinterpret_cast<thread_policy_t>(&pol),
                                THREAD_TIME_CONSTRAINT_POLICY_COUNT);

        uint64_t next_deadline = mach_absolute_time();
        while (run_flag_.load(std::memory_order_acquire)) {
            const uint64_t now = mach_absolute_time();
            const uint64_t before = clock_.frames_written();
            const bool moving = clock_.tick(hda_->position_frames(), now, hda_->pcm_ring());
            hda_->flush_written(before, clock_.frames_written());
            if (!moving) {
                stalled_flag_.store(true, std::memory_order_release);
                return;
            }
            const bool active_io = (__atomic_load_n(&shm_->io_active_clients, __ATOMIC_RELAXED) > 0U);
            next_deadline = std::max(next_deadline + ms_ticks(active_io ? 2.0 : 5.0), now);
            mach_wait_until(next_deadline);
        }
    }

    void on_timer_tick() {
        __atomic_store_n(&shm_->heartbeat_ns, clock_gettime_nsec_np(CLOCK_UPTIME_RAW), __ATOMIC_RELEASE);
        ++tick_counter_;
        if ((tick_counter_ & 1ULL) != 0ULL) {
            return; /* Hardware poll runs at 1 Hz; heartbeat runs at 2 Hz */
        }

        if (stalled_flag_.exchange(false, std::memory_order_acq_rel)) {
            fprintf(stderr, "[nvgpu-audiod] HDA DMA position stalled; resetting controller\n");
            publish_monitor_leave();
            close_kext_client();
            retry_cooldown_ = 5;
            return;
        }

        if (retry_cooldown_ > 0) {
            --retry_cooldown_;
            return;
        }

        if (!open_kext_client()) {
            if (!warned_no_kext_) {
                const PciHdaPresence pci = find_nvidia_hda_in_ioreg();
                if (pci.found) {
                    fprintf(stderr,
                            "[nvgpu-audiod] waiting for NVGPUHDADriver on 0x%04x:0x%04x "
                            "(reinstall NVGPU.pkg & reboot if kext was just updated)\n",
                            pci.vendor_id, pci.device_id);
                } else if (verbose_) {
                    fprintf(stderr, "[nvgpu-audiod] waiting for NVIDIA eGPU HDA controller...\n");
                }
                warned_no_kext_ = true;
            }
            publish_monitor_leave();
            retry_cooldown_ = 3;
            return;
        }

        if (!hda_open_) {
            hda_open_ = hda_->open();
            if (!hda_open_) {
                publish_monitor_leave();
                close_kext_client();
                retry_cooldown_ = 5;
                return;
            }
        }

        const int found = hda_->find_active_monitor();
        if (hda_->lost()) {
            publish_monitor_leave();
            close_kext_client();
            retry_cooldown_ = 3;
            return;
        }

        if (found < 0) {
            if (!active_name_.empty() && ++absent_ticks_ >= 3U) {
                stop_feeder();
                publish_monitor_leave();
            }
            return;
        }

        absent_ticks_ = 0;
        char mname[64] = {};
        bool is_dp = true;
        hda_->read_monitor_info(found, mname, sizeof(mname), is_dp);
        const std::string name_str = mname[0] ? mname : "NVIDIA Display";

        if (found == active_output_ && is_dp == active_dp_ && name_str == active_name_) {
            if (feeder_running_) hda_->keep_alive();
            else (void)start_feeder(found);
            return;
        }

        if (!active_name_.empty()) {
            stop_feeder();
            publish_monitor_leave();
        }
        if (start_feeder(found)) {
            active_output_ = found;
            active_dp_ = is_dp;
            active_name_ = name_str;
            fprintf(stderr, "[nvgpu-audiod] active audio sink: '%s' (%s, pin #%d)\n",
                    active_name_.c_str(), active_dp_ ? "DisplayPort" : "HDMI", found);
            publish_monitor_arrive(active_name_, active_dp_);
        }
    }

    void shutdown() {
        stop_feeder();
        publish_monitor_leave();
        if (shm_) {
            shm_->server_pid = 0;
            __atomic_store_n(&shm_->heartbeat_ns, 0ULL, __ATOMIC_RELEASE);
            post_audio_changed_notification();
        }
        close_kext_client();
    }
};

} // namespace

int main(int argc, char **argv) {
    bool status_only = false;
    bool probe_only = false;
    bool verbose = false;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--status") == 0) {
            status_only = true;
        } else if (strcmp(argv[i], "--probe") == 0 || strcmp(argv[i], "--once") == 0) {
            probe_only = true;
        } else if (strcmp(argv[i], "-v") == 0 || strcmp(argv[i], "--verbose") == 0) {
            verbose = true;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("Usage: nvgpu-audiod [--status | --probe | --verbose]\n");
            return 0;
        }
    }

    if (status_only) {
        return run_status();
    }

    AudioDaemon daemon(verbose);
    if (probe_only) {
        return daemon.probe_once();
    }
    if (!daemon.init_shm()) {
        return 1;
    }
    daemon.run();
    return 0;
}
