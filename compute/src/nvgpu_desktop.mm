// SPDX-License-Identifier: MIT
/*
 * nvgpu_desktop.mm — External HDMI / DisplayPort Monitor Scanout & macOS Second
 * Display Bridge for NVIDIA Blackwell eGPUs on macOS.
 *
 * Modes:
 *   nvgpu-desktop --list
 *       Probes physical HDMI / DisplayPort connectors on the eGPU and prints EDIDs & modes.
 *   nvgpu-desktop --test-pattern [--connector any|dp|hdmi] [--mode WxH@Hz] [--seconds N]
 *       Trains the DP/HDMI link, sets the hardware mode, and scans out SMPTE color bars.
 *   nvgpu-desktop [--connector any|dp|hdmi] [--mode WxH@Hz] [--fps N] [--left] [--only]
 *                 [--cpu-copy] [--hw-cursor] [--seconds N]
 *       Creates a macOS CGVirtualDisplay matching the eGPU monitor, captures dirty frames via
 *       ScreenCaptureKit (SCStream), uploads changed rectangles via Blackwell 0xCAB5 Copy Engine
 *       DMA (or BAR1 WC fallback), and flips double-buffered GDDR7 scanout surfaces at up to 144 Hz+.
 *
 * CGVirtualDisplay & ScreenCaptureKit virtual-display patterns adapted from
 * geerlingguy/windfall (MIT).
 */

#import <AppKit/AppKit.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOKit/pwr_mgt/IOPMLib.h>
#import <ScreenCaptureKit/ScreenCaptureKit.h>

#include "nvgpu_display.h"
#include "nvgpu_vk.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <unistd.h>
#include <vector>

@interface NVGPUVirtualDisplayDescriptor : NSObject
@property(retain, nullable) dispatch_queue_t queue;
@property(retain, nullable) NSString *name;
@property(nonatomic) unsigned int maxPixelsHigh;
@property(nonatomic) unsigned int maxPixelsWide;
@property(nonatomic) CGSize sizeInMillimeters;
@property(nonatomic) unsigned int serialNum;
@property(nonatomic) unsigned int productID;
@property(nonatomic) unsigned int vendorID;
@property(copy, nullable) void (^terminationHandler)(void);
@end

@interface NVGPUVirtualDisplayMode : NSObject
- (instancetype _Nonnull)initWithWidth:(NSUInteger)width height:(NSUInteger)height refreshRate:(CGFloat)refreshRate;
@end

@interface NVGPUVirtualDisplaySettings : NSObject
@property(nonatomic) unsigned int hiDPI;
@property(retain, nonatomic, nullable) NSArray *modes;
@end

@interface NVGPUVirtualDisplay : NSObject
@property(readonly, nonatomic) CGDirectDisplayID displayID;
- (instancetype _Nullable)initWithDescriptor:(id _Nonnull)descriptor;
- (BOOL)applySettings:(id _Nonnull)settings;
@end

namespace {

constexpr uint32_t kNumScanoutBufs = 3U; /* 0 = black frame, 1..2 = ping-pong desktop buffers */
constexpr uint32_t kCeCmdBytes = 64U << 10;

uint64_t mono_us() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000ULL + static_cast<uint64_t>(ts.tv_nsec) / 1000ULL;
}

const char *connector_label(const NVGPUDisplayOutput &o) {
    if (o.connector_type == 0x61U) return "HDMI";
    if (o.connector_type == 0x45U || o.connector_type == 0x46U) return "DisplayPort";
    if (o.connector_type == 0x48U) return "Mini DisplayPort";
    return (o.or_protocol == 8U || o.or_protocol == 9U) ? "DisplayPort" : "HDMI";
}

bool connector_matches(const NVGPUDisplayOutput &o, const char *filter) {
    if (!filter || strcmp(filter, "any") == 0) return true;
    bool is_hdmi = (o.connector_type == 0x61U || o.or_protocol == 1U || o.or_protocol == 2U);
    if (strcasecmp(filter, "hdmi") == 0) return is_hdmi;
    if (strcasecmp(filter, "dp") == 0 || strcasecmp(filter, "displayport") == 0) return !is_hdmi;
    return true;
}

/* Blackwell 0xCAB5 Copy Engine pushbuffer helpers (subchannel 4) */
inline uint32_t ce_mthd(uint32_t off, uint32_t cnt) {
    return (1U << 29) | (cnt << 16) | (4U << 13) | (off >> 2);
}

uint32_t ce_emit_begin(uint32_t *p, uint32_t copy_cls) {
    p[0] = ce_mthd(0x0000U, 1U);
    p[1] = copy_cls ? copy_cls : 0xCAB5U;
    return 2U;
}

uint32_t ce_emit_rows(uint32_t *p, uint64_t src_va, uint32_t src_pitch,
                      uint64_t dst_va, uint32_t dst_pitch,
                      uint32_t line_bytes, uint32_t rows) {
    p[0] = ce_mthd(0x0400U, 8U); /* OFFSET_IN_UPPER..LINE_COUNT */
    p[1] = static_cast<uint32_t>(src_va >> 32);
    p[2] = static_cast<uint32_t>(src_va);
    p[3] = static_cast<uint32_t>(dst_va >> 32);
    p[4] = static_cast<uint32_t>(dst_va);
    p[5] = src_pitch;
    p[6] = dst_pitch;
    p[7] = line_bytes;
    p[8] = rows;
    p[9] = ce_mthd(0x0300U, 1U); /* LAUNCH_DMA */
    /* DATA_TRANSFER_TYPE_NON_PIPELINED (2) | FLUSH_ENABLE (1<<2) | SRC_LINEAR (1<<7) | DST_LINEAR (1<<8) | MULTI_LINE (1<<9) */
    p[10] = 2U | (1U << 2) | (1U << 7) | (1U << 8) | (1U << 9);
    return 11U;
}

struct ScanoutEngine {
    NVGPUContext      *ctx = nullptr;
    NVGPUVkDeviceInfo  dev_info{};
    NVGPUDisplayOutput output{};
    uint32_t           mode_index = 0;
    NVGPUDisplayMode   mode{};
    uint32_t           width = 0;
    uint32_t           height = 0;
    uint32_t           pitch = 0;
    uint64_t           buf_bytes = 0;

    /* Scanout buffers (either BAR1 WC mapped or pure VRAM + Copy Engine) */
    bool               bar1_backed = false;
    uint64_t           vram_pa[kNumScanoutBufs]{};
    uint64_t           vram_va[kNumScanoutBufs]{};
    volatile uint32_t *bar1_cpu[kNumScanoutBufs]{};
    bool               buf_valid[kNumScanoutBufs]{};

    /* Async Copy Engine (0xCAB5) dirty-rectangle uploader */
    bool               use_ce = false;
    NVGPUVkChannel    *ce_chan = nullptr;
    uint64_t           gart_iova = 0;
    uint64_t           gart_va = 0;
    uint64_t           gart_bytes = 0;
    uint8_t           *gart_cpu = nullptr;

    /* Optional 128x128 hardware cursor surface in BAR1 VRAM */
    uint64_t           cursor_pa = 0;
    uint64_t           cursor_alloc_sz = 0;
    volatile uint32_t *cursor_cpu = nullptr;
    bool               cursor_bound = false;

    uint32_t           active_slot = 0;
    uint32_t           back_slot = 1;
    uint64_t           last_flip_seq = 0;
    uint64_t           frames_flipped = 0;

    bool init(const char *connector_filter, const char *mode_spec, bool force_cpu_copy) {
        if (nvgpu_vk_open(nullptr, &ctx) != 0 || !ctx) {
            fprintf(stderr, "[nvgpu-desktop] Failed to open NVGPU hardware context (is eGPU connected and nv-vm stopped?).\n");
            return false;
        }
        (void)nvgpu_vk_get_info(ctx, &dev_info);

        NVGPUDisplayInfo di{};
        if (nvgpu_vk_disp_probe(ctx, &di) != 0) {
            fprintf(stderr, "[nvgpu-desktop] Display engine probe failed.\n");
            return false;
        }

        bool found = false;
        for (uint32_t i = 0; i < di.num_outputs; i++) {
            const NVGPUDisplayOutput &o = di.outputs[i];
            if (!o.connected || o.num_modes == 0) continue;
            if (!connector_matches(o, connector_filter)) continue;
            output = o;
            found = true;
            break;
        }
        if (!found) {
            fprintf(stderr, "[nvgpu-desktop] No connected %s monitor with valid EDID modes detected (connected_mask=0x%x).\n",
                    connector_filter ? connector_filter : "HDMI/DisplayPort", di.connected_mask);
            return false;
        }

        mode_index = pick_mode(output, mode_spec);
        mode = output.modes[mode_index];
        width = mode.width;
        height = mode.height;
        pitch = (width * 4U + 255U) & ~255U;
        buf_bytes = (static_cast<uint64_t>(pitch) * height + 65535ULL) & ~65535ULL;

        /* Prefer BAR1 WC VRAM so both CPU fallback and Copy Engine GPU VA binds work seamlessly */
        bar1_backed = true;
        for (uint32_t i = 0; i < kNumScanoutBufs; i++) {
            void *cpu = nullptr;
            if (nvgpu_vk_alloc_bar1(ctx, buf_bytes, 65536ULL, &vram_pa[i], &cpu) != 0 || !cpu) {
                bar1_backed = false;
                break;
            }
            bar1_cpu[i] = static_cast<volatile uint32_t *>(cpu);
        }
        if (!bar1_backed) {
            for (uint32_t i = 0; i < kNumScanoutBufs; i++) {
                if (vram_pa[i]) {
                    nvgpu_vk_free_bar1(ctx, vram_pa[i], buf_bytes);
                    vram_pa[i] = 0;
                    bar1_cpu[i] = nullptr;
                }
            }
            for (uint32_t i = 0; i < kNumScanoutBufs; i++) {
                if (nvgpu_vk_alloc_vram(ctx, buf_bytes, 65536ULL, &vram_pa[i]) != 0) {
                    fprintf(stderr, "[nvgpu-desktop] Out of VRAM allocating %ux%u scanout surfaces.\n", width, height);
                    return false;
                }
            }
        }

        /* Set up Blackwell 0xCAB5 Copy Engine staging + VA bindings unless --cpu-copy requested */
        if (!force_cpu_copy || !bar1_backed) {
            use_ce = setup_copy_engine();
            if (!use_ce && !bar1_backed) {
                fprintf(stderr, "[nvgpu-desktop] Neither BAR1 WC nor Copy Engine upload is available.\n");
                return false;
            }
        }

        /* Allocate 64 KiB BAR1 cursor surface */
        cursor_alloc_sz = 65536ULL;
        void *cur_ptr = nullptr;
        if (nvgpu_vk_alloc_bar1(ctx, cursor_alloc_sz, 65536ULL, &cursor_pa, &cur_ptr) == 0 && cur_ptr) {
            cursor_cpu = static_cast<volatile uint32_t *>(cur_ptr);
            for (uint32_t i = 0; i < NVGPU_DISP_CURSOR_SIDE * NVGPU_DISP_CURSOR_SIDE; i++) cursor_cpu[i] = 0U;
            __sync_synchronize();
        }

        /* Clear buffer 0 to opaque black and perform initial modeset + black scanout */
        fill_solid(0U, 0xFF000000U);
        int mrc = nvgpu_vk_disp_modeset(ctx, output.display_id, mode_index);
        if (mrc != 0) {
            fprintf(stderr, "[nvgpu-desktop] Modeset failed on %s (%ux%u@%.2fHz): rc=%d\n",
                    connector_label(output), width, height, mode.refresh_mhz / 1000.0, mrc);
            return false;
        }
        if (!flip_slot(0U, true)) {
            fprintf(stderr, "[nvgpu-desktop] Initial scanout flip failed.\n");
            return false;
        }

        printf("[nvgpu-desktop] Active %s '%s' — %ux%u @ %.2f Hz (%s upload)\n",
               connector_label(output),
               output.monitor_name[0] ? output.monitor_name : "External Monitor",
               width, height, mode.refresh_mhz / 1000.0,
               use_ce ? "Blackwell 0xCAB5 Copy Engine DMA" : "BAR1 Write-Combining");
        return true;
    }

    uint32_t pick_mode(const NVGPUDisplayOutput &o, const char *spec) {
        if (!spec || !spec[0]) return 0U;
        unsigned want_w = 0, want_h = 0;
        double want_hz = 0.0;
        if (sscanf(spec, "%ux%u@%lf", &want_w, &want_h, &want_hz) < 2) {
            if (sscanf(spec, "%ux%u", &want_w, &want_h) < 2) return 0U;
        }
        uint32_t best = 0U;
        double best_diff = 1e12;
        bool matched_res = false;
        for (uint32_t i = 0; i < o.num_modes; i++) {
            const NVGPUDisplayMode &m = o.modes[i];
            if (m.width != want_w || m.height != want_h) continue;
            double hz = m.refresh_mhz / 1000.0;
            double diff = (want_hz > 0.0) ? std::fabs(hz - want_hz) : (1000.0 - hz);
            if (!matched_res || diff < best_diff) {
                matched_res = true;
                best_diff = diff;
                best = i;
            }
        }
        if (!matched_res) {
            fprintf(stderr, "[nvgpu-desktop] Requested mode '%s' not in EDID; using preferred %ux%u@%.2fHz.\n",
                    spec, o.modes[0].width, o.modes[0].height, o.modes[0].refresh_mhz / 1000.0);
        }
        return best;
    }

    bool setup_copy_engine() {
        gart_bytes = (kCeCmdBytes + buf_bytes + 65535ULL) & ~65535ULL;
        void *gptr = nullptr;
        if (nvgpu_vk_alloc_gart(ctx, gart_bytes, 65536ULL, &gart_iova, &gptr) != 0 || !gptr)
            return false;
        gart_cpu = static_cast<uint8_t *>(gptr);
        if (nvgpu_vk_va_alloc(ctx, gart_bytes, 65536ULL, 0, false, &gart_va) != 0)
            return false;
        if (nvgpu_vk_va_bind(ctx, gart_va, gart_iova, gart_bytes, true, 0x06U, false) != 0)
            return false;

        for (uint32_t i = 0; i < kNumScanoutBufs; i++) {
            if (nvgpu_vk_va_alloc(ctx, buf_bytes, 65536ULL, 0, false, &vram_va[i]) != 0)
                return false;
            if (nvgpu_vk_va_bind(ctx, vram_va[i], vram_pa[i], buf_bytes, false, 0x06U, false) != 0)
                return false;
        }
        (void)nvgpu_vk_tlb_invalidate(ctx);
        (void)nvgpu_vk_flush_binds(ctx);

        if (nvgpu_vk_chan_create(ctx, NVGPU_VK_ENG_COPY | NVGPU_VK_CHAN_FLAG_NO_L2_COH, &ce_chan) != 0 || !ce_chan)
            return false;
        return true;
    }

    void fill_solid(uint32_t slot, uint32_t argb) {
        if (bar1_backed && bar1_cpu[slot]) {
            volatile uint32_t *dst = bar1_cpu[slot];
            const uint32_t pitch_dw = pitch / 4U;
            for (uint32_t y = 0; y < height; y++) {
                for (uint32_t x = 0; x < width; x++) dst[static_cast<size_t>(y) * pitch_dw + x] = argb;
            }
            __sync_synchronize();
            nvgpu_vk_bar1_mark_dirty(ctx);
            return;
        }
        if (use_ce && gart_cpu) {
            auto *stg = reinterpret_cast<uint32_t *>(gart_cpu + kCeCmdBytes);
            const uint32_t pitch_dw = pitch / 4U;
            for (uint32_t y = 0; y < height; y++) {
                for (uint32_t x = 0; x < width; x++) stg[static_cast<size_t>(y) * pitch_dw + x] = argb;
            }
            auto *cmd = reinterpret_cast<uint32_t *>(gart_cpu);
            uint32_t dw = ce_emit_begin(cmd, dev_info.cls_copy);
            dw += ce_emit_rows(cmd + dw, gart_va + kCeCmdBytes, pitch, vram_va[slot], pitch, width * 4U, height);
            __sync_synchronize();
            NVGPUGpfifoEntry entry{gart_va, dw * 4U, false};
            if (nvgpu_vk_chan_submit(ctx, ce_chan, nullptr, 0, &entry, 1, nullptr, 0) == 0) {
                (void)nvgpu_vk_chan_sync(ctx, ce_chan, 1000);
            }
        }
    }

    void draw_test_pattern(uint32_t slot) {
        static constexpr uint32_t kBars[8] = {
            0xFFFFFFFFU, 0xFFFFFF00U, 0xFF00FFFFU, 0xFF00FF00U,
            0xFFFF00FFU, 0xFFFF0000U, 0xFF0000FFU, 0xFF000000U
        };
        std::vector<uint32_t> row_buf(static_cast<size_t>(pitch / 4U) * height, 0xFF000000U);
        const uint32_t pitch_dw = pitch / 4U;
        for (uint32_t y = 0; y < height; y++) {
            for (uint32_t x = 0; x < width; x++) {
                bool border = (x < 4U || y < 4U || x >= width - 4U || y >= height - 4U);
                uint32_t gray = (width > 1U) ? (x * 255U / (width - 1U)) : 255U;
                uint32_t px = border ? 0xFFFFFFFFU :
                              (y >= (height * 3U) / 4U) ? (0xFF000000U | (gray * 0x010101U)) :
                                                          kBars[(x * 8U) / width];
                row_buf[static_cast<size_t>(y) * pitch_dw + x] = px;
            }
        }
        uint32_t full_rect[1][4] = {{0U, 0U, width, height}};
        upload_and_flip(reinterpret_cast<const uint8_t *>(row_buf.data()), pitch, full_rect, 1U, slot);
    }

    bool flip_slot(uint32_t slot, bool wait_vsync) {
        NVGPUDisplayFlipParams fp{};
        fp.display_id = output.display_id;
        fp.mode_index = mode_index;
        fp.vram_pa = vram_pa[slot];
        fp.width = width;
        fp.height = height;
        fp.stride_bytes = pitch;
        fp.format = NVGPU_DISP_FMT_B8G8R8A8;
        fp.is_block_linear = 0;
        fp.tearing_immediate = 0;

        uint64_t seq = 0;
        if (nvgpu_vk_disp_flip(ctx, &fp, 0, 0, &seq) != 0) return false;
        if (wait_vsync && seq > 0) {
            (void)nvgpu_vk_disp_wait_flip(ctx, output.display_id, seq, 100000000ULL);
        }
        active_slot = slot;
        last_flip_seq = seq;
        frames_flipped++;
        return true;
    }

    bool upload_and_flip(const uint8_t *src_base, size_t src_stride,
                         const uint32_t (*rects)[4], uint32_t rect_count,
                         uint32_t explicit_slot = 0) {
        uint32_t slot = explicit_slot ? explicit_slot : back_slot;
        /* If target backbuffer hasn't received a full frame yet, promote to full-frame copy */
        uint32_t full_rect[1][4] = {{0U, 0U, width, height}};
        const uint32_t (*use_rects)[4] = rects;
        uint32_t use_count = rect_count;
        if (!buf_valid[slot] || rect_count == 0) {
            use_rects = full_rect;
            use_count = 1U;
        }

        if (use_ce && gart_cpu) {
            uint64_t total_stg = 0;
            for (uint32_t i = 0; i < use_count; i++) {
                uint32_t rw = use_rects[i][2], rh = use_rects[i][3];
                uint32_t rpitch = (rw * 4U + 63U) & ~63U;
                total_stg += static_cast<uint64_t>(rpitch) * rh;
            }
            if (total_stg > buf_bytes || use_count * 11U + 8U > kCeCmdBytes / 4U) {
                use_rects = full_rect;
                use_count = 1U;
            }

            auto *cmd = reinterpret_cast<uint32_t *>(gart_cpu);
            uint32_t dw = ce_emit_begin(cmd, dev_info.cls_copy);
            uint64_t stg_off = kCeCmdBytes;
            for (uint32_t i = 0; i < use_count; i++) {
                uint32_t rx = use_rects[i][0], ry = use_rects[i][1];
                uint32_t rw = use_rects[i][2], rh = use_rects[i][3];
                if (rx >= width || ry >= height || !rw || !rh) continue;
                if (rx + rw > width) rw = width - rx;
                if (ry + rh > height) rh = height - ry;
                uint32_t rpitch = (rw * 4U + 63U) & ~63U;
                for (uint32_t row = 0; row < rh; row++) {
                    memcpy(gart_cpu + stg_off + static_cast<size_t>(row) * rpitch,
                           src_base + static_cast<size_t>(ry + row) * src_stride + static_cast<size_t>(rx) * 4U,
                           static_cast<size_t>(rw) * 4U);
                }
                uint64_t dst_va = vram_va[slot] + static_cast<uint64_t>(ry) * pitch + static_cast<uint64_t>(rx) * 4ULL;
                dw += ce_emit_rows(cmd + dw, gart_va + stg_off, rpitch, dst_va, pitch, rw * 4U, rh);
                stg_off += static_cast<uint64_t>(rpitch) * rh;
            }
            __sync_synchronize();
            NVGPUGpfifoEntry entry{gart_va, dw * 4U, false};
            if (nvgpu_vk_chan_submit(ctx, ce_chan, nullptr, 0, &entry, 1, nullptr, 0) == 0 &&
                nvgpu_vk_chan_sync(ctx, ce_chan, 500) == 0) {
                /* If ping-ponging, replicate full/dirty state: mark valid once whole frame copied */
                if (use_rects == full_rect) buf_valid[slot] = true;
            } else if (bar1_backed) {
                use_ce = false;
            } else {
                return false;
            }
        }

        if (!use_ce && bar1_backed && bar1_cpu[slot]) {
            /* BAR1 WC stores must be aligned 32-bit writes */
            volatile uint32_t *dst_fb = bar1_cpu[slot];
            const uint32_t pitch_dw = pitch / 4U;
            for (uint32_t i = 0; i < use_count; i++) {
                uint32_t rx = use_rects[i][0], ry = use_rects[i][1];
                uint32_t rw = use_rects[i][2], rh = use_rects[i][3];
                if (rx >= width || ry >= height || !rw || !rh) continue;
                if (rx + rw > width) rw = width - rx;
                if (ry + rh > height) rh = height - ry;
                for (uint32_t row = 0; row < rh; row++) {
                    const auto *srow = reinterpret_cast<const uint32_t *>(src_base + static_cast<size_t>(ry + row) * src_stride) + rx;
                    volatile uint32_t *drow = dst_fb + static_cast<size_t>(ry + row) * pitch_dw + rx;
                    for (uint32_t x = 0; x < rw; x++) drow[x] = srow[x] | 0xFF000000U;
                }
            }
            __sync_synchronize();
            nvgpu_vk_bar1_mark_dirty(ctx);
            if (use_rects == full_rect) buf_valid[slot] = true;
        }

        if (last_flip_seq > 0) {
            (void)nvgpu_vk_disp_wait_flip(ctx, output.display_id, last_flip_seq, 35000000ULL);
        }
        if (!flip_slot(slot, false)) return false;

        /* Note: Because double-buffering with partial dirty rects requires both backbuffers to have
         * previous frame contents, invalidate the new back_slot when partial rects were drawn into `slot`
         * OR keep single-backbuffer update if partial rects are small; copying full frame when invalidated
         * or copying prior rects keeps zero artifacts. */
        if (!explicit_slot) {
            uint32_t next = (slot == 1U) ? 2U : 1U;
            if (use_rects != full_rect) buf_valid[next] = false;
            back_slot = next;
        }
        return true;
    }

    void update_hw_cursor(bool visible, int32_t x, int32_t y, const uint32_t *pixels_128) {
        if (!cursor_pa || !cursor_cpu) return;
        bool new_img = (pixels_128 != nullptr);
        if (new_img) {
            for (uint32_t i = 0; i < NVGPU_DISP_CURSOR_SIDE * NVGPU_DISP_CURSOR_SIDE; i++) {
                cursor_cpu[i] = pixels_128[i];
            }
            __sync_synchronize();
            nvgpu_vk_bar1_mark_dirty(ctx);
        }
        NVGPUDisplayCursorParams cp{};
        cp.display_id = output.display_id;
        cp.visible = visible ? 1U : 0U;
        cp.x = x;
        cp.y = y;
        cp.vram_pa = (!cursor_bound || new_img) ? cursor_pa : 0ULL;
        if (nvgpu_vk_disp_set_cursor(ctx, &cp) == 0) {
            cursor_bound = true;
        }
    }

    void shutdown() {
        if (!ctx) return;
        if (cursor_bound) {
            NVGPUDisplayCursorParams hide{output.display_id, 0U, 0, 0, 0ULL};
            (void)nvgpu_vk_disp_set_cursor(ctx, &hide);
        }
        if (vram_pa[0]) {
            (void)flip_slot(0U, true); /* Leave external monitor black instead of frozen */
        }
        if (ce_chan) {
            (void)nvgpu_vk_chan_sync(ctx, ce_chan, 500);
            nvgpu_vk_chan_destroy(ctx, ce_chan);
            ce_chan = nullptr;
        }
        for (uint32_t i = 0; i < kNumScanoutBufs; i++) {
            if (vram_va[i]) {
                nvgpu_vk_va_unbind(ctx, vram_va[i], buf_bytes, false, false);
                nvgpu_vk_va_free(ctx, vram_va[i], buf_bytes);
                vram_va[i] = 0;
            }
            if (vram_pa[i]) {
                if (bar1_backed) nvgpu_vk_free_bar1(ctx, vram_pa[i], buf_bytes);
                else nvgpu_vk_free_vram(ctx, vram_pa[i], buf_bytes);
                vram_pa[i] = 0;
            }
        }
        if (gart_va) {
            nvgpu_vk_va_unbind(ctx, gart_va, gart_bytes, false, false);
            nvgpu_vk_va_free(ctx, gart_va, gart_bytes);
            gart_va = 0;
        }
        if (gart_iova) {
            nvgpu_vk_free_gart(ctx, gart_iova, gart_bytes);
            gart_iova = 0;
        }
        if (cursor_pa) {
            nvgpu_vk_free_bar1(ctx, cursor_pa, cursor_alloc_sz);
            cursor_pa = 0;
        }
        nvgpu_vk_close(ctx);
        ctx = nullptr;
    }
};

ScanoutEngine g_eng;
std::atomic<bool> g_stopping{false};
CGDirectDisplayID g_vdisp_id = 0;
CGDirectDisplayID g_disabled_displays[16]{};
std::atomic<uint32_t> g_disabled_count{0};
IOPMAssertionID g_pm_assert = kIOPMNullAssertionID;
id g_retained_objs[6];

bool configure_displays_enabled(const CGDirectDisplayID *ids, uint32_t count, bool on) {
    using SetEnabledFn = CGError (*)(CGDisplayConfigRef, CGDirectDisplayID, bool);
    static const auto fn = reinterpret_cast<SetEnabledFn>(dlsym(RTLD_DEFAULT, "CGSConfigureDisplayEnabled"));
    CGDisplayConfigRef cfg = nullptr;
    if (!fn || CGBeginDisplayConfiguration(&cfg) != kCGErrorSuccess) return false;
    for (uint32_t i = 0; i < count; i++) {
        if (fn(cfg, ids[i], on) != kCGErrorSuccess) {
            CGCancelDisplayConfiguration(cfg);
            return false;
        }
    }
    return CGCompleteDisplayConfiguration(cfg, on ? kCGConfigureForSession : kCGConfigureForAppOnly) == kCGErrorSuccess;
}

void restore_other_displays() {
    uint32_t n = g_disabled_count.exchange(0U);
    if (!n) return;
    if (!configure_displays_enabled(g_disabled_displays, n, true)) {
        for (uint32_t i = 0; i < n; i++) (void)configure_displays_enabled(&g_disabled_displays[i], 1, true);
    }
}

[[noreturn]] void clean_exit(int code) {
    if (g_stopping.exchange(true)) {
        while (true) pause();
    }
    restore_other_displays();
    if (SCStream *stream = g_retained_objs[1]) {
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [stream stopCaptureWithCompletionHandler:^(NSError *) { dispatch_semaphore_signal(sem); }];
        dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, NSEC_PER_SEC));
    }
    g_retained_objs[1] = nil;
    g_retained_objs[0] = nil;
    if (g_pm_assert != kIOPMNullAssertionID) {
        IOPMAssertionRelease(g_pm_assert);
        g_pm_assert = kIOPMNullAssertionID;
    }
    g_eng.shutdown();
    usleep(150000);
    exit(code);
}

int cmd_list_outputs() {
    NVGPUContext *ctx = nullptr;
    if (nvgpu_vk_open(nullptr, &ctx) != 0 || !ctx) {
        fprintf(stderr, "[nvgpu-desktop] Could not open NVGPU context.\n");
        return 1;
    }
    NVGPUVkDeviceInfo dev{};
    (void)nvgpu_vk_get_info(ctx, &dev);
    NVGPUDisplayInfo di{};
    int rc = nvgpu_vk_disp_probe(ctx, &di);
    if (rc != 0) {
        fprintf(stderr, "[nvgpu-desktop] nvgpu_vk_disp_probe failed (%d).\n", rc);
        nvgpu_vk_close(ctx);
        return 1;
    }
    printf("GPU: %s (display class 0x%04x, %u heads, connected_mask=0x%x)\n",
           dev.device_name, di.disp_class, di.num_heads, di.connected_mask);
    for (uint32_t i = 0; i < di.num_outputs; i++) {
        const NVGPUDisplayOutput &o = di.outputs[i];
        printf("  Output[%u] id=0x%02x %-16s %s",
               i, o.display_id, connector_label(o), o.connected ? "CONNECTED" : "disconnected");
        if (o.connected) {
            printf("  '%s'  audio=%s  vrr=%s  hdr10=%s",
                   o.monitor_name[0] ? o.monitor_name : "Monitor",
                   o.audio_supported ? "yes" : "no",
                   o.vrr_capable ? "yes" : "no",
                   o.hdr10_supported ? "yes" : "no");
        }
        printf("\n");
        for (uint32_t m = 0; m < o.num_modes; m++) {
            const NVGPUDisplayMode &md = o.modes[m];
            printf("      mode[%u]: %ux%u @ %.2f Hz (%.2f MHz)%s\n",
                   m, md.width, md.height, md.refresh_mhz / 1000.0,
                   md.pixel_clock_hz / 1e6, m == 0 ? " [preferred]" : "");
        }
    }
    nvgpu_vk_close(ctx);
    return 0;
}

} // namespace

@interface NVGPUSCStreamDelegate : NSObject <SCStreamOutput, SCStreamDelegate>
@property(nonatomic) dispatch_queue_t renderQueue;
@end

@implementation NVGPUSCStreamDelegate {
    std::mutex _frameMtx;
    CMSampleBufferRef _latestSample;
}

- (void)dealloc {
    if (_latestSample) CFRelease(_latestSample);
}

- (void)stream:(SCStream *)stream didStopWithError:(NSError *)error {
    (void)stream;
    if (!g_stopping.load()) {
        fprintf(stderr, "[nvgpu-desktop] ScreenCaptureKit stream stopped: %s\n",
                error ? error.localizedDescription.UTF8String : "unknown");
        clean_exit(1);
    }
}

- (void)stream:(SCStream *)stream
    didOutputSampleBuffer:(CMSampleBufferRef)sampleBuffer
                   ofType:(SCStreamOutputType)type {
    (void)stream;
    if (type != SCStreamOutputTypeScreen || g_stopping.load() || !sampleBuffer) return;

    CFArrayRef att_arr = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, false);
    if (!att_arr || CFArrayGetCount(att_arr) == 0) return;
    auto *info = static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(att_arr, 0));
    CFNumberRef status_num = static_cast<CFNumberRef>(CFDictionaryGetValue(info, (__bridge CFStringRef)SCStreamFrameInfoStatus));
    int status = -1;
    if (status_num) CFNumberGetValue(status_num, kCFNumberIntType, &status);
    if (status != SCFrameStatusComplete) return;

    CVPixelBufferRef pix = CMSampleBufferGetImageBuffer(sampleBuffer);
    if (!pix) return;

    CFRetain(sampleBuffer);
    bool should_schedule = false;
    {
        std::lock_guard<std::mutex> lk(_frameMtx);
        if (_latestSample) {
            CFRelease(_latestSample);
        } else {
            should_schedule = true;
        }
        _latestSample = sampleBuffer;
    }

    if (should_schedule) {
        dispatch_async(self.renderQueue, ^{
            [self drainLatest];
        });
    }
}

- (void)drainLatest {
    CMSampleBufferRef sample = nullptr;
    {
        std::lock_guard<std::mutex> lk(_frameMtx);
        sample = _latestSample;
        _latestSample = nullptr;
    }
    if (!sample || g_stopping.load()) {
        if (sample) CFRelease(sample);
        return;
    }

    CVPixelBufferRef pix = CMSampleBufferGetImageBuffer(sample);
    CFArrayRef att_arr = CMSampleBufferGetSampleAttachmentsArray(sample, false);
    auto *info = att_arr ? static_cast<CFDictionaryRef>(CFArrayGetValueAtIndex(att_arr, 0)) : nullptr;
    NSArray *dirty_arr = info ? (__bridge NSArray *)CFDictionaryGetValue(info, (__bridge CFStringRef)SCStreamFrameInfoDirtyRects) : nil;

    uint32_t rects[64][4]{};
    uint32_t rect_count = 0;
    if (dirty_arr && dirty_arr.count > 0 && dirty_arr.count <= 64) {
        for (NSDictionary *rd in dirty_arr) {
            CGRect r = CGRectZero;
            if (CGRectMakeWithDictionaryRepresentation((__bridge CFDictionaryRef)rd, &r) &&
                r.size.width > 0 && r.size.height > 0) {
                uint32_t x = static_cast<uint32_t>(std::max(0.0, std::floor(r.origin.x)));
                uint32_t y = static_cast<uint32_t>(std::max(0.0, std::floor(r.origin.y)));
                uint32_t w = static_cast<uint32_t>(std::ceil(r.origin.x + r.size.width)) - x;
                uint32_t h = static_cast<uint32_t>(std::ceil(r.origin.y + r.size.height)) - y;
                rects[rect_count][0] = x;
                rects[rect_count][1] = y;
                rects[rect_count][2] = w;
                rects[rect_count][3] = h;
                rect_count++;
            }
        }
    }
    if (rect_count == 0) {
        rects[0][0] = 0;
        rects[0][1] = 0;
        rects[0][2] = g_eng.width;
        rects[0][3] = g_eng.height;
        rect_count = 1;
    }

    CVPixelBufferLockBaseAddress(pix, kCVPixelBufferLock_ReadOnly);
    const auto *base = static_cast<const uint8_t *>(CVPixelBufferGetBaseAddress(pix));
    const size_t stride = CVPixelBufferGetBytesPerRow(pix);
    if (base) {
        (void)g_eng.upload_and_flip(base, stride, rects, rect_count);
    }
    CVPixelBufferUnlockBaseAddress(pix, kCVPixelBufferLock_ReadOnly);
    CFRelease(sample);
}
@end

static void print_usage(const char *prog) {
    printf("Usage: %s [options]\n"
           "  --list                    Probe physical HDMI/DisplayPort connectors & EDID modes\n"
           "  --test-pattern            Display SMPTE color bars directly on external monitor\n"
           "  --connector any|dp|hdmi   Select target physical connector (default: any)\n"
           "  --mode WxH[@Hz]           Select resolution & refresh rate (e.g. 3840x2160@60, 2560x1440@144)\n"
           "  --fps N                   Override capture frame rate\n"
           "  --left                    Arrange virtual display to the left of main display\n"
           "  --only                    Disable built-in/other Mac displays while active (restored on exit)\n"
           "  --cpu-copy                Use Write-Combining BAR1 CPU copies instead of 0xCAB5 Copy Engine\n"
           "  --hw-cursor               Drive 128x128 hardware PIO cursor instead of ScreenCaptureKit cursor\n"
           "  --seconds N               Automatically exit after N seconds\n",
           prog);
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const char *connector = "any";
        const char *mode_spec = nullptr;
        bool list_only = false;
        bool test_pattern = false;
        bool arrange_left = false;
        bool only_display = false;
        bool cpu_copy = false;
        bool hw_cursor = false;
        double fps = 0.0;
        double run_seconds = 0.0;

        for (int i = 1; i < argc; i++) {
            if (strcmp(argv[i], "--list") == 0 || strcmp(argv[i], "--probe") == 0) list_only = true;
            else if (strcmp(argv[i], "--test-pattern") == 0) test_pattern = true;
            else if (strcmp(argv[i], "--left") == 0) arrange_left = true;
            else if (strcmp(argv[i], "--only") == 0) only_display = true;
            else if (strcmp(argv[i], "--cpu-copy") == 0) cpu_copy = true;
            else if (strcmp(argv[i], "--hw-cursor") == 0) hw_cursor = true;
            else if (strcmp(argv[i], "--connector") == 0 && i + 1 < argc) connector = argv[++i];
            else if (strcmp(argv[i], "--mode") == 0 && i + 1 < argc) mode_spec = argv[++i];
            else if (strcmp(argv[i], "--fps") == 0 && i + 1 < argc) fps = atof(argv[++i]);
            else if (strcmp(argv[i], "--seconds") == 0 && i + 1 < argc) run_seconds = atof(argv[++i]);
            else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
                print_usage(argv[0]);
                return 0;
            } else {
                fprintf(stderr, "Unknown option: %s\n", argv[i]);
                print_usage(argv[0]);
                return 2;
            }
        }

        if (list_only) return cmd_list_outputs();

        if (!g_eng.init(connector, mode_spec, cpu_copy)) {
            g_eng.shutdown();
            return 1;
        }

        signal(SIGINT, [](int) { clean_exit(0); });
        signal(SIGTERM, [](int) { clean_exit(0); });

        if (test_pattern) {
            g_eng.draw_test_pattern(1U);
            double wait_s = (run_seconds > 0.0) ? run_seconds : 5.0;
            printf("[nvgpu-desktop] Showing SMPTE test pattern for %.1f s...\n", wait_s);
            usleep(static_cast<useconds_t>(wait_s * 1e6));
            clean_exit(0);
        }

        /* Prevent macOS display idle sleep while external eGPU desktop is active */
        IOPMAssertionCreateWithName(kIOPMAssertionTypePreventUserIdleDisplaySleep,
                                    kIOPMAssertionLevelOn,
                                    CFSTR("NVGPU External eGPU Display"),
                                    &g_pm_assert);

        /* Instantiate private CoreGraphics CGVirtualDisplay dynamically */
        Class desc_cls = objc_getClass("CGVirtualDisplayDescriptor");
        Class mode_cls = objc_getClass("CGVirtualDisplayMode");
        Class set_cls  = objc_getClass("CGVirtualDisplaySettings");
        Class disp_cls = objc_getClass("CGVirtualDisplay");
        if (!desc_cls || !mode_cls || !set_cls || !disp_cls) {
            fprintf(stderr, "[nvgpu-desktop] CGVirtualDisplay classes unavailable on this macOS build.\n");
            clean_exit(1);
        }

        uint32_t hz = std::max(60U, (g_eng.mode.refresh_mhz + 500U) / 1000U);
        double mm_w = g_eng.output.width_mm  ? g_eng.output.width_mm  : (g_eng.width * 25.4 / 96.0);
        double mm_h = g_eng.output.height_mm ? g_eng.output.height_mm : (g_eng.height * 25.4 / 96.0);

        NVGPUVirtualDisplayDescriptor *desc = [[desc_cls alloc] init];
        desc.queue = dispatch_get_main_queue();
        desc.name = g_eng.output.monitor_name[0] ? @(g_eng.output.monitor_name) : @"NVIDIA External Display";
        desc.maxPixelsWide = g_eng.width;
        desc.maxPixelsHigh = g_eng.height;
        desc.sizeInMillimeters = CGSizeMake(mm_w, mm_h);
        desc.vendorID = 0x10deU;
        desc.productID = g_eng.output.edid_product_id ? g_eng.output.edid_product_id : g_eng.dev_info.pci_device_id;
        desc.serialNum = g_eng.output.edid_serial ? g_eng.output.edid_serial : 1U;

        NVGPUVirtualDisplay *vdisp = [[disp_cls alloc] initWithDescriptor:desc];
        if (!vdisp) {
            fprintf(stderr, "[nvgpu-desktop] WindowServer refused CGVirtualDisplay creation (run inside an active macOS GUI login session).\n");
            clean_exit(1);
        }

        NVGPUVirtualDisplayMode *vmode = [[mode_cls alloc] initWithWidth:g_eng.width
                                                                  height:g_eng.height
                                                             refreshRate:static_cast<CGFloat>(hz)];
        NVGPUVirtualDisplaySettings *vset = [[set_cls alloc] init];
        vset.hiDPI = 0;
        vset.modes = @[vmode];
        if (![vdisp applySettings:vset]) {
            fprintf(stderr, "[nvgpu-desktop] Failed to apply %ux%u@%uHz settings to CGVirtualDisplay.\n",
                    g_eng.width, g_eng.height, hz);
            clean_exit(1);
        }

        g_retained_objs[0] = vdisp;
        g_vdisp_id = vdisp.displayID;

        if (arrange_left) {
            CGRect main_bounds = CGDisplayBounds(CGMainDisplayID());
            CGDisplayConfigRef cfg = nullptr;
            if (CGBeginDisplayConfiguration(&cfg) == kCGErrorSuccess) {
                CGConfigureDisplayOrigin(cfg, g_vdisp_id,
                                         -static_cast<int32_t>(g_eng.width),
                                         static_cast<int32_t>(main_bounds.origin.y));
                CGCompleteDisplayConfiguration(cfg, kCGConfigureForAppOnly);
            }
        }

        if (only_display) {
            usleep(400000);
            CGDirectDisplayID online[16];
            uint32_t cnt = 0;
            if (CGDisplayIsOnline(g_vdisp_id) && CGGetOnlineDisplayList(16, online, &cnt) == kCGErrorSuccess) {
                uint32_t others = 0;
                for (uint32_t i = 0; i < cnt; i++) {
                    if (online[i] != g_vdisp_id) g_disabled_displays[others++] = online[i];
                }
                g_disabled_count = others;
                if (others > 0 && !configure_displays_enabled(g_disabled_displays, others, false)) {
                    g_disabled_count = 0;
                    fprintf(stderr, "[nvgpu-desktop] Warning: macOS declined --only display switch.\n");
                }
            }
        }

        dispatch_queue_t render_q = dispatch_queue_create("com.local.nvgpu.desktop.render", DISPATCH_QUEUE_SERIAL);
        dispatch_queue_t sample_q = dispatch_queue_create("com.local.nvgpu.desktop.sample", DISPATCH_QUEUE_SERIAL);
        NVGPUSCStreamDelegate *delegate = [[NVGPUSCStreamDelegate alloc] init];
        delegate.renderQueue = render_q;
        g_retained_objs[2] = delegate;

        /* Open ScreenCaptureKit SCStream for our CGVirtualDisplay */
        [SCShareableContent getShareableContentExcludingDesktopWindows:NO
                                                   onScreenWindowsOnly:NO
                                                     completionHandler:^(SCShareableContent *content, NSError *err) {
            if (err || !content) {
                fprintf(stderr, "[nvgpu-desktop] Screen Recording permission required for ScreenCaptureKit: %s\n",
                        err ? err.localizedDescription.UTF8String : "no content");
                clean_exit(1);
            }
            SCDisplay *target_sc = nil;
            for (SCDisplay *d in content.displays) {
                if (d.displayID == g_vdisp_id) {
                    target_sc = d;
                    break;
                }
            }
            if (!target_sc) {
                fprintf(stderr, "[nvgpu-desktop] Virtual display %u not found in SCShareableContent.\n", g_vdisp_id);
                clean_exit(1);
            }

            SCContentFilter *filter = [[SCContentFilter alloc] initWithDisplay:target_sc excludingWindows:@[]];
            SCStreamConfiguration *cfg = [[SCStreamConfiguration alloc] init];
            cfg.width = g_eng.width;
            cfg.height = g_eng.height;
            cfg.pixelFormat = kCVPixelFormatType_32BGRA;
            cfg.showsCursor = hw_cursor ? NO : YES;
            cfg.queueDepth = 3;
            double cap_fps = (fps > 0.0 && fps < hz) ? fps : (hz * 2.0);
            cfg.minimumFrameInterval = CMTimeMake(1000, static_cast<int32_t>(cap_fps * 1000.0));

            SCStream *stream = [[SCStream alloc] initWithFilter:filter configuration:cfg delegate:delegate];
            NSError *add_err = nil;
            if (![stream addStreamOutput:delegate type:SCStreamOutputTypeScreen sampleHandlerQueue:sample_q error:&add_err]) {
                fprintf(stderr, "[nvgpu-desktop] Failed to attach SCStreamOutput: %s\n",
                        add_err.localizedDescription.UTF8String);
                clean_exit(1);
            }
            g_retained_objs[1] = stream;
            [stream startCaptureWithCompletionHandler:^(NSError *start_err) {
                if (start_err) {
                    fprintf(stderr, "[nvgpu-desktop] SCStream startCapture failed: %s\n",
                            start_err.localizedDescription.UTF8String);
                    clean_exit(1);
                }
                printf("[nvgpu-desktop] Desktop extended onto virtual display %u (press Ctrl-C to stop).\n", g_vdisp_id);
            }];
        }];

        /* Optional 120/144 Hz hardware PIO cursor tracker when --hw-cursor is enabled */
        if (hw_cursor && g_eng.cursor_cpu) {
            dispatch_source_t cur_timer = dispatch_source_create(DISPATCH_SOURCE_TYPE_TIMER, 0, 0, render_q);
            dispatch_source_set_timer(cur_timer, DISPATCH_TIME_NOW, NSEC_PER_SEC / std::max(60U, hz), NSEC_PER_MSEC);
            static uint64_t last_hash = 0;
            static int32_t last_hot_x = 0, last_hot_y = 0;
            static uint64_t last_img_ms = 0;
            dispatch_source_set_event_handler(cur_timer, ^{
                if (g_stopping.load() || !g_vdisp_id) return;
                uint64_t now_ms = mono_us() / 1000ULL;
                uint32_t cur_px[NVGPU_DISP_CURSOR_SIDE * NVGPU_DISP_CURSOR_SIDE]{};
                bool img_changed = false;
                if (now_ms - last_img_ms >= 50ULL) {
                    last_img_ms = now_ms;
                    NSCursor *cur = [NSCursor currentSystemCursor];
                    NSImage *img = cur.image;
                    CGSize sz = img ? img.size : CGSizeZero;
                    CGImageRef cg = img ? [img CGImageForProposedRect:nullptr context:nil hints:nil] : nullptr;
                    if (cg && sz.width >= 1 && sz.height >= 1) {
                        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
                        CGContextRef bm = CGBitmapContextCreate(cur_px, NVGPU_DISP_CURSOR_SIDE, NVGPU_DISP_CURSOR_SIDE,
                                                                8, NVGPU_DISP_CURSOR_SIDE * 4, cs,
                                                                static_cast<uint32_t>(kCGImageAlphaPremultipliedFirst) |
                                                                static_cast<uint32_t>(kCGBitmapByteOrder32Little));
                        CGColorSpaceRelease(cs);
                        if (bm) {
                            double sc = std::min(1.0, std::min(double(NVGPU_DISP_CURSOR_SIDE) / sz.width,
                                                               double(NVGPU_DISP_CURSOR_SIDE) / sz.height));
                            double cw = sz.width * sc, ch = sz.height * sc;
                            CGContextDrawImage(bm, CGRectMake(0, NVGPU_DISP_CURSOR_SIDE - ch, cw, ch), cg);
                            CGContextRelease(bm);
                            NSPoint hs = cur.hotSpot;
                            last_hot_x = static_cast<int32_t>(lround(hs.x * sc));
                            last_hot_y = static_cast<int32_t>(lround(hs.y * sc));
                            uint64_t h = 0xcbf29ce484222325ULL;
                            for (uint32_t v : cur_px) h = (h ^ v) * 0x100000001b3ULL;
                            if (h != last_hash) {
                                last_hash = h;
                                img_changed = true;
                            }
                        }
                    }
                }
                CGRect b = CGDisplayBounds(g_vdisp_id);
                CGEventRef ev = CGEventCreate(nullptr);
                CGPoint pt = ev ? CGEventGetLocation(ev) : CGPointMake(-1e6, -1e6);
                if (ev) CFRelease(ev);
                bool inside = CGRectContainsPoint(b, pt) && b.size.width > 0;
                int32_t cx = 0, cy = 0;
                if (inside) {
                    double scale = g_eng.width / b.size.width;
                    cx = static_cast<int32_t>((pt.x - b.origin.x) * scale) - last_hot_x;
                    cy = static_cast<int32_t>((pt.y - b.origin.y) * scale) - last_hot_y;
                }
                g_eng.update_hw_cursor(inside, cx, cy, img_changed ? cur_px : nullptr);
            });
            g_retained_objs[3] = cur_timer;
            dispatch_resume(cur_timer);
        }

        if (run_seconds > 0.0) {
            dispatch_after(dispatch_time(DISPATCH_TIME_NOW, static_cast<int64_t>(run_seconds * NSEC_PER_SEC)),
                           dispatch_get_main_queue(), ^{
                clean_exit(0);
            });
        }

        dispatch_main();
    }
}
