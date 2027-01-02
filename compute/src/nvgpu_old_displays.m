/* SPDX-License-Identifier: MIT */
/*
 * nvgpu_old_displays.m — Inspect and clean up stale disconnected macOS
 * CGVirtualDisplay profiles in ColorSync's device registry.
 *
 * macOS permanently records every virtual display UUID in
 * /Library/Caches/ColorSync/com.apple.colorsync.devices; once dozens accumulate,
 * WindowServer/ColorSync can stall all displays every ~5 seconds.
 *
 * Usage:
 *   nvgpu-old-displays                         List all remembered displays & timing
 *   nvgpu-old-displays --ids                   Print only stale disconnected 0x10de UUIDs
 *   sudo nvgpu-old-displays --forget BAK ID..  Back up ColorSync db to BAK and unregister IDs
 *   sudo nvgpu-old-displays --forget-all BAK   Back up ColorSync db to BAK and unregister all stale 0x10de IDs
 *
 * Adapted from geerlingguy/windfall hosts/mac/old_displays.m (MIT).
 */
#import <ApplicationServices/ApplicationServices.h>
#import <Foundation/Foundation.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static NSString *const kColorSyncDevicesPath = @"/Library/Caches/ColorSync/com.apple.colorsync.devices";

static BOOL is_nvgpu_virtual_profile(NSURL *url, uint32_t *out_vendor, uint32_t *out_product) {
    *out_vendor = 0;
    *out_product = 0;
    ColorSyncProfileRef profile = url ? ColorSyncProfileCreateWithURL((__bridge CFURLRef)url, NULL) : NULL;
    if (!profile) return NO;
    NSData *tag = CFBridgingRelease(ColorSyncProfileCopyTag(profile, CFSTR("mmod")));
    CFRelease(profile);
    if (!tag || tag.length < 16) return NO;
    uint32_t words[4] = {0};
    memcpy(words, tag.bytes, sizeof(words));
    *out_vendor  = CFSwapInt32BigToHost(words[2]);
    *out_product = CFSwapInt32BigToHost(words[3]);
    return (*out_vendor == 0x10deU);
}

static bool collect_profile_cb(CFDictionaryRef info, void *ctx) {
    NSDictionary *dict = (__bridge NSDictionary *)info;
    if ([dict[(__bridge id)kColorSyncDeviceClass] isEqual:(__bridge id)kColorSyncDisplayDeviceClass]) {
        [(__bridge NSMutableArray *)ctx addObject:[NSDictionary dictionaryWithDictionary:dict]];
    }
    return true;
}

static NSString *cfuuid_string(id val) {
    if (val && CFGetTypeID((__bridge CFTypeRef)val) == CFUUIDGetTypeID()) {
        return CFBridgingRelease(CFUUIDCreateString(NULL, (__bridge CFUUIDRef)val));
    }
    return nil;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        const BOOL ids_only   = (argc == 2 && strcmp(argv[1], "--ids") == 0);
        const BOOL forget_ids = (argc >= 4 && strcmp(argv[1], "--forget") == 0);
        const BOOL forget_all = (argc == 3 && strcmp(argv[1], "--forget-all") == 0);
        if (argc != 1 && !ids_only && !forget_ids && !forget_all) {
            fprintf(stderr,
                    "Usage: %s [--ids | --forget <backup_path> <uuid>... | --forget-all <backup_path>]\n",
                    argv[0]);
            return 2;
        }

        NSMutableSet<NSString *> *online = [NSMutableSet set];
        CGDirectDisplayID disp_list[64];
        uint32_t disp_count = 0;
        CGError cg_err = CGGetOnlineDisplayList(64, disp_list, &disp_count);
        for (uint32_t i = 0; cg_err == kCGErrorSuccess && i < disp_count; i++) {
            NSString *u = cfuuid_string(CFBridgingRelease(CGDisplayCreateUUIDFromDisplayID(disp_list[i])));
            if (u) [online addObject:u];
        }
        if (!forget_ids && !forget_all && (online.count == 0 || online.count != disp_count)) {
            fprintf(stderr,
                    "[nvgpu-old-displays] Could not query active displays from WindowServer (run from the logged-in GUI user session).\n");
            return 1;
        }

        NSMutableArray<NSDictionary *> *rows = [NSMutableArray array];
        const CFAbsoluteTime t0 = CFAbsoluteTimeGetCurrent();
        ColorSyncIterateDeviceProfiles(collect_profile_cb, (__bridge void *)rows);
        const double elapsed_ms = (CFAbsoluteTimeGetCurrent() - t0) * 1000.0;

        NSMutableDictionary<NSString *, id> *stale_nvgpu = [NSMutableDictionary dictionary];
        NSMutableSet<NSString *> *seen = [NSMutableSet set];
        for (NSDictionary *row in rows) {
            NSString *u = cfuuid_string(row[(__bridge id)kColorSyncDeviceID]);
            if (!u || [seen containsObject:u]) continue;
            [seen addObject:u];

            id url  = row[(__bridge id)kColorSyncDeviceProfileURL];
            id name = row[(__bridge id)kColorSyncDeviceDescription];
            if ([name isKindOfClass:NSDictionary.class]) name = [name allValues].firstObject;

            uint32_t vendor = 0, product = 0;
            const BOOL ours = is_nvgpu_virtual_profile([url isKindOfClass:NSURL.class] ? url : nil,
                                                       &vendor, &product);
            const BOOL is_online = [online containsObject:u];
            if (ours && !is_online) {
                stale_nvgpu[u] = row[(__bridge id)kColorSyncDeviceID];
            }
            if (argc == 1) {
                printf("%-14s %s  vendor=0x%04x product=0x%04x  %s\n",
                       is_online ? "connected" : (ours ? "stale-nvgpu" : "disconnected"),
                       u.UTF8String, vendor, product,
                       [name description].UTF8String ?: "Display");
            } else if (ids_only && ours && !is_online) {
                printf("%s\n", u.UTF8String);
            }
        }

        if (argc == 1) {
            printf("ColorSync remembers %lu display(s); %lu stale NVGPU virtual display(s) (scan took %.1f ms).\n",
                   (unsigned long)seen.count, (unsigned long)stale_nvgpu.count, elapsed_ms);
        }
        if (!forget_ids && !forget_all) return 0;

        if (geteuid() != 0) {
            fprintf(stderr, "[nvgpu-old-displays] Root privileges (sudo) are required to unregister ColorSync devices.\n");
            return 1;
        }

        NSArray<NSString *> *targets = nil;
        if (forget_all) {
            targets = stale_nvgpu.allKeys;
        } else {
            NSMutableArray<NSString *> *explicit_ids = [NSMutableArray array];
            for (int i = 3; i < argc; i++) {
                NSString *id_str = @(argv[i]);
                if (!stale_nvgpu[id_str]) {
                    fprintf(stderr, "[nvgpu-old-displays] %s is not a stale NVGPU virtual display; aborting without changes.\n",
                            argv[i]);
                    return 1;
                }
                [explicit_ids addObject:id_str];
            }
            targets = explicit_ids;
        }

        if (targets.count == 0) {
            printf("No stale NVGPU virtual displays to remove.\n");
            return 0;
        }

        NSString *backup_path = @(argv[2]);
        if ([NSFileManager.defaultManager fileExistsAtPath:kColorSyncDevicesPath]) {
            [NSFileManager.defaultManager removeItemAtPath:backup_path error:nil];
            NSError *cp_err = nil;
            if (![NSFileManager.defaultManager copyItemAtPath:kColorSyncDevicesPath
                                                       toPath:backup_path
                                                        error:&cp_err]) {
                fprintf(stderr, "[nvgpu-old-displays] Failed to back up ColorSync registry to %s: %s\n",
                        argv[2], cp_err.localizedDescription.UTF8String);
                return 1;
            }
        }

        int failed = 0;
        for (NSString *id_str in targets) {
            CFUUIDRef uuid_ref = (__bridge CFUUIDRef)stale_nvgpu[id_str];
            if (!ColorSyncUnregisterDevice(kColorSyncDisplayDeviceClass, uuid_ref)) {
                failed++;
            }
        }
        printf("Unregistered %lu stale NVGPU virtual display(s) (backup: %s, refused: %d).\n",
               (unsigned long)(targets.count - (NSUInteger)failed), argv[2], failed);
        return failed != 0 ? 1 : 0;
    }
}
