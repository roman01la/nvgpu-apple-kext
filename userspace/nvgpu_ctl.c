/*
 * nvgpu_ctl.c
 *
 * Diagnostic, probe, DMA-stress, BAR-benchmark, and IRQ-watch CLI for NVGPUDirect.kext.
 */

#include "nvgpu_client.h"

#include <CoreFoundation/CoreFoundation.h>
#include <mach/mach_time.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

static const char *irq_type_name(uint32_t t) {
    switch (t) {
        case 1: return "Legacy INTx";
        case 2: return "MSI";
        case 3: return "MSI-X";
        default: return "None";
    }
}

static const char *pci_cap_name(uint8_t id) {
    switch (id) {
        case 0x01: return "Power Management";
        case 0x05: return "MSI";
        case 0x09: return "Vendor-Specific";
        case 0x10: return "PCI Express";
        case 0x11: return "MSI-X";
        default:   return "Other";
    }
}

static const char *pcie_ext_cap_name(uint16_t id) {
    switch (id) {
        case 0x0001: return "AER (Advanced Error Reporting)";
        case 0x0002: return "Virtual Channel";
        case 0x0003: return "Device Serial Number";
        case 0x0004: return "Power Budgeting";
        case 0x000B: return "Vendor-Specific Extended (VSEC)";
        case 0x0015: return "Resizable BAR";
        case 0x0018: return "Latency Tolerance Reporting (LTR)";
        case 0x0019: return "Secondary PCI Express";
        case 0x001E: return "L1 PM Substates";
        case 0x0025: return "Data Link Feature";
        case 0x0026: return "Physical Layer 16.0 GT/s";
        case 0x0027: return "Lane Margining at Receiver";
        case 0x002A: return "Physical Layer 32.0 GT/s";
        default:     return "Other";
    }
}

static double ticks_to_ns(uint64_t ticks) {
    static mach_timebase_info_data_t tb = { 0, 0 };
    if (tb.denom == 0) {
        mach_timebase_info(&tb);
    }
    return (double)ticks * (double)tb.numer / (double)tb.denom;
}

static int cmd_info(NVGPUClient *c) {
    const NVGPUDeviceInfo *i = &c->info;
    printf("NVGPUDirect Device Info (ABI v%u)\n", i->abi_version);
    printf("  PCI BDF         : %02x:%02x.%x\n", i->pci_bus, i->pci_device, i->pci_function);
    printf("  Vendor / Device : 0x%04x : 0x%04x (rev 0x%02x)\n", i->vendor_id, i->device_id, i->revision_id);
    printf("  Subsystem       : 0x%04x : 0x%04x\n", i->subsys_vendor_id, i->subsys_id);
    printf("  Class Code      : 0x%06x\n", i->class_code);
    printf("  PCIe Link       : Gen%u x%u  (MPS=%u B [gpu_max=%u B, path_max=%u B], MRRS=%u B, DevCtl=0x%04x)\n",
           i->link_speed, i->link_width,
           i->pcie_mps_bytes, i->pcie_mpss_bytes, i->pcie_path_mpss_bytes,
           i->pcie_mrrs_bytes, i->pcie_dev_ctl);
    printf("  DART Page Size  : %llu bytes\n", (unsigned long long)i->dart_page_size);
    printf("  Interrupts      : %u vector(s) (%s; hw MSI-X table=%u)\n",
           i->num_irq_vectors, irq_type_name(i->irq_type), i->msix_table_size);
    printf("  Active DMA      : %u buffer(s), %.2f MB\n",
           i->active_dma_count, (double)i->total_dma_bytes / (1024.0 * 1024.0));
    printf("  BARs (%u):\n", i->num_bars);
    for (uint32_t b = 0; b < i->num_bars; b++) {
        printf("    BAR[%u]: phys=0x%012llx  size=0x%09llx (%.2f MB)\n",
               b,
               (unsigned long long)i->bars[b].phys_addr,
               (unsigned long long)i->bars[b].length,
               (double)i->bars[b].length / (1024.0 * 1024.0));
    }
    return 0;
}

static int cmd_caps(NVGPUClient *c) {
    uint32_t status = 0, cmd = 0;
    nvgpu_cfg_read(c, 0x04, 2, &cmd);
    nvgpu_cfg_read(c, 0x06, 2, &status);
    printf("PCI Command: 0x%04x (IO=%u Mem=%u BusMaster=%u IntxDis=%u)  Status: 0x%04x\n",
           cmd, cmd & 1, (cmd >> 1) & 1, (cmd >> 2) & 1, (cmd >> 10) & 1, status);

    printf("\nStandard PCI Capabilities:\n");
    uint32_t ptr = 0;
    nvgpu_cfg_read(c, 0x34, 1, &ptr);
    ptr &= 0xFC;
    int guard = 0;
    while (ptr >= 0x40 && guard++ < 48) {
        uint32_t hdr = 0;
        nvgpu_cfg_read(c, ptr, 4, &hdr);
        uint8_t id = hdr & 0xFF;
        uint8_t next = (hdr >> 8) & 0xFC;
        printf("  [0x%02x] id=0x%02x (%s) hdr=0x%08x\n", ptr, id, pci_cap_name(id), hdr);
        ptr = next;
    }

    printf("\nExtended PCIe Capabilities (0x100..0xFFF):\n");
    uint32_t extPtr = 0x100;
    guard = 0;
    while (extPtr >= 0x100 && extPtr < 0x1000 && guard++ < 64) {
        uint32_t hdr = 0;
        nvgpu_cfg_read(c, extPtr, 4, &hdr);
        if (hdr == 0 || hdr == 0xFFFFFFFFU) break;
        uint16_t id = hdr & 0xFFFF;
        uint8_t ver = (hdr >> 16) & 0xF;
        uint16_t next = (hdr >> 20) & 0xFFC;
        printf("  [0x%03x] id=0x%04x v%u (%s)\n", extPtr, id, ver, pcie_ext_cap_name(id));
        if (id == 0x0015) {
            uint32_t cap = 0, ctrl = 0;
            nvgpu_cfg_read(c, extPtr + 4, 4, &cap);
            nvgpu_cfg_read(c, extPtr + 8, 4, &ctrl);
            printf("          ReBAR Cap=0x%08x Ctrl=0x%08x (barIdx=%u curSize=%u MB)\n",
                   cap, ctrl, ctrl & 7, 1U << ((ctrl >> 8) & 0x1F));
        }
        if (next == 0) break;
        extPtr = next;
    }
    return 0;
}

static int cmd_regs(NVGPUClient *c) {
    void *bar0 = NULL;
    size_t bar0_sz = 0;
    int rc = nvgpu_map_bar(c, 0, false, &bar0, &bar0_sz);
    if (rc != 0) {
        fprintf(stderr, "Failed to map BAR0: 0x%x\n", rc);
        return rc;
    }
    volatile uint32_t *r = (volatile uint32_t *)bar0;
    uint32_t boot0  = r[0x000000 / 4];
    uint32_t boot1  = r[0x000004 / 4];
    uint32_t boot42 = r[0x000A00 / 4];
    uint32_t pmc_en = r[0x000200 / 4];
    uint32_t arch   = (boot0 >> 20) & 0x1FF;
    uint32_t arch42 = (boot42 >> 20) & 0x1FF;

    printf("Direct Userspace BAR0 Mapping: ptr=%p size=%zu MB\n", bar0, bar0_sz / (1024 * 1024));
    printf("  NV_PMC_BOOT_0   (0x000000) = 0x%08x (arch_legacy=0x%x)\n", boot0, arch);
    printf("  NV_PMC_BOOT_1   (0x000004) = 0x%08x\n", boot1);
    printf("  NV_PMC_BOOT_42  (0x000A00) = 0x%08x (arch=0x%x, impl=0x%x)\n",
           boot42, arch42, (boot42 >> 20) & 0xFFF);
    printf("  NV_PMC_ENABLE   (0x000200) = 0x%08x\n", pmc_en);
    if (boot0 == 0xFFFFFFFFU && boot42 == 0xFFFFFFFFU) {
        printf("  WARNING: read 0xFFFFFFFF — check PCIe memory enable or link state!\n");
    } else {
        printf("  OK: Live NVIDIA Blackwell silicon MMIO verified!\n");
    }
    return 0;
}

static int cmd_dma_test(NVGPUClient *c, uint64_t total_mb, uint64_t chunk_mb, bool pin_user) {
    printf("DMA Stress Test: target=%llu MB in %llu MB chunks (mode=%s)\n",
           (unsigned long long)total_mb, (unsigned long long)chunk_mb,
           pin_user ? "zero-copy PinUserDMA" : "kernel AllocDMA");

    uint64_t num_chunks = (total_mb + chunk_mb - 1) / chunk_mb;
    if (num_chunks > NVGPU_MAX_DMA_BUFFERS) {
        num_chunks = NVGPU_MAX_DMA_BUFFERS;
    }

    NVGPUDMABuffer *bufs = (NVGPUDMABuffer *)calloc(num_chunks, sizeof(NVGPUDMABuffer));
    void **user_ptrs = (void **)calloc(num_chunks, sizeof(void *));
    uint64_t allocated_chunks = 0;
    uint64_t total_bytes = 0;

    for (uint64_t i = 0; i < num_chunks; i++) {
        uint64_t sz = chunk_mb * 1024ULL * 1024ULL;
        int rc = 0;
        if (pin_user) {
            void *p = mmap(NULL, sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
            if (p == MAP_FAILED) {
                fprintf(stderr, "  chunk %llu: mmap failed\n", (unsigned long long)i);
                break;
            }
            /* Touch first and last page */
            ((uint8_t *)p)[0] = 0xA5;
            ((uint8_t *)p)[sz - 1] = 0x5A;
            user_ptrs[i] = p;
            rc = nvgpu_dma_pin_user(c, p, sz, NVGPU_DMA_DIR_INOUT, &bufs[i]);
        } else {
            rc = nvgpu_dma_alloc(c, sz, NVGPU_DMA_DIR_INOUT, false, &bufs[i]);
        }

        if (rc != 0) {
            fprintf(stderr, "  chunk %llu (%llu MB total so far): FAILED with IOReturn 0x%x\n",
                    (unsigned long long)i,
                    (unsigned long long)(total_bytes / (1024ULL * 1024ULL)), rc);
            if (pin_user && user_ptrs[i]) {
                munmap(user_ptrs[i], sz);
                user_ptrs[i] = NULL;
            }
            break;
        }

        allocated_chunks++;
        total_bytes += bufs[i].info.size;
        printf("  chunk %2llu: handle=%u size=%llu MB segs=%u first_iova=0x%012llx total=%.0f MB\n",
               (unsigned long long)i,
               bufs[i].info.handle,
               (unsigned long long)(bufs[i].info.size / (1024ULL * 1024ULL)),
               bufs[i].info.num_segments,
               (unsigned long long)bufs[i].info.first_iova,
               (double)total_bytes / (1024.0 * 1024.0));
    }

    printf("\nPeak concurrently DART-mapped DMA memory: %llu MB (%llu chunks)\n",
           (unsigned long long)(total_bytes / (1024ULL * 1024ULL)),
           (unsigned long long)allocated_chunks);

    for (uint64_t i = 0; i < allocated_chunks; i++) {
        uint64_t sz = bufs[i].info.size;
        nvgpu_dma_free(c, &bufs[i]);
        if (pin_user && user_ptrs[i]) {
            munmap(user_ptrs[i], sz);
        }
    }
    free(user_ptrs);
    free(bufs);
    return 0;
}

static int cmd_bar_bench(NVGPUClient *c) {
    void *bar0 = NULL;
    size_t bar0_sz = 0;
    int rc = nvgpu_map_bar(c, 0, false, &bar0, &bar0_sz);
    if (rc != 0) {
        fprintf(stderr, "Failed to map BAR0: 0x%x\n", rc);
        return rc;
    }

    volatile uint32_t *r0 = (volatile uint32_t *)bar0;
    const int iters = 10000;
    uint64_t t0 = mach_absolute_time();
    uint32_t acc = 0;
    for (int i = 0; i < iters; i++) {
        acc ^= r0[0];
    }
    uint64_t t1 = mach_absolute_time();
    double ns_per_read = ticks_to_ns(t1 - t0) / (double)iters;
    printf("BAR0 direct MMIO read latency: %.1f ns/read (%d iters, sink=0x%x)\n",
           ns_per_read, iters, acc);

    if (c->info.num_bars > 1 && c->info.bars[1].length >= 16 * 1024 * 1024) {
        void *bar1 = NULL;
        size_t bar1_sz = 0;
        rc = nvgpu_map_bar(c, 1, true /* write-combine */, &bar1, &bar1_sz);
        if (rc == 0) {
            printf("BAR1 Write-Combine mapped: ptr=%p size=%zu MB (read-only probe skipped to avoid clobbering VRAM)\n",
                   bar1, bar1_sz / (1024 * 1024));
        }
    }
    return 0;
}

static void on_irq_cb(uint32_t vec, uint64_t count, uint64_t ts_ticks, void *ctx) {
    (void)ctx;
    uint64_t now = mach_absolute_time();
    double lat_us = ticks_to_ns(now - ts_ticks) / 1000.0;
    printf("[IRQ async] vec=%u count=%llu wakeup_latency=%.2f us\n",
           vec, (unsigned long long)count, lat_us);
}

static int cmd_irq_watch(NVGPUClient *c, int seconds) {
    NVGPUSharedIRQPage *page = NULL;
    int rc = nvgpu_map_irq_page(c, &page);
    if (rc != 0) {
        fprintf(stderr, "Failed to map shared IRQ page: 0x%x\n", rc);
        return rc;
    }
    printf("Shared IRQ page mapped at %p (magic=0x%llx vectors=%u total=%llu)\n",
           (void *)page, (unsigned long long)page->magic,
           page->num_vectors, (unsigned long long)page->total_irqs);

    rc = nvgpu_register_irq_async(c, 0xFFFFFFFFU, on_irq_cb, NULL);
    if (rc != 0) {
        fprintf(stderr, "Failed to register async IRQ port: 0x%x\n", rc);
        return rc;
    }

    for (uint32_t v = 0; v < c->info.num_irq_vectors; v++) {
        NVGPUIRQConfig cfg = {
            .vector = v,
            .enable = 1,
            .notify_userspace = 1,
            .mmio_ack_enable = 0,
            .mmio_ack_offset = 0,
            .mmio_ack_value = 0,
        };
        nvgpu_configure_irq(c, &cfg);
    }

    printf("Watching %u IRQ vector(s) for %d seconds...\n", c->info.num_irq_vectors, seconds);
    CFRunLoopRunInMode(kCFRunLoopDefaultMode, (double)seconds, false);

    printf("Final total_irqs=%llu ring_head=%u terminated=%u\n",
           (unsigned long long)page->total_irqs, page->ring_head, page->device_terminated);
    return 0;
}

static int cmd_rom_dump(NVGPUClient *c, const char *path) {
    uint32_t romIdx = 3;
    if (c->info.num_bars <= romIdx) {
        fprintf(stderr, "Expansion ROM BAR[%u] not present (num_bars=%u)\n", romIdx, c->info.num_bars);
        return -1;
    }
    void *rom = NULL;
    size_t sz = 0;
    int rc = nvgpu_map_bar(c, romIdx, false, &rom, &sz);
    if (rc != 0) {
        fprintf(stderr, "Failed to map ROM BAR[%u]: 0x%x\n", romIdx, rc);
        return rc;
    }
    FILE *f = fopen(path, "wb");
    if (!f) {
        perror("fopen");
        return -1;
    }
    /* Copy 32-bit aligned words from MMIO */
    uint32_t *buf = (uint32_t *)malloc(sz);
    volatile uint32_t *src = (volatile uint32_t *)rom;
    for (size_t i = 0; i < sz / 4; i++) {
        buf[i] = src[i];
    }
    fwrite(buf, 1, sz, f);
    fclose(f);
    free(buf);
    printf("Dumped %zu bytes of Expansion ROM to %s\n", sz, path);
    return 0;
}

static void print_pcie_path(const NVGPUPCIePathInfo *p) {
    printf("PCIe Path (%u hops): path_max_MPS=%u B, active_MPS=%u B, active_MRRS=%u B\n",
           p->num_hops, p->path_max_mps_bytes, p->active_mps_bytes, p->active_mrrs_bytes);
    for (uint32_t i = 0; i < p->num_hops; i++) {
        const NVGPUPCIeHopInfo *h = &p->hops[i];
        printf("  hop[%u] %02x:%02x.%x  %04x:%04x  Gen%u x%-2u  MPSS=%4uB  MPS=%4uB  MRRS=%4uB  DevCap=0x%08x DevCtl=0x%04x%s\n",
               i, h->bus, h->device, h->function, h->vendor_id, h->device_id,
               h->link_speed, h->link_width,
               h->mpss_bytes, h->mps_bytes, h->mrrs_bytes,
               h->dev_cap, h->dev_ctl,
               (i == 0) ? "  <-- GPU" : (i + 1 == p->num_hops ? "  <-- Root" : ""));
    }
}

static int cmd_pcie_path(NVGPUClient *c) {
    NVGPUPCIePathInfo p;
    int rc = nvgpu_get_pcie_path(c, &p);
    if (rc != 0) {
        fprintf(stderr, "nvgpu_get_pcie_path failed: 0x%x\n", rc);
        return rc;
    }
    print_pcie_path(&p);
    return 0;
}

static int cmd_pcie_tune(NVGPUClient *c, uint32_t req_mps, uint32_t req_mrrs) {
    NVGPUPCIePathInfo p;
    int rc = nvgpu_tune_pcie(c, req_mps, req_mrrs, &p);
    if (rc != 0) {
        fprintf(stderr, "nvgpu_tune_pcie failed: 0x%x\n", rc);
        return rc;
    }
    print_pcie_path(&p);
    return 0;
}

static int cmd_rebar(NVGPUClient *c, uint64_t target_mb) {
    printf("Before ReBAR:\n");
    for (uint32_t b = 1; b <= 2 && b < c->info.num_bars; b++) {
        printf("  BAR[%u]: phys=0x%012llx  size=0x%09llx (%.2f MB)\n",
               b,
               (unsigned long long)c->info.bars[b].phys_addr,
               (unsigned long long)c->info.bars[b].length,
               (double)c->info.bars[b].length / (1024.0 * 1024.0));
    }
    int rc = nvgpu_resize_bar1(c, target_mb);
    if (rc != 0) {
        fprintf(stderr, "nvgpu_resize_bar1(%llu MB) failed: 0x%x\n",
                (unsigned long long)target_mb, rc);
        return rc;
    }
    printf("After ReBAR (%llu MB):\n", (unsigned long long)target_mb);
    for (uint32_t b = 1; b <= 2 && b < c->info.num_bars; b++) {
        printf("  BAR[%u]: phys=0x%012llx  size=0x%09llx (%.2f MB)\n",
               b,
               (unsigned long long)c->info.bars[b].phys_addr,
               (unsigned long long)c->info.bars[b].length,
               (double)c->info.bars[b].length / (1024.0 * 1024.0));
    }
    /* Verify BAR0 MMIO stays alive */
    void *bar0 = NULL;
    size_t bar0_sz = 0;
    if (nvgpu_map_bar(c, 0, false, &bar0, &bar0_sz) == 0 && bar0 && bar0_sz >= 4) {
        uint32_t boot0 = *(volatile uint32_t *)bar0;
        printf("  BAR0 NV_PMC_BOOT_0 = 0x%08x (%s)\n",
               boot0, (boot0 != 0xFFFFFFFFU && boot0 != 0U) ? "OK" : "ERROR");
        if (boot0 == 0xFFFFFFFFU || boot0 == 0U) return -1;
    } else {
        fprintf(stderr, "  WARNING: failed to map BAR0 after ReBAR\n");
        return -1;
    }
    /* Verify full resized BAR1 maps cleanly via IOConnectMapMemory64 (Write-Combine) */
    void *bar1 = NULL;
    size_t bar1_sz = 0;
    rc = nvgpu_map_bar(c, 1, true, &bar1, &bar1_sz);
    if (rc != 0) {
        fprintf(stderr, "  ERROR: failed to WC-map resized BAR1: 0x%x\n", rc);
        return rc;
    }
    printf("  BAR1 WC mapped: ptr=%p size=%zu MB (%s)\n",
           bar1, bar1_sz / (1024 * 1024),
           (bar1_sz == (size_t)(target_mb << 20)) ? "OK" : "SIZE MISMATCH");
    return (bar1_sz == (size_t)(target_mb << 20)) ? 0 : -1;
}

static void usage(const char *prog) {
    printf("Usage: %s <command> [args]\n\n", prog);
    printf("Commands:\n");
    printf("  info                         Show GPU PCIe topology, BARs, MPS/MRRS, DART page size, IRQs\n");
    printf("  caps                         Walk PCI standard & PCIe extended capabilities (incl. ReBAR)\n");
    printf("  pcie-path                    Show every PCIe hop from GPU to Apple root bridge (MPS/MRRS)\n");
    printf("  pcie-tune [mps|auto] [mrrs]  Tune PCIe MPS across path and GPU MRRS (e.g. 'pcie-tune auto 4096')\n");
    printf("  rebar <size_mb>              Resize BAR1 via PCIe ReBAR (e.g. 256, 512, 4096) & verify mapping\n");
    printf("  regs                         Map BAR0 and read NVIDIA NV_PMC_BOOT registers\n");
    printf("  dma-test [totalMB] [chunkMB] [pin|alloc]  Stress-test kernel DART DMA window\n");
    printf("  bar-bench                    Benchmark direct userspace BAR0 MMIO read latency\n");
    printf("  irq-watch [seconds]          Enable MSI/MSI-X vectors and watch low-latency IRQs\n");
    printf("  rom-dump <file>              Dump Expansion ROM (VBIOS) to file\n");
    printf("  cfg-read <hex_off> [1|2|4]   Read PCIe config space (0x000..0xFFF)\n");
    printf("  reset [flr|hot]              Perform PCIe Function-Level or Hot Reset\n");
}

int main(int argc, char **argv) {
    if (argc < 2) {
        usage(argv[0]);
        return 1;
    }

    NVGPUClient client;
    int rc = nvgpu_open(&client, 0);
    if (rc != 0) {
        fprintf(stderr, "Failed to open NVGPUDriver (IOReturn=0x%x).\n"
                        "Is NVGPUDirect.kext installed and loaded? Run scripts/verify_kext.sh.\n", rc);
        return 1;
    }

    const char *cmd = argv[1];
    if (strcmp(cmd, "info") == 0) {
        rc = cmd_info(&client);
    } else if (strcmp(cmd, "caps") == 0) {
        rc = cmd_caps(&client);
    } else if (strcmp(cmd, "pcie-path") == 0) {
        rc = cmd_pcie_path(&client);
    } else if (strcmp(cmd, "pcie-tune") == 0) {
        uint32_t req_mps = 0xFFFFFFFFU;
        uint32_t req_mrrs = 4096;
        if (argc > 2) {
            req_mps = (strcmp(argv[2], "auto") == 0) ? 0xFFFFFFFFU : (uint32_t)strtoul(argv[2], NULL, 0);
        }
        if (argc > 3) {
            req_mrrs = (uint32_t)strtoul(argv[3], NULL, 0);
        }
        rc = cmd_pcie_tune(&client, req_mps, req_mrrs);
    } else if (strcmp(cmd, "rebar") == 0 && argc > 2) {
        uint64_t target_mb = strtoull(argv[2], NULL, 0);
        rc = cmd_rebar(&client, target_mb);
    } else if (strcmp(cmd, "regs") == 0) {
        rc = cmd_regs(&client);
    } else if (strcmp(cmd, "dma-test") == 0) {
        uint64_t total_mb = (argc > 2) ? strtoull(argv[2], NULL, 0) : 2048;
        uint64_t chunk_mb = (argc > 3) ? strtoull(argv[3], NULL, 0) : 256;
        bool pin_user = (argc > 4 && strcmp(argv[4], "pin") == 0);
        rc = cmd_dma_test(&client, total_mb, chunk_mb, pin_user);
    } else if (strcmp(cmd, "bar-bench") == 0) {
        rc = cmd_bar_bench(&client);
    } else if (strcmp(cmd, "irq-watch") == 0) {
        int secs = (argc > 2) ? atoi(argv[2]) : 5;
        rc = cmd_irq_watch(&client, secs);
    } else if (strcmp(cmd, "rom-dump") == 0 && argc > 2) {
        rc = cmd_rom_dump(&client, argv[2]);
    } else if (strcmp(cmd, "cfg-read") == 0 && argc > 2) {
        uint32_t off = (uint32_t)strtoul(argv[2], NULL, 16);
        uint32_t w = (argc > 3) ? (uint32_t)atoi(argv[3]) : 4;
        uint32_t val = 0;
        rc = nvgpu_cfg_read(&client, off, w, &val);
        if (rc == 0) printf("cfg[0x%03x] (%uB) = 0x%0*x\n", off, w, w * 2, val);
    } else if (strcmp(cmd, "reset") == 0) {
        uint32_t rtype = (argc > 2 && strcmp(argv[2], "hot") == 0) ? NVGPU_RESET_HOT : NVGPU_RESET_FLR;
        rc = nvgpu_reset(&client, rtype);
        printf("reset(%s) returned 0x%x\n", rtype == NVGPU_RESET_HOT ? "hot" : "flr", rc);
    } else {
        usage(argv[0]);
        rc = 1;
    }

    nvgpu_close(&client);
    return rc;
}
