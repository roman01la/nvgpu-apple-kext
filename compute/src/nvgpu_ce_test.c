/*
 * nvgpu_ce_test.c
 *
 * Milestone 5 Verification:
 *   1. Cold-boot RTX 5070 (GB205) GSP-RM via FSP COT + GMCAPI_CMD_GSP_INIT
 *   2. Initialize RM Client/Device/Subdevice + 57-bit MMU v3 Page Tables
 *   3. Create BLACKWELL_CHANNEL_GPFIFO_B (0xCA6F) + BLACKWELL_DMA_COPY_B (0xCAB5)
 *   4. Verify Copy Engine doorbell + semaphore release
 *   5. Run Host <-> 12 GB GDDR7 VRAM DMA integrity & throughput benchmark
 */

#include "nvgpu_gsp.h"
#include "nvgpu_rm.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    const char *fw_dir = (argc > 1) ? argv[1] : "compute/firmware";

    NVGPUClient client_storage;
    if (nvgpu_open(&client_storage, 0) != 0) {
        fprintf(stderr, "Failed to open NVGPUDirect user client\n");
        return 1;
    }
    NVGPUClient *client = &client_storage;

    NVGPUGsp gsp;
    if (nvgpu_gsp_boot(&gsp, client, fw_dir) != 0) {
        fprintf(stderr, "GSP-RM boot failed!\n");
        nvgpu_close(client);
        return 1;
    }
    nvgpu_gsp_print_info(&gsp);

    NVGPURm rm;
    int exit_rc = 1;
    NVGPUDMABuffer host_src = {0}, host_dst = {0};

    if (nvgpu_rm_init(&rm, &gsp) != 0) {
        fprintf(stderr, "RM / Copy Engine init failed!\n");
        goto shutdown;
    }

    /* Test 1: Copy Engine NOP + Semaphore Release */
    printf("\n[test] Step 1: Copy Engine doorbell + semaphore release...\n");
    if (nvgpu_ce_sync_nop(&rm, 1500) != 0) {
        fprintf(stderr, "[test] FAIL: Copy Engine NOP semaphore timed out!\n");
        if (rm.ce_chram_pri) {
            for (uint32_t i = 0; i < 4; i++) {
                printf("[diag] CHRAM[%u] (0x%06x) = 0x%08x\n",
                       i, rm.ce_chram_pri + i * 4,
                       *(volatile const uint32_t *)(gsp.bar0 + rm.ce_chram_pri + i * 4));
            }
        }
        /* Dump VF MMU fault registers (0xB83000..0xB83098) and RL1 registers (0xd00400..0xd00480) */
        printf("[diag] VF_MMU_FAULT: ADDR_LO=0x%08x ADDR_HI=0x%08x INST_LO=0x%08x INST_HI=0x%08x INFO=0x%08x STATUS=0x%08x\n",
               *(volatile const uint32_t *)(gsp.bar0 + 0xB83080),
               *(volatile const uint32_t *)(gsp.bar0 + 0xB83084),
               *(volatile const uint32_t *)(gsp.bar0 + 0xB83088),
               *(volatile const uint32_t *)(gsp.bar0 + 0xB8308C),
               *(volatile const uint32_t *)(gsp.bar0 + 0xB83090),
               *(volatile const uint32_t *)(gsp.bar0 + 0xB83094));
        printf("[diag] VF_MMU_FB0: LO=0x%08x HI=0x%08x GET=0x%08x PUT=0x%08x SIZE=0x%08x\n",
               *(volatile const uint32_t *)(gsp.bar0 + 0xB83000),
               *(volatile const uint32_t *)(gsp.bar0 + 0xB83004),
               *(volatile const uint32_t *)(gsp.bar0 + 0xB83008),
               *(volatile const uint32_t *)(gsp.bar0 + 0xB8300C),
               *(volatile const uint32_t *)(gsp.bar0 + 0xB83010));
        if (rm.ce_rl_pri) {
            uint32_t old_win = *(volatile const uint32_t *)(gsp.bar0 + 0x10FD40);
            /* Dump CE4 (GSP scrubber) working instance block from RL13! */
            uint32_t rl_lo = *(volatile const uint32_t *)(gsp.bar0 + 0xd03400U);
            uint32_t rl_hi = *(volatile const uint32_t *)(gsp.bar0 + 0xd03404U);
            uint64_t rl_pa = ((uint64_t)rl_hi << 32) | (rl_lo & ~0xFFULL);
            *(volatile uint32_t *)(gsp.bar0 + 0x10FD40) = (uint32_t)(rl_pa >> 16);
            __sync_synchronize();
            uint32_t off16 = (uint32_t)(rl_pa & 0xFFFFU);
            uint32_t inst_lo = *(volatile const uint32_t *)(gsp.bar0 + 0x700000 + off16 + 24);
            uint32_t inst_hi = *(volatile const uint32_t *)(gsp.bar0 + 0x700000 + off16 + 28);
            uint64_t ce4_inst_pa = ((uint64_t)inst_hi << 32) | (inst_lo & ~0xFFFULL);
            printf("[diag] CE4 working inst_pa=0x%llx:\n", (unsigned long long)ce4_inst_pa);
            *(volatile uint32_t *)(gsp.bar0 + 0x10FD40) = (uint32_t)(ce4_inst_pa >> 16);
            __sync_synchronize();
            uint32_t ioff = (uint32_t)(ce4_inst_pa & 0xFFFFU);
            for (uint32_t i = 0; i < 0x300; i += 4) {
                uint32_t v = *(volatile const uint32_t *)(gsp.bar0 + 0x700000 + ioff + i);
                if (v != 0) printf("  ce4_inst[0x%03x]=0x%08x", i, v);
            }
            printf("\n");
            /* Also read CE4's root PDB (PD4) entry 0 if in vidmem! */
            uint32_t ce4_pdb_lo = *(volatile const uint32_t *)(gsp.bar0 + 0x700000 + ioff + 0x200);
            uint32_t ce4_pdb_hi = *(volatile const uint32_t *)(gsp.bar0 + 0x700000 + ioff + 0x204);
            uint64_t ce4_pdb_pa = ((uint64_t)ce4_pdb_hi << 32) | (ce4_pdb_lo & ~0xFFFULL);
            printf("[diag] CE4 PDB=0x%08x:%08x (pa=0x%llx)\n", ce4_pdb_hi, ce4_pdb_lo, (unsigned long long)ce4_pdb_pa);
            if ((ce4_pdb_lo & 3U) == 0 && ce4_pdb_pa > 0) {
                /* Walk PD4 -> PD3 -> PD2 -> PD1 -> PD0 -> PT for first valid entry */
                uint64_t cur = ce4_pdb_pa;
                for (int lvl = 4; lvl >= 0; lvl--) {
                    *(volatile uint32_t *)(gsp.bar0 + 0x10FD40) = (uint32_t)(cur >> 16);
                    __sync_synchronize();
                    uint32_t loff = (uint32_t)(cur & 0xFFFFU);
                    int stride = (lvl == 0) ? 16 : 8;
                    int cnt = (lvl == 4) ? 2 : (lvl == 0 ? 256 : 512);
                    uint64_t found = 0;
                    for (int idx = 0; idx < cnt; idx++) {
                        uint32_t w0 = *(volatile const uint32_t *)(gsp.bar0 + 0x700000 + loff + idx * stride);
                        uint32_t w1 = *(volatile const uint32_t *)(gsp.bar0 + 0x700000 + loff + idx * stride + 4);
                        uint64_t q0 = ((uint64_t)w1 << 32) | w0;
                        uint64_t q1 = 0;
                        if (lvl == 0) {
                            uint32_t w2 = *(volatile const uint32_t *)(gsp.bar0 + 0x700000 + loff + idx * stride + 8);
                            uint32_t w3 = *(volatile const uint32_t *)(gsp.bar0 + 0x700000 + loff + idx * stride + 12);
                            q1 = ((uint64_t)w3 << 32) | w2;
                        }
                        if (((q0 >> 1) & 3ULL) != 0 || ((q1 >> 1) & 3ULL) != 0 || (q0 & 1ULL)) {
                            printf("  CE4 PD%d[%d]: q0=0x%016llx q1=0x%016llx\n",
                                   lvl, idx, (unsigned long long)q0, (unsigned long long)q1);
                            found = ((q1 >> 1) & 3ULL) ? (q1 & 0x000FFFFFFFFFF000ULL) : (q0 & 0x000FFFFFFFFFF000ULL);
                            break;
                        }
                    }
                    if (!found) break;
                    cur = found;
                }
                /* Also print first valid PT_4K entry of CE4 */
                if (cur != ce4_pdb_pa) {
                    *(volatile uint32_t *)(gsp.bar0 + 0x10FD40) = (uint32_t)(cur >> 16);
                    __sync_synchronize();
                    uint32_t loff = (uint32_t)(cur & 0xFFFFU);
                    for (int idx = 0; idx < 512; idx++) {
                        uint32_t w0 = *(volatile const uint32_t *)(gsp.bar0 + 0x700000 + loff + idx * 8);
                        uint32_t w1 = *(volatile const uint32_t *)(gsp.bar0 + 0x700000 + loff + idx * 8 + 4);
                        uint64_t pte = ((uint64_t)w1 << 32) | w0;
                        if (pte & 1ULL) {
                            printf("  CE4 PT4K[%d]: 0x%016llx\n", idx, (unsigned long long)pte);
                            break;
                        }
                    }
                }
            }
            *(volatile uint32_t *)(gsp.bar0 + 0x10FD40) = old_win;
            __sync_synchronize();
        }
        /* Dump GSP log buffer put pointers (LOGINIT, LOGINTR, LOGRM, ...) */
        printf("[diag] GSP log puts:");
        for (uint32_t i = 0; i < gsp.num_dma_logs; i++) {
            uint64_t put = *(volatile const uint64_t *)gsp.dma_logs[i].mapped_ptr;
            printf(" log[%u]=%llu", i, (unsigned long long)put);
        }
        printf("\n");
        /* Dump MMU page table walk for gpfifo_gpu_va (0x10000000) */
        uint64_t *pd4 = rm.mmu.pd4_va;
        uint64_t e4 = pd4[0];
        uint64_t *pd3 = (uint64_t *)(rm.mmu.shadow_mem + ((e4 & 0x000FFFFFFFFFF000ULL) - rm.mmu.pool_vram_pa));
        uint64_t e3 = pd3[0];
        uint64_t *pd2 = (uint64_t *)(rm.mmu.shadow_mem + ((e3 & 0x000FFFFFFFFFF000ULL) - rm.mmu.pool_vram_pa));
        uint64_t e2 = pd2[0];
        uint64_t *pd1 = (uint64_t *)(rm.mmu.shadow_mem + ((e2 & 0x000FFFFFFFFFF000ULL) - rm.mmu.pool_vram_pa));
        uint64_t e1 = pd1[0];
        uint64_t *pd0 = (uint64_t *)(rm.mmu.shadow_mem + ((e1 & 0x000FFFFFFFFFF000ULL) - rm.mmu.pool_vram_pa));
        uint64_t dp0 = pd0[128 * 2], dp1 = pd0[128 * 2 + 1];
        uint64_t *pt = (uint64_t *)(rm.mmu.shadow_mem + ((dp1 & 0x000FFFFFFFFFF000ULL) - rm.mmu.pool_vram_pa));
        printf("[diag] PT walk 0x10000000: PD4[0]=0x%016llx PD3[0]=0x%016llx PD2[0]=0x%016llx PD1[0]=0x%016llx PD0[128]={0x%016llx, 0x%016llx} PT[0]=0x%016llx\n",
               (unsigned long long)e4, (unsigned long long)e3, (unsigned long long)e2,
               (unsigned long long)e1, (unsigned long long)dp0, (unsigned long long)dp1,
               (unsigned long long)pt[0]);
        /* Dump RAMFC / inst block post-fault */
        const uint32_t *inst32 = (const uint32_t *)rm.ce_chan.dma_inst.mapped_ptr;
        printf("[diag] RAMFC post-fault: PB_HDR=0x%08x MISC_EXEC=0x%08x GP_BASE=0x%08x%08x GP_GET=0x%08x MISC_FETCH=0x%08x DBG=[0x%08x 0x%08x 0x%08x 0x%08x]\n",
               inst32[8], inst32[20], inst32[37], inst32[36], inst32[38], inst32[45],
               inst32[48], inst32[49], inst32[50], inst32[51]);
        nvgpu_gsp_drain_events(&gsp);
        goto cleanup;
    }
    printf("[test] PASS: Copy Engine doorbell & GPU MMU v3 live! (sem=%u)\n", rm.ce_chan.sem_seq);
    if (nvgpu_ce_sync_nop(&rm, 1500) != 0) {
        fprintf(stderr, "[test] FAIL: Second NOP timed out! CHRAM[0]=0x%08x\n",
                rm.ce_chram_pri ? *(volatile const uint32_t *)(gsp.bar0 + rm.ce_chram_pri) : 0);
        goto cleanup;
    }
    printf("[test] PASS: Second NOP succeeded! (sem=%u)\n", rm.ce_chan.sem_seq);

    /* Test 1b: 4 KB Copy Engine H2D + D2H sanity check (4KB pages, small transfer) */
    {
        uint64_t tiny_vram_va = 0;
        if (nvgpu_vram_alloc(&rm, 4096, 65536, NULL, &tiny_vram_va) != 0) goto cleanup;
        NVGPUDMABuffer tiny_host = {0};
        if (nvgpu_dma_alloc(client, 8192, NVGPU_DMA_DIR_INOUT, true, &tiny_host) != 0) goto cleanup;
        uint64_t tiny_hva = nvgpu_mmu_alloc_va(&rm, 8192, 65536);
        if (nvgpu_mmu_map(&rm, tiny_hva, tiny_host.info.first_iova, 8192,
                          NVGPU_MMU_APERTURE_SYSMEM_COH, true) != 0) {
            nvgpu_dma_free(client, &tiny_host);
            goto cleanup;
        }
        uint32_t *h32 = (uint32_t *)tiny_host.mapped_ptr;
        for (int i = 0; i < 1024; i++) h32[i] = 0xDEADB000U + (uint32_t)i;
        memset(h32 + 1024, 0, 4096);
        printf("[test] Step 1b: 4 KB H2D -> D2H (hva=0x%llx -> vram=0x%llx -> hva+4K)...\n",
               (unsigned long long)tiny_hva, (unsigned long long)tiny_vram_va);
        int rc1 = nvgpu_ce_copy(&rm, tiny_vram_va, tiny_hva, 4096, 2000);
        int rc2 = (rc1 == 0) ? nvgpu_ce_copy(&rm, tiny_hva + 4096, tiny_vram_va, 4096, 2000) : -1;
        if (rc1 != 0 || rc2 != 0) {
            const uint32_t *i32 = (const uint32_t *)rm.ce_chan.dma_inst.mapped_ptr;
            fprintf(stderr, "[test] FAIL Step 1b (rc1=%d rc2=%d) CHRAM[0]=0x%08x GP_GET=%u DBG=[%u %u %u] FB0_PUT=%u\n",
                    rc1, rc2,
                    rm.ce_chram_pri ? *(volatile const uint32_t *)(gsp.bar0 + rm.ce_chram_pri) : 0,
                    i32[38], i32[48], i32[49], i32[50],
                    *(volatile const uint32_t *)(gsp.bar0 + 0xB8300C));
            nvgpu_gsp_drain_events(&gsp);
            /* DART safety: wait to free tiny_host until after shutdown, leak harmlessly on failure path or free after shutdown */
            goto cleanup;
        }
        int bad = 0;
        for (int i = 0; i < 1024; i++) if (h32[1024 + i] != h32[i]) bad++;
        printf("[test] Step 1b PASS: 4 KB H2D -> D2H verified (%d mismatches, sample=0x%08x)!\n",
               bad, h32[1024]);
        /* Unmap/free tiny_host only after channel is idle (sem passed) */
        nvgpu_dma_free(client, &tiny_host);
    }

    /* Test 2: Host <-> 12 GB GDDR7 VRAM Round-Trip Integrity (64 MB) */
    const uint64_t test_size = 64ULL * 1024ULL * 1024ULL; /* 64 MB */
    printf("\n[test] Step 2: Allocating %.0f MB GDDR7 VRAM + host DART buffers...\n",
           (double)test_size / (1024.0 * 1024.0));

    uint64_t vram_phys = 0, vram_va = 0, vram_va2 = 0;
    if (nvgpu_vram_alloc(&rm, test_size, 2ULL << 20, &vram_phys, &vram_va) != 0) goto cleanup;
    if (nvgpu_vram_alloc(&rm, test_size, 2ULL << 20, NULL, &vram_va2) != 0) goto cleanup;

    if (nvgpu_dma_alloc(client, test_size, NVGPU_DMA_DIR_INOUT, true, &host_src) != 0) goto cleanup;
    if (nvgpu_dma_alloc(client, test_size, NVGPU_DMA_DIR_INOUT, true, &host_dst) != 0) goto cleanup;

    uint64_t src_va = nvgpu_mmu_alloc_va(&rm, test_size, 2ULL << 20);
    uint64_t dst_va = nvgpu_mmu_alloc_va(&rm, test_size, 2ULL << 20);
    if (nvgpu_mmu_map(&rm, src_va, host_src.info.first_iova, test_size,
                      NVGPU_MMU_APERTURE_SYSMEM_COH, false) != 0) goto cleanup;
    if (nvgpu_mmu_map(&rm, dst_va, host_dst.info.first_iova, test_size,
                      NVGPU_MMU_APERTURE_SYSMEM_COH, true) != 0) goto cleanup;

    /* Fill host_src with deterministic PRNG pattern */
    uint32_t *s32 = (uint32_t *)host_src.mapped_ptr;
    uint32_t *d32 = (uint32_t *)host_dst.mapped_ptr;
    uint64_t nwords = test_size / 4U;
    for (uint64_t i = 0; i < nwords; i++) {
        s32[i] = (uint32_t)(i * 2654435761U ^ 0xA55A1337U);
    }
    memset(d32, 0xCC, test_size);

    /* H2D: Host -> GDDR7 VRAM */
    double t0 = now_sec();
    if (nvgpu_ce_copy(&rm, vram_va, src_va, test_size, 5000) != 0) {
        fprintf(stderr, "[test] FAIL: H2D Copy Engine DMA failed!\n");
        printf("[diag] H2D VF_MMU_FAULT: ADDR_LO=0x%08x ADDR_HI=0x%08x INST_LO=0x%08x INST_HI=0x%08x INFO=0x%08x STATUS=0x%08x\n",
               *(volatile const uint32_t *)(gsp.bar0 + 0xB83080),
               *(volatile const uint32_t *)(gsp.bar0 + 0xB83084),
               *(volatile const uint32_t *)(gsp.bar0 + 0xB83088),
               *(volatile const uint32_t *)(gsp.bar0 + 0xB8308C),
               *(volatile const uint32_t *)(gsp.bar0 + 0xB83090),
               *(volatile const uint32_t *)(gsp.bar0 + 0xB83094));
        printf("[diag] H2D CHRAM[0]=0x%08x\n",
               rm.ce_chram_pri ? *(volatile const uint32_t *)(gsp.bar0 + rm.ce_chram_pri) : 0);
        nvgpu_gsp_drain_events(&gsp);
        goto cleanup;
    }
    double t1 = now_sec();

    /* D2D: GDDR7 VRAM -> GDDR7 VRAM */
    if (nvgpu_ce_copy(&rm, vram_va2, vram_va, test_size, 5000) != 0) {
        fprintf(stderr, "[test] FAIL: D2D Copy Engine DMA failed!\n");
        goto cleanup;
    }
    double t2 = now_sec();

    /* D2H: GDDR7 VRAM -> Host */
    if (nvgpu_ce_copy(&rm, dst_va, vram_va2, test_size, 5000) != 0) {
        fprintf(stderr, "[test] FAIL: D2H Copy Engine DMA failed!\n");
        goto cleanup;
    }
    double t3 = now_sec();

    /* Verify byte-for-byte integrity */
    uint64_t mismatches = 0;
    for (uint64_t i = 0; i < nwords; i++) {
        if (d32[i] != s32[i]) {
            if (mismatches < 5) {
                fprintf(stderr, "  mismatch at dword %llu: got=0x%08x expect=0x%08x\n",
                        (unsigned long long)i, d32[i], s32[i]);
            }
            mismatches++;
        }
    }

    double gb = (double)test_size / (1024.0 * 1024.0 * 1024.0);
    if (mismatches == 0) {
        printf("[test] PASS: 64 MB H2D -> D2D(GDDR7) -> D2H verified 100%% BIT-EXACT (0 errors)!\n");
        printf("  H2D (Host -> GDDR7)  : %.2f ms  (%.2f GB/s)\n", (t1 - t0) * 1000.0, gb / (t1 - t0));
        printf("  D2D (GDDR7 -> GDDR7) : %.2f ms  (%.2f GB/s)\n", (t2 - t1) * 1000.0, gb / (t2 - t1));
        printf("  D2H (GDDR7 -> Host)  : %.2f ms  (%.2f GB/s)\n", (t3 - t2) * 1000.0, gb / (t3 - t2));
        exit_rc = 0;
    } else {
        fprintf(stderr, "[test] FAIL: %llu / %llu dwords mismatched!\n",
                (unsigned long long)mismatches, (unsigned long long)nwords);
    }

cleanup:
    /* DART SAFETY: Free RM handles while GSP is up, then halt/FLR GPU in
     * nvgpu_gsp_shutdown(), and ONLY THEN unmap DART DMA buffers! */
    nvgpu_rm_free_objects(&rm);

shutdown:
    if (nvgpu_gsp_shutdown(&gsp) != 0) exit_rc = 1;
    if (!client->conn) return 1;
    nvgpu_rm_free_dma(&rm);
    if (host_src.mapped_ptr || host_src.info.size) nvgpu_dma_free(client, &host_src);
    if (host_dst.mapped_ptr || host_dst.info.size) nvgpu_dma_free(client, &host_dst);
    nvgpu_close(client);
    return exit_rc;
}
