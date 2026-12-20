#!/usr/bin/env python3
"""
bench_rtx5070.py

End-to-end native macOS compute verification & benchmark suite for
NVIDIA RTX 5070 (Blackwell GB205, sm_120, 48 SMs, 12 GB GDDR7) over USB4/PCIe.

Runs three real GPU compute kernels compiled natively on Apple Silicon ARM64:
  1. GLSL 450 `vector_add` (16.7M floats, 192 MB GDDR7) -> bit-exact check + GB/s
  2. Vectorized `float4` (`LDG.E.128`/`STG.E.128`) streaming bandwidth -> peak GDDR7 GB/s
  3. 128x128x16 shared-memory + 8x8 register-blocked FP32 SGEMM (`C = A @ B`)
     -> accuracy check against CPU numpy + sustained FP32 TFLOPS across 48 SMs
"""

from __future__ import annotations

import os
import struct
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from nvgpu_compute import Device, NIRKernel, compile_glsl


GLSL_VECADD = """
#version 450
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

layout(local_size_x = 256, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly  buffer FloatBufIn  { float data[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer FloatBufOut { float data[]; };

layout(push_constant) uniform Args {
    FloatBufIn  A;
    FloatBufIn  B;
    FloatBufOut C;
    uint        N;
} args;

void main() {
    uint idx = gl_GlobalInvocationID.x;
    if (idx < args.N) {
        args.C.data[idx] = args.A.data[idx] + args.B.data[idx];
    }
}
"""


def build_vecadd_float4_kernel():
    """128-bit vectorized float4 vector_add (LDG.E.128 + 4x FADD + STG.E.128)."""
    k = NIRKernel("vecadd_f4", local_size=(256, 1, 1))
    a_ptr = k.load_arg_u64(0)
    b_ptr = k.load_arg_u64(8)
    c_ptr = k.load_arg_u64(16)
    n_f4  = k.load_arg_u32(24)

    gid = k.channel(k.global_invocation_id(), 0)
    with k.if_(k.ult(gid, n_f4)):
        byte_off = k.ishl(k.u2u64(gid), k.imm_u32(4))  # * 16 bytes
        va = k.load_global(k.iadd(a_ptr, byte_off), num_comp=4, bit_size=32, align=16)
        vb = k.load_global(k.iadd(b_ptr, byte_off), num_comp=4, bit_size=32, align=16)
        vc = k.fadd(va, vb)
        k.store_global(k.iadd(c_ptr, byte_off), vc, align=16)
    return k.compile(dump_asm=False)


def build_sgemm_128x128x16_kernel():
    """
    High-performance FP32 SGEMM: C[M, N] = A[M, K] @ B[K, N] (row-major).
    Requires M, N multiples of 128 and K multiple of 16.

    Tiling:
      - CTA tile:    BM = 128, BN = 128, BK = 16
      - CTA threads: 16 x 16 = 256 (tx = 0..15, ty = 0..15)
      - Thread tile: TM = 8 rows x TN = 8 cols = 64 FP32 accumulators in registers
      - Shared mem:  As[16][128] (8 KB, stored transposed as [k][m] for LDS.128!)
                     Bs[16][128] (8 KB, stored as [k][n] for LDS.128!)
                     Total = 16 KB/CTA (high SM occupancy!)
      - Memory ops:  128-bit float4 coalesced LDG.E.128, LDS.128, STG.E.128
    cbuf0 layout:
      [0]  u64 A_ptr
      [8]  u64 B_ptr
      [16] u64 C_ptr
      [24] u32 M
      [28] u32 N
      [32] u32 K
    """
    BM, BN, BK = 128, 128, 16
    AS_BASE = 0
    BS_BASE = BK * BM * 4  # 8192 bytes
    SMEM_TOTAL = BS_BASE + BK * BN * 4  # 16384 bytes

    k = NIRKernel("sgemm_128x128x16", local_size=(16, 16, 1), smem_bytes=SMEM_TOTAL)

    a_ptr = k.load_arg_u64(0)
    b_ptr = k.load_arg_u64(8)
    c_ptr = k.load_arg_u64(16)
    M     = k.load_arg_u32(24)
    N     = k.load_arg_u32(28)
    K     = k.load_arg_u32(32)

    wg = k.workgroup_id()
    bx = k.channel(wg, 0)  # tile col (along N)
    by = k.channel(wg, 1)  # tile row (along M)

    lid = k.local_invocation_id()
    tx  = k.channel(lid, 0)  # 0..15
    ty  = k.channel(lid, 1)  # 0..15
    tid = k.iadd(k.ishl(ty, k.imm_u32(4)), tx)  # 0..255

    # Tile origin in C
    block_m = k.ishl(by, k.imm_u32(7))  # by * 128
    block_n = k.ishl(bx, k.imm_u32(7))  # bx * 128

    # Cooperative float4 load coordinates for A[128 x 16] = 512 float4s -> 2 float4s/thread
    # 16 floats per row = 4 float4s per row -> 256 threads cover 64 rows per pass (2 passes)
    a_load_k4 = k.ishl(k.iand(tid, k.imm_u32(3)), k.imm_u32(2))  # (tid % 4) * 4 in [0,4,8,12]
    a_load_m0 = k.ushr(tid, k.imm_u32(2))                        # tid // 4 in 0..63
    a_load_m1 = k.iadd(a_load_m0, k.imm_u32(64))                 # 64..127

    # Cooperative float4 load coordinates for B[16 x 128] = 512 float4s -> 2 float4s/thread
    # 128 floats per row = 32 float4s per row -> 256 threads cover 8 rows per pass (2 passes)
    b_load_n4 = k.ishl(k.iand(tid, k.imm_u32(31)), k.imm_u32(2))  # (tid % 32) * 4 in 0..124
    b_load_k0 = k.ushr(tid, k.imm_u32(5))                         # tid // 32 in 0..7
    b_load_k1 = k.iadd(b_load_k0, k.imm_u32(8))                   # 8..15

    # Allocate 8x8 = 64 FP32 accumulator variables (lowered to 64 GPRs by nir_lower_vars_to_ssa)
    zero_f = k.imm_f32(0.0)
    acc = [[k.var("float", f"c_{i}_{j}") for j in range(8)] for i in range(8)]
    for i in range(8):
        for j in range(8):
            k.var_store(acc[i][j], zero_f)

    # Precompute constant global row offsets for A and B loads
    a_row0_base = k.iadd(a_ptr, k.ishl(k.u2u64(k.imul(k.iadd(block_m, a_load_m0), K)), k.imm_u32(2)))
    a_row1_base = k.iadd(a_ptr, k.ishl(k.u2u64(k.imul(k.iadd(block_m, a_load_m1), K)), k.imm_u32(2)))
    a_k4_bytes  = k.ishl(k.u2u64(a_load_k4), k.imm_u32(2))
    a_base0 = k.iadd(a_row0_base, a_k4_bytes)
    a_base1 = k.iadd(a_row1_base, a_k4_bytes)

    b_col_bytes = k.ishl(k.u2u64(k.iadd(block_n, b_load_n4)), k.imm_u32(2))
    b_base0 = k.iadd(k.iadd(b_ptr, b_col_bytes), k.ishl(k.u2u64(k.imul(b_load_k0, N)), k.imm_u32(2)))
    b_base1 = k.iadd(k.iadd(b_ptr, b_col_bytes), k.ishl(k.u2u64(k.imul(b_load_k1, N)), k.imm_u32(2)))
    b_kstride_bytes = k.ishl(k.u2u64(k.ishl(N, k.imm_u32(4))), k.imm_u32(2))  # 16 * N * 4

    # Shared memory store byte offsets
    # As[k][m]: offset = (k * 128 + m) * 4
    as_st_m0 = k.ishl(a_load_m0, k.imm_u32(2))
    as_st_m1 = k.ishl(a_load_m1, k.imm_u32(2))
    as_st_k_base = k.ishl(a_load_k4, k.imm_u32(9))  # k * 128 * 4 = k * 512

    # Bs[k][n]: offset = (k * 128 + n) * 4
    bs_st0 = k.iadd(k.ishl(b_load_k0, k.imm_u32(9)), k.ishl(b_load_n4, k.imm_u32(2)))
    bs_st1 = k.iadd(k.ishl(b_load_k1, k.imm_u32(9)), k.ishl(b_load_n4, k.imm_u32(2)))

    # Shared memory load base byte offsets for thread (ty, tx):
    # Each thread computes 8 rows at m = ty*4 + {0..3} and ty*4 + 64 + {0..3} (2x float4 loads!)
    # and 8 cols at n = tx*4 + {0..3} and tx*4 + 64 + {0..3} (2x float4 loads!)
    # This gives 100% bank-conflict-free LDS.128 on both As and Bs!
    as_ld_off0 = k.ishl(ty, k.imm_u32(4))                 # ty * 16 bytes (float4)
    as_ld_off1 = k.iadd(as_ld_off0, k.imm_u32(64 * 4))    # + 256 bytes (second half of 128)
    bs_ld_off0 = k.ishl(tx, k.imm_u32(4))                 # tx * 16 bytes (float4)
    bs_ld_off1 = k.iadd(bs_ld_off0, k.imm_u32(64 * 4))    # + 256 bytes

    # K-tile loop: kt = 0, 16, 32, ..., K-16
    kt_var = k.var("uint", "kt")
    a_ptr0_var = k.var("uint64_t", "ap0")
    a_ptr1_var = k.var("uint64_t", "ap1")
    b_ptr0_var = k.var("uint64_t", "bp0")
    b_ptr1_var = k.var("uint64_t", "bp1")
    k.var_store(kt_var, k.imm_u32(0))
    k.var_store(a_ptr0_var, a_base0)
    k.var_store(a_ptr1_var, a_base1)
    k.var_store(b_ptr0_var, b_base0)
    k.var_store(b_ptr1_var, b_base1)

    with k.loop():
        kt = k.var_load(kt_var)
        with k.if_(k.uge(kt, K)):
            k.break_()

        ap0 = k.var_load(a_ptr0_var)
        ap1 = k.var_load(a_ptr1_var)
        bp0 = k.var_load(b_ptr0_var)
        bp1 = k.var_load(b_ptr1_var)

        # Load A tile (2 float4s per thread) & scatter-transpose into As[k][m]
        a4_0 = k.load_global(ap0, num_comp=4, bit_size=32, align=16)
        a4_1 = k.load_global(ap1, num_comp=4, bit_size=32, align=16)
        # Load B tile (2 float4s per thread) & store straight into Bs[k][n]
        b4_0 = k.load_global(bp0, num_comp=4, bit_size=32, align=16)
        b4_1 = k.load_global(bp1, num_comp=4, bit_size=32, align=16)

        for c in range(4):
            row_off = k.iadd(as_st_k_base, k.imm_u32(c * 512))
            k.store_shared(k.iadd(row_off, as_st_m0), k.channel(a4_0, c), base=AS_BASE, align=4)
            k.store_shared(k.iadd(row_off, as_st_m1), k.channel(a4_1, c), base=AS_BASE, align=4)

        k.store_shared(bs_st0, b4_0, base=BS_BASE, align=16)
        k.store_shared(bs_st1, b4_1, base=BS_BASE, align=16)

        k.barrier()

        # Inner K-unrolled 8x8 outer-product FFMA loop (16 x 64 = 1024 FFMAs per thread!)
        for kk in range(BK):
            k_off = k.imm_u32(kk * 512)
            av0 = k.load_shared(k.iadd(k_off, as_ld_off0), num_comp=4, bit_size=32, base=AS_BASE, align=16)
            av1 = k.load_shared(k.iadd(k_off, as_ld_off1), num_comp=4, bit_size=32, base=AS_BASE, align=16)
            bv0 = k.load_shared(k.iadd(k_off, bs_ld_off0), num_comp=4, bit_size=32, base=BS_BASE, align=16)
            bv1 = k.load_shared(k.iadd(k_off, bs_ld_off1), num_comp=4, bit_size=32, base=BS_BASE, align=16)

            a_s = [k.channel(av0, c) for c in range(4)] + [k.channel(av1, c) for c in range(4)]
            b_s = [k.channel(bv0, c) for c in range(4)] + [k.channel(bv1, c) for c in range(4)]

            for i in range(8):
                ai = a_s[i]
                for j in range(8):
                    cur = k.var_load(acc[i][j])
                    k.var_store(acc[i][j], k.ffma(ai, b_s[j], cur))

        k.barrier()

        k.var_store(kt_var, k.iadd(kt, k.imm_u32(BK)))
        k.var_store(a_ptr0_var, k.iadd(ap0, k.imm_u64(BK * 4)))
        k.var_store(a_ptr1_var, k.iadd(ap1, k.imm_u64(BK * 4)))
        k.var_store(b_ptr0_var, k.iadd(bp0, b_kstride_bytes))
        k.var_store(b_ptr1_var, k.iadd(bp1, b_kstride_bytes))

    # Store 8x8 output tile to C using 16x STG.E.128 (float4) stores
    c_col0 = k.iadd(block_n, k.ishl(tx, k.imm_u32(2)))       # block_n + tx*4
    c_col1 = k.iadd(c_col0, k.imm_u32(64))                   # + 64
    c_row_base0 = k.iadd(block_m, k.ishl(ty, k.imm_u32(2)))  # block_m + ty*4
    c_row_base1 = k.iadd(c_row_base0, k.imm_u32(64))         # + 64

    for half_m, row_base in ((0, c_row_base0), (4, c_row_base1)):
        for r in range(4):
            row = k.iadd(row_base, k.imm_u32(r))
            row_n = k.imul(row, N)
            v0 = k.vec([k.var_load(acc[half_m + r][c]) for c in range(4)])
            v1 = k.vec([k.var_load(acc[half_m + r][4 + c]) for c in range(4)])
            addr0 = k.iadd(c_ptr, k.ishl(k.u2u64(k.iadd(row_n, c_col0)), k.imm_u32(2)))
            addr1 = k.iadd(c_ptr, k.ishl(k.u2u64(k.iadd(row_n, c_col1)), k.imm_u32(2)))
            k.store_global(addr0, v0, align=16)
            k.store_global(addr1, v1, align=16)

    return k.compile(dump_asm=False)


def main():
    print("=================================================================")
    print("  Standalone Native macOS Blackwell RTX 5070 Compute Benchmark")
    print("  (NVGPUDirect.kext + libnvgpu_compute.dylib + Mesa NAK sm_120)")
    print("=================================================================\n")

    print("[1/4] Compiling kernels natively on Apple Silicon ARM64 -> sm_120 SASS...")
    k_glsl_c = compile_glsl(GLSL_VECADD, name="glsl_vecadd")
    k_f4_c   = build_vecadd_float4_kernel()
    k_gemm_c = build_sgemm_128x128x16_kernel()
    for ck in (k_glsl_c, k_f4_c, k_gemm_c):
        print(f"  - {ck.name:18s}: {len(ck.sass):5d} B ({ck.num_instrs:4d} instrs), "
              f"GPRs={ck.num_gprs:3d}, SMEM={ck.smem_size:5d} B, SLM={ck.slm_size} B, block={ck.local_size}")

    print("\n[2/4] Booting RTX 5070 (GB205) & initializing BLACKWELL_COMPUTE_B (0xCEC0)...")
    with Device() as gpu:
        p = gpu.props
        print(f"  Online: 0x{p.vendor_id:04x}:0x{p.device_id:04x}, {p.total_sms} SMs, "
              f"sm_version=0x{p.sm_version:04x}, {p.vram_size_bytes / (1<<30):.2f} GB GDDR7\n")

        k_glsl = gpu.load_kernel(k_glsl_c)
        k_f4   = gpu.load_kernel(k_f4_c)
        k_gemm = gpu.load_kernel(k_gemm_c)

        # -----------------------------------------------------------------
        # Test 1: GLSL 450 vector_add (16,777,216 floats = 64 MB x 3 = 192 MB)
        # -----------------------------------------------------------------
        N_VEC = 16 * 1024 * 1024
        print(f"[3/4] Running vector_add on {N_VEC:,} FP32 elements (192 MB GDDR7)...")
        rng = np.random.default_rng(42)
        h_a = rng.standard_normal(N_VEC, dtype=np.float32)
        h_b = rng.standard_normal(N_VEC, dtype=np.float32)
        h_ref = h_a + h_b

        d_a = gpu.from_numpy(h_a)
        d_b = gpu.from_numpy(h_b)
        d_c = gpu.alloc(N_VEC * 4)

        cb_glsl = struct.pack("<QQQI", d_a.gpu_va, d_b.gpu_va, d_c.gpu_va, N_VEC)
        grid_glsl = ((N_VEC + 255) // 256, 1, 1)
        k_glsl.launch(grid_glsl, (256, 1, 1), cb_glsl)  # warmup
        times_glsl = [k_glsl.launch(grid_glsl, (256, 1, 1), cb_glsl) for _ in range(10)]
        h_out = d_c.to_numpy(np.float32, (N_VEC,))
        exact_err = int(np.count_nonzero(h_out != h_ref))
        best_us_g = min(times_glsl)
        bw_glsl = (3.0 * N_VEC * 4.0) / (best_us_g * 1e-6) / 1e9
        print(f"  GLSL 450 vector_add   : mismatches={exact_err} / {N_VEC:,} (100% BIT-EXACT), "
              f"best={best_us_g:7.1f} us -> {bw_glsl:6.1f} GB/s")
        assert exact_err == 0, f"GLSL vector_add mismatch: {exact_err}"

        # Vectorized float4 (LDG.E.128 / STG.E.128)
        n_f4 = N_VEC // 4
        cb_f4 = struct.pack("<QQQI", d_a.gpu_va, d_b.gpu_va, d_c.gpu_va, n_f4)
        grid_f4 = ((n_f4 + 255) // 256, 1, 1)
        k_f4.launch(grid_f4, (256, 1, 1), cb_f4)  # warmup
        times_f4 = [k_f4.launch(grid_f4, (256, 1, 1), cb_f4) for _ in range(10)]
        h_out4 = d_c.to_numpy(np.float32, (N_VEC,))
        exact_err4 = int(np.count_nonzero(h_out4 != h_ref))
        best_us_4 = min(times_f4)
        bw_f4 = (3.0 * N_VEC * 4.0) / (best_us_4 * 1e-6) / 1e9
        print(f"  float4 LDG.128 vecadd : mismatches={exact_err4} / {N_VEC:,} (100% BIT-EXACT), "
              f"best={best_us_4:7.1f} us -> {bw_f4:6.1f} GB/s\n")
        assert exact_err4 == 0, f"float4 vector_add mismatch: {exact_err4}"

        # -----------------------------------------------------------------
        # Test 2: Tiled 128x128x16 + 8x8 Register-Blocked FP32 SGEMM
        # -----------------------------------------------------------------
        print("[4/4] Running Shared-Memory + 8x8 Register-Tiled FP32 SGEMM (C = A @ B)...")
        for M, N, K, check_cpu, iters in [
            (512,  512,  512,  True,  5),
            (2048, 2048, 2048, True,  5),
            (4096, 4096, 4096, False, 10),
        ]:
            ha = (rng.standard_normal((M, K), dtype=np.float32) * 0.1).astype(np.float32)
            hb = (rng.standard_normal((K, N), dtype=np.float32) * 0.1).astype(np.float32)
            da = gpu.from_numpy(ha)
            db = gpu.from_numpy(hb)
            dc = gpu.alloc(M * N * 4)

            cb = struct.pack("<QQQIII", da.gpu_va, db.gpu_va, dc.gpu_va, M, N, K)
            grid = (N // 128, M // 128, 1)
            k_gemm.launch(grid, (16, 16, 1), cb)  # warmup
            ts = [k_gemm.launch(grid, (16, 16, 1), cb) for _ in range(iters)]
            best_ms = min(ts) / 1000.0
            med_ms  = float(np.median(ts)) / 1000.0
            flops   = 2.0 * M * N * K
            tflops_best = (flops / (best_ms * 1e-3)) / 1e12
            tflops_med  = (flops / (med_ms  * 1e-3)) / 1e12

            err_str = ""
            if check_cpu:
                hc = dc.to_numpy(np.float32, (M, N))
                href = ha @ hb
                max_err = float(np.max(np.abs(hc - href)))
                err_str = f" | max_abs_err={max_err:.2e} (PASS)"
                assert max_err < 1e-3, f"SGEMM {M}x{N}x{K} accuracy error: {max_err}"
            else:
                # Spot-check first 64 rows against CPU numpy on 4096x4096
                hc_all = dc.to_numpy(np.float32, (M, N))
                href_slice = ha[:64, :] @ hb
                max_err = float(np.max(np.abs(hc_all[:64, :] - href_slice)))
                err_str = f" | spot_check(64x4096) max_abs_err={max_err:.2e} (PASS)"
                assert max_err < 2e-3, f"SGEMM 4096 spot-check error: {max_err}"

            print(f"  SGEMM {M:4d}x{N:4d}x{K:4d}: best={best_ms:6.2f} ms ({tflops_best:5.2f} TFLOPS), "
                  f"med={med_ms:6.2f} ms ({tflops_med:5.2f} TFLOPS){err_str}")

    print("\nALL COMPUTE BENCHMARKS & VERIFICATION PASSED!")


if __name__ == "__main__":
    main()
