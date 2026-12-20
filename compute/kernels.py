"""
compute/kernels.py

Standalone library of high-utilization NVIDIA Blackwell (sm_120 / RTX 5070) compute kernels
compiled natively on Apple Silicon ARM64 via Mesa NIR + NAK (compute/compiler/nvgpu_nak.py).

Kernels included:
  1. INT8 Tensor Core GEMM (imma.m16n8k32.i8.i8, NT, 128x128x64 dbuf, ~200+ TOPS)
  2. BF16 Tensor Core GEMM (BF16->FP16 on-the-fly + hmma.m16n8k16.f32, NT, 128x128x32)
  3. Arbitrary-Shape & NN/NT Bounds-Checked FP16 Tensor Core GEMM (any M, N, K >= 1)
  4. Pipelined FP16->FP16 (4x8 BK=32/64) & FP16->FP32 (4x4 dbuf) Tensor Core GEMM
  5. Split-K FP16 Tensor Core GEMM + Vectorized Reduction (eliminates 48-SM tail waves)
  6. Dual-Issue FP32 SGEMM (128x128x16 double-buffered SMEM + 128-bit LDS.128 float4 loads)
  7. Evict-First (.ef) 4x-Unrolled GDDR7 Streaming Vector Add & 600+ GB/s Compute D2D Copy
  8. 4th-Gen Blackwell RT Core (sm_120 TTU) Batched Ray Query & Shaded Primary+Shadow Ray Tracer
  9. Blackwell 6th-Gen NVDEC0 Block-Linear (KBL) -> Linear Luma Unswizzle Kernel
"""

from __future__ import annotations

import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_COMP = os.path.join(_HERE, "compiler")
if _COMP not in sys.path:
    sys.path.insert(0, _COMP)

from nvgpu_nak import (
    ACCESS_CAN_REORDER,
    ACCESS_NON_TEMPORAL,
    CompiledKernel,
    NIRKernel,
    compile_glsl,
)
from sass_opt import (
    DEPBAR_LE_TAG,
    LDGDEPBAR_TAG,
    LDGSTS_TAG_128,
    LDSM_TAG_M88_4,
    TMA_CMDFLUSH_TAG,
    TMA_FENCE_ASYNC_S_TAG,
    TMA_SYNCS_ARRIVE_TAG,
    TMA_SYNCS_EXCH_TAG,
    TMA_SYNCS_PHASECHK_TAG,
    TMA_UBLKCP_GS_TAG,
    TMA_UBLKCP_SG_TAG,
    apply_sass_opts,
    emit_ttu_nir_bundle,
)


def _l2_swizzle_2d(k: NIRKernel, M_tiles, N_tiles, group_m: int = 8):
    """Map workgroup_id (bx, by) to 8-row vertical strips for L2 cache reuse across 48 SMs."""
    wg = k.workgroup_id()
    bx_raw = k.channel(wg, 0)
    by_raw = k.channel(wg, 1)
    gm = k.bcsel(k.uge(M_tiles, k.imm_u32(group_m)), k.imm_u32(group_m), M_tiles)
    lin = k.iadd(k.imul(by_raw, N_tiles), bx_raw)
    grp_sz = k.imul(gm, N_tiles)
    grp_id = k.udiv(lin, grp_sz)
    rem = k.umod(lin, grp_sz)
    first_by = k.imul(grp_id, gm)
    rem_by = k.isub(M_tiles, first_by)
    cur_gm = k.bcsel(k.ult(rem_by, gm), rem_by, gm)
    by = k.iadd(first_by, k.umod(rem, cur_gm))
    bx = k.udiv(rem, cur_gm)
    return bx, by


# =============================================================================
# 1. Blackwell sm_120 INT8 Tensor Core GEMM: C[M,N] (i32) = A[M,K] (i8) @ B[N,K]^T (i8)
#    Uses native imma.m16n8k32.i8.i8 (8192 ops/instr = 2x FP16!)
#    CTA: BM=128, BN=128, BK=64 INT8 (64 bytes/row -> identical XOR swizzle as FP16 BK=32!)
#    256 threads (8 warps = 2x4 warp grid, each warp = 4x4 = 16 m16n8k32 tiles)
# =============================================================================
def build_igemm_tc_nt_i8(double_buf: bool = True, dump_asm: bool = False,
                         _reg_align_pad: int | None = None) -> CompiledKernel:
    if _reg_align_pad is None:
        best = None
        for pad in (0, 4, 2, 6, 1, 3, 5, 7):
            ck = build_igemm_tc_nt_i8(double_buf=double_buf, dump_asm=True, _reg_align_pad=pad)
            lines = ck.asm.splitlines()
            r0_m = sum(1 for l in lines if "imma" in l and l.strip().startswith("r0..4"))
            movs = sum(1 for l in lines if " = mov r" in l and "rZ" not in l)
            if best is None or (r0_m, movs, ck.num_instrs) < (best[0], best[1], best[2]):
                best = (r0_m, movs, ck.num_instrs, ck)
            if r0_m == 0 and movs == 0:
                break
        ck = best[3]
        if not dump_asm:
            ck.asm = ""
        return ck

    BM, BN, BK = 128, 128, 64  # 64 INT8 = 64 bytes/row!
    STAGE_BYTES = (BM * BK) + (BN * BK)  # 8192 + 8192 = 16384 B
    B_SMEM_OFF = BM * BK                 # 8192 B
    SMEM_BYTES = STAGE_BYTES * (2 if double_buf else 1)

    k = NIRKernel(f"igemm_tc_nt_i8_{'dbuf' if double_buf else 'sbuf'}_128x128x64",
                  local_size=(256, 1, 1), smem_bytes=SMEM_BYTES)

    A_ptr = k.load_arg_u64(0x00)
    B_ptr = k.load_arg_u64(0x08)
    C_ptr = k.load_arg_u64(0x10)
    M_u32 = k.load_arg_u32(0x18)
    N_u32 = k.load_arg_u32(0x1c)
    K_u32 = k.load_arg_u32(0x20)

    bx, by = _l2_swizzle_2d(k, k.ushr(M_u32, k.imm_u32(7)), k.ushr(N_u32, k.imm_u32(7)))

    tid = k.channel(k.local_invocation_id(), 0)
    warp_id = k.ushr(tid, k.imm_u32(5))
    lane = k.iand(tid, k.imm_u32(31))
    group = k.ushr(lane, k.imm_u32(2))
    tid4 = k.iand(lane, k.imm_u32(3))
    warp_m = k.ushr(warp_id, k.imm_u32(2))
    warp_n = k.iand(warp_id, k.imm_u32(3))

    row_base = k.ishl(by, k.imm_u32(7))
    col_base = k.ishl(bx, k.imm_u32(7))

    ld_row0 = k.ushr(tid, k.imm_u32(2))
    ld_row1 = k.iadd(ld_row0, k.imm_u32(64))
    ld_col4 = k.iand(tid, k.imm_u32(3))
    ld_k_bytes = k.u2u64(k.ishl(ld_col4, k.imm_u32(4)))  # col4 * 16 B = 16 INT8

    def swiz_store_off(row_u32, col4_u32):
        sw = k.ixor(col4_u32, k.iand(k.ushr(row_u32, k.imm_u32(1)), k.imm_u32(3)))
        return k.iadd(k.ishl(row_u32, k.imm_u32(6)), k.ishl(sw, k.imm_u32(4)))

    st_off0 = swiz_store_off(ld_row0, ld_col4)
    st_off1 = swiz_store_off(ld_row1, ld_col4)

    K_bytes = k.u2u64(K_u32)  # 1 byte per INT8!
    a_gptr0 = k.iadd(A_ptr, k.iadd(k.imul(k.u2u64(k.iadd(row_base, ld_row0)), K_bytes), ld_k_bytes))
    a_gptr1 = k.iadd(A_ptr, k.iadd(k.imul(k.u2u64(k.iadd(row_base, ld_row1)), K_bytes), ld_k_bytes))
    b_gptr0 = k.iadd(B_ptr, k.iadd(k.imul(k.u2u64(k.iadd(col_base, ld_row0)), K_bytes), ld_k_bytes))
    b_gptr1 = k.iadd(B_ptr, k.iadd(k.imul(k.u2u64(k.iadd(col_base, ld_row1)), K_bytes), ld_k_bytes))

    tid4_bytes = k.ishl(tid4, k.imm_u32(2))
    g_sw = k.ushr(group, k.imm_u32(1))
    wm_base = k.ishl(warp_m, k.imm_u32(6))
    wn_base = k.ishl(warp_n, k.imm_u32(5))

    a_row_byte = k.iadd(k.ishl(k.iadd(wm_base, group), k.imm_u32(6)), tid4_bytes)
    b_row_byte = k.iadd(k.ishl(k.iadd(wn_base, group), k.imm_u32(6)), tid4_bytes)
    a_kbase, b_kbase = [], []
    for c4 in range(4):
        sw = g_sw if c4 == 0 else k.ixor(k.imm_u32(c4), g_sw)
        sb = k.ishl(sw, k.imm_u32(4))
        a_kbase.append(k.iadd(a_row_byte, sb))
        b_kbase.append(k.iadd(b_row_byte, sb))

    N_bytes = k.u2u64(k.ishl(N_u32, k.imm_u32(2)))  # INT32 output = 4 B
    c_row0_base = k.iadd(row_base, k.iadd(wm_base, group))
    c_col_base = k.iadd(col_base, k.iadd(wn_base, k.ishl(tid4, k.imm_u32(1))))
    stride16_bytes = k.ishl(N_bytes, k.imm_u32(4))
    stride8_bytes = k.ishl(N_bytes, k.imm_u32(3))
    hoist_c_col = k.ishl(c_col_base, k.imm_u32(2)) if (_reg_align_pad & 1) else None
    hoist_c_r0 = k.imul(k.u2u64(c_row0_base), N_bytes) if (_reg_align_pad & 2) else None
    hoist_c_r8 = k.iadd(hoist_c_r0 if hoist_c_r0 is not None else k.imul(k.u2u64(c_row0_base), N_bytes),
                        stride8_bytes) if (_reg_align_pad & 4) else None

    zero_acc = k.vec([k.imm_u32(0)] * 4)
    acc = [[k.var("uvec4", f"c_{mi}_{ni}") for ni in range(4)] for mi in range(4)]
    for mi in range(4):
        for ni in range(4):
            k.var_store(acc[mi][ni], zero_acc)

    def load_gmem_tile(k_byte_off_u64):
        return (
            k.load_global(k.iadd(a_gptr0, k_byte_off_u64), 4, 32, align=16),
            k.load_global(k.iadd(a_gptr1, k_byte_off_u64), 4, 32, align=16),
            k.load_global(k.iadd(b_gptr0, k_byte_off_u64), 4, 32, align=16),
            k.load_global(k.iadd(b_gptr1, k_byte_off_u64), 4, 32, align=16),
        )

    def store_smem_tile(vals, stage_base: int):
        va0, va1, vb0, vb1 = vals
        k.store_shared(st_off0, va0, base=stage_base, align=16)
        k.store_shared(st_off1, va1, base=stage_base, align=16)
        k.store_shared(st_off0, vb0, base=stage_base + B_SMEM_OFF, align=16)
        k.store_shared(st_off1, vb1, base=stage_base + B_SMEM_OFF, align=16)

    def load_a_frag(stage_base: int, c0: int, c1: int, mi: int):
        off_m = stage_base + mi * 1024
        return k.vec([
            k.load_shared(a_kbase[c0], 1, 32, base=off_m,       align=4),
            k.load_shared(a_kbase[c0], 1, 32, base=off_m + 512, align=4),
            k.load_shared(a_kbase[c1], 1, 32, base=off_m,       align=4),
            k.load_shared(a_kbase[c1], 1, 32, base=off_m + 512, align=4),
        ])

    def compute_stage(stage_base: int):
        for ks in range(2):
            c0, c1 = ks * 2, ks * 2 + 1
            b_frags = []
            for ni in range(4):
                off_n = stage_base + B_SMEM_OFF + ni * 512
                b_frags.append(k.vec([
                    k.load_shared(b_kbase[c0], 1, 32, base=off_n, align=4),
                    k.load_shared(b_kbase[c1], 1, 32, base=off_n, align=4),
                ]))
            af_cur = load_a_frag(stage_base, c0, c1, 0)
            for mi in range(4):
                af_nxt = load_a_frag(stage_base, c0, c1, mi + 1) if mi + 1 < 4 else None
                for ni in range(4):
                    k.var_store(acc[mi][ni], k.imma_m16n8k32_i8(af_cur, b_frags[ni], k.var_load(acc[mi][ni])))
                af_cur = af_nxt

    if not double_buf:
        kv = k.var("uint", "k_idx")
        k.var_store(kv, k.imm_u32(0))
        with k.loop():
            kk = k.var_load(kv)
            with k.if_(k.uge(kk, K_u32)):
                k.break_()
            store_smem_tile(load_gmem_tile(k.u2u64(kk)), 0)
            k.barrier()
            compute_stage(0)
            k.barrier()
            k.var_store(kv, k.iadd(kk, k.imm_u32(BK)))
    else:
        store_smem_tile(load_gmem_tile(k.imm_u64(0)), 0)
        k.barrier()
        kv = k.var("uint", "k_idx")
        k.var_store(kv, k.imm_u32(BK))
        k_limit = k.isub(K_u32, k.imm_u32(BK))
        with k.loop():
            kk = k.var_load(kv)
            with k.if_(k.uge(kk, k_limit)):
                k.break_()
            v1 = load_gmem_tile(k.u2u64(kk))
            compute_stage(0)
            store_smem_tile(v1, STAGE_BYTES)
            k.barrier()
            v0 = load_gmem_tile(k.u2u64(k.iadd(kk, k.imm_u32(BK))))
            compute_stage(STAGE_BYTES)
            store_smem_tile(v0, 0)
            k.barrier()
            k.var_store(kv, k.iadd(kk, k.imm_u32(BK * 2)))
        vl = load_gmem_tile(k.u2u64(k_limit))
        compute_stage(0)
        store_smem_tile(vl, STAGE_BYTES)
        k.barrier()
        compute_stage(STAGE_BYTES)

    k.barrier()
    c_col_bytes = hoist_c_col if hoist_c_col is not None else k.ishl(c_col_base, k.imm_u32(2))
    c_r0_off = hoist_c_r0 if hoist_c_r0 is not None else k.imul(k.u2u64(c_row0_base), N_bytes)
    c_r8_off = hoist_c_r8 if hoist_c_r8 is not None else k.iadd(c_r0_off, stride8_bytes)
    for mi in range(4):
        r0o = c_r0_off if mi == 0 else k.iadd(c_r0_off, k.imul(k.imm_u64(mi), stride16_bytes))
        r8o = c_r8_off if mi == 0 else k.iadd(c_r8_off, k.imul(k.imm_u64(mi), stride16_bytes))
        for ni in range(4):
            co = k.u2u64(k.iadd(c_col_bytes, k.imm_u32((ni * 8) << 2)))
            cv = k.var_load(acc[mi][ni])
            k.store_global(k.iadd(C_ptr, k.iadd(r0o, co)), k.vec([k.channel(cv, 0), k.channel(cv, 1)]), align=8)
            k.store_global(k.iadd(C_ptr, k.iadd(r8o, co)), k.vec([k.channel(cv, 2), k.channel(cv, 3)]), align=8)

    return k.compile(dump_asm=dump_asm)


# =============================================================================
# 2. BF16 Input Tensor Core GEMM: C[M,N] (f32) = A[M,K] (bf16) @ B[N,K]^T (bf16)
#    Converts packed BF16 pairs -> FP16 in-register during global->shared load
#    (hidden behind LDG.128 latency) and executes on hmma.m16n8k16.f32 Tensor Cores!
# =============================================================================
def build_bgemm_tc_nt_bf16(dump_asm: bool = False, _reg_align_pad: int | None = None) -> CompiledKernel:
    if _reg_align_pad is None:
        best = None
        for pad in (0, 4, 2, 6, 1, 3, 5, 7):
            ck = build_bgemm_tc_nt_bf16(dump_asm=True, _reg_align_pad=pad)
            lines = ck.asm.splitlines()
            r0_m = sum(1 for l in lines if "hmma" in l and l.strip().startswith("r0..4"))
            movs = sum(1 for l in lines if " = mov r" in l and "rZ" not in l)
            if best is None or (r0_m, movs, ck.num_instrs) < (best[0], best[1], best[2]):
                best = (r0_m, movs, ck.num_instrs, ck)
            if r0_m == 0 and movs == 0:
                break
        ck = best[3]
        if not dump_asm:
            ck.asm = ""
        return ck

    BM, BN, BK = 128, 128, 32
    STAGE_BYTES = (BM * BK * 2) + (BN * BK * 2)
    B_SMEM_OFF = BM * BK * 2
    k = NIRKernel("bgemm_tc_nt_bf16_f32_128x128x32", local_size=(256, 1, 1), smem_bytes=STAGE_BYTES * 2)

    A_ptr = k.load_arg_u64(0x00)
    B_ptr = k.load_arg_u64(0x08)
    C_ptr = k.load_arg_u64(0x10)
    M_u32 = k.load_arg_u32(0x18)
    N_u32 = k.load_arg_u32(0x1c)
    K_u32 = k.load_arg_u32(0x20)

    bx, by = _l2_swizzle_2d(k, k.ushr(M_u32, k.imm_u32(7)), k.ushr(N_u32, k.imm_u32(7)))

    tid = k.channel(k.local_invocation_id(), 0)
    warp_id = k.ushr(tid, k.imm_u32(5))
    lane = k.iand(tid, k.imm_u32(31))
    group = k.ushr(lane, k.imm_u32(2))
    tid4 = k.iand(lane, k.imm_u32(3))
    warp_m = k.ushr(warp_id, k.imm_u32(2))
    warp_n = k.iand(warp_id, k.imm_u32(3))

    row_base = k.ishl(by, k.imm_u32(7))
    col_base = k.ishl(bx, k.imm_u32(7))

    ld_row0 = k.ushr(tid, k.imm_u32(2))
    ld_row1 = k.iadd(ld_row0, k.imm_u32(64))
    ld_col4 = k.iand(tid, k.imm_u32(3))
    ld_k_bytes = k.u2u64(k.ishl(ld_col4, k.imm_u32(4)))

    def swiz_store_off(row_u32, col4_u32):
        sw = k.ixor(col4_u32, k.iand(k.ushr(row_u32, k.imm_u32(1)), k.imm_u32(3)))
        return k.iadd(k.ishl(row_u32, k.imm_u32(6)), k.ishl(sw, k.imm_u32(4)))

    st_off0 = swiz_store_off(ld_row0, ld_col4)
    st_off1 = swiz_store_off(ld_row1, ld_col4)

    K_bytes = k.u2u64(k.ishl(K_u32, k.imm_u32(1)))
    a_gptr0 = k.iadd(A_ptr, k.iadd(k.imul(k.u2u64(k.iadd(row_base, ld_row0)), K_bytes), ld_k_bytes))
    a_gptr1 = k.iadd(A_ptr, k.iadd(k.imul(k.u2u64(k.iadd(row_base, ld_row1)), K_bytes), ld_k_bytes))
    b_gptr0 = k.iadd(B_ptr, k.iadd(k.imul(k.u2u64(k.iadd(col_base, ld_row0)), K_bytes), ld_k_bytes))
    b_gptr1 = k.iadd(B_ptr, k.iadd(k.imul(k.u2u64(k.iadd(col_base, ld_row1)), K_bytes), ld_k_bytes))

    tid4_bytes = k.ishl(tid4, k.imm_u32(2))
    g_sw = k.ushr(group, k.imm_u32(1))
    wm_base = k.ishl(warp_m, k.imm_u32(6))
    wn_base = k.ishl(warp_n, k.imm_u32(5))
    a_row_byte = k.iadd(k.ishl(k.iadd(wm_base, group), k.imm_u32(6)), tid4_bytes)
    b_row_byte = k.iadd(k.ishl(k.iadd(wn_base, group), k.imm_u32(6)), tid4_bytes)
    a_kbase, b_kbase = [], []
    for c4 in range(4):
        sw = g_sw if c4 == 0 else k.ixor(k.imm_u32(c4), g_sw)
        sb = k.ishl(sw, k.imm_u32(4))
        a_kbase.append(k.iadd(a_row_byte, sb))
        b_kbase.append(k.iadd(b_row_byte, sb))

    N_bytes = k.u2u64(k.ishl(N_u32, k.imm_u32(2)))
    c_row0_base = k.iadd(row_base, k.iadd(wm_base, group))
    c_col_base = k.iadd(col_base, k.iadd(wn_base, k.ishl(tid4, k.imm_u32(1))))
    stride16_bytes = k.ishl(N_bytes, k.imm_u32(4))
    stride8_bytes = k.ishl(N_bytes, k.imm_u32(3))
    hoist_c_col = k.ishl(c_col_base, k.imm_u32(2)) if (_reg_align_pad & 1) else None
    hoist_c_r0 = k.imul(k.u2u64(c_row0_base), N_bytes) if (_reg_align_pad & 2) else None
    hoist_c_r8 = k.iadd(hoist_c_r0 if hoist_c_r0 is not None else k.imul(k.u2u64(c_row0_base), N_bytes),
                        stride8_bytes) if (_reg_align_pad & 4) else None

    zero_acc = k.vec([k.imm_f32(0.0)] * 4)
    acc = [[k.var("vec4", f"c_{mi}_{ni}") for ni in range(4)] for mi in range(4)]
    for mi in range(4):
        for ni in range(4):
            k.var_store(acc[mi][ni], zero_acc)

    def bf16x8_to_f16x8(v_u32x4):
        out = []
        hi_mask = k.imm_u32(0xFFFF0000)
        sh16 = k.imm_u32(16)
        for c in range(4):
            w = k.channel(v_u32x4, c)
            lo_f32 = k.ishl(w, sh16)
            hi_f32 = k.iand(w, hi_mask)
            out.append(k.pack_half_2x16_split(lo_f32, hi_f32))
        return k.vec(out)

    def load_gmem_tile(k_byte_off_u64):
        return (
            k.load_global(k.iadd(a_gptr0, k_byte_off_u64), 4, 32, align=16),
            k.load_global(k.iadd(a_gptr1, k_byte_off_u64), 4, 32, align=16),
            k.load_global(k.iadd(b_gptr0, k_byte_off_u64), 4, 32, align=16),
            k.load_global(k.iadd(b_gptr1, k_byte_off_u64), 4, 32, align=16),
        )

    def store_smem_tile(vals, stage_base: int):
        va0, va1, vb0, vb1 = vals
        k.store_shared(st_off0, bf16x8_to_f16x8(va0), base=stage_base, align=16)
        k.store_shared(st_off1, bf16x8_to_f16x8(va1), base=stage_base, align=16)
        k.store_shared(st_off0, bf16x8_to_f16x8(vb0), base=stage_base + B_SMEM_OFF, align=16)
        k.store_shared(st_off1, bf16x8_to_f16x8(vb1), base=stage_base + B_SMEM_OFF, align=16)

    def compute_stage(stage_base: int):
        for ks in range(2):
            c0, c1 = ks * 2, ks * 2 + 1
            b_frags = []
            for ni in range(4):
                off_n = stage_base + B_SMEM_OFF + ni * 512
                b_frags.append(k.vec([
                    k.load_shared(b_kbase[c0], 1, 32, base=off_n, align=4),
                    k.load_shared(b_kbase[c1], 1, 32, base=off_n, align=4),
                ]))
            for mi in range(4):
                off_m = stage_base + mi * 1024
                a_frag = k.vec([
                    k.load_shared(a_kbase[c0], 1, 32, base=off_m,       align=4),
                    k.load_shared(a_kbase[c0], 1, 32, base=off_m + 512, align=4),
                    k.load_shared(a_kbase[c1], 1, 32, base=off_m,       align=4),
                    k.load_shared(a_kbase[c1], 1, 32, base=off_m + 512, align=4),
                ])
                for ni in range(4):
                    k.var_store(acc[mi][ni], k.hmma_m16n8k16_f32(a_frag, b_frags[ni], k.var_load(acc[mi][ni])))

    store_smem_tile(load_gmem_tile(k.imm_u64(0)), 0)
    k.barrier()
    kv = k.var("uint", "k_idx")
    k.var_store(kv, k.imm_u32(BK))
    k_limit = k.isub(K_u32, k.imm_u32(BK))
    with k.loop():
        kk = k.var_load(kv)
        with k.if_(k.uge(kk, k_limit)):
            k.break_()
        v1 = load_gmem_tile(k.u2u64(k.ishl(kk, k.imm_u32(1))))
        compute_stage(0)
        store_smem_tile(v1, STAGE_BYTES)
        k.barrier()
        v0 = load_gmem_tile(k.u2u64(k.ishl(k.iadd(kk, k.imm_u32(BK)), k.imm_u32(1))))
        compute_stage(STAGE_BYTES)
        store_smem_tile(v0, 0)
        k.barrier()
        k.var_store(kv, k.iadd(kk, k.imm_u32(BK * 2)))
    vl = load_gmem_tile(k.u2u64(k.ishl(k_limit, k.imm_u32(1))))
    compute_stage(0)
    store_smem_tile(vl, STAGE_BYTES)
    k.barrier()
    compute_stage(STAGE_BYTES)

    k.barrier()
    c_col_bytes = hoist_c_col if hoist_c_col is not None else k.ishl(c_col_base, k.imm_u32(2))
    c_r0_off = hoist_c_r0 if hoist_c_r0 is not None else k.imul(k.u2u64(c_row0_base), N_bytes)
    c_r8_off = hoist_c_r8 if hoist_c_r8 is not None else k.iadd(c_r0_off, stride8_bytes)
    for mi in range(4):
        r0o = c_r0_off if mi == 0 else k.iadd(c_r0_off, k.imul(k.imm_u64(mi), stride16_bytes))
        r8o = c_r8_off if mi == 0 else k.iadd(c_r8_off, k.imul(k.imm_u64(mi), stride16_bytes))
        for ni in range(4):
            co = k.u2u64(k.iadd(c_col_bytes, k.imm_u32((ni * 8) << 2)))
            cv = k.var_load(acc[mi][ni])
            k.store_global(k.iadd(C_ptr, k.iadd(r0o, co)), k.vec([k.channel(cv, 0), k.channel(cv, 1)]), align=8)
            k.store_global(k.iadd(C_ptr, k.iadd(r8o, co)), k.vec([k.channel(cv, 2), k.channel(cv, 3)]), align=8)

    return k.compile(dump_asm=dump_asm)


# =============================================================================
# 3. Arbitrary-Shape & NN/NT Bounds-Checked FP16 Tensor Core GEMM
#    Handles ANY positive (M, N, K) — including non-multiples of 128/32/2!
#    layout="NN": C[M,N] (f32) = A[M,K] (f16) @ B[K,N] (f16) (transposes B in SMEM!)
#    layout="NT": C[M,N] (f32) = A[M,K] (f16) @ B[N,K]^T (f16)
#    Grid: ((N + 127)//128, (M + 127)//128, 1), block: (256, 1, 1)
# =============================================================================
def build_hgemm_tc_general(layout: str = "NN", dump_asm: bool = False,
                           _reg_align_pad: int | None = None) -> CompiledKernel:
    assert layout in ("NN", "NT")
    if _reg_align_pad is None:
        best = None
        for pad in (0, 4, 2, 6, 1, 3, 5, 7):
            ck = build_hgemm_tc_general(layout=layout, dump_asm=True, _reg_align_pad=pad)
            lines = ck.asm.splitlines()
            r0_m = sum(1 for l in lines if "hmma" in l and l.strip().startswith("r0..4"))
            movs = sum(1 for l in lines if " = mov r" in l and "rZ" not in l)
            if best is None or (r0_m, movs, ck.num_instrs) < (best[0], best[1], best[2]):
                best = (r0_m, movs, ck.num_instrs, ck)
            if r0_m == 0 and movs == 0:
                break
        ck = best[3]
        if not dump_asm:
            ck.asm = ""
        return ck

    BM, BN, BK = 128, 128, 32
    B_SMEM_OFF = BM * BK * 2  # 8192 B
    SMEM_BYTES = B_SMEM_OFF * 2  # 16384 B

    k = NIRKernel(f"hgemm_tc_gen_{layout.lower()}_f32_128x128x32",
                  local_size=(256, 1, 1), smem_bytes=SMEM_BYTES)

    A_ptr = k.load_arg_u64(0x00)
    B_ptr = k.load_arg_u64(0x08)
    C_ptr = k.load_arg_u64(0x10)
    M_u32 = k.load_arg_u32(0x18)
    N_u32 = k.load_arg_u32(0x1c)
    K_u32 = k.load_arg_u32(0x20)

    wg = k.workgroup_id()
    bx = k.channel(wg, 0)
    by = k.channel(wg, 1)

    tid = k.channel(k.local_invocation_id(), 0)
    warp_id = k.ushr(tid, k.imm_u32(5))
    lane = k.iand(tid, k.imm_u32(31))
    group = k.ushr(lane, k.imm_u32(2))
    tid4 = k.iand(lane, k.imm_u32(3))
    warp_m = k.ushr(warp_id, k.imm_u32(2))
    warp_n = k.iand(warp_id, k.imm_u32(3))

    row_base = k.ishl(by, k.imm_u32(7))
    col_base = k.ishl(bx, k.imm_u32(7))

    # Each thread loads 16 FP16 elements of A (2 rows x 8 cols) & 16 FP16 elements of B
    # using bounds-checked 16-bit loads -> packs into XOR-swizzled SMEM (zero-padded OOB).
    # For A[M, K]: ld_row0 = tid >> 2 (0..63), ld_row1 = ld_row0 + 64, ld_k0 = (tid & 3) * 8 (0,8,16,24)
    ld_row0 = k.ushr(tid, k.imm_u32(2))
    ld_row1 = k.iadd(ld_row0, k.imm_u32(64))
    ld_col4 = k.iand(tid, k.imm_u32(3))
    ld_k0 = k.ishl(ld_col4, k.imm_u32(3))

    def swiz_store_off(row_u32, col4_u32):
        sw = k.ixor(col4_u32, k.iand(k.ushr(row_u32, k.imm_u32(1)), k.imm_u32(3)))
        return k.iadd(k.ishl(row_u32, k.imm_u32(6)), k.ishl(sw, k.imm_u32(4)))

    st_off0 = swiz_store_off(ld_row0, ld_col4)
    st_off1 = swiz_store_off(ld_row1, ld_col4)

    tid4_bytes = k.ishl(tid4, k.imm_u32(2))
    g_sw = k.ushr(group, k.imm_u32(1))
    wm_base = k.ishl(warp_m, k.imm_u32(6))
    wn_base = k.ishl(warp_n, k.imm_u32(5))
    a_row_byte = k.iadd(k.ishl(k.iadd(wm_base, group), k.imm_u32(6)), tid4_bytes)
    b_row_byte = k.iadd(k.ishl(k.iadd(wn_base, group), k.imm_u32(6)), tid4_bytes)
    a_kbase, b_kbase = [], []
    for c4 in range(4):
        sw = g_sw if c4 == 0 else k.ixor(k.imm_u32(c4), g_sw)
        sb = k.ishl(sw, k.imm_u32(4))
        a_kbase.append(k.iadd(a_row_byte, sb))
        b_kbase.append(k.iadd(b_row_byte, sb))

    # Hoist epilogue scalars for alignment
    N_bytes = k.u2u64(k.ishl(N_u32, k.imm_u32(2)))
    c_row0_base = k.iadd(row_base, k.iadd(wm_base, group))
    c_col_base = k.iadd(col_base, k.iadd(wn_base, k.ishl(tid4, k.imm_u32(1))))
    hoist1 = k.ishl(c_col_base, k.imm_u32(2)) if (_reg_align_pad & 1) else None
    hoist2 = k.imul(k.u2u64(c_row0_base), N_bytes) if (_reg_align_pad & 2) else None
    hoist3 = k.iadd(hoist2 if hoist2 is not None else k.imul(k.u2u64(c_row0_base), N_bytes),
                    k.ishl(N_bytes, k.imm_u32(3))) if (_reg_align_pad & 4) else None

    zero_acc = k.vec([k.imm_f32(0.0)] * 4)
    acc = [[k.var("vec4", f"c_{mi}_{ni}") for ni in range(4)] for mi in range(4)]
    for mi in range(4):
        for ni in range(4):
            k.var_store(acc[mi][ni], zero_acc)

    K_u64 = k.u2u64(K_u32)
    N_u64 = k.u2u64(N_u32)
    z16 = k.imm_u16(0)

    def load_row_8f16_safe(base_ptr, row_idx, row_lim, k_start, k_lim):
        """Load 8 FP16 from row_major[row_idx, k_start..k_start+7] into u32x4 (0 if OOB)."""
        row_ok = k.ult(row_idx, row_lim)
        row_byte = k.imul(k.u2u64(row_idx), k.ishl(k.u2u64(k_lim), k.imm_u32(1)))
        words = []
        for w in range(4):
            h = []
            for s in range(2):
                ki = k.iadd(k_start, k.imm_u32(w * 2 + s))
                in_b = k.iand(row_ok, k.ult(ki, k_lim))
                v_var = k.var("uint16_t", "tmp16")
                k.var_store(v_var, z16)
                with k.if_(in_b):
                    addr = k.iadd(base_ptr, k.iadd(row_byte, k.u2u64(k.ishl(ki, k.imm_u32(1)))))
                    k.var_store(v_var, k.load_global(addr, 1, 16, align=2))
                h.append(k.var_load(v_var))
            words.append(k.pack_32_2x16_split(h[0], h[1]))
        return k.vec(words)

    def load_col_8f16_safe_nn(base_ptr, n_idx, n_lim, k_start, k_lim):
        """For NN layout B[K, N]: load B[k_start..k_start+7, n_idx] (transposed!) into u32x4."""
        n_ok = k.ult(n_idx, n_lim)
        n_byte = k.u2u64(k.ishl(n_idx, k.imm_u32(1)))
        n_stride = k.ishl(N_u64, k.imm_u32(1))
        words = []
        for w in range(4):
            h = []
            for s in range(2):
                ki = k.iadd(k_start, k.imm_u32(w * 2 + s))
                in_b = k.iand(n_ok, k.ult(ki, k_lim))
                v_var = k.var("uint16_t", "tmp16b")
                k.var_store(v_var, z16)
                with k.if_(in_b):
                    addr = k.iadd(base_ptr, k.iadd(k.imul(k.u2u64(ki), n_stride), n_byte))
                    k.var_store(v_var, k.load_global(addr, 1, 16, align=2))
                h.append(k.var_load(v_var))
            words.append(k.pack_32_2x16_split(h[0], h[1]))
        return k.vec(words)

    kv = k.var("uint", "k_idx")
    k.var_store(kv, k.imm_u32(0))
    with k.loop():
        kk = k.var_load(kv)
        with k.if_(k.uge(kk, K_u32)):
            k.break_()
        k_pos = k.iadd(kk, ld_k0)

        # Load A[row_base + ld_row{0,1}, k_pos..k_pos+7]
        va0 = load_row_8f16_safe(A_ptr, k.iadd(row_base, ld_row0), M_u32, k_pos, K_u32)
        va1 = load_row_8f16_safe(A_ptr, k.iadd(row_base, ld_row1), M_u32, k_pos, K_u32)
        if layout == "NT":
            vb0 = load_row_8f16_safe(B_ptr, k.iadd(col_base, ld_row0), N_u32, k_pos, K_u32)
            vb1 = load_row_8f16_safe(B_ptr, k.iadd(col_base, ld_row1), N_u32, k_pos, K_u32)
        else:
            vb0 = load_col_8f16_safe_nn(B_ptr, k.iadd(col_base, ld_row0), N_u32, k_pos, K_u32)
            vb1 = load_col_8f16_safe_nn(B_ptr, k.iadd(col_base, ld_row1), N_u32, k_pos, K_u32)

        k.store_shared(st_off0, va0, base=0, align=16)
        k.store_shared(st_off1, va1, base=0, align=16)
        k.store_shared(st_off0, vb0, base=B_SMEM_OFF, align=16)
        k.store_shared(st_off1, vb1, base=B_SMEM_OFF, align=16)
        k.barrier()

        for ks in range(2):
            c0, c1 = ks * 2, ks * 2 + 1
            b_frags = []
            for ni in range(4):
                off_n = B_SMEM_OFF + ni * 512
                b_frags.append(k.vec([
                    k.load_shared(b_kbase[c0], 1, 32, base=off_n, align=4),
                    k.load_shared(b_kbase[c1], 1, 32, base=off_n, align=4),
                ]))
            for mi in range(4):
                off_m = mi * 1024
                a_frag = k.vec([
                    k.load_shared(a_kbase[c0], 1, 32, base=off_m,       align=4),
                    k.load_shared(a_kbase[c0], 1, 32, base=off_m + 512, align=4),
                    k.load_shared(a_kbase[c1], 1, 32, base=off_m,       align=4),
                    k.load_shared(a_kbase[c1], 1, 32, base=off_m + 512, align=4),
                ])
                for ni in range(4):
                    k.var_store(acc[mi][ni], k.hmma_m16n8k16_f32(a_frag, b_frags[ni], k.var_load(acc[mi][ni])))
        k.barrier()
        k.var_store(kv, k.iadd(kk, k.imm_u32(BK)))

    k.barrier()
    # Bounds-checked scalar stores for arbitrary odd (M, N)
    _ = (hoist1, hoist2, hoist3)
    for mi in range(4):
        r0 = k.iadd(c_row0_base, k.imm_u32(mi * 16))
        r8 = k.iadd(c_row0_base, k.imm_u32(mi * 16 + 8))
        r0_ok = k.ult(r0, M_u32)
        r8_ok = k.ult(r8, M_u32)
        r0_off = k.imul(k.u2u64(r0), N_bytes)
        r8_off = k.imul(k.u2u64(r8), N_bytes)
        for ni in range(4):
            c0 = k.iadd(c_col_base, k.imm_u32(ni * 8))
            c1 = k.iadd(c0, k.imm_u32(1))
            cv = k.var_load(acc[mi][ni])
            with k.if_(k.iand(r0_ok, k.ult(c0, N_u32))):
                k.store_global(k.iadd(C_ptr, k.iadd(r0_off, k.u2u64(k.ishl(c0, k.imm_u32(2))))), k.channel(cv, 0), align=4)
            with k.if_(k.iand(r0_ok, k.ult(c1, N_u32))):
                k.store_global(k.iadd(C_ptr, k.iadd(r0_off, k.u2u64(k.ishl(c1, k.imm_u32(2))))), k.channel(cv, 1), align=4)
            with k.if_(k.iand(r8_ok, k.ult(c0, N_u32))):
                k.store_global(k.iadd(C_ptr, k.iadd(r8_off, k.u2u64(k.ishl(c0, k.imm_u32(2))))), k.channel(cv, 2), align=4)
            with k.if_(k.iand(r8_ok, k.ult(c1, N_u32))):
                k.store_global(k.iadd(C_ptr, k.iadd(r8_off, k.u2u64(k.ishl(c1, k.imm_u32(2))))), k.channel(cv, 3), align=4)

    return k.compile(dump_asm=dump_asm)


# =============================================================================
# 4. High-Throughput Pipelined FP16->FP16 4x8 Tensor Core GEMM (BK=32 & BK=64)
#    Overlaps next B-fragment LDS.32 with current HMMA group + supports Split-K via grid.z!
#    Args: A_ptr(0), B_ptr(8), C_ptr(16), M(24), N(28), K(32), K_per_split(36)
#    When grid_z == 1, K_per_split == K and writes directly to C[M, N].
#    When grid_z > 1, writes slice bz to C_ws[bz * M * N + row * N + col].
# =============================================================================
def build_hgemm_tc_nt_f16_4x8_opt(bk: int = 32, split_k: bool = False,
                                  dump_asm: bool = False) -> CompiledKernel:
    assert bk in (32, 64)
    BM, BN = 128, 128
    # For BK=64, store as TWO 128x32 half-tiles side-by-side (As_hi at +16384, Bs_hi at +24576)
    # so the exact same 64-byte XOR-swizzled bank-conflict-free offsets work with ZERO extra regs!
    HALF_BYTES = BM * 32 * 2   # 8192 B
    SMEM_BYTES = HALF_BYTES * (4 if bk == 64 else 2)  # 16 KB (BK=32) or 32 KB (BK=64)

    name = f"hgemm_tc_nt_f16_4x8_bk{bk}{'_splitk' if split_k else ''}"
    k = NIRKernel(name, local_size=(128, 1, 1), smem_bytes=SMEM_BYTES)

    A_ptr = k.load_arg_u64(0x00)
    B_ptr = k.load_arg_u64(0x08)
    C_ptr = k.load_arg_u64(0x10)
    M_u32 = k.load_arg_u32(0x18)
    N_u32 = k.load_arg_u32(0x1c)
    K_u32 = k.load_arg_u32(0x20)
    K_split = k.load_arg_u32(0x24) if split_k else K_u32

    wg = k.workgroup_id()
    bz = k.channel(wg, 2) if split_k else k.imm_u32(0)
    bx, by = _l2_swizzle_2d(k, k.ushr(M_u32, k.imm_u32(7)), k.ushr(N_u32, k.imm_u32(7)))

    tid = k.channel(k.local_invocation_id(), 0)
    warp_id = k.ushr(tid, k.imm_u32(5))
    lane = k.iand(tid, k.imm_u32(31))
    group = k.ushr(lane, k.imm_u32(2))
    tid4 = k.iand(lane, k.imm_u32(3))
    warp_m = k.ushr(warp_id, k.imm_u32(1))
    warp_n = k.iand(warp_id, k.imm_u32(1))

    row_base = k.ishl(by, k.imm_u32(7))
    col_base = k.ishl(bx, k.imm_u32(7))

    ld_row0 = k.ushr(tid, k.imm_u32(2))
    ld_col4 = k.iand(tid, k.imm_u32(3))
    ld_k_bytes = k.u2u64(k.ishl(ld_col4, k.imm_u32(4)))
    sw0 = k.ixor(ld_col4, k.iand(k.ushr(ld_row0, k.imm_u32(1)), k.imm_u32(3)))
    st_off0 = k.iadd(k.ishl(ld_row0, k.imm_u32(6)), k.ishl(sw0, k.imm_u32(4)))

    K_bytes = k.u2u64(k.ishl(K_u32, k.imm_u32(1)))
    K32_bytes = k.ishl(K_bytes, k.imm_u32(5))
    k_start = k.imul(bz, K_split) if split_k else k.imm_u32(0)
    k_end_raw = k.iadd(k_start, K_split) if split_k else K_u32
    k_end = k.bcsel(k.ult(k_end_raw, K_u32), k_end_raw, K_u32) if split_k else K_u32

    a_gptr0 = k.iadd(A_ptr, k.iadd(k.imul(k.u2u64(k.iadd(row_base, ld_row0)), K_bytes), ld_k_bytes))
    b_gptr0 = k.iadd(B_ptr, k.iadd(k.imul(k.u2u64(k.iadd(col_base, ld_row0)), K_bytes), ld_k_bytes))

    tid4_bytes = k.ishl(tid4, k.imm_u32(2))
    g_sw = k.ushr(group, k.imm_u32(1))
    wm_base = k.ishl(warp_m, k.imm_u32(6))
    wn_base = k.ishl(warp_n, k.imm_u32(6))
    a_row_byte = k.iadd(k.ishl(k.iadd(wm_base, group), k.imm_u32(6)), tid4_bytes)
    b_row_byte = k.iadd(k.ishl(k.iadd(wn_base, group), k.imm_u32(6)), tid4_bytes)
    a_kbase, b_kbase = [], []
    for c4 in range(4):
        sw = g_sw if c4 == 0 else k.ixor(k.imm_u32(c4), g_sw)
        sb = k.ishl(sw, k.imm_u32(4))
        a_kbase.append(k.iadd(a_row_byte, sb))
        b_kbase.append(k.iadd(b_row_byte, sb))

    zero_acc = k.vec([k.imm_u16(0)] * 4)
    acc = [[k.var("f16vec4", f"c_{mi}_{ni}") for ni in range(8)] for mi in range(4)]
    for mi in range(4):
        for ni in range(8):
            k.var_store(acc[mi][ni], zero_acc)

    def compute_half_pipelined(a_base: int, b_base: int):
        """Pipelined K=32 slice: preloads next B-frag while current 4 HMMAs execute!"""
        for ks in range(2):
            c0, c1 = ks * 2, ks * 2 + 1
            af = [k.vec([
                k.load_shared(a_kbase[c0], 1, 32, base=a_base + mi * 1024,       align=4),
                k.load_shared(a_kbase[c0], 1, 32, base=a_base + mi * 1024 + 512, align=4),
                k.load_shared(a_kbase[c1], 1, 32, base=a_base + mi * 1024,       align=4),
                k.load_shared(a_kbase[c1], 1, 32, base=a_base + mi * 1024 + 512, align=4),
            ]) for mi in range(4)]
            # Software-pipeline B-frag loads across ni=0..7
            bf_cur = k.vec([
                k.load_shared(b_kbase[c0], 1, 32, base=b_base, align=4),
                k.load_shared(b_kbase[c1], 1, 32, base=b_base, align=4),
            ])
            for ni in range(8):
                bf_nxt = None
                if ni + 1 < 8:
                    off_nxt = b_base + (ni + 1) * 512
                    bf_nxt = k.vec([
                        k.load_shared(b_kbase[c0], 1, 32, base=off_nxt, align=4),
                        k.load_shared(b_kbase[c1], 1, 32, base=off_nxt, align=4),
                    ])
                for mi in range(4):
                    k.var_store(acc[mi][ni], k.hmma_m16n8k16_f16(af[mi], bf_cur, k.var_load(acc[mi][ni])))
                bf_cur = bf_nxt

    kv = k.var("uint", "k_idx")
    k.var_store(kv, k_start)
    with k.loop():
        kk = k.var_load(kv)
        with k.if_(k.uge(kk, k_end)):
            k.break_()
        kbo = k.u2u64(k.ishl(kk, k.imm_u32(1)))
        ap = k.iadd(a_gptr0, kbo)
        bp = k.iadd(b_gptr0, kbo)
        va0 = [k.load_global(k.iadd(ap, k.imul(k.imm_u64(r), K32_bytes)), 4, 32, align=16) for r in range(4)]
        vb0 = [k.load_global(k.iadd(bp, k.imul(k.imm_u64(r), K32_bytes)), 4, 32, align=16) for r in range(4)]
        for r in range(4):
            k.store_shared(st_off0, va0[r], base=r * 2048, align=16)
        for r in range(4):
            k.store_shared(st_off0, vb0[r], base=HALF_BYTES + r * 2048, align=16)
        if bk == 64:
            ap2 = k.iadd(ap, k.imm_u64(64))  # +32 FP16 = +64 bytes
            bp2 = k.iadd(bp, k.imm_u64(64))
            va1 = [k.load_global(k.iadd(ap2, k.imul(k.imm_u64(r), K32_bytes)), 4, 32, align=16) for r in range(4)]
            vb1 = [k.load_global(k.iadd(bp2, k.imul(k.imm_u64(r), K32_bytes)), 4, 32, align=16) for r in range(4)]
            for r in range(4):
                k.store_shared(st_off0, va1[r], base=HALF_BYTES * 2 + r * 2048, align=16)
            for r in range(4):
                k.store_shared(st_off0, vb1[r], base=HALF_BYTES * 3 + r * 2048, align=16)
        k.barrier()

        compute_half_pipelined(0, HALF_BYTES)
        if bk == 64:
            compute_half_pipelined(HALF_BYTES * 2, HALF_BYTES * 3)
        k.barrier()
        k.var_store(kv, k.iadd(kk, k.imm_u32(bk)))

    k.barrier()
    N_bytes = k.u2u64(k.ishl(N_u32, k.imm_u32(1)))
    if split_k:
        slice_bytes = k.imul(k.u2u64(M_u32), N_bytes)
        C_out = k.iadd(C_ptr, k.imul(k.u2u64(bz), slice_bytes))
    else:
        C_out = C_ptr

    r0b = k.iadd(row_base, k.iadd(wm_base, group))
    cb = k.iadd(col_base, k.iadd(wn_base, k.ishl(tid4, k.imm_u32(1))))
    for mi in range(4):
        r0o = k.imul(k.u2u64(k.iadd(r0b, k.imm_u32(mi * 16))), N_bytes)
        r8o = k.imul(k.u2u64(k.iadd(r0b, k.imm_u32(mi * 16 + 8))), N_bytes)
        for ni in range(8):
            co = k.u2u64(k.ishl(k.iadd(cb, k.imm_u32(ni * 8)), k.imm_u32(1)))
            cv = k.var_load(acc[mi][ni])
            k.store_global(k.iadd(C_out, k.iadd(r0o, co)), k.vec([k.channel(cv, 0), k.channel(cv, 1)]), align=4)
            k.store_global(k.iadd(C_out, k.iadd(r8o, co)), k.vec([k.channel(cv, 2), k.channel(cv, 3)]), align=4)

    return k.compile(dump_asm=dump_asm)


def build_splitk_reduce_f16(dump_asm: bool = False) -> CompiledKernel:
    """Fast vectorized FP16 Split-K workspace reduction: C[i] = sum_{s=0..S-1} W[s, i] (8 FP16/thread)."""
    k = NIRKernel("splitk_reduce_f16", local_size=(256, 1, 1))
    W_ptr = k.load_arg_u64(0x00)
    C_ptr = k.load_arg_u64(0x08)
    n_elems = k.load_arg_u32(0x10)  # total FP16 elements = M * N (multiple of 8)
    n_splits = k.load_arg_u32(0x14)

    gid = k.channel(k.global_invocation_id(), 0)
    elem_idx = k.ishl(gid, k.imm_u32(3))  # 8 FP16 per thread = 16 bytes
    with k.if_(k.ult(elem_idx, n_elems)):
        off = k.u2u64(k.ishl(elem_idx, k.imm_u32(1)))
        stride = k.u2u64(k.ishl(n_elems, k.imm_u32(1)))
        # Accumulate 8 elements in FP32 for high precision, then pack back to FP16
        s0 = k.var("vec4", "s0"); s1 = k.var("vec4", "s1")
        z4 = k.vec([k.imm_f32(0.0)] * 4)
        k.var_store(s0, z4); k.var_store(s1, z4)
        sv = k.var("uint", "si")
        k.var_store(sv, k.imm_u32(0))
        with k.loop():
            si = k.var_load(sv)
            with k.if_(k.uge(si, n_splits)):
                k.break_()
            addr = k.iadd(W_ptr, k.iadd(k.imul(k.u2u64(si), stride), off))
            v = k.load_global(addr, 4, 32, align=16, access=ACCESS_NON_TEMPORAL)
            # Unpack 4 u32 -> 8 f32 and accumulate
            a0 = k.var_load(s0); a1 = k.var_load(s1)
            f = []
            for w in range(4):
                uw = k.channel(v, w)
                f.append(k.f2f32(k.unpack_32_2x16_lo(uw)))
                f.append(k.f2f32(k.unpack_32_2x16_hi(uw)))
            k.var_store(s0, k.vec([k.fadd(k.channel(a0, j), f[j]) for j in range(4)]))
            k.var_store(s1, k.vec([k.fadd(k.channel(a1, j), f[4 + j]) for j in range(4)]))
            k.var_store(sv, k.iadd(si, k.imm_u32(1)))
        a0 = k.var_load(s0); a1 = k.var_load(s1)
        out = k.vec([
            k.pack_half_2x16_split(k.channel(a0, 0), k.channel(a0, 1)),
            k.pack_half_2x16_split(k.channel(a0, 2), k.channel(a0, 3)),
            k.pack_half_2x16_split(k.channel(a1, 0), k.channel(a1, 1)),
            k.pack_half_2x16_split(k.channel(a1, 2), k.channel(a1, 3)),
        ])
        k.store_global(k.iadd(C_ptr, off), out, align=16, access=ACCESS_NON_TEMPORAL)

    return k.compile(dump_asm=dump_asm)


# =============================================================================
# 5. High-Performance Dual-Issue FP32 SGEMM (C[M,N] = A[M,K] @ B[K,N])
#    - BM=128, BN=128, BK=16, 256 threads (16x16), 8x8 register tile per thread
#    - Double-buffered SMEM (2 x 16 KB = 32 KB -> 1 bar.sync per K-tile, 2 CTAs/SM!)
#    - Transposed As_T[BK][BM] + Bs[BK][BN] -> BOTH inner loads use 128-bit LDS.128!
#      (Cuts SMEM instructions by 4x: 4 LDS.128 per 64 FFMA = 16 FFMA per LDS!)
#    - L2-friendly 8-row CTA swizzle + hoisted pointer arithmetic -> dual-issue FFMA!
# =============================================================================
def build_sgemm_fp32_lds128_dbuf(reuse: bool = True, dump_asm: bool = False) -> CompiledKernel:
    BM, BN, BK = 128, 128, 16
    AS_STRIDE = 132                              # +4 floats padding -> 528 B/row (16B aligned, 0 STS.32 bank conflicts!)
    B_SMEM_OFF = BK * AS_STRIDE * 4              # 8448 B
    STAGE_BYTES = B_SMEM_OFF + (BK * BN * 4)     # 8448 + 8192 = 16640 B
    SMEM_BYTES = STAGE_BYTES * 2                 # 33280 B (fits 2-3 CTAs/SM in 100 KB carveout!)

    k = NIRKernel("sgemm_fp32_lds128_dbuf_128x128x16", local_size=(256, 1, 1), smem_bytes=SMEM_BYTES)

    A_ptr = k.load_arg_u64(0x00)
    B_ptr = k.load_arg_u64(0x08)
    C_ptr = k.load_arg_u64(0x10)
    M_u32 = k.load_arg_u32(0x18)
    N_u32 = k.load_arg_u32(0x1c)
    K_u32 = k.load_arg_u32(0x20)

    bx, by = _l2_swizzle_2d(k, k.ushr(M_u32, k.imm_u32(7)), k.ushr(N_u32, k.imm_u32(7)))

    tid = k.channel(k.local_invocation_id(), 0)  # 0..255
    # Warp-tiled 2D thread layout for conflict-free LDS.128:
    #   tx in 0..15 (along N), ty in 0..15 (along M)
    tx = k.iand(tid, k.imm_u32(15))
    ty = k.ushr(tid, k.imm_u32(4))

    row_base = k.ishl(by, k.imm_u32(7))
    col_base = k.ishl(bx, k.imm_u32(7))

    # Cooperative global loads (256 threads load 128x16 A = 2048 floats = 8 floats/thread = 2x float4!):
    #   A[128 x 16]: each row = 4 float4 -> ld_a_row0 = tid >> 2 (0..63), ld_a_row1 = +64, ld_a_k4 = (tid & 3) * 4
    ld_a_row0 = k.ushr(tid, k.imm_u32(2))
    ld_a_row1 = k.iadd(ld_a_row0, k.imm_u32(64))
    ld_a_k4 = k.ishl(k.iand(tid, k.imm_u32(3)), k.imm_u32(2))  # 0, 4, 8, 12

    #   B[16 x 128]: each row = 32 float4 -> ld_b_k0 = tid >> 5 (0..7), ld_b_k1 = +8, ld_b_n4 = (tid & 31) * 4
    ld_b_k0 = k.ushr(tid, k.imm_u32(5))
    ld_b_k1 = k.iadd(ld_b_k0, k.imm_u32(8))
    ld_b_n4 = k.ishl(k.iand(tid, k.imm_u32(31)), k.imm_u32(2))  # 0..124 step 4

    K_bytes = k.u2u64(k.ishl(K_u32, k.imm_u32(2)))
    N_bytes = k.u2u64(k.ishl(N_u32, k.imm_u32(2)))
    N8_bytes = k.ishl(N_bytes, k.imm_u32(3))  # 8 * N * 4

    a_gptr0 = k.iadd(A_ptr, k.iadd(k.imul(k.u2u64(k.iadd(row_base, ld_a_row0)), K_bytes),
                                   k.u2u64(k.ishl(ld_a_k4, k.imm_u32(2)))))
    a_gptr1 = k.iadd(A_ptr, k.iadd(k.imul(k.u2u64(k.iadd(row_base, ld_a_row1)), K_bytes),
                                   k.u2u64(k.ishl(ld_a_k4, k.imm_u32(2)))))
    b_gptr0 = k.iadd(B_ptr, k.iadd(k.imul(k.u2u64(ld_b_k0), N_bytes),
                                   k.u2u64(k.ishl(k.iadd(col_base, ld_b_n4), k.imm_u32(2)))))
    b_gptr1 = k.iadd(b_gptr0, N8_bytes)

    # Shared store offsets:
    #   As_T[k][m]: row stride = 132 floats = 528 bytes (zero 32-bank conflicts on STS.32!).
    a_st_base0 = k.iadd(k.imul(ld_a_k4, k.imm_u32(AS_STRIDE * 4)), k.ishl(ld_a_row0, k.imm_u32(2)))
    a_st_base1 = k.iadd(a_st_base0, k.imm_u32(64 * 4))  # +256 bytes (+64 rows along m)
    #   Bs[k][n]: row stride = 128 floats = 512 bytes -> 128-bit STS.128!
    b_st_off0 = k.iadd(k.ishl(ld_b_k0, k.imm_u32(9)), k.ishl(ld_b_n4, k.imm_u32(2)))
    b_st_off1 = k.iadd(b_st_off0, k.imm_u32(8 * 512))

    # Inner-loop LDS.128 offsets:
    #   Each thread computes 2x2 sub-tiles of 4x4 (total 8x8):
    #     m in {ty*4 .. ty*4+3, ty*4+64 .. ty*4+67}  -> 2x LDS.128 from As_T[ks][ty*4] & As_T[ks][ty*4+64]
    #     n in {tx*4 .. tx*4+3, tx*4+64 .. tx*4+67}  -> 2x LDS.128 from Bs[ks][tx*4]   & Bs[ks][tx*4+64]
    #   (Spacing by +64 avoids bank conflicts across all 16 threads in a half-warp!)
    a_ld_base = k.ishl(ty, k.imm_u32(4))  # ty * 16 bytes (float4)
    b_ld_base = k.ishl(tx, k.imm_u32(4))  # tx * 16 bytes (float4)

    # 64 scalar FP32 accumulators (8x8 register tile)
    acc = [[k.var("float", f"c_{i}_{j}") for j in range(8)] for i in range(8)]
    z0 = k.imm_f32(0.0)
    for i in range(8):
        for j in range(8):
            k.var_store(acc[i][j], z0)

    def load_gmem(k_u32):
        k_off_a = k.u2u64(k.ishl(k_u32, k.imm_u32(2)))
        k_off_b = k.imul(k.u2u64(k_u32), N_bytes)
        return (
            k.load_global(k.iadd(a_gptr0, k_off_a), 4, 32, align=16),
            k.load_global(k.iadd(a_gptr1, k_off_a), 4, 32, align=16),
            k.load_global(k.iadd(b_gptr0, k_off_b), 4, 32, align=16),
            k.load_global(k.iadd(b_gptr1, k_off_b), 4, 32, align=16),
        )

    def store_smem(vals, stage_base: int):
        va0, va1, vb0, vb1 = vals
        for c in range(4):
            k.store_shared(a_st_base0, k.channel(va0, c), base=stage_base + c * AS_STRIDE * 4, align=4)
            k.store_shared(a_st_base1, k.channel(va1, c), base=stage_base + c * AS_STRIDE * 4, align=4)
        k.store_shared(b_st_off0, vb0, base=stage_base + B_SMEM_OFF, align=16)
        k.store_shared(b_st_off1, vb1, base=stage_base + B_SMEM_OFF, align=16)

    def compute_stage(stage_base: int):
        for ks in range(BK):
            a_off = stage_base + ks * AS_STRIDE * 4
            b_off = stage_base + B_SMEM_OFF + ks * 512
            a0 = k.load_shared(a_ld_base, 4, 32, base=a_off,       align=16)
            a1 = k.load_shared(a_ld_base, 4, 32, base=a_off + 256, align=16)
            b0 = k.load_shared(b_ld_base, 4, 32, base=b_off,       align=16)
            b1 = k.load_shared(b_ld_base, 4, 32, base=b_off + 256, align=16)
            av = [k.channel(a0, r) for r in range(4)] + [k.channel(a1, r) for r in range(4)]
            bv = [k.channel(b0, c) for c in range(4)] + [k.channel(b1, c) for c in range(4)]
            for i in range(8):
                ai = av[i]
                for j in range(8):
                    k.var_store(acc[i][j], k.ffma(ai, bv[j], k.var_load(acc[i][j])))

    # Software-pipelined 2-stage double-buffered K-loop (K % 32 == 0, K >= 32)
    store_smem(load_gmem(k.imm_u32(0)), 0)
    k.barrier()

    kv = k.var("uint", "k_idx")
    k.var_store(kv, k.imm_u32(BK))
    k_limit = k.isub(K_u32, k.imm_u32(BK))
    with k.loop():
        kk = k.var_load(kv)
        with k.if_(k.uge(kk, k_limit)):
            k.break_()
        v1 = load_gmem(kk)
        compute_stage(0)
        store_smem(v1, STAGE_BYTES)
        k.barrier()
        v0 = load_gmem(k.iadd(kk, k.imm_u32(BK)))
        compute_stage(STAGE_BYTES)
        store_smem(v0, 0)
        k.barrier()
        k.var_store(kv, k.iadd(kk, k.imm_u32(BK * 2)))

    vl = load_gmem(k_limit)
    compute_stage(0)
    store_smem(vl, STAGE_BYTES)
    k.barrier()
    compute_stage(STAGE_BYTES)

    # Vectorized 128-bit float4 global stores (16 STG.128 per thread!)
    col0_bytes = k.u2u64(k.ishl(k.iadd(col_base, k.ishl(tx, k.imm_u32(2))), k.imm_u32(2)))
    col1_bytes = k.iadd(col0_bytes, k.imm_u64(256))  # +64 floats = +256 bytes
    for sub_m in range(2):
        m_off = k.iadd(row_base, k.iadd(k.ishl(ty, k.imm_u32(2)), k.imm_u32(sub_m * 64)))
        for r in range(4):
            row_bytes = k.imul(k.u2u64(k.iadd(m_off, k.imm_u32(r))), N_bytes)
            ri = sub_m * 4 + r
            v0 = k.vec([k.var_load(acc[ri][j]) for j in range(4)])
            v1 = k.vec([k.var_load(acc[ri][4 + j]) for j in range(4)])
            k.store_global(k.iadd(C_ptr, k.iadd(row_bytes, col0_bytes)), v0, align=16)
            k.store_global(k.iadd(C_ptr, k.iadd(row_bytes, col1_bytes)), v1, align=16)

    ck = k.compile(dump_asm=dump_asm)
    if reuse:
        apply_sass_opts(ck, reuse=True)
    return ck


# =============================================================================
# 6. Peak GDDR7 Bandwidth Kernels: .ef Evict-First 4x-Unrolled LDG.128 / STG.128
#    - build_vecadd_ef_u4(): 16 floats/thread (64 B/thread) with .ef streaming hints
#    - build_memcpy_d2d_ef_u4(): 64 bytes/thread pure GDDR7 D2D copy (~600+ GB/s vs 47 GB/s CE5!)
# =============================================================================
def build_vecadd_ef_u4(unroll: int = 1, dump_asm: bool = False) -> CompiledKernel:
    """Warp-coalesced float4 vector_add with Blackwell .ef (evict-first) streaming cache hints."""
    assert unroll in (1, 2, 4)
    sh = {1: 8, 2: 9, 4: 10}[unroll]
    k = NIRKernel(f"vecadd_ef_u{unroll}", local_size=(256, 1, 1))
    a_ptr = k.load_arg_u64(0x00)
    b_ptr = k.load_arg_u64(0x08)
    c_ptr = k.load_arg_u64(0x10)
    n_f4  = k.load_arg_u32(0x18)  # number of float4 elements

    wg_x = k.channel(k.workgroup_id(), 0)
    tid  = k.channel(k.local_invocation_id(), 0)
    base_idx = k.iadd(k.ishl(wg_x, k.imm_u32(sh)), tid)
    with k.if_(k.ult(base_idx, n_f4)):
        base_off = k.u2u64(k.ishl(base_idx, k.imm_u32(4)))
        ap = k.iadd(a_ptr, base_off)
        bp = k.iadd(b_ptr, base_off)
        cp = k.iadd(c_ptr, base_off)
        va = [k.load_global(k.iadd(ap, k.imm_u64(i * 4096)), 4, 32, align=16, access=ACCESS_NON_TEMPORAL) for i in range(unroll)]
        vb = [k.load_global(k.iadd(bp, k.imm_u64(i * 4096)), 4, 32, align=16, access=ACCESS_NON_TEMPORAL) for i in range(unroll)]
        for i in range(unroll):
            vc = k.vec([k.fadd(k.channel(va[i], j), k.channel(vb[i], j)) for j in range(4)])
            k.store_global(k.iadd(cp, k.imm_u64(i * 4096)), vc, align=16, access=ACCESS_NON_TEMPORAL)
    return k.compile(dump_asm=dump_asm)


def build_memcpy_d2d_ef_u4(unroll: int = 1, dump_asm: bool = False) -> CompiledKernel:
    """Warp-coalesced high-bandwidth GDDR7 D2D copy kernel (.ef streaming -> ~600 GB/s vs CE5)."""
    assert unroll in (1, 2, 4)
    sh = {1: 8, 2: 9, 4: 10}[unroll]
    k = NIRKernel(f"memcpy_d2d_ef_u{unroll}", local_size=(256, 1, 1))
    dst_ptr = k.load_arg_u64(0x00)
    src_ptr = k.load_arg_u64(0x08)
    n_f4    = k.load_arg_u32(0x10)  # number of 16-byte chunks

    wg_x = k.channel(k.workgroup_id(), 0)
    tid  = k.channel(k.local_invocation_id(), 0)
    base_idx = k.iadd(k.ishl(wg_x, k.imm_u32(sh)), tid)
    with k.if_(k.ult(base_idx, n_f4)):
        base_off = k.u2u64(k.ishl(base_idx, k.imm_u32(4)))
        sp = k.iadd(src_ptr, base_off)
        dp = k.iadd(dst_ptr, base_off)
        vs = [k.load_global(k.iadd(sp, k.imm_u64(i * 4096)), 4, 32, align=16, access=ACCESS_NON_TEMPORAL) for i in range(unroll)]
        for i in range(unroll):
            k.store_global(k.iadd(dp, k.imm_u64(i * 4096)), vs[i], align=16, access=ACCESS_NON_TEMPORAL)
    return k.compile(dump_asm=dump_asm)


# =============================================================================
# 7. Native Blackwell sm_120 LDSM.16.M88.4 Tensor Core Engines (sass_opt.py)
#    Replaces 4x LDS.32 with 1x bank-conflict-free warp-level LDSM.16.M88.4:
#      - 4x4 engine (256T, 128x128x64B dbuf): 24 LDS.32 -> 6 LDSM.16.M88.4 / k_sub
#        Supports: INT8 (IMMA), FP8->FP32 (QMMA), FP16->FP32 (HMMA),
#                  Native BF16->FP32 (HMMA.BF16), Native TF32->FP32 (HMMA.TF32)
#      - 4x8 engine (128T, 128x128x64B sbuf/dbuf + Split-K): 32 LDS.32 -> 8 LDSM.16.M88.4 / k_sub
#        Supports: FP16->FP16 (HMMA.F16), Native FP8->FP16 (QMMA.F16.E4M3 / E5M2)
# =============================================================================
def build_tc_ldsm_4x4_dbuf(
    mode: str = "i8",
    double_buf: bool = True,
    use_ldgsts: bool = False,
    reuse: bool = True,
    dump_asm: bool = False,
    _reg_align_pad: int | None = None,
) -> CompiledKernel:
    """
    Unified 128x128x(64 B/row) 4x4 Tensor Core GEMM using native sm_120 LDSM.16.M88.4.
      mode:
        'i8'           : C[M,N](i32) = A[M,K](i8)   @ B[N,K]^T(i8)   via IMMA.16832.S8.S8   (BK=64)
        'fp8_f32'      : C[M,N](f32) = A[M,K](e4m3) @ B[N,K]^T(e4m3) via QMMA.16832.F32     (BK=64)
        'fp8_e5m2_f32' : C[M,N](f32) = A[M,K](e5m2) @ B[N,K]^T(e5m2) via QMMA.16832.F32     (BK=64)
        'f16_f32'      : C[M,N](f32) = A[M,K](f16)  @ B[N,K]^T(f16)  via HMMA.16816.F32     (BK=32)
        'bf16_f32'     : C[M,N](f32) = A[M,K](bf16) @ B[N,K]^T(bf16) via HMMA.16816.F32.BF16(BK=32)
        'tf32_f32'     : C[M,N](f32) = A[M,K](f32)  @ B[N,K]^T(f32)  via HMMA.1688.F32.TF32 (BK=16)
        'mxfp4_f32'    : C[M,N](f32) = A[M,K](e2m1) @ B[N,K]^T(e2m1) via OMMA.SF.16864.E8        (BK=128)
                         (cbuf0 +0x24 = sfA_u32 E8M0 packed, +0x28 = sfB_u32 E8M0 packed; 0x7F7F7F7F=1.0)
        'nvfp4_f32'    : C[M,N](f32) = A[M,K](e2m1) @ B[N,K]^T(e2m1) via OMMA.SF.16864.UE4M3.4X  (BK=128)
                         (cbuf0 +0x24 = sfA_u32 UE4M3x4 packed, +0x28 = sfB_u32 UE4M3x4 packed; 0x38383838=1.0)
    """
    cfg = {
        "i8":           (64,  0, "uvec4", "imma"),
        "fp8_f32":      (64,  0, "vec4",  "hmma_f32"),
        "fp8_e5m2_f32": (64,  0, "vec4",  "hmma_f32"),
        "f16_f32":      (32,  1, "vec4",  "hmma_f32"),
        "bf16_f32":     (32,  1, "vec4",  "hmma_f32"),
        "tf32_f32":     (16,  2, "vec4",  "hmma_f32"),
        "mxfp4_f32":    (128, -1, "vec4", "hmma_f32"),
        "nvfp4_f32":    (128, -1, "vec4", "hmma_f32"),
    }
    if mode not in cfg:
        raise ValueError(f"Unknown mode '{mode}', expected one of {list(cfg)}")
    BK, elem_shift, acc_vtype, nir_mma = cfg[mode]
    is_fp4 = mode in ("mxfp4_f32", "nvfp4_f32")

    if _reg_align_pad is None:
        best = None
        tag = "imma" if nir_mma == "imma" else "hmma"
        for pad in (0, 4, 2, 6, 1, 3, 5, 7):
            ck = build_tc_ldsm_4x4_dbuf(mode=mode, double_buf=double_buf, use_ldgsts=use_ldgsts, reuse=reuse,
                                        dump_asm=True, _reg_align_pad=pad)
            lines = ck.asm.splitlines()
            r0_m = sum(1 for l in lines if tag in l and l.strip().startswith("r0..4"))
            movs = sum(1 for l in lines if " = mov r" in l and "rZ" not in l)
            if best is None or (r0_m, movs, ck.num_gprs) < (best[0], best[1], best[2]):
                best = (r0_m, movs, ck.num_gprs, ck)
            if r0_m == 0 and movs == 0:
                break
        ck = best[3]
        if not dump_asm:
            ck.asm = ""
        return ck

    BM, BN = 128, 128
    ROW_BYTES = 64  # Always 64 bytes/row across all 7 modes!
    B_SMEM_OFF = BM * ROW_BYTES          # 8192 B
    STAGE_BYTES = B_SMEM_OFF * 2         # 16384 B
    SF_OFF_A = STAGE_BYTES * (2 if double_buf else 1)
    SF_OFF_B = SF_OFF_A + 16
    SMEM_BYTES = SF_OFF_A + (64 if is_fp4 else 0)

    k = NIRKernel(f"tc_ldsm_4x4_{mode}_{'ldgsts' if use_ldgsts else ('dbuf' if double_buf else 'sbuf')}",
                  local_size=(256, 1, 1), smem_bytes=SMEM_BYTES)

    A_ptr = k.load_arg_u64(0x00)
    B_ptr = k.load_arg_u64(0x08)
    C_ptr = k.load_arg_u64(0x10)
    M_u32 = k.load_arg_u32(0x18)
    N_u32 = k.load_arg_u32(0x1c)
    K_u32 = k.load_arg_u32(0x20)
    if is_fp4:
        sf_a_arg = k.load_arg_u32(0x24)
        sf_b_arg = k.load_arg_u32(0x28)

    bx, by = _l2_swizzle_2d(k, k.ushr(M_u32, k.imm_u32(7)), k.ushr(N_u32, k.imm_u32(7)))

    tid = k.channel(k.local_invocation_id(), 0)
    warp_id = k.ushr(tid, k.imm_u32(5))
    lane = k.iand(tid, k.imm_u32(31))
    group = k.ushr(lane, k.imm_u32(2))
    tid4 = k.iand(lane, k.imm_u32(3))
    warp_m = k.ushr(warp_id, k.imm_u32(2))
    warp_n = k.iand(warp_id, k.imm_u32(3))

    row_base = k.ishl(by, k.imm_u32(7))
    col_base = k.ishl(bx, k.imm_u32(7))

    # Cooperative LDG.128 -> XOR-swizzled STS.128 (64 bytes/row)
    ld_row0 = k.ushr(tid, k.imm_u32(2))
    ld_row1 = k.iadd(ld_row0, k.imm_u32(64))
    ld_col4 = k.iand(tid, k.imm_u32(3))
    ld_k_bytes = k.u2u64(k.ishl(ld_col4, k.imm_u32(4)))

    def swiz_off(row_u32, col16_u32):
        sw = k.ixor(col16_u32, k.iand(k.ushr(row_u32, k.imm_u32(1)), k.imm_u32(3)))
        return k.iadd(k.ishl(row_u32, k.imm_u32(6)), k.ishl(sw, k.imm_u32(4)))

    st_off0 = swiz_off(ld_row0, ld_col4)
    st_off1 = swiz_off(ld_row1, ld_col4)

    if elem_shift < 0:
        K_bytes = k.u2u64(k.ushr(K_u32, k.imm_u32(-elem_shift)))
    elif elem_shift == 0:
        K_bytes = k.u2u64(K_u32)
    else:
        K_bytes = k.u2u64(k.ishl(K_u32, k.imm_u32(elem_shift)))
    a_gptr0 = k.iadd(A_ptr, k.iadd(k.imul(k.u2u64(k.iadd(row_base, ld_row0)), K_bytes), ld_k_bytes))
    a_gptr1 = k.iadd(A_ptr, k.iadd(k.imul(k.u2u64(k.iadd(row_base, ld_row1)), K_bytes), ld_k_bytes))
    b_gptr0 = k.iadd(B_ptr, k.iadd(k.imul(k.u2u64(k.iadd(col_base, ld_row0)), K_bytes), ld_k_bytes))
    b_gptr1 = k.iadd(B_ptr, k.iadd(k.imul(k.u2u64(k.iadd(col_base, ld_row1)), K_bytes), ld_k_bytes))

    # Bank-conflict-free LDSM.16.M88.4 warp lane addresses (ONLY 4 GPRs total: 2 for A, 2 for B!)
    wm_base = k.ishl(warp_m, k.imm_u32(6))
    wn_base = k.ishl(warp_n, k.imm_u32(5))

    # A: lanes 0..7=r0..7 c0, 8..15=r8..15 c0, 16..23=r0..7 c1, 24..31=r8..15 c1
    a_ldsm_row = k.iadd(wm_base, k.iand(lane, k.imm_u32(15)))
    a_ldsm_c0  = k.ushr(lane, k.imm_u32(4))
    a_ldsm_base = [
        swiz_off(a_ldsm_row, a_ldsm_c0),
        swiz_off(a_ldsm_row, k.ior(a_ldsm_c0, k.imm_u32(2))),
    ]
    # B-pair (loads B[ni] & B[ni+1] in 1 LDSM.16.M88.4!):
    #   lanes 0..7=r0..7 c0, 8..15=r0..7 c1, 16..23=r8..15 c0, 24..31=r8..15 c1
    b_ldsm_row = k.iadd(wn_base, k.iadd(k.ushr(k.iand(lane, k.imm_u32(16)), k.imm_u32(1)),
                                        k.iand(lane, k.imm_u32(7))))
    b_ldsm_c0  = k.iand(k.ushr(lane, k.imm_u32(3)), k.imm_u32(1))
    b_ldsm_base = [
        swiz_off(b_ldsm_row, b_ldsm_c0),
        swiz_off(b_ldsm_row, k.ior(b_ldsm_c0, k.imm_u32(2))),
    ]

    # Hoistable epilogue addresses for 4-aligned accumulator tuning
    N_bytes = k.u2u64(k.ishl(N_u32, k.imm_u32(2)))
    c_row0_base = k.iadd(row_base, k.iadd(wm_base, group))
    c_col_base = k.iadd(col_base, k.iadd(wn_base, k.ishl(tid4, k.imm_u32(1))))
    stride16_bytes = k.ishl(N_bytes, k.imm_u32(4))
    stride8_bytes = k.ishl(N_bytes, k.imm_u32(3))
    hoist_c_col = k.ishl(c_col_base, k.imm_u32(2)) if (_reg_align_pad & 1) else None
    hoist_c_r0 = k.imul(k.u2u64(c_row0_base), N_bytes) if (_reg_align_pad & 2) else None
    hoist_c_r8 = k.iadd(hoist_c_r0 if hoist_c_r0 is not None else k.imul(k.u2u64(c_row0_base), N_bytes),
                        stride8_bytes) if (_reg_align_pad & 4) else None

    z_scalar = k.imm_u32(0) if acc_vtype == "uvec4" else k.imm_f32(0.0)
    zero_acc = k.vec([z_scalar] * 4)
    acc = [[k.var(acc_vtype, f"c_{mi}_{ni}") for ni in range(4)] for mi in range(4)]
    for mi in range(4):
        for ni in range(4):
            k.var_store(acc[mi][ni], zero_acc)

    if is_fp4:
        # Store uniform scale factors (E8M0 or UE4M3x4) into SMEM once in prologue
        with k.if_(k.ieq(tid, k.imm_u32(0))):
            k.store_shared(k.imm_u32(0), sf_a_arg, base=SF_OFF_A, align=4)
            k.store_shared(k.imm_u32(0), sf_b_arg, base=SF_OFF_B, align=4)
        k.barrier()

    def load_gmem_tile(k_u32):
        if elem_shift < 0:
            kbo = k.u2u64(k.ushr(k_u32, k.imm_u32(-elem_shift)))
        elif elem_shift == 0:
            kbo = k.u2u64(k_u32)
        else:
            kbo = k.u2u64(k.ishl(k_u32, k.imm_u32(elem_shift)))
        return (
            k.load_global(k.iadd(a_gptr0, kbo), 4, 32, align=16),
            k.load_global(k.iadd(a_gptr1, kbo), 4, 32, align=16),
            k.load_global(k.iadd(b_gptr0, kbo), 4, 32, align=16),
            k.load_global(k.iadd(b_gptr1, kbo), 4, 32, align=16),
        )

    def async_copy_tile(k_u32, stage_base: int, sb: int = 5):
        if elem_shift < 0:
            kbo = k.u2u64(k.ushr(k_u32, k.imm_u32(-elem_shift)))
        elif elem_shift == 0:
            kbo = k.u2u64(k_u32)
        else:
            kbo = k.u2u64(k.ishl(k_u32, k.imm_u32(elem_shift)))
        k.store_shared(st_off0, k.iadd(a_gptr0, kbo), base=LDGSTS_TAG_128 + stage_base, align=8)
        k.store_shared(st_off1, k.iadd(a_gptr1, kbo), base=LDGSTS_TAG_128 + stage_base, align=8)
        k.store_shared(st_off0, k.iadd(b_gptr0, kbo), base=LDGSTS_TAG_128 + stage_base + B_SMEM_OFF, align=8)
        k.store_shared(st_off1, k.iadd(b_gptr1, kbo), base=LDGSTS_TAG_128 + stage_base + B_SMEM_OFF, align=8)
        k.store_shared(k.imm_u32(0), k.imm_u32(0), base=LDGDEPBAR_TAG + (sb << 4), align=4)

    def wait_async_group(cnt: int = 0, sb: int = 5):
        k.store_shared(k.imm_u32(0), k.imm_u32(0), base=DEPBAR_LE_TAG + (sb << 12) + (cnt << 4), align=4)

    def store_smem_tile(vals, stage_base: int):
        va0, va1, vb0, vb1 = vals
        k.store_shared(st_off0, va0, base=stage_base, align=16)
        k.store_shared(st_off1, va1, base=stage_base, align=16)
        k.store_shared(st_off0, vb0, base=stage_base + B_SMEM_OFF, align=16)
        k.store_shared(st_off1, vb1, base=stage_base + B_SMEM_OFF, align=16)

    def compute_stage(stage_base: int):
        # 2 k-substeps per 64-byte row; ONLY 6 LDSM.16.M88.4 instructions per k-substep (4x fewer!)
        if is_fp4:
            # Broadcast-load scale factors into local stage GPRs (cannot be renamed across CFG edges)
            r_sfa = k.load_shared(k.imm_u32(0), 1, 32, base=SF_OFF_A, align=4)
            r_sfb = k.load_shared(k.imm_u32(0), 1, 32, base=SF_OFF_B, align=4)
        for ks in range(2):
            bp0 = k.load_shared(b_ldsm_base[ks], 4, 32, base=LDSM_TAG_M88_4 + stage_base + B_SMEM_OFF, align=16)
            bp1 = k.load_shared(b_ldsm_base[ks], 4, 32, base=LDSM_TAG_M88_4 + stage_base + B_SMEM_OFF + 1024, align=16)
            b_frags = [
                k.vec([k.channel(bp0, 0), k.channel(bp0, 1)]),
                k.vec([k.channel(bp0, 2), k.channel(bp0, 3)]),
                k.vec([k.channel(bp1, 0), k.channel(bp1, 1)]),
                k.vec([k.channel(bp1, 2), k.channel(bp1, 3)]),
            ]
            af_cur = k.load_shared(a_ldsm_base[ks], 4, 32, base=LDSM_TAG_M88_4 + stage_base, align=16)
            for mi in range(4):
                af_nxt = (k.load_shared(a_ldsm_base[ks], 4, 32,
                                        base=LDSM_TAG_M88_4 + stage_base + (mi + 1) * 1024, align=16)
                          if mi + 1 < 4 else None)
                for ni in range(4):
                    c = k.var_load(acc[mi][ni])
                    r = k.imma_m16n8k32_i8(af_cur, b_frags[ni], c) if nir_mma == "imma" else k.hmma_m16n8k16_f32(af_cur, b_frags[ni], c)
                    k.var_store(acc[mi][ni], r)
                af_cur = af_nxt
        if is_fp4:
            # Anchor r_sfa/r_sfb liveness strictly AFTER the 32nd OMMA.SF via acc[3][3] address dep!
            sink_off = k.ishl(k.ushr(k.channel(k.var_load(acc[3][3]), 0), k.imm_u32(31)), k.imm_u32(2))
            k.store_shared(sink_off, r_sfa, base=SF_OFF_A + 32, align=4)
            k.store_shared(sink_off, r_sfb, base=SF_OFF_A + 48, align=4)

    if use_ldgsts:
        # 2-stage register-bypassing SM Async Memory Pipe (LDGSTS.E.BYPASS.LTC128B.128 + LDGDEPBAR + DEPBAR.LE)
        async_copy_tile(k.imm_u32(0), 0)
        wait_async_group(0)
        k.barrier()
        kv = k.var("uint", "k_idx")
        k.var_store(kv, k.imm_u32(BK))
        k_limit = k.isub(K_u32, k.imm_u32(BK))
        with k.loop():
            kk = k.var_load(kv)
            with k.if_(k.uge(kk, k_limit)):
                k.break_()
            async_copy_tile(kk, STAGE_BYTES)
            compute_stage(0)
            wait_async_group(0)
            k.barrier()
            async_copy_tile(k.iadd(kk, k.imm_u32(BK)), 0)
            compute_stage(STAGE_BYTES)
            wait_async_group(0)
            k.barrier()
            k.var_store(kv, k.iadd(kk, k.imm_u32(BK * 2)))
        async_copy_tile(k_limit, STAGE_BYTES)
        compute_stage(0)
        wait_async_group(0)
        k.barrier()
        compute_stage(STAGE_BYTES)
    elif not double_buf:
        kv = k.var("uint", "k_idx")
        k.var_store(kv, k.imm_u32(0))
        with k.loop():
            kk = k.var_load(kv)
            with k.if_(k.uge(kk, K_u32)):
                k.break_()
            store_smem_tile(load_gmem_tile(kk), 0)
            k.barrier()
            compute_stage(0)
            k.barrier()
            k.var_store(kv, k.iadd(kk, k.imm_u32(BK)))
    else:
        store_smem_tile(load_gmem_tile(k.imm_u32(0)), 0)
        k.barrier()
        kv = k.var("uint", "k_idx")
        k.var_store(kv, k.imm_u32(BK))
        k_limit = k.isub(K_u32, k.imm_u32(BK))
        with k.loop():
            kk = k.var_load(kv)
            with k.if_(k.uge(kk, k_limit)):
                k.break_()
            v1 = load_gmem_tile(kk)
            compute_stage(0)
            store_smem_tile(v1, STAGE_BYTES)
            k.barrier()
            v0 = load_gmem_tile(k.iadd(kk, k.imm_u32(BK)))
            compute_stage(STAGE_BYTES)
            store_smem_tile(v0, 0)
            k.barrier()
            k.var_store(kv, k.iadd(kk, k.imm_u32(BK * 2)))
        vl = load_gmem_tile(k_limit)
        compute_stage(0)
        store_smem_tile(vl, STAGE_BYTES)
        k.barrier()
        compute_stage(STAGE_BYTES)

    k.barrier()
    c_col_bytes = hoist_c_col if hoist_c_col is not None else k.ishl(c_col_base, k.imm_u32(2))
    c_r0_off = hoist_c_r0 if hoist_c_r0 is not None else k.imul(k.u2u64(c_row0_base), N_bytes)
    c_r8_off = hoist_c_r8 if hoist_c_r8 is not None else k.iadd(c_r0_off, stride8_bytes)
    for mi in range(4):
        m_r0 = c_r0_off if mi == 0 else k.iadd(c_r0_off, k.imul(k.imm_u64(mi), stride16_bytes))
        m_r8 = c_r8_off if mi == 0 else k.iadd(c_r8_off, k.imul(k.imm_u64(mi), stride16_bytes))
        for ni in range(4):
            co = k.u2u64(k.iadd(c_col_bytes, k.imm_u32(ni * 32)))
            cv = k.var_load(acc[mi][ni])
            k.store_global(k.iadd(C_ptr, k.iadd(m_r0, co)), k.vec([k.channel(cv, 0), k.channel(cv, 1)]), align=8)
            k.store_global(k.iadd(C_ptr, k.iadd(m_r8, co)), k.vec([k.channel(cv, 2), k.channel(cv, 3)]), align=8)

    ck = k.compile(dump_asm=dump_asm)
    fp8_cfg = None
    if mode == "fp8_f32":
        fp8_cfg = ("f32", "e4m3", "e4m3")
    elif mode == "fp8_e5m2_f32":
        fp8_cfg = ("f32", "e5m2", "e5m2")
    fp4_cfg = None
    if mode == "mxfp4_f32":
        fp4_cfg = (SF_OFF_A, SF_OFF_B, False, False)
    elif mode == "nvfp4_f32":
        fp4_cfg = (SF_OFF_A, SF_OFF_B, True, True)
    st = apply_sass_opts(
        ck,
        ldsm=True,
        ldgsts=use_ldgsts,
        bf16=(mode == "bf16_f32"),
        tf32=(mode == "tf32_f32"),
        fp8=fp8_cfg,
        mxfp4=fp4_cfg,
        reuse=reuse,
    )
    assert st.ldsm_patched > 0, f"{ck.name}: LDSM patch count was 0!"
    return ck


def build_tc_ldsm_4x8(
    mode: str = "f16_f16",
    double_buf: bool = False,
    split_k: bool = False,
    use_ldgsts: bool = False,
    reuse: bool = True,
    dump_asm: bool = False,
    _reg_align_pad: int | None = None,
) -> CompiledKernel:
    """
    Ultra-high-throughput 4x8 (128T, 2x2 warps, <=128 GPRs -> 16 warps/SM) LDSM.16.M88.4 GEMM.
      - Only 8 LDSM.16.M88.4 per 32 MMA instructions (0.25 LDSM / MMA = 4x fewer SMEM ops!)
      mode:
        'f16_f16'      : C[M,N](f16) = A[M,K](f16)  @ B[N,K]^T(f16)  via HMMA.16816.F16     (BK=32)
        'fp8_f16'      : C[M,N](f16) = A[M,K](e4m3) @ B[N,K]^T(e4m3) via QMMA.16832.F16.E4M3(BK=64)
        'fp8_e5m2_f16' : C[M,N](f16) = A[M,K](e5m2) @ B[N,K]^T(e5m2) via QMMA.16832.F16.E5M2(BK=64)
    """
    cfg = {
        "f16_f16":      (32, 1, None),
        "fp8_f16":      (64, 0, ("f16", "e4m3", "e4m3")),
        "fp8_e5m2_f16": (64, 0, ("f16", "e5m2", "e5m2")),
    }
    if mode not in cfg:
        raise ValueError(f"Unknown 4x8 mode '{mode}', expected one of {list(cfg)}")
    BK, elem_shift, fp8_cfg = cfg[mode]

    if _reg_align_pad is None:
        best = None
        for pad in (0, 4, 2, 6, 1, 3, 5, 7):
            try:
                ck = build_tc_ldsm_4x8(mode=mode, double_buf=double_buf, split_k=split_k,
                                       use_ldgsts=use_ldgsts, reuse=reuse, dump_asm=True, _reg_align_pad=pad)
            except ValueError:
                continue
            lines = ck.asm.splitlines()
            r0_m = sum(1 for l in lines if "hmma" in l and l.strip().startswith("r0.."))
            movs = sum(1 for l in lines if " = mov r" in l and "rZ" not in l)
            if best is None or (movs, r0_m, ck.num_gprs) < (best[0], best[1], best[2]):
                best = (movs, r0_m, ck.num_gprs, ck)
            if movs == 0 and r0_m == 0:
                break
        if best is None:
            raise RuntimeError(f"build_tc_ldsm_4x8({mode}, use_ldgsts={use_ldgsts}): no aligned pad found")
        ck = best[3]
        if not dump_asm:
            ck.asm = ""
        return ck

    BM, BN = 128, 128
    HALF_BYTES = BM * 64        # 8192 B (64 B/row)
    STAGE_BYTES = HALF_BYTES * 2  # 16384 B
    SMEM_BYTES = STAGE_BYTES * (2 if double_buf else 1)

    tag = f"{mode}_{'ldgsts' if use_ldgsts else ('dbuf' if double_buf else 'sbuf')}{'_splitk' if split_k else ''}"
    k = NIRKernel(f"tc_ldsm_4x8_{tag}", local_size=(128, 1, 1), smem_bytes=SMEM_BYTES)

    A_ptr = k.load_arg_u64(0x00)
    B_ptr = k.load_arg_u64(0x08)
    C_ptr = k.load_arg_u64(0x10)
    M_u32 = k.load_arg_u32(0x18)
    N_u32 = k.load_arg_u32(0x1c)
    K_u32 = k.load_arg_u32(0x20)
    if split_k:
        k_per_split = k.load_arg_u32(0x24)
        bz = k.channel(k.workgroup_id(), 2)
        k_start = k.imul(bz, k_per_split)
        k_end_raw = k.iadd(k_start, k_per_split)
        k_end = k.bcsel(k.ult(k_end_raw, K_u32), k_end_raw, K_u32)
    else:
        k_start = k.imm_u32(0)
        k_end = K_u32

    bx, by = _l2_swizzle_2d(k, k.ushr(M_u32, k.imm_u32(7)), k.ushr(N_u32, k.imm_u32(7)))

    tid = k.channel(k.local_invocation_id(), 0)
    warp_id = k.ushr(tid, k.imm_u32(5))
    lane = k.iand(tid, k.imm_u32(31))
    group = k.ushr(lane, k.imm_u32(2))
    tid4 = k.iand(lane, k.imm_u32(3))
    warp_m = k.ushr(warp_id, k.imm_u32(1))
    warp_n = k.iand(warp_id, k.imm_u32(1))

    row_base = k.ishl(by, k.imm_u32(7))
    col_base = k.ishl(bx, k.imm_u32(7))

    def swiz_off(row_u32, col16_u32):
        sw = k.ixor(col16_u32, k.iand(k.ushr(row_u32, k.imm_u32(1)), k.imm_u32(3)))
        return k.iadd(k.ishl(row_u32, k.imm_u32(6)), k.ishl(sw, k.imm_u32(4)))

    ld_row0 = k.ushr(tid, k.imm_u32(2))
    ld_col4 = k.iand(tid, k.imm_u32(3))
    ld_k_bytes = k.u2u64(k.ishl(ld_col4, k.imm_u32(4)))
    st_off0 = swiz_off(ld_row0, ld_col4)

    if elem_shift < 0:
        K_bytes = k.u2u64(k.ushr(K_u32, k.imm_u32(-elem_shift)))
    elif elem_shift == 0:
        K_bytes = k.u2u64(K_u32)
    else:
        K_bytes = k.u2u64(k.ishl(K_u32, k.imm_u32(elem_shift)))
    K32_bytes = k.ishl(K_bytes, k.imm_u32(5))
    a_gptr0 = k.iadd(A_ptr, k.iadd(k.imul(k.u2u64(k.iadd(row_base, ld_row0)), K_bytes), ld_k_bytes))
    b_gptr0 = k.iadd(B_ptr, k.iadd(k.imul(k.u2u64(k.iadd(col_base, ld_row0)), K_bytes), ld_k_bytes))

    wm_base = k.ishl(warp_m, k.imm_u32(6))
    wn_base = k.ishl(warp_n, k.imm_u32(6))

    a_ldsm_row = k.iadd(wm_base, k.iand(lane, k.imm_u32(15)))
    a_ldsm_c0  = k.ushr(lane, k.imm_u32(4))
    a_ldsm_base = [
        swiz_off(a_ldsm_row, a_ldsm_c0),
        swiz_off(a_ldsm_row, k.ior(a_ldsm_c0, k.imm_u32(2))),
    ]
    b_ldsm_row = k.iadd(wn_base, k.iadd(k.ushr(k.iand(lane, k.imm_u32(16)), k.imm_u32(1)),
                                        k.iand(lane, k.imm_u32(7))))
    b_ldsm_c0  = k.iand(k.ushr(lane, k.imm_u32(3)), k.imm_u32(1))
    b_ldsm_base = [
        swiz_off(b_ldsm_row, b_ldsm_c0),
        swiz_off(b_ldsm_row, k.ior(b_ldsm_c0, k.imm_u32(2))),
    ]

    # Hoistable epilogue addresses for clean register alignment (zero post-MMA movs!)
    N_bytes = k.u2u64(k.ishl(N_u32, k.imm_u32(1)))
    r0b = k.iadd(row_base, k.iadd(wm_base, group))
    cb = k.iadd(col_base, k.iadd(wn_base, k.ishl(tid4, k.imm_u32(1))))
    hoist_cb = k.ishl(cb, k.imm_u32(1)) if (_reg_align_pad & 1) else None
    hoist_r0 = k.imul(k.u2u64(r0b), N_bytes) if (_reg_align_pad & 2) else None
    hoist_r8 = k.imul(k.u2u64(k.iadd(r0b, k.imm_u32(8))), N_bytes) if (_reg_align_pad & 4) else None

    z_f16 = k.vec([k.imm_u16(0)] * 4)
    acc = [[k.var("f16vec4", f"c_{mi}_{ni}") for ni in range(8)] for mi in range(4)]
    for mi in range(4):
        for ni in range(8):
            k.var_store(acc[mi][ni], z_f16)

    def load_gmem(k_u32):
        kbo = k.u2u64(k_u32 if elem_shift == 0 else k.ishl(k_u32, k.imm_u32(elem_shift)))
        ap = k.iadd(a_gptr0, kbo)
        bp = k.iadd(b_gptr0, kbo)
        va = [k.load_global(k.iadd(ap, k.imul(k.imm_u64(r), K32_bytes)), 4, 32, align=16) for r in range(4)]
        vb = [k.load_global(k.iadd(bp, k.imul(k.imm_u64(r), K32_bytes)), 4, 32, align=16) for r in range(4)]
        return va, vb

    def store_smem(va, vb, stage_base: int):
        for r in range(4):
            k.store_shared(st_off0, va[r], base=stage_base + r * 2048, align=16)
        for r in range(4):
            k.store_shared(st_off0, vb[r], base=stage_base + HALF_BYTES + r * 2048, align=16)

    def async_copy_tile(k_u32, stage_base: int, sb: int = 5):
        kbo = k.u2u64(k_u32 if elem_shift == 0 else k.ishl(k_u32, k.imm_u32(elem_shift)))
        ap = k.iadd(a_gptr0, kbo)
        bp = k.iadd(b_gptr0, kbo)
        for r in range(4):
            ar = ap if r == 0 else k.iadd(ap, k.imul(k.imm_u64(r), K32_bytes))
            k.store_shared(st_off0, ar, base=LDGSTS_TAG_128 + stage_base + r * 2048, align=8)
        for r in range(4):
            br = bp if r == 0 else k.iadd(bp, k.imul(k.imm_u64(r), K32_bytes))
            k.store_shared(st_off0, br, base=LDGSTS_TAG_128 + stage_base + HALF_BYTES + r * 2048, align=8)
        k.store_shared(k.imm_u32(0), k.imm_u32(0), base=LDGDEPBAR_TAG + (sb << 4), align=4)

    def wait_async_group(cnt: int = 0, sb: int = 5):
        k.store_shared(k.imm_u32(0), k.imm_u32(0), base=DEPBAR_LE_TAG + (sb << 12) + (cnt << 4), align=4)

    def compute_stage(stage_base: int):
        # 2 k-substeps; 4 A-LDSMs + 4 B-pair-LDSMs = ONLY 8 LDSM.16.M88.4 for 32 MMAs!
        # Keep only 1 B-pair quad live at a time so NAK allocates zero register-shuffle MOVs!
        for ks in range(2):
            af = [k.load_shared(a_ldsm_base[ks], 4, 32,
                                base=LDSM_TAG_M88_4 + stage_base + mi * 1024, align=16)
                  for mi in range(4)]
            for p in range(4):
                bp = k.load_shared(b_ldsm_base[ks], 4, 32,
                                   base=LDSM_TAG_M88_4 + stage_base + HALF_BYTES + p * 1024, align=16)
                bf0 = k.vec([k.channel(bp, 0), k.channel(bp, 1)])
                bf1 = k.vec([k.channel(bp, 2), k.channel(bp, 3)])
                ni0, ni1 = p * 2, p * 2 + 1
                for mi in range(4):
                    k.var_store(acc[mi][ni0], k.hmma_m16n8k16_f16(af[mi], bf0, k.var_load(acc[mi][ni0])))
                for mi in range(4):
                    k.var_store(acc[mi][ni1], k.hmma_m16n8k16_f16(af[mi], bf1, k.var_load(acc[mi][ni1])))

    if use_ldgsts and double_buf and not split_k:
        async_copy_tile(k.imm_u32(0), 0)
        wait_async_group(0)
        k.barrier()
        kv = k.var("uint", "k_idx")
        k.var_store(kv, k.imm_u32(BK))
        k_lim = k.isub(K_u32, k.imm_u32(BK))
        with k.loop():
            kk = k.var_load(kv)
            with k.if_(k.uge(kk, k_lim)):
                k.break_()
            async_copy_tile(kk, STAGE_BYTES)
            compute_stage(0)
            wait_async_group(0)
            k.barrier()
            async_copy_tile(k.iadd(kk, k.imm_u32(BK)), 0)
            compute_stage(STAGE_BYTES)
            wait_async_group(0)
            k.barrier()
            k.var_store(kv, k.iadd(kk, k.imm_u32(BK * 2)))
        async_copy_tile(k_lim, STAGE_BYTES)
        compute_stage(0)
        wait_async_group(0)
        k.barrier()
        compute_stage(STAGE_BYTES)
    elif double_buf and not split_k:
        va0, vb0 = load_gmem(k.imm_u32(0))
        store_smem(va0, vb0, 0)
        k.barrier()
        kv = k.var("uint", "k_idx")
        k.var_store(kv, k.imm_u32(BK))
        k_lim = k.isub(K_u32, k.imm_u32(BK))
        with k.loop():
            kk = k.var_load(kv)
            with k.if_(k.uge(kk, k_lim)):
                k.break_()
            va1, vb1 = load_gmem(kk)
            compute_stage(0)
            store_smem(va1, vb1, STAGE_BYTES)
            k.barrier()
            va0, vb0 = load_gmem(k.iadd(kk, k.imm_u32(BK)))
            compute_stage(STAGE_BYTES)
            store_smem(va0, vb0, 0)
            k.barrier()
            k.var_store(kv, k.iadd(kk, k.imm_u32(BK * 2)))
        val, vbl = load_gmem(k_lim)
        compute_stage(0)
        store_smem(val, vbl, STAGE_BYTES)
        k.barrier()
        compute_stage(STAGE_BYTES)
    else:
        kv = k.var("uint", "k_idx")
        k.var_store(kv, k_start)
        with k.loop():
            kk = k.var_load(kv)
            with k.if_(k.uge(kk, k_end)):
                k.break_()
            if use_ldgsts:
                async_copy_tile(kk, 0)
                wait_async_group(0)
            else:
                va, vb = load_gmem(kk)
                store_smem(va, vb, 0)
            k.barrier()
            compute_stage(0)
            k.barrier()
            k.var_store(kv, k.iadd(kk, k.imm_u32(BK)))

    k.barrier()
    if split_k:
        slice_bytes = k.imul(k.u2u64(M_u32), N_bytes)
        C_out = k.iadd(C_ptr, k.imul(k.u2u64(bz), slice_bytes))
    else:
        C_out = C_ptr

    cb_bytes = hoist_cb if hoist_cb is not None else k.ishl(cb, k.imm_u32(1))
    r0_base = hoist_r0 if hoist_r0 is not None else k.imul(k.u2u64(r0b), N_bytes)
    r8_base = hoist_r8 if hoist_r8 is not None else k.imul(k.u2u64(k.iadd(r0b, k.imm_u32(8))), N_bytes)
    s16 = k.ishl(N_bytes, k.imm_u32(4))
    for mi in range(4):
        r0o = r0_base if mi == 0 else k.iadd(r0_base, k.imul(k.imm_u64(mi), s16))
        r8o = r8_base if mi == 0 else k.iadd(r8_base, k.imul(k.imm_u64(mi), s16))
        for ni in range(8):
            co = k.u2u64(k.iadd(cb_bytes, k.imm_u32(ni * 16)))
            cv = k.var_load(acc[mi][ni])
            k.store_global(k.iadd(C_out, k.iadd(r0o, co)), k.vec([k.channel(cv, 0), k.channel(cv, 1)]), align=4)
            k.store_global(k.iadd(C_out, k.iadd(r8o, co)), k.vec([k.channel(cv, 2), k.channel(cv, 3)]), align=4)

    ck = k.compile(dump_asm=dump_asm)
    st = apply_sass_opts(ck, ldsm=True, ldgsts=use_ldgsts, fp8=fp8_cfg, reuse=reuse)
    assert st.ldsm_patched > 0, f"{ck.name}: LDSM patch count was 0!"
    return ck


# =============================================================================
# 8. Blackwell sm_120 4th-Gen RT Core (TTU) Hardware Ray Query Kernels
# =============================================================================

def _make_ttu_config_slots(
    k: NIRKernel,
    *,
    terminate_on_first_hit: bool = False,
    cull_mask: int = 0xFF,
):
    """Build verified sm_120 TTU hardware traversal config quads (slot00, slot08)."""
    z = k.imm_u32(0)
    term_bit = 0x20 if terminate_on_first_hit else 0x00
    mask_w = (cull_mask & 0xFF) << 16
    slot00 = k.vec([k.imm_u32(0xFF030207), k.imm_u32(0x50455400 | term_bit), k.imm_u32(mask_w), z])
    slot08 = k.vec([k.imm_u32(0xFF030407), k.imm_u32(0x50450400 | term_bit), k.imm_u32(mask_w), z])
    return slot00, slot08


def build_rt_ray_query_kernel(
    threads_per_block: int = 64,
    *,
    opaque: bool = True,
    skip_aabbs: bool = True,
    terminate_on_first_hit: bool = False,
    dump_asm: bool = False,
) -> CompiledKernel:
    """Batched sm_120 4th-Gen RT Core (TTU) closest-hit / any-hit ray query kernel.

    Constant buffer args:
      0x00 (u64): tlas_root_ptr (tlas.ttu_root_ptr(tlas_va) with bit 60 set)
      0x08 (u64): rays_va       (float32[N, 8]: [ox, oy, oz, tmin, dx, dy, dz, tmax])
      0x10 (u64): out_va        (uint32[N, 8]: [u_f32, v_f32, tri_ref, flagged_t_f32,
                                                0, 0, sbt_idx, inst_id_plus_1])
      0x18 (u32): num_rays
    """
    # 224 B scratch SMEM per thread when capturing all 6 TTU output quads
    smem_bytes = threads_per_block * 224
    k = NIRKernel(
        f"rt_ray_query_{'any' if terminate_on_first_hit else 'closest'}_tpb{threads_per_block}",
        local_size=(threads_per_block, 1, 1),
        smem_bytes=smem_bytes,
    )

    tlas_ptr = k.load_arg_u64(0x00)
    rays_ptr = k.load_arg_u64(0x08)
    out_ptr = k.load_arg_u64(0x10)
    num_rays = k.load_arg_u32(0x18)

    wg_x = k.channel(k.workgroup_id(), 0)
    tid = k.channel(k.local_invocation_id(), 0)
    gid = k.iadd(k.imul(wg_x, k.imm_u32(threads_per_block)), tid)

    # Clamp out-of-bounds lanes to ray 0 so all active lanes execute TTU cleanly,
    # then guard only the final global store with `gid < num_rays`.
    in_bounds = k.ult(gid, num_rays)
    safe_gid = k.bcsel(in_bounds, gid, k.imm_u32(0))
    ray_off = k.imul(k.u2u64(safe_gid), k.imm_u64(32))

    r0 = k.load_global(k.iadd(rays_ptr, ray_off), 4, 32, align=16)
    r1 = k.load_global(k.iadd(rays_ptr, k.iadd(ray_off, k.imm_u64(16))), 4, 32, align=16)

    ox, oy, oz, tmin = (k.channel(r0, i) for i in range(4))
    dx, dy, dz, tmax = (k.channel(r1, i) for i in range(4))

    z = k.imm_u32(0)
    z4 = k.vec([z, z, z, z])
    root_lo = k.u2u32(tlas_ptr)
    root_hi = k.u2u32(k.ushr(tlas_ptr, k.imm_u32(32)))

    slot00, slot08 = _make_ttu_config_slots(k, terminate_on_first_hit=terminate_on_first_hit)
    slot04 = k.vec([ox, oy, oz, tmin])
    slot05 = k.vec([dx, dy, dz, tmax])
    cont10 = k.vec([root_lo, root_hi, z, z])

    res = emit_ttu_nir_bundle(
        k,
        slot00,
        slot04,
        slot05,
        slot08,
        cont10,
        z4,
        z4,
        tid_u32=tid,
        scratch_smem_base=0,
        resume=False,
        outputs=None,
    )

    with k.if_(in_bounds):
        out_off = k.imul(k.u2u64(gid), k.imm_u64(32))
        k.store_global(k.iadd(out_ptr, out_off), res["30"], align=16)
        k.store_global(k.iadd(out_ptr, k.iadd(out_off, k.imm_u64(16))), res["32"], align=16)

    ck = k.compile(dump_asm=dump_asm)
    st = apply_sass_opts(ck, ttu=True)
    assert st.ttu_bundles == 1, f"{ck.name}: expected 1 TTU bundle, got {st.ttu_bundles}"
    return ck


def build_rt_gears_kernel(
    shadow_rays: bool = True,
    threads_per_block: int = 64,
    dump_asm: bool = False,
) -> CompiledKernel:
    """2D primary (+ optional hardware shadow) sm_120 4th-Gen RT Core ray-tracing kernel.

    Uses hardware TTULD[.CLOSE] RZ, RZ sink outputs (39 GPRs, 128 B/thread scratch SMEM)
    so both primary and shadow TTU bundles execute at ~7+ GRays/s on RTX 5070.

    Constant buffer args:
      0x00 (u64): tlas_root_ptr (tlas.ttu_root_ptr(tlas_va) with bit 60 set)
      0x08 (u64): out_rgba_va   (uint32[height, width] ABGR8888)
      0x10 (u32): width
      0x14 (u32): height
      0x18 (f32): cam_x  (default perspective camera origin X)
      0x1C (f32): cam_y
      0x20 (f32): cam_z
      0x24 (f32): fov_scale (ray XY half-extent at z=-1, e.g. 0.5)
    """
    smem_per_thread = 128
    k = NIRKernel(
        f"rt_gears_{'prim_shad' if shadow_rays else 'prim'}_tpb{threads_per_block}",
        local_size=(threads_per_block, 1, 1),
        smem_bytes=threads_per_block * smem_per_thread,
    )

    tlas_ptr = k.load_arg_u64(0x00)
    out_ptr = k.load_arg_u64(0x08)
    width = k.load_arg_u32(0x10)
    height = k.load_arg_u32(0x14)
    cam_x = k.load_arg_u32(0x18)
    cam_y = k.load_arg_u32(0x1C)
    cam_z = k.load_arg_u32(0x20)
    fov_s = k.load_arg_u32(0x24)

    wg_x = k.channel(k.workgroup_id(), 0)
    tid = k.channel(k.local_invocation_id(), 0)
    gid = k.iadd(k.imul(wg_x, k.imm_u32(threads_per_block)), tid)
    total_px = k.imul(width, height)
    in_bounds = k.ult(gid, total_px)
    safe_gid = k.bcsel(in_bounds, gid, k.imm_u32(0))

    px = k.umod(safe_gid, width)
    py = k.udiv(safe_gid, width)

    fx = k.fadd(k.u2f32(px), k.imm_f32(0.5))
    fy = k.fadd(k.u2f32(py), k.imm_f32(0.5))
    inv_w = k.fdiv(k.imm_f32(1.0), k.u2f32(width))
    inv_h = k.fdiv(k.imm_f32(1.0), k.u2f32(height))
    ndc_x = k.fsub(k.fmul(k.fmul(fx, inv_w), k.imm_f32(2.0)), k.imm_f32(1.0))
    ndc_y = k.fsub(k.imm_f32(1.0), k.fmul(k.fmul(fy, inv_h), k.imm_f32(2.0)))

    dx = k.fmul(ndc_x, fov_s)
    dy = k.fmul(ndc_y, fov_s)
    dz = k.imm_f32(-1.0)
    inv_len = k.fdiv(k.imm_f32(1.0), k.fsqrt(k.fadd(k.fadd(k.fmul(dx, dx), k.fmul(dy, dy)), k.fmul(dz, dz))))
    dx = k.fmul(dx, inv_len)
    dy = k.fmul(dy, inv_len)
    dz = k.fmul(dz, inv_len)

    z = k.imm_u32(0)
    z4 = k.vec([z, z, z, z])
    root_lo = k.u2u32(tlas_ptr)
    root_hi = k.u2u32(k.ushr(tlas_ptr, k.imm_u32(32)))
    cont10 = k.vec([root_lo, root_hi, z, z])

    prim_s00, prim_s08 = _make_ttu_config_slots(k, terminate_on_first_hit=False)
    res0 = emit_ttu_nir_bundle(
        k,
        prim_s00,
        k.vec([cam_x, cam_y, cam_z, k.imm_f32(1e-3)]),
        k.vec([dx, dy, dz, k.imm_f32(1e4)]),
        prim_s08,
        cont10,
        z4,
        z4,
        tid_u32=tid,
        scratch_smem_base=0,
        resume=False,
        outputs=("32", "30"),
    )

    inst_p1 = k.channel(res0["32"], 3)
    hit0 = k.ine(inst_p1, z)
    tri_ref = k.channel(res0["30"], 2)
    t_raw = k.channel(res0["30"], 3)
    t_hit = k.iand(t_raw, k.imm_u32(0x7FFFFFFF))  # clear front/back sign flag bit 31

    if shadow_rays:
        # Compute hit point and shoot hardware shadow ray toward directional light (0.5, 0.7, 0.5)
        hx = k.fadd(cam_x, k.fmul(dx, t_hit))
        hy = k.fadd(cam_y, k.fmul(dy, t_hit))
        hz = k.fadd(cam_z, k.fmul(dz, t_hit))

        lx, ly, lz = k.imm_f32(0.5025189), k.imm_f32(0.7035265), k.imm_f32(0.5025189)
        shad_tmax = k.bcsel(hit0, k.imm_f32(1e3), k.imm_f32(0.0))
        shad_s00, shad_s08 = _make_ttu_config_slots(k, terminate_on_first_hit=True)
        res1 = emit_ttu_nir_bundle(
            k,
            shad_s00,
            k.vec([hx, hy, hz, k.imm_f32(2e-2)]),
            k.vec([lx, ly, lz, shad_tmax]),
            shad_s08,
            cont10,
            z4,
            z4,
            tid_u32=tid,
            scratch_smem_base=0,
            resume=False,
            outputs=("32",),
        )
        in_shadow = k.ine(k.channel(res1["32"], 3), z)
        shade = k.bcsel(in_shadow, k.imm_f32(0.30), k.imm_f32(1.0))
    else:
        shade = k.imm_f32(1.0)

    # Procedural shading from instance ID, primitive hash, and depth
    prim_id = k.iand(tri_ref, k.imm_u32(0xFFF))
    h_u = k.imul(k.ixor(prim_id, k.imul(inst_p1, k.imm_u32(2654435761))), k.imm_u32(2246822519))
    var_f = k.fadd(k.imm_f32(0.65), k.fmul(k.u2f32(k.iand(h_u, k.imm_u32(255))), k.imm_f32(0.35 / 255.0)))
    depth_f = k.fmax(k.imm_f32(0.35), k.fsub(k.imm_f32(1.25), k.fmul(t_hit, k.imm_f32(0.055))))
    lit = k.fmul(k.fmul(var_f, depth_f), shade)

    # Distinct warm/cool palette per instance (inst_p1 = 1 -> crimson-gold, 2 -> emerald-teal, 3 -> cobalt)
    is_inst1 = k.ieq(inst_p1, k.imm_u32(1))
    is_inst2 = k.ieq(inst_p1, k.imm_u32(2))
    base_r = k.bcsel(is_inst1, k.imm_f32(235.0), k.bcsel(is_inst2, k.imm_f32(60.0), k.imm_f32(75.0)))
    base_g = k.bcsel(is_inst1, k.imm_f32(85.0), k.bcsel(is_inst2, k.imm_f32(210.0), k.imm_f32(150.0)))
    base_b = k.bcsel(is_inst1, k.imm_f32(65.0), k.bcsel(is_inst2, k.imm_f32(115.0), k.imm_f32(235.0)))

    r_u = k.f2i32(k.fmin(k.imm_f32(255.0), k.fmax(k.imm_f32(0.0), k.fmul(base_r, lit))))
    g_u = k.f2i32(k.fmin(k.imm_f32(255.0), k.fmax(k.imm_f32(0.0), k.fmul(base_g, lit))))
    b_u = k.f2i32(k.fmin(k.imm_f32(255.0), k.fmax(k.imm_f32(0.0), k.fmul(base_b, lit))))

    # Subtle vertical gradient background for misses
    bg_g = k.f2i32(k.fadd(k.imm_f32(18.0), k.fmul(k.fadd(ndc_y, k.imm_f32(1.0)), k.imm_f32(12.0))))
    bg_b = k.f2i32(k.fadd(k.imm_f32(34.0), k.fmul(k.fadd(ndc_y, k.imm_f32(1.0)), k.imm_f32(22.0))))
    bg_rgba = k.ior(k.imm_u32(0xFF000014), k.ior(k.ishl(bg_g, k.imm_u32(8)), k.ishl(bg_b, k.imm_u32(16))))

    fg_rgba = k.ior(
        k.imm_u32(0xFF000000),
        k.ior(r_u, k.ior(k.ishl(g_u, k.imm_u32(8)), k.ishl(b_u, k.imm_u32(16)))),
    )
    rgba = k.bcsel(hit0, fg_rgba, bg_rgba)

    with k.if_(in_bounds):
        k.store_global(k.iadd(out_ptr, k.imul(k.u2u64(gid), k.imm_u64(4))), rgba, align=4)

    ck = k.compile(dump_asm=dump_asm)
    st = apply_sass_opts(ck, ttu=True)
    exp_b = 2 if shadow_rays else 1
    assert st.ttu_bundles == exp_b, f"{ck.name}: expected {exp_b} TTU bundles, got {st.ttu_bundles}"
    return ck


# =============================================================================
# 9. Blackwell NVDEC0 Block-Linear (KBL log2_gob_height=1) -> Pitch-Linear Luma
# =============================================================================

def build_nvdec_kbl_unswizzle_kernel(
    threads_per_block: int = 64,
    gob_layout: str = "kbl_16bx1",
    dump_asm: bool = False,
) -> CompiledKernel:
    """Unswizzle NVDEC0 KBL block-linear surface (gob_height=1 -> 4 GOBs/block = 32 rows) to pitch-linear.

    Supported `gob_layout`:
      - "kbl_16bx1" (default): H.264 luma GOB swizzle
      - "kbl_16bx2_h264c": H.264 NV12 chroma 16Bx2 GOB swizzle
      - "kbl_16bx2": canonical NVIDIA 16Bx2 sector-interleaved GOB (HEVC luma & chroma)

    Each thread processes 4 horizontally adjacent bytes (1 uint32 load/store).
    Constant buffer args:
      0x00 (u64): kbl_src_va   (NVDEC0 block-linear surface)
      0x08 (u64): lin_dst_va   (pitch-linear uint8[height, width])
      0x10 (u32): width        (multiple of 4)
      0x14 (u32): height
      0x18 (u32): gob_stride   (blocks_x = (width + 63) // 64)
    """
    assert gob_layout in ("kbl_16bx1", "kbl_16bx2_h264c", "kbl_16bx2"), f"Unknown gob_layout={gob_layout}"
    k = NIRKernel(f"nvdec_{gob_layout}_unswizzle_tpb{threads_per_block}", local_size=(threads_per_block, 1, 1))
    src_ptr = k.load_arg_u64(0x00)
    dst_ptr = k.load_arg_u64(0x08)
    width = k.load_arg_u32(0x10)
    height = k.load_arg_u32(0x14)
    blocks_x = k.load_arg_u32(0x18)

    wg_x = k.channel(k.workgroup_id(), 0)
    tid = k.channel(k.local_invocation_id(), 0)
    gid = k.iadd(k.imul(wg_x, k.imm_u32(threads_per_block)), tid)

    w4 = k.ushr(width, k.imm_u32(2))
    total_w4 = k.imul(w4, height)

    with k.if_(k.ult(gid, total_w4)):
        x4 = k.umod(gid, w4)
        y = k.udiv(gid, w4)
        x = k.ishl(x4, k.imm_u32(2))

        bx = k.ushr(x, k.imm_u32(6))
        by = k.ushr(y, k.imm_u32(5))
        gob_y = k.iand(k.ushr(y, k.imm_u32(3)), k.imm_u32(3))

        blk_idx = k.iadd(k.imul(by, blocks_x), bx)
        blk_off = k.ishl(blk_idx, k.imm_u32(11))  # * 2048 B (4 GOBs/block)
        gob_off = k.ishl(gob_y, k.imm_u32(9))     # * 512 B/GOB

        if gob_layout == "kbl_16bx1":
            in_gob = k.ior(
                k.ior(
                    k.ishl(k.iand(k.ushr(x, k.imm_u32(4)), k.imm_u32(3)), k.imm_u32(7)),
                    k.ishl(k.iand(k.ushr(x, k.imm_u32(3)), k.imm_u32(1)), k.imm_u32(6)),
                ),
                k.ior(
                    k.ishl(k.iand(k.ushr(y, k.imm_u32(1)), k.imm_u32(3)), k.imm_u32(4)),
                    k.ior(k.ishl(k.iand(y, k.imm_u32(1)), k.imm_u32(3)), k.iand(x, k.imm_u32(7))),
                ),
            )
        elif gob_layout == "kbl_16bx2_h264c":
            in_gob = k.ior(
                k.ishl(k.iand(k.ushr(x, k.imm_u32(4)), k.imm_u32(3)), k.imm_u32(7)),
                k.ior(k.ishl(k.iand(y, k.imm_u32(7)), k.imm_u32(4)), k.iand(x, k.imm_u32(15))),
            )
        else:
            # Canonical NVIDIA Blackwell/Ampere KBL 16Bx2 sector-interleaved GOB:
            #   in_gob = (((x >> 5) & 1) << 8) | (((y >> 2) & 1) << 7)
            #          | (((x >> 4) & 1) << 6) | ((y & 3) << 4) | (x & 15)
            in_gob = k.ior(
                k.ior(
                    k.ishl(k.iand(k.ushr(x, k.imm_u32(5)), k.imm_u32(1)), k.imm_u32(8)),
                    k.ishl(k.iand(k.ushr(y, k.imm_u32(2)), k.imm_u32(1)), k.imm_u32(7)),
                ),
                k.ior(
                    k.ishl(k.iand(k.ushr(x, k.imm_u32(4)), k.imm_u32(1)), k.imm_u32(6)),
                    k.ior(k.ishl(k.iand(y, k.imm_u32(3)), k.imm_u32(4)), k.iand(x, k.imm_u32(15))),
                ),
            )
        src_off = k.iadd(blk_off, k.iadd(gob_off, in_gob))
        px4 = k.load_global(k.iadd(src_ptr, k.u2u64(src_off)), 1, 32, align=4)
        dst_off = k.iadd(k.imul(y, width), x)
        k.store_global(k.iadd(dst_ptr, k.u2u64(dst_off)), px4, align=4)

    return k.compile(dump_asm=dump_asm)


# =============================================================================
# 10. 5th-Gen Blackwell 2:4 Structured Sparse Tensor Core GEMM
#     - mxfp4_sp_f32: OMMA.SF.SP.168128.F32.E2M1.E2M1.E8       (32,768 FLOPs/instr!)
#     - nvfp4_sp_f32: OMMA.SF.SP.168128.F32.E2M1.E2M1.UE4M3.4X (32,768 FLOPs/instr!)
#     - fp8_sp_f32:   QMMA.SP.16864.F32.E4M3.E4M3              (16,384 FLOPs/instr!)
#     - fp8_sp_f16:   QMMA.SP.16864.F16.E4M3.E4M3              (16,384 FLOPs/instr!)
#     A_comp[M, K/2] (compressed 2:4) @ B[N, K]^T -> C[M, N]
#     CTA tile: BM=128, BN=128, BK_COMP_BYTES=64 (8 KB), BK_B_BYTES=128 (2x8 KB)
# =============================================================================

def build_tc_sparse_gemm(
    mode: str = "mxfp4_sp_f32",
    double_buf: bool = True,
    use_ldgsts: bool = False,
    reuse: bool = False,
    dump_asm: bool = False,
    _reg_align_pad: int | None = None,
) -> CompiledKernel:
    """2:4 structured sparse Blackwell Tensor Core GEMM (2x dense Tensor Core throughput!).

    Constant buffer args:
      0x00 (u64): A_comp_va  (M x (K/2) compressed non-zeros: FP4 = K/4 B/row, FP8 = K/2 B/row)
      0x08 (u64): B_va       (N x K dense matrix: FP4 = K/2 B/row, FP8 = K B/row)
      0x10 (u64): C_va       (M x N output: float32 for *_f32, float16 for fp8_sp_f16)
      0x18 (u32): M          (multiple of 128)
      0x1C (u32): N          (multiple of 128)
      0x20 (u32): K          (logical uncompressed K: multiple of 256 for FP4, 128 for FP8)
      0x24 (u32): meta_u32   (2:4 sparsity metadata word, 8x 4-bit (i1<<2|i0) selectors)
      0x28 (u32): sf_a_u32   (FP4 only: 4x scale byte for A, e.g. 0x7F7F7F7F E8M0 or 0x38383838 UE4M3)
      0x2C (u32): sf_b_u32   (FP4 only: 4x scale byte for B)
    """
    cfg = {
        # mode: (BK_logical, is_fp4, acc_f16)
        "mxfp4_sp_f32": (256, True,  False),
        "nvfp4_sp_f32": (256, True,  False),
        "fp8_sp_f32":   (128, False, False),
        "fp8_sp_f16":   (128, False, True),
    }
    if mode not in cfg:
        raise ValueError(f"Unknown sparse mode '{mode}', expected one of {list(cfg)}")
    BK, is_fp4, acc_f16 = cfg[mode]
    if acc_f16:
        double_buf = False  # 4x8 warp grid (128 threads, 4 warps) fits cleanly in 24 KB sbuf

    if _reg_align_pad is None:
        best = None
        for pad in (0, 4, 2, 6, 1, 3, 5, 7):
            try:
                ck = build_tc_sparse_gemm(
                    mode=mode, double_buf=double_buf, use_ldgsts=use_ldgsts, reuse=reuse,
                    dump_asm=True, _reg_align_pad=pad,
                )
            except ValueError:
                continue
            lines = ck.asm.splitlines()
            r0_m = sum(1 for l in lines if "hmma" in l and l.strip().startswith("r0..4"))
            movs = sum(1 for l in lines if " = mov r" in l and "rZ" not in l)
            if best is None or (r0_m, movs, ck.num_gprs) < (best[0], best[1], best[2]):
                best = (r0_m, movs, ck.num_gprs, ck)
            if r0_m == 0 and movs == 0:
                break
        if best is None:
            raise RuntimeError(f"build_tc_sparse_gemm({mode}): no clean register allocation found across pads")
        ck = best[3]
        if not dump_asm:
            ck.asm = ""
        return ck

    BM, BN = 128, 128
    # Each stage: A_comp (128 x 64 B = 8192 B), B_k0 (128 x 64 B = 8192 B), B_k1 (128 x 64 B = 8192 B)
    HALF_BYTES = 8192
    B0_OFF = HALF_BYTES          # 8192
    B1_OFF = HALF_BYTES * 2      # 16384
    STAGE_BYTES = HALF_BYTES * 3 # 24576 B (24 KB/stage -> 48 KB dbuf!)
    META_OFF = STAGE_BYTES * (2 if double_buf else 1)
    SFB_OFF = META_OFF + 16
    SINK_OFF = META_OFF + 32
    SMEM_BYTES = META_OFF + 64

    n_threads = 128 if acc_f16 else 256
    k = NIRKernel(
        f"tc_sp_{mode}_{'ldgsts' if use_ldgsts else ('dbuf' if double_buf else 'sbuf')}",
        local_size=(n_threads, 1, 1),
        smem_bytes=SMEM_BYTES,
    )

    A_ptr = k.load_arg_u64(0x00)
    B_ptr = k.load_arg_u64(0x08)
    C_ptr = k.load_arg_u64(0x10)
    M_u32 = k.load_arg_u32(0x18)
    N_u32 = k.load_arg_u32(0x1C)
    K_u32 = k.load_arg_u32(0x20)
    meta_arg = k.load_arg_u32(0x24)
    if is_fp4:
        sf_a_arg = k.load_arg_u32(0x28)
        sf_b_arg = k.load_arg_u32(0x2C)

    bx, by = _l2_swizzle_2d(k, k.ushr(M_u32, k.imm_u32(7)), k.ushr(N_u32, k.imm_u32(7)))

    tid = k.channel(k.local_invocation_id(), 0)
    warp_id = k.ushr(tid, k.imm_u32(5))
    lane = k.iand(tid, k.imm_u32(31))
    group = k.ushr(lane, k.imm_u32(2))
    tid4 = k.iand(lane, k.imm_u32(3))
    if acc_f16:
        warp_m = k.ushr(warp_id, k.imm_u32(1))  # 0..1 (64 rows each = 4x16)
        warp_n = k.iand(warp_id, k.imm_u32(1))  # 0..1 (64 cols each = 8x8)
    else:
        warp_m = k.ushr(warp_id, k.imm_u32(2))  # 0..1 (64 rows each = 4x16)
        warp_n = k.iand(warp_id, k.imm_u32(3))  # 0..3 (32 cols each = 4x8)

    row_base = k.ishl(by, k.imm_u32(7))
    col_base = k.ishl(bx, k.imm_u32(7))

    def swiz_off(row_u32, col16_u32):
        sw = k.ixor(col16_u32, k.iand(k.ushr(row_u32, k.imm_u32(1)), k.imm_u32(3)))
        return k.iadd(k.ishl(row_u32, k.imm_u32(6)), k.ishl(sw, k.imm_u32(4)))

    # A_comp has K/4 bytes/row (FP4) or K/2 bytes/row (FP8); B has K/2 bytes/row (FP4) or K bytes/row (FP8)
    K_a_bytes = k.u2u64(k.ushr(K_u32, k.imm_u32(2 if is_fp4 else 1)))
    K_b_bytes = k.u2u64(k.ushr(K_u32, k.imm_u32(1)) if is_fp4 else K_u32)

    ld_col4 = k.iand(tid, k.imm_u32(3))
    ld_k_bytes = k.u2u64(k.ishl(ld_col4, k.imm_u32(4)))
    if acc_f16:
        # 128 threads -> 32 rows/pass x 4 passes = 128 rows
        ld_rows = [k.iadd(k.ushr(tid, k.imm_u32(2)), k.imm_u32(r * 32)) for r in range(4)]
    else:
        # 256 threads -> 64 rows/pass x 2 passes = 128 rows
        ld_rows = [k.iadd(k.ushr(tid, k.imm_u32(2)), k.imm_u32(r * 64)) for r in range(2)]

    st_offs = [swiz_off(r, ld_col4) for r in ld_rows]
    a_gptrs = [k.iadd(A_ptr, k.iadd(k.imul(k.u2u64(k.iadd(row_base, r)), K_a_bytes), ld_k_bytes)) for r in ld_rows]
    b0_gptrs = [k.iadd(B_ptr, k.iadd(k.imul(k.u2u64(k.iadd(col_base, r)), K_b_bytes), ld_k_bytes)) for r in ld_rows]
    b1_gptrs = [k.iadd(p, k.imm_u64(64)) for p in b0_gptrs]

    wm_base = k.ishl(warp_m, k.imm_u32(6))
    wn_base = k.ishl(warp_n, k.imm_u32(6 if acc_f16 else 5))

    # A_comp LDSM.16.M88.4 (loads 16x32B = 4 regs/lane):
    #   lanes 0..7=r0..7 c0, 8..15=r8..15 c0, 16..23=r0..7 c1, 24..31=r8..15 c1
    a_ldsm_row = k.iadd(wm_base, k.iand(lane, k.imm_u32(15)))
    a_ldsm_c0 = k.ushr(lane, k.imm_u32(4))
    a_ldsm_base = [
        swiz_off(a_ldsm_row, a_ldsm_c0),
        swiz_off(a_ldsm_row, k.ior(a_ldsm_c0, k.imm_u32(2))),
    ]

    # B LDSM.16.M88.4 (loads 8 rows x 64 B = 4 regs/lane in ONE instruction!!):
    #   lanes 0..7=r0..7 c0, 8..15=r0..7 c1, 16..23=r0..7 c2, 24..31=r0..7 c3
    b_ldsm_row = k.iadd(wn_base, k.iand(lane, k.imm_u32(7)))
    b_ldsm_col = k.ushr(lane, k.imm_u32(3))
    b_ldsm_base = swiz_off(b_ldsm_row, b_ldsm_col)

    # Prologue: store metadata (+ FP4 scale factors) into SMEM once
    with k.if_(k.ieq(tid, k.imm_u32(0))):
        if is_fp4:
            k.store_shared(k.imm_u32(0), k.vec([meta_arg, sf_a_arg]), base=META_OFF, align=8)
            k.store_shared(k.imm_u32(0), sf_b_arg, base=SFB_OFF, align=4)
        else:
            k.store_shared(k.imm_u32(0), meta_arg, base=META_OFF, align=4)
    k.barrier()

    # Epilogue addresses
    out_shift = 1 if acc_f16 else 2
    N_bytes = k.u2u64(k.ishl(N_u32, k.imm_u32(out_shift)))
    c_row0_base = k.iadd(row_base, k.iadd(wm_base, group))
    c_col_base = k.iadd(col_base, k.iadd(wn_base, k.ishl(tid4, k.imm_u32(1))))
    stride16_bytes = k.ishl(N_bytes, k.imm_u32(4))
    stride8_bytes = k.ishl(N_bytes, k.imm_u32(3))
    hoist_c_col = k.ishl(c_col_base, k.imm_u32(out_shift)) if (_reg_align_pad & 1) else None
    hoist_c_r0 = k.imul(k.u2u64(c_row0_base), N_bytes) if (_reg_align_pad & 2) else None
    hoist_c_r8 = k.iadd(
        hoist_c_r0 if hoist_c_r0 is not None else k.imul(k.u2u64(c_row0_base), N_bytes),
        stride8_bytes,
    ) if (_reg_align_pad & 4) else None

    n_ni = 8 if acc_f16 else 4
    if acc_f16:
        z_acc = k.vec([k.imm_u16(0)] * 4)
        acc = [[k.var("f16vec4", f"c_{mi}_{ni}") for ni in range(n_ni)] for mi in range(4)]
    else:
        z_acc = k.vec([k.imm_f32(0.0)] * 4)
        acc = [[k.var("vec4", f"c_{mi}_{ni}") for ni in range(n_ni)] for mi in range(4)]
    for mi in range(4):
        for ni in range(n_ni):
            k.var_store(acc[mi][ni], z_acc)

    sink_var = k.var("uint", "_sp_sink")
    k.var_store(sink_var, k.imm_u32(0))

    def load_gmem_tile(k_u32):
        ka_off = k.u2u64(k.ushr(k_u32, k.imm_u32(2 if is_fp4 else 1)))
        kb_off = k.u2u64(k.ushr(k_u32, k.imm_u32(1)) if is_fp4 else k_u32)
        va = [k.load_global(k.iadd(p, ka_off), 4, 32, align=16) for p in a_gptrs]
        vb0 = [k.load_global(k.iadd(p, kb_off), 4, 32, align=16) for p in b0_gptrs]
        vb1 = [k.load_global(k.iadd(p, kb_off), 4, 32, align=16) for p in b1_gptrs]
        return va, vb0, vb1

    def store_smem_tile(va, vb0, vb1, stage_base: int):
        for i in range(len(st_offs)):
            k.store_shared(st_offs[i], va[i], base=stage_base, align=16)
            k.store_shared(st_offs[i], vb0[i], base=stage_base + B0_OFF, align=16)
            k.store_shared(st_offs[i], vb1[i], base=stage_base + B1_OFF, align=16)

    def ldgsts_tile(k_u32, stage_base: int, sb_id: int = 0):
        ka_off = k.u2u64(k.ushr(k_u32, k.imm_u32(2 if is_fp4 else 1)))
        kb_off = k.u2u64(k.ushr(k_u32, k.imm_u32(1)) if is_fp4 else k_u32)
        for i in range(len(st_offs)):
            k.store_shared(st_offs[i], k.iadd(a_gptrs[i], ka_off), base=LDGSTS_TAG_128 + stage_base, align=8)
            k.store_shared(st_offs[i], k.iadd(b0_gptrs[i], kb_off), base=LDGSTS_TAG_128 + stage_base + B0_OFF, align=8)
            k.store_shared(st_offs[i], k.iadd(b1_gptrs[i], kb_off), base=LDGSTS_TAG_128 + stage_base + B1_OFF, align=8)
        k.store_shared(k.imm_u32(0), k.imm_u32(0), base=LDGDEPBAR_TAG + (sb_id << 4), align=4)

    def depbar_wait(sb_id: int = 0, cnt: int = 0):
        k.store_shared(k.imm_u32(0), k.imm_u32(0), base=DEPBAR_LE_TAG + (sb_id << 12) + (cnt << 4), align=4)

    def compute_stage(stage_base: int):
        z0 = k.imm_u32(0)
        # Keep b_keep strictly separate from meta/sf so NAK never overwrites R_meta/R_sfA/R_sfB in-place!
        b_keep = k.var_load(sink_var)
        for ks in range(2):
            # Load metadata (+ sfA/sfB for FP4) per k-slice (1-cycle broadcast LDS hit, short live range!)
            if is_fp4:
                t5 = k.load_shared(z0, 2, 32, base=META_OFF, align=8)
                t6 = k.load_shared(z0, 1, 32, base=SFB_OFF, align=4)
            else:
                tm = k.load_shared(z0, 1, 32, base=META_OFF, align=4)
            af = [
                k.load_shared(a_ldsm_base[ks], 4, 32, base=LDSM_TAG_M88_4 + stage_base + mi * 1024, align=16)
                for mi in range(4)
            ]
            b_off_ks = stage_base + (B0_OFF if ks == 0 else B1_OFF)
            for ni in range(n_ni):
                # 1 LDSM.16.M88.4 loads all 4 B-regs (8 rows x 64 B = K=64 FP8 / K=128 FP4!)
                bq = k.load_shared(b_ldsm_base, 4, 32, base=LDSM_TAG_M88_4 + b_off_ks + ni * 512, align=16)
                b_lo = k.vec([k.channel(bq, 0), k.channel(bq, 1)])
                for mi in range(4):
                    if acc_f16:
                        k.var_store(acc[mi][ni], k.hmma_m16n8k16_f16(af[mi], b_lo, k.var_load(acc[mi][ni])))
                    else:
                        k.var_store(acc[mi][ni], k.hmma_m16n8k16_f32(af[mi], b_lo, k.var_load(acc[mi][ni])))
                # Data-depend on ALL 4 acc[0..3][ni] so NAK cannot reorder ANY HMMA after bq[2..3] dies!
                acc_dep = k.channel(k.var_load(acc[0][ni]), 0)
                if acc_f16:
                    acc_dep = k.u2u32(acc_dep)
                for mi in range(1, 4):
                    ad = k.channel(k.var_load(acc[mi][ni]), 0)
                    if acc_f16:
                        ad = k.u2u32(ad)
                    acc_dep = k.ixor(acc_dep, ad)
                b_keep = k.ixor(b_keep, k.ixor(acc_dep, k.ixor(k.channel(bq, 2), k.channel(bq, 3))))
            # Anchor t5 as a contiguous 64-bit aligned pair [R_meta, R_sfA] and t6 (or tm) strictly
            # AFTER every HMMA in this k-slice so NAK keeps t5 live and unsplit!
            if is_fp4:
                addr_post = k.bcsel(k.ieq(b_keep, k.imm_u32(0xCAFEBABE)), k.imm_u32(8), z0)
                k.store_shared(addr_post, t5, base=SINK_OFF, align=8)
                b_keep = k.ixor(b_keep, t6)
            else:
                b_keep = k.ixor(b_keep, tm)
        k.var_store(sink_var, b_keep)

    if use_ldgsts and double_buf:
        ldgsts_tile(k.imm_u32(0), 0, sb_id=0)
        depbar_wait(0, 0)
        k.barrier()
        kv = k.var("uint", "k_idx")
        k.var_store(kv, k.imm_u32(BK))
        k_lim = k.isub(K_u32, k.imm_u32(BK))
        with k.loop():
            kk = k.var_load(kv)
            with k.if_(k.uge(kk, k_lim)):
                k.break_()
            ldgsts_tile(kk, STAGE_BYTES, sb_id=0)
            compute_stage(0)
            depbar_wait(0, 0)
            k.barrier()
            ldgsts_tile(k.iadd(kk, k.imm_u32(BK)), 0, sb_id=0)
            compute_stage(STAGE_BYTES)
            depbar_wait(0, 0)
            k.barrier()
            k.var_store(kv, k.iadd(kk, k.imm_u32(BK * 2)))
        ldgsts_tile(k_lim, STAGE_BYTES, sb_id=0)
        compute_stage(0)
        depbar_wait(0, 0)
        k.barrier()
        compute_stage(STAGE_BYTES)
    elif double_buf:
        va0, vb00, vb01 = load_gmem_tile(k.imm_u32(0))
        store_smem_tile(va0, vb00, vb01, 0)
        k.barrier()
        kv = k.var("uint", "k_idx")
        k.var_store(kv, k.imm_u32(BK))
        k_lim = k.isub(K_u32, k.imm_u32(BK))
        with k.loop():
            kk = k.var_load(kv)
            with k.if_(k.uge(kk, k_lim)):
                k.break_()
            va1, vb10, vb11 = load_gmem_tile(kk)
            compute_stage(0)
            store_smem_tile(va1, vb10, vb11, STAGE_BYTES)
            k.barrier()
            va0, vb00, vb01 = load_gmem_tile(k.iadd(kk, k.imm_u32(BK)))
            compute_stage(STAGE_BYTES)
            store_smem_tile(va0, vb00, vb01, 0)
            k.barrier()
            k.var_store(kv, k.iadd(kk, k.imm_u32(BK * 2)))
        val, vbl0, vbl1 = load_gmem_tile(k_lim)
        compute_stage(0)
        store_smem_tile(val, vbl0, vbl1, STAGE_BYTES)
        k.barrier()
        compute_stage(STAGE_BYTES)
    else:
        kv = k.var("uint", "k_idx")
        k.var_store(kv, k.imm_u32(0))
        with k.loop():
            kk = k.var_load(kv)
            with k.if_(k.uge(kk, K_u32)):
                k.break_()
            if use_ldgsts:
                ldgsts_tile(kk, 0, sb_id=0)
                depbar_wait(0, 0)
            else:
                va, vb0, vb1 = load_gmem_tile(kk)
                store_smem_tile(va, vb0, vb1, 0)
            k.barrier()
            compute_stage(0)
            k.barrier()
            k.var_store(kv, k.iadd(kk, k.imm_u32(BK)))

    # Keep sink_var live so metadata/B[2..3] anchor ops are never DCE'd
    with k.if_(k.ieq(tid, k.imm_u32(0xFFFF))):
        k.store_shared(k.imm_u32(0), k.var_load(sink_var), base=SINK_OFF, align=4)

    k.barrier()
    c_col_bytes = hoist_c_col if hoist_c_col is not None else k.ishl(c_col_base, k.imm_u32(out_shift))
    r0_base = hoist_c_r0 if hoist_c_r0 is not None else k.imul(k.u2u64(c_row0_base), N_bytes)
    r8_base = hoist_c_r8 if hoist_c_r8 is not None else k.iadd(r0_base, stride8_bytes)
    col_step = 16 if acc_f16 else 32
    for mi in range(4):
        r0o = r0_base if mi == 0 else k.iadd(r0_base, k.imul(k.imm_u64(mi), stride16_bytes))
        r8o = r8_base if mi == 0 else k.iadd(r8_base, k.imul(k.imm_u64(mi), stride16_bytes))
        for ni in range(n_ni):
            co = k.u2u64(k.iadd(c_col_bytes, k.imm_u32(ni * col_step)))
            cv = k.var_load(acc[mi][ni])
            k.store_global(k.iadd(C_ptr, k.iadd(r0o, co)), k.vec([k.channel(cv, 0), k.channel(cv, 1)]), align=4 if acc_f16 else 8)
            k.store_global(k.iadd(C_ptr, k.iadd(r8o, co)), k.vec([k.channel(cv, 2), k.channel(cv, 3)]), align=4 if acc_f16 else 8)

    ck = k.compile(dump_asm=dump_asm)
    if mode == "mxfp4_sp_f32":
        st = apply_sass_opts(ck, ldsm=True, ldgsts=use_ldgsts, sparse_mxfp4=(META_OFF, SFB_OFF, False, False), reuse=reuse)
    elif mode == "nvfp4_sp_f32":
        st = apply_sass_opts(ck, ldsm=True, ldgsts=use_ldgsts, sparse_mxfp4=(META_OFF, SFB_OFF, True, True), reuse=reuse)
    elif mode == "fp8_sp_f32":
        st = apply_sass_opts(ck, ldsm=True, ldgsts=use_ldgsts, sparse_fp8=(META_OFF, "f32", "e4m3", "e4m3"), reuse=reuse)
    else:
        st = apply_sass_opts(ck, ldsm=True, ldgsts=use_ldgsts, sparse_fp8=(META_OFF, "f16", "e4m3", "e4m3"), reuse=reuse)
    assert st.ldsm_patched > 0 and st.mma_patched > 0, f"{ck.name}: patch counts ldsm={st.ldsm_patched} mma={st.mma_patched}"
    return ck


# =============================================================================
# 11. Native Blackwell FP64 DGEMM (sm_120 DFMA, 64x64x8 tiled SMEM)
# =============================================================================

def build_dgemm_fp64(dump_asm: bool = False) -> CompiledKernel:
    """Native IEEE-754 double-precision FP64 DGEMM (C[M,N] = A[M,K] @ B[K,N]) via sm_120 DFMA.

    CTA tile: 64x64x8, 256 threads (16x16), each thread computes a 4x4 FP64 register tile.
    Constant buffer args: 0x00 A_va, 0x08 B_va, 0x10 C_va, 0x18 M, 0x1C N, 0x20 K.
    """
    # As: 64 x 9 doubles (4608 B), Bs: 8 x 65 doubles (4160 B) -> +1 padding avoids SMEM bank conflicts
    AS_BYTES = 64 * 9 * 8   # 4608 B
    BS_BYTES = 8 * 65 * 8   # 4160 B
    k = NIRKernel("dgemm_fp64_dfma_64x64x8", local_size=(16, 16, 1), smem_bytes=AS_BYTES + BS_BYTES)

    A_ptr = k.load_arg_u64(0x00)
    B_ptr = k.load_arg_u64(0x08)
    C_ptr = k.load_arg_u64(0x10)
    M_u32 = k.load_arg_u32(0x18)
    N_u32 = k.load_arg_u32(0x1C)
    K_u32 = k.load_arg_u32(0x20)

    wg = k.workgroup_id()
    lid = k.local_invocation_id()
    bx = k.channel(wg, 0)
    by = k.channel(wg, 1)
    tx = k.channel(lid, 0)
    ty = k.channel(lid, 1)
    tid = k.iadd(k.ishl(ty, k.imm_u32(4)), tx)

    row0 = k.ishl(by, k.imm_u32(6))
    col0 = k.ishl(bx, k.imm_u32(6))

    zero_d = k.imm_u64(0)
    acc = [[k.var("uint64_t", f"d_{i}_{j}") for j in range(4)] for i in range(4)]
    for i in range(4):
        for j in range(4):
            k.var_store(acc[i][j], zero_d)

    ar0 = k.ushr(tid, k.imm_u32(3))       # 0..31
    ac0 = k.iand(tid, k.imm_u32(7))       # 0..7
    ar1 = k.iadd(ar0, k.imm_u32(32))      # 32..63
    as_off0 = k.ishl(k.iadd(k.imul(ar0, k.imm_u32(9)), ac0), k.imm_u32(3))
    as_off1 = k.ishl(k.iadd(k.imul(ar1, k.imm_u32(9)), ac0), k.imm_u32(3))

    br0 = k.ushr(tid, k.imm_u32(6))       # 0..3
    bc0 = k.iand(tid, k.imm_u32(63))      # 0..63
    br1 = k.iadd(br0, k.imm_u32(4))       # 4..7
    bs_off0 = k.ishl(k.iadd(k.imul(br0, k.imm_u32(65)), bc0), k.imm_u32(3))
    bs_off1 = k.ishl(k.iadd(k.imul(br1, k.imm_u32(65)), bc0), k.imm_u32(3))

    K_u64 = k.u2u64(K_u32)
    N_u64 = k.u2u64(N_u32)

    kb = k.var("uint", "kb")
    k.var_store(kb, k.imm_u32(0))
    with k.loop():
        kk_base = k.var_load(kb)
        with k.if_(k.uge(kk_base, K_u32)):
            k.break_()

        ga_c = k.iadd(kk_base, ac0)
        for ar, as_off in ((ar0, as_off0), (ar1, as_off1)):
            gr = k.iadd(row0, ar)
            va = k.load_global(
                k.iadd(A_ptr, k.ishl(k.iadd(k.imul(k.u2u64(gr), K_u64), k.u2u64(ga_c)), k.imm_u32(3))),
                1, 64, align=8,
            )
            k.store_shared(as_off, va, base=0, align=8)

        gb_c = k.iadd(col0, bc0)
        for br, bs_off in ((br0, bs_off0), (br1, bs_off1)):
            gr = k.iadd(kk_base, br)
            vb = k.load_global(
                k.iadd(B_ptr, k.ishl(k.iadd(k.imul(k.u2u64(gr), N_u64), k.u2u64(gb_c)), k.imm_u32(3))),
                1, 64, align=8,
            )
            k.store_shared(bs_off, vb, base=AS_BYTES, align=8)

        k.barrier()

        ty4 = k.ishl(ty, k.imm_u32(2))
        tx4 = k.ishl(tx, k.imm_u32(2))
        for kk in range(8):
            a_vals = [
                k.load_shared(
                    k.ishl(k.iadd(k.imul(k.iadd(ty4, k.imm_u32(i)), k.imm_u32(9)), k.imm_u32(kk)), k.imm_u32(3)),
                    1, 64, base=0, align=8,
                )
                for i in range(4)
            ]
            b_vals = [
                k.load_shared(
                    k.ishl(k.iadd(k.imm_u32(kk * 65), k.iadd(tx4, k.imm_u32(j))), k.imm_u32(3)),
                    1, 64, base=AS_BYTES, align=8,
                )
                for j in range(4)
            ]
            for i in range(4):
                for j in range(4):
                    k.var_store(acc[i][j], k.ffma(a_vals[i], b_vals[j], k.var_load(acc[i][j])))

        k.barrier()
        k.var_store(kb, k.iadd(kk_base, k.imm_u32(8)))

    ty4 = k.ishl(ty, k.imm_u32(2))
    tx4 = k.ishl(tx, k.imm_u32(2))
    for i in range(4):
        gr = k.iadd(row0, k.iadd(ty4, k.imm_u32(i)))
        for j in range(4):
            gc = k.iadd(col0, k.iadd(tx4, k.imm_u32(j)))
            c_off = k.ishl(k.iadd(k.imul(k.u2u64(gr), N_u64), k.u2u64(gc)), k.imm_u32(3))
            k.store_global(k.iadd(C_ptr, c_off), k.var_load(acc[i][j]), align=8)

    return k.compile(dump_asm=dump_asm)


# =============================================================================
# 12. True Persistent Stream-K Tensor Core GEMM (Zero Wave Quantization,
#     Zero Separate Reduction Pass, Zero Workspace Buffer!)
# =============================================================================

def build_tc_streamk_gemm(
    mode: str = "f16_f32",
    use_ldgsts: bool = True,
    reuse: bool = True,
    dump_asm: bool = False,
    _reg_align_pad: int | None = None,
) -> CompiledKernel:
    """True Persistent Stream-K Blackwell Tensor Core GEMM (128x128x64B LDSM.16.M88.4).

    Launch with grid=(num_persistent_ctas, 1, 1) (e.g., 48 or 96 on RTX 5070's 48 SMs).
    Partitions total_iters = (M/128)*(N/128)*(K/BK) evenly across all persistent CTAs:
      - Full output tiles (k_start == 0 and k_end == k_tiles) write directly via STG.64.
      - Split boundary tiles accumulate directly into zero-initialized C via hardware
        RED.E.ADD.F32.FTZ.RN (global_atomic_fadd) — zero separate reduction kernel pass!

    Constant buffer args:
      0x00 (u64): A_va   (M x K row-major)
      0x08 (u64): B_va   (N x K row-major, NT layout)
      0x10 (u64): C_va   (M x N float32; must be zero-initialized before launch)
      0x18 (u32): M      (multiple of 128)
      0x1C (u32): N      (multiple of 128)
      0x20 (u32): K      (multiple of BK: 32 for f16/bf16, 64 for fp8, 16 for tf32, 128 for fp4)
      0x24 (u32): sf_a   (FP4 only)
      0x28 (u32): sf_b   (FP4 only)
    """
    cfg = {
        # mode: (BK, bk_shift, elem_shift)
        "f16_f32":   (32,  5,  1),
        "bf16_f32":  (32,  5,  1),
        "fp8_f32":   (64,  6,  0),
        "tf32_f32":  (16,  4,  2),
        "mxfp4_f32": (128, 7, -1),
        "nvfp4_f32": (128, 7, -1),
    }
    if mode not in cfg:
        raise ValueError(f"Unknown Stream-K mode '{mode}', expected one of {list(cfg)}")
    BK, bk_shift, elem_shift = cfg[mode]
    is_fp4 = mode in ("mxfp4_f32", "nvfp4_f32")

    if _reg_align_pad is None:
        best = None
        for pad in range(16):
            try:
                ck = build_tc_streamk_gemm(
                    mode=mode, use_ldgsts=use_ldgsts, reuse=reuse, dump_asm=True, _reg_align_pad=pad,
                )
            except ValueError:
                continue
            lines = ck.asm.splitlines()
            r0_m = sum(1 for l in lines if "hmma" in l and ("r0..4" in l or "r4..8" in l))
            movs = sum(1 for l in lines if " = mov r" in l and "rZ" not in l)
            if best is None or (r0_m, movs, ck.num_gprs) < (best[0], best[1], best[2]):
                best = (r0_m, movs, ck.num_gprs, ck)
            if r0_m == 0 and movs == 0:
                break
        if best is None:
            raise RuntimeError(f"build_tc_streamk_gemm({mode}): no clean pad found")
        ck = best[3]
        if not dump_asm:
            ck.asm = ""
        return ck

    BM, BN = 128, 128
    B_SMEM_OFF = BM * 64        # 8192 B
    STAGE_BYTES = B_SMEM_OFF * 2 # 16384 B
    SF_OFF_A = STAGE_BYTES * 2
    SF_OFF_B = SF_OFF_A + 16
    SMEM_BYTES = SF_OFF_A + (64 if is_fp4 else 0)

    k = NIRKernel(f"tc_streamk_{mode}", local_size=(256, 1, 1), smem_bytes=SMEM_BYTES)

    A_ptr = k.load_arg_u64(0x00)
    B_ptr = k.load_arg_u64(0x08)
    C_ptr = k.load_arg_u64(0x10)
    M_u32 = k.load_arg_u32(0x18)
    N_u32 = k.load_arg_u32(0x1C)
    K_u32 = k.load_arg_u32(0x20)
    if is_fp4:
        sf_a_arg = k.load_arg_u32(0x24)
        sf_b_arg = k.load_arg_u32(0x28)

    tid = k.channel(k.local_invocation_id(), 0)
    warp_id = k.ushr(tid, k.imm_u32(5))
    lane = k.iand(tid, k.imm_u32(31))
    group = k.ushr(lane, k.imm_u32(2))
    tid4 = k.iand(lane, k.imm_u32(3))
    warp_m = k.ushr(warp_id, k.imm_u32(2))
    warp_n = k.iand(warp_id, k.imm_u32(3))

    if is_fp4:
        with k.if_(k.ieq(tid, k.imm_u32(0))):
            k.store_shared(k.imm_u32(0), sf_a_arg, base=SF_OFF_A, align=4)
            k.store_shared(k.imm_u32(0), sf_b_arg, base=SF_OFF_B, align=4)
        k.barrier()

    def swiz_off(row_u32, col16_u32):
        sw = k.ixor(col16_u32, k.iand(k.ushr(row_u32, k.imm_u32(1)), k.imm_u32(3)))
        return k.iadd(k.ishl(row_u32, k.imm_u32(6)), k.ishl(sw, k.imm_u32(4)))

    ld_row0 = k.ushr(tid, k.imm_u32(2))
    ld_row1 = k.iadd(ld_row0, k.imm_u32(64))
    ld_col4 = k.iand(tid, k.imm_u32(3))
    ld_k_bytes = k.u2u64(k.ishl(ld_col4, k.imm_u32(4)))
    st_off0 = swiz_off(ld_row0, ld_col4)
    st_off1 = swiz_off(ld_row1, ld_col4)

    wm_base = k.ishl(warp_m, k.imm_u32(6))
    wn_base = k.ishl(warp_n, k.imm_u32(5))
    a_ldsm_row = k.iadd(wm_base, k.iand(lane, k.imm_u32(15)))
    a_ldsm_c0 = k.ushr(lane, k.imm_u32(4))
    a_ldsm_base = [swiz_off(a_ldsm_row, a_ldsm_c0), swiz_off(a_ldsm_row, k.ior(a_ldsm_c0, k.imm_u32(2)))]
    b_ldsm_row = k.iadd(wn_base, k.iadd(k.ushr(k.iand(lane, k.imm_u32(16)), k.imm_u32(1)), k.iand(lane, k.imm_u32(7))))
    b_ldsm_c0 = k.iand(k.ushr(lane, k.imm_u32(3)), k.imm_u32(1))
    b_ldsm_base = [swiz_off(b_ldsm_row, b_ldsm_c0), swiz_off(b_ldsm_row, k.ior(b_ldsm_c0, k.imm_u32(2)))]

    if elem_shift < 0:
        K_bytes = k.u2u64(k.ushr(K_u32, k.imm_u32(-elem_shift)))
    elif elem_shift == 0:
        K_bytes = k.u2u64(K_u32)
    else:
        K_bytes = k.u2u64(k.ishl(K_u32, k.imm_u32(elem_shift)))
    N_bytes = k.u2u64(k.ishl(N_u32, k.imm_u32(2)))
    stride16_bytes = k.ishl(N_bytes, k.imm_u32(4))
    stride8_bytes = k.ishl(N_bytes, k.imm_u32(3))

    # Balanced Stream-K work partition across all persistent CTAs (0..P-1)
    # P_ctas is passed via cbuf0 offset 0x24 (matches launched grid_x = P_ctas)
    p_cta = k.channel(k.workgroup_id(), 0)
    P_ctas = k.load_arg_u32(0x24)
    tiles_m = k.ushr(M_u32, k.imm_u32(7))
    tiles_n = k.ushr(N_u32, k.imm_u32(7))
    k_tiles = k.ushr(K_u32, k.imm_u32(bk_shift))
    total_iters = k.imul(k.imul(tiles_m, tiles_n), k_tiles)

    base_it = k.udiv(total_iters, P_ctas)
    rem_it = k.umod(total_iters, P_ctas)
    p_lt_rem = k.ult(p_cta, rem_it)
    iter_start = k.iadd(k.imul(p_cta, base_it), k.bcsel(p_lt_rem, p_cta, rem_it))
    iter_end = k.iadd(iter_start, k.iadd(base_it, k.bcsel(p_lt_rem, k.imm_u32(1), k.imm_u32(0))))

    # Hoistable values controlled by `_reg_align_pad` to shift NAK's register allocator
    # so all 16 `vec4` accumulators land cleanly on 4-aligned quads (zero `r0..4` bounce MOVs!).
    _pad_live = []
    for bit in range(4):
        if _reg_align_pad & (1 << bit):
            _pad_live.append(k.iadd(tid, k.imm_u32(0x101 * (bit + 1))))

    zero_acc = k.vec([k.imm_f32(0.0)] * 4)
    acc = [[k.var("vec4", f"sk_c_{mi}_{ni}") for ni in range(4)] for mi in range(4)]

    def compute_stage(stage_base: int):
        if is_fp4:
            r_sfa = k.load_shared(k.imm_u32(0), 1, 32, base=SF_OFF_A, align=4)
            r_sfb = k.load_shared(k.imm_u32(0), 1, 32, base=SF_OFF_B, align=4)
        for ks in range(2):
            bp0 = k.load_shared(b_ldsm_base[ks], 4, 32, base=LDSM_TAG_M88_4 + stage_base + B_SMEM_OFF, align=16)
            bp1 = k.load_shared(b_ldsm_base[ks], 4, 32, base=LDSM_TAG_M88_4 + stage_base + B_SMEM_OFF + 1024, align=16)
            b_frags = [
                k.vec([k.channel(bp0, 0), k.channel(bp0, 1)]),
                k.vec([k.channel(bp0, 2), k.channel(bp0, 3)]),
                k.vec([k.channel(bp1, 0), k.channel(bp1, 1)]),
                k.vec([k.channel(bp1, 2), k.channel(bp1, 3)]),
            ]
            af_cur = k.load_shared(a_ldsm_base[ks], 4, 32, base=LDSM_TAG_M88_4 + stage_base, align=16)
            for mi in range(4):
                af_nxt = (
                    k.load_shared(a_ldsm_base[ks], 4, 32, base=LDSM_TAG_M88_4 + stage_base + (mi + 1) * 1024, align=16)
                    if mi < 3 else None
                )
                for ni in range(4):
                    k.var_store(acc[mi][ni], k.hmma_m16n8k16_f32(af_cur, b_frags[ni], k.var_load(acc[mi][ni])))
                if af_nxt is not None:
                    af_cur = af_nxt
        if is_fp4:
            with k.if_(k.ieq(k.ixor(r_sfa, r_sfb), k.imm_u32(0xDEADBEEF))):
                k.store_shared(k.imm_u32(0), r_sfa, base=SF_OFF_A + 32, align=4)

    def wait_async_group(cnt: int = 0, sb: int = 5):
        k.store_shared(k.imm_u32(0), k.imm_u32(0), base=DEPBAR_LE_TAG + (sb << 12) + (cnt << 4), align=4)

    it_v = k.var("uint", "sk_it")
    k.var_store(it_v, iter_start)
    with k.loop():
        cur_it = k.var_load(it_v)
        with k.if_(k.uge(cur_it, iter_end)):
            k.break_()

        tile_id = k.udiv(cur_it, k_tiles)
        kt_start = k.umod(cur_it, k_tiles)
        tile_end_it = k.imul(k.iadd(tile_id, k.imm_u32(1)), k_tiles)
        next_it = k.bcsel(k.ult(iter_end, tile_end_it), iter_end, tile_end_it)
        kt_end = k.isub(next_it, k.imul(tile_id, k_tiles))

        by = k.udiv(tile_id, tiles_n)
        bx = k.umod(tile_id, tiles_n)
        row_base = k.ishl(by, k.imm_u32(7))
        col_base = k.ishl(bx, k.imm_u32(7))

        a_gptr0 = k.iadd(A_ptr, k.iadd(k.imul(k.u2u64(k.iadd(row_base, ld_row0)), K_bytes), ld_k_bytes))
        a_gptr1 = k.iadd(A_ptr, k.iadd(k.imul(k.u2u64(k.iadd(row_base, ld_row1)), K_bytes), ld_k_bytes))
        b_gptr0 = k.iadd(B_ptr, k.iadd(k.imul(k.u2u64(k.iadd(col_base, ld_row0)), K_bytes), ld_k_bytes))
        b_gptr1 = k.iadd(B_ptr, k.iadd(k.imul(k.u2u64(k.iadd(col_base, ld_row1)), K_bytes), ld_k_bytes))

        def load_tile_into(kt_u32, stage_base: int):
            kbo = k.u2u64(k.ishl(kt_u32, k.imm_u32(6)))  # every K-tile is ALWAYS 64 bytes/row!
            if use_ldgsts:
                k.store_shared(st_off0, k.iadd(a_gptr0, kbo), base=LDGSTS_TAG_128 + stage_base, align=8)
                k.store_shared(st_off1, k.iadd(a_gptr1, kbo), base=LDGSTS_TAG_128 + stage_base, align=8)
                k.store_shared(st_off0, k.iadd(b_gptr0, kbo), base=LDGSTS_TAG_128 + stage_base + B_SMEM_OFF, align=8)
                k.store_shared(st_off1, k.iadd(b_gptr1, kbo), base=LDGSTS_TAG_128 + stage_base + B_SMEM_OFF, align=8)
                k.store_shared(k.imm_u32(0), k.imm_u32(0), base=LDGDEPBAR_TAG + (5 << 4), align=4)
            else:
                va0 = k.load_global(k.iadd(a_gptr0, kbo), 4, 32, align=16)
                va1 = k.load_global(k.iadd(a_gptr1, kbo), 4, 32, align=16)
                vb0 = k.load_global(k.iadd(b_gptr0, kbo), 4, 32, align=16)
                vb1 = k.load_global(k.iadd(b_gptr1, kbo), 4, 32, align=16)
                k.store_shared(st_off0, va0, base=stage_base, align=16)
                k.store_shared(st_off1, va1, base=stage_base, align=16)
                k.store_shared(st_off0, vb0, base=stage_base + B_SMEM_OFF, align=16)
                k.store_shared(st_off1, vb1, base=stage_base + B_SMEM_OFF, align=16)

        for mi in range(4):
            for ni in range(4):
                k.var_store(acc[mi][ni], zero_acc)

        # Software-pipelined 2-stage double-buffered inner K-loop over [kt_start, kt_end).
        # 2-unrolled stage-0 / stage-1 body eliminates per-tile stage-flag branches and NAK
        # phi-register swaps while supporting arbitrary odd or even K-chunk lengths >= 1!
        load_tile_into(kt_start, 0)
        if use_ldgsts:
            wait_async_group(0)
        k.barrier()

        kt_v = k.var("uint", "sk_kt")
        k.var_store(kt_v, k.iadd(kt_start, k.imm_u32(1)))
        with k.loop():
            kt_cur = k.var_load(kt_v)
            with k.if_(k.uge(k.iadd(kt_cur, k.imm_u32(1)), kt_end)):
                k.break_()
            load_tile_into(kt_cur, STAGE_BYTES)
            compute_stage(0)
            if use_ldgsts:
                wait_async_group(0)
            k.barrier()
            load_tile_into(k.iadd(kt_cur, k.imm_u32(1)), 0)
            compute_stage(STAGE_BYTES)
            if use_ldgsts:
                wait_async_group(0)
            k.barrier()
            k.var_store(kt_v, k.iadd(kt_cur, k.imm_u32(2)))

        # Uniform tail: kt_rem is either kt_end (odd chunk -> stage 0 holds final tile)
        # or kt_end - 1 (even chunk -> load final tile into stage 1 while computing stage 0).
        kt_rem = k.var_load(kt_v)
        has_last = k.ult(kt_rem, kt_end)
        with k.if_(has_last):
            load_tile_into(kt_rem, STAGE_BYTES)
        compute_stage(0)
        if use_ldgsts:
            with k.if_(has_last):
                wait_async_group(0)
        k.barrier()
        with k.if_(has_last):
            compute_stage(STAGE_BYTES)
        k.barrier()

        # Epilogue: direct STG.64 for full tiles, hardware atomic fadd for split boundary tiles!
        is_full_tile = k.iand(k.ieq(kt_start, k.imm_u32(0)), k.ieq(kt_end, k_tiles))
        is_partial_tile = k.ior(k.ine(kt_start, k.imm_u32(0)), k.ine(kt_end, k_tiles))
        c_row0 = k.iadd(row_base, k.iadd(wm_base, group))
        c_col0 = k.iadd(col_base, k.iadd(wn_base, k.ishl(tid4, k.imm_u32(1))))
        c_col_bytes = k.ishl(c_col0, k.imm_u32(2))
        r0_base = k.imul(k.u2u64(c_row0), N_bytes)
        r8_base = k.iadd(r0_base, stride8_bytes)

        with k.if_(is_full_tile):
            for mi in range(4):
                r0o = r0_base if mi == 0 else k.iadd(r0_base, k.imul(k.imm_u64(mi), stride16_bytes))
                r8o = r8_base if mi == 0 else k.iadd(r8_base, k.imul(k.imm_u64(mi), stride16_bytes))
                for ni in range(4):
                    co = k.u2u64(k.iadd(c_col_bytes, k.imm_u32(ni * 32)))
                    cv = k.var_load(acc[mi][ni])
                    k.store_global(k.iadd(C_ptr, k.iadd(r0o, co)), k.vec([k.channel(cv, 0), k.channel(cv, 1)]), align=8)
                    k.store_global(k.iadd(C_ptr, k.iadd(r8o, co)), k.vec([k.channel(cv, 2), k.channel(cv, 3)]), align=8)
        with k.if_(is_partial_tile):
            for mi in range(4):
                r0o = r0_base if mi == 0 else k.iadd(r0_base, k.imul(k.imm_u64(mi), stride16_bytes))
                r8o = r8_base if mi == 0 else k.iadd(r8_base, k.imul(k.imm_u64(mi), stride16_bytes))
                for ni in range(4):
                    co = k.u2u64(k.iadd(c_col_bytes, k.imm_u32(ni * 32)))
                    cv = k.var_load(acc[mi][ni])
                    p0 = k.iadd(C_ptr, k.iadd(r0o, co))
                    p8 = k.iadd(C_ptr, k.iadd(r8o, co))
                    k.global_atomic_fadd(p0, k.channel(cv, 0))
                    k.global_atomic_fadd(k.iadd(p0, k.imm_u64(4)), k.channel(cv, 1))
                    k.global_atomic_fadd(p8, k.channel(cv, 2))
                    k.global_atomic_fadd(k.iadd(p8, k.imm_u64(4)), k.channel(cv, 3))

        k.var_store(it_v, next_it)

    if _pad_live:
        pacc = _pad_live[0]
        for pv in _pad_live[1:]:
            pacc = k.ixor(pacc, pv)
        with k.if_(k.ieq(pacc, k.imm_u32(0xDEADBEEF))):
            k.store_shared(k.imm_u32(0), pacc, base=0, align=4)

    ck = k.compile(dump_asm=dump_asm)
    fp8_cfg = ("f32", "e4m3", "e4m3") if mode == "fp8_f32" else None
    mxfp4_cfg = (SF_OFF_A, SF_OFF_B, mode == "nvfp4_f32", mode == "nvfp4_f32") if is_fp4 else None
    st = apply_sass_opts(
        ck,
        ldsm=True,
        ldgsts=use_ldgsts,
        bf16=(mode == "bf16_f32"),
        tf32=(mode == "tf32_f32"),
        fp8=fp8_cfg,
        mxfp4=mxfp4_cfg,
        reuse=reuse,
    )
    assert st.ldsm_patched > 0, f"{ck.name}: LDSM patch count was 0!"
    return ck


# =============================================================================
# 13. Native Blackwell TMA (UBLKCP.S.G / UBLKCP.G.S / FENCE.VIEW.ASYNC.S /
#     UTMACMDFLUSH / SYNCS) Hardware Bulk-Transfer Kernel
# =============================================================================

def build_tma_bulk_copy_kernel(
    tile_bytes: int = 16384,
    direction: str = "gs",
    dump_asm: bool = False,
    _ur_pad: int | None = None,
) -> CompiledKernel:
    """Native Blackwell sm_120 TMA hardware bulk-transfer kernel.

    direction:
      - 'gs': Cooperative warp load -> SMEM -> FENCE.VIEW.ASYNC.S -> TMA UBLKCP.G.S -> UTMACMDFLUSH
              (hardware TMA bulk store SMEM -> GMEM, verified at ~8 us on RTX 5070!)
      - 'sg': TMA UBLKCP.S.G (GMEM -> SMEM) + SYNCS.PHASECHK.TRANS64.TRYWAIT -> cooperative STG
    Constant buffer args:
      0x00 (u64): dst_va      (16-byte aligned global destination VA)
      0x08 (u64): src_va      (16-byte aligned global source VA)
      0x10 (u64): smem_mbar   (lo32=smem_off=0, hi32=mbar_off for 'sg' or 0 for 'gs')
      0x18 (u32): n_quads16   (transfer size in 16-byte quads = nbytes >> 4, <= tile_bytes >> 4)
      0x1C (u32): pad         (0; used when UR alignment requires padding)
    """
    assert direction in ("gs", "sg")
    assert tile_bytes % 512 == 0 and tile_bytes <= 49152
    if _ur_pad is None:
        for pad in (0, 1):
            try:
                return build_tma_bulk_copy_kernel(tile_bytes, direction, dump_asm=dump_asm, _ur_pad=pad)
            except ValueError:
                continue
        raise RuntimeError(f"build_tma_bulk_copy_kernel({tile_bytes}, {direction}): failed to even-align URs")

    # Single-warp (32-thread) TMA bulk-transfer CTA: zero inter-warp divergence before
    # uniform UBLKCP / UTMACMDFLUSH, matching verified 8.4 us Blackwell TMA hardware path.
    k = NIRKernel(
        f"tma_ublkcp_{direction}_{tile_bytes}b",
        local_size=(32, 1, 1),
        smem_bytes=tile_bytes + 512,
    )
    pad_u32 = k.load_arg_u32(0x1C) if _ur_pad else None
    dst = k.load_arg_u64(0x00)
    src = k.load_arg_u64(0x08)
    smem_off = k.load_arg_u64(0x10)
    nbytes = k.load_arg_u32(0x18)

    tid = k.channel(k.local_invocation_id(), 0)
    z = k.imm_u32(0)
    t_off = k.ishl(tid, k.imm_u32(4))  # 16 B/lane -> 512 B/pass across 32 lanes

    if direction == "gs":
        # Cooperatively stage `tile_bytes` into SMEM (unrolled -> zero loop UR shifts!),
        # then issue 1x FENCE.VIEW.ASYNC.S + 1x hardware TMA UBLKCP.G.S + 1x UTMACMDFLUSH!
        for p in range(0, tile_bytes, 512):
            off = t_off if p == 0 else k.iadd(t_off, k.imm_u32(p))
            v = k.load_global(k.iadd(src, k.u2u64(off)), 4, 32, align=16)
            k.store_shared(off, v, base=0, align=16)
        k.barrier()
        k.store_shared(z, z, base=TMA_FENCE_ASYNC_S_TAG, align=4)
        k.store_shared(z, z, base=TMA_UBLKCP_GS_TAG, align=4)
        k.store_shared(z, z, base=TMA_CMDFLUSH_TAG, align=4)
    else:
        # TMA UBLKCP.S.G (GMEM -> SMEM) + hardware SYNCS.PHASECHK.TRANS64.TRYWAIT probe + STG out
        mbar_off = tile_bytes
        with k.if_(k.ieq(tid, z)):
            k.store_shared(z, k.vec([z, z]), base=mbar_off, align=8)
        k.barrier()
        k.store_shared(z, z, base=TMA_FENCE_ASYNC_S_TAG, align=4)
        k.store_shared(z, z, base=TMA_UBLKCP_SG_TAG, align=4)
        probe = k.load_shared(tid, 1, 32, base=TMA_SYNCS_PHASECHK_TAG + mbar_off, align=4)
        chk = k.bcsel(k.ieq(probe, k.imm_u32(0x5A5A5A5A)), k.imm_u32(1), z)
        # Non-DCE-able strong.cta SMEM poll wait (~15 us) for async TMA GMEM->SMEM completion
        iv = k.var("uint", "tma_spin")
        acc_v = k.var("uint", "tma_acc")
        k.var_store(iv, z)
        k.var_store(acc_v, chk)
        with k.loop():
            i = k.var_load(iv)
            with k.if_(k.uge(i, k.imm_u32(1024))):
                k.break_()
            mb = k.load_shared(z, 1, 32, base=mbar_off, align=4)
            k.var_store(acc_v, k.ixor(k.var_load(acc_v), mb))
            k.var_store(iv, k.iadd(i, k.imm_u32(1)))
        k.barrier()
        for p in range(0, tile_bytes, 512):
            off = t_off if p == 0 else k.iadd(t_off, k.imm_u32(p))
            v = k.load_shared(off, 4, 32, base=0, align=16)
            k.store_global(k.iadd(dst, k.u2u64(off)), v, align=16)
        with k.if_(k.ieq(tid, k.imm_u32(999))):
            k.store_shared(z, k.var_load(acc_v), base=tile_bytes + 64, align=4)

    with k.if_(k.ieq(tid, k.imm_u32(999))):
        k.store_shared(z, dst, base=tile_bytes + 128, align=8)
        k.store_shared(z, src, base=tile_bytes + 136, align=8)
        k.store_shared(z, smem_off, base=tile_bytes + 144, align=8)
        k.store_shared(z, nbytes, base=tile_bytes + 152, align=4)
        if pad_u32 is not None:
            k.store_shared(z, pad_u32, base=tile_bytes + 156, align=4)

    ck = k.compile(dump_asm=True)
    ur_map: dict[int, int] = {}
    for l in ck.asm.splitlines():
        if "ldc.b32" in l and "ur" in l:
            toks = l.split()
            ur_n = int(toks[0].replace("ur", ""))
            off_s = l.split("+")[1].split("]")[0]
            ur_map[int(off_s, 16)] = ur_n
    tma_cfg = {
        "ur_zero": ur_map[0x10],
        "ur_gs_dst": ur_map[0x00],
        "ur_gs_src": ur_map[0x10],
        "ur_gs_nb": ur_map[0x18],
        "ur_sg_dst": ur_map[0x10],
        "ur_sg_src": ur_map[0x08],
        "ur_sg_nb": ur_map[0x18],
    }
    st = apply_sass_opts(ck, tma=tma_cfg)
    assert st.tma_patched >= 3, f"{ck.name}: expected >=3 TMA ops, got {st.tma_patched}"
    if not dump_asm:
        ck.asm = ""
    return ck


# =============================================================================
# 14. Dual-Issue Register-Double-Buffered FP32 SGEMM (128x128x16 + LDGSTS B)
# =============================================================================

def build_sgemm_fp32_reg_dbuf(reuse: bool = True, dump_asm: bool = False) -> CompiledKernel:
    """Register-double-buffered 128x128x16 FP32 SGEMM with overlapped LDS.128 prefetch + .reuse.

    Prefetches (a_nxt, b_nxt) into a second register bank while executing the 64 FFMA outer-product
    of (a_cur, b_cur) — hides SMEM latency and feeds Blackwell's dual-issue FP32 FMA pipes!
    """
    BM, BN, BK = 128, 128, 16
    AS_STRIDE = 132
    B_SMEM_OFF = BK * AS_STRIDE * 4  # 8448 B
    STAGE_BYTES = B_SMEM_OFF + BK * BN * 4  # 16640 B
    SMEM_BYTES = STAGE_BYTES * 2  # 33280 B

    k = NIRKernel("sgemm_fp32_reg_dbuf_128x128x16", local_size=(256, 1, 1), smem_bytes=SMEM_BYTES)
    A_ptr = k.load_arg_u64(0x00)
    B_ptr = k.load_arg_u64(0x08)
    C_ptr = k.load_arg_u64(0x10)
    M_u32 = k.load_arg_u32(0x18)
    N_u32 = k.load_arg_u32(0x1C)
    K_u32 = k.load_arg_u32(0x20)

    bx, by = _l2_swizzle_2d(k, k.ushr(M_u32, k.imm_u32(7)), k.ushr(N_u32, k.imm_u32(7)))
    tid = k.channel(k.local_invocation_id(), 0)
    tx = k.iand(tid, k.imm_u32(15))
    ty = k.ushr(tid, k.imm_u32(4))

    row_base = k.ishl(by, k.imm_u32(7))
    col_base = k.ishl(bx, k.imm_u32(7))

    ld_a_row0 = k.ushr(tid, k.imm_u32(2))
    ld_a_row1 = k.iadd(ld_a_row0, k.imm_u32(64))
    ld_a_k4 = k.ishl(k.iand(tid, k.imm_u32(3)), k.imm_u32(2))
    ld_b_k0 = k.ushr(tid, k.imm_u32(5))
    ld_b_n4 = k.ishl(k.iand(tid, k.imm_u32(31)), k.imm_u32(2))

    K_bytes = k.u2u64(k.ishl(K_u32, k.imm_u32(2)))
    N_bytes = k.u2u64(k.ishl(N_u32, k.imm_u32(2)))
    N8_bytes = k.ishl(N_bytes, k.imm_u32(3))

    a_gptr0 = k.iadd(A_ptr, k.iadd(k.imul(k.u2u64(k.iadd(row_base, ld_a_row0)), K_bytes), k.u2u64(k.ishl(ld_a_k4, k.imm_u32(2)))))
    a_gptr1 = k.iadd(A_ptr, k.iadd(k.imul(k.u2u64(k.iadd(row_base, ld_a_row1)), K_bytes), k.u2u64(k.ishl(ld_a_k4, k.imm_u32(2)))))
    b_gptr0 = k.iadd(B_ptr, k.iadd(k.imul(k.u2u64(ld_b_k0), N_bytes), k.u2u64(k.ishl(k.iadd(col_base, ld_b_n4), k.imm_u32(2)))))
    b_gptr1 = k.iadd(b_gptr0, N8_bytes)

    a_st_base0 = k.iadd(k.imul(ld_a_k4, k.imm_u32(AS_STRIDE * 4)), k.ishl(ld_a_row0, k.imm_u32(2)))
    a_st_base1 = k.iadd(a_st_base0, k.imm_u32(256))
    b_st_off0 = k.iadd(k.ishl(ld_b_k0, k.imm_u32(9)), k.ishl(ld_b_n4, k.imm_u32(2)))
    b_st_off1 = k.iadd(b_st_off0, k.imm_u32(8 * 512))

    a_ld_base = k.ishl(ty, k.imm_u32(4))
    b_ld_base = k.ishl(tx, k.imm_u32(4))

    acc = [[k.var("float", f"c_{i}_{j}") for j in range(8)] for i in range(8)]
    z0 = k.imm_f32(0.0)
    for i in range(8):
        for j in range(8):
            k.var_store(acc[i][j], z0)

    def load_gmem(k_u32):
        k_off_a = k.u2u64(k.ishl(k_u32, k.imm_u32(2)))
        k_off_b = k.imul(k.u2u64(k_u32), N_bytes)
        return (
            k.load_global(k.iadd(a_gptr0, k_off_a), 4, 32, align=16),
            k.load_global(k.iadd(a_gptr1, k_off_a), 4, 32, align=16),
            k.load_global(k.iadd(b_gptr0, k_off_b), 4, 32, align=16),
            k.load_global(k.iadd(b_gptr1, k_off_b), 4, 32, align=16),
        )

    def store_smem(vals, stage_base: int):
        va0, va1, vb0, vb1 = vals
        for c in range(4):
            k.store_shared(a_st_base0, k.channel(va0, c), base=stage_base + c * AS_STRIDE * 4, align=4)
            k.store_shared(a_st_base1, k.channel(va1, c), base=stage_base + c * AS_STRIDE * 4, align=4)
        k.store_shared(b_st_off0, vb0, base=stage_base + B_SMEM_OFF, align=16)
        k.store_shared(b_st_off1, vb1, base=stage_base + B_SMEM_OFF, align=16)

    def load_frag(stage_base: int, ks: int):
        a_off = stage_base + ks * AS_STRIDE * 4
        b_off = stage_base + B_SMEM_OFF + ks * 512
        a0 = k.load_shared(a_ld_base, 4, 32, base=a_off, align=16)
        a1 = k.load_shared(a_ld_base, 4, 32, base=a_off + 256, align=16)
        b0 = k.load_shared(b_ld_base, 4, 32, base=b_off, align=16)
        b1 = k.load_shared(b_ld_base, 4, 32, base=b_off + 256, align=16)
        av = [k.channel(a0, r) for r in range(4)] + [k.channel(a1, r) for r in range(4)]
        bv = [k.channel(b0, c) for c in range(4)] + [k.channel(b1, c) for c in range(4)]
        return av, bv

    def compute_stage(stage_base: int):
        av_cur, bv_cur = load_frag(stage_base, 0)
        for ks in range(BK):
            av_nxt, bv_nxt = load_frag(stage_base, ks + 1) if ks + 1 < BK else (None, None)
            # Interleaved 2x2 serpentine order maximizes .reuse cache hits on both A and B!
            for i in range(8):
                ai = av_cur[i]
                js = range(8) if (i & 1) == 0 else range(7, -1, -1)
                for j in js:
                    k.var_store(acc[i][j], k.ffma(ai, bv_cur[j], k.var_load(acc[i][j])))
            if av_nxt is not None:
                av_cur, bv_cur = av_nxt, bv_nxt

    store_smem(load_gmem(k.imm_u32(0)), 0)
    k.barrier()
    kv = k.var("uint", "k_idx")
    k.var_store(kv, k.imm_u32(BK))
    k_limit = k.isub(K_u32, k.imm_u32(BK))
    with k.loop():
        kk = k.var_load(kv)
        with k.if_(k.uge(kk, k_limit)):
            k.break_()
        v1 = load_gmem(kk)
        compute_stage(0)
        store_smem(v1, STAGE_BYTES)
        k.barrier()
        v0 = load_gmem(k.iadd(kk, k.imm_u32(BK)))
        compute_stage(STAGE_BYTES)
        store_smem(v0, 0)
        k.barrier()
        k.var_store(kv, k.iadd(kk, k.imm_u32(BK * 2)))
    vl = load_gmem(k_limit)
    compute_stage(0)
    store_smem(vl, STAGE_BYTES)
    k.barrier()
    compute_stage(STAGE_BYTES)

    col0_bytes = k.u2u64(k.ishl(k.iadd(col_base, k.ishl(tx, k.imm_u32(2))), k.imm_u32(2)))
    col1_bytes = k.iadd(col0_bytes, k.imm_u64(256))
    for sub_m in range(2):
        m_off = k.iadd(row_base, k.iadd(k.ishl(ty, k.imm_u32(2)), k.imm_u32(sub_m * 64)))
        for r in range(4):
            row_bytes = k.imul(k.u2u64(k.iadd(m_off, k.imm_u32(r))), N_bytes)
            ri = sub_m * 4 + r
            v0 = k.vec([k.var_load(acc[ri][j]) for j in range(4)])
            v1 = k.vec([k.var_load(acc[ri][4 + j]) for j in range(4)])
            k.store_global(k.iadd(C_ptr, k.iadd(row_bytes, col0_bytes)), v0, align=16)
            k.store_global(k.iadd(C_ptr, k.iadd(row_bytes, col1_bytes)), v1, align=16)

    ck = k.compile(dump_asm=dump_asm)
    if reuse:
        apply_sass_opts(ck, reuse=True)
    return ck


# =============================================================================
# 15. Native GPU-Side Blackwell 12-Wide Quantized BLAS Builder (GR0 -> TTU!)
# =============================================================================

def build_gpu_blas_builder_kernel(dump_asm: bool = False) -> CompiledKernel:
    """Build a complete Blackwell sm_120 12-wide quantized triangle BLAS 100% on GPU (GR0).

    Supports 1..1728 triangles per BLAS (1..3 levels: 1 root -> up to 12 mid -> up to 144 leaves),
    launched as a single 256-thread CTA (`grid=(1,1,1), block=(256,1,1)`).
    Writes:
      - 128-byte uncompressed IEEE-754 float32 triangle leaf blocks at `blas_va + leaf_base`
      - 128-byte 12-wide quantized leaf-holder, mid, and root BVH nodes at `blas_va + 0x380`
      - Blackwell BLAS header (`0x000..0x0DF`, including self VA at `0x0D0`) + root AABB at `0x180`
      - Root bounds `(bmin.xyz, bmax.xyz)` to `out_bounds_va` (24 bytes) for immediate TLAS build.

    Constant buffer args:
      0x00 (u64): tris_va        (float32[N, 3, 3] input triangles in VRAM)
      0x08 (u64): blas_va        (pre-zeroed VRAM output buffer of `gpu_blas_layout(N)["tot_size"]` B)
      0x10 (u64): out_bounds_va  (float32[6] output root bmin.xyz, bmax.xyz)
      0x18 (u32): n_tris         (1 .. 1728)
      0x1C (u32): num_leaves     (ceil(n_tris / 12))
      0x20 (u32): num_mid        (0 if num_leaves <= 12 else ceil(num_leaves / 12))
      0x24 (u32): has_root       (0 if num_leaves == 1 else 1)
      0x28 (u32): leaf_base      (0x380 + (has_root + num_mid + num_leaves) * 128)
      0x2C (u32): tot_size       (leaf_base + n_tris * 128)
    """
    # SMEM layout:
    #   0x0000 .. 0x0DFF (144 * 24 = 3456 B): leaf_aabb[144][6] float32 (bmin.xyz, bmax.xyz)
    #   0x0E00 .. 0x0F1F ( 12 * 24 =  288 B): mid_aabb[12][6]   float32
    MID_SMEM_OFF = 0x0E00
    SMEM_BYTES = 0x1000

    k = NIRKernel("gpu_blas_builder_sm120", local_size=(256, 1, 1), smem_bytes=SMEM_BYTES)

    tris_va = k.load_arg_u64(0x00)
    blas_va = k.load_arg_u64(0x08)
    bounds_va = k.load_arg_u64(0x10)
    n_tris = k.load_arg_u32(0x18)
    num_leaves = k.load_arg_u32(0x1C)
    num_mid = k.load_arg_u32(0x20)
    has_root = k.load_arg_u32(0x24)
    leaf_base = k.load_arg_u32(0x28)
    tot_size = k.load_arg_u32(0x2C)

    tid = k.channel(k.local_invocation_id(), 0)
    num_nodes = k.iadd(k.iadd(has_root, num_mid), num_leaves)
    leaf_node_start = k.iadd(has_root, num_mid)

    def quantize_axis_exp(span_f32):
        # Compute Blackwell node exponent byte e in [1..254] and inv_step = 2^(135 - e)
        # such that step = 2^(e - 135) >= max(span, 1e-6) / 255.0
        s = k.fmul(k.fmax(span_f32, k.imm_f32(1e-6)), k.imm_f32(1.0 / 255.0))
        be = k.iand(k.ushr(s, k.imm_u32(23)), k.imm_u32(0xFF))
        has_mant = k.ine(k.iand(s, k.imm_u32(0x7FFFFF)), k.imm_u32(0))
        ceil_exp = k.iadd(be, k.bcsel(has_mant, k.imm_u32(1), k.imm_u32(0)))
        e_raw = k.iadd(ceil_exp, k.imm_u32(8))
        e_clamped = k.bcsel(k.ult(e_raw, k.imm_u32(1)), k.imm_u32(1),
                    k.bcsel(k.uge(e_raw, k.imm_u32(255)), k.imm_u32(254), e_raw))
        # Special case tiny span <= 1e-7 -> e = 127
        e_final = k.bcsel(k.flt(span_f32, k.imm_f32(1e-7)), k.imm_u32(127), e_clamped)
        # inv_step = 2^(135 - e_final) -> biased exponent = (135 - e_final) + 127 = 262 - e_final
        inv_step = k.ishl(k.isub(k.imm_u32(262), e_final), k.imm_u32(23))
        return e_final, inv_step

    def quantize_bounds(nbmin_c, inv_step_c, cbmin_c, cbmax_c):
        # q0 = clamp(floor((cbmin - nbmin) * inv_step), 0, 255)
        # q1 = max(q0, clamp(ceil((cbmax - nbmin) * inv_step), 0, 255))
        f0 = k.fmin(k.fmax(k.fmul(k.fsub(cbmin_c, nbmin_c), inv_step_c), k.imm_f32(0.0)), k.imm_f32(255.0))
        q0 = k.f2i32(f0)
        f1 = k.fmin(k.fmax(k.fmul(k.fsub(cbmax_c, nbmin_c), inv_step_c), k.imm_f32(0.0)), k.imm_f32(255.0))
        ti1 = k.f2i32(f1)
        q1_raw = k.bcsel(k.flt(k.i2f32(ti1), f1), k.iadd(ti1, k.imm_u32(1)), ti1)
        q1_c = k.bcsel(k.uge(q1_raw, k.imm_u32(256)), k.imm_u32(255), q1_raw)
        q1 = k.bcsel(k.ult(q1_c, q0), q0, q1_c)
        return q0, q1

    def pack_child_u64(q0x, q1x, q0y, q1y, q0z, q1z, b6_imm: int, b7_imm: int):
        w0 = k.ior(q0x, k.ior(k.ishl(q1x, k.imm_u32(8)),
             k.ior(k.ishl(q0y, k.imm_u32(16)), k.ishl(q1y, k.imm_u32(24)))))
        w1 = k.ior(q0z, k.ior(k.ishl(q1z, k.imm_u32(8)),
             k.imm_u32((b6_imm << 16) | (b7_imm << 24))))
        return k.vec([w0, w1])

    # -------------------------------------------------------------------------
    # Pass 1: Parallel write of all 128-byte uncompressed float32 triangle leaves
    # -------------------------------------------------------------------------
    iv = k.var("uint", "tri_i")
    k.var_store(iv, tid)
    with k.loop():
        ti = k.var_load(iv)
        with k.if_(k.uge(ti, n_tris)):
            k.break_()
        src_p = k.iadd(tris_va, k.u2u64(k.imul(ti, k.imm_u32(36))))
        v0x = k.load_global(src_p, 1, 32, align=4)
        v0y = k.load_global(k.iadd(src_p, k.imm_u64(4)), 1, 32, align=4)
        v0z = k.load_global(k.iadd(src_p, k.imm_u64(8)), 1, 32, align=4)
        v1x = k.load_global(k.iadd(src_p, k.imm_u64(12)), 1, 32, align=4)
        v1y = k.load_global(k.iadd(src_p, k.imm_u64(16)), 1, 32, align=4)
        v1z = k.load_global(k.iadd(src_p, k.imm_u64(20)), 1, 32, align=4)
        v2x = k.load_global(k.iadd(src_p, k.imm_u64(24)), 1, 32, align=4)
        v2y = k.load_global(k.iadd(src_p, k.imm_u64(28)), 1, 32, align=4)
        v2z = k.load_global(k.iadd(src_p, k.imm_u64(32)), 1, 32, align=4)

        dst_p = k.iadd(blas_va, k.u2u64(k.iadd(leaf_base, k.ishl(ti, k.imm_u32(7)))))
        k.store_global(dst_p, k.vec([v0x, v0y, v0z, v1x]), align=16)
        k.store_global(k.iadd(dst_p, k.imm_u64(16)), k.vec([v1y, v1z, v2x, v2y]), align=16)
        k.store_global(k.iadd(dst_p, k.imm_u64(32)), v2z, align=4)
        # +0x78: tri_ref (prim_bits=28 -> exp=0 -> tri_ref = prim_id), +0x7C: 0x20007FFF
        k.store_global(k.iadd(dst_p, k.imm_u64(0x78)), k.vec([ti, k.imm_u32(0x20007FFF)]), align=8)
        k.var_store(iv, k.iadd(ti, k.imm_u32(256)))

    # -------------------------------------------------------------------------
    # Pass 2: Parallel build of all leaf-holder 12-wide quantized BVH nodes
    #         (1 thread per leaf-holder node, tid < num_leaves <= 144)
    # -------------------------------------------------------------------------
    with k.if_(k.ult(tid, num_leaves)):
        t_start = k.imul(tid, k.imm_u32(12))
        rem = k.isub(n_tris, t_start)
        cnt = k.bcsel(k.ult(rem, k.imm_u32(12)), rem, k.imm_u32(12))

        nbmin_x = k.var("float", "lmin_x"); nbmin_y = k.var("float", "lmin_y"); nbmin_z = k.var("float", "lmin_z")
        nbmax_x = k.var("float", "lmax_x"); nbmax_y = k.var("float", "lmax_y"); nbmax_z = k.var("float", "lmax_z")
        k.var_store(nbmin_x, k.imm_f32(1e30)); k.var_store(nbmin_y, k.imm_f32(1e30)); k.var_store(nbmin_z, k.imm_f32(1e30))
        k.var_store(nbmax_x, k.imm_f32(-1e30)); k.var_store(nbmax_y, k.imm_f32(-1e30)); k.var_store(nbmax_z, k.imm_f32(-1e30))

        # Reduce AABB across this leaf-holder's up to 12 triangles
        ci_v = k.var("uint", "lci")
        k.var_store(ci_v, k.imm_u32(0))
        with k.loop():
            ci = k.var_load(ci_v)
            with k.if_(k.uge(ci, cnt)):
                k.break_()
            tp = k.iadd(tris_va, k.u2u64(k.imul(k.iadd(t_start, ci), k.imm_u32(36))))
            x0 = k.load_global(tp, 1, 32, align=4)
            y0 = k.load_global(k.iadd(tp, k.imm_u64(4)), 1, 32, align=4)
            z0 = k.load_global(k.iadd(tp, k.imm_u64(8)), 1, 32, align=4)
            x1 = k.load_global(k.iadd(tp, k.imm_u64(12)), 1, 32, align=4)
            y1 = k.load_global(k.iadd(tp, k.imm_u64(16)), 1, 32, align=4)
            z1 = k.load_global(k.iadd(tp, k.imm_u64(20)), 1, 32, align=4)
            x2 = k.load_global(k.iadd(tp, k.imm_u64(24)), 1, 32, align=4)
            y2 = k.load_global(k.iadd(tp, k.imm_u64(28)), 1, 32, align=4)
            z2 = k.load_global(k.iadd(tp, k.imm_u64(32)), 1, 32, align=4)
            tx0 = k.fmin(x0, k.fmin(x1, x2)); tx1 = k.fmax(x0, k.fmax(x1, x2))
            ty0 = k.fmin(y0, k.fmin(y1, y2)); ty1 = k.fmax(y0, k.fmax(y1, y2))
            tz0 = k.fmin(z0, k.fmin(z1, z2)); tz1 = k.fmax(z0, k.fmax(z1, z2))
            k.var_store(nbmin_x, k.fmin(k.var_load(nbmin_x), tx0))
            k.var_store(nbmin_y, k.fmin(k.var_load(nbmin_y), ty0))
            k.var_store(nbmin_z, k.fmin(k.var_load(nbmin_z), tz0))
            k.var_store(nbmax_x, k.fmax(k.var_load(nbmax_x), tx1))
            k.var_store(nbmax_y, k.fmax(k.var_load(nbmax_y), ty1))
            k.var_store(nbmax_z, k.fmax(k.var_load(nbmax_z), tz1))
            k.var_store(ci_v, k.iadd(ci, k.imm_u32(1)))

        lx0 = k.var_load(nbmin_x); ly0 = k.var_load(nbmin_y); lz0 = k.var_load(nbmin_z)
        lx1 = k.var_load(nbmax_x); ly1 = k.var_load(nbmax_y); lz1 = k.var_load(nbmax_z)

        # Store leaf-holder AABB to SMEM for upper levels
        s_off = k.imul(tid, k.imm_u32(24))
        k.store_shared(s_off, k.vec([lx0, ly0]), base=0, align=8)
        k.store_shared(k.iadd(s_off, k.imm_u32(8)), k.vec([lz0, lx1]), base=0, align=8)
        k.store_shared(k.iadd(s_off, k.imm_u32(16)), k.vec([ly1, lz1]), base=0, align=8)

        ex, isx = quantize_axis_exp(k.fsub(lx1, lx0))
        ey, isy = quantize_axis_exp(k.fsub(ly1, ly0))
        ez, isz = quantize_axis_exp(k.fsub(lz1, lz0))
        hdr = k.ior(k.imm_u32(0x60), k.ior(k.ishl(ex, k.imm_u32(8)),
              k.ior(k.ishl(ey, k.imm_u32(16)), k.ishl(ez, k.imm_u32(24)))))

        ni = k.iadd(leaf_node_start, tid)
        node_off = k.iadd(k.imm_u32(0x380), k.ishl(ni, k.imm_u32(7)))
        node_va = k.iadd(blas_va, k.u2u64(node_off))
        leaf_byte_off = k.isub(k.iadd(leaf_base, k.ishl(t_start, k.imm_u32(7))), node_off)

        # Parent index & slot_in_parent
        is_single = k.ieq(has_root, k.imm_u32(0))
        has_mid = k.ine(num_mid, k.imm_u32(0))
        p_idx = k.bcsel(is_single, k.imm_u32(0),
                k.bcsel(has_mid, k.iadd(k.imm_u32(1), k.udiv(tid, k.imm_u32(12))), k.imm_u32(0)))
        slot_p = k.bcsel(is_single, k.imm_u32(0xF),
                 k.bcsel(has_mid, k.umod(tid, k.imm_u32(12)), tid))
        parent_rel = k.bcsel(is_single, k.imm_u32(0), k.isub(p_idx, ni))
        slot_word = k.ishl(slot_p, k.imm_u32(28))

        k.store_global(node_va, k.vec([hdr, lx0, ly0, lz0]), align=16)
        k.store_global(k.iadd(node_va, k.imm_u64(16)), k.vec([leaf_byte_off, slot_word, parent_rel, k.imm_u32(1)]), align=16)

        # Write quantized child AABB slots (+0x20 + ci*8, child_type = 0x01)
        k.var_store(ci_v, k.imm_u32(0))
        with k.loop():
            ci = k.var_load(ci_v)
            with k.if_(k.uge(ci, cnt)):
                k.break_()
            tp = k.iadd(tris_va, k.u2u64(k.imul(k.iadd(t_start, ci), k.imm_u32(36))))
            x0 = k.load_global(tp, 1, 32, align=4)
            y0 = k.load_global(k.iadd(tp, k.imm_u64(4)), 1, 32, align=4)
            z0 = k.load_global(k.iadd(tp, k.imm_u64(8)), 1, 32, align=4)
            x1 = k.load_global(k.iadd(tp, k.imm_u64(12)), 1, 32, align=4)
            y1 = k.load_global(k.iadd(tp, k.imm_u64(16)), 1, 32, align=4)
            z1 = k.load_global(k.iadd(tp, k.imm_u64(20)), 1, 32, align=4)
            x2 = k.load_global(k.iadd(tp, k.imm_u64(24)), 1, 32, align=4)
            y2 = k.load_global(k.iadd(tp, k.imm_u64(28)), 1, 32, align=4)
            z2 = k.load_global(k.iadd(tp, k.imm_u64(32)), 1, 32, align=4)
            q0x, q1x = quantize_bounds(lx0, isx, k.fmin(x0, k.fmin(x1, x2)), k.fmax(x0, k.fmax(x1, x2)))
            q0y, q1y = quantize_bounds(ly0, isy, k.fmin(y0, k.fmin(y1, y2)), k.fmax(y0, k.fmax(y1, y2)))
            q0z, q1z = quantize_bounds(lz0, isz, k.fmin(z0, k.fmin(z1, z2)), k.fmax(z0, k.fmax(z1, z2)))
            ch_val = pack_child_u64(q0x, q1x, q0y, q1y, q0z, q1z, 0xFF, 0x01)
            k.store_global(k.iadd(node_va, k.u2u64(k.iadd(k.imm_u32(0x20), k.ishl(ci, k.imm_u32(3))))), ch_val, align=8)
            k.var_store(ci_v, k.iadd(ci, k.imm_u32(1)))

    k.barrier()

    # -------------------------------------------------------------------------
    # Pass 3: Optional mid-level internal nodes (if num_mid > 0, tid < num_mid)
    # -------------------------------------------------------------------------
    with k.if_(k.ult(tid, num_mid)):
        c_start = k.imul(tid, k.imm_u32(12))
        rem = k.isub(num_leaves, c_start)
        cnt = k.bcsel(k.ult(rem, k.imm_u32(12)), rem, k.imm_u32(12))

        mbmin_x = k.var("float", "mmin_x"); mbmin_y = k.var("float", "mmin_y"); mbmin_z = k.var("float", "mmin_z")
        mbmax_x = k.var("float", "mmax_x"); mbmax_y = k.var("float", "mmax_y"); mbmax_z = k.var("float", "mmax_z")
        k.var_store(mbmin_x, k.imm_f32(1e30)); k.var_store(mbmin_y, k.imm_f32(1e30)); k.var_store(mbmin_z, k.imm_f32(1e30))
        k.var_store(mbmax_x, k.imm_f32(-1e30)); k.var_store(mbmax_y, k.imm_f32(-1e30)); k.var_store(mbmax_z, k.imm_f32(-1e30))

        ci_v = k.var("uint", "mci")
        k.var_store(ci_v, k.imm_u32(0))
        with k.loop():
            ci = k.var_load(ci_v)
            with k.if_(k.uge(ci, cnt)):
                k.break_()
            so = k.imul(k.iadd(c_start, ci), k.imm_u32(24))
            p0 = k.load_shared(so, 2, 32, base=0, align=8)
            p1 = k.load_shared(k.iadd(so, k.imm_u32(8)), 2, 32, base=0, align=8)
            p2 = k.load_shared(k.iadd(so, k.imm_u32(16)), 2, 32, base=0, align=8)
            k.var_store(mbmin_x, k.fmin(k.var_load(mbmin_x), k.channel(p0, 0)))
            k.var_store(mbmin_y, k.fmin(k.var_load(mbmin_y), k.channel(p0, 1)))
            k.var_store(mbmin_z, k.fmin(k.var_load(mbmin_z), k.channel(p1, 0)))
            k.var_store(mbmax_x, k.fmax(k.var_load(mbmax_x), k.channel(p1, 1)))
            k.var_store(mbmax_y, k.fmax(k.var_load(mbmax_y), k.channel(p2, 0)))
            k.var_store(mbmax_z, k.fmax(k.var_load(mbmax_z), k.channel(p2, 1)))
            k.var_store(ci_v, k.iadd(ci, k.imm_u32(1)))

        mx0 = k.var_load(mbmin_x); my0 = k.var_load(mbmin_y); mz0 = k.var_load(mbmin_z)
        mx1 = k.var_load(mbmax_x); my1 = k.var_load(mbmax_y); mz1 = k.var_load(mbmax_z)

        ms_off = k.imul(tid, k.imm_u32(24))
        k.store_shared(ms_off, k.vec([mx0, my0]), base=MID_SMEM_OFF, align=8)
        k.store_shared(k.iadd(ms_off, k.imm_u32(8)), k.vec([mz0, mx1]), base=MID_SMEM_OFF, align=8)
        k.store_shared(k.iadd(ms_off, k.imm_u32(16)), k.vec([my1, mz1]), base=MID_SMEM_OFF, align=8)

        ex, isx = quantize_axis_exp(k.fsub(mx1, mx0))
        ey, isy = quantize_axis_exp(k.fsub(my1, my0))
        ez, isz = quantize_axis_exp(k.fsub(mz1, mz0))
        hdr = k.ior(k.imm_u32(0x60), k.ior(k.ishl(ex, k.imm_u32(8)),
              k.ior(k.ishl(ey, k.imm_u32(16)), k.ishl(ez, k.imm_u32(24)))))

        ni = k.iadd(k.imm_u32(1), tid)
        node_va = k.iadd(blas_va, k.u2u64(k.iadd(k.imm_u32(0x380), k.ishl(ni, k.imm_u32(7)))))
        parent_rel = k.isub(k.imm_u32(0), ni)
        first_ch_rel = k.isub(k.iadd(leaf_node_start, c_start), ni)
        slot_word = k.ishl(tid, k.imm_u32(28))

        k.store_global(node_va, k.vec([hdr, mx0, my0, mz0]), align=16)
        k.store_global(k.iadd(node_va, k.imm_u64(16)), k.vec([k.imm_u32(0), slot_word, parent_rel, first_ch_rel]), align=16)

        k.var_store(ci_v, k.imm_u32(0))
        with k.loop():
            ci = k.var_load(ci_v)
            with k.if_(k.uge(ci, cnt)):
                k.break_()
            so = k.imul(k.iadd(c_start, ci), k.imm_u32(24))
            p0 = k.load_shared(so, 2, 32, base=0, align=8)
            p1 = k.load_shared(k.iadd(so, k.imm_u32(8)), 2, 32, base=0, align=8)
            p2 = k.load_shared(k.iadd(so, k.imm_u32(16)), 2, 32, base=0, align=8)
            q0x, q1x = quantize_bounds(mx0, isx, k.channel(p0, 0), k.channel(p1, 1))
            q0y, q1y = quantize_bounds(my0, isy, k.channel(p0, 1), k.channel(p2, 0))
            q0z, q1z = quantize_bounds(mz0, isz, k.channel(p1, 0), k.channel(p2, 1))
            ch_val = pack_child_u64(q0x, q1x, q0y, q1y, q0z, q1z, 0xFF, 0x00)
            k.store_global(k.iadd(node_va, k.u2u64(k.iadd(k.imm_u32(0x20), k.ishl(ci, k.imm_u32(3))))), ch_val, align=8)
            k.var_store(ci_v, k.iadd(ci, k.imm_u32(1)))

    k.barrier()

    # -------------------------------------------------------------------------
    # Pass 4: Thread 0 builds root node (if has_root==1) + BLAS header + AABB
    # -------------------------------------------------------------------------
    with k.if_(k.ieq(tid, k.imm_u32(0))):
        rbmin_x = k.var("float", "rmin_x"); rbmin_y = k.var("float", "rmin_y"); rbmin_z = k.var("float", "rmin_z")
        rbmax_x = k.var("float", "rmax_x"); rbmax_y = k.var("float", "rmax_y"); rbmax_z = k.var("float", "rmax_z")

        with k.if_(k.ieq(has_root, k.imm_u32(0))):
            # Single leaf-holder IS the root node; copy its bounds from SMEM[0]
            p0 = k.load_shared(k.imm_u32(0), 2, 32, base=0, align=8)
            p1 = k.load_shared(k.imm_u32(8), 2, 32, base=0, align=8)
            p2 = k.load_shared(k.imm_u32(16), 2, 32, base=0, align=8)
            k.var_store(rbmin_x, k.channel(p0, 0)); k.var_store(rbmin_y, k.channel(p0, 1)); k.var_store(rbmin_z, k.channel(p1, 0))
            k.var_store(rbmax_x, k.channel(p1, 1)); k.var_store(rbmax_y, k.channel(p2, 0)); k.var_store(rbmax_z, k.channel(p2, 1))
        with k.if_(k.ine(has_root, k.imm_u32(0))):
            k.var_store(rbmin_x, k.imm_f32(1e30)); k.var_store(rbmin_y, k.imm_f32(1e30)); k.var_store(rbmin_z, k.imm_f32(1e30))
            k.var_store(rbmax_x, k.imm_f32(-1e30)); k.var_store(rbmax_y, k.imm_f32(-1e30)); k.var_store(rbmax_z, k.imm_f32(-1e30))
            use_mid = k.ine(num_mid, k.imm_u32(0))
            r_cnt = k.bcsel(use_mid, num_mid, num_leaves)
            s_base = k.bcsel(use_mid, k.imm_u32(MID_SMEM_OFF), k.imm_u32(0))

            ci_v = k.var("uint", "rci")
            k.var_store(ci_v, k.imm_u32(0))
            with k.loop():
                ci = k.var_load(ci_v)
                with k.if_(k.uge(ci, r_cnt)):
                    k.break_()
                so = k.iadd(s_base, k.imul(ci, k.imm_u32(24)))
                p0 = k.load_shared(so, 2, 32, base=0, align=8)
                p1 = k.load_shared(k.iadd(so, k.imm_u32(8)), 2, 32, base=0, align=8)
                p2 = k.load_shared(k.iadd(so, k.imm_u32(16)), 2, 32, base=0, align=8)
                k.var_store(rbmin_x, k.fmin(k.var_load(rbmin_x), k.channel(p0, 0)))
                k.var_store(rbmin_y, k.fmin(k.var_load(rbmin_y), k.channel(p0, 1)))
                k.var_store(rbmin_z, k.fmin(k.var_load(rbmin_z), k.channel(p1, 0)))
                k.var_store(rbmax_x, k.fmax(k.var_load(rbmax_x), k.channel(p1, 1)))
                k.var_store(rbmax_y, k.fmax(k.var_load(rbmax_y), k.channel(p2, 0)))
                k.var_store(rbmax_z, k.fmax(k.var_load(rbmax_z), k.channel(p2, 1)))
                k.var_store(ci_v, k.iadd(ci, k.imm_u32(1)))

            rx0 = k.var_load(rbmin_x); ry0 = k.var_load(rbmin_y); rz0 = k.var_load(rbmin_z)
            rx1 = k.var_load(rbmax_x); ry1 = k.var_load(rbmax_y); rz1 = k.var_load(rbmax_z)
            ex, isx = quantize_axis_exp(k.fsub(rx1, rx0))
            ey, isy = quantize_axis_exp(k.fsub(ry1, ry0))
            ez, isz = quantize_axis_exp(k.fsub(rz1, rz0))
            hdr = k.ior(k.imm_u32(0x60), k.ior(k.ishl(ex, k.imm_u32(8)),
                  k.ior(k.ishl(ey, k.imm_u32(16)), k.ishl(ez, k.imm_u32(24)))))
            root_va = k.iadd(blas_va, k.imm_u64(0x380))
            k.store_global(root_va, k.vec([hdr, rx0, ry0, rz0]), align=16)
            k.store_global(k.iadd(root_va, k.imm_u64(16)),
                           k.vec([k.imm_u32(0), k.imm_u32(0xF0000000), k.imm_u32(0), k.imm_u32(1)]), align=16)

            k.var_store(ci_v, k.imm_u32(0))
            with k.loop():
                ci = k.var_load(ci_v)
                with k.if_(k.uge(ci, r_cnt)):
                    k.break_()
                so = k.iadd(s_base, k.imul(ci, k.imm_u32(24)))
                p0 = k.load_shared(so, 2, 32, base=0, align=8)
                p1 = k.load_shared(k.iadd(so, k.imm_u32(8)), 2, 32, base=0, align=8)
                p2 = k.load_shared(k.iadd(so, k.imm_u32(16)), 2, 32, base=0, align=8)
                q0x, q1x = quantize_bounds(rx0, isx, k.channel(p0, 0), k.channel(p1, 1))
                q0y, q1y = quantize_bounds(ry0, isy, k.channel(p0, 1), k.channel(p2, 0))
                q0z, q1z = quantize_bounds(rz0, isz, k.channel(p1, 0), k.channel(p2, 1))
                ch_val = pack_child_u64(q0x, q1x, q0y, q1y, q0z, q1z, 0xFF, 0x00)
                k.store_global(k.iadd(root_va, k.u2u64(k.iadd(k.imm_u32(0x20), k.ishl(ci, k.imm_u32(3))))), ch_val, align=8)
                k.var_store(ci_v, k.iadd(ci, k.imm_u32(1)))

        # Write BLAS header + self VA at +0x0D0 + root AABB record at +0x180
        k.store_global(blas_va, k.vec([k.imm_u32(0x00080003), k.imm_u32(0), tot_size, k.imm_u32(0)]), align=16)
        k.store_global(k.iadd(blas_va, k.imm_u64(0x010)), leaf_base, align=4)
        k.store_global(k.iadd(blas_va, k.imm_u64(0x020)), k.imm_u32(0x380), align=4)
        k.store_global(k.iadd(blas_va, k.imm_u64(0x048)), k.imm_u32(0x180), align=4)
        k.store_global(k.iadd(blas_va, k.imm_u64(0x058)), num_nodes, align=4)
        k.store_global(k.iadd(blas_va, k.imm_u64(0x068)), n_tris, align=4)
        k.store_global(k.iadd(blas_va, k.imm_u64(0x074)), n_tris, align=4)
        k.store_global(k.iadd(blas_va, k.imm_u64(0x078)), k.imm_u32(1), align=4)
        k.store_global(k.iadd(blas_va, k.imm_u64(0x07C)), k.imm_u32(1), align=4)
        k.store_global(k.iadd(blas_va, k.imm_u64(0x0D0)), blas_va, align=8)

        rx0 = k.var_load(rbmin_x); ry0 = k.var_load(rbmin_y); rz0 = k.var_load(rbmin_z)
        rx1 = k.var_load(rbmax_x); ry1 = k.var_load(rbmax_y); rz1 = k.var_load(rbmax_z)
        sx = k.fdiv(k.imm_f32(8.0), k.fmax(k.fsub(rx1, rx0), k.imm_f32(1e-6)))
        sy = k.fdiv(k.imm_f32(8.0), k.fmax(k.fsub(ry1, ry0), k.imm_f32(1e-6)))
        sz = k.fdiv(k.imm_f32(8.0), k.fmax(k.fsub(rz1, rz0), k.imm_f32(1e-6)))
        k.store_global(k.iadd(blas_va, k.imm_u64(0x180)), k.vec([k.imm_u32(5), k.imm_u32(0), sx, rx0]), align=16)
        k.store_global(k.iadd(blas_va, k.imm_u64(0x190)), k.vec([sy, ry0, sz, rz0]), align=16)

        k.store_global(bounds_va, k.vec([rx0, ry0, rz0, rx1]), align=16)
        k.store_global(k.iadd(bounds_va, k.imm_u64(16)), k.vec([ry1, rz1]), align=8)

    return k.compile(dump_asm=dump_asm)


# =============================================================================
# 16. 4th-Gen RT Core (sm_120 TTU) Any-Hit Continuation & Procedural AABB Shaders
# =============================================================================

def _ttu_pair_swap(k: NIRKernel, v):
    """Swap 64-bit pair order (q38/3c/3d output -> cont10/18/19 input) per sm_120 TTU spec."""
    return k.vec([k.channel(v, 2), k.channel(v, 3), k.channel(v, 0), k.channel(v, 1)])


def _ttu_decode_prim(k: NIRKernel, tri_ref):
    """Decode Blackwell sm_120 packed triangle_ref -> primitive index."""
    is_direct = k.ult(tri_ref, k.imm_u32(0xA0000000))
    exp = k.ushr(tri_ref, k.imm_u32(29))
    split = k.isub(k.imm_u32(28), k.ishl(exp, k.imm_u32(2)))
    high_mask = k.ishl(k.imm_u32(0xFFFFFFFF), split)
    direct_prim = k.iand(tri_ref, k.ixor(high_mask, k.imm_u32(0xFFFFFFFF)))
    return k.bcsel(is_direct, direct_prim, k.iand(tri_ref, k.imm_u32(0xFF)))


def build_rt_anyhit_kernel(dump_asm: bool = False) -> CompiledKernel:
    """Blackwell sm_120 4th-Gen RT Core Any-Hit Ray Query with Hardware TTU Continuation Loop.

    Forces all triangles non-opaque (`opacity = 0x02` -> ForceNonOpaque) so every triangle
    intersection surfaces to the shader. Triangles with `prim_id < cutout_prim_limit` undergo
    a procedural alpha-cutout hole test in barycentric coordinates `(u, v)`:
      - Rejects hits where `(u - hole_u)^2 + (v - hole_v)^2 < hole_r2`
      - Accepts all other hits (shrinking `tmax` for hardware pruning)
      - Resumes hardware TTU traversal via `emit_ttu_nir_bundle(..., resume=True)` + `pair_swap()`
        until hardware reports `EVENT_CLASS_DONE` or exhausted continuation!

    Constant buffer args:
      0x00 (u64): tlas_root_ptr (TLAS root VA | (1 << 60))
      0x08 (u64): rays_va       (float32[N, 8]: ox, oy, oz, tmin, dx, dy, dz, tmax)
      0x10 (u64): out_va        (uint32[N, 4]: hit_flag, f2u(best_t), best_prim, anyhit_evals)
      0x18 (u32): num_rays
      0x1C (u32): cutout_prim_limit (triangles with prim_id < limit have the cutout hole)
      0x20 (f32): hole_u        (barycentric hole center u)
      0x24 (f32): hole_v        (barycentric hole center v)
      0x28 (f32): hole_r2       (squared radius in barycentric space)
    """
    # 64 threads x 224 B/thread = 14336 B SMEM
    k = NIRKernel("rt_sm120_anyhit_loop", local_size=(64, 1, 1), smem_bytes=64 * 224)

    tlas_root = k.load_arg_u64(0x00)
    rays_va = k.load_arg_u64(0x08)
    out_va = k.load_arg_u64(0x10)
    num_rays = k.load_arg_u32(0x18)
    cutout_limit = k.load_arg_u32(0x1C)
    hole_u = k.load_arg_u32(0x20)
    hole_v = k.load_arg_u32(0x24)
    hole_r2 = k.load_arg_u32(0x28)

    wg = k.channel(k.workgroup_id(), 0)
    tid = k.channel(k.local_invocation_id(), 0)
    gid = k.iadd(k.imul(wg, k.imm_u32(64)), tid)
    active = k.ult(gid, num_rays)
    safe_gid = k.bcsel(active, gid, k.imm_u32(0))

    r_off = k.u2u64(k.ishl(safe_gid, k.imm_u32(5)))  # 32 bytes/ray
    r0 = k.load_global(k.iadd(rays_va, r_off), 4, 32, align=16)
    r1 = k.load_global(k.iadd(rays_va, k.iadd(r_off, k.imm_u64(16))), 4, 32, align=16)

    # ForceNonOpaque control words (opacity = 0x02, cull_mask = 0xFF)
    slot00 = k.vec([k.imm_u32(0xFF030207), k.imm_u32(0x50455402), k.imm_u32(0x00FF0000), k.imm_u32(0)])
    slot08 = k.vec([k.imm_u32(0xFF030407), k.imm_u32(0x50400402), k.imm_u32(0x00FF0000), k.imm_u32(0)])
    root_lo = k.u2u32(tlas_root)
    root_hi = k.u2u32(k.ushr(tlas_root, k.imm_u32(32)))
    root_q = k.vec([root_lo, root_hi, k.imm_u32(0), k.imm_u32(0)])

    # Initial hardware TTU transaction (resume=False)
    res0 = emit_ttu_nir_bundle(
        k, slot00, r0, r1, slot08, root_q, root_q, root_q,
        tid_u32=tid, scratch_smem_base=0, resume=False,
        outputs=("38", "3c", "3d", "32", "30"),
    )

    v38 = k.var("uvec4", "v38"); v3c = k.var("uvec4", "v3c"); v3d = k.var("uvec4", "v3d")
    v32 = k.var("uvec4", "v32"); v30 = k.var("uvec4", "v30")
    k.var_store(v38, res0["38"]); k.var_store(v3c, res0["3c"]); k.var_store(v3d, res0["3d"])
    k.var_store(v32, res0["32"]); k.var_store(v30, res0["30"])

    best_hit = k.var("uint", "best_hit"); k.var_store(best_hit, k.imm_u32(0))
    best_t = k.var("float", "best_t"); k.var_store(best_t, k.channel(r1, 3))
    best_prim = k.var("uint", "best_prim"); k.var_store(best_prim, k.imm_u32(0xFFFFFFFF))
    evals = k.var("uint", "evals"); k.var_store(evals, k.imm_u32(0))
    it_v = k.var("uint", "it"); k.var_store(it_v, k.imm_u32(0))

    dx = k.channel(r1, 0); dy = k.channel(r1, 1); dz = k.channel(r1, 2)

    with k.loop():
        it = k.var_load(it_v)
        c30 = k.var_load(v30)
        c38 = k.var_load(v38)
        desc = k.channel(c30, 1)
        cls = k.iand(desc, k.imm_u32(0xFE000000))
        empty_sent = k.iand(k.ieq(desc, k.imm_u32(0xFFFFFFFF)), k.ieq(k.channel(c38, 3), k.imm_u32(0)))
        is_done = k.ior(k.ieq(cls, k.imm_u32(0xE0000000)), empty_sent)
        with k.if_(k.ior(is_done, k.uge(it, k.imm_u32(64)))):
            k.break_()

        # Check triangle event (desc >= 0 signed, or EVENT_CLASS_TRI_EX == 0xA2000000)
        is_tri = k.ior(k.ige(desc, k.imm_u32(0)), k.ieq(cls, k.imm_u32(0xA2000000)))
        with k.if_(is_tri):
            k.var_store(evals, k.iadd(k.var_load(evals), k.imm_u32(1)))
            bary_u = k.fabs(k.channel(c30, 0))
            bary_v = desc
            prim_id = _ttu_decode_prim(k, k.channel(c30, 2))
            cand_t = k.iand(k.channel(c30, 3), k.imm_u32(0x7FFFFFFF))

            du = k.fsub(bary_u, hole_u)
            dv = k.fsub(bary_v, hole_v)
            dist2 = k.ffma(du, du, k.fmul(dv, dv))
            in_hole = k.iand(k.ult(prim_id, cutout_limit), k.flt(dist2, hole_r2))
            accept = k.iand(k.ieq(in_hole, k.imm_bool(False)), k.flt(cand_t, k.var_load(best_t)))
            with k.if_(accept):
                k.var_store(best_hit, k.imm_u32(1))
                k.var_store(best_t, cand_t)
                k.var_store(best_prim, prim_id)

        # Resume hardware TTU traversal with shrunk tmax and pair-swapped continuation state
        slot05_res = k.vec([dx, dy, dz, k.var_load(best_t)])
        res1 = emit_ttu_nir_bundle(
            k, slot00, r0, slot05_res, slot08,
            _ttu_pair_swap(k, c38),
            _ttu_pair_swap(k, k.var_load(v3c)),
            _ttu_pair_swap(k, k.var_load(v3d)),
            tid_u32=tid, scratch_smem_base=0, resume=True,
            outputs=("38", "3c", "3d", "32", "30"),
        )
        k.var_store(v38, res1["38"]); k.var_store(v3c, res1["3c"]); k.var_store(v3d, res1["3d"])
        k.var_store(v32, res1["32"]); k.var_store(v30, res1["30"])
        k.var_store(it_v, k.iadd(it, k.imm_u32(1)))

    with k.if_(active):
        o_off = k.u2u64(k.ishl(gid, k.imm_u32(4)))
        k.store_global(
            k.iadd(out_va, o_off),
            k.vec([k.var_load(best_hit), k.var_load(best_t), k.var_load(best_prim), k.var_load(evals)]),
            align=16,
        )

    ck = k.compile(dump_asm=dump_asm)
    apply_sass_opts(ck, ttu=True)
    return ck


def build_rt_aabb_sphere_kernel(dump_asm: bool = False) -> CompiledKernel:
    """Blackwell sm_120 4th-Gen RT Core Procedural AABB Ray-Sphere Intersection Shader.

    Traverses a hardware AABB BLAS (`build_blackwell_aabb_blas`) via sm_120 TTU continuation
    loops (`resume=True` + `pair_swap()`). When TTU surfaces `EVENT_CLASS_AABB` (`0xA0000000`):
      - Reconstructs the 49-bit AABB metadata GPU VA from `(tri_ref, flagged_t)` per Mesa MR !43624
      - Loads `prim_id` from the BLAS metadata record
      - Loads sphere `(cx, cy, cz, radius)` from `spheres_va[prim_id]`
      - Runs analytical ray-sphere intersection, shrinking `tmax` on closer hits
      - Resumes TTU traversal until `EVENT_CLASS_DONE`!

    Constant buffer args:
      0x00 (u64): tlas_root_ptr (TLAS root VA | (1 << 60))
      0x08 (u64): rays_va       (float32[N, 8]: ox, oy, oz, tmin, dx, dy, dz, tmax)
      0x10 (u64): spheres_va    (float32[M, 4]: cx, cy, cz, radius)
      0x18 (u64): out_va        (uint32[N, 4]: hit_flag, f2u(best_t), best_prim, aabb_evals)
      0x20 (u32): num_rays
    """
    k = NIRKernel("rt_sm120_aabb_spheres", local_size=(64, 1, 1), smem_bytes=64 * 224)

    tlas_root = k.load_arg_u64(0x00)
    rays_va = k.load_arg_u64(0x08)
    spheres_va = k.load_arg_u64(0x10)
    out_va = k.load_arg_u64(0x18)
    num_rays = k.load_arg_u32(0x20)

    wg = k.channel(k.workgroup_id(), 0)
    tid = k.channel(k.local_invocation_id(), 0)
    gid = k.iadd(k.imul(wg, k.imm_u32(64)), tid)
    active = k.ult(gid, num_rays)
    safe_gid = k.bcsel(active, gid, k.imm_u32(0))

    r_off = k.u2u64(k.ishl(safe_gid, k.imm_u32(5)))
    r0 = k.load_global(k.iadd(rays_va, r_off), 4, 32, align=16)
    r1 = k.load_global(k.iadd(rays_va, k.iadd(r_off, k.imm_u64(16))), 4, 32, align=16)

    ox = k.channel(r0, 0); oy = k.channel(r0, 1); oz = k.channel(r0, 2); tmin = k.channel(r0, 3)
    dx = k.channel(r1, 0); dy = k.channel(r1, 1); dz = k.channel(r1, 2)
    dir_len2 = k.ffma(dx, dx, k.ffma(dy, dy, k.fmul(dz, dz)))
    inv_a = k.fdiv(k.imm_f32(1.0), dir_len2)

    slot00 = k.vec([k.imm_u32(0xFF030207), k.imm_u32(0x50455400), k.imm_u32(0x00FF0000), k.imm_u32(0)])
    slot08 = k.vec([k.imm_u32(0xFF030407), k.imm_u32(0x50400400), k.imm_u32(0x00FF0000), k.imm_u32(0)])
    root_lo = k.u2u32(tlas_root)
    root_hi = k.u2u32(k.ushr(tlas_root, k.imm_u32(32)))
    root_q = k.vec([root_lo, root_hi, k.imm_u32(0), k.imm_u32(0)])

    res0 = emit_ttu_nir_bundle(
        k, slot00, r0, r1, slot08, root_q, root_q, root_q,
        tid_u32=tid, scratch_smem_base=0, resume=False,
        outputs=("38", "3c", "3d", "32", "30"),
    )

    v38 = k.var("uvec4", "v38"); v3c = k.var("uvec4", "v3c"); v3d = k.var("uvec4", "v3d")
    v32 = k.var("uvec4", "v32"); v30 = k.var("uvec4", "v30")
    k.var_store(v38, res0["38"]); k.var_store(v3c, res0["3c"]); k.var_store(v3d, res0["3d"])
    k.var_store(v32, res0["32"]); k.var_store(v30, res0["30"])

    best_hit = k.var("uint", "best_hit"); k.var_store(best_hit, k.imm_u32(0))
    best_t = k.var("float", "best_t"); k.var_store(best_t, k.channel(r1, 3))
    best_prim = k.var("uint", "best_prim"); k.var_store(best_prim, k.imm_u32(0xFFFFFFFF))
    evals = k.var("uint", "evals"); k.var_store(evals, k.imm_u32(0))
    it_v = k.var("uint", "it"); k.var_store(it_v, k.imm_u32(0))

    with k.loop():
        it = k.var_load(it_v)
        c30 = k.var_load(v30)
        c38 = k.var_load(v38)
        desc = k.channel(c30, 1)
        cls = k.iand(desc, k.imm_u32(0xFE000000))
        empty_sent = k.iand(k.ieq(desc, k.imm_u32(0xFFFFFFFF)), k.ieq(k.channel(c38, 3), k.imm_u32(0)))
        is_done = k.ior(k.ieq(cls, k.imm_u32(0xE0000000)), empty_sent)
        with k.if_(k.ior(is_done, k.uge(it, k.imm_u32(64)))):
            k.break_()

        is_aabb = k.iand(k.ieq(cls, k.imm_u32(0xA0000000)), k.ine(k.iand(desc, k.imm_u32(0x3F)), k.imm_u32(0)))
        with k.if_(is_aabb):
            k.var_store(evals, k.iadd(k.var_load(evals), k.imm_u32(1)))
            tri_ref = k.channel(c30, 2)
            flagged_t = k.channel(c30, 3)
            # Reconstruct 49-bit aligned AABB metadata GPU VA
            meta_lo = k.ishl(tri_ref, k.imm_u32(3))
            meta_hi = k.iand(
                k.ior(k.ishl(k.iand(flagged_t, k.imm_u32(0x7FFF)), k.imm_u32(3)),
                      k.ushr(tri_ref, k.imm_u32(29))),
                k.imm_u32(0x1FFFF),
            )
            meta_addr = k.ior(k.u2u64(meta_lo), k.ishl(k.u2u64(meta_hi), k.imm_u32(32)))
            prim_id = k.load_global(meta_addr, 1, 32, align=8)

            sp = k.load_global(k.iadd(spheres_va, k.u2u64(k.ishl(prim_id, k.imm_u32(4)))), 4, 32, align=16)
            ocx = k.fsub(ox, k.channel(sp, 0))
            ocy = k.fsub(oy, k.channel(sp, 1))
            ocz = k.fsub(oz, k.channel(sp, 2))
            rad = k.channel(sp, 3)

            half_b = k.ffma(ocx, dx, k.ffma(ocy, dy, k.fmul(ocz, dz)))
            c_term = k.fsub(k.ffma(ocx, ocx, k.ffma(ocy, ocy, k.fmul(ocz, ocz))), k.fmul(rad, rad))
            disc = k.fsub(k.fmul(half_b, half_b), k.fmul(dir_len2, c_term))
            with k.if_(k.fge(disc, k.imm_f32(0.0))):
                sq = k.fsqrt(disc)
                t0 = k.fmul(k.fsub(k.fneg(half_b), sq), inv_a)
                t1 = k.fmul(k.fadd(k.fneg(half_b), sq), inv_a)
                t_cand = k.bcsel(k.fge(t0, tmin), t0, t1)
                valid = k.iand(k.fge(t_cand, tmin), k.flt(t_cand, k.var_load(best_t)))
                with k.if_(valid):
                    k.var_store(best_hit, k.imm_u32(1))
                    k.var_store(best_t, t_cand)
                    k.var_store(best_prim, prim_id)

        slot05_res = k.vec([dx, dy, dz, k.var_load(best_t)])
        res1 = emit_ttu_nir_bundle(
            k, slot00, r0, slot05_res, slot08,
            _ttu_pair_swap(k, c38),
            _ttu_pair_swap(k, k.var_load(v3c)),
            _ttu_pair_swap(k, k.var_load(v3d)),
            tid_u32=tid, scratch_smem_base=0, resume=True,
            outputs=("38", "3c", "3d", "32", "30"),
        )
        k.var_store(v38, res1["38"]); k.var_store(v3c, res1["3c"]); k.var_store(v3d, res1["3d"])
        k.var_store(v32, res1["32"]); k.var_store(v30, res1["30"])
        k.var_store(it_v, k.iadd(it, k.imm_u32(1)))

    with k.if_(active):
        o_off = k.u2u64(k.ishl(gid, k.imm_u32(4)))
        k.store_global(
            k.iadd(out_va, o_off),
            k.vec([k.var_load(best_hit), k.var_load(best_t), k.var_load(best_prim), k.var_load(evals)]),
            align=16,
        )

    ck = k.compile(dump_asm=dump_asm)
    apply_sass_opts(ck, ttu=True)
    return ck
