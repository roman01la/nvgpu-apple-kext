"""
compute/compiler/sass_opt.py

Deterministic, validated NVIDIA Blackwell (sm_120 / GB205) 128-bit SASS post-pass optimizer
and ISA extender for kernels compiled via Mesa NIR + NAK (compute/compiler/nvgpu_nak.py).

All bitfield encodings verified against sm_120 (RTX 5070 / nvdisasm 13.1 -b SM120):
  - LDSM.16.M88.4 / .M88.2 / .MT88.4 / .MT88.2 (warp-level ldmatrix, 4x fewer SMEM loads!)
  - HMMA.16816.F32.BF16   (native Blackwell BF16 Tensor Core, full BF16 dynamic range)
  - HMMA.1688.F32.TF32    (native Blackwell TF32 Tensor Core, direct FP32 inputs!)
  - QMMA.16832.F16 / F32  (native Blackwell FP8 E4M3 / E5M2 Tensor Cores!)
  - Hardware .reuse cache hints (hi[58..60] = bits 122..124) on FFMA / HMMA / IMMA / QMMA
"""

from __future__ import annotations

import struct
from dataclasses import dataclass

# 24-bit sentinel base tags added to NIR load_shared(base=TAG + real_off) so ONLY
# explicitly requested loads are rewritten to LDSM while preserving NAK's exact
# register allocation, guard predicate, immediate offset, and scoreboard control word.
LDSM_TAG_MASK   = 0xF00000
LDSM_TAG_M88_4  = 0x100000  # -> LDSM.16.M88.4  (LDS.128 -> op=0x83b, hi_lo16=0x0200)
LDSM_TAG_M88_2  = 0x200000  # -> LDSM.16.M88.2  (LDS.64  -> op=0x83b, hi_lo16=0x0100)
LDSM_TAG_MT88_4 = 0x300000  # -> LDSM.16.MT88.4 (LDS.128 -> op=0x83b, hi_lo16=0x4200)
LDSM_TAG_MT88_2 = 0x400000  # -> LDSM.16.MT88.2 (LDS.64  -> op=0x83b, hi_lo16=0x4100)

# 24-bit sentinel base tags for NIR store_shared(base=TAG + ...) -> sm_120 SM Async Memory Pipe
# (All tag offsets are 16-byte aligned so NAK always emits a single STS.64 / STS.32 instruction!)
LDGSTS_TAG_128  = 0x500000  # STS.64 [R_smem + tag + off], R_gmem64           -> LDGSTS.E.BYPASS.LTC128B.128
LDGDEPBAR_TAG   = 0x600000  # STS.32 [RZ + tag + (sb<<4)], RZ                 -> LDGDEPBAR (wr=sb)
DEPBAR_LE_TAG   = 0x610000  # STS.32 [RZ + tag + (sb<<12) + (cnt<<4)], RZ     -> DEPBAR.LE SB<sb>, <cnt>

# 24-bit sentinel base tags for NIR store_shared / load_shared -> sm_120 4th-Gen RT Core (TTU)
# All tag offsets are 16-byte aligned so NAK emits single 128-bit STS.128 / LDS.128 instructions.
TTU_OPEN_TAG    = 0x700000  # STS.32 [RZ + tag], RZ                         -> TTUOPEN (delay=6, !yield)
TTU_FUSE_TAG    = 0x701000  # STS.32 [RZ + tag], RZ                         -> TTUMACROFUSE 0x0f (delay=4)
TTU_ST_TAG      = 0x710000  # STS.128 [RZ + tag + (pred_false<<12)|(slot<<4)], Rq -> @pred TTUST slot, Rq, Rq+2
TTU_GO_TAG      = 0x702000  # STS.32 [RZ + tag], RZ                         -> TTUGO (delay=1, !yield)
TTU_LD_TAG      = 0x720000  # LDS.128 Rq, [RZ + tag + (close<<12)|(slot<<4)]-> TTULD[.CLOSE] Rq, Rq+2, slot
TTU_LD_RZ_TAG   = 0x730000  # STS.32 [RZ + tag + (close<<12)|(slot<<4)], RZ -> TTULD[.CLOSE] RZ, RZ, slot

# 24-bit sentinel base tags for NIR store_shared -> sm_120 Blackwell TMA & mbarrier (UBLKCP / SYNCS)
# NOTE: Must stay < 0x800000 (positive signed 24-bit SMEM immediate offset in NAK)!
TMA_FENCE_ASYNC_S_TAG = 0x780000  # STS.32 -> FENCE.VIEW.ASYNC.S (0x3c6)
TMA_UBLKCP_SG_TAG     = 0x781000  # STS.32 -> UBLKCP.S.G [UR_dst], [UR_src], UR_nb (0x3ba, GMEM->SMEM)
TMA_UBLKCP_GS_TAG     = 0x782000  # STS.32 -> UBLKCP.G.S [UR_dst], [UR_src], UR_nb (0x3ba, SMEM->GMEM)
TMA_CMDFLUSH_TAG      = 0x783000  # STS.32 -> UTMACMDFLUSH (0x9b7)
TMA_SYNCS_EXCH_TAG    = 0x790000  # STS.32 (+mbar_off) -> SYNCS.64.EXCH URZ, [UR_zero+off], UR_init (0x5b2)
TMA_SYNCS_ARRIVE_TAG  = 0x7A0000  # STS.32 (+mbar_off), R_tx -> SYNCS.ARRIVE.TRANS64.RED RZ, [RZ+UR_zero+off], R_tx (0x9a7)
TMA_SYNCS_PHASECHK_TAG= 0x7B0000  # LDS.32 (+mbar_off) + ISETP 0x5A5A5A5A -> SYNCS.PHASECHK.TRANS64.TRYWAIT (0x5a7)

# sm_120 primary opcodes (lo[11:0])
OP_FFMA         = 0x223
OP_IMMA         = 0x237
OP_HMMA         = 0x23C
OP_QMMA         = 0x27A
OP_STS          = 0x388
OP_UBLKCP       = 0x3BA
OP_FENCE        = 0x3C6
OP_TTUOPEN      = 0x3D0
OP_TTUST        = 0x3D1
OP_TTULD        = 0x3D2
OP_TTUGO        = 0x3D3
OP_OMMA         = 0x47F
OP_SYNCS_CHK    = 0x5A7
OP_SYNCS_EXCH   = 0x5B2
OP_LDSM         = 0x83B
OP_DEPBAR       = 0x91A
OP_LDS          = 0x984
OP_SYNCS_ARRIVE = 0x9A7
OP_LDGDEPBAR    = 0x9AF
OP_UTMACMDFLUSH = 0x9B7
OP_TTUFUSE      = 0x9D4
OP_LDGSTS       = 0xFAE

# QMMA.SP.16864 (2:4 sparse FP8, K=64 per instr!) hi[31:8] modifier words (verified live on RTX 5070)
_QMMA_SP_HI_MOD = {
    ("f16", "e4m3", "e4m3"): 0x00011400,
    ("f32", "e4m3", "e4m3"): 0x00013400,
    ("f16", "e5m2", "e5m2"): 0x00011500,
    ("f32", "e5m2", "e5m2"): 0x00013500,
}

# QMMA.16832 hi[31:8] modifier words (verified against sm120.json / nvdisasm 13.1 -b SM120)
_QMMA_HI_MOD = {
    ("f16", "e4m3", "e4m3"): 0x00000C00,
    ("f32", "e4m3", "e4m3"): 0x00002C00,
    ("f16", "e4m3", "e5m2"): 0x00008C00,
    ("f32", "e4m3", "e5m2"): 0x0000AC00,
    ("f16", "e5m2", "e4m3"): 0x00004C00,
    ("f32", "e5m2", "e4m3"): 0x00006C00,
    ("f16", "e5m2", "e5m2"): 0x0000CC00,
    ("f32", "e5m2", "e5m2"): 0x0000EC00,
}


@dataclass
class PatchStats:
    ldsm_patched: int = 0
    ldgsts_patched: int = 0
    ttu_bundles: int = 0
    tma_patched: int = 0
    mma_patched: int = 0
    reuse_set: int = 0


def patch_lds_to_ldsm(sass: bytes) -> tuple[bytes, int]:
    """
    Rewrite tagged LDS.128 / LDS.64 instructions (imm24 in [0x100000..0x4FFFFF])
    into native sm_120 LDSM.16.{M88,MT88}.{4,2}, stripping the tag from imm24 and
    preserving guard, dst, addr_reg, and NAK's exact scoreboard/stall control word.
    """
    buf = bytearray(sass)
    n = len(buf) // 16
    count = 0
    for idx in range(n):
        lo, hi = struct.unpack_from("<QQ", buf, idx * 16)
        if (lo & 0xFFF) != OP_LDS:
            continue
        imm24 = (lo >> 40) & 0xFFFFFF
        tag = imm24 & LDSM_TAG_MASK
        if tag not in (LDSM_TAG_M88_4, LDSM_TAG_M88_2, LDSM_TAG_MT88_4, LDSM_TAG_MT88_2):
            continue
        real_imm = imm24 & ~LDSM_TAG_MASK
        hi_lo16 = hi & 0xFFFF
        if tag == LDSM_TAG_M88_4:
            if hi_lo16 != 0x0C00:
                raise ValueError(f"LDSM_TAG_M88_4 requires LDS.128 (hi_lo16=0x0c00), got 0x{hi_lo16:04x}")
            new_hi_lo16 = 0x0200
        elif tag == LDSM_TAG_M88_2:
            if hi_lo16 != 0x0A00:
                raise ValueError(f"LDSM_TAG_M88_2 requires LDS.64 (hi_lo16=0x0a00), got 0x{hi_lo16:04x}")
            new_hi_lo16 = 0x0100
        elif tag == LDSM_TAG_MT88_4:
            if hi_lo16 != 0x0C00:
                raise ValueError(f"LDSM_TAG_MT88_4 requires LDS.128 (hi_lo16=0x0c00), got 0x{hi_lo16:04x}")
            new_hi_lo16 = 0x4200
        else:  # LDSM_TAG_MT88_2
            if hi_lo16 != 0x0A00:
                raise ValueError(f"LDSM_TAG_MT88_2 requires LDS.64 (hi_lo16=0x0a00), got 0x{hi_lo16:04x}")
            new_hi_lo16 = 0x4100

        new_lo = (lo & ~((0xFFFFFF << 40) | 0xFFF)) | (real_imm << 40) | OP_LDSM
        new_hi = (hi & ~0xFFFF) | new_hi_lo16
        struct.pack_into("<QQ", buf, idx * 16, new_lo, new_hi)
        count += 1
    return bytes(buf), count


def patch_hmma_bf16(sass: bytes) -> tuple[bytes, int]:
    """
    Convert sm_120 HMMA.16816.F32 (FP16 inputs -> FP32 acc) into native
    HMMA.16816.F32.BF16 (BF16 inputs -> FP32 acc) by setting bit 82 (hi |= 1<<18).
    """
    buf = bytearray(sass)
    n = len(buf) // 16
    count = 0
    for idx in range(n):
        lo, hi = struct.unpack_from("<QQ", buf, idx * 16)
        if (lo & 0xFFF) != OP_HMMA:
            continue
        # Verify it is HMMA.16816.F32 (hi[31:8] == 0x000018)
        if (hi & 0x00FFFF00) != 0x00001800:
            continue
        new_hi = (hi & ~0x00FFFF00) | 0x00041800
        struct.pack_into("<QQ", buf, idx * 16, lo, new_hi)
        count += 1
    return bytes(buf), count


def patch_hmma_tf32(sass: bytes) -> tuple[bytes, int]:
    """
    Convert sm_120 HMMA.16816.F32 placeholders (4-reg A, 2-reg B, 4-reg FP32 acc)
    into native HMMA.1688.F32.TF32 (4-reg FP32 A, 2-reg FP32 B -> 4-reg FP32 acc).
    """
    buf = bytearray(sass)
    n = len(buf) // 16
    count = 0
    for idx in range(n):
        lo, hi = struct.unpack_from("<QQ", buf, idx * 16)
        if (lo & 0xFFF) != OP_HMMA:
            continue
        if (hi & 0x00FFFF00) not in (0x00001800, 0x00001000):
            continue
        new_hi = (hi & ~0x00FFFF00) | 0x00081000
        struct.pack_into("<QQ", buf, idx * 16, lo, new_hi)
        count += 1
    return bytes(buf), count


def patch_qmma_fp8(sass: bytes, acc: str = "f16", a_fmt: str = "e4m3", b_fmt: str = "e4m3") -> tuple[bytes, int]:
    """
    Convert sm_120 HMMA.16816.{F16,F32} or IMMA.16832.S8.S8 placeholders into native
    Blackwell QMMA.16832.{F16,F32}.{E4M3,E5M2}.{E4M3,E5M2} (FP8 Tensor Core!).
      - acc='f16': expects 2-reg f16vec4 accumulators (compiled via hmma_m16n8k16_f16)
      - acc='f32': expects 4-reg vec4/uvec4 accumulators (compiled via hmma_m16n8k16_f32 or imma_m16n8k32_i8)
    """
    key = (acc.lower(), a_fmt.lower(), b_fmt.lower())
    if key not in _QMMA_HI_MOD:
        raise ValueError(f"Unsupported QMMA format tuple: {key}")
    target_hi_mod = _QMMA_HI_MOD[key]

    buf = bytearray(sass)
    n = len(buf) // 16
    count = 0
    for idx in range(n):
        lo, hi = struct.unpack_from("<QQ", buf, idx * 16)
        op = lo & 0xFFF
        if acc.lower() == "f16":
            if op != OP_HMMA or (hi & 0x00FFFF00) != 0x00000800:
                continue
        else:
            if not ((op == OP_HMMA and (hi & 0x00FFFF00) == 0x00001800) or op == OP_IMMA):
                continue
        new_lo = (lo & ~0xFFF) | OP_QMMA
        # Clear any IMMA upper modifier bits (e.g. bit 22 = 0x400000) in hi[31:8]
        new_hi = (hi & ~0x00FFFF00) | target_hi_mod
        struct.pack_into("<QQ", buf, idx * 16, new_lo, new_hi)
        count += 1
    return bytes(buf), count


def patch_omma_mxfp4(sass: bytes, sf_a_smem_off: int, sf_b_smem_off: int,
                     ue4m3: bool = False, scale_4x: bool = False) -> tuple[bytes, int]:
    """
    Convert sm_120 HMMA.16816.F32 placeholders into native 5th-gen Blackwell MXFP4/NVFP4:
      - E8 (MXFP4, 2x per 64 K):       hi_mod = 0x00080000
      - UE4M3 (2x per 64 K):           hi_mod = 0x000C0000
      - UE4M3.4X (NVFP4, 4x per 64 K): hi_mod = 0x00040000
    Tracks active (R_sfA, R_sfB) per basic block / stage from scalar LDS loads at
    sf_a_smem_off / sf_b_smem_off and injects scoreboard waits automatically.
    """
    buf = bytearray(sass)
    n = len(buf) // 16
    if ue4m3 and scale_4x:
        hi_mod = 0x00040000  # OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X (NVFP4)
    elif ue4m3:
        hi_mod = 0x000C0000  # OMMA.SF.16864.F32.E2M1.E2M1.UE4M3
    else:
        hi_mod = 0x00080000  # OMMA.SF.16864.F32.E2M1.E2M1.E8 (MXFP4)
    ur = 63  # URZ (always 0 -> scale selector index 0)
    cur_sfa = cur_sfb = None
    pending_wt = 0
    count = 0
    for idx in range(n):
        lo, hi = struct.unpack_from("<QQ", buf, idx * 16)
        op = lo & 0xFFF
        if op == OP_LDS:
            imm = (lo >> 40) & 0xFFFFFF
            dst = (lo >> 16) & 0xFF
            wr = (hi >> 46) & 0x7
            if imm == sf_a_smem_off:
                cur_sfa = dst
                if wr < 6:
                    pending_wt |= (1 << wr)
                continue
            elif imm == sf_b_smem_off:
                cur_sfb = dst
                if wr < 6:
                    pending_wt |= (1 << wr)
                continue
        if op == 0x202 and cur_sfb is not None and ((lo >> 32) & 0xFF) == cur_sfb:
            cur_sfb = (lo >> 16) & 0xFF
            pending_wt = 0
            continue
        if op == OP_HMMA and (hi & 0x00FFFF00) == 0x00001800:
            if cur_sfa is None or cur_sfb is None:
                raise ValueError(f"HMMA at idx={idx} reached before MXFP4 scale-factor LDS loads")
            new_lo = (lo & 0x000000FFFFFFFFFF & ~0xFFF) | OP_OMMA | (cur_sfa << 40) | (cur_sfb << 52) | ((ur & 7) << 60)
            new_hi = (hi & ~0x00FFFF00) | hi_mod | (((ur >> 3) & 0x1F) << 9) | (pending_wt << 52)
            pending_wt = 0
            struct.pack_into("<QQ", buf, idx * 16, new_lo, new_hi)
            ra = (lo >> 24) & 0xFF
            mma_wr = (new_hi >> 46) & 0x7
            if mma_wr < 6 and ra != 0xFF:
                for k_off in range(1, min(7, n - idx)):
                    nlo, nhi = struct.unpack_from("<QQ", buf, (idx + k_off) * 16)
                    nop = nlo & 0xFFF
                    if nop in (0x202, 0x802, 0xC02, OP_LDS, OP_LDSM):
                        ndst = (nlo >> 16) & 0xFF
                        if ra <= ndst < ra + 4:
                            nhi |= (1 << (52 + mma_wr))
                            struct.pack_into("<QQ", buf, (idx + k_off) * 16, nlo, nhi)
                            break
            count += 1
    if count == 0:
        raise ValueError("patch_omma_mxfp4: patched 0 instructions")
    return bytes(buf), count


def patch_qmma_fp8_sparse(
    sass: bytes,
    meta_smem_off: int,
    acc: str = "f16",
    a_fmt: str = "e4m3",
    b_fmt: str = "e4m3",
    selector: int = 0,
) -> tuple[bytes, int]:
    """
    Convert sm_120 HMMA.16816.{F16,F32} placeholders into 2:4 structured sparse Blackwell
    QMMA.SP.16864.{F16,F32}.{E4M3,E5M2} (16,384 FLOPs/instr = 2x dense QMMA.16832!).
    Tracks active R_meta from scalar LDS.32 loads at `meta_smem_off` and injects scoreboard waits.
    """
    key = (acc.lower(), a_fmt.lower(), b_fmt.lower())
    if key not in _QMMA_SP_HI_MOD:
        raise ValueError(f"Unsupported sparse QMMA format tuple: {key}")
    target_hi_mod = _QMMA_SP_HI_MOD[key]

    buf = bytearray(sass)
    n = len(buf) // 16
    cur_meta = None
    pending_wt = 0
    count = 0
    for idx in range(n):
        lo, hi = struct.unpack_from("<QQ", buf, idx * 16)
        op = lo & 0xFFF
        if op == OP_LDS and ((lo >> 40) & 0xFFFFFF) == meta_smem_off:
            cur_meta = (lo >> 16) & 0xFF
            wr = (hi >> 46) & 0x7
            if wr < 6:
                pending_wt |= (1 << wr)
            continue
        if op == 0x202 and cur_meta is not None and ((lo >> 32) & 0xFF) == cur_meta:
            # Follow NAK register-coalescing MOV dst, cur_meta (also wait for LDS if still pending)
            cur_meta = (lo >> 16) & 0xFF
            pending_wt = 0
            continue
        is_target = (
            (op == OP_HMMA and (hi & 0x00FFFF00) == 0x00000800)
            if acc.lower() == "f16"
            else (op == OP_HMMA and (hi & 0x00FFFF00) == 0x00001800)
        )
        if not is_target:
            continue
        if cur_meta is None:
            raise ValueError(f"HMMA at idx={idx} reached before sparse QMMA metadata LDS load")
        new_lo = (lo & 0x000000FFFFFFFFFF & ~0xFFF) | OP_QMMA | (cur_meta << 40) | ((selector & 3) << 48)
        new_hi = (hi & ~0x00FFFF00) | target_hi_mod | (pending_wt << 52)
        pending_wt = 0
        struct.pack_into("<QQ", buf, idx * 16, new_lo, new_hi)
        # Safety: QMMA.SP reads Ra[3] later than HMMA.16816; if any of the next 6 instructions
        # overwrites Ra..Ra+3 (e.g. NAK spill MOV), wait on this MMA's wr barrier first!
        ra = (lo >> 24) & 0xFF
        mma_wr = (new_hi >> 46) & 0x7
        if mma_wr < 6 and ra != 0xFF:
            for k_off in range(1, min(7, n - idx)):
                nlo, nhi = struct.unpack_from("<QQ", buf, (idx + k_off) * 16)
                nop = nlo & 0xFFF
                if nop in (0x202, 0x802, 0xC02, OP_LDS, OP_LDSM):
                    ndst = (nlo >> 16) & 0xFF
                    if ra <= ndst < ra + 4:
                        nhi |= (1 << (52 + mma_wr))
                        struct.pack_into("<QQ", buf, (idx + k_off) * 16, nlo, nhi)
                        break
        count += 1
    if count == 0:
        raise ValueError("patch_qmma_fp8_sparse: patched 0 instructions")
    return bytes(buf), count


def patch_omma_mxfp4_sparse(
    sass: bytes,
    meta_sfa_smem_off: int,
    sfb_smem_off: int,
    ue4m3: bool = False,
    scale_4x: bool = False,
    selector: int = 0,
) -> tuple[bytes, int]:
    """
    Convert sm_120 HMMA.16816.F32 placeholders into 5th-gen Blackwell 2:4 structured sparse
    OMMA.SF.SP.168128.F32.E2M1.E2M1.{E8,UE4M3}[.4X] (32,768 FLOPs/instr = 2x dense MXFP4/NVFP4!).
      - meta_sfa_smem_off: LDS.64 loading aligned 2-reg pair [R_meta, R_sfA] into tok=5 (lo[40:47])
      - sfb_smem_off:      LDS.32 loading R_sfB into tok=6 (lo[52:59])
    """
    buf = bytearray(sass)
    n = len(buf) // 16
    if ue4m3 and scale_4x:
        hi_mod = 0x00050000  # OMMA.SF.SP.168128.F32.E2M1.E2M1.UE4M3.4X (Sparse NVFP4)
    elif ue4m3:
        hi_mod = 0x000D0000  # OMMA.SF.SP.168128.F32.E2M1.E2M1.UE4M3
    elif scale_4x:
        hi_mod = 0x00010000  # OMMA.SF.SP.168128.F32.E2M1.E2M1.E8.4X
    else:
        hi_mod = 0x00090000  # OMMA.SF.SP.168128.F32.E2M1.E2M1.E8 (Sparse MXFP4)
    ur = 63  # URZ
    cur_t5 = cur_sfb = None
    pending_wt = 0
    count = 0
    for idx in range(n):
        lo, hi = struct.unpack_from("<QQ", buf, idx * 16)
        op = lo & 0xFFF
        if op == OP_LDS:
            imm = (lo >> 40) & 0xFFFFFF
            dst = (lo >> 16) & 0xFF
            wr = (hi >> 46) & 0x7
            if imm == meta_sfa_smem_off:
                if (dst & 1) != 0:
                    raise ValueError(f"patch_omma_mxfp4_sparse: unaligned [meta,sfA] R{dst} at idx={idx}")
                cur_t5 = dst
                if wr < 6:
                    pending_wt |= (1 << wr)
                continue
            elif imm == sfb_smem_off:
                cur_sfb = dst
                if wr < 6:
                    pending_wt |= (1 << wr)
                continue
        if op == 0x202 and cur_sfb is not None and ((lo >> 32) & 0xFF) == cur_sfb:
            cur_sfb = (lo >> 16) & 0xFF
            pending_wt = 0
            continue
        # Detect if any load/move clobbers cur_t5..cur_t5+1 or cur_sfb before an OMMA uses them!
        if op in (OP_LDS, OP_LDSM):
            dst = (lo >> 16) & 0xFF
            span = 4 if op == OP_LDSM else 4  # conservative 4-reg span for vector LDS
            if cur_t5 is not None and (dst <= cur_t5 < dst + span or dst <= cur_t5 + 1 < dst + span):
                cur_t5 = None
            if cur_sfb is not None and (dst <= cur_sfb < dst + span):
                cur_sfb = None
        if op == OP_HMMA and (hi & 0x00FFFF00) == 0x00001800:
            if cur_t5 is None or cur_sfb is None:
                raise ValueError(f"HMMA at idx={idx} reached with missing/clobbered [meta,sfA]={cur_t5} or sfB={cur_sfb}")
            new_lo = (
                (lo & 0x000000FFFFFFFFFF & ~0xFFF)
                | OP_OMMA
                | (cur_t5 << 40)
                | ((selector & 3) << 48)
                | (cur_sfb << 52)
                | ((ur & 7) << 60)
            )
            new_hi = (hi & ~0x00FFFF00) | hi_mod | (((ur >> 3) & 0x1F) << 9) | (pending_wt << 52)
            pending_wt = 0
            struct.pack_into("<QQ", buf, idx * 16, new_lo, new_hi)
            ra = (lo >> 24) & 0xFF
            mma_wr = (new_hi >> 46) & 0x7
            if mma_wr < 6 and ra != 0xFF:
                for k_off in range(1, min(7, n - idx)):
                    nlo, nhi = struct.unpack_from("<QQ", buf, (idx + k_off) * 16)
                    nop = nlo & 0xFFF
                    if nop in (0x202, 0x802, 0xC02, OP_LDS, OP_LDSM):
                        ndst = (nlo >> 16) & 0xFF
                        if ra <= ndst < ra + 4:
                            nhi |= (1 << (52 + mma_wr))
                            struct.pack_into("<QQ", buf, (idx + k_off) * 16, nlo, nhi)
                            break
            count += 1
    if count == 0:
        raise ValueError("patch_omma_mxfp4_sparse: patched 0 instructions")
    return bytes(buf), count


def patch_reuse_hints(sass: bytes) -> tuple[bytes, int]:
    """
    Set hardware operand-reuse cache bits (hi[58]=src0, hi[59]=src1) on consecutive
    same-opcode FFMA/HMMA/IMMA/QMMA instructions that reuse an unmodified source GPR.
    Conservative single-step lookahead guarantees zero hazard across branches/writes.
    """
    buf = bytearray(sass)
    n = len(buf) // 16
    count = 0
    for idx in range(n - 1):
        lo0, hi0 = struct.unpack_from("<QQ", buf, idx * 16)
        lo1, hi1 = struct.unpack_from("<QQ", buf, (idx + 1) * 16)
        op0 = lo0 & 0xFFF
        op1 = lo1 & 0xFFF
        if op0 != op1 or op0 not in (OP_FFMA, OP_HMMA, OP_IMMA, OP_QMMA, OP_OMMA):
            continue
        dst0  = (lo0 >> 16) & 0xFF
        src0a = (lo0 >> 24) & 0xFF
        src1a = (lo0 >> 32) & 0xFF
        src0b = (lo1 >> 24) & 0xFF
        src1b = (lo1 >> 32) & 0xFF

        # Ensure dst0 does not clobber the reused source register (conservative 4-reg window for MMA)
        dst_span = 1 if op0 == OP_FFMA else 4
        new_hi0 = hi0
        if src0a == src0b and src0a != 255 and not (dst0 <= src0a < dst0 + dst_span):
            # HMMA.BF16/TF32/QMMA only document reuse on tok=3 (bit 123 = hi[59]) in sm120.json;
            # FFMA/HMMA.F16/F32/IMMA support reuse on both tok=2 (hi[58]) and tok=3 (hi[59]).
            if op0 in (OP_FFMA, OP_IMMA) or (op0 == OP_HMMA and (hi0 & 0x000C0000) == 0):
                new_hi0 |= (1 << 58)
        if src1a == src1b and src1a != 255 and not (dst0 <= src1a < dst0 + dst_span):
            new_hi0 |= (1 << 59)
        if new_hi0 != hi0:
            struct.pack_into("<QQ", buf, idx * 16, lo0, new_hi0)
            count += 1
    return bytes(buf), count


def patch_ldgsts(sass: bytes) -> tuple[bytes, int]:
    """
    Rewrite tagged STS placeholders into native sm_120 SM Async Memory Pipe instructions:
      - STS.64 [R_smem + LDGSTS_TAG_128 + off], R_gmem64  -> LDGSTS.E.BYPASS.LTC128B.128 [R_smem+off], [R_gmem64] (wr=5)
      - STS.32 [RZ + LDGDEPBAR_TAG + sb], RZ              -> NOP (completion tracked via LDGSTS wr=5 in bare QMD cubins)
      - STS.32 [RZ + DEPBAR_LE_TAG + (sb<<8)|cnt], RZ     -> NOP + hardware scoreboard wait (wt |= 1<<sb)
    Note: Per silicon-verified sm_120 bare-cubin behavior (sm120.json), LDGSTS tracks SMEM write
    completion directly via its control-word write-barrier (wr=sb), while LDGDEPBAR/DEPBAR.LE
    group counters are inert without CUDA ELF reservedSmem attributes.
    1-for-1 in-place 128-bit replacement preserves branch offsets, RA, and scoreboard waits (wt).
    """
    buf = bytearray(sass)
    n = len(buf) // 16
    count = 0
    OP_NOP = 0x918
    for idx in range(n):
        lo, hi = struct.unpack_from("<QQ", buf, idx * 16)
        if (lo & 0xFFF) != OP_STS:
            continue
        imm = (lo >> 40) & 0xFFFFFF
        guard = (lo >> 12) & 0xF
        if LDGSTS_TAG_128 <= imm < LDGDEPBAR_TAG:
            smem_r = (lo >> 24) & 0xFF
            gmem_r = (lo >> 32) & 0xFF
            if gmem_r != 0xFF and (gmem_r & 1) != 0:
                raise ValueError(f"patch_ldgsts: unaligned 64-bit GMEM addr GPR R{gmem_r} at idx={idx}")
            smem_off = imm - LDGSTS_TAG_128
            # Track LDGSTS completion directly via write-barrier SB5 (wr=5).
            # Preserve incoming wait mask, rd barrier (clearing rd to 7 only if it collided with SB5),
            # and stall/yield bits.
            rd = (hi >> 49) & 0x7
            if rd == 5:
                rd = 7
            ctrl_hi = (hi & ~((0x7 << 46) | (0x7 << 49) | 0xFFFFFFFF)) | (5 << 46) | (rd << 49)
            new_lo = (
                OP_LDGSTS
                | (guard << 12)
                | (smem_r << 16)
                | (gmem_r << 24)
                | ((smem_off & 0xFFFFF) << 44)
            )
            new_hi = 0x0B980AFF | ctrl_hi
            struct.pack_into("<QQ", buf, idx * 16, new_lo, new_hi)
            count += 1
        elif LDGDEPBAR_TAG <= imm < DEPBAR_LE_TAG:
            wt = (hi >> 52) & 0x3F
            new_lo = OP_NOP | (guard << 12)
            new_hi = (1 << 41) | (7 << 46) | (7 << 49) | (wt << 52)
            struct.pack_into("<QQ", buf, idx * 16, new_lo, new_hi)
            count += 1
        elif DEPBAR_LE_TAG <= imm < 0x620000:
            payload = imm - DEPBAR_LE_TAG
            sb = (payload >> 12) & 0x7
            wt = ((hi >> 52) & 0x3F) | (1 << sb)
            new_lo = OP_NOP | (guard << 12)
            new_hi = (1 << 41) | (7 << 46) | (7 << 49) | (wt << 52)
            struct.pack_into("<QQ", buf, idx * 16, new_lo, new_hi)
            count += 1
    return bytes(buf), count


def emit_ttu_nir_bundle(
    k,
    slot00,
    slot04,
    slot05,
    slot08,
    cont10,
    cont18,
    cont19,
    *,
    tid_u32=None,
    scratch_smem_base: int = 0,
    resume: bool = False,
    outputs: tuple[str, ...] | None = None,
):
    """
    Emit a 17-instruction sm_120 4th-Gen RT Core TTU hardware traversal bundle inside a NIRKernel
    using tagged strong.cta shared-memory placeholders (rewritten 1-for-1 in-place by patch_ttu()).
      - Uses per-thread scratch SMEM (at scratch_smem_base; 128 B/thread for single-shot with
        outputs=("32","30"), 224 B/thread for all 6 outputs) to materialize strictly distinct,
        4-aligned, non-aliasing GPR quads.
      - resume=False: first transaction -> slot 0x20 enabled (@PT), slots 0x10/0x18/0x19 disabled (@!PT)
      - resume=True:  continuation      -> slots 0x10/0x18/0x19 enabled (@PT), slot 0x20 disabled (@!PT)
      - outputs: subset of ('38','3c','3d','32','31','30') to capture into GPR quads; omitted
        slots emit hardware `TTULD[.CLOSE] RZ, RZ, slot` (zero GPR cost, 2x higher SM occupancy!).
    Returns dict mapping requested slot names to uvec4 SSA defs.
    """
    bundle_id = getattr(k, "_ttu_bundle_seq", 0)
    k._ttu_bundle_seq = bundle_id + 1
    b_off = (bundle_id & 0x7F) << 4
    b_hi = (bundle_id & 7) << 13

    z = k.imm_u32(0)
    if tid_u32 is None:
        tid_u32 = k.channel(k.local_invocation_id(), 0)
    want = set(outputs) if outputs is not None else {"38", "3c", "3d", "32", "31", "30"}
    # Stride must cover (len(q) + len(want) + 1) * 16 bytes for per-thread SMEM staging/anchoring
    n_in = 7 if resume else 5
    stride = 128 if (n_in + len(want) <= 7) else 224
    t_off = k.imul(tid_u32, k.imm_u32(stride))
    if not resume:
        raw_inps = [slot00, slot04, slot05, slot08, cont10]
        for i, v in enumerate(raw_inps):
            k.store_shared(t_off, v, base=scratch_smem_base + i * 16, align=16)
        q = [k.load_shared(t_off, 4, 32, base=scratch_smem_base + i * 16, align=16) for i in range(5)]
        q10, q18, q19, q20 = q[4], q[0], q[1], q[4]
    else:
        raw_inps = [slot00, slot04, slot05, slot08, cont10, cont18, cont19]
        for i, v in enumerate(raw_inps):
            k.store_shared(t_off, v, base=scratch_smem_base + i * 16, align=16)
        q = [k.load_shared(t_off, 4, 32, base=scratch_smem_base + i * 16, align=16) for i in range(7)]
        q10, q18, q19, q20 = q[4], q[5], q[6], q[4]

    chain_var = getattr(k, "_ttu_chain_var", None)
    if chain_var is None:
        chain_var = k.var("uint", "_ttu_chain")
        k.var_store(chain_var, z)
        k._ttu_chain_var = chain_var
    open_val = k.var_load(chain_var)
    k.store_shared(z, open_val, base=TTU_OPEN_TAG | b_off, align=4)
    k.store_shared(z, open_val, base=TTU_FUSE_TAG | b_off, align=4)

    stores = [
        (0x00, q[0], False),
        (0x04, q[1], False),
        (0x05, q[2], False),
        (0x08, q[3], False),
        (0x10, q10, not resume),
        (0x18, q18, not resume),
        (0x19, q19, not resume),
        (0x20, q20, resume),
    ]
    for slot, val, pred_false in stores:
        tag = TTU_ST_TAG | b_hi | ((1 if pred_false else 0) << 12) | (slot << 4)
        k.store_shared(z, val, base=tag, align=16)

    k.store_shared(z, open_val, base=TTU_GO_TAG | b_off, align=4)

    loads = [
        ("38", 0x38, False),
        ("3c", 0x3C, False),
        ("3d", 0x3D, False),
        ("32", 0x32, False),
        ("31", 0x31, False),
        ("30", 0x30, True),
    ]
    out = {}
    out_list = []
    for name, slot, close in loads:
        if name in want:
            tag = TTU_LD_TAG | b_hi | ((1 if close else 0) << 12) | (slot << 4)
            # Use per-thread divergent `t_off` as address so NAK's divergence analysis
            # treats every TTULD output as per-lane divergent (never warp-uniform UR/UP)!
            v = k.load_shared(t_off, 4, 32, base=tag, align=16)
            out[name] = v
            out_list.append(v)
        else:
            # Hardware sink TTULD[.CLOSE] RZ, RZ, slot -> zero GPRs consumed!
            # Reuse `open_val` (already in a GPR) so NAK emits zero `mov ur0` ops inside the packet.
            tag = TTU_LD_RZ_TAG | b_hi | ((1 if close else 0) << 12) | (slot << 4)
            k.store_shared(z, open_val, base=tag, align=4)

    # Anchor ALL live input quads AND ALL captured output quads as 4-aligned GPR quads strictly
    # live past the captured TTULDs so ZERO TTUST/TTULD quad aliasing can ever occur!
    if out_list:
        all_o = out_list[0]
        for v in out_list[1:]:
            all_o = k.vec([k.ixor(k.channel(all_o, c), k.channel(v, c)) for c in range(4)])
        all_s = k.ixor(k.ixor(k.channel(all_o, 0), k.channel(all_o, 1)),
                       k.ixor(k.channel(all_o, 2), k.channel(all_o, 3)))
        addr_post = k.iadd(t_off, k.bcsel(k.ieq(all_s, k.imm_u32(0xCAFEBABE)), k.imm_u32(16), z))
        for i, v in enumerate((*out_list, *q)):
            k.store_shared(addr_post, v, base=scratch_smem_base + i * 16, align=16)
        k.var_store(chain_var, all_s)
    return out


def patch_ttu(sass: bytes) -> tuple[bytes, int]:
    """
    Rewrite tagged 17-instruction TTU placeholder sequences into native Blackwell sm_120
    4th-Gen RT Core hardware instructions (verified against Mesa MR !43624 sm70_encode.rs):
      TTUOPEN -> TTUMACROFUSE 0x0f -> 8x [@pred] TTUST -> TTUGO -> 5x TTULD -> TTULD.CLOSE
    Also compacts any non-TTU instructions scheduled inside a 17-op packet safely before
    TTUOPEN so the 17 hardware TTU ops are strictly contiguous (hardware requirement!).
    """
    insns = [list(struct.unpack_from("<QQ", sass, i * 16)) for i in range(len(sass) // 16)]

    def classify(lo: int) -> str | None:
        op = lo & 0xFFF
        imm = (lo >> 40) & 0xFFFFFF
        if op == OP_STS:
            if (imm & 0xFFF000) == TTU_OPEN_TAG:
                return "open"
            if (imm & 0xFFF000) == TTU_FUSE_TAG:
                return "fuse"
            if (imm & 0xFFF000) == TTU_GO_TAG:
                return "go"
            if TTU_ST_TAG <= imm < TTU_LD_TAG:
                return "st"
            if TTU_LD_RZ_TAG <= imm < 0x740000:
                return "ld"
        elif op == OP_LDS:
            if TTU_LD_TAG <= imm < TTU_LD_RZ_TAG:
                return "ld"
        return None

    bundles = 0
    idx = 0
    n = len(insns)
    while idx < n:
        if classify(insns[idx][0]) != "open":
            idx += 1
            continue

        # Collect the 17 tagged TTU ops starting at `idx`, hoisting any intervening
        # prep / register-eviction ops before TTUOPEN and any TTULD-consumer ops after
        # TTULD.CLOSE so the 17 hardware TTU ops are strictly contiguous!
        ttu_indices = []
        pre_ops = []
        post_ops = []
        seen_go = False
        ld_dst_regs: set[int] = set()
        j = idx
        while j < n and len(ttu_indices) < 17:
            lo_j, hi_j = insns[j]
            kind = classify(lo_j)
            if kind is not None:
                ttu_indices.append(j)
                if kind == "go":
                    seen_go = True
                elif kind == "ld":
                    if (lo_j & 0xFFF) == OP_LDS:
                        rdst = (lo_j >> 16) & 0xFF
                        if rdst != 0xFF:
                            ld_dst_regs.update(range(rdst, rdst + 4))
            else:
                if not seen_go:
                    pre_ops.append(j)
                else:
                    # Check if this non-TTU op (e.g. NAK parallel-copy MOV saving a TTUST
                    # quad before TTULD overwrites it) reads any TTULD dst reg so far.
                    # On sm_120 ALU/MOV ops, src regs are in lo[24:32], lo[32:40], hi[0:8].
                    op_j = lo_j & 0xFFF
                    # MOV reg (0x202) or MOV ureg/imm (0x802/0xc02) that don't read any TTULD dst reg
                    # belong in pre_ops (preserving their relative order before TTUOPEN)!
                    if (op_j == 0x202 and ((lo_j >> 32) & 0xFF) not in ld_dst_regs) or op_j in (0x802, 0xC02):
                        pre_ops.append(j)
                    else:
                        post_ops.append(j)
            j += 1
        if len(ttu_indices) != 17:
            raise ValueError(f"patch_ttu: incomplete TTU bundle at idx={idx} (found {len(ttu_indices)}/17 ops)")

        # Reorder [idx .. j) as: pre_ops, all 17 TTU ops contiguously, then post_ops!
        # Also ensure the 6 TTULDs are in canonical hardware order (TTULD.CLOSE last at pkt+16),
        # since all 6 output quads are guaranteed strictly distinct and simultaneously live!
        ld_order = {0x38: 0, 0x3C: 1, 0x3D: 2, 0x32: 3, 0x31: 4, 0x30: 5}
        ttu_lds = sorted(ttu_indices[11:17], key=lambda k_idx: ld_order.get(((insns[k_idx][0] >> 44) & 0xFF), 99))
        ttu_ordered = ttu_indices[:11] + ttu_lds
        reordered = [insns[k] for k in pre_ops] + [insns[k] for k in ttu_ordered] + [insns[k] for k in post_ops]
        insns[idx:j] = reordered
        pkt_start = idx + len(pre_ops)

        # Wait on all 6 scoreboards at TTUOPEN so all staged inputs and any prior
        # TTU bundle outputs have fully completed before opening a new TTU transaction.
        combined_in_wt = 0x3F
        ld_dsts: set[int] = set()

        # Verify sequence order and rewrite all 17 instructions in-place
        expected_kinds = ["open", "fuse"] + ["st"] * 8 + ["go"] + ["ld"] * 6
        for off, exp_kind in enumerate(expected_kinds):
            lo, hi = insns[pkt_start + off]
            kind = classify(lo)
            if kind != exp_kind:
                raise ValueError(f"patch_ttu: expected '{exp_kind}' at pkt+{off}, got '{kind}' (lo=0x{lo:016x})")
            imm = (lo >> 40) & 0xFFFFFF

            if kind == "open":
                # TTUOPEN: op=0x3d0, bit[72]=1 (hi[8]=1), delay=6, !yield=1 (hi[45]=1), wt=combined_in_wt
                new_lo = OP_TTUOPEN | (7 << 12)
                new_hi = (1 << 8) | (6 << 41) | (1 << 45) | (7 << 46) | (7 << 49) | (combined_in_wt << 52)
            elif kind == "fuse":
                # TTUMACROFUSE 0x0f: op=0x9d4, bits[40..48]=0x0f, delay=4
                new_lo = OP_TTUFUSE | (7 << 12) | (0x0F << 40)
                new_hi = (4 << 41) | (7 << 46) | (7 << 49)
            elif kind == "st":
                # [@pred] TTUST slot, pair0, pair1: op=0x3d1, !yield=1, delay=1
                # STS.128 src quad is in lo[32..39] -> pair0=R_base, pair1=R_base+2
                r_base = (lo >> 32) & 0xFF
                if r_base != 0xFF and (r_base & 3) != 0:
                    raise ValueError(f"patch_ttu: TTUST quad R{r_base} is not 4-aligned at pkt+{off}")
                pair0 = r_base
                pair1 = 0xFF if r_base == 0xFF else (r_base + 2)
                slot = (imm >> 4) & 0xFF
                pred_false = bool((imm >> 12) & 1)
                guard = 0xF if pred_false else 0x7
                rd = (hi >> 49) & 0x7
                new_lo = OP_TTUST | (guard << 12) | (pair1 << 32) | (slot << 44)
                new_hi = pair0 | (1 << 41) | (1 << 45) | (7 << 46) | (rd << 49)
            elif kind == "go":
                # TTUGO: op=0x3d3, !yield=1, delay=1
                new_lo = OP_TTUGO | (7 << 12)
                new_hi = (1 << 41) | (1 << 45) | (7 << 46) | (7 << 49)
            elif kind == "ld":
                # TTULD[.CLOSE] pairA, pairB, slot: op=0x3d2, !yield=1, bits[81..84]=7 (hi[17..19]=7)
                # OP_LDS -> R_dst quad; OP_STS (TTU_LD_RZ_TAG) -> hardware sink RZ, RZ!
                is_rz_sink = (lo & 0xFFF) == OP_STS
                if is_rz_sink:
                    pair_a = 0xFF
                    pair_b = 0xFF
                    wr = 7
                else:
                    r_dst = (lo >> 16) & 0xFF
                    if r_dst != 0xFF and (r_dst & 3) != 0:
                        raise ValueError(f"patch_ttu: TTULD quad R{r_dst} is not 4-aligned at pkt+{off}")
                    if r_dst in ld_dsts:
                        raise ValueError(f"patch_ttu: duplicate TTULD dst quad R{r_dst} in bundle {bundles} at pkt+{off}")
                    ld_dsts.add(r_dst)
                    pair_a = r_dst
                    pair_b = 0xFF if r_dst == 0xFF else (r_dst + 2)
                    wr = (hi >> 46) & 0x7
                slot = (imm >> 4) & 0xFF
                close = bool((imm >> 12) & 1)
                delay = 2 if close else 1
                new_lo = OP_TTULD | (7 << 12) | (pair_b << 16) | (slot << 44)
                new_hi = (
                    pair_a
                    | ((1 if close else 0) << 10)
                    | (7 << 17)
                    | (delay << 41)
                    | (1 << 45)
                    | (wr << 46)
                    | (7 << 49)
                )
            insns[pkt_start + off] = [new_lo, new_hi]

        bundles += 1
        idx = j

    if bundles == 0:
        raise ValueError("patch_ttu: patched 0 TTU bundles")
    out_buf = bytearray(len(insns) * 16)
    for i, (lo, hi) in enumerate(insns):
        struct.pack_into("<QQ", out_buf, i * 16, lo, hi)
    return bytes(out_buf), bundles


def patch_tma(
    sass: bytes,
    tma_cfg: dict[str, int],
) -> tuple[bytes, int]:
    """
    Rewrite tagged STS/LDS placeholders into native Blackwell sm_120 TMA bulk-copy & mbarrier
    instructions (live-verified on RTX 5070 GB205):
      - TMA_FENCE_ASYNC_S_TAG  -> FENCE.VIEW.ASYNC.S (0x3c6)
      - TMA_UBLKCP_SG_TAG      -> UBLKCP.S.G [UR_smem_dst], [UR_gmem_src], UR_nbytes (0x3ba, GMEM->SMEM)
      - TMA_UBLKCP_GS_TAG      -> UBLKCP.G.S [UR_gmem_dst], [UR_smem_src], UR_nbytes (0x3ba, SMEM->GMEM)
      - TMA_CMDFLUSH_TAG       -> UTMACMDFLUSH (0x9b7)
      - TMA_SYNCS_EXCH_TAG     -> SYNCS.64.EXCH URZ, [UR_zero+off], UR_init (0x5b2)
      - TMA_SYNCS_ARRIVE_TAG   -> SYNCS.ARRIVE.TRANS64.RED RZ, [RZ+UR_zero+off], R_tx (0x9a7)
      - TMA_SYNCS_PHASECHK_TAG -> SYNCS.PHASECHK.TRANS64.TRYWAIT P_dst, [RZ+UR_zero+off], R_phase (0x5a7)
    `tma_cfg` maps role names ('ur_zero', 'ur_sg_dst', 'ur_sg_src', 'ur_sg_nb', 'ur_gs_dst',
    'ur_gs_src', 'ur_gs_nb', 'ur_init') to Uniform Register indices (0..62; 64-bit VAs must be even).
    """
    buf = bytearray(sass)
    n = len(buf) // 16
    count = 0
    ctrl_wait_all = (6 << 41) | (7 << 46) | (7 << 49) | (0x3F << 52)
    ctrl_tma_go = (6 << 41) | (7 << 46) | (7 << 49)
    pending_phase_reg: int | None = None
    pending_phase_off: int = 0

    for idx in range(n):
        lo, hi = struct.unpack_from("<QQ", buf, idx * 16)
        op = lo & 0xFFF
        guard = (lo >> 12) & 0xF
        if op == OP_STS:
            imm = (lo >> 40) & 0xFFFFFF
            if imm == TMA_FENCE_ASYNC_S_TAG:
                struct.pack_into("<QQ", buf, idx * 16, OP_FENCE | (7 << 12), ctrl_wait_all)
                count += 1
            elif imm == TMA_UBLKCP_SG_TAG:
                ur_dst = tma_cfg["ur_sg_dst"]
                ur_src = tma_cfg["ur_sg_src"]
                ur_nb = tma_cfg["ur_sg_nb"]
                if (ur_src & 1) != 0 or (ur_dst & 1) != 0:
                    raise ValueError(f"patch_tma: UBLKCP.S.G UR_dst={ur_dst} and UR_src={ur_src} must be even-aligned")
                new_lo = OP_UBLKCP | (7 << 12) | (ur_src << 24) | (ur_dst << 32)
                new_hi = 0x08000200 | (ur_nb << 0) | ctrl_tma_go
                struct.pack_into("<QQ", buf, idx * 16, new_lo, new_hi)
                count += 1
            elif imm == TMA_UBLKCP_GS_TAG:
                ur_dst = tma_cfg["ur_gs_dst"]
                ur_src = tma_cfg["ur_gs_src"]
                ur_nb = tma_cfg["ur_gs_nb"]
                if (ur_dst & 1) != 0:
                    raise ValueError(f"patch_tma: UBLKCP.G.S 64-bit GMEM UR_dst={ur_dst} must be even-aligned")
                new_lo = OP_UBLKCP | (7 << 12) | (ur_src << 24) | (ur_dst << 32)
                new_hi = 0x08000400 | (ur_nb << 0) | ctrl_tma_go
                struct.pack_into("<QQ", buf, idx * 16, new_lo, new_hi)
                count += 1
            elif imm == TMA_CMDFLUSH_TAG:
                struct.pack_into("<QQ", buf, idx * 16, OP_UTMACMDFLUSH | (7 << 12), (15 << 41) | (7 << 46) | (7 << 49))
                count += 1
            elif TMA_SYNCS_EXCH_TAG <= imm < TMA_SYNCS_ARRIVE_TAG:
                mbar_off = imm - TMA_SYNCS_EXCH_TAG
                ur_z = tma_cfg.get("ur_zero", 0xFF)
                ur_init = tma_cfg["ur_init"]
                if (ur_init & 1) != 0:
                    raise ValueError(f"patch_tma: SYNCS.64.EXCH init UR{ur_init} must be even-aligned")
                new_lo = OP_SYNCS_EXCH | (7 << 12) | (0xFF << 16) | (ur_z << 24) | (ur_init << 32) | (mbar_off << 40)
                new_hi = 0x08000100 | ctrl_wait_all
                struct.pack_into("<QQ", buf, idx * 16, new_lo, new_hi)
                count += 1
            elif TMA_SYNCS_ARRIVE_TAG <= imm < TMA_SYNCS_PHASECHK_TAG:
                mbar_off = imm - TMA_SYNCS_ARRIVE_TAG
                ur_z = tma_cfg.get("ur_zero", 0xFF)
                r_tx = (lo >> 32) & 0xFF
                new_lo = OP_SYNCS_ARRIVE | (guard << 12) | (0xFF << 16) | (0xFF << 24) | (r_tx << 32) | (mbar_off << 40)
                new_hi = 0x08000400 | (ur_z << 0) | ctrl_wait_all
                struct.pack_into("<QQ", buf, idx * 16, new_lo, new_hi)
                count += 1
        elif op == OP_LDS:
            imm = (lo >> 40) & 0xFFFFFF
            if TMA_SYNCS_PHASECHK_TAG <= imm < 0x7C0000:
                pending_phase_reg = (lo >> 16) & 0xFF
                pending_phase_off = imm - TMA_SYNCS_PHASECHK_TAG
                # Convert placeholder LDS -> MOV R_phase, RZ (= 0)
                struct.pack_into("<QQ", buf, idx * 16, 0x202 | (7 << 12) | (pending_phase_reg << 16) | (0xFF << 32), ctrl_tma_go)
                count += 1
        elif pending_phase_reg is not None and (lo >> 32) == 0x5A5A5A5A:
            p_dst = (hi >> 17) & 0x7
            ur_z = tma_cfg.get("ur_zero", 0xFF)
            new_lo = OP_SYNCS_CHK | (guard << 12) | (0xFF << 24) | (pending_phase_reg << 32) | (pending_phase_off << 40)
            new_hi = 0x08001100 | (ur_z << 0) | (p_dst << 17) | ((6 << 41) | (0 << 46) | (7 << 49) | (0x3F << 52))
            struct.pack_into("<QQ", buf, idx * 16, new_lo, new_hi)
            if idx + 1 < n:
                nlo, nhi = struct.unpack_from("<QQ", buf, (idx + 1) * 16)
                nhi |= (1 << 52)
                struct.pack_into("<QQ", buf, (idx + 1) * 16, nlo, nhi)
            pending_phase_reg = None
            count += 1
    if count == 0:
        raise ValueError("patch_tma: patched 0 TMA/SYNCS instructions")
    return bytes(buf), count


def apply_sass_opts(
    compiled,
    *,
    ldsm: bool = False,
    ldgsts: bool = False,
    ttu: bool = False,
    tma: dict[str, int] | None = None,
    bf16: bool = False,
    tf32: bool = False,
    fp8: tuple[str, str, str] | None = None,
    mxfp4: tuple[int, int, bool] | tuple[int, int, bool, bool] | None = None,
    sparse_fp8: tuple[int, str, str, str] | None = None,
    sparse_mxfp4: tuple[int, int, bool, bool] | None = None,
    reuse: bool = False,
) -> PatchStats:
    """Apply selected sm_120 SASS post-passes in-place to a CompiledKernel and return PatchStats."""
    stats = PatchStats()
    sass = compiled.sass
    if ldsm:
        sass, stats.ldsm_patched = patch_lds_to_ldsm(sass)
    if ldgsts:
        sass, stats.ldgsts_patched = patch_ldgsts(sass)
    if ttu:
        sass, stats.ttu_bundles = patch_ttu(sass)
    if tma is not None:
        sass, stats.tma_patched = patch_tma(sass, tma)
    if bf16:
        sass, stats.mma_patched = patch_hmma_bf16(sass)
    elif tf32:
        sass, stats.mma_patched = patch_hmma_tf32(sass)
    elif sparse_fp8 is not None:
        sass, stats.mma_patched = patch_qmma_fp8_sparse(
            sass, sparse_fp8[0], acc=sparse_fp8[1], a_fmt=sparse_fp8[2], b_fmt=sparse_fp8[3]
        )
    elif sparse_mxfp4 is not None:
        sass, stats.mma_patched = patch_omma_mxfp4_sparse(
            sass, sparse_mxfp4[0], sparse_mxfp4[1], ue4m3=sparse_mxfp4[2], scale_4x=sparse_mxfp4[3]
        )
    elif fp8 is not None:
        sass, stats.mma_patched = patch_qmma_fp8(sass, acc=fp8[0], a_fmt=fp8[1], b_fmt=fp8[2])
    elif mxfp4 is not None:
        s4x = mxfp4[3] if len(mxfp4) >= 4 else False
        sass, stats.mma_patched = patch_omma_mxfp4(sass, mxfp4[0], mxfp4[1], ue4m3=mxfp4[2], scale_4x=s4x)
    if reuse:
        sass, stats.reuse_set = patch_reuse_hints(sass)
    compiled.sass = sass
    return stats
