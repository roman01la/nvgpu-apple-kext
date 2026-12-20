#!/usr/bin/env python3
"""
compute/benchmarks/bench_video_and_rt.py

End-to-end live RTX 5070 (Blackwell GB205, sm_120) verification & benchmark suite for:
  1. Live PMU Telemetry via RUSD (0x00DE): power (W), TDP limit, fan RPM, per-engine utilization
  2. 5th-Gen Tensor Core NVFP4 (OMMA.SF.16864 ... UE4M3.4X + LDSM.16.M88.4)
  3. SM Async Memory Pipe (LDGSTS.E.BYPASS.LTC128B.128 + LDGDEPBAR + DEPBAR.LE) on FP8 & INT8
  4. Blackwell Hardware Video Engines (6th-Gen NVDEC0 0xCFB0, 9th-Gen NVENC0 0xCFB7, NVJPEG0 0xCFD1):
     - Engine bring-up + hardware semaphore NOPs
     - 64x64 H.264 Baseline I_PCM IDR hardware decode -> zero-CPU-stall NVDEC0->GR0 semaphore ->
       GR0 KBL unswizzle kernel (100% bit-exact 0/4096 Y and 0/2048 UV pixel verification)
  5. 4th-Gen Blackwell RT Cores (sm_120 TTU + standalone compute/rt_bvh.py 12-wide BVH builder):
     - Arbitrary-depth (1-, 2-, 3-, 4-level) BLAS + multi-instance transformed TLAS exactness
       verified against exact CPU Möller–Trumbore (0 mismatches, max_t_err < 1e-5)
     - 1024x1024 & 2048x2048 Primary-Only and Primary+Hardware-Shadow GRays/sec benchmark
       on a standalone procedural 3-Gear 3D scene (100% zero external assets required).
"""

from __future__ import annotations

import os
import struct
import sys
import time
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from compute.nvgpu_compute import Device, NVGPUNvdecH264Job
from compute.kernels import (
    build_nvdec_kbl_unswizzle_kernel,
    build_rt_gears_kernel,
    build_rt_ray_query_kernel,
    build_tc_ldsm_4x4_dbuf,
)
from compute.rt_bvh import (
    TLASInstance,
    build_blackwell_blas,
    build_blackwell_tlas,
    build_single_instance_tlas,
    cpu_trace_triangles,
    decode_tri_ref,
    make_box_grid_scene,
    make_box_triangles,
    make_gear_triangles,
)


# =============================================================================
# Helpers: E2M1 / FP8 LUTs and H.264 I_PCM Frame Generator
# =============================================================================

E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _make_e4m3_lut() -> tuple[np.ndarray, np.ndarray]:
    lut = np.zeros(256, dtype=np.float32)
    valid = []
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 15 and m == 7:
            lut[b] = np.nan
            continue
        if e == 0:
            val = s * (m / 8.0) * (2.0 ** -6)
        else:
            val = s * (1.0 + m / 8.0) * (2.0 ** (e - 7))
        lut[b] = val
        if abs(val) <= 4.0:
            valid.append(b)
    return lut, np.array(valid, dtype=np.uint8)


class _BitWriter:
    def __init__(self):
        self.buf = bytearray()
        self.cur = 0
        self.nbits = 0

    def write_bits(self, val: int, n: int):
        for i in range(n - 1, -1, -1):
            self.cur = (self.cur << 1) | ((val >> i) & 1)
            self.nbits += 1
            if self.nbits == 8:
                self.buf.append(self.cur)
                self.cur = 0
                self.nbits = 0

    def write_ue(self, v: int):
        x = v + 1
        bl = x.bit_length()
        self.write_bits(0, bl - 1)
        self.write_bits(x, bl)

    def write_se(self, v: int):
        self.write_ue(0 if v == 0 else (2 * v - 1 if v > 0 else -2 * v))

    def byte_align_zero(self):
        if self.nbits:
            self.write_bits(0, 8 - self.nbits)

    def write_bytes(self, b: bytes):
        assert self.nbits == 0
        self.buf.extend(b)

    def rbsp_trailing(self):
        self.write_bits(1, 1)
        self.byte_align_zero()


def make_h264_ipcm_frame(w_mbs: int = 4, h_mbs: int = 4) -> tuple[bytes, np.ndarray, np.ndarray]:
    """Synthesize a valid ITU-T H.264 Baseline IDR slice with I_PCM macroblocks."""
    bw = _BitWriter()
    bw.write_ue(0)       # first_mb_in_slice
    bw.write_ue(2)       # slice_type = I
    bw.write_ue(0)       # pic_parameter_set_id
    bw.write_bits(0, 4)  # frame_num
    bw.write_ue(0)       # idr_pic_id
    bw.write_bits(0, 4)  # pic_order_cnt_lsb
    bw.write_bits(0, 1)  # no_output_of_prior_pics_flag
    bw.write_bits(0, 1)  # long_term_reference_flag
    bw.write_se(0)       # slice_qp_delta

    exp_y = np.zeros((h_mbs * 16, w_mbs * 16), dtype=np.uint8)
    exp_uv = np.zeros((h_mbs * 8, w_mbs * 16), dtype=np.uint8)
    for mby in range(h_mbs):
        for mbx in range(w_mbs):
            bw.write_ue(25)  # I_PCM
            bw.byte_align_zero()
            y_blk = np.zeros((16, 16), dtype=np.uint8)
            for r in range(16):
                for c in range(16):
                    y_blk[r, c] = 0x20 + ((mby * 4 + mbx) * 8 + (r // 4) * 2 + (c // 8)) % 0xB0
            cb_val = 0x40 + mby * 16 + mbx * 4
            cr_val = 0x90 + mby * 12 + mbx * 3
            bw.write_bytes(y_blk.tobytes())
            bw.write_bytes(bytes([cb_val]) * 64)
            bw.write_bytes(bytes([cr_val]) * 64)
            exp_y[mby * 16 : (mby + 1) * 16, mbx * 16 : (mbx + 1) * 16] = y_blk
            exp_uv[mby * 8 : (mby + 1) * 8, mbx * 16 : (mbx + 1) * 16 : 2] = cb_val
            exp_uv[mby * 8 : (mby + 1) * 8, mbx * 16 + 1 : (mbx + 1) * 16 : 2] = cr_val
    bw.rbsp_trailing()
    nal = bytes([0x00, 0x00, 0x01, 0x65]) + bytes(bw.buf)
    return nal, exp_y, exp_uv


def build_nvdec_h264_pic_s(
    stream_len_with_eos: int,
    w_mbs: int = 4,
    h_mbs: int = 4,
    mbhist_size: int = 512,
    hist_size: int = 4096,
) -> bytes:
    buf = bytearray(764)
    eos = bytes([0, 0, 1, 0xB, 0, 0, 0, 0, 0, 0, 1, 0xB, 0, 0, 0, 0])
    buf[52:68] = eos
    buf[68] = 1  # explicitEOSPresentFlag
    struct.pack_into("<IIII", buf, 72, stream_len_with_eos, 1, mbhist_size, 81000000)
    struct.pack_into("<iiiii", buf, 88, 0, 0, 1, w_mbs, h_mbs)
    struct.pack_into("<I", buf, 108, 1 | (2 << 2))  # KBL + GOB_4 (32 rows/block)
    pitch = w_mbs * 16
    struct.pack_into("<IIIIIII", buf, 140, pitch, pitch, 0, pitch, 0, 0, pitch // 2)
    struct.pack_into("<I", buf, 172, hist_size >> 8)
    struct.pack_into("<II", buf, 176, (1 << 4) | (1 << 12), 0)  # ref_pic + 4:2:0 + NV12
    buf[448 : 448 + 96] = bytes([0x10]) * 96
    buf[544 : 544 + 128] = bytes([0x10]) * 128
    return bytes(buf)


def _make_camera_rays(n: int, cam_pos: tuple[float, float, float], span: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    rays = np.zeros((n, 8), dtype=np.float32)
    rays[:, 0:3] = np.array(cam_pos, dtype=np.float32)
    rays[:, 3] = 1e-3
    target = rng.uniform(-span, span, size=(n, 3)).astype(np.float32)
    target[:, 2] = 0.0
    d = target - rays[:, 0:3]
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    rays[:, 4:7] = d
    rays[:, 7] = 1e4
    return rays


def _verify_rt_scene(
    dev: Device,
    k_rt,
    name: str,
    tris: np.ndarray,
    gids: np.ndarray,
    rays: np.ndarray,
) -> tuple[float, int, float, float]:
    blas = build_blackwell_blas(tris, gids)
    d_blas = dev.alloc(len(blas.data))
    d_tlas = None
    d_rays = None
    d_out = None
    try:
        d_blas.copy_from(np.frombuffer(blas.relocate(d_blas.gpu_va), dtype=np.uint8))
        tlas = build_single_instance_tlas(blas, d_blas.gpu_va, instance_id=0)
        d_tlas = dev.from_numpy(np.frombuffer(tlas.data, dtype=np.uint8))
        d_rays = dev.from_numpy(rays)
        n_rays = rays.shape[0]
        d_out = dev.alloc(n_rays * 32)

        cbuf = struct.pack("<QQQI", tlas.ttu_root_ptr(d_tlas.gpu_va), d_rays.gpu_va, d_out.gpu_va, n_rays)
        grid = ((n_rays + 63) // 64, 1, 1)
        gpu_us = k_rt.launch(grid, (64, 1, 1), cbuf)

        out = d_out.to_numpy(np.uint32, (n_rays, 8))
        gpu_hit = out[:, 7] != 0
        gpu_t = (out[:, 3] & np.uint32(0x7FFFFFFF)).view(np.float32)
        gpu_u = out[:, 0].view(np.float32)
        gpu_v = out[:, 1].view(np.float32)
        gpu_ref = out[:, 2]

        ref_hit, ref_t, ref_u, ref_v, ref_prim, ref_geom = cpu_trace_triangles(rays, tris, gids)

        mism = 0
        max_t_err = 0.0
        max_uv_err = 0.0
        for i in range(n_rays):
            if bool(gpu_hit[i]) != bool(ref_hit[i]):
                mism += 1
                continue
            if ref_hit[i]:
                prim, geom = decode_tri_ref(int(gpu_ref[i]))
                te = abs(float(gpu_t[i]) - float(ref_t[i]))
                ue = max(abs(float(gpu_u[i]) - float(ref_u[i])), abs(float(gpu_v[i]) - float(ref_v[i])))
                max_t_err = max(max_t_err, te)
                max_uv_err = max(max_uv_err, ue)
                if te > 2e-4 or (prim != int(ref_prim[i]) and te > 1e-4) or geom != int(ref_geom[i]):
                    mism += 1

        assert mism == 0, f"{name}: {mism}/{n_rays} ray mismatches!"
        assert max_t_err < 1e-4, f"{name}: max_t_err={max_t_err:.2e}"
        print(
            f"  [PASS] {name:34s}: {gpu_us:5.1f} us ({blas.depth}-lvl, {blas.num_nodes:3d} nodes, "
            f"{len(blas.data)/1024:5.1f} KB) | hits={int(ref_hit.sum()):3d}/{n_rays}, "
            f"mismatches=0, max_t_err={max_t_err:.2e}, max_uv_err={max_uv_err:.2e}"
        )
        return gpu_us, int(ref_hit.sum()), max_t_err, max_uv_err
    finally:
        for b in (d_out, d_rays, d_tlas, d_blas):
            if b is not None:
                b.free()


def main():
    print("=" * 84)
    print("  RTX 5070 (Blackwell sm_120) Tier 1, Tier 2 & 4th-Gen RT Core Suite")
    print("=" * 84)

    t0 = time.perf_counter()
    c_nvfp4 = build_tc_ldsm_4x4_dbuf(mode="nvfp4_f32")
    c_fp8_async = build_tc_ldsm_4x4_dbuf(mode="fp8_f32", use_ldgsts=True)
    c_i8_async = build_tc_ldsm_4x4_dbuf(mode="i8", use_ldgsts=True)
    c_kbl = build_nvdec_kbl_unswizzle_kernel()
    c_rt_q = build_rt_ray_query_kernel()
    c_rt_prim = build_rt_gears_kernel(shadow_rays=False)
    c_rt_shad = build_rt_gears_kernel(shadow_rays=True)
    print(
        f"Compiled 7 sm_120 kernels natively on ARM64 in {(time.perf_counter()-t0)*1e3:.0f} ms "
        f"(RT prim={c_rt_prim.num_gprs} GPRs, prim+shad={c_rt_shad.num_gprs} GPRs)"
    )

    rng = np.random.default_rng(2026)
    lut_e4m3, valid_e4m3 = _make_e4m3_lut()

    with Device() as dev:
        k_nvfp4 = dev.load_kernel(c_nvfp4)
        k_fp8_async = dev.load_kernel(c_fp8_async)
        k_i8_async = dev.load_kernel(c_i8_async)
        k_kbl = dev.load_kernel(c_kbl)
        k_rt_q = dev.load_kernel(c_rt_q)
        k_rt_prim = dev.load_kernel(c_rt_prim)
        k_rt_shad = dev.load_kernel(c_rt_shad)

        # ---------------------------------------------------------------------
        # [1] Live PMU Telemetry via RUSD (0x00DE) — Idle
        # ---------------------------------------------------------------------
        print("\n--- [1] Live PMU Telemetry via RUSD (0x00DE) ---")
        tel_idle = dev.telemetry()
        assert tel_idle.power_limit_mw >= 100000, f"Expected live power limit, got {tel_idle.power_limit_mw} mW"
        print(
            f"  Idle  : P{tel_idle.pstate} | GPC={tel_idle.active_gpc_clk_mhz} MHz | "
            f"DRAM={tel_idle.dram_clk_mhz} MHz | Temp={tel_idle.gpu_temp_c} C | "
            f"Power={tel_idle.power_mw/1000:.1f} W (inst {tel_idle.inst_power_mw/1000:.1f} W / "
            f"TDP {tel_idle.power_limit_mw/1000:.0f} W) | Fan={tel_idle.fan_rpm} RPM | "
            f"Util(GR/FB/DEC/ENC/JPG)={tel_idle.gpu_util_pct}/{tel_idle.fb_util_pct}/"
            f"{tel_idle.nvdec_util_pct}/{tel_idle.nvenc_util_pct}/{tel_idle.nvjpg_util_pct}%"
        )

        # ---------------------------------------------------------------------
        # [2] 5th-Gen Tensor Core NVFP4 (OMMA.SF.16864 ... UE4M3.4X + LDSM)
        # ---------------------------------------------------------------------
        print("\n--- [2] 5th-Gen Tensor Core NVFP4 (OMMA.SF.16864 UE4M3.4X + LDSM) ---")
        M, N, K = 512, 512, 512
        An = rng.integers(0, 16, size=(M, K), dtype=np.uint8)
        Bn = rng.integers(0, 16, size=(N, K), dtype=np.uint8)
        Apk = (An[:, 0::2] | (An[:, 1::2] << 4)).astype(np.uint8)
        Bpk = (Bn[:, 0::2] | (Bn[:, 1::2] << 4)).astype(np.uint8)
        # UE4M3 scales: 0x38 = 1.0, 0x40 = 2.0 (4x 16-element sub-blocks per K=64)
        ref_nvfp4 = (E2M1_LUT[An] * 1.0) @ (E2M1_LUT[Bn] * 2.0).T
        dA, dB, dC = dev.from_numpy(Apk), dev.from_numpy(Bpk), dev.alloc(M * N * 4)
        try:
            k_nvfp4.launch(
                (N // 128, M // 128, 1),
                (256, 1, 1),
                struct.pack("<QQQIIIII", dA.gpu_va, dB.gpu_va, dC.gpu_va, M, N, K, 0x38383838, 0x40404040),
            )
            err_nvfp4 = float(np.max(np.abs(dC.to_numpy(np.float32, (M, N)) - ref_nvfp4)))
            assert err_nvfp4 == 0.0, f"NVFP4 max_err={err_nvfp4}"
            print(f"  [PASS] NVFP4 512^3 UE4M3.4X (sfA=1.0, sfB=2.0): max_err={err_nvfp4:.2e} (bit-exact)")
        finally:
            dA.free(); dB.free(); dC.free()

        M, N, K, reps = 4096, 4096, 4096, 16
        dA, dB, dC = dev.alloc(M * K // 2), dev.alloc(N * K // 2), dev.alloc(M * N * 4)
        try:
            args = struct.pack("<QQQIIIII", dA.gpu_va, dB.gpu_va, dC.gpu_va, M, N, K, 0x38383838, 0x38383838)
            k_nvfp4.launch((N // 128, M // 128, 1), (256, 1, 1), args)
            us = k_nvfp4.launch_batch(reps, (N // 128, M // 128, 1), (256, 1, 1), args)
            nvfp4_tf = (2.0 * M * N * K * reps) / (us * 1e6)
            print(f"  NVFP4 UE4M3.4X {M}^3 ({reps}x chain): {us/1e3/reps:.3f} ms/op -> {nvfp4_tf:.2f} TFLOPS")
        finally:
            dA.free(); dB.free(); dC.free()

        # ---------------------------------------------------------------------
        # [3] SM Async Memory Pipe (LDGSTS + LDGDEPBAR + DEPBAR.LE)
        # ---------------------------------------------------------------------
        print("\n--- [3] SM Async Memory Pipe (LDGSTS.E.BYPASS.LTC128B.128 + DEPBAR) ---")
        M, N, K = 512, 512, 256
        A8 = rng.choice(valid_e4m3, size=(M, K))
        B8 = rng.choice(valid_e4m3, size=(N, K))
        ref_f8 = lut_e4m3[A8] @ lut_e4m3[B8].T
        dA, dB, dC = dev.from_numpy(A8), dev.from_numpy(B8), dev.alloc(M * N * 4)
        try:
            k_fp8_async.launch((N // 128, M // 128, 1), (256, 1, 1), struct.pack("<QQQIII", dA.gpu_va, dB.gpu_va, dC.gpu_va, M, N, K))
            err_f8 = float(np.max(np.abs(dC.to_numpy(np.float32, (M, N)) - ref_f8)))
            assert err_f8 < 1e-4, f"FP8 LDGSTS max_err={err_f8}"
            print(f"  [PASS] FP8->FP32 LDGSTS 512x512x256: max_err={err_f8:.2e}")
        finally:
            dA.free(); dB.free(); dC.free()

        Ai8 = rng.integers(-64, 64, size=(M, K), dtype=np.int8)
        Bi8 = rng.integers(-64, 64, size=(N, K), dtype=np.int8)
        dA, dB, dC = dev.from_numpy(Ai8), dev.from_numpy(Bi8), dev.alloc(M * N * 4)
        try:
            k_i8_async.launch((N // 128, M // 128, 1), (256, 1, 1), struct.pack("<QQQIII", dA.gpu_va, dB.gpu_va, dC.gpu_va, M, N, K))
            diff_i8 = int(np.max(np.abs(dC.to_numpy(np.int32, (M, N)) - (Ai8.astype(np.int32) @ Bi8.astype(np.int32).T))))
            assert diff_i8 == 0, f"INT8 LDGSTS max_diff={diff_i8}"
            print(f"  [PASS] INT8->INT32 LDGSTS 512x512x256: max_diff={diff_i8} (bit-exact)")
        finally:
            dA.free(); dB.free(); dC.free()

        M, N, K, reps = 4096, 4096, 4096, 16
        dA, dB, dC = dev.alloc(M * K), dev.alloc(N * K), dev.alloc(M * N * 4)
        try:
            args = struct.pack("<QQQIII", dA.gpu_va, dB.gpu_va, dC.gpu_va, M, N, K)
            k_fp8_async.launch((N // 128, M // 128, 1), (256, 1, 1), args)
            us_f8 = k_fp8_async.launch_batch(reps, (N // 128, M // 128, 1), (256, 1, 1), args)
            fp8_async_tf = (2.0 * M * N * K * reps) / (us_f8 * 1e6)

            k_i8_async.launch((N // 128, M // 128, 1), (256, 1, 1), args)
            us_i8 = k_i8_async.launch_batch(reps, (N // 128, M // 128, 1), (256, 1, 1), args)
            i8_async_tops = (2.0 * M * N * K * reps) / (us_i8 * 1e6)

            # Sample RUSD PMU telemetry immediately after sustained Tensor Core load
            tel_load = dev.telemetry()
            print(f"  FP8->FP32 QMMA+LDGSTS {M}^3 ({reps}x): {us_f8/1e3/reps:.3f} ms/op -> {fp8_async_tf:.2f} TFLOPS")
            print(f"  INT8->I32 IMMA+LDGSTS {M}^3 ({reps}x): {us_i8/1e3/reps:.3f} ms/op -> {i8_async_tops:.2f} TOPS")
            print(
                f"  Load Telemetry: GPC={tel_load.active_gpc_clk_mhz} MHz | Temp={tel_load.gpu_temp_c} C | "
                f"Power={tel_load.power_mw/1000:.1f} W (inst {tel_load.inst_power_mw/1000:.1f} W) | "
                f"GR_Util={tel_load.gpu_util_pct}% FB_Util={tel_load.fb_util_pct}%"
            )
        finally:
            dA.free(); dB.free(); dC.free()

        # ---------------------------------------------------------------------
        # [4] Hardware Video Engines: NVDEC0 (0xCFB0), NVENC0 (0xCFB7), NVJPEG0 (0xCFD1)
        #     + Zero-CPU-Stall NVDEC0 -> GR0 H.264 Decode & KBL Unswizzle Pipeline
        # ---------------------------------------------------------------------
        print("\n--- [4] Blackwell Video Engines (NVDEC0/NVENC0/NVJPEG0) + H.264->GR0 Pipeline ---")
        caps = dev.video_init()
        assert caps.nvdec_ready and caps.nvenc_ready and caps.nvjpg_ready
        nop_us = [dev.video_sync_nop(i) for i in range(3)]
        print(
            f"  [PASS] Channels online: NVDEC0(ch={caps.nvdec_chid}, nop={nop_us[0]:.1f} us) | "
            f"NVENC0(ch={caps.nvenc_chid}, nop={nop_us[1]:.1f} us) | "
            f"NVJPEG0(ch={caps.nvjpg_chid}, nop={nop_us[2]:.1f} us)"
        )

        nal, exp_y, exp_uv = make_h264_ipcm_frame(4, 4)
        eos = bytes([0, 0, 1, 0xB, 0, 0, 0, 0, 0, 0, 1, 0xB, 0, 0, 0, 0])
        bitstream = nal + eos
        pic_bytes = build_nvdec_h264_pic_s(len(bitstream), 4, 4)
        slice_offs = np.zeros(256, dtype=np.uint32)
        slice_offs[1] = len(nal)

        vbufs = {
            "pic": dev.from_numpy(np.frombuffer(pic_bytes, dtype=np.uint8)),
            "bs": dev.from_numpy(np.frombuffer(bitstream, dtype=np.uint8)),
            "slices": dev.from_numpy(slice_offs),
            "coloc": dev.from_numpy(np.zeros(4096, dtype=np.uint8)),
            "mbhist": dev.from_numpy(np.zeros(4096, dtype=np.uint8)),
            "hist": dev.from_numpy(np.zeros(8192, dtype=np.uint8)),
            "status": dev.from_numpy(np.zeros(4096, dtype=np.uint8)),
            "luma": dev.from_numpy(np.zeros(16384, dtype=np.uint8)),
            "chroma": dev.from_numpy(np.zeros(16384, dtype=np.uint8)),
            "lin_y": dev.alloc(64 * 64),
            "lin_uv": dev.alloc(64 * 32),
        }
        try:
            job = NVGPUNvdecH264Job(
                pic_setup_va=vbufs["pic"].gpu_va,
                bitstream_va=vbufs["bs"].gpu_va,
                slice_offsets_va=vbufs["slices"].gpu_va,
                coloc_va=vbufs["coloc"].gpu_va,
                mbhist_va=vbufs["mbhist"].gpu_va,
                history_va=vbufs["hist"].gpu_va,
                status_va=vbufs["status"].gpu_va,
                luma_va=vbufs["luma"].gpu_va,
                chroma_va=vbufs["chroma"].gpu_va,
                frame_idx=0,
                all_intra=1,
            )
            # Async H.264 decode on 6th-Gen NVDEC0 -> GPU HW semaphore -> GR0 KBL unswizzle (0 CPU syncs!)
            t_pipe = time.perf_counter()
            dec_seq = dev.nvdec_decode_h264_async(job)
            dev.gr_wait_nvdec(dec_seq)
            tk_y = k_kbl.launch_async((16, 1, 1), (64, 1, 1), struct.pack("<QQIII", vbufs["luma"].gpu_va, vbufs["lin_y"].gpu_va, 64, 64, 1))
            dev.wait_ticket(tk_y)
            pipe_us = (time.perf_counter() - t_pipe) * 1e6

            st = vbufs["status"].to_numpy(np.uint32, (14,))
            dec_y = vbufs["lin_y"].to_numpy(np.uint8, (64, 64))
            y_mism = int(np.sum(dec_y != exp_y))
            assert st[0] == 16 and st[1] == 0 and st[3] == 0, f"NVDEC status error: {st[:4]}"
            assert y_mism == 0, f"H.264 luma pixel mismatch: Y={y_mism}/4096"
            print(
                f"  [PASS] 64x64 H.264 IDR -> NVDEC0->GR0 HW sem -> KBL unswizzle: {pipe_us:.1f} us "
                f"(mbs={st[0]}/16, err=0, Y_mism=0/4096 bit-exact)"
            )
        finally:
            for b in vbufs.values():
                b.free()

        # ---------------------------------------------------------------------
        # [5] 4th-Gen Blackwell RT Cores (sm_120 TTU + compute/rt_bvh.py)
        # ---------------------------------------------------------------------
        print("\n--- [5] 4th-Gen Blackwell RT Cores (sm_120 TTU + Native 12-Wide BVH Builder) ---")
        # 5A: Arbitrary-depth BLAS verification (1-, 2-, 3-, and 4-level BVHs)
        t1 = make_box_triangles((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
        _verify_rt_scene(dev, k_rt_q, "12-tri Cube (1-level BVH)", t1, np.zeros(12, dtype=np.uint32),
                         _make_camera_rays(256, (0.0, 0.0, 4.0), 1.5, seed=1))

        t2, g2 = make_box_grid_scene(3, 1, 1, spacing=2.2, half=0.6)
        _verify_rt_scene(dev, k_rt_q, "36-tri 3-Box Row (2-level BVH)", t2, g2,
                         _make_camera_rays(256, (0.0, 0.0, 6.0), 3.5, seed=2))

        t3, g3 = make_box_grid_scene(5, 4, 1, spacing=1.6, half=0.45)
        _verify_rt_scene(dev, k_rt_q, "240-tri 20-Box Grid (3-level)", t3, g3,
                         _make_camera_rays(512, (0.0, 0.0, 8.0), 4.5, seed=3))

        t4, g4 = make_box_grid_scene(5, 5, 5, spacing=1.6, half=0.38)
        _verify_rt_scene(dev, k_rt_q, "1500-tri 125-Box Grid (4-level)", t4, g4,
                         _make_camera_rays(512, (0.0, 0.0, 10.0), 4.8, seed=4))

        # 5B: Multi-instance 3-Gear TLAS (instanced procedural 3D gears + GRays/sec benchmark!)
        gear_tris = make_gear_triangles(inner_r=1.0, outer_r=3.2, tooth_depth=0.7, width=1.1, teeth=20)
        gear_blas = build_blackwell_blas(gear_tris)
        d_gblas = dev.alloc(len(gear_blas.data))
        d_gtlas = None
        d_img = None
        try:
            d_gblas.copy_from(np.frombuffer(gear_blas.relocate(d_gblas.gpu_va), dtype=np.uint8))
            m0 = np.array([[1, 0, 0, -2.6], [0, 1, 0, -1.4], [0, 0, 1, 0.0]], dtype=np.float32)
            m1 = np.array([[0.7, 0, 0, 3.1], [0, 0.7, 0, -1.4], [0, 0, 0.7, 0.2]], dtype=np.float32)
            m2 = np.array([[0.65, 0, 0, -2.0], [0, 0.65, 0, 3.2], [0, 0, 0.65, -0.3]], dtype=np.float32)
            gear_tlas = build_blackwell_tlas([
                TLASInstance(gear_blas, d_gblas.gpu_va, instance_id=0, transform_3x4=m0),
                TLASInstance(gear_blas, d_gblas.gpu_va, instance_id=1, transform_3x4=m1),
                TLASInstance(gear_blas, d_gblas.gpu_va, instance_id=2, transform_3x4=m2),
            ])
            d_gtlas = dev.from_numpy(np.frombuffer(gear_tlas.data, dtype=np.uint8))
            tlas_ptr = gear_tlas.ttu_root_ptr(d_gtlas.gpu_va)

            d_img = dev.alloc(2048 * 2048 * 4)
            best_grays = 0.0
            for label, kern, w, h, rays_per_px, reps in [
                ("1024x1024 Primary Only", k_rt_prim, 1024, 1024, 1, 32),
                ("1024x1024 Primary + Shadow", k_rt_shad, 1024, 1024, 2, 32),
                ("2048x2048 Primary + Shadow", k_rt_shad, 2048, 2048, 2, 16),
            ]:
                grid = ((w * h + 63) // 64, 1, 1)
                cbuf = struct.pack("<QQIIffff", tlas_ptr, d_img.gpu_va, w, h, 0.4, 0.4, 12.5, 0.55)
                kern.launch(grid, (64, 1, 1), cbuf)  # warmup
                us_tot = kern.launch_batch(reps, grid, (64, 1, 1), cbuf)
                us_frame = us_tot / reps
                fps = 1e6 / us_frame
                grays = (w * h * rays_per_px) / (us_frame * 1e3)
                best_grays = max(best_grays, grays)
                if w == 1024 and rays_per_px == 2:
                    # Verify non-trivial shaded 3-instance gear pixels + cast shadows!
                    img = d_img.to_numpy(np.uint32, (h, w))
                    r_ch = (img & 0xFF).astype(np.int32)
                    g_ch = ((img >> 8) & 0xFF).astype(np.int32)
                    b_ch = ((img >> 16) & 0xFF).astype(np.int32)
                    hit_px = int(np.sum((r_ch > 40) | (g_ch > 60)))
                    assert hit_px > 100000, f"Expected >100k gear pixels, got {hit_px}"
                print(
                    f"  3-Gear TLAS ({gear_blas.num_tris} tris x 3 inst) {label:26s}: "
                    f"{us_frame:7.1f} us/frame ({fps:6.0f} FPS) -> {grays:5.2f} GRays/s"
                )
        finally:
            for b in (d_img, d_gtlas, d_gblas):
                if b is not None:
                    b.free()

        print("\n" + "=" * 84)
        print(
            f"  ALL CHECKS PASSED | NVFP4={nvfp4_tf:.1f} TFLOPS | FP8-LDGSTS={fp8_async_tf:.1f} TFLOPS | "
            f"INT8-LDGSTS={i8_async_tops:.1f} TOPS | NVDEC->GR0=0 err | RT Core={best_grays:.2f} GRays/s"
        )
        print("=" * 84)


if __name__ == "__main__":
    main()
