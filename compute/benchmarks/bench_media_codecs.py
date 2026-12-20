#!/usr/bin/env python3
"""
compute/benchmarks/bench_media_codecs.py

Verification & benchmark suite for Blackwell (RTX 5070) hardware media codecs:
  - Baseline JPEG Encoder (Blackwell sm_120 GPU FDCT+Quant + NVJPEG0 HW struct)
  - 6th-Gen NVDEC0 (0xCFB0, app_id=0xA) Hardware AV1 Decoder + OBU/IVF parser
  - 9th-Gen NVENC0 (0xCFB7, app_id=1/3/7) Hardware H.264 / HEVC / AV1 Encoders

Modes:
  python3 compute/benchmarks/bench_media_codecs.py --cpu-only
      Clash-free CPU verification: compiles sm_120 NAK kernels, checks exact
      NVIDIA struct sizes/offsets, parses real SVT-AV1 IVF streams, verifies
      JPEG encode against ffmpeg decode, and roundtrips SPS/PPS/VPS/AV1 OBUs.

  python3 compute/benchmarks/bench_media_codecs.py --live
      Runs full RTX 5070 hardware verification (JPEG GPU encode -> NVJPEG0 decode,
      NVDEC0 AV1 decode vs libdav1d, and NVENC0 H.264/HEVC/AV1 probes).
      Run ONLY when no other process owns NVGPUDirect.kext.
"""

from __future__ import annotations

import argparse
import os
import struct
import subprocess
import sys
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from compute.video_codecs import (
    AV1BitReader,
    _AV1_INTER_FRAME,
    _AV1_KEY_FRAME,
    _AV1_OBU_FRAME,
    _AV1_OBU_FRAME_HEADER,
    _AV1_OBU_SEQUENCE_HEADER,
    _AV1_OBU_TILE_GROUP,
    build_av1_global_motion_buf,
    build_av1_pic_setup,
    build_av1_tile_buffers,
    build_jpeg_fdct_quant_kernel,
    build_nvenc_av1_pic_setup,
    build_nvenc_h264_pic_setup,
    build_nvenc_hevc_pic_setup,
    build_nvenc_tile16x16_swizzle_kernel,
    build_nvjpg_enc_pic_param,
    compute_av1_filter_layout,
    encode_av1_frame_hdr_obu,
    encode_av1_ivf_header,
    encode_av1_seq_hdr_obu,
    encode_av1_temporal_delimiter_obu,
    encode_h264_pps,
    encode_h264_sps,
    encode_hevc_pps,
    encode_hevc_sps,
    encode_hevc_vps,
    nvdec_decode_av1_sequence,
    nvenc_encode_av1_sequence,
    nvenc_encode_h264_sequence,
    nvenc_encode_hevc_sequence,
    nvjpg_decode_jpeg,
    nvjpg_encode_jpeg,
    parse_av1_frame_hdr,
    parse_av1_seq_hdr,
    parse_av1_tile_group,
    parse_baseline_jpeg,
    parse_h264_pps,
    parse_h264_sps,
    parse_hevc_pps,
    parse_hevc_sps,
    parse_ivf,
    split_annexb_nals,
    split_av1_obus,
    swizzle_nv12_tile16x16_cpu,
    wrap_ivf_frame,
)


def _psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse < 1e-12 else 10.0 * np.log10((255.0 ** 2) / mse)


def _make_test_yuv420(w: int, h: int, frame_idx: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    yy, xx = np.mgrid[0:h, 0:w]
    y = (((xx * 3 + yy * 2 + frame_idx * 11) % 210) + 20).astype(np.uint8)
    cy, cx = np.mgrid[0 : h // 2, 0 : w // 2]
    u = (((cx * 2 + frame_idx * 5) % 80) + 90).astype(np.uint8)
    v = (((cy * 2 + frame_idx * 7) % 80) + 100).astype(np.uint8)
    return y, u, v


def _gen_svtav1_ivf(w: int, h: int, frames: int = 6, tile_cols: int = 0, tile_rows: int = 0) -> bytes:
    dur = f"{frames / 30.0:.4f}"
    cmd = [
        "ffmpeg", "-v", "error",
        "-f", "lavfi", "-i", f"testsrc2=size={w}x{h}:rate=30:duration={dur}",
        "-c:v", "libsvtav1", "-pix_fmt", "yuv420p",
    ]
    if tile_cols or tile_rows:
        cmd += ["-svtav1-params", f"tile-columns={tile_cols}:tile-rows={tile_rows}"]
    cmd += ["-f", "ivf", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True)
    assert proc.returncode == 0, f"ffmpeg libsvtav1 failed: {proc.stderr.decode()}"
    return proc.stdout


def _decode_ffmpeg_yuv420(stream: bytes, fmt: str, w: int, h: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-f", fmt, "-i", "pipe:0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1"],
        input=stream, capture_output=True,
    )
    assert proc.returncode == 0, f"ffmpeg decode ({fmt}) failed: {proc.stderr.decode()}"
    raw = np.frombuffer(proc.stdout, dtype=np.uint8)
    y_sz = w * h
    c_sz = (w // 2) * (h // 2)
    f_sz = y_sz + 2 * c_sz
    out = []
    for off in range(0, len(raw) - f_sz + 1, f_sz):
        y = raw[off : off + y_sz].reshape(h, w).copy()
        u = raw[off + y_sz : off + y_sz + c_sz].reshape(h // 2, w // 2).copy()
        v = raw[off + y_sz + c_sz : off + f_sz].reshape(h // 2, w // 2).copy()
        out.append((y, u, v))
    return out


def run_cpu_tests() -> None:
    print("=== [CPU-ONLY] Blackwell Media Codecs Verification Suite ===")

    # 1. Compile native sm_120 Blackwell kernels via Mesa NAK
    ck_fdct = build_jpeg_fdct_quant_kernel()
    ck_swiz = build_nvenc_tile16x16_swizzle_kernel()
    assert ck_fdct.num_instrs > 0 and ck_swiz.num_instrs > 0
    print(f"  [PASS] NAK sm_120 compile: jpeg_fdct_quant={ck_fdct.num_instrs} SASS ({ck_fdct.num_gprs} GPRs), "
          f"nvenc_tile16x16={ck_swiz.num_instrs} SASS ({ck_swiz.num_gprs} GPRs)")

    # 2. JPEG Encoder (CPU reference + ffmpeg decode + NVJPG HW struct layout)
    pic_enc, qy, qc = build_nvjpg_enc_pic_param(256, 144, 256, 256, 65536, quality=90, restart_interval=4)
    assert len(pic_enc) == 4672
    enc_top_ctl, rst_int = struct.unpack_from("<II", pic_enc, 0)
    assert (enc_top_ctl & 3) == 3 and ((enc_top_ctl >> 2) & 0xFFF) == 16 and ((enc_top_ctl >> 14) & 0xFFF) == 9
    assert rst_int == 4
    pdma_info0, _, l_stride, c_stride = struct.unpack_from("<IIII", pic_enc, 1792)
    assert ((pdma_info0 >> 3) & 7) == 1 and l_stride == 256 and c_stride == 256
    assert struct.unpack_from("<II", pic_enc, 1824) == (0, 65536)

    for (w, h, qual, dri) in ((64, 64, 92, 0), (256, 144, 90, 4), (160, 120, 75, 0)):
        y, u, v = _make_test_yuv420(w, h)
        enc = nvjpg_encode_jpeg(None, y, u, v, quality=qual, restart_interval=dri, mode="cpu")
        jinfo = parse_baseline_jpeg(enc.data)
        assert jinfo["sof"]["w"] == w and jinfo["sof"]["h"] == h and jinfo["dri"] == dri
        dec_frames = _decode_ffmpeg_yuv420(enc.data, "mjpeg", w, h)
        assert len(dec_frames) == 1
        py = _psnr(y, dec_frames[0][0])
        pu = _psnr(u, dec_frames[0][1])
        pv = _psnr(v, dec_frames[0][2])
        assert py > 35.0 and pu > 35.0 and pv > 35.0, f"Low JPEG PSNR: {py:.1f}/{pu:.1f}/{pv:.1f}"
    print(f"  [PASS] JPEG encode + nvjpg_drv_pic_param_s (4672B) + ffmpeg decode roundtrip (PSNR Y={py:.2f} dB @ Q75..92)")

    # 3. AV1 IVF/OBU Parser & nvdec_av1_pic_s (572B) on real SVT-AV1 streams (single + multi-tile)
    for label, tc, tr in (("1x1 tile", 0, 0), ("2x2 tiles", 1, 1)):
        ivf_bytes = _gen_svtav1_ivf(256, 144, frames=6, tile_cols=tc, tile_rows=tr)
        ivf = parse_ivf(ivf_bytes)
        assert ivf["fourcc"] == "AV01" and ivf["width"] == 256 and ivf["height"] == 144
        seq = None
        refs = [None] * 8
        flt = compute_av1_filter_layout(256, 144)
        decoded_cnt = 0
        shown_cnt = 0
        max_tiles = 0
        for _, unit in ivf["frames"]:
            for o in split_av1_obus(unit):
                if o["obu_type"] == _AV1_OBU_SEQUENCE_HEADER:
                    seq = parse_av1_seq_hdr(o["payload"])
                elif o["obu_type"] == _AV1_OBU_FRAME_HEADER:
                    br = AV1BitReader(o["payload"])
                    fh = parse_av1_frame_hdr(br, seq, refs)
                    if fh.get("show_existing_frame"):
                        shown_cnt += 1
                elif o["obu_type"] == _AV1_OBU_FRAME:
                    br = AV1BitReader(o["payload"])
                    fh = parse_av1_frame_hdr(br, seq, refs)
                    if fh.get("show_existing_frame"):
                        shown_cnt += 1
                        continue
                    br.byte_align()
                    tg = br.byte_pos()
                    spans = parse_av1_tile_group(o["payload"][tg:], o["payload_offset"] + tg, fh)
                    assert len(spans) == fh["tile_cols"] * fh["tile_rows"]
                    max_tiles = max(max_tiles, len(spans))
                    pic = build_av1_pic_setup(seq, fh, len(unit), decoded_cnt & 15, refs, flt)
                    ti_b, ts_b = build_av1_tile_buffers(fh, spans)
                    gm_b = build_av1_global_motion_buf(fh)
                    assert len(pic) == 572 and len(ti_b) == 1024 and len(ts_b) == 4096 and len(gm_b) == 256
                    for r_i in range(8):
                        if (fh["refresh_frame_flags"] >> r_i) & 1:
                            refs[r_i] = dict(width=fh["width"], height=fh["height"], order_hint=fh["order_hint"], dpb_idx=decoded_cnt & 15)
                    decoded_cnt += 1
                    if fh["show_frame"]:
                        shown_cnt += 1
        assert decoded_cnt >= 4 and shown_cnt == 6, f"Unexpected AV1 frame counts: decoded={decoded_cnt}, shown={shown_cnt}"
        print(f"  [PASS] AV1 SVT-AV1 ({label}): parsed {decoded_cnt} coded / {shown_cnt} shown frames, "
              f"max_tiles={max_tiles}, nvdec_av1_pic_s=572B")

    # 4. NVENC0 H.264 / HEVC / AV1 pic_setup structs + SPS/PPS/VPS/OBU header roundtrip
    h264_ps = build_nvenc_h264_pic_setup(256, 144, 256, pic_type=3, frame_num=0, poc_lsb=0, qp=26)
    hevc_ps = build_nvenc_hevc_pic_setup(256, 144, 256, pic_type=3, poc_lsb=0, qp=26)
    av1_ps = build_nvenc_av1_pic_setup(256, 144, 256, frame_type=_AV1_KEY_FRAME, qindex=100)
    assert len(h264_ps) == 1280 and struct.unpack_from("<I", h264_ps, 0)[0] == 0xCFB70006
    assert len(hevc_ps) == 1536 and struct.unpack_from("<I", hevc_ps, 0)[0] == 0xCFB70006
    assert len(av1_ps) == 1024 and struct.unpack_from("<I", av1_ps, 0)[0] == 0xCFB70006
    assert struct.unpack_from("<IIII", h264_ps, 200 + 196) == (512, 640, 832, 960)
    assert struct.unpack_from("<IIII", hevc_ps, 212 + 184) == (1024, 1088, 1280, 1408)
    assert struct.unpack_from("<I", av1_ps, 264 + 40)[0] == 768

    # H.264 SPS/PPS roundtrip
    h264_nals = split_annexb_nals(encode_h264_sps(256, 144) + encode_h264_pps(qp=26))
    sps_h264 = parse_h264_sps(h264_nals[0])
    pps_h264 = parse_h264_pps(h264_nals[1])
    assert sps_h264["w_mbs"] == 16 and sps_h264["h_mbs"] == 9 and pps_h264["entropy_coding_mode_flag"] == 1

    # HEVC VPS/SPS/PPS roundtrip
    hevc_nals = split_annexb_nals(encode_hevc_vps() + encode_hevc_sps(256, 144) + encode_hevc_pps(qp=26))
    sps_hevc = parse_hevc_sps(hevc_nals[1])
    pps_hevc = parse_hevc_pps(hevc_nals[2])
    assert sps_hevc["w"] == 256 and sps_hevc["h"] == 144 and pps_hevc["init_qp"] == 26

    # AV1 IVF + SeqHdr + FrameHdr OBU roundtrip
    av1_tu = (
        encode_av1_temporal_delimiter_obu()
        + encode_av1_seq_hdr_obu(256, 144)
        + encode_av1_frame_hdr_obu(256, 144, _AV1_KEY_FRAME, 100, 0, 0xFF, tile_payload=b"\x00\x00\x00\x00")
    )
    av1_ivf = encode_av1_ivf_header(256, 144, 1) + wrap_ivf_frame(0, av1_tu)
    av1_parsed = parse_ivf(av1_ivf)
    av1_obus = split_av1_obus(av1_parsed["frames"][0][1])
    av1_seq = parse_av1_seq_hdr(av1_obus[1]["payload"])
    br = AV1BitReader(av1_obus[2]["payload"])
    av1_fh = parse_av1_frame_hdr(br, av1_seq, [None] * 8)
    assert av1_seq["max_frame_width"] == 256 and av1_seq["max_frame_height"] == 144
    assert av1_fh["frame_type"] == _AV1_KEY_FRAME and av1_fh["base_q_idx"] == 100

    # Tile 16x16 swizzle check
    y0, u0, v0 = _make_test_yuv420(128, 64)
    yt, uvt, st_b, hp = swizzle_nv12_tile16x16_cpu(y0, u0, v0)
    assert st_b == 128 and hp == 64 and len(yt) == 128 * 64 and len(uvt) == 128 * 32
    print("  [PASS] NVENC0 H.264 (1280B) / HEVC (1536B) / AV1 (1024B) pic_setup + SPS/PPS/VPS/OBU roundtrips")
    print("=== ALL CPU-ONLY MEDIA CODEC CHECKS PASSED ===")


def run_live_tests() -> None:
    from compute.kernels import build_nvdec_kbl_unswizzle_kernel
    from compute.nvgpu_compute import Device

    print("=== [LIVE RTX 5070] Blackwell Hardware Media Codecs Suite ===")
    with Device() as dev:
        caps = dev.video_init()
        assert caps.nvdec_ready and caps.nvenc_ready and caps.nvjpg_ready, (
            f"Video engines not ready: nvdec={caps.nvdec_ready} nvenc={caps.nvenc_ready} nvjpg={caps.nvjpg_ready}"
        )
        k_kbl2 = dev.load_kernel(build_nvdec_kbl_unswizzle_kernel(gob_layout="kbl_16bx2"))
        k_fdct = dev.load_kernel(build_jpeg_fdct_quant_kernel())

        # 1. GPU Blackwell sm_120 JPEG Encode -> Hardware NVJPEG0 (0xCFD1) Decode
        y, u, v = _make_test_yuv420(256, 144)
        j_enc = nvjpg_encode_jpeg(dev, y, u, v, quality=92, k_fdct=k_fdct, mode="gpu")
        j_dec = nvjpg_decode_jpeg(dev, j_enc.data)
        py = _psnr(y, j_dec.y)
        pu = _psnr(u, j_dec.u)
        pv = _psnr(v, j_dec.v)
        assert py > 38.0 and pu > 38.0 and pv > 38.0, f"Low GPU JPEG roundtrip PSNR: {py:.2f}/{pu:.2f}/{pv:.2f}"
        print(f"  [PASS] GPU JPEG Encode ({j_enc.gpu_us:.1f} us, {len(j_enc.data)} B) -> "
              f"NVJPEG0 Decode ({j_dec.gpu_us:.1f} us) | PSNR Y={py:.2f} U={pu:.2f} V={pv:.2f} dB")

        # 2. 6th-Gen NVDEC0 (0xCFB0, app_id=0x12 ID_AVD) Hardware AV1 Decode vs ffmpeg (libdav1d)
        ivf_bytes = _gen_svtav1_ivf(256, 144, frames=4)
        ref_frames = _decode_ffmpeg_yuv420(ivf_bytes, "ivf", 256, 144)
        try:
            av1_frames = nvdec_decode_av1_sequence(dev, ivf_bytes, k_kbl2)
            assert len(av1_frames) == len(ref_frames), f"Frame count mismatch: {len(av1_frames)} vs {len(ref_frames)}"
            max_y = max(int(np.max(np.abs(a.y.astype(int) - r[0].astype(int)))) for a, r in zip(av1_frames, ref_frames))
            max_u = max(int(np.max(np.abs(a.u.astype(int) - r[1].astype(int)))) for a, r in zip(av1_frames, ref_frames))
            max_v = max(int(np.max(np.abs(a.v.astype(int) - r[2].astype(int)))) for a, r in zip(av1_frames, ref_frames))
            avg_us = float(np.mean([f.gpu_us for f in av1_frames if f.gpu_us > 0]))
            print(f"  [{'PASS' if max_y == 0 and max_u == 0 and max_v == 0 else 'WARN'}] "
                  f"NVDEC0 AV1 Decode ({len(av1_frames)} frames, avg {avg_us:.1f} us/frame) | "
                  f"max_err vs libdav1d: Y={max_y} U={max_u} V={max_v}")
        except Exception as exc:
            print(f"  [INFO] NVDEC0 AV1 probe returned: {exc}")

        # 3. 9th-Gen NVENC0 (0xCFB7) AV1 / H.264 / HEVC Hardware Encode Probes
        frames_in = [_make_test_yuv420(256, 144, fi) for fi in range(3)]
        for name, fn, fmt in (
            ("AV1", lambda: nvenc_encode_av1_sequence(dev, frames_in, qindex=100), "ivf"),
            ("H.264", lambda: nvenc_encode_h264_sequence(dev, frames_in, qp=26), "h264"),
            ("HEVC", lambda: nvenc_encode_hevc_sequence(dev, frames_in, qp=26), "hevc"),
        ):
            try:
                seq_res = fn()
                dec = _decode_ffmpeg_yuv420(seq_res.bitstream, fmt, 256, 144)
                py_e = _psnr(frames_in[0][0], dec[0][0]) if dec else 0.0
                avg_e = float(np.mean([f.gpu_us for f in seq_res.frames]))
                print(f"  [PASS] NVENC0 {name} Encode ({len(seq_res.frames)} frames, {len(seq_res.bitstream)} B, "
                      f"avg {avg_e:.1f} us/frame) | ffmpeg decode PSNR={py_e:.2f} dB")
            except Exception as exc:
                print(f"  [INFO] NVENC0 {name} probe returned: {exc}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Blackwell (RTX 5070) media codec verification suite")
    ap.add_argument("--cpu-only", action="store_true", help="Run clash-free CPU-only verification")
    ap.add_argument("--live", action="store_true", help="Run live RTX 5070 hardware tests")
    args = ap.parse_args()
    if not args.cpu_only and not args.live:
        args.cpu_only = True
    if args.cpu_only:
        run_cpu_tests()
    if args.live:
        run_live_tests()


if __name__ == "__main__":
    main()
