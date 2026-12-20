"""
compute/video_codecs.py

Standalone pure-Python + NumPy hardware media codec drivers for Blackwell (RTX 5070):
  - 6th-Gen NVDEC0 (0xCFB0):
      * Multi-frame H.264 (AVC) CABAC/CAVLC DPB hardware decode (I + P frames)
      * Multi-frame HEVC (H.265) Main 8-bit DPB hardware decode (I + P frames)
      * Multi-frame AV1 Main 8-bit IVF/OBU DPB hardware decode (Key + Inter frames)
      * Zero-CPU-unswizzle GPU GR0 KBL 16Bx1 / 16Bx2 -> linear NV12 conversion
  - Hardware NVJPEG0 (0xCFD1) & Native Blackwell GR0 JPEG:
      * Baseline sequential JPEG hardware decode (4:2:0 YUV -> pitch-linear NV12)
      * Baseline sequential JPEG encode: native Blackwell sm_120 GPU FDCT+Quant
        kernel + Annex-K Huffman framing (and NVJPEG0 app_id=2 `nvjpg_drv_pic_param_s`
        builder for NV_NVJPG_SUPPORT_ENC hardware)
  - 9th-Gen NVENC0 (0xCFB7):
      * Hardware H.264 (AVC) encoder (`app_id=1`) + Annex-B SPS/PPS writers
      * Hardware HEVC (H.265) encoder (`app_id=3`) + Annex-B VPS/SPS/PPS writers
      * Hardware AV1 encoder (`app_id=7`) + IVF/OBU Sequence & Frame header writers

Based strictly on NVIDIA MIT open-gpu-doc headers (`clc9b0.h`, `nvdec_drv.h`,
`clc9d1.h`, `nvjpg_drv.h`, `clc9b7.h`, `nvenc_drv.h`) with zero external runtime dependencies.
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
import numpy as np

from compute.nvgpu_compute import Device, NVGPUNvdecJob, NVGPUNvencJob, NVGPUNvjpgJob


# =============================================================================
# Bitstream / Annex-B Utilities
# =============================================================================

def rbsp_from_ebsp(ebsp: bytes) -> bytes:
    """Remove H.264/HEVC 0x00 0x00 0x03 emulation prevention bytes."""
    out = bytearray()
    n = len(ebsp)
    i = 0
    while i < n:
        if i + 2 < n and ebsp[i] == 0 and ebsp[i + 1] == 0 and ebsp[i + 2] == 3:
            out.append(0)
            out.append(0)
            i += 3
        else:
            out.append(ebsp[i])
            i += 1
    return bytes(out)


class BitReader:
    def __init__(self, data: bytes):
        self.data = data
        self.bitpos = 0

    def bits(self, n: int) -> int:
        if n < 0 or self.bitpos + n > 8 * len(self.data):
            raise ValueError(f"Truncated bitstream at bit {self.bitpos}, need {n} bits")
        v = 0
        for _ in range(n):
            b = (self.data[self.bitpos >> 3] >> (7 - (self.bitpos & 7))) & 1
            v = (v << 1) | b
            self.bitpos += 1
        return v

    def bit(self) -> int:
        return self.bits(1)

    def ue(self) -> int:
        lz = 0
        while self.bit() == 0:
            lz += 1
            if lz > 31:
                raise ValueError("Exp-Golomb code exceeds 32 bits")
        if lz == 0:
            return 0
        return (1 << lz) - 1 + self.bits(lz)

    def se(self) -> int:
        v = self.ue()
        return (v + 1) // 2 if (v & 1) else -(v // 2)


def split_annexb_nals(stream: bytes) -> list[bytes]:
    """Split an Annex-B H.264 or HEVC bitstream into raw NAL unit payloads."""
    starts: list[tuple[int, int]] = []
    i = 0
    n = len(stream)
    while i < n - 2:
        if stream[i] == 0 and stream[i + 1] == 0:
            if stream[i + 2] == 1:
                starts.append((i, i + 3))
                i += 3
                continue
            elif i + 3 < n and stream[i + 2] == 0 and stream[i + 3] == 1:
                starts.append((i, i + 4))
                i += 4
                continue
        i += 1
    nals: list[bytes] = []
    for idx, (_, s) in enumerate(starts):
        e = starts[idx + 1][0] if idx + 1 < len(starts) else n
        nals.append(stream[s:e])
    return nals


# =============================================================================
# 1. H.264 (AVC) Parser & 6th-Gen NVDEC0 Multi-Frame DPB Decoder
# =============================================================================

_H264_EOS = bytes([0, 0, 1, 0x0B, 0, 0, 0, 0, 0, 0, 1, 0x0B, 0, 0, 0, 0])


# H.264 tables 7-3 and 7-4 in scan order.
_H264_DEFAULT = (
    (6,13,13,20,20,20,28,28,28,28,32,32,32,37,37,42),
    (10,14,14,20,20,20,24,24,24,24,27,27,27,30,30,34),
    (6,10,10,13,11,13,16,16,16,16,18,18,18,18,18,23,
     23,23,23,23,23,25,25,25,25,25,25,25,27,27,27,27,
     27,27,27,27,29,29,29,29,29,29,29,31,31,31,31,31,
     31,33,33,33,33,33,36,36,36,36,38,38,38,40,40,42),
    (9,13,13,15,13,15,17,17,17,17,19,19,19,19,19,21,
     21,21,21,21,21,22,22,22,22,22,22,22,24,24,24,24,
     24,24,24,24,25,25,25,25,25,25,25,27,27,27,27,27,
     27,28,28,28,28,28,30,30,30,30,32,32,32,33,33,35),
)


def _scan_to_raster(values, n, zigzag=True):
    out = bytearray(n * n)
    coefficients = iter(values)
    for d in range(2 * n - 1):
        rows = range(max(0, d - n + 1), min(n, d + 1))
        for y in (rows if zigzag and d % 2 else reversed(rows)):
            out[y * n + d - y] = next(coefficients)
    return bytes(out)


def _h264_scaling_lists(br, count, inherited=None):
    """Apply SPS fallback rule A, or rule B when the PPS inherits an SPS."""
    lists = []
    for i in range(count):
        n = 4 if i < 6 else 8
        default = _H264_DEFAULT[i // 3 if i < 6 else 2 + i % 2]
        if not br.bit():
            if i in (0, 3, 6, 7):
                matrix = inherited[i] if inherited else _scan_to_raster(default, n)
            else:
                matrix = lists[i - (1 if i < 6 else 2)]
        else:
            last = scale = 8
            values = []
            for j in range(n * n):
                if scale:
                    delta = br.se()
                    if not -128 <= delta <= 127:
                        raise ValueError("Invalid H.264 delta_scale")
                    scale = (last + delta) % 256
                    if not j and not scale:
                        values = default
                        break
                last = scale or last
                values.append(last)
            matrix = _scan_to_raster(values, n)
        lists.append(matrix)
    return lists


def parse_h264_sps(nal: bytes) -> dict:
    br = BitReader(rbsp_from_ebsp(nal[1:]))
    profile_idc = br.bits(8)
    br.bits(8)  # constraint flags
    br.bits(8)  # level_idc
    br.ue()     # sps_id
    chroma_format_idc = 1
    scaling_lists = None
    depth_y = depth_c = 8
    if profile_idc in (100, 110, 122, 244, 44, 83, 86, 118, 128, 138, 139, 134):
        chroma_format_idc = br.ue()
        if chroma_format_idc == 3:
            br.bit()
        depth_y, depth_c = br.ue() + 8, br.ue() + 8
        br.bit()  # qpprime_y_zero_transform_bypass_flag
        if br.bit():  # seq_scaling_matrix_present_flag
            scaling_lists = _h264_scaling_lists(br, 12 if chroma_format_idc == 3 else 8)
    log2_max_frame_num_minus4 = br.ue()
    poc_type = br.ue()
    log2_max_poc_lsb_minus4 = 0
    delta_pic_order_always_zero_flag = 0
    if poc_type == 0:
        log2_max_poc_lsb_minus4 = br.ue()
    elif poc_type == 1:
        delta_pic_order_always_zero_flag = br.bit()
        br.se(); br.se()
        for _ in range(br.ue()):
            br.se()
    max_num_ref_frames = br.ue()
    br.bit()  # gaps_in_frame_num_value_allowed_flag
    w_mbs = br.ue() + 1
    h_map_units = br.ue() + 1
    frame_mbs_only_flag = br.bit()
    if not frame_mbs_only_flag:
        br.bit()
    direct_8x8_inference_flag = br.bit()
    return dict(
        profile_idc=profile_idc, scaling_lists=scaling_lists, bd_luma=depth_y, bd_chroma=depth_c,
        chroma_format_idc=chroma_format_idc,
        log2_max_frame_num_minus4=log2_max_frame_num_minus4,
        poc_type=poc_type,
        log2_max_poc_lsb_minus4=log2_max_poc_lsb_minus4,
        delta_pic_order_always_zero_flag=delta_pic_order_always_zero_flag,
        max_num_ref_frames=max_num_ref_frames,
        w_mbs=w_mbs,
        h_mbs=h_map_units * (2 - frame_mbs_only_flag),
        frame_mbs_only_flag=frame_mbs_only_flag,
        direct_8x8_inference_flag=direct_8x8_inference_flag,
    )


def parse_h264_pps(nal: bytes, sps: dict | None = None) -> dict:
    br = BitReader(rbsp_from_ebsp(nal[1:]))
    br.ue(); br.ue()  # pps_id, sps_id
    entropy_coding_mode_flag = br.bit()
    pic_order_present_flag = br.bit()
    num_slice_groups_minus1 = br.ue()
    if num_slice_groups_minus1:
        raise ValueError("H.264 FMO slice groups are unsupported")
    l0 = br.ue()
    l1 = br.ue()
    weighted_pred_flag = br.bit()
    weighted_bipred_idc = br.bits(2)
    pic_init_qp_minus26 = br.se()
    br.se()  # pic_init_qs_minus26
    chroma_qp_index_offset = br.se()
    deblocking_filter_control_present_flag = br.bit()
    constrained_intra_pred_flag = br.bit()
    redundant_pic_cnt_present_flag = br.bit()
    transform_8x8 = 0
    second_offset = chroma_qp_index_offset
    scaling_lists = None
    # more_rbsp_data(): the last one bit is the RBSP stop bit.
    raw = int.from_bytes(br.data, "big")
    stop = len(br.data) * 8 - (raw & -raw).bit_length()
    if not raw or br.bitpos > stop:
        raise ValueError("Missing H.264 PPS stop bit")
    if br.bitpos < stop:
        transform_8x8 = br.bit()
        if br.bit():
            count = 6 + transform_8x8 * (6 if sps and sps["chroma_format_idc"] == 3 else 2)
            scaling_lists = _h264_scaling_lists(br, count, (sps or {}).get("scaling_lists"))
        second_offset = br.se()
        if br.bitpos != stop:
            raise ValueError("Malformed H.264 PPS extension")
    return dict(
        entropy_coding_mode_flag=entropy_coding_mode_flag,
        pic_order_present_flag=pic_order_present_flag,
        num_ref_idx_l0_active_minus1=l0,
        num_ref_idx_l1_active_minus1=l1,
        weighted_pred_flag=weighted_pred_flag,
        weighted_bipred_idc=weighted_bipred_idc,
        pic_init_qp_minus26=pic_init_qp_minus26,
        chroma_qp_index_offset=chroma_qp_index_offset,
        second_chroma_qp_index_offset=second_offset,
        scaling_lists=scaling_lists,
        deblocking_filter_control_present_flag=deblocking_filter_control_present_flag,
        constrained_intra_pred_flag=constrained_intra_pred_flag,
        redundant_pic_cnt_present_flag=redundant_pic_cnt_present_flag,
        transform_8x8_mode_flag=transform_8x8,
    )


def parse_h264_slice_hdr(nal: bytes, sps: dict) -> dict:
    nal_ref_idc = (nal[0] >> 5) & 3
    nal_unit_type = nal[0] & 0x1F
    br = BitReader(rbsp_from_ebsp(nal[1:]))
    br.ue()  # first_mb_in_slice
    slice_type = br.ue() % 5
    br.ue()  # pps_id
    frame_num = br.bits(sps["log2_max_frame_num_minus4"] + 4)
    if nal_unit_type == 5:
        br.ue()  # idr_pic_id
    poc = br.bits(sps["log2_max_poc_lsb_minus4"] + 4) if sps["poc_type"] == 0 else (frame_num * 2)
    return dict(
        nal_ref_idc=nal_ref_idc,
        nal_unit_type=nal_unit_type,
        slice_type=slice_type,
        frame_num=frame_num,
        poc=poc,
    )


def build_h264_pic_setup(
    sps: dict,
    pps: dict,
    sh: dict,
    stream_len: int,
    curr_idx: int,
    dpb_entries: list[dict],
    mbhist_size: int,
    hist_size: int,
) -> bytes:
    """Pack `nvdec_h264_pic_s` (764 bytes, KBL gob_height=1 -> 4 GOBs/block = 32 rows)."""
    buf = bytearray(764)
    buf[52:68] = _H264_EOS
    buf[68] = 1  # explicitEOSPresentFlag
    struct.pack_into("<IIII", buf, 72, stream_len, 1, mbhist_size, 0)
    struct.pack_into(
        "<iiiii", buf, 88,
        sps["log2_max_poc_lsb_minus4"],
        sps["delta_pic_order_always_zero_flag"],
        sps["frame_mbs_only_flag"],
        sps["w_mbs"],
        sps["h_mbs"],
    )
    struct.pack_into("<I", buf, 108, 1 | (1 << 2))  # tileFormat=1 (KBL), gob_height=1 (GOB_4)
    struct.pack_into(
        "<iiiiiii", buf, 112,
        pps["entropy_coding_mode_flag"],
        pps["pic_order_present_flag"],
        pps["num_ref_idx_l0_active_minus1"],
        pps["num_ref_idx_l1_active_minus1"],
        pps["deblocking_filter_control_present_flag"],
        pps["redundant_pic_cnt_present_flag"],
        pps["transform_8x8_mode_flag"],
    )
    pitch = sps["w_mbs"] * 16
    struct.pack_into("<IIIIIIII", buf, 140, pitch, pitch, 0, 0, 0, 0, 0, 0)
    struct.pack_into("<I", buf, 172, hist_size >> 8)

    w176 = (
        (sps["direct_8x8_inference_flag"] << 1)
        | (pps["weighted_pred_flag"] << 2)
        | (pps["constrained_intra_pred_flag"] << 3)
        | ((1 if sh["nal_ref_idc"] else 0) << 4)
        | ((sps["log2_max_frame_num_minus4"] & 0xF) << 8)
        | ((sps["chroma_format_idc"] & 0x3) << 12)
        | ((sps["poc_type"] & 0x3) << 14)
        | ((pps["pic_init_qp_minus26"] & 0x3F) << 16)
        | ((pps["chroma_qp_index_offset"] & 0x1F) << 22)
        | ((pps["second_chroma_qp_index_offset"] & 0x1F) << 27)
    )
    w180 = (
        (pps["weighted_bipred_idc"] & 0x3)
        | ((curr_idx & 0x7F) << 2)
        | ((curr_idx & 0x1F) << 9)
        | ((sh["frame_num"] & 0xFFFF) << 14)
    )
    struct.pack_into("<II", buf, 176, w176, w180)
    struct.pack_into("<ii", buf, 184, sh["poc"], sh["poc"])

    for i, e in enumerate(dpb_entries[:16]):
        flags = (
            (e["index"] & 0x7F)
            | ((e["col_idx"] & 0x1F) << 7)
            | ((e["state"] & 0x3) << 12)
            | ((e.get("is_long_term", 0) & 1) << 14)
            | ((e.get("top_marking", 1) & 0xF) << 17)
            | ((e.get("bot_marking", 1) & 0xF) << 21)
        )
        struct.pack_into("<IIii", buf, 192 + i * 16, flags, e["poc"], e["poc"], e["frame_num"])

    matrices = pps.get("scaling_lists") or sps.get("scaling_lists") or []
    buf[448:672] = b"".join(matrices[:8]).ljust(224, bytes([16]))
    return bytes(buf)


@dataclass
class DecodedFrameResult:
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    slice_type: str
    gpu_us: float
    extra: dict


def nvdec_decode_h264_sequence(
    dev: Device,
    bitstream: bytes,
    k_unswiz_y,
    k_unswiz_uv,
    max_refs: int = 2,
) -> list[DecodedFrameResult]:
    """Decode a multi-frame Annex-B H.264 sequence (I + P, CABAC/CAVLC) on 6th-Gen NVDEC0 + GR0 unswizzle."""
    nals = split_annexb_nals(bitstream)
    sps = pps = None
    slice_nals: list[bytes] = []
    for nal in nals:
        nt = nal[0] & 0x1F
        if nt == 7:
            sps = parse_h264_sps(nal)
        elif nt == 8:
            pps = parse_h264_pps(nal, sps)
        elif nt in (1, 5):
            slice_nals.append(nal)
    if not (sps is not None and pps is not None and slice_nals):
        raise ValueError("Invalid H.264 stream")

    w_mbs, h_mbs = sps["w_mbs"], sps["h_mbs"]
    w, h = w_mbs * 16, h_mbs * 16
    if (sps["chroma_format_idc"] != 1 or sps["bd_luma"] != 8 or sps["bd_chroma"] != 8
            or not sps["frame_mbs_only_flag"] or w > 4096 or h > 4096):
        raise ValueError("H.264 decode requires progressive 8-bit 4:2:0 up to 4096x4096")
    num_slots = max(2, min(16, max_refs + 1))
    mbhist_size = ((w_mbs * 104 + 255) // 256) * 256
    hist_size = ((w_mbs * 0x200 + 0x1100 + 511) // 512) * 512
    coloc_per_pic = ((((h_mbs + 1) & ~1) * w_mbs * 64 + 255) // 256) * 256
    blocks_x = (w + 63) // 64
    surf_y_sz = max(4096, blocks_x * ((h + 31) // 32) * 2048)
    surf_c_sz = max(4096, blocks_x * ((h // 2 + 31) // 32) * 2048)

    dpb_y = [dev.alloc(surf_y_sz) for _ in range(num_slots)]
    dpb_c = [dev.alloc(surf_c_sz) for _ in range(num_slots)]
    d_coloc = dev.from_numpy(np.zeros(coloc_per_pic * num_slots, dtype=np.uint8))
    d_mbhist = dev.from_numpy(np.zeros(mbhist_size, dtype=np.uint8))
    d_hist = dev.from_numpy(np.zeros(hist_size, dtype=np.uint8))
    d_status = dev.from_numpy(np.zeros(4096, dtype=np.uint8))
    d_lin_y = dev.alloc(w * h)
    d_lin_uv = dev.alloc(w * (h // 2))

    results: list[DecodedFrameResult] = []
    try:
        dpb_ring: list[dict] = []
        for fi, snal in enumerate(slice_nals):
            sh = parse_h264_slice_hdr(snal, sps)
            slot = fi % num_slots
            if sh["nal_unit_type"] == 5:
                dpb_ring = []
            dpb_entries = [e for e in dpb_ring if e["index"] != slot]
            bs_frame = b"\x00\x00\x01" + snal + _H264_EOS
            pic_bytes = build_h264_pic_setup(sps, pps, sh, len(bs_frame), slot, dpb_entries, mbhist_size, hist_size)
            sl_offs = np.zeros(256, dtype=np.uint32)
            sl_offs[1] = 3 + len(snal)

            d_pic = dev.from_numpy(np.frombuffer(pic_bytes, dtype=np.uint8))
            d_bs = dev.from_numpy(np.frombuffer(bs_frame, dtype=np.uint8))
            d_sl = dev.from_numpy(sl_offs)
            try:
                job = NVGPUNvdecJob(
                    app_id=3,
                    control_params=3 | (1 << 4) | (1 << 6) | (1 << 13),
                    frame_idx=fi,
                    pic_setup_va=d_pic.gpu_va,
                    bitstream_va=d_bs.gpu_va,
                    slice_offsets_va=d_sl.gpu_va,
                    coloc_va=d_coloc.gpu_va,
                    history_va=d_hist.gpu_va,
                    status_va=d_status.gpu_va,
                )
                for i in range(17):
                    job.luma_va[i] = dpb_y[i % num_slots].gpu_va
                    job.chroma_va[i] = dpb_c[i % num_slots].gpu_va
                job.num_extra = 1
                job.extra_method[0] = 0x500  # H264_SET_MBHIST_BUF_OFFSET
                job.extra_val[0] = d_mbhist.gpu_va
                job.extra_is_raw[0] = 0

                gpu_us, _ = dev.nvdec_decode(job)
                st = d_status.to_numpy(np.uint32, (6,))
                if not (int(st[0]) == w_mbs * h_mbs and int(st[1]) == 0 and int(st[3]) == 0):
                    raise RuntimeError(f"H.264 frame {fi} NVDEC status error: {st[:4]}")
                # GPU GR0 KBL -> pitch-linear NV12 unswizzle (16Bx1 for luma, 16Bx2 for chroma)
                k_unswiz_y.launch(
                    ((w * h // 4 + 63) // 64, 1, 1), (64, 1, 1),
                    struct.pack("<QQIII", dpb_y[slot].gpu_va, d_lin_y.gpu_va, w, h, blocks_x),
                )
                k_unswiz_uv.launch(
                    ((w * (h // 2) // 4 + 63) // 64, 1, 1), (64, 1, 1),
                    struct.pack("<QQIII", dpb_c[slot].gpu_va, d_lin_uv.gpu_va, w, h // 2, blocks_x),
                )
                y_out = d_lin_y.to_numpy(np.uint8, (h, w)).copy()
                uv_out = d_lin_uv.to_numpy(np.uint8, (h // 2, w))
                results.append(DecodedFrameResult(
                    y=y_out,
                    u=uv_out[:, 0::2].copy(),
                    v=uv_out[:, 1::2].copy(),
                    slice_type={0: "P", 1: "B", 2: "I"}.get(sh["slice_type"], "?"),
                    gpu_us=gpu_us,
                    extra=dict(mbs=int(st[0]), frame_num=sh["frame_num"], poc=sh["poc"]),
                ))
                if sh["nal_ref_idc"]:
                    dpb_ring = [e for e in dpb_ring if e["index"] != slot]
                    dpb_ring.append(dict(index=slot, col_idx=slot, state=3, frame_num=sh["frame_num"], poc=sh["poc"]))
                    if len(dpb_ring) > num_slots - 1:
                        dpb_ring = dpb_ring[-(num_slots - 1):]
            finally:
                d_pic.free(); d_bs.free(); d_sl.free()
    finally:
        for b in dpb_y + dpb_c + [d_coloc, d_mbhist, d_hist, d_status, d_lin_y, d_lin_uv]:
            b.free()
    return results


# =============================================================================
# 2. HEVC (H.265) Main 8-bit Parser & 6th-Gen NVDEC0 Multi-Frame DPB Decoder
# =============================================================================

def _skip_hevc_ptl(br: BitReader, max_sub: int) -> None:
    br.bits(2); br.bit(); br.bits(5)
    br.bits(32); br.bits(48); br.bits(8)
    sub_p = [br.bit() for _ in range(max_sub)]
    sub_l = [br.bit() for _ in range(max_sub)]
    if max_sub > 0:
        for _ in range(8 - max_sub):
            br.bits(2)
    for i in range(max_sub):
        if sub_p[i]:
            br.bits(88)
        if sub_l[i]:
            br.bits(8)


def _parse_hevc_st_rps(br: BitReader, idx: int, num_st_rps: int, st_list: list) -> dict:
    inter_pred = br.bit() if idx != 0 else 0
    if inter_pred:
        delta_idx_minus1 = br.ue() if idx == num_st_rps else 0
        ref = st_list[idx - (delta_idx_minus1 + 1)]
        delta_rps_sign = br.bit()
        abs_delta_rps_minus1 = br.ue()
        delta_rps = (1 - 2 * delta_rps_sign) * (abs_delta_rps_minus1 + 1)
        num_dp = len(ref["delta_pocs"])
        used_flags, use_flags = [], []
        for _ in range(num_dp + 1):
            u = br.bit()
            used_flags.append(u)
            use_flags.append(1 if u else br.bit())
        neg_p, neg_u, pos_p, pos_u = [], [], [], []
        for j in range(num_dp - 1, -1, -1):
            if use_flags[j]:
                dp = ref["delta_pocs"][j] + delta_rps
                if dp < 0:
                    neg_p.append(dp); neg_u.append(used_flags[j])
                else:
                    pos_p.append(dp); pos_u.append(used_flags[j])
        if use_flags[num_dp]:
            if delta_rps < 0:
                neg_p.append(delta_rps); neg_u.append(used_flags[num_dp])
            else:
                pos_p.append(delta_rps); pos_u.append(used_flags[num_dp])
        neg_pairs = sorted(zip(neg_p, neg_u), key=lambda x: -x[0])
        pos_pairs = sorted(zip(pos_p, pos_u), key=lambda x: x[0])
        return dict(
            delta_pocs=[p for p, _ in neg_pairs] + [p for p, _ in pos_pairs],
            used=[u for _, u in neg_pairs] + [u for _, u in pos_pairs],
        )
    num_neg = br.ue()
    num_pos = br.ue()
    neg_p, neg_u, pos_p, pos_u = [], [], [], []
    prev = 0
    for _ in range(num_neg):
        prev -= br.ue() + 1
        neg_p.append(prev); neg_u.append(br.bit())
    prev = 0
    for _ in range(num_pos):
        prev += br.ue() + 1
        pos_p.append(prev); pos_u.append(br.bit())
    return dict(delta_pocs=neg_p + pos_p, used=neg_u + pos_u)


def _hevc_scaling_lists(br):
    """HEVC scaling_list_data(). None denotes the normative default matrix."""
    tables = {}
    for size_id in range(4):
        step = 3 if size_id == 3 else 1
        for matrix_id in range(0, 6, step):
            key = (size_id, matrix_id)
            if not br.bit():
                delta = br.ue() * step
                if delta > matrix_id:
                    raise ValueError("HEVC scaling list predictor precedes first matrix")
                tables[key] = tables[(size_id, matrix_id - delta)] if delta else None
                continue
            dc = br.se() + 8 if size_id > 1 else 8
            if not 1 <= dc <= 255:
                raise ValueError("Invalid HEVC scaling list DC")
            n = 4 if not size_id else 8
            values = []
            value = dc
            for _ in range(n * n):
                delta = br.se()
                if not -128 <= delta <= 127:
                    raise ValueError("Invalid HEVC scaling list delta")
                value = (value + delta) % 256
                if not value:
                    raise ValueError("Zero HEVC scaling coefficient")
                values.append(value)
            tables[key] = (dc, _scan_to_raster(values, n, zigzag=False))
    return tables


def _hevc_long_term_refs(br, sps, poc):
    table = sps["lt_rps"]
    indexed = br.ue() if table else 0
    explicit = br.ue()
    if indexed > len(table) or indexed + explicit > 16:
        raise ValueError("Invalid HEVC long-term reference count")
    bits = sps["log2_max_poc_lsb"]
    refs = []
    cycle = 0
    for i in range(indexed + explicit):
        if i < indexed:
            idx = br.bits((len(table) - 1).bit_length())
            if idx >= len(table):
                raise ValueError("Invalid HEVC long-term SPS index")
            lsb, used = table[idx]
        else:
            lsb, used = br.bits(bits), br.bit()
        if i == indexed:
            cycle = 0
        full = None
        if br.bit():
            cycle += br.ue()
            full = (poc >> bits << bits) + lsb - (cycle << bits)
        refs.append(dict(lsb=lsb, poc=full, used=used))
    return refs


def parse_hevc_sps(nal: bytes) -> dict:
    br = BitReader(rbsp_from_ebsp(nal[2:]))
    br.bits(4)  # vps_id
    max_sub = br.bits(3)
    br.bit()    # temporal_id_nesting
    _skip_hevc_ptl(br, max_sub)
    br.ue()     # sps_id
    chroma_format_idc = br.ue()
    sep_plane = br.bit() if chroma_format_idc == 3 else 0
    w, h = br.ue(), br.ue()
    if br.bit():  # conformance window
        br.ue(); br.ue(); br.ue(); br.ue()
    bd_luma = br.ue() + 8
    bd_chroma = br.ue() + 8
    log2_max_poc_lsb = br.ue() + 4
    sub_order = br.bit()
    for _ in range(0 if sub_order else max_sub, max_sub + 1):
        br.ue(); br.ue(); br.ue()
    log2_min_cb = br.ue() + 3
    log2_diff_cb = br.ue()
    log2_min_tb = br.ue() + 2
    log2_diff_tb = br.ue()
    max_hier_inter = br.ue()
    max_hier_intra = br.ue()
    scaling_list_en = br.bit()
    scaling_lists = _hevc_scaling_lists(br) if scaling_list_en and br.bit() else None
    amp_en = br.bit()
    sao_en = br.bit()
    pcm_en = br.bit()
    if pcm_en:
        br.bits(4); br.bits(4); br.ue(); br.ue(); br.bit()
    num_st_rps = br.ue()
    st_rps: list[dict] = []
    for i in range(num_st_rps):
        st_rps.append(_parse_hevc_st_rps(br, i, num_st_rps, st_rps))
    lt_rps_present = br.bit()
    lt_rps = []
    if lt_rps_present:
        n = br.ue()
        if n > 32 or log2_max_poc_lsb > 16:
            raise ValueError("Invalid HEVC long-term SPS table")
        lt_rps = [(br.bits(log2_max_poc_lsb), br.bit()) for _ in range(n)]
    temporal_mvp_en = br.bit()
    strong_intra_smooth_en = br.bit()
    return dict(
        w=w, h=h, chroma_format_idc=chroma_format_idc, sep_plane=sep_plane,
        bd_luma=bd_luma, bd_chroma=bd_chroma, log2_max_poc_lsb=log2_max_poc_lsb,
        log2_min_cb=log2_min_cb, log2_max_cb=log2_min_cb + log2_diff_cb,
        log2_min_tb=log2_min_tb, log2_max_tb=log2_min_tb + log2_diff_tb,
        max_hier_inter=max_hier_inter, max_hier_intra=max_hier_intra,
        scaling_list_en=scaling_list_en, amp_en=amp_en, sao_en=sao_en, pcm_en=pcm_en,
        st_rps=st_rps, lt_rps_present=lt_rps_present, lt_rps=lt_rps, scaling_lists=scaling_lists,
        temporal_mvp_en=temporal_mvp_en, strong_intra_smooth_en=strong_intra_smooth_en,
    )


def parse_hevc_pps(nal: bytes) -> dict:
    br = BitReader(rbsp_from_ebsp(nal[2:]))
    br.ue(); br.ue()
    dep_slices = br.bit()
    output_flag_present = br.bit()
    num_extra_sh_bits = br.bits(3)
    sign_data_hiding = br.bit()
    cabac_init_present = br.bit()
    l0_def = br.ue() + 1
    l1_def = br.ue() + 1
    init_qp = br.se() + 26
    constrained_intra = br.bit()
    transform_skip = br.bit()
    cu_qp_delta = br.bit()
    diff_cu_qp_delta_depth = br.ue() if cu_qp_delta else 0
    cb_qp_off = br.se()
    cr_qp_off = br.se()
    slice_chroma_qp = br.bit()
    weighted_pred = br.bit()
    weighted_bipred = br.bit()
    transquant_bypass = br.bit()
    tiles_en = br.bit()
    entropy_sync = br.bit()
    if tiles_en:
        raise ValueError("HEVC multi-tile streams are unsupported")
    loop_across_slices = br.bit()
    dbf_ctrl_present = br.bit()
    dbf_override = dbf_disabled = beta_off = tc_off = 0
    if dbf_ctrl_present:
        dbf_override = br.bit()
        dbf_disabled = br.bit()
        if not dbf_disabled:
            beta_off = br.se() * 2
            tc_off = br.se() * 2
    scaling_lists = _hevc_scaling_lists(br) if br.bit() else None
    lists_mod = br.bit()
    log2_par_merge = br.ue() + 2
    sh_ext = br.bit()
    return dict(
        dep_slices=dep_slices, output_flag_present=output_flag_present,
        num_extra_sh_bits=num_extra_sh_bits, sign_data_hiding=sign_data_hiding,
        cabac_init_present=cabac_init_present, l0_def=l0_def, l1_def=l1_def,
        init_qp=init_qp, constrained_intra=constrained_intra, transform_skip=transform_skip,
        cu_qp_delta=cu_qp_delta, diff_cu_qp_delta_depth=diff_cu_qp_delta_depth,
        cb_qp_off=cb_qp_off, cr_qp_off=cr_qp_off, slice_chroma_qp=slice_chroma_qp,
        weighted_pred=weighted_pred, weighted_bipred=weighted_bipred,
        transquant_bypass=transquant_bypass, tiles_en=tiles_en, entropy_sync=entropy_sync,
        loop_across_slices=loop_across_slices, dbf_ctrl_present=dbf_ctrl_present,
        dbf_override=dbf_override, dbf_disabled=dbf_disabled, beta_off=beta_off, tc_off=tc_off,
        lists_mod=lists_mod, log2_par_merge=log2_par_merge, sh_ext=sh_ext, scaling_lists=scaling_lists,
    )


def parse_hevc_slice_hdr(nal: bytes, sps: dict, pps: dict) -> dict:
    nal_type = (nal[0] >> 1) & 0x3F
    is_idr = nal_type in (19, 20)
    is_irap = 16 <= nal_type <= 23
    br = BitReader(rbsp_from_ebsp(nal[2:]))
    if br.bit() != 1:
        raise ValueError("Only single-slice frames supported")
    if is_irap:
        br.bit()
    br.ue()  # pps_id
    for _ in range(pps["num_extra_sh_bits"]):
        br.bit()
    slice_type = br.ue()
    skip_start = br.bitpos
    if pps["output_flag_present"]:
        br.bit()
    if sps["sep_plane"]:
        br.bits(2)
    poc = 0
    rps = None
    long_term = []
    if not is_idr:
        poc = br.bits(sps["log2_max_poc_lsb"])
        if br.bit() == 0:
            rps = _parse_hevc_st_rps(br, len(sps["st_rps"]), len(sps["st_rps"]), sps["st_rps"])
        else:
            nb = (len(sps["st_rps"]) - 1).bit_length() if len(sps["st_rps"]) > 1 else 0
            ridx = br.bits(nb) if nb > 0 else 0
            if ridx >= len(sps["st_rps"]):
                raise ValueError("Invalid HEVC short-term SPS index")
            rps = sps["st_rps"][ridx]
        if sps["lt_rps_present"]:
            long_term = _hevc_long_term_refs(br, sps, poc)
    return dict(
        nal_type=nal_type, is_idr=int(is_idr), is_irap=int(is_irap),
        slice_type=slice_type, poc=poc, rps=rps, long_term=long_term,
        sw_hdr_skip_length=br.bitpos - skip_start,
    )


def build_hevc_pic_setup(
    sps: dict,
    pps: dict,
    sh: dict,
    stream_len: int,
    curr_idx: int,
    dpb_pocs: dict[int, int],
    colmv_size: int,
    sao_off: int,
    bsd_off: int,
) -> bytes:
    """Pack `nvdec_hevc_pic_s` (KBL 16Bx2, gob_height=1 -> 4 GOBs/block = 32 rows)."""
    buf = bytearray(512)
    struct.pack_into("<IIII", buf, 48, stream_len, 0, 0, 0)
    buf[64] = 1 | (1 << 2)  # tileformat=1 (KBL 16Bx2), gob_height=1 (GOB_4)
    buf[65] = 1             # sw_start_code_e=1
    stride = (sps["w"] + 63) & ~63
    struct.pack_into("<IIIII", buf, 68, stride, stride, colmv_size >> 8, sao_off >> 8, bsd_off >> 8)
    struct.pack_into("<HH", buf, 88, sps["w"], sps["h"])
    w92 = (
        (sps["chroma_format_idc"] & 0xF)
        | ((sps["bd_luma"] & 0xF) << 4)
        | ((sps["bd_chroma"] & 0xF) << 8)
        | ((sps["log2_min_cb"] & 0xF) << 12)
        | ((sps["log2_max_cb"] & 0xF) << 16)
        | ((sps["log2_min_tb"] & 0xF) << 20)
        | ((sps["log2_max_tb"] & 0xF) << 24)
    )
    w96 = (
        (sps["max_hier_inter"] & 0x7)
        | ((sps["max_hier_intra"] & 0x7) << 3)
        | ((sps["scaling_list_en"] & 1) << 6)
        | ((sps["amp_en"] & 1) << 7)
        | ((sps["sao_en"] & 1) << 8)
        | ((sps["pcm_en"] & 1) << 9)
        | ((sps["temporal_mvp_en"] & 1) << 27)
        | ((sps["strong_intra_smooth_en"] & 1) << 28)
    )
    w100 = (
        (pps["dep_slices"] & 1)
        | ((pps["output_flag_present"] & 1) << 1)
        | ((pps["num_extra_sh_bits"] & 0x7) << 2)
        | ((pps["sign_data_hiding"] & 1) << 5)
        | ((pps["cabac_init_present"] & 1) << 6)
        | ((pps["l0_def"] & 0xF) << 7)
        | ((pps["l1_def"] & 0xF) << 11)
        | ((pps["init_qp"] & 0x7F) << 15)
        | ((pps["constrained_intra"] & 1) << 22)
        | ((pps["transform_skip"] & 1) << 23)
        | ((pps["cu_qp_delta"] & 1) << 24)
        | ((pps["diff_cu_qp_delta_depth"] & 0x3) << 25)
    )
    struct.pack_into("<III", buf, 92, w92, w96, w100)
    struct.pack_into("<bbbb", buf, 104, pps["cb_qp_off"], pps["cr_qp_off"], pps["beta_off"], pps["tc_off"])
    w108 = (
        (pps["slice_chroma_qp"] & 1)
        | ((pps["weighted_pred"] & 1) << 1)
        | ((pps["weighted_bipred"] & 1) << 2)
        | ((pps["transquant_bypass"] & 1) << 3)
        | ((pps["tiles_en"] & 1) << 4)
        | ((pps["entropy_sync"] & 1) << 5)
        | ((pps["loop_across_slices"] & 1) << 17)
        | ((pps["dbf_ctrl_present"] & 1) << 18)
        | ((pps["dbf_override"] & 1) << 19)
        | ((pps["dbf_disabled"] & 1) << 20)
        | ((pps["lists_mod"] & 1) << 21)
        | ((pps["log2_par_merge"] & 0x7) << 22)
        | ((pps["sh_ext"] & 1) << 25)
    )
    struct.pack_into("<I", buf, 108, w108)

    ref_indices: list[int] = []
    if sh["rps"] is not None:
        for dp, used in zip(sh["rps"]["delta_pocs"], sh["rps"]["used"]):
            if used:
                target_poc = sh["poc"] + dp
                for slot, spoc in dpb_pocs.items():
                    if spoc == target_poc and slot != curr_idx:
                        ref_indices.append(slot)
                        break
                else:
                    raise ValueError(f"Missing HEVC short-term POC {target_poc}")
    long_mask = 0
    for ref in sh.get("long_term", []):
        if not ref["used"]:
            continue
        mask = (1 << sps["log2_max_poc_lsb"]) - 1
        candidates = [i for i, poc in dpb_pocs.items() if i != curr_idx and
                      (poc == ref["poc"] if ref["poc"] is not None else poc & mask == ref["lsb"])]
        if len(candidates) != 1:
            raise ValueError("Missing or ambiguous HEVC long-term reference")
        idx = candidates[0]
        long_mask |= 1 << (15 - idx)
        ref_indices.append(idx)
    if len(ref_indices) > 15:
        raise ValueError("Too many HEVC references")
    struct.pack_into("<BBH", buf, 112, len(ref_indices), 0, long_mask)
    if ref_indices:
        for i in range(16):
            buf[116 + i] = ref_indices[i % len(ref_indices)]
            buf[132 + i] = ref_indices[i % len(ref_indices)]
    scratch_diff = (sh["poc"] - dpb_pocs[ref_indices[0]]) if ref_indices else 0
    for i in range(16):
        diff = 0 if i == curr_idx else (sh["poc"] - dpb_pocs[i] if i in dpb_pocs else scratch_diff)
        struct.pack_into("<h", buf, 148 + i * 2, max(-128, min(127, diff)))
    struct.pack_into("<BBBBHH", buf, 180, sh["is_idr"], sh["is_irap"], curr_idx, 2, sh["sw_hdr_skip_length"], 0)
    return bytes(buf)


def nvdec_decode_hevc_sequence(
    dev: Device,
    bitstream: bytes,
    k_unswiz_16bx2,
    max_refs: int = 2,
) -> list[DecodedFrameResult]:
    """Decode a multi-frame Annex-B HEVC Main 8-bit sequence (I + P) on 6th-Gen NVDEC0 + GR0 unswizzle."""
    nals = split_annexb_nals(bitstream)
    sps = pps = None
    slice_nals: list[bytes] = []
    for nal in nals:
        nt = (nal[0] >> 1) & 0x3F
        if nt == 33:
            sps = parse_hevc_sps(nal)
        elif nt == 34:
            pps = parse_hevc_pps(nal)
        elif nt <= 21:
            slice_nals.append(nal)
    if not sps or not pps or not slice_nals:
        raise ValueError("Invalid HEVC stream")
    if sps["scaling_list_en"] or pps["scaling_lists"]:
        raise ValueError("HEVC scaling matrices parsed but NVDEC upload layout is unverified")

    w, h = sps["w"], sps["h"]
    if (sps["chroma_format_idc"] != 1 or sps["bd_luma"] != 8 or sps["bd_chroma"] != 8
            or not (0 < w <= 8192 and 0 < h <= 8192) or w % 2 or h % 2):
        raise ValueError("HEVC decode requires even 8-bit 4:2:0 up to 8192x8192")
    num_slots = max(2, min(16, max_refs + 1))
    aw, ah = (w + 63) & ~63, (h + 63) & ~63
    blocks_x = aw // 64
    surf_y_sz = max(4096, blocks_x * ((h + 31) // 32) * 2048)
    surf_c_sz = max(4096, blocks_x * ((h // 2 + 31) // 32) * 2048)
    colmv_size = aw * ah // 16
    coloc_sz = aw * ah + colmv_size
    sao_off = 480 * ah
    bsd_off = (480 + 3840) * ah
    flt_sz = (480 + 3840 + 60) * ah

    dpb_y = [dev.alloc(surf_y_sz) for _ in range(num_slots)]
    dpb_c = [dev.alloc(surf_c_sz) for _ in range(num_slots)]
    d_coloc = dev.from_numpy(np.zeros(coloc_sz, dtype=np.uint8))
    d_flt = dev.from_numpy(np.zeros(flt_sz, dtype=np.uint8))
    d_sao = dev.from_numpy(np.zeros(3840 * ah, dtype=np.uint8))
    d_intra = dev.from_numpy(np.zeros(max(256 * 1024, aw * 1024), dtype=np.uint8))
    d_scratch = dev.from_numpy(np.zeros(max(256 * 1024, aw * 1024), dtype=np.uint8))
    d_scale = dev.from_numpy(np.zeros(0x400, dtype=np.uint8))
    tile_arr = np.zeros(0x900 // 2, dtype=np.uint16)
    ctb_sz = 1 << sps["log2_max_cb"]
    tile_arr[0] = (w + ctb_sz - 1) // ctb_sz
    tile_arr[1] = (h + ctb_sz - 1) // ctb_sz
    d_tiles = dev.from_numpy(tile_arr)
    d_status = dev.from_numpy(np.zeros(4096, dtype=np.uint8))
    d_lin_y = dev.alloc(w * h)
    d_lin_uv = dev.alloc(w * (h // 2))

    results: list[DecodedFrameResult] = []
    try:
        dpb_pocs: dict[int, int] = {}
        for fi, snal in enumerate(slice_nals):
            sh = parse_hevc_slice_hdr(snal, sps, pps)
            slot = fi % num_slots
            if sh["is_idr"]:
                dpb_pocs = {}
            bs_frame = b"\x00\x00\x00\x01" + snal
            pic_bytes = build_hevc_pic_setup(sps, pps, sh, len(bs_frame), slot, dpb_pocs, colmv_size, sao_off, bsd_off)
            d_pic = dev.from_numpy(np.frombuffer(pic_bytes, dtype=np.uint8))
            d_bs = dev.from_numpy(np.frombuffer(bs_frame, dtype=np.uint8))
            try:
                job = NVGPUNvdecJob(
                    app_id=7,
                    control_params=7 | (1 << 4) | (1 << 6) | (1 << 13),
                    frame_idx=fi,
                    pic_setup_va=d_pic.gpu_va,
                    bitstream_va=d_bs.gpu_va,
                    coloc_va=d_coloc.gpu_va,
                    status_va=d_status.gpu_va,
                )
                for i in range(17):
                    job.luma_va[i] = dpb_y[i % num_slots].gpu_va
                    job.chroma_va[i] = dpb_c[i % num_slots].gpu_va
                extras = [
                    (0x4B8, d_scratch.gpu_va),
                    (0x4C8, d_intra.gpu_va),
                    (0x4CC, d_tiles.gpu_va),
                    (0x4D0, d_flt.gpu_va),
                    (0x580, d_scale.gpu_va),
                    (0x584, d_tiles.gpu_va),
                    (0x588, d_flt.gpu_va),
                    (0x58C, d_sao.gpu_va),
                ]
                job.num_extra = len(extras)
                for ei, (m, va) in enumerate(extras):
                    job.extra_method[ei] = m
                    job.extra_val[ei] = va
                    job.extra_is_raw[ei] = 0

                gpu_us, _ = dev.nvdec_decode(job)
                st = d_status.to_numpy(np.uint32, (14,))
                if not (int(st[3]) == 0 and int(st[13]) == 0):
                    raise RuntimeError(f"HEVC frame {fi} NVDEC status error: err={st[3]:#x} sh={st[13]:#x}")

                k_unswiz_16bx2.launch(
                    ((w * h // 4 + 63) // 64, 1, 1), (64, 1, 1),
                    struct.pack("<QQIII", dpb_y[slot].gpu_va, d_lin_y.gpu_va, w, h, blocks_x),
                )
                k_unswiz_16bx2.launch(
                    ((w * (h // 2) // 4 + 63) // 64, 1, 1), (64, 1, 1),
                    struct.pack("<QQIII", dpb_c[slot].gpu_va, d_lin_uv.gpu_va, w, h // 2, blocks_x),
                )
                y_out = d_lin_y.to_numpy(np.uint8, (h, w)).copy()
                uv_out = d_lin_uv.to_numpy(np.uint8, (h // 2, w))
                results.append(DecodedFrameResult(
                    y=y_out,
                    u=uv_out[:, 0::2].copy(),
                    v=uv_out[:, 1::2].copy(),
                    slice_type={0: "B", 1: "P", 2: "I"}.get(sh["slice_type"], "?"),
                    gpu_us=gpu_us,
                    extra=dict(intra_8x8=int(st[4]), inter_8x8=int(st[5]), poc=sh["poc"]),
                ))
                dpb_pocs[slot] = sh["poc"]
            finally:
                d_pic.free(); d_bs.free()
    finally:
        for b in dpb_y + dpb_c + [d_coloc, d_flt, d_sao, d_intra, d_scratch, d_scale, d_tiles, d_status, d_lin_y, d_lin_uv]:
            b.free()
    return results


# =============================================================================
# 3. Baseline JPEG Parser & Hardware NVJPEG0 (0xCFD1) Decoder
# =============================================================================

def parse_baseline_jpeg(jpeg: bytes) -> dict:
    """Parse baseline sequential SOF0 JPEG headers (DQT, DHT, DRI, SOS) and extract scan bytes."""
    if not (jpeg[:2] == b"\xFF\xD8"):
        raise ValueError("Not a JPEG stream")
    i, n = 2, len(jpeg)
    qtables: dict[int, list[int]] = {}
    dht_dc: dict[int, tuple[list[int], list[int]]] = {}
    dht_ac: dict[int, tuple[list[int], list[int]]] = {}
    dri = 0
    sof = None
    sos_comps = None
    scan_offset = None
    while i < n:
        if jpeg[i] != 0xFF:
            raise ValueError(f"Expected JPEG marker 0xFF at {i}, got {jpeg[i]:#x}")
        while i < n and jpeg[i] == 0xFF:
            i += 1
        marker = jpeg[i]; i += 1
        if marker in (0xD8, 0xD9):
            break
        length = struct.unpack_from(">H", jpeg, i)[0]
        seg = jpeg[i + 2 : i + length]
        i += length
        if marker == 0xDB:  # DQT
            p = 0
            while p < len(seg):
                pq_tq = seg[p]; p += 1
                if not ((pq_tq >> 4) == 0):
                    raise ValueError("Only 8-bit quantization tables supported")
                qtables[pq_tq & 0xF] = list(seg[p : p + 64]); p += 64
        elif marker == 0xC0:  # SOF0
            prec = seg[0]
            h, w = struct.unpack_from(">HH", seg, 1)
            ncomp = seg[5]
            comps = []
            for c in range(ncomp):
                hv = seg[7 + c * 3]
                comps.append(dict(id=seg[6 + c * 3], h=hv >> 4, v=hv & 0xF, q=seg[8 + c * 3]))
            sof = dict(prec=prec, w=w, h=h, comps=comps)
        elif marker == 0xC4:  # DHT
            p = 0
            while p < len(seg):
                tc_th = seg[p]; p += 1
                counts = list(seg[p : p + 16]); p += 16
                total = sum(counts)
                syms = list(seg[p : p + total]); p += total
                if (tc_th >> 4) == 0:
                    dht_dc[tc_th & 0xF] = (counts, syms)
                else:
                    dht_ac[tc_th & 0xF] = (counts, syms)
        elif marker == 0xDD:  # DRI
            dri = struct.unpack_from(">H", seg, 0)[0]
        elif marker == 0xDA:  # SOS
            ns = seg[0]
            sos_comps = [
                dict(id=seg[1 + c * 2], dc=seg[2 + c * 2] >> 4, ac=seg[2 + c * 2] & 0xF)
                for c in range(ns)
            ]
            scan_offset = i
            break
    if not (sof is not None and sos_comps is not None and scan_offset is not None):
        raise ValueError("Incomplete JPEG headers")
    scan_end = len(jpeg) - 2 if jpeg[-2:] == b"\xFF\xD9" else len(jpeg)
    return dict(
        sof=sof, qtables=qtables, dht_dc=dht_dc, dht_ac=dht_ac,
        dri=dri, sos_comps=sos_comps, scan_data=jpeg[scan_offset:scan_end],
    )


def build_nvjpg_pic_param(jinfo: dict, luma_stride: int, chroma_stride: int) -> bytes:
    """Pack `nvjpg_drv_pic_param_s` (2880 bytes, pitch-linear NV12 YUV420) for Blackwell NVJPEG0 (0xCFD1)."""
    sof = jinfo["sof"]
    w, h = sof["w"], sof["h"]
    if not (len(sof["comps"]) == 3 and sof["comps"][0]["h"] == 2 and sof["comps"][0]["v"] == 2):
        raise ValueError("Only 4:2:0 baseline YUV JPEG supported")
    mcu_w, mcu_h = (w + 15) // 16, (h + 15) // 16
    w8, h8 = (w + 7) // 8, (h + 7) // 8
    buf = bytearray(32 + 32 + 2816)

    # PDMA cfg (32B): YUV (0), 420 (1), pitch-linear NV12 (memory_mode=0)
    pdma_info0 = (0) | (1 << 3) | ((w8 & 0xFFF) << 6) | ((h8 & 0xFFF) << 18)
    pdma_info1 = 0
    pdma_pkt = (8 & 0xF) | ((8 & 0xF) << 4) | (4 << 8) | (1 << 11)
    struct.pack_into("<IIIII", buf, 0, pdma_info0, pdma_info1, luma_stride, chroma_stride, pdma_pkt)

    # SDMA cfg (32B)
    struct.pack_into("<II", buf, 32, 0, len(jinfo["scan_data"]))

    # DEC cfg (2816B at offset 64)
    d = 64
    struct.pack_into("<II", buf, d, (mcu_w & 0xFFF) | ((mcu_h & 0xFFF) << 16), 1 | ((jinfo["dri"] & 0xFFFF) << 3) | (1 << 19))
    for ci, comp in enumerate(sof["comps"]):
        sc = jinfo["sos_comps"][ci]
        w_blk = (sc["ac"] & 3) | ((sc["dc"] & 3) << 2) | ((comp["q"] & 3) << 4) | ((comp["h"] & 0xF) << 8) | ((comp["v"] & 0xF) << 12)
        struct.pack_into("<I", buf, d + 8 + ci * 4, w_blk)

    mc_off, sym_off = d + 32, d + 416
    for ci in range(3):
        sc = jinfo["sos_comps"][ci]
        for ac in range(2):
            counts, _ = jinfo["dht_ac"][sc["ac"]] if ac else jinfo["dht_dc"][sc["dc"]]
            code = idx = 0
            row = ci * 2 + ac
            for lm1 in range(16):
                cnt = counts[lm1]
                word = (ac & 1) | ((ci & 3) << 1) | ((lm1 & 0xF) << 3) | ((idx & 0xFF) << 7) | ((code & 0x1FFFF) << 15)
                struct.pack_into("<I", buf, mc_off + (row * 16 + lm1) * 4, word)
                code = (code + cnt) << 1
                idx += cnt
        _, dc_syms = jinfo["dht_dc"][sc["dc"]]
        _, ac_syms = jinfo["dht_ac"][sc["ac"]]
        for k in range(12):
            sv = dc_syms[k] if k < len(dc_syms) else 0
            struct.pack_into("<I", buf, sym_off + (ci * 174 + k) * 4, ((ci & 3) << 1) | ((k & 0xFF) << 3) | ((sv & 0xFF) << 11))
        for k in range(162):
            sv = ac_syms[k] if k < len(ac_syms) else 0
            struct.pack_into("<I", buf, sym_off + (ci * 174 + 12 + k) * 4, 1 | ((ci & 3) << 1) | ((k & 0xFF) << 3) | ((sv & 0xFF) << 11))

    dec_out = 2 | (2 << 2) | (1 << 4) | (1 << 6) | (8 << 8) | (8 << 12) | (8 << 16) | (8 << 20) | (0xFF << 24)
    struct.pack_into("<I", buf, d + 2528, dec_out)

    # Quantization tables: 4 x 64 bytes in JPEG zig-zag order
    q_off = d + 2560
    q0 = jinfo["qtables"].get(0, [16] * 64)
    for qidx in range(4):
        qt = jinfo["qtables"].get(qidx, q0)
        buf[q_off + qidx * 64 : q_off + (qidx + 1) * 64] = bytes(qt)
    return bytes(buf)


def nvjpg_decode_jpeg(dev: Device, jpeg_bytes: bytes) -> DecodedFrameResult:
    """Decode a baseline 4:2:0 JPEG directly to pitch-linear NV12 on hardware NVJPEG0 (0xCFD1)."""
    jinfo = parse_baseline_jpeg(jpeg_bytes)
    w, h = jinfo["sof"]["w"], jinfo["sof"]["h"]
    luma_stride = (w + 63) & ~63
    chroma_stride = (w + 63) & ~63
    pic_bytes = build_nvjpg_pic_param(jinfo, luma_stride, chroma_stride)

    d_pic = dev.from_numpy(np.frombuffer(pic_bytes, dtype=np.uint8))
    d_bs = dev.from_numpy(np.frombuffer(jinfo["scan_data"] + bytes(64), dtype=np.uint8))
    d_st = dev.from_numpy(np.zeros(256, dtype=np.uint8))
    d_y = dev.alloc(luma_stride * ((h + 15) & ~15))
    d_uv = dev.alloc(chroma_stride * (((h // 2) + 7) & ~7))
    try:
        job = NVGPUNvjpgJob(
            app_id=1,          # NVJPG_DECODER
            control_params=3,  # gptimer_on | dump_cycle_count
            total_core_num=1,
            core_index=0,
            pic_setup_va=d_pic.gpu_va,
            status_va=d_st.gpu_va,
            bitstream_va=d_bs.gpu_va,
            cur_pic_va=d_y.gpu_va,
            chroma_u_va=d_uv.gpu_va,
            chroma_v_va=0,
        )
        gpu_us = dev.nvjpg_execute(job, timeout_ms=2000)
        st = d_st.to_numpy(np.uint32, (6,))
        if not (int(st[4]) == 0):
            raise RuntimeError(f"NVJPEG0 decode error: err={st[4]:#x}, bytes={st[0]}")
        y_full = d_y.to_numpy(np.uint8, ((h + 15) & ~15, luma_stride))
        uv_full = d_uv.to_numpy(np.uint8, (((h // 2) + 7) & ~7, chroma_stride))
        return DecodedFrameResult(
            y=y_full[:h, :w].copy(),
            u=uv_full[: h // 2, 0:w:2].copy(),
            v=uv_full[: h // 2, 1:w:2].copy(),
            slice_type="JPEG",
            gpu_us=gpu_us,
            extra=dict(bytes_consumed=int(st[0]), scan_bytes=len(jinfo["scan_data"]), cycles=int(st[3])),
        )
    finally:
        for b in (d_pic, d_bs, d_st, d_y, d_uv):
            b.free()


# =============================================================================
# 4. Baseline JPEG Encoder (Blackwell sm_120 GPU FDCT+Quant + NVJPEG0 HW Struct)
# =============================================================================

@dataclass
class EncodedFrameResult:
    data: bytes
    frame_type: str
    gpu_us: float
    extra: dict


@dataclass
class EncodedSequenceResult:
    bitstream: bytes
    frames: list[EncodedFrameResult]
    codec: str
    width: int
    height: int


# Standard JPEG zig-zag order: zz_idx -> raster_idx (row*8 + col)
_JPEG_ZIGZAG = (
    0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
)
_JPEG_INV_ZIGZAG = tuple(_JPEG_ZIGZAG.index(i) for i in range(64))

# ITU-T T.81 Annex K standard luminance & chrominance quantization tables (raster order)
_JPEG_STD_LUMA_Q = (
    16, 11, 10, 16, 24, 40, 51, 61,
    12, 12, 14, 19, 26, 58, 60, 55,
    14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62,
    18, 22, 37, 56, 68, 109, 103, 77,
    24, 35, 55, 64, 81, 104, 113, 92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103, 99,
)
_JPEG_STD_CHROMA_Q = (
    17, 18, 24, 47, 99, 99, 99, 99,
    18, 21, 26, 66, 99, 99, 99, 99,
    24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99,
)

# ITU-T T.81 Annex K standard Huffman tables (counts[16], symbols)
_JPEG_DHT_DC_LUMA = (
    (0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0),
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
)
_JPEG_DHT_DC_CHROMA = (
    (0, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0),
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11),
)
_JPEG_DHT_AC_LUMA = (
    (0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 125),
    (
        0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12, 0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
        0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xA1, 0x08, 0x23, 0x42, 0xB1, 0xC1, 0x15, 0x52, 0xD1, 0xF0,
        0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0A, 0x16, 0x17, 0x18, 0x19, 0x1A, 0x25, 0x26, 0x27, 0x28,
        0x29, 0x2A, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
        0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
        0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
        0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5, 0xA6, 0xA7,
        0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3, 0xC4, 0xC5,
        0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA, 0xE1, 0xE2,
        0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF1, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
        0xF9, 0xFA,
    ),
)
_JPEG_DHT_AC_CHROMA = (
    (0, 2, 1, 2, 4, 4, 3, 4, 7, 5, 4, 4, 0, 1, 2, 119),
    (
        0x00, 0x01, 0x02, 0x03, 0x11, 0x04, 0x05, 0x21, 0x31, 0x06, 0x12, 0x41, 0x51, 0x07, 0x61, 0x71,
        0x13, 0x22, 0x32, 0x81, 0x08, 0x14, 0x42, 0x91, 0xA1, 0xB1, 0xC1, 0x09, 0x23, 0x33, 0x52, 0xF0,
        0x15, 0x62, 0x72, 0xD1, 0x0A, 0x16, 0x24, 0x34, 0xE1, 0x25, 0xF1, 0x17, 0x18, 0x19, 0x1A, 0x26,
        0x27, 0x28, 0x29, 0x2A, 0x35, 0x36, 0x37, 0x38, 0x39, 0x3A, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48,
        0x49, 0x4A, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59, 0x5A, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68,
        0x69, 0x6A, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79, 0x7A, 0x82, 0x83, 0x84, 0x85, 0x86, 0x87,
        0x88, 0x89, 0x8A, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98, 0x99, 0x9A, 0xA2, 0xA3, 0xA4, 0xA5,
        0xA6, 0xA7, 0xA8, 0xA9, 0xAA, 0xB2, 0xB3, 0xB4, 0xB5, 0xB6, 0xB7, 0xB8, 0xB9, 0xBA, 0xC2, 0xC3,
        0xC4, 0xC5, 0xC6, 0xC7, 0xC8, 0xC9, 0xCA, 0xD2, 0xD3, 0xD4, 0xD5, 0xD6, 0xD7, 0xD8, 0xD9, 0xDA,
        0xE2, 0xE3, 0xE4, 0xE5, 0xE6, 0xE7, 0xE8, 0xE9, 0xEA, 0xF2, 0xF3, 0xF4, 0xF5, 0xF6, 0xF7, 0xF8,
        0xF9, 0xFA,
    ),
)


def build_jpeg_quant_tables(quality: int = 90) -> tuple[list[int], list[int]]:
    """Compute IJG-scaled 8-bit luma and chroma quantization tables (raster 8x8 order)."""
    q = max(1, min(100, int(quality)))
    scale = (5000 // q) if q < 50 else (200 - 2 * q)

    def _scale(tbl: tuple[int, ...]) -> list[int]:
        return [max(1, min(255, (v * scale + 50) // 100)) for v in tbl]

    return _scale(_JPEG_STD_LUMA_Q), _scale(_JPEG_STD_CHROMA_Q)


def build_jpeg_huffman_lut(counts: tuple[int, ...], syms: tuple[int, ...]) -> dict[int, tuple[int, int]]:
    """Build canonical Huffman lookup table: symbol -> (code_len, code_bits)."""
    lut: dict[int, tuple[int, int]] = {}
    code = 0
    idx = 0
    for length_m1, cnt in enumerate(counts):
        bit_len = length_m1 + 1
        for _ in range(cnt):
            lut[syms[idx]] = (bit_len, code)
            code += 1
            idx += 1
        code <<= 1
    return lut


_JPEG_LUT_DC_Y = build_jpeg_huffman_lut(*_JPEG_DHT_DC_LUMA)
_JPEG_LUT_AC_Y = build_jpeg_huffman_lut(*_JPEG_DHT_AC_LUMA)
_JPEG_LUT_DC_C = build_jpeg_huffman_lut(*_JPEG_DHT_DC_CHROMA)
_JPEG_LUT_AC_C = build_jpeg_huffman_lut(*_JPEG_DHT_AC_CHROMA)


def build_jpeg_file_headers(
    width: int,
    height: int,
    q_luma_raster: list[int],
    q_chroma_raster: list[int],
    dri: int = 0,
) -> bytes:
    """Build standard Baseline Sequential 4:2:0 JPEG headers: SOI + APP0(JFIF) + DQT + SOF0 + [DRI] + DHT + SOS."""
    out = bytearray(b"\xFF\xD8")  # SOI

    # APP0 JFIF 1.01
    out += b"\xFF\xE0" + struct.pack(">H", 16) + b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00"

    # DQT (table 0 = luma, table 1 = chroma, both in zig-zag order)
    q_y_zz = bytes(q_luma_raster[i] for i in _JPEG_ZIGZAG)
    q_c_zz = bytes(q_chroma_raster[i] for i in _JPEG_ZIGZAG)
    out += b"\xFF\xDB" + struct.pack(">HB", 67, 0x00) + q_y_zz
    out += b"\xFF\xDB" + struct.pack(">HB", 67, 0x01) + q_c_zz

    # SOF0 (Baseline DCT, 8-bit, 3 components 4:2:0)
    out += b"\xFF\xC0" + struct.pack(
        ">HBHHB BBB BBB BBB",
        17, 8, height, width, 3,
        1, 0x22, 0,  # Y: 2x2, QT 0
        2, 0x11, 1,  # Cb: 1x1, QT 1
        3, 0x11, 1,  # Cr: 1x1, QT 1
    )

    if dri > 0:
        out += b"\xFF\xDD" + struct.pack(">HH", 4, dri & 0xFFFF)

    # DHT (DC0, AC0, DC1, AC1)
    for tc_th, (counts, syms) in (
        (0x00, _JPEG_DHT_DC_LUMA),
        (0x10, _JPEG_DHT_AC_LUMA),
        (0x01, _JPEG_DHT_DC_CHROMA),
        (0x11, _JPEG_DHT_AC_CHROMA),
    ):
        seg = bytes([tc_th]) + bytes(counts) + bytes(syms)
        out += b"\xFF\xC4" + struct.pack(">H", len(seg) + 2) + seg

    # SOS (3 components: Y->DC0/AC0, Cb->DC1/AC1, Cr->DC1/AC1)
    out += b"\xFF\xDA" + struct.pack(">HB BBBBBB BBB", 12, 3, 1, 0x00, 2, 0x11, 3, 0x11, 0, 63, 0)
    return bytes(out)


def _jpeg_vli(val: int) -> tuple[int, int]:
    """Return JPEG VLI (category_bits, amplitude_bits) for signed coefficient delta."""
    if val == 0:
        return 0, 0
    av = -val if val < 0 else val
    cat = av.bit_length()
    bits = val if val > 0 else ((1 << cat) - 1 + val)
    return cat, bits


def pack_jpeg_huffman_scan(
    q_y_zz: np.ndarray,
    q_u_zz: np.ndarray,
    q_v_zz: np.ndarray,
    mcu_w: int,
    mcu_h: int,
    dri: int = 0,
) -> bytes:
    """Entropy-encode quantized zig-zag 8x8 blocks (shape [by, bx, 64] int32/int16) into JPEG scan bytes."""
    out = bytearray()
    bit_buf = 0
    bit_cnt = 0

    def put_bits(nbits: int, val: int) -> None:
        nonlocal bit_buf, bit_cnt
        bit_buf = (bit_buf << nbits) | (val & ((1 << nbits) - 1))
        bit_cnt += nbits
        while bit_cnt >= 8:
            bit_cnt -= 8
            b = (bit_buf >> bit_cnt) & 0xFF
            out.append(b)
            if b == 0xFF:
                out.append(0x00)
        bit_buf &= (1 << bit_cnt) - 1

    def flush_bits() -> None:
        nonlocal bit_buf, bit_cnt
        if bit_cnt > 0:
            pad = 8 - bit_cnt
            put_bits(pad, (1 << pad) - 1)

    def encode_block(zz: list[int], prev_dc: int, dc_lut: dict, ac_lut: dict) -> int:
        dc = zz[0]
        diff = dc - prev_dc
        cat, vli = _jpeg_vli(diff)
        clen, ccode = dc_lut[cat]
        put_bits(clen, ccode)
        if cat:
            put_bits(cat, vli)

        zeros = 0
        eob_len, eob_code = ac_lut[0x00]
        zrl_len, zrl_code = ac_lut[0xF0]
        for k in range(1, 64):
            v = zz[k]
            if v == 0:
                zeros += 1
            else:
                while zeros >= 16:
                    put_bits(zrl_len, zrl_code)
                    zeros -= 16
                acat, avli = _jpeg_vli(v)
                sym = (zeros << 4) | acat
                alen, acode = ac_lut[sym]
                put_bits(alen, acode)
                put_bits(acat, avli)
                zeros = 0
        if zeros > 0:
            put_bits(eob_len, eob_code)
        return dc

    y_list = q_y_zz.tolist()
    u_list = q_u_zz.tolist()
    v_list = q_v_zz.tolist()
    prev_y = prev_u = prev_v = 0
    mcu_idx = 0
    rst_idx = 0
    total_mcus = mcu_w * mcu_h

    for my in range(mcu_h):
        by0 = my * 2
        for mx in range(mcu_w):
            bx0 = mx * 2
            prev_y = encode_block(y_list[by0][bx0], prev_y, _JPEG_LUT_DC_Y, _JPEG_LUT_AC_Y)
            prev_y = encode_block(y_list[by0][bx0 + 1], prev_y, _JPEG_LUT_DC_Y, _JPEG_LUT_AC_Y)
            prev_y = encode_block(y_list[by0 + 1][bx0], prev_y, _JPEG_LUT_DC_Y, _JPEG_LUT_AC_Y)
            prev_y = encode_block(y_list[by0 + 1][bx0 + 1], prev_y, _JPEG_LUT_DC_Y, _JPEG_LUT_AC_Y)
            prev_u = encode_block(u_list[my][mx], prev_u, _JPEG_LUT_DC_C, _JPEG_LUT_AC_C)
            prev_v = encode_block(v_list[my][mx], prev_v, _JPEG_LUT_DC_C, _JPEG_LUT_AC_C)
            mcu_idx += 1
            if dri > 0 and (mcu_idx % dri) == 0 and mcu_idx < total_mcus:
                flush_bits()
                out.append(0xFF)
                out.append(0xD0 + (rst_idx & 7))
                rst_idx += 1
                prev_y = prev_u = prev_v = 0

    flush_bits()
    return bytes(out)


def build_nvjpg_enc_pic_param(
    width: int,
    height: int,
    luma_stride: int,
    chroma_stride: int,
    bitstream_cap: int,
    quality: int = 90,
    restart_interval: int = 0,
) -> tuple[bytes, list[int], list[int]]:
    """Pack `nvjpg_drv_pic_param_s` (4672 bytes, `NV_NVJPG_SUPPORT_ENC`) per `nvjpg_drv.h`.

    Exact clang-verified offsets:
      - 0..31    : ENC_TOP_CTL_s, ENC_TOP_RST_INTERVAL_s, ENC_FDCT_RATECTRL_s, ENC_VLE_RATECTRL_s
      - 32..287  : ENC_FDCT_QT_WDATA_s (quantLumaFactor[64] u16, quantChromaFactor[64] u16, raster order)
      - 288..1791: ENC_VLE_HT_WDATA_s (hfDcLuma[12], hfAcLuma[176], hfDcChroma[12], hfAcChroma[176])
      - 1792..1823: PDMA_PIC_INFO_s, PDMA_PIC_INFO1_s, luma_stride, chroma_stride, PDMA_DEC_PACKET_INFO_s
      - 1824..1855: bitstream_offset, bitstream_size
    """
    q_luma, q_chroma = build_jpeg_quant_tables(quality)
    mcu_w, mcu_h = (width + 15) // 16, (height + 15) // 16
    w8, h8 = (width + 7) // 8, (height + 7) // 8
    buf = bytearray(4672)

    # ENC_TOP_CTL_s (off=0): chroma_format=3 (420), mcu_width, mcu_height, stuff_disable=0
    enc_top_ctl = 3 | ((mcu_w & 0xFFF) << 2) | ((mcu_h & 0xFFF) << 14)
    struct.pack_into("<IIII", buf, 0, enc_top_ctl, restart_interval & 0xFFFF, 0, 0)

    # ENC_FDCT_QT_WDATA_s (off=32): (1<<15)/q in horizontal (raster) scan order
    for i in range(64):
        struct.pack_into("<H", buf, 32 + i * 2, min(0xFFFF, (1 << 15) // q_luma[i]))
        struct.pack_into("<H", buf, 160 + i * 2, min(0xFFFF, (1 << 15) // q_chroma[i]))

    # ENC_VLE_HT_WDATA_s (off=288): hfDcLuma[12] (off=288), hfAcLuma[176] (off=336),
    # hfDcChroma[12] (off=1040), hfAcChroma[176] (off=1088)
    for sym, (blen, bcode) in _JPEG_LUT_DC_Y.items():
        if sym < 12:
            struct.pack_into("<HH", buf, 288 + sym * 4, blen, bcode)
    for sym, (blen, bcode) in _JPEG_LUT_AC_Y.items():
        idx = (sym >> 4) * 11 + (sym & 0xF)
        if idx < 176:
            struct.pack_into("<HH", buf, 336 + idx * 4, blen, bcode)
    for sym, (blen, bcode) in _JPEG_LUT_DC_C.items():
        if sym < 12:
            struct.pack_into("<HH", buf, 1040 + sym * 4, blen, bcode)
    for sym, (blen, bcode) in _JPEG_LUT_AC_C.items():
        idx = (sym >> 4) * 11 + (sym & 0xF)
        if idx < 176:
            struct.pack_into("<HH", buf, 1088 + idx * 4, blen, bcode)

    # PDMA cfg (off=1792): input_type=0 (YUV), chroma_mode=1 (420), pitch-linear NV12 (memory_mode=0)
    pdma_info0 = 0 | (1 << 3) | ((w8 & 0xFFF) << 6) | ((h8 & 0xFFF) << 18)
    pdma_info1 = 0
    struct.pack_into("<IIIII", buf, 1792, pdma_info0, pdma_info1, luma_stride, chroma_stride, 0)

    # SDMA cfg (off=1824)
    struct.pack_into("<II", buf, 1824, 0, bitstream_cap)
    return bytes(buf), q_luma, q_chroma


def nvjpg_encode_jpeg_hw(
    dev: Device,
    y_plane: np.ndarray,
    u_plane: np.ndarray,
    v_plane: np.ndarray,
    quality: int = 90,
    restart_interval: int = 0,
) -> EncodedFrameResult:
    """Encode 4:2:0 YUV via NVJPEG0 `app_id=2` (`NVJPG_ENCODER`) for silicon with `NV_NVJPG_SUPPORT_ENC`.

    Note: Desktop Blackwell dGPU NVJPEG0 (`0xCFD1` / GB205) is hardware decode-only
    (`#undef NV_NVJPG_SUPPORT_ENC`, as confirmed by `pdma_pic_info` at offset 0 for `app_id=1`).
    For RTX 5070 hardware-accelerated JPEG encoding, use `nvjpg_encode_jpeg(..., mode="gpu")`.
    """
    h, w = y_plane.shape
    luma_stride = (w + 63) & ~63
    chroma_stride = (w + 63) & ~63
    h_pad = (h + 15) & ~15
    ch_pad = ((h // 2) + 7) & ~7
    bs_cap = max(65536, w * h * 2)

    y_buf = np.zeros((h_pad, luma_stride), dtype=np.uint8)
    y_buf[:h, :w] = y_plane
    uv_buf = np.zeros((ch_pad, chroma_stride), dtype=np.uint8)
    uv_buf[: h // 2, 0:w:2] = u_plane
    uv_buf[: h // 2, 1:w:2] = v_plane

    pic_bytes, q_luma, q_chroma = build_nvjpg_enc_pic_param(
        w, h, luma_stride, chroma_stride, bs_cap, quality=quality, restart_interval=restart_interval,
    )
    d_pic = dev.from_numpy(np.frombuffer(pic_bytes, dtype=np.uint8))
    d_y = dev.from_numpy(y_buf.ravel())
    d_uv = dev.from_numpy(uv_buf.ravel())
    d_bs = dev.alloc(bs_cap)
    d_st = dev.from_numpy(np.zeros(256, dtype=np.uint8))
    try:
        job = NVGPUNvjpgJob(
            app_id=2,          # NVJPG_ENCODER
            control_params=3,  # gptimer_on | dump_cycle_count
            total_core_num=1,
            core_index=0,
            pic_setup_va=d_pic.gpu_va,
            status_va=d_st.gpu_va,
            bitstream_va=d_bs.gpu_va,
            cur_pic_va=d_y.gpu_va,
            chroma_u_va=d_uv.gpu_va,
            chroma_v_va=0,
        )
        gpu_us = dev.nvjpg_execute(job, timeout_ms=2000)
        st = d_st.to_numpy(np.uint32, (6,))
        if not (int(st[4]) == 0):
            raise RuntimeError(f"NVJPEG0 encode error: err={st[4]:#x}, size={st[0]}")
        scan_len = int(st[0])
        scan_bytes = d_bs.to_numpy(np.uint8, (scan_len,)).tobytes()
        hdr = build_jpeg_file_headers(w, h, q_luma, q_chroma, dri=restart_interval)
        jpeg_bytes = hdr + scan_bytes + b"\xFF\xD9"
        return EncodedFrameResult(
            data=jpeg_bytes,
            frame_type="JPEG_HW",
            gpu_us=gpu_us,
            extra=dict(scan_bytes=scan_len, cycles=int(st[3]), mcu_x=int(st[1]), mcu_y=int(st[2])),
        )
    finally:
        for b in (d_pic, d_y, d_uv, d_bs, d_st):
            b.free()


def _jpeg_dct_matrix() -> np.ndarray:
    """8x8 orthonormal DCT-II matrix C[u, x] = alpha(u) * cos((2x+1)*u*pi/16)."""
    c = np.zeros((8, 8), dtype=np.float32)
    for u in range(8):
        alpha = math.sqrt(1.0 / 8.0) if u == 0 else math.sqrt(2.0 / 8.0)
        for x in range(8):
            c[u, x] = alpha * math.cos((2 * x + 1) * u * math.pi / 16.0)
    return c


_JPEG_DCT_C = _jpeg_dct_matrix()


def build_jpeg_fdct_quant_kernel(dump_asm: bool = False):
    """Build native Blackwell sm_120 NIR->NAK kernel: parallel 8x8 2D DCT-II + quantize + zig-zag.

    Grid: (bx_total, by_total, 1), Block: (64, 1, 1) — one 64-thread CTA per 8x8 block.
    Constant buffer args:
      0x00 (u64): src_va      (uint8[height, stride], pitch-linear plane)
      0x08 (u64): inv_q_va    (float32[64], 1.0 / quant_raster[v*8 + u])
      0x10 (u64): dst_zz_va   (int32[by_total, bx_total, 64], quantized zig-zag coeffs)
      0x18 (u32): width
      0x1C (u32): height
      0x20 (u32): stride
      0x24 (u32): bx_total
    """
    import os
    import sys

    _comp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compiler")
    if _comp not in sys.path:
        sys.path.insert(0, _comp)
    from nvgpu_nak import NIRKernel

    k = NIRKernel("jpeg_fdct_quant_zz_sm120", local_size=(64, 1, 1))
    k.set_shared_size(512 + 256)  # [0..255]: blk f32[64], [256..511]: tmp f32[64], [512..767]: inv_zz u32[64]

    src_ptr = k.load_arg_u64(0x00)
    inv_q_ptr = k.load_arg_u64(0x08)
    dst_ptr = k.load_arg_u64(0x10)
    width = k.load_arg_u32(0x18)
    height = k.load_arg_u32(0x1C)
    stride = k.load_arg_u32(0x20)
    bx_total = k.load_arg_u32(0x24)

    wg = k.workgroup_id()
    bx = k.channel(wg, 0)
    by = k.channel(wg, 1)
    tid = k.channel(k.local_invocation_id(), 0)

    col = k.iand(tid, k.imm_u32(7))
    row = k.ushr(tid, k.imm_u32(3))

    # Clamped pixel load (handles non-multiple-of-16 edges identically to reference)
    px_x_raw = k.iadd(k.ishl(bx, k.imm_u32(3)), col)
    px_y_raw = k.iadd(k.ishl(by, k.imm_u32(3)), row)
    w_m1 = k.isub(width, k.imm_u32(1))
    h_m1 = k.isub(height, k.imm_u32(1))
    px_x = k.bcsel(k.ult(px_x_raw, width), px_x_raw, w_m1)
    px_y = k.bcsel(k.ult(px_y_raw, height), px_y_raw, h_m1)

    px_u8 = k.load_global(k.iadd(src_ptr, k.u2u64(k.iadd(k.imul(px_y, stride), px_x))), 1, 8, align=1)
    px_f = k.fadd(k.u2f32(k.u2u32(px_u8)), k.imm_f32(-128.0))
    tid_off = k.ishl(tid, k.imm_u32(2))
    k.store_shared(tid_off, px_f, base=0, align=4)

    # Store compile-time _JPEG_INV_ZIGZAG[tid] into shared[512..] via 64-way predicate-free table
    # Better yet: load inv_q (float32[64]) and inv_zz? We can emit inv_zz into shared via a tiny
    # 8-row store or pass a 64-entry LUT? No — even cleaner: store zig-zag in raster slot then
    # thread tid reads from shared[256 + _JPEG_ZIGZAG[tid]*4] -> wait, _JPEG_ZIGZAG[tid] needs a table!
    # So we store C[u, x] via compile-time unrolled constants and write raster coeff to shared[0..255],
    # or pass inv_zz in the upper half of the inv_q buffer (inv_q[0..63] f32 + zz_src[0..63] u32 = 512 B)!
    k.barrier()

    # Pass 1: Row 1D DCT-II — thread (row, u=col) computes tmp[row, u] = sum_x blk[row, x] * C[u, x]
    # Because u varies by thread, store C[u, x] in shared[512..] (64 floats = 256B)?
    # Even better: load C[tid] from inv_q_ptr + 256 (pre-uploaded once alongside inv_q)!
    c_val = k.load_global(k.iadd(inv_q_ptr, k.u2u64(k.iadd(k.imm_u32(256), tid_off))), 1, 32, align=4)
    k.store_shared(tid_off, c_val, base=512, align=4)
    k.barrier()

    acc = k.imm_f32(0.0)
    row_base = k.ishl(row, k.imm_u32(5))  # row * 8 * 4
    u_base = k.ishl(col, k.imm_u32(5))    # u * 8 * 4
    for x in range(8):
        b_val = k.load_shared(k.iadd(row_base, k.imm_u32(x * 4)), 1, 32, base=0, align=4)
        c_ux = k.load_shared(k.iadd(u_base, k.imm_u32(x * 4)), 1, 32, base=512, align=4)
        acc = k.fadd(acc, k.fmul(b_val, c_ux))
    k.store_shared(tid_off, acc, base=256, align=4)
    k.barrier()

    # Pass 2: Col 1D DCT-II — thread (v=row, u=col) computes coeff = sum_y tmp[y, u] * C[v, y]
    acc2 = k.imm_f32(0.0)
    v_base = k.ishl(row, k.imm_u32(5))
    col_off = k.ishl(col, k.imm_u32(2))
    for y in range(8):
        t_val = k.load_shared(k.iadd(k.imm_u32(y * 32), col_off), 1, 32, base=256, align=4)
        c_vy = k.load_shared(k.iadd(v_base, k.imm_u32(y * 4)), 1, 32, base=512, align=4)
        acc2 = k.fadd(acc2, k.fmul(t_val, c_vy))

    inv_q = k.load_global(k.iadd(inv_q_ptr, k.u2u64(tid_off)), 1, 32, align=4)
    scaled = k.fmul(acc2, inv_q)
    # Round to nearest away from zero: int(scaled + 0.5) if scaled >= 0 else int(scaled - 0.5)
    is_neg = k.flt(scaled, k.imm_f32(0.0))
    adj = k.bcsel(is_neg, k.imm_f32(-0.5), k.imm_f32(0.5))
    q_i32 = k.f2i32(k.fadd(scaled, adj))

    # Write quantized coeff to shared[0..255] in raster order, then gather via zz_idx[tid] at inv_q_ptr+512
    k.store_shared(tid_off, q_i32, base=0, align=4)
    k.barrier()

    zz_src = k.load_global(k.iadd(inv_q_ptr, k.u2u64(k.iadd(k.imm_u32(512), tid_off))), 1, 32, align=4)
    zz_val = k.load_shared(k.ishl(zz_src, k.imm_u32(2)), 1, 32, base=0, align=4)

    blk_idx = k.iadd(k.imul(by, bx_total), bx)
    out_off = k.ishl(k.iadd(k.ishl(blk_idx, k.imm_u32(6)), tid), k.imm_u32(2))
    k.store_global(k.iadd(dst_ptr, k.u2u64(out_off)), zz_val, align=4)

    return k.compile(dump_asm=dump_asm)


def _cpu_fdct_quant_zz(plane: np.ndarray, q_raster: list[int], bx_total: int, by_total: int) -> np.ndarray:
    """Exact NumPy reference 8x8 2D DCT-II + quantize + zig-zag matching `build_jpeg_fdct_quant_kernel`."""
    h, w = plane.shape
    pad_h = by_total * 8
    pad_w = bx_total * 8
    padded = np.empty((pad_h, pad_w), dtype=np.float32)
    padded[:h, :w] = plane.astype(np.float32) - 128.0
    if pad_w > w:
        padded[:h, w:] = padded[:h, w - 1 : w]
    if pad_h > h:
        padded[h:, :] = padded[h - 1 : h, :]
    blocks = padded.reshape(by_total, 8, bx_total, 8).transpose(0, 2, 1, 3)  # [by, bx, 8, 8]
    dct = np.einsum("ij,...jk,lk->...il", _JPEG_DCT_C, blocks, _JPEG_DCT_C, optimize=True)
    inv_q = (1.0 / np.array(q_raster, dtype=np.float32)).reshape(8, 8)
    scaled = dct * inv_q
    q = np.where(scaled < 0.0, np.trunc(scaled - 0.5), np.trunc(scaled + 0.5)).astype(np.int32)
    return q.reshape(by_total, bx_total, 64)[:, :, list(_JPEG_ZIGZAG)]


def nvjpg_encode_jpeg(
    dev: Device | None,
    y_plane: np.ndarray,
    u_plane: np.ndarray,
    v_plane: np.ndarray,
    quality: int = 90,
    restart_interval: int = 0,
    k_fdct=None,
    mode: str = "gpu",
) -> EncodedFrameResult:
    """Encode 4:2:0 YUV to a standard Baseline Sequential JPEG (`.jpg`).

    Modes:
      - `mode="gpu"` (default): parallel 8x8 2D FDCT + quantize + zig-zag on RTX 5070
        Blackwell sm_120 SMs (`build_jpeg_fdct_quant_kernel`), followed by Annex-K
        Huffman packing & JFIF/DQT/SOF0/DHT/SOS framing.
      - `mode="cpu"`: pure NumPy reference FDCT + quantize + Huffman (no GPU needed).
      - `mode="nvjpg_hw"`: hardware `NVJPEG0` `app_id=2` (`NV_NVJPG_SUPPORT_ENC` silicon).
    """
    if mode == "nvjpg_hw":
        if dev is None:
            raise ValueError("Device required for mode='nvjpg_hw'")
        return nvjpg_encode_jpeg_hw(dev, y_plane, u_plane, v_plane, quality=quality, restart_interval=restart_interval)

    h, w = y_plane.shape
    ch, cw = u_plane.shape
    if not (ch == h // 2 and cw == w // 2):
        raise ValueError(f"Expected 4:2:0 chroma ({h//2}x{w//2}), got {u_plane.shape}")
    mcu_w, mcu_h = (w + 15) // 16, (h + 15) // 16
    y_bx, y_by = mcu_w * 2, mcu_h * 2
    q_luma, q_chroma = build_jpeg_quant_tables(quality)

    gpu_us = 0.0
    if mode == "cpu":
        q_y_zz = _cpu_fdct_quant_zz(y_plane, q_luma, y_bx, y_by)
        q_u_zz = _cpu_fdct_quant_zz(u_plane, q_chroma, mcu_w, mcu_h)
        q_v_zz = _cpu_fdct_quant_zz(v_plane, q_chroma, mcu_w, mcu_h)
    elif mode == "gpu":
        if dev is None:
            raise ValueError("Device required for mode='gpu'")
        own_k = k_fdct is None
        if own_k:
            k_fdct = dev.load_kernel(build_jpeg_fdct_quant_kernel())

        def _pack_tbl(q_raster: list[int]) -> bytes:
            return (
                (1.0 / np.array(q_raster, dtype=np.float32)).tobytes()
                + _JPEG_DCT_C.tobytes()
                + np.array(_JPEG_ZIGZAG, dtype=np.uint32).tobytes()
            )

        d_y = dev.from_numpy(np.ascontiguousarray(y_plane, dtype=np.uint8).ravel())
        d_u = dev.from_numpy(np.ascontiguousarray(u_plane, dtype=np.uint8).ravel())
        d_v = dev.from_numpy(np.ascontiguousarray(v_plane, dtype=np.uint8).ravel())
        d_tbl_y = dev.from_numpy(np.frombuffer(_pack_tbl(q_luma), dtype=np.uint8))
        d_tbl_c = dev.from_numpy(np.frombuffer(_pack_tbl(q_chroma), dtype=np.uint8))
        d_qy = dev.alloc(y_by * y_bx * 64 * 4)
        d_qu = dev.alloc(mcu_h * mcu_w * 64 * 4)
        d_qv = dev.alloc(mcu_h * mcu_w * 64 * 4)
        try:
            gpu_us += k_fdct.launch(
                (y_bx, y_by, 1), (64, 1, 1),
                struct.pack("<QQQIIII", d_y.gpu_va, d_tbl_y.gpu_va, d_qy.gpu_va, w, h, w, y_bx),
            )
            gpu_us += k_fdct.launch(
                (mcu_w, mcu_h, 1), (64, 1, 1),
                struct.pack("<QQQIIII", d_u.gpu_va, d_tbl_c.gpu_va, d_qu.gpu_va, cw, ch, cw, mcu_w),
            )
            gpu_us += k_fdct.launch(
                (mcu_w, mcu_h, 1), (64, 1, 1),
                struct.pack("<QQQIIII", d_v.gpu_va, d_tbl_c.gpu_va, d_qv.gpu_va, cw, ch, cw, mcu_w),
            )
            q_y_zz = d_qy.to_numpy(np.int32, (y_by, y_bx, 64))
            q_u_zz = d_qu.to_numpy(np.int32, (mcu_h, mcu_w, 64))
            q_v_zz = d_qv.to_numpy(np.int32, (mcu_h, mcu_w, 64))
        finally:
            for b in (d_y, d_u, d_v, d_tbl_y, d_tbl_c, d_qy, d_qu, d_qv):
                b.free()
    else:
        raise ValueError(f"Unknown JPEG encode mode: {mode}")

    hdr = build_jpeg_file_headers(w, h, q_luma, q_chroma, dri=restart_interval)
    scan = pack_jpeg_huffman_scan(q_y_zz, q_u_zz, q_v_zz, mcu_w, mcu_h, dri=restart_interval)
    jpeg_bytes = hdr + scan + b"\xFF\xD9"
    return EncodedFrameResult(
        data=jpeg_bytes,
        frame_type=f"JPEG_{mode.upper()}",
        gpu_us=gpu_us,
        extra=dict(quality=quality, scan_bytes=len(scan), total_bytes=len(jpeg_bytes), mcu_w=mcu_w, mcu_h=mcu_h),
    )


# =============================================================================
# 5. AV1 IVF/OBU Parser & 6th-Gen NVDEC0 (0xCFB0, app_id=0xA) Hardware Decoder
# =============================================================================

_AV1_OBU_SEQUENCE_HEADER = 1
_AV1_OBU_TEMPORAL_DELIMITER = 2
_AV1_OBU_FRAME_HEADER = 3
_AV1_OBU_TILE_GROUP = 4
_AV1_OBU_METADATA = 5
_AV1_OBU_FRAME = 6
_AV1_OBU_REDUNDANT_FRAME_HEADER = 7
_AV1_OBU_PADDING = 15

_AV1_KEY_FRAME = 0
_AV1_INTER_FRAME = 1
_AV1_INTRA_ONLY_FRAME = 2
_AV1_SWITCH_FRAME = 3

# AV1 segmentation feature bits / signed flags (AV1 spec Table in §5.9.14)
_AV1_SEG_LVL_BITS = (8, 6, 6, 6, 6, 3, 0, 0)
_AV1_SEG_LVL_SIGNED = (1, 1, 1, 1, 1, 0, 0, 0)

# AV1 global motion fixed-point constants (AV1 spec §5.9.24)
_AV1_WARPEDMODEL_PREC_BITS = 16
_AV1_GM_ABS_ALPHA_BITS = 12
_AV1_GM_ALPHA_PREC_BITS = 15
_AV1_GM_ABS_TRANS_ONLY_BITS = 9
_AV1_GM_TRANS_ONLY_PREC_BITS = 3
_AV1_GM_ABS_TRANS_BITS = 12
_AV1_GM_TRANS_PREC_BITS = 6


class AV1BitReader(BitReader):
    """BitReader extended with AV1 primitives: leb128, uvlc, ns(n), su(n), subexp."""

    def byte_align(self) -> None:
        rem = self.bitpos & 7
        if rem:
            self.bitpos += 8 - rem

    def byte_pos(self) -> int:
        return self.bitpos >> 3

    def leb128(self) -> tuple[int, int]:
        val = 0
        for i in range(8):
            b = self.bits(8)
            val |= (b & 0x7F) << (i * 7)
            if not (b & 0x80):
                return val, i + 1
        raise ValueError("Unterminated AV1 LEB128 size")

    def uvlc(self) -> int:
        lz = 0
        while True:
            if self.bit():
                break
            lz += 1
            if lz >= 32:
                return (1 << 32) - 1
        return self.bits(lz) + (1 << lz) - 1

    def ns(self, n: int) -> int:
        if n <= 0:
            raise ValueError("Invalid media parser state")
        if n == 1:
            return 0
        w = n.bit_length()
        m = (1 << w) - n
        v = self.bits(w - 1)
        if v < m:
            return v
        extra = self.bit()
        return (v << 1) - m + extra

    def su(self, n: int) -> int:
        v = self.bits(n)
        sign_mask = 1 << (n - 1)
        return v - (sign_mask << 1) if (v & sign_mask) else v

    def decode_unsigned_subexp_with_ref(self, mx: int, r: int) -> int:
        v = self._decode_subexp(mx)
        if (r << 1) <= mx:
            return self._inv_recenter_nonneg(r, v)
        return mx - 1 - self._inv_recenter_nonneg(mx - 1 - r, v)

    def decode_signed_subexp_with_ref(self, low: int, high: int, r: int) -> int:
        x = self.decode_unsigned_subexp_with_ref(high - low, r - low)
        return x + low

    def _decode_subexp(self, num_syms: int) -> int:
        i = 0
        mk = 0
        k = 3
        while True:
            b2 = k + i - 1 if i else k
            a = 1 << b2
            if num_syms <= mk + 3 * a:
                return self.ns(num_syms - mk) + mk
            if self.bit():
                i += 1
                mk += a
            else:
                return self.bits(b2) + mk

    @staticmethod
    def _inv_recenter_nonneg(v: int, m: int) -> int:
        if m > 2 * v:
            return m
        if m & 1:
            return v - ((m + 1) >> 1)
        return v + (m >> 1)


def parse_ivf(data: bytes) -> dict:
    """Parse an IVF container (DKIF) into header metadata and list of (pts, frame_bytes)."""
    if not (len(data) >= 32 and data[:4] == b"DKIF"):
        raise ValueError("Not an IVF container")
    ver, hdr_sz = struct.unpack_from("<HH", data, 4)
    fourcc = data[8:12].decode("ascii", errors="replace")
    width, height, rate, scale, num_frames = struct.unpack_from("<HHIII", data, 12)
    if ver != 0 or not 32 <= hdr_sz <= len(data):
        raise ValueError("Invalid IVF version or header length")
    pos = hdr_sz
    frames: list[tuple[int, bytes]] = []
    n = len(data)
    while pos + 12 <= n:
        fsize, pts = struct.unpack_from("<IQ", data, pos)
        pos += 12
        if not fsize or pos + fsize > n:
            raise ValueError("Empty or truncated IVF frame")
        frames.append((pts, data[pos : pos + fsize]))
        pos += fsize
    if pos != n:
        raise ValueError("Truncated IVF frame header")
    return dict(
        version=ver, fourcc=fourcc, width=width, height=height,
        rate=rate, scale=scale, num_frames=num_frames, frames=frames,
    )


def _read_leb128_bytes(data: bytes, offset: int) -> tuple[int, int]:
    val = 0
    for i in range(8):
        if offset + i >= len(data):
            raise ValueError("Truncated AV1 LEB128 size")
        b = data[offset + i]
        val |= (b & 0x7F) << (i * 7)
        if not (b & 0x80):
            return val, i + 1
    raise ValueError("Unterminated AV1 LEB128 size")


def split_av1_obus(data: bytes) -> list[dict]:
    """Split a raw AV1 OBU byte stream / temporal unit into parsed OBU descriptors."""
    obus: list[dict] = []
    pos = 0
    n = len(data)
    while pos < n:
        raw_off = pos
        hdr = data[pos]
        pos += 1
        if hdr & 0x80:
            raise ValueError(f"AV1 OBU forbidden_bit set at {raw_off}")
        obu_type = (hdr >> 3) & 0xF
        ext_flag = (hdr >> 2) & 1
        has_size = (hdr >> 1) & 1
        temporal_id = spatial_id = 0
        if ext_flag:
            if pos == n:
                raise ValueError("Truncated AV1 OBU extension")
            ext = data[pos]
            pos += 1
            temporal_id = (ext >> 5) & 7
            spatial_id = (ext >> 3) & 3
        if has_size:
            payload_sz, sz_len = _read_leb128_bytes(data, pos)
            pos += sz_len
        else:
            payload_sz = n - pos
        if payload_sz > n - pos:
            raise ValueError("Truncated AV1 OBU payload")
        payload_off = pos
        payload = data[pos : pos + payload_sz]
        pos += payload_sz
        obus.append(dict(
            obu_type=obu_type,
            temporal_id=temporal_id,
            spatial_id=spatial_id,
            has_size=has_size,
            raw_offset=raw_off,
            payload_offset=payload_off,
            payload=payload,
        ))
    return obus


def parse_av1_seq_hdr(payload: bytes) -> dict:
    """Parse AV1 `OBU_SEQUENCE_HEADER` per AV1 Bitstream Spec §5.5."""
    br = AV1BitReader(payload)
    seq_profile = br.bits(3)
    still_picture = br.bit()
    reduced_still = br.bit()
    timing_info_present = 0
    decoder_model_info_present = 0
    equal_picture_interval = 0
    buffer_delay_length = 0
    frame_presentation_time_length = 0

    if reduced_still:
        operating_points_cnt_minus_1 = 0
        seq_level_idx = [br.bits(5)]
    else:
        timing_info_present = br.bit()
        if timing_info_present:
            br.bits(32)  # num_units_in_display_tick
            br.bits(32)  # time_scale
            equal_picture_interval = br.bit()
            if equal_picture_interval:
                br.uvlc()  # num_ticks_per_picture_minus_1
            decoder_model_info_present = br.bit()
            if decoder_model_info_present:
                buffer_delay_length = br.bits(5) + 1
                br.bits(32)  # num_units_in_decoding_tick
                br.bits(5)   # buffer_removal_time_length_minus_1
                frame_presentation_time_length = br.bits(5) + 1
        initial_display_delay_present = br.bit()
        operating_points_cnt_minus_1 = br.bits(5)
        seq_level_idx = []
        for _ in range(operating_points_cnt_minus_1 + 1):
            br.bits(12)  # operating_point_idc
            lvl = br.bits(5)
            seq_level_idx.append(lvl)
            if lvl > 7:
                br.bit()  # seq_tier
            if decoder_model_info_present:
                if br.bit():  # decoder_model_present_for_this_op
                    br.bits(buffer_delay_length)
                    br.bits(buffer_delay_length)
                    br.bit()
            if initial_display_delay_present:
                if br.bit():
                    br.bits(4)

    frame_width_bits = br.bits(4) + 1
    frame_height_bits = br.bits(4) + 1
    max_frame_width = br.bits(frame_width_bits) + 1
    max_frame_height = br.bits(frame_height_bits) + 1

    frame_id_numbers_present = 0 if reduced_still else br.bit()
    delta_frame_id_len = 0
    additional_frame_id_len = 0
    if frame_id_numbers_present:
        delta_frame_id_len = br.bits(4) + 2
        additional_frame_id_len = br.bits(3) + 1

    use_128x128_superblock = br.bit()
    enable_filter_intra = br.bit()
    enable_intra_edge_filter = br.bit()

    if reduced_still:
        enable_interintra_compound = 0
        enable_masked_compound = 0
        enable_warped_motion = 0
        enable_dual_filter = 0
        enable_order_hint = 0
        enable_jnt_comp = 0
        enable_ref_frame_mvs = 0
        force_screen_content_tools = 2
        force_integer_mv = 2
        order_hint_bits = 0
    else:
        enable_interintra_compound = br.bit()
        enable_masked_compound = br.bit()
        enable_warped_motion = br.bit()
        enable_dual_filter = br.bit()
        enable_order_hint = br.bit()
        if enable_order_hint:
            enable_jnt_comp = br.bit()
            enable_ref_frame_mvs = br.bit()
        else:
            enable_jnt_comp = 0
            enable_ref_frame_mvs = 0
        if br.bit():  # seq_choose_screen_content_tools
            force_screen_content_tools = 2
        else:
            force_screen_content_tools = br.bit()
        if force_screen_content_tools > 0:
            if br.bit():  # seq_choose_integer_mv
                force_integer_mv = 2
            else:
                force_integer_mv = br.bit()
        else:
            force_integer_mv = 2
        order_hint_bits = (br.bits(3) + 1) if enable_order_hint else 0

    enable_superres = br.bit()
    enable_cdef = br.bit()
    enable_restoration = br.bit()

    # color_config()
    high_bitdepth = br.bit()
    if seq_profile == 2 and high_bitdepth:
        bit_depth = 12 if br.bit() else 10
    else:
        bit_depth = 10 if high_bitdepth else 8
    mono_chrome = 0 if seq_profile == 1 else br.bit()
    color_desc_present = br.bit()
    if color_desc_present:
        cp = br.bits(8)
        tc = br.bits(8)
        mc = br.bits(8)
    else:
        cp = tc = mc = 2
    if mono_chrome:
        br.bit()  # color_range
        subsampling_x = subsampling_y = 1
    elif cp == 1 and tc == 13 and mc == 0:
        subsampling_x = subsampling_y = 0
    else:
        br.bit()  # color_range
        if seq_profile == 0:
            subsampling_x = subsampling_y = 1
        elif seq_profile == 1:
            subsampling_x = subsampling_y = 0
        else:
            if bit_depth == 12:
                subsampling_x = br.bit()
                subsampling_y = br.bit() if subsampling_x else 0
            else:
                subsampling_x = 1
                subsampling_y = 0
        if subsampling_x and subsampling_y:
            br.bits(2)  # chroma_sample_position
    separate_uv_delta_q = 0 if mono_chrome else br.bit()

    film_grain_params_present = br.bit()
    return dict(
        seq_profile=seq_profile,
        still_picture=still_picture,
        reduced_still_picture_header=reduced_still,
        decoder_model_info_present=decoder_model_info_present,
        equal_picture_interval=equal_picture_interval,
        frame_width_bits=frame_width_bits,
        frame_height_bits=frame_height_bits,
        max_frame_width=max_frame_width,
        max_frame_height=max_frame_height,
        frame_id_numbers_present=frame_id_numbers_present,
        delta_frame_id_len=delta_frame_id_len,
        additional_frame_id_len=additional_frame_id_len,
        use_128x128_superblock=use_128x128_superblock,
        enable_filter_intra=enable_filter_intra,
        enable_intra_edge_filter=enable_intra_edge_filter,
        enable_interintra_compound=enable_interintra_compound,
        enable_masked_compound=enable_masked_compound,
        enable_warped_motion=enable_warped_motion,
        enable_dual_filter=enable_dual_filter,
        enable_order_hint=enable_order_hint,
        enable_jnt_comp=enable_jnt_comp,
        enable_ref_frame_mvs=enable_ref_frame_mvs,
        force_screen_content_tools=force_screen_content_tools,
        force_integer_mv=force_integer_mv,
        order_hint_bits=order_hint_bits,
        enable_superres=enable_superres,
        enable_cdef=enable_cdef,
        enable_restoration=enable_restoration,
        bit_depth=bit_depth,
        mono_chrome=mono_chrome,
        subsampling_x=subsampling_x,
        subsampling_y=subsampling_y,
        separate_uv_delta_q=separate_uv_delta_q,
        chroma_format=0 if mono_chrome else (1 if (subsampling_x and subsampling_y) else 3),
        film_grain_params_present=film_grain_params_present,
    )


def _av1_tile_log2(blk_size: int, target: int) -> int:
    k = 0
    while (blk_size << k) < target:
        k += 1
    return k


def _av1_get_relative_dist(a: int, b: int, order_hint_bits: int) -> int:
    if order_hint_bits == 0:
        return 0
    diff = a - b
    m = 1 << (order_hint_bits - 1)
    diff = (diff & (m - 1)) - (diff & m)
    return diff


def _av1_film_grain(br, seq, frame_type, ref_slots):
    """Read AV1 film_grain_params after apply_grain, including inherited state."""
    seed = br.bits(16)
    if frame_type == _AV1_INTER_FRAME and not br.bit():
        idx = br.bits(3)
        src = ref_slots[idx]
        if not src or not src.get("film_grain"):
            raise ValueError("Missing AV1 film grain reference")
        return dict(src["film_grain"], grain_seed=seed)

    def points(limit):
        count = br.bits(4)
        if count > limit:
            raise ValueError("Too many AV1 grain scaling points")
        result = [(br.bits(8), br.bits(8)) for _ in range(count)]
        if any(a[0] >= b[0] for a, b in zip(result, result[1:])):
            raise ValueError("Non-increasing AV1 grain scaling points")
        return result

    y = points(14)
    chroma_from_luma = 0 if seq["mono_chrome"] else br.bit()
    cb, cr = [], []
    subsampled = seq["subsampling_x"] and seq["subsampling_y"]
    if not (seq["mono_chrome"] or chroma_from_luma or (subsampled and not y)):
        cb, cr = points(10), points(10)
        if subsampled and bool(cb) != bool(cr):
            raise ValueError("Inconsistent AV1 chroma grain points")
    shift, lag = 8 + br.bits(2), br.bits(2)
    num_y = 2 * lag * (lag + 1)
    grain = dict(grain_seed=seed, y_points=y, cb_points=cb, cr_points=cr,
                 chroma_scaling_from_luma=chroma_from_luma, scaling_shift=shift,
                 ar_coeff_lag=lag)
    for name, values in (("y", y), ("cb", cb), ("cr", cr)):
        if values or (name != "y" and chroma_from_luma):
            count = num_y + int(name != "y" and bool(y))
            grain["ar_coeffs_" + name] = [br.bits(8) - 128 for _ in range(count)]
    grain["ar_coeff_shift"] = 6 + br.bits(2)
    grain["grain_scale_shift"] = br.bits(2)
    for name, values in (("cb", cb), ("cr", cr)):
        if values:
            grain[name + "_mult"] = br.bits(8)
            grain[name + "_luma_mult"] = br.bits(8)
            grain[name + "_offset"] = br.bits(9)
    grain["overlap_flag"] = br.bit()
    grain["clip_to_restricted_range"] = br.bit()
    return grain


def parse_av1_frame_hdr(
    br: AV1BitReader,
    seq: dict,
    ref_slots: list[dict | None],
) -> dict:
    """Parse AV1 `uncompressed_header()` per AV1 Bitstream Spec §5.9."""
    id_len = (seq["additional_frame_id_len"] + seq["delta_frame_id_len"]) if seq["frame_id_numbers_present"] else 0
    all_frames = 0xFF
    show_existing_frame = 0
    frame_to_show_map_idx = 0

    if seq["reduced_still_picture_header"]:
        frame_type = _AV1_KEY_FRAME
        frame_is_intra = 1
        show_frame = 1
        showable_frame = 0
        error_resilient_mode = 1
        disable_cdf_update = 0
        allow_screen_content_tools = 0
        force_integer_mv = 1
        frame_size_override_flag = 0
        order_hint = 0
        primary_ref_frame = 7
        refresh_frame_flags = all_frames
        allow_intrabc = 0
        allow_high_precision_mv = 0
        interp_filter = 0
        switchable_motion_mode = 0
        use_ref_frame_mvs = 0
        disable_frame_end_update_cdf = 1
        ref_frame_idx = [0] * 7
        frame_width = seq["max_frame_width"]
        frame_height = seq["max_frame_height"]
        upscaled_width = frame_width
        superres_denom = 8
        use_superres = 0
    else:
        show_existing_frame = br.bit()
        if show_existing_frame:
            frame_to_show_map_idx = br.bits(3)
            if seq["decoder_model_info_present"] and not seq["equal_picture_interval"]:
                br.bits(seq.get("frame_presentation_time_length", 1))
            if seq["frame_id_numbers_present"]:
                br.bits(id_len)
            return dict(show_existing_frame=1, frame_to_show_map_idx=frame_to_show_map_idx)

        frame_type = br.bits(2)
        frame_is_intra = 1 if frame_type in (_AV1_KEY_FRAME, _AV1_INTRA_ONLY_FRAME) else 0
        show_frame = br.bit()
        if show_frame and seq["decoder_model_info_present"] and not seq["equal_picture_interval"]:
            br.bits(1)
        showable_frame = (1 if frame_type != _AV1_KEY_FRAME else 0) if show_frame else br.bit()
        if frame_type == _AV1_SWITCH_FRAME or (frame_type == _AV1_KEY_FRAME and show_frame):
            error_resilient_mode = 1
        else:
            error_resilient_mode = br.bit()
        disable_cdf_update = br.bit()
        if seq["force_screen_content_tools"] == 2:
            allow_screen_content_tools = br.bit()
        else:
            allow_screen_content_tools = seq["force_screen_content_tools"]
        if allow_screen_content_tools:
            if seq["force_integer_mv"] == 2:
                force_integer_mv = br.bit()
            else:
                force_integer_mv = seq["force_integer_mv"]
        else:
            force_integer_mv = 0
        if frame_is_intra:
            force_integer_mv = 1
        if seq["frame_id_numbers_present"]:
            br.bits(id_len)  # current_frame_id
        frame_size_override_flag = 1 if frame_type == _AV1_SWITCH_FRAME else br.bit()
        order_hint = br.bits(seq["order_hint_bits"]) if seq["enable_order_hint"] else 0
        primary_ref_frame = 7 if (frame_is_intra or error_resilient_mode) else br.bits(3)
        if seq["decoder_model_info_present"]:
            if br.bit():  # buffer_removal_time_present_flag
                pass
        if frame_type == _AV1_SWITCH_FRAME or (frame_type == _AV1_KEY_FRAME and show_frame):
            refresh_frame_flags = all_frames
        else:
            refresh_frame_flags = br.bits(8)
        if (not frame_is_intra or refresh_frame_flags != all_frames) and error_resilient_mode and seq["enable_order_hint"]:
            for _ in range(8):
                br.bits(seq["order_hint_bits"])  # ref_order_hint

        def _read_superres(fw: int) -> tuple[int, int, int]:
            if seq["enable_superres"] and br.bit():
                denom = br.bits(3) + 9
                return (fw * 8 + denom // 2) // denom, denom, 1
            return fw, 8, 0

        def _read_frame_size() -> tuple[int, int, int, int, int]:
            if frame_size_override_flag:
                fw = br.bits(seq["frame_width_bits"]) + 1
                fh = br.bits(seq["frame_height_bits"]) + 1
            else:
                fw = seq["max_frame_width"]
                fh = seq["max_frame_height"]
            uw, denom, is_sr = _read_superres(fw)
            return fw, fh, uw, denom, is_sr

        def _read_render_size() -> None:
            if br.bit():
                br.bits(16)
                br.bits(16)

        allow_intrabc = 0
        allow_high_precision_mv = 0
        interp_filter = 0
        switchable_motion_mode = 0
        use_ref_frame_mvs = 0
        ref_frame_idx = [0] * 7

        if frame_is_intra:
            frame_width, frame_height, upscaled_width, superres_denom, use_superres = _read_frame_size()
            _read_render_size()
            if allow_screen_content_tools and upscaled_width == frame_width:
                allow_intrabc = br.bit()
        else:
            frame_refs_short_signaling = br.bit() if seq["enable_order_hint"] else 0
            if frame_refs_short_signaling:
                last_idx = br.bits(3)
                gold_idx = br.bits(3)
                ref_frame_idx = [last_idx, last_idx, last_idx, gold_idx, last_idx, last_idx, last_idx]
            else:
                for i in range(7):
                    ref_frame_idx[i] = br.bits(3)
                    if seq["frame_id_numbers_present"]:
                        br.bits(seq["delta_frame_id_len"])
            if frame_size_override_flag and not error_resilient_mode:
                found_ref = 0
                frame_width = seq["max_frame_width"]
                frame_height = seq["max_frame_height"]
                for i in range(7):
                    found_ref = br.bit()
                    if found_ref:
                        rs = ref_slots[ref_frame_idx[i]]
                        if rs is not None:
                            frame_width, frame_height = rs["width"], rs["height"]
                        break
                if not found_ref:
                    frame_width, frame_height, upscaled_width, superres_denom, use_superres = _read_frame_size()
                    _read_render_size()
                else:
                    upscaled_width, superres_denom, use_superres = _read_superres(frame_width)
            else:
                frame_width, frame_height, upscaled_width, superres_denom, use_superres = _read_frame_size()
                _read_render_size()
            allow_high_precision_mv = 0 if force_integer_mv else br.bit()
            interp_filter = 4 if br.bit() else br.bits(2)
            switchable_motion_mode = br.bit()
            use_ref_frame_mvs = br.bit() if (not error_resilient_mode and seq["enable_ref_frame_mvs"]) else 0

        disable_frame_end_update_cdf = 1 if disable_cdf_update else br.bit()

    # tile_info() (§5.9.15)
    mi_cols = 2 * ((frame_width + 7) >> 3)
    mi_rows = 2 * ((frame_height + 7) >> 3)
    sb_cols = ((mi_cols + 31) >> 5) if seq["use_128x128_superblock"] else ((mi_cols + 15) >> 4)
    sb_rows = ((mi_rows + 31) >> 5) if seq["use_128x128_superblock"] else ((mi_rows + 15) >> 4)
    sb_shift = 5 if seq["use_128x128_superblock"] else 4
    sb_size = sb_shift + 2
    max_tile_width_sb = 4096 >> sb_size
    max_tile_area_sb = (4096 * 2304) >> (2 * sb_size)
    min_log2_tile_cols = _av1_tile_log2(max_tile_width_sb, sb_cols)
    max_log2_tile_cols = _av1_tile_log2(1, min(sb_cols, 64))
    max_log2_tile_rows = _av1_tile_log2(1, min(sb_rows, 64))
    min_log2_tiles = max(min_log2_tile_cols, _av1_tile_log2(max_tile_area_sb, sb_rows * sb_cols))

    uniform_tile_spacing = br.bit()
    tile_col_widths_sb: list[int] = []
    tile_row_heights_sb: list[int] = []
    if uniform_tile_spacing:
        tile_cols_log2 = min_log2_tile_cols
        while tile_cols_log2 < max_log2_tile_cols and br.bit():
            tile_cols_log2 += 1
        tile_w_sb = (sb_cols + (1 << tile_cols_log2) - 1) >> tile_cols_log2
        c = 0
        while c < sb_cols:
            tile_col_widths_sb.append(min(tile_w_sb, sb_cols - c))
            c += tile_w_sb
        min_log2_tile_rows = max(min_log2_tiles - tile_cols_log2, 0)
        tile_rows_log2 = min_log2_tile_rows
        while tile_rows_log2 < max_log2_tile_rows and br.bit():
            tile_rows_log2 += 1
        tile_h_sb = (sb_rows + (1 << tile_rows_log2) - 1) >> tile_rows_log2
        r = 0
        while r < sb_rows:
            tile_row_heights_sb.append(min(tile_h_sb, sb_rows - r))
            r += tile_h_sb
    else:
        widest_tile_sb = 0
        start_sb = 0
        while start_sb < sb_cols:
            max_w = min(sb_cols - start_sb, max_tile_width_sb)
            w_sb = br.ns(max_w) + 1
            tile_col_widths_sb.append(w_sb)
            widest_tile_sb = max(widest_tile_sb, w_sb)
            start_sb += w_sb
        tile_cols_log2 = _av1_tile_log2(1, len(tile_col_widths_sb))
        max_tile_height_sb = max(max_tile_area_sb // widest_tile_sb, 1) if min_log2_tiles > 0 else sb_rows
        start_sb = 0
        while start_sb < sb_rows:
            max_h = min(sb_rows - start_sb, max_tile_height_sb)
            h_sb = br.ns(max_h) + 1
            tile_row_heights_sb.append(h_sb)
            start_sb += h_sb
        tile_rows_log2 = _av1_tile_log2(1, len(tile_row_heights_sb))

    tile_cols = len(tile_col_widths_sb)
    tile_rows = len(tile_row_heights_sb)
    if tile_cols_log2 > 0 or tile_rows_log2 > 0:
        context_update_tile_id = br.bits(tile_rows_log2 + tile_cols_log2)
        tile_size_bytes = br.bits(2) + 1
    else:
        context_update_tile_id = 0
        tile_size_bytes = 0

    # quantization_params() (§5.9.12)
    def _read_delta_q() -> int:
        return br.su(7) if br.bit() else 0

    base_q_idx = br.bits(8)
    y_dc_delta_q = _read_delta_q()
    u_dc_delta_q = u_ac_delta_q = v_dc_delta_q = v_ac_delta_q = 0
    if not seq["mono_chrome"]:
        diff_uv_delta = br.bit() if seq.get("separate_uv_delta_q", 0) else 0
        u_dc_delta_q = _read_delta_q()
        u_ac_delta_q = _read_delta_q()
        if diff_uv_delta:
            v_dc_delta_q = _read_delta_q()
            v_ac_delta_q = _read_delta_q()
        else:
            v_dc_delta_q, v_ac_delta_q = u_dc_delta_q, u_ac_delta_q
    using_qmatrix = br.bit()
    if using_qmatrix:
        qm_y = br.bits(4)
        qm_u = br.bits(4)
        qm_v = br.bits(4) if seq.get("separate_uv_delta_q", 0) else qm_u
    else:
        qm_y = qm_u = qm_v = 15

    # segmentation_params() (§5.9.14)
    segment_enabled = br.bit()
    segment_update_map = 0
    segment_temporal_update = 0
    seg_feature_data = [[0] * 8 for _ in range(8)]
    seg_feature_enabled = [[0] * 8 for _ in range(8)]
    last_active_segid = 0
    segid_preskip = 0
    if segment_enabled:
        if primary_ref_frame == 7:
            segment_update_map = 1
            segment_temporal_update = 0
            seg_update_data = 1
        else:
            segment_update_map = br.bit()
            segment_temporal_update = br.bit() if segment_update_map else 0
            seg_update_data = br.bit()
        if seg_update_data:
            for i in range(8):
                for j in range(8):
                    en = br.bit()
                    seg_feature_enabled[i][j] = en
                    if en:
                        last_active_segid = i
                        if j >= 4:
                            segid_preskip = 1
                        bits = _AV1_SEG_LVL_BITS[j]
                        if _AV1_SEG_LVL_SIGNED[j]:
                            seg_feature_data[i][j] = br.su(bits + 1) if bits else 0
                        else:
                            seg_feature_data[i][j] = br.bits(bits) if bits else 0

    # delta_q_params() & delta_lf_params() (§5.9.17-18)
    delta_q_present = br.bit() if base_q_idx > 0 else 0
    delta_q_res = br.bits(2) if delta_q_present else 0
    delta_lf_present = br.bit() if (delta_q_present and not allow_intrabc) else 0
    delta_lf_res = br.bits(2) if delta_lf_present else 0
    delta_lf_multi = br.bit() if delta_lf_present else 0

    coded_lossless = 1
    for i in range(8):
        q_seg = max(0, min(255, base_q_idx + (seg_feature_data[i][0] if seg_feature_enabled[i][0] else 0)))
        if q_seg != 0 or y_dc_delta_q != 0 or u_dc_delta_q != 0 or u_ac_delta_q != 0 or v_dc_delta_q != 0 or v_ac_delta_q != 0:
            coded_lossless = 0
            break
    all_lossless = 1 if (coded_lossless and frame_width == upscaled_width) else 0

    # loop_filter_params() (§5.9.11)
    filter_level = [0, 0]
    filter_level_u = filter_level_v = 0
    lf_sharpness = 0
    lf_ref_deltas = [1, 0, 0, 0, 0, -1, -1, -1]
    lf_mode_deltas = [0, 0]
    if not coded_lossless and not allow_intrabc:
        filter_level[0] = br.bits(6)
        filter_level[1] = br.bits(6)
        if not seq["mono_chrome"] and (filter_level[0] or filter_level[1]):
            filter_level_u = br.bits(6)
            filter_level_v = br.bits(6)
        lf_sharpness = br.bits(3)
        lf_delta_enabled = br.bit()
        if lf_delta_enabled and br.bit():  # loop_filter_delta_update
            for i in range(8):
                if br.bit():
                    lf_ref_deltas[i] = br.su(7)
            for i in range(2):
                if br.bit():
                    lf_mode_deltas[i] = br.su(7)

    # cdef_params() (§5.9.19)
    cdef_damping_m3 = 0
    cdef_bits = 0
    cdef_y_pri = 0
    cdef_y_sec = 0
    cdef_uv_pri = 0
    cdef_uv_sec = 0
    if not coded_lossless and not allow_intrabc and seq["enable_cdef"]:
        cdef_damping_m3 = br.bits(2)
        cdef_bits = br.bits(2)
        for i in range(1 << cdef_bits):
            yp = br.bits(4)
            ys = br.bits(2)
            cdef_y_pri |= (yp & 0xF) << (i * 4)
            cdef_y_sec |= (ys & 0x3) << (i * 2)
            if not seq["mono_chrome"]:
                up = br.bits(4)
                us = br.bits(2)
                cdef_uv_pri |= (up & 0xF) << (i * 4)
                cdef_uv_sec |= (us & 0x3) << (i * 2)

    # lr_params() (§5.9.20)
    lr_type = 0
    lr_unit_size = 0
    if not all_lossless and not allow_intrabc and seq["enable_restoration"]:
        remap_lr = (0, 3, 1, 2)  # NONE, SWITCHABLE, WIENER, SGRPROJ
        uses_lr = 0
        uses_chroma_lr = 0
        t_planes = [0, 0, 0]
        n_planes = 1 if seq["mono_chrome"] else 3
        for p in range(n_planes):
            lt = remap_lr[br.bits(2)]
            t_planes[p] = lt
            if lt != 0:
                uses_lr = 1
                if p > 0:
                    uses_chroma_lr = 1
        lr_type = (t_planes[0] & 3) | ((t_planes[1] & 3) << 2) | ((t_planes[2] & 3) << 4)
        if uses_lr:
            if seq["use_128x128_superblock"]:
                lr_shift = 1 + br.bit()
                lr_shift_ext = 0
            else:
                lr_shift = br.bit()
                lr_shift_ext = br.bit() if lr_shift else 0
            y_unit = lr_shift + lr_shift_ext  # 0:64->1, 1:128->2, 2:256->3 (in nvdec: 0:32,1:64,2:128,3:256)
            nv_y_unit = min(3, y_unit + 1)
            if seq["subsampling_x"] and seq["subsampling_y"] and uses_chroma_lr:
                uv_shift = br.bit()
            else:
                uv_shift = 0
            nv_uv_unit = max(0, nv_y_unit - uv_shift)
            lr_unit_size = (nv_y_unit & 3) | ((nv_uv_unit & 3) << 2) | ((nv_uv_unit & 3) << 4)

    # read_tx_mode() (§5.9.21): nvdec_av1_pic_s uses 0:ONLY4x4, 3:LARGEST, 4:SELECT
    if coded_lossless:
        frame_tx_mode = 0
    else:
        frame_tx_mode = 4 if br.bit() else 3

    # frame_reference_mode() (§5.9.23)
    reference_select = 0 if frame_is_intra else br.bit()
    frame_reference_mode = 2 if reference_select else 0

    # skip_mode_params() (§5.9.22)
    skip_mode_flag = 0
    skip_ref0 = skip_ref1 = 0
    if not frame_is_intra and reference_select and seq["enable_order_hint"]:
        # Derive forward/backward nearest refs from ref_slots order_hints
        oh_bits = seq["order_hint_bits"]
        fwd_idx = bwd_idx = -1
        fwd_hint = bwd_hint = -1
        sec_fwd_idx = -1
        sec_fwd_hint = -1
        for i in range(7):
            rs = ref_slots[ref_frame_idx[i]]
            if rs is None:
                continue
            rh = rs["order_hint"]
            if _av1_get_relative_dist(rh, order_hint, oh_bits) < 0:
                if fwd_idx < 0 or _av1_get_relative_dist(rh, fwd_hint, oh_bits) > 0:
                    sec_fwd_idx, sec_fwd_hint = fwd_idx, fwd_hint
                    fwd_idx, fwd_hint = i, rh
                elif (_av1_get_relative_dist(rh, fwd_hint, oh_bits) < 0 and
                      (sec_fwd_idx < 0 or _av1_get_relative_dist(rh, sec_fwd_hint, oh_bits) > 0)):
                    # A second forward picture must be strictly older. Multiple
                    # names commonly point at the same slot after a key frame.
                    sec_fwd_idx, sec_fwd_hint = i, rh
            elif _av1_get_relative_dist(rh, order_hint, oh_bits) > 0:
                if bwd_idx < 0 or _av1_get_relative_dist(rh, bwd_hint, oh_bits) < 0:
                    bwd_idx, bwd_hint = i, rh
        skip_allowed = 0
        if fwd_idx >= 0 and bwd_idx >= 0:
            skip_allowed = 1
            skip_ref0, skip_ref1 = min(fwd_idx, bwd_idx) + 1, max(fwd_idx, bwd_idx) + 1
        elif fwd_idx >= 0 and sec_fwd_idx >= 0:
            skip_allowed = 1
            skip_ref0, skip_ref1 = min(fwd_idx, sec_fwd_idx) + 1, max(fwd_idx, sec_fwd_idx) + 1
        if skip_allowed:
            skip_mode_flag = br.bit()

    allow_warped_motion = 0
    if not frame_is_intra and not error_resilient_mode and seq["enable_warped_motion"]:
        allow_warped_motion = br.bit()
    reduced_tx_set = br.bit()

    # global_motion_params() (§5.9.24)
    gm_type = [0] * 7
    gm_params = [[0, 0, 1 << 16, 0, 0, 1 << 16] for _ in range(7)]
    if not frame_is_intra:
        def _read_gm_param(gtype: int, ref_i: int, idx: int) -> int:
            abs_bits = _AV1_GM_ABS_ALPHA_BITS
            prec_bits = _AV1_GM_ALPHA_PREC_BITS
            if idx < 2:
                if gtype == 1:
                    abs_bits = _AV1_GM_ABS_TRANS_ONLY_BITS - (0 if allow_high_precision_mv else 1)
                    prec_bits = _AV1_GM_TRANS_ONLY_PREC_BITS - (0 if allow_high_precision_mv else 1)
                else:
                    abs_bits = _AV1_GM_ABS_TRANS_BITS
                    prec_bits = _AV1_GM_TRANS_PREC_BITS
            prec_diff = _AV1_WARPEDMODEL_PREC_BITS - prec_bits
            rnd = (1 << _AV1_WARPEDMODEL_PREC_BITS) if (idx % 3 == 2) else 0
            sub = (1 << prec_bits) if (idx % 3 == 2) else 0
            mx = 1 << abs_bits
            r = (rnd >> prec_diff) - sub
            val = br.decode_signed_subexp_with_ref(-mx, mx + 1, r)
            return (val + sub) << prec_diff

        for i in range(7):
            if br.bit():  # is_global
                if br.bit():  # is_rot_zoom
                    gt = 2  # ROTZOOM
                else:
                    gt = 1 if br.bit() else 3  # TRANSLATION / AFFINE
            else:
                gt = 0  # IDENTITY
            gm_type[i] = gt
            if gt >= 2:
                gm_params[i][2] = _read_gm_param(gt, i, 2)
                gm_params[i][3] = _read_gm_param(gt, i, 3)
                if gt == 3:
                    gm_params[i][4] = _read_gm_param(gt, i, 4)
                    gm_params[i][5] = _read_gm_param(gt, i, 5)
                else:
                    gm_params[i][4] = -gm_params[i][3]
                    gm_params[i][5] = gm_params[i][2]
            if gt >= 1:
                gm_params[i][0] = _read_gm_param(gt, i, 0)
                gm_params[i][1] = _read_gm_param(gt, i, 1)

    film_grain = None
    if seq["film_grain_params_present"] and (show_frame or showable_frame):
        apply_grain = br.bit()
        if apply_grain:
            film_grain = _av1_film_grain(br, seq, frame_type, ref_slots)

    return dict(
        show_existing_frame=0,
        frame_type=frame_type,
        frame_is_intra=frame_is_intra,
        show_frame=show_frame,
        showable_frame=showable_frame,
        error_resilient_mode=error_resilient_mode,
        disable_cdf_update=disable_cdf_update,
        allow_screen_content_tools=allow_screen_content_tools,
        force_integer_mv=force_integer_mv,
        order_hint=order_hint,
        primary_ref_frame=primary_ref_frame,
        refresh_frame_flags=refresh_frame_flags,
        ref_frame_idx=ref_frame_idx,
        width=frame_width,
        height=frame_height,
        upscaled_width=upscaled_width,
        superres_denom=superres_denom,
        use_superres=use_superres,
        allow_intrabc=allow_intrabc,
        allow_high_precision_mv=allow_high_precision_mv,
        interp_filter=interp_filter,
        switchable_motion_mode=switchable_motion_mode,
        use_ref_frame_mvs=use_ref_frame_mvs,
        disable_frame_end_update_cdf=disable_frame_end_update_cdf,
        tile_cols=tile_cols,
        tile_rows=tile_rows,
        tile_cols_log2=tile_cols_log2,
        tile_rows_log2=tile_rows_log2,
        tile_col_widths_sb=tile_col_widths_sb,
        tile_row_heights_sb=tile_row_heights_sb,
        context_update_tile_id=context_update_tile_id,
        tile_size_bytes=tile_size_bytes,
        base_q_idx=base_q_idx,
        y_dc_delta_q=y_dc_delta_q,
        u_dc_delta_q=u_dc_delta_q,
        v_dc_delta_q=v_dc_delta_q,
        u_ac_delta_q=u_ac_delta_q,
        v_ac_delta_q=v_ac_delta_q,
        qm_y=qm_y,
        qm_u=qm_u,
        qm_v=qm_v,
        segment_enabled=segment_enabled,
        segment_update_map=segment_update_map,
        segment_temporal_update=segment_temporal_update,
        seg_feature_data=seg_feature_data,
        last_active_segid=last_active_segid,
        segid_preskip=segid_preskip,
        delta_q_present=delta_q_present,
        delta_q_res=delta_q_res,
        delta_lf_present=delta_lf_present,
        delta_lf_res=delta_lf_res,
        delta_lf_multi=delta_lf_multi,
        coded_lossless=coded_lossless,
        filter_level=filter_level,
        filter_level_u=filter_level_u,
        filter_level_v=filter_level_v,
        lf_sharpness=lf_sharpness,
        lf_ref_deltas=lf_ref_deltas,
        lf_mode_deltas=lf_mode_deltas,
        cdef_damping_m3=cdef_damping_m3,
        cdef_bits=cdef_bits,
        cdef_y_pri=cdef_y_pri,
        cdef_y_sec=cdef_y_sec,
        cdef_uv_pri=cdef_uv_pri,
        cdef_uv_sec=cdef_uv_sec,
        lr_type=lr_type,
        lr_unit_size=lr_unit_size,
        frame_tx_mode=frame_tx_mode,
        frame_reference_mode=frame_reference_mode,
        skip_mode_flag=skip_mode_flag,
        skip_ref0=skip_ref0,
        skip_ref1=skip_ref1,
        allow_warped_motion=allow_warped_motion,
        reduced_tx_set=reduced_tx_set,
        gm_type=gm_type,
        gm_params=gm_params, film_grain=film_grain,
    )


def parse_av1_tile_group(
    tg_data: bytes,
    base_stream_offset: int,
    fh: dict,
) -> list[tuple[int, int]]:
    """Parse AV1 `tile_group_obu()` and return `[(tile_start, tile_end), ...]` byte spans."""
    num_tiles = fh["tile_cols"] * fh["tile_rows"]
    br = AV1BitReader(tg_data)
    tile_start_and_end_present = br.bit() if num_tiles > 1 else 0
    if num_tiles == 1 or not tile_start_and_end_present:
        tg_start = 0
        tg_end = num_tiles - 1
    else:
        tb = fh["tile_cols_log2"] + fh["tile_rows_log2"]
        tg_start = br.bits(tb)
        tg_end = br.bits(tb)
    br.byte_align()
    pos = br.byte_pos()
    n = len(tg_data)
    if not 0 <= tg_start <= tg_end < num_tiles <= 256:
        raise ValueError("Invalid AV1 tile group range")
    spans: list[tuple[int, int]] = []
    ts_bytes = fh["tile_size_bytes"]
    for tile_num in range(tg_start, tg_end + 1):
        is_last = tile_num == tg_end
        if is_last:
            tile_sz = n - pos
        else:
            if not 1 <= ts_bytes <= 4 or pos + ts_bytes > n:
                raise ValueError("Truncated AV1 tile length")
            tile_sz = int.from_bytes(tg_data[pos : pos + ts_bytes], "little") + 1
            pos += ts_bytes
        if tile_sz <= 0 or tile_sz > n - pos:
            raise ValueError("Empty or truncated AV1 tile")
        spans.append((base_stream_offset + pos, base_stream_offset + pos + tile_sz))
        pos += tile_sz
    return spans


def compute_av1_filter_layout(w: int, h: int) -> dict:
    """Compute exact 256-byte-aligned AV1 filter sub-buffer offsets per `nvdec_drv.h:1696-1713`."""
    def _au(v: int, a: int) -> int:
        return (v + a - 1) & ~(a - 1)

    sb64_w = _au(w, 64) // 64 + 2
    sb64_h = _au(h, 64) // 64 + 2
    flt_top = _au(sb64_w * _au(1920, 128), 256)
    flt_vert = _au(sb64_h * _au(1536, 128), 256)
    cdef_vert = _au(sb64_h * _au(1792, 128), 256)
    lr_vert = _au(sb64_h * _au(1920, 128), 256)
    hus_vert = 2 * _au(sb64_h * _au(12544, 128), 256)
    fgs_vert = _au(sb64_h * _au(320, 128), 256)

    off = 0
    o_top = off; off += flt_top
    o_vert = off; off += flt_vert
    o_cdef = off; off += cdef_vert
    o_lr = off; off += lr_vert
    o_hus = off; off += hus_vert
    o_fgs = off; off += fgs_vert
    return dict(
        Av1FltTopOffset=o_top >> 8,
        Av1FltVertOffset=o_vert >> 8,
        Av1CdefVertOffset=o_cdef >> 8,
        Av1LrVertOffset=o_lr >> 8,
        Av1HusVertOffset=o_hus >> 8,
        Av1FgsVertOffset=o_fgs >> 8,
        total_bytes=_au(off, 4096),
    )


def build_av1_pic_setup(
    seq: dict,
    fh: dict,
    stream_len: int,
    curr_slot: int,
    ref_slots: list[dict | None],
    flt_layout: dict,
    prev_seg_available: int = 0,
) -> bytes:
    """Pack `nvdec_av1_pic_s` (572 bytes) at exact clang-verified `nvdec_drv.h` offsets."""
    buf = bytearray(572)
    w, h = fh["width"], fh["height"]
    stride_bytes = ((w + 63) // 64) * 64
    stride_16b = stride_bytes // 16

    # off=76: gptimer_timeout_value, stream_len, reserved12
    struct.pack_into("<III", buf, 76, 0, stream_len, 0)

    # off=88: sequence header bitfield word
    w88 = (
        (seq["use_128x128_superblock"] & 1)
        | ((seq["chroma_format"] & 3) << 1)
        | ((seq["bit_depth"] & 0xF) << 3)
        | ((seq["enable_filter_intra"] & 1) << 7)
        | ((seq["enable_intra_edge_filter"] & 1) << 8)
        | ((seq["enable_interintra_compound"] & 1) << 9)
        | ((seq["enable_masked_compound"] & 1) << 10)
        | ((seq["enable_dual_filter"] & 1) << 11)
        | ((seq["enable_jnt_comp"] & 1) << 16)
        | ((seq["enable_cdef"] & 1) << 18)
        | ((seq["film_grain_params_present"] & 1) << 20)
    )
    # off=92: frame header bitfield word
    refresh_ctx = 0 if fh["disable_frame_end_update_cdf"] else 1
    scale_denom_m9 = (fh["superres_denom"] - 9) if fh["use_superres"] else 0
    w92 = (
        (fh["frame_type"] & 3)
        | ((fh["show_frame"] & 1) << 2)
        | ((fh["disable_cdf_update"] & 1) << 4)
        | ((fh["allow_screen_content_tools"] & 1) << 5)
        | ((fh["force_integer_mv"] & 1) << 6)
        | ((scale_denom_m9 & 7) << 7)
        | ((fh["allow_intrabc"] & 1) << 10)
        | ((fh["allow_high_precision_mv"] & 1) << 11)
        | ((fh["interp_filter"] & 7) << 12)
        | ((fh["switchable_motion_mode"] & 1) << 15)
        | ((fh["use_ref_frame_mvs"] & 1) << 16)
        | ((refresh_ctx & 1) << 17)
        | ((fh["delta_q_present"] & 1) << 18)
        | ((fh["delta_q_res"] & 3) << 19)
        | ((fh["delta_lf_present"] & 1) << 21)
        | ((fh["delta_lf_res"] & 3) << 22)
        | ((fh["delta_lf_multi"] & 1) << 24)
        | ((fh["coded_lossless"] & 1) << 26)
        | (int(fh["tile_cols"] * fh["tile_rows"] > 1) << 27)  # tile_enabled
        | ((fh["use_superres"] & 1) << 30)
    )
    # off=96: tile_cols | tile_rows | context_update_tile_id
    w96 = (fh["tile_cols"] & 0xFF) | ((fh["tile_rows"] & 0xFF) << 8) | ((fh["context_update_tile_id"] & 0xFFFF) << 16)
    # off=100: cdef / tx / ref / skip / warp
    w100 = (
        (fh["cdef_damping_m3"] & 3)
        | ((fh["cdef_bits"] & 3) << 2)
        | ((fh["frame_tx_mode"] & 7) << 4)
        | ((fh["frame_reference_mode"] & 3) << 7)
        | ((fh["skip_mode_flag"] & 1) << 9)
        | ((fh["skip_ref0"] & 0xF) << 10)
        | ((fh["skip_ref1"] & 0xF) << 14)
        | ((fh["allow_warped_motion"] & 1) << 18)
        | ((fh["reduced_tx_set"] & 1) << 19)
    )
    struct.pack_into("<IIII", buf, 88, w88, w92, w96, w100)

    # off=104..113: superres params
    sr_step = ((w << 14) + (fh["upscaled_width"] // 2)) // fh["upscaled_width"] if fh["use_superres"] else (1 << 14)
    struct.pack_into("<HHHHH", buf, 104, fh["upscaled_width"], sr_step, sr_step, 0, 0)

    # off=114..122: quant params
    struct.pack_into(
        "<BbbbbbBBB", buf, 114,
        fh["base_q_idx"],
        fh["y_dc_delta_q"], fh["u_dc_delta_q"], fh["v_dc_delta_q"],
        fh["u_ac_delta_q"], fh["v_ac_delta_q"],
        fh["qm_y"], fh["qm_u"], fh["qm_v"],
    )

    # off=124..135: CDEF strengths
    struct.pack_into(
        "<IIHH", buf, 124,
        fh["cdef_y_pri"] & 0xFFFFFFFF,
        fh["cdef_uv_pri"] & 0xFFFFFFFF,
        fh["cdef_y_sec"] & 0xFFFF,
        fh["cdef_uv_sec"] & 0xFFFF,
    )

    # off=136..271: segmentation
    seg_q_sign = 0
    for i in range(8):
        if fh["seg_feature_data"][i][0] < 0:
            seg_q_sign |= 1 << i
    struct.pack_into(
        "<BBBB", buf, 136,
        fh["segment_enabled"], fh["segment_update_map"], 0, fh["segment_temporal_update"],
    )
    for i in range(8):
        for j in range(8):
            struct.pack_into("<h", buf, 140 + (i * 8 + j) * 2, fh["seg_feature_data"][i][j])
    struct.pack_into(
        "<BBBB", buf, 268,
        fh["last_active_segid"], fh["segid_preskip"], prev_seg_available & 1, seg_q_sign,
    )

    # off=272..288: loop filter + loop restoration
    struct.pack_into(
        "<BBBBB8b2bBB", buf, 272,
        fh["filter_level"][0], fh["filter_level"][1],
        fh["filter_level_u"], fh["filter_level_v"],
        fh["lf_sharpness"],
        *fh["lf_ref_deltas"],
        *fh["lf_mode_deltas"],
        fh["lr_type"], fh["lr_unit_size"],
    )

    # off=292..303: current_frame (frame_info_t, 12B)
    struct.pack_into("<HHHHI", buf, 292, w, h, stride_16b, stride_16b, curr_slot)

    # off=304..471: ref_frame[7] (7 * 24B = 168B)
    oh_bits = seq["order_hint_bits"]
    for i in range(7):
        off_r = 304 + i * 24
        slot_idx = fh["ref_frame_idx"][i]
        rs = ref_slots[slot_idx]
        rw = rs["width"] if rs is not None else w
        rh = rs["height"] if rs is not None else h
        dpb_idx = rs["dpb_idx"] if rs is not None else slot_idx
        rs_stride16 = (((rw + 63) // 64) * 64) // 16
        xsf = ((rw << 14) + (w // 2)) // w
        ysf = ((rh << 14) + (h // 2)) // h
        rel_dist = _av1_get_relative_dist(rs["order_hint"], fh["order_hint"], oh_bits) if rs is not None else 0
        sign_bias = 1 if rel_dist > 0 else 0
        wmtype = fh["gm_type"][i] & 3
        struct.pack_into(
            "<HHHH I hh B x hh H",
            buf, off_r,
            rw, rh, rs_stride16, rs_stride16, dpb_idx,
            xsf, ysf,
            (sign_bias & 1) | (wmtype << 1),
            max(-32768, min(32767, rel_dist)),
            max(-32768, min(32767, -rel_dist)),
            0,
        )

    # off=472..538: MFMV (disabled when zeroed)
    # off=539: tileformat=1 (KBL) | gob_height=1 (GOB_4 -> 32 rows/block, 16Bx2)
    buf[539] = 1 | (1 << 2)
    buf[540] = 0

    # off=544..567: filter buffer offsets (256-byte units)
    struct.pack_into(
        "<IIIIII", buf, 544,
        flt_layout["Av1FltTopOffset"],
        flt_layout["Av1FltVertOffset"],
        flt_layout["Av1CdefVertOffset"],
        flt_layout["Av1LrVertOffset"],
        flt_layout["Av1HusVertOffset"],
        flt_layout["Av1FgsVertOffset"],
    )
    struct.pack_into("<I", buf, 568, 0)
    return bytes(buf)


def build_av1_tile_buffers(fh: dict, tile_spans: list[tuple[int, int]]) -> tuple[bytes, bytes]:
    """Pack `AV1TileInfo[256]` (1024 B) and `AV1TileStreamInfo[256]` (4096 B) per `nvdec_drv.h`."""
    tile_info = bytearray(256 * 4)
    tile_stream = bytearray(256 * 16)
    rows, cols = fh["tile_row_heights_sb"], fh["tile_col_widths_sb"]
    count = len(rows) * len(cols)
    if not 1 <= count <= 256 or len(tile_spans) != count:
        raise ValueError(f"AV1 tile grid has {count} cells and {len(tile_spans)} payloads")
    if any(not 1 <= dim <= 255 for dim in (*rows, *cols)):
        raise ValueError("AV1 tile dimensions cannot be represented in NVDEC tile info")
    end = 0
    for i, (ts, te) in enumerate(tile_spans):
        if not end <= ts < te <= 0xffffffff:
            raise ValueError(f"Invalid AV1 tile {i} span [{ts}, {te})")
        end = te
        struct.pack_into("<BBBB", tile_info, i * 4, cols[i % len(cols)], 0, rows[i // len(cols)], 0)
        struct.pack_into("<II", tile_stream, i * 16, ts, te)
    return bytes(tile_info), bytes(tile_stream)


def _av1_picture_payload(unit, spans):
    """Limit NVDEC input to one picture, with tile offsets relative to that input.

    IVF temporal units can contain several OBUs, including two different
    pictures. Keep original inter-tile gaps but exclude adjacent pictures,
    temporal delimiters, sequence headers and the uncompressed frame header.
    """
    if not spans or not 0 <= spans[0][0] < spans[-1][1] <= len(unit):
        raise ValueError("AV1 tile payload outside temporal unit")
    first, end = spans[0][0], spans[-1][1]
    return unit[first:end], [(start - first, stop - first) for start, stop in spans]


def build_av1_global_motion_buf(fh: dict) -> bytes:
    """Pack `AV1_GLOBAL_MOTION_BUF_SIZE` (256 B: 7 refs * 32 B) for `NVC9B0_AV1_SET_GLOBAL_MODEL_BUF_OFFSET`."""
    buf = bytearray(256)
    for i in range(7):
        p = fh["gm_params"][i]
        struct.pack_into("<6iII", buf, i * 32, p[0], p[1], p[2], p[3], p[4], p[5], fh["gm_type"][i], 0)
    return bytes(buf)


def nvdec_decode_av1_sequence(
    dev: Device,
    stream_bytes: bytes,
    k_unswiz_16bx2,
) -> list[DecodedFrameResult]:
    """Decode a multi-frame AV1 Main 8-bit IVF or raw OBU sequence on 6th-Gen NVDEC0 (`0xCFB0`, `app_id=0x12`, codec type 0xA)."""
    if stream_bytes[:4] == b"DKIF":
        ivf = parse_ivf(stream_bytes)
        frame_units = [payload for _, payload in ivf["frames"]]
    else:
        frame_units = [stream_bytes]

    seq: dict | None = None
    ref_slots: list[dict | None] = [None] * 8

    # First pass to locate sequence header and dimensions
    for unit in frame_units:
        for obu in split_av1_obus(unit):
            if obu["obu_type"] == _AV1_OBU_SEQUENCE_HEADER:
                seq = parse_av1_seq_hdr(obu["payload"])
                break
        if seq is not None:
            break
    if seq is None:
        raise ValueError("AV1 stream missing OBU_SEQUENCE_HEADER")
    if not (seq["bit_depth"] == 8 and seq["chroma_format"] == 1):
        raise ValueError("Only AV1 Main 8-bit 4:2:0 supported")

    max_w, max_h = seq["max_frame_width"], seq["max_frame_height"]
    if max_w > 8192 or max_h > 8192:
        raise ValueError("AV1 decode exceeds 8192x8192")
    blocks_x = (max_w + 63) // 64
    surf_y_sz = max(4096, blocks_x * ((max_h + 31) // 32) * 2048)
    surf_c_sz = max(4096, blocks_x * ((max_h // 2 + 31) // 32) * 2048)

    # Exact AV1 buffer sizes from nvdec_drv.h:1664-1714
    def _au(v: int, a: int) -> int:
        return (v + a - 1) & ~(a - 1)

    flt_layout = compute_av1_filter_layout(max_w, max_h)
    mv_sz = _au((_au(max_w, 128) * _au(max_h, 128) // 4096) * 256, 4096)
    seg_sz = _au((_au(max_w, 128) * _au(max_h, 128) // 4096) * 128, 4096)
    prob_sz = 65536
    intra_top_sz = 8 * 8192  # 64 KB
    fgs_sz = _au(13056, 256)

    dpb_y = [dev.alloc(surf_y_sz) for _ in range(16)]
    dpb_c = [dev.alloc(surf_c_sz) for _ in range(16)]
    # Never alias initial CDF state to a recycled slot also receiving updates.
    initial_prob = dev.from_numpy(np.zeros(prob_sz, dtype=np.uint8))
    prob_bufs = [dev.from_numpy(np.zeros(prob_sz, dtype=np.uint8)) for _ in range(16)]
    seg_bufs = [dev.from_numpy(np.zeros(seg_sz, dtype=np.uint8)) for _ in range(17)]
    mv_bufs = [dev.from_numpy(np.zeros(mv_sz, dtype=np.uint8)) for _ in range(4)]
    d_intra = dev.from_numpy(np.zeros(intra_top_sz, dtype=np.uint8))
    d_flt = dev.from_numpy(np.zeros(flt_layout["total_bytes"], dtype=np.uint8))
    d_fgs = dev.from_numpy(np.zeros(fgs_sz, dtype=np.uint8))
    d_scratch = dev.from_numpy(np.zeros(65536, dtype=np.uint8))
    d_substream = dev.from_numpy(np.zeros(4096, dtype=np.uint8))
    d_status = dev.from_numpy(np.zeros(4096, dtype=np.uint8))
    d_lin_y = dev.alloc(max_w * max_h)
    d_lin_uv = dev.alloc(max_w * (max_h // 2))

    results: list[DecodedFrameResult] = []
    frame_idx = 0

    def _pick_free_dpb_slot() -> int:
        used = {rs["dpb_idx"] for rs in ref_slots if rs is not None}
        for s in range(16):
            if s not in used:
                return s
        return frame_idx & 15

    def _emit_decoded_frame(dpb_idx: int, w: int, h: int, stype: str, gpu_us: float, extra: dict) -> None:
        bx = (w + 63) // 64
        k_unswiz_16bx2.launch(
            ((w * h // 4 + 63) // 64, 1, 1), (64, 1, 1),
            struct.pack("<QQIII", dpb_y[dpb_idx].gpu_va, d_lin_y.gpu_va, w, h, bx),
        )
        k_unswiz_16bx2.launch(
            ((w * (h // 2) // 4 + 63) // 64, 1, 1), (64, 1, 1),
            struct.pack("<QQIII", dpb_c[dpb_idx].gpu_va, d_lin_uv.gpu_va, w, h // 2, bx),
        )
        y_out = d_lin_y.to_numpy(np.uint8, (h, w)).copy()
        uv_out = d_lin_uv.to_numpy(np.uint8, (h // 2, w))
        results.append(DecodedFrameResult(
            y=y_out, u=uv_out[:, 0::2].copy(), v=uv_out[:, 1::2].copy(),
            slice_type=stype, gpu_us=gpu_us, extra=extra,
        ))

    def _submit_av1_frame(unit: bytes, cur_fh: dict, tile_spans: list[tuple[int, int]]) -> None:
        nonlocal frame_idx
        if cur_fh.get("show_existing_frame", 0):
            rs = ref_slots[cur_fh["frame_to_show_map_idx"]]
            if rs is not None:
                _emit_decoded_frame(
                    rs["dpb_idx"], rs["width"], rs["height"], "SHOW_EXISTING", 0.0,
                    dict(slot=cur_fh["frame_to_show_map_idx"], dpb_idx=rs["dpb_idx"]),
                )
            return

        if (not 0 < cur_fh["width"] <= max_w or not 0 < cur_fh["height"] <= max_h
                or cur_fh["width"] % 2 or cur_fh["height"] % 2
                or seq["bit_depth"] != 8 or seq["chroma_format"] != 1):
            raise ValueError("AV1 picture incompatible with allocated 8-bit 4:2:0 surfaces")
        if cur_fh["allow_intrabc"]:
            raise ValueError("NVDEC AV1 intra-block copy (intrabc=1) is unsupported")
        if cur_fh.get("film_grain"):
            raise ValueError("AV1 grain parsed but NVDEC grain synthesis is unverified")
        dpb_idx = _pick_free_dpb_slot()
        payload, relative_spans = _av1_picture_payload(unit, tile_spans)
        bs_padded = payload + bytes(256)
        prim = cur_fh["primary_ref_frame"]
        primary = ref_slots[cur_fh["ref_frame_idx"][prim]] if prim < 7 else None
        if prim < 7 and primary is None:
            raise ValueError("Missing AV1 primary reference")
        pic_bytes = build_av1_pic_setup(
            seq, cur_fh, len(payload), dpb_idx, ref_slots, flt_layout,
            prev_seg_available=int(bool(primary and primary["segment_enabled"])),
        )
        tile_info_b, tile_stream_b = build_av1_tile_buffers(cur_fh, relative_spans)
        gm_b = build_av1_global_motion_buf(cur_fh)

        d_pic = dev.from_numpy(np.frombuffer(pic_bytes, dtype=np.uint8))
        d_bs = dev.from_numpy(np.frombuffer(bs_padded, dtype=np.uint8))
        d_tinfo = dev.from_numpy(np.frombuffer(tile_info_b, dtype=np.uint8))
        d_tstream = dev.from_numpy(np.frombuffer(tile_stream_b, dtype=np.uint8))
        d_gm = dev.from_numpy(np.frombuffer(gm_b, dtype=np.uint8))
        try:
            prob_r = prob_bufs[primary["dpb_idx"]] if primary else initial_prob
            prob_w = prob_bufs[dpb_idx]
            seg_r = seg_bufs[primary["dpb_idx"]] if primary else seg_bufs[-1]
            seg_w = seg_bufs[dpb_idx]
            mv_w = mv_bufs[frame_idx & 3]

            job = NVGPUNvdecJob(
                app_id=0x12,  # NVC9B0_SET_APPLICATION_ID_ID_AVD (AV1 Decoder; 0xA is PASS1)
                control_params=0xA | (1 << 4) | (1 << 6) | (1 << 13),
                frame_idx=frame_idx,
                pic_setup_va=d_pic.gpu_va,
                bitstream_va=d_bs.gpu_va,
                slice_offsets_va=0,
                coloc_va=mv_w.gpu_va,
                history_va=0,
                status_va=d_status.gpu_va,
            )
            for i in range(17):
                job.luma_va[i] = dpb_y[i & 15].gpu_va
                job.chroma_va[i] = dpb_c[i & 15].gpu_va

            extras = [
                (0x4B8, d_scratch.gpu_va),    # SET_PIC_SCRATCH_BUF_OFFSET
                (0x4C8, d_intra.gpu_va),      # SET_INTRA_TOP_BUF_OFFSET
                (0x4CC, d_tinfo.gpu_va),      # SET_TILE_SIZE_BUF_OFFSET
                (0x4D0, d_flt.gpu_va),        # SET_FILTER_BUFFER_OFFSET
                (0x640, prob_r.gpu_va),       # AV1_SET_PROB_TAB_READ_BUF_OFFSET
                (0x644, prob_w.gpu_va),       # AV1_SET_PROB_TAB_WRITE_BUF_OFFSET
                (0x648, seg_r.gpu_va),        # AV1_SET_SEGMENT_READ_BUF_OFFSET
                (0x64C, seg_w.gpu_va),        # AV1_SET_SEGMENT_WRITE_BUF_OFFSET
                (0x650, mv_bufs[(frame_idx - 1) & 3].gpu_va),  # AV1_SET_COL_MV0_READ
                (0x654, mv_bufs[(frame_idx - 2) & 3].gpu_va),  # AV1_SET_COL_MV1_READ
                (0x658, mv_bufs[(frame_idx - 3) & 3].gpu_va),  # AV1_SET_COL_MV2_READ
                (0x65C, mv_w.gpu_va),         # AV1_SET_COL_MV_WRITE_BUF_OFFSET
                (0x660, d_gm.gpu_va),         # AV1_SET_GLOBAL_MODEL_BUF_OFFSET
                (0x664, d_fgs.gpu_va),        # AV1_SET_FILM_GRAIN_BUF_OFFSET
                (0x668, d_tstream.gpu_va),    # AV1_SET_TILE_STREAM_INFO_BUF_OFFSET
                (0x66C, d_substream.gpu_va),  # AV1_SET_SUB_STREAM_ENTRY_BUF_OFFSET
            ]
            job.num_extra = len(extras)
            for ei, (m, va) in enumerate(extras):
                job.extra_method[ei] = m
                job.extra_val[ei] = va
                job.extra_is_raw[ei] = 0

            gpu_us, _ = dev.nvdec_decode(job)
            st = d_status.to_numpy(np.uint32, (14,))
            if st[1] or st[3] or st[13]:
                raise RuntimeError(
                    f"AV1 frame {frame_idx} NVDEC status error: err={st[3]:#x} sh={st[13]:#x} "
                    f"blocks={st[0]}/{st[1]} cycles={st[2]} pos={st[11]:#x}/{st[12]:#x} "
                    f"grid={cur_fh['tile_cols']}x{cur_fh['tile_rows']} spans={relative_spans} "
                    f"intrabc={cur_fh['allow_intrabc']} q={cur_fh['base_q_idx']} "
                    f"setup[76:104]={pic_bytes[76:104].hex()}"
                )

            meta = dict(
                width=cur_fh["width"], height=cur_fh["height"],
                order_hint=cur_fh["order_hint"], dpb_idx=dpb_idx,
                segment_enabled=cur_fh["segment_enabled"],
            )
            rff = cur_fh["refresh_frame_flags"]
            for rs_i in range(8):
                if (rff >> rs_i) & 1:
                    ref_slots[rs_i] = meta
            frame_idx += 1

            if cur_fh["show_frame"]:
                _emit_decoded_frame(
                    dpb_idx, cur_fh["width"], cur_fh["height"],
                    {0: "KEY", 1: "INTER", 2: "INTRA", 3: "SWITCH"}.get(cur_fh["frame_type"], "?"),
                    gpu_us,
                    dict(dpb_idx=dpb_idx, tiles=len(tile_spans), q=cur_fh["base_q_idx"], order_hint=cur_fh["order_hint"]),
                )
        finally:
            for b in (d_pic, d_bs, d_tinfo, d_tstream, d_gm):
                b.free()

    try:
        for unit in frame_units:
            obus = split_av1_obus(unit)
            pending_fh: dict | None = None
            pending_spans: list[tuple[int, int]] = []
            for obu in obus:
                ot = obu["obu_type"]
                if ot == _AV1_OBU_SEQUENCE_HEADER:
                    seq = parse_av1_seq_hdr(obu["payload"])
                elif ot == _AV1_OBU_FRAME_HEADER:
                    if pending_fh is not None:
                        _submit_av1_frame(unit, pending_fh, pending_spans)
                        pending_fh, pending_spans = None, []
                    br = AV1BitReader(obu["payload"])
                    fh = parse_av1_frame_hdr(br, seq, ref_slots)
                    if fh.get("show_existing_frame", 0):
                        _submit_av1_frame(unit, fh, [])
                    else:
                        pending_fh = fh
                elif ot == _AV1_OBU_TILE_GROUP:
                    if pending_fh is None:
                        raise ValueError("Invalid media parser state")
                    pending_spans.extend(parse_av1_tile_group(obu["payload"], obu["payload_offset"], pending_fh))
                elif ot == _AV1_OBU_FRAME:
                    if pending_fh is not None:
                        _submit_av1_frame(unit, pending_fh, pending_spans)
                        pending_fh, pending_spans = None, []
                    br = AV1BitReader(obu["payload"])
                    fh = parse_av1_frame_hdr(br, seq, ref_slots)
                    if fh.get("show_existing_frame", 0):
                        _submit_av1_frame(unit, fh, [])
                    else:
                        br.byte_align()
                        tg_off = br.byte_pos()
                        spans = parse_av1_tile_group(
                            obu["payload"][tg_off:], obu["payload_offset"] + tg_off, fh,
                        )
                        _submit_av1_frame(unit, fh, spans)
            if pending_fh is not None:
                _submit_av1_frame(unit, pending_fh, pending_spans)
    finally:
        for b in (
            dpb_y + dpb_c + prob_bufs + seg_bufs + mv_bufs
            + [initial_prob, d_intra, d_flt, d_fgs, d_scratch, d_substream, d_status, d_lin_y, d_lin_uv]
        ):
            b.free()
    return results


# =============================================================================
# 6. 9th-Gen NVENC0 (0xCFB7) Hardware H.264 / HEVC (H.265) / AV1 Encoders
# =============================================================================

def ebsp_from_rbsp(rbsp: bytes) -> bytes:
    """Insert H.264/HEVC 0x00 0x00 0x03 emulation prevention bytes."""
    out = bytearray()
    zeros = 0
    for b in rbsp:
        if zeros >= 2 and b <= 3:
            out.append(0x03)
            zeros = 0
        out.append(b)
        zeros = (zeros + 1) if b == 0 else 0
    return bytes(out)


class BitWriter:
    """MSB-first bitstream writer supporting bits, Exp-Golomb ue/se, RBSP trailing bits, and LEB128."""

    def __init__(self) -> None:
        self._buf = bytearray()
        self._cur = 0
        self._nbits = 0

    def bit(self, v: int) -> None:
        self._cur = (self._cur << 1) | (1 if v else 0)
        self._nbits += 1
        if self._nbits == 8:
            self._buf.append(self._cur)
            self._cur = 0
            self._nbits = 0

    def bits(self, val: int, n: int) -> None:
        for i in range(n - 1, -1, -1):
            self.bit((val >> i) & 1)

    def ue(self, val: int) -> None:
        if val < 0:
            raise ValueError("Invalid media parser state")
        code_num = val + 1
        nb = code_num.bit_length()
        for _ in range(nb - 1):
            self.bit(0)
        self.bits(code_num, nb)

    def se(self, val: int) -> None:
        self.ue((val * 2 - 1) if val > 0 else (-val * 2))

    def rbsp_trailing_bits(self) -> None:
        self.bit(1)
        while self._nbits != 0:
            self.bit(0)

    def byte_align_zero(self) -> None:
        while self._nbits != 0:
            self.bit(0)

    def to_bytes(self) -> bytes:
        if self._nbits:
            raise ValueError(f"BitWriter has {self._nbits} unflushed bits")
        return bytes(self._buf)


def encode_leb128(val: int) -> bytes:
    """Encode an unsigned integer in AV1 LEB128 format."""
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def encode_h264_sps(
    width: int,
    height: int,
    profile_idc: int = 100,
    level_idc: int = 41,
    log2_max_frame_num_minus4: int = 0,
    log2_max_poc_lsb_minus4: int = 0,
    max_num_ref_frames: int = 1,
) -> bytes:
    """Build an Annex-B H.264 SPS NAL unit (`00 00 00 01 67 ...`) for 8-bit 4:2:0 progressive video."""
    bw = BitWriter()
    bw.bits(profile_idc, 8)
    bw.bits(0, 8)  # constraint flags
    bw.bits(level_idc, 8)
    bw.ue(0)  # seq_parameter_set_id
    if profile_idc in (100, 110, 122, 244, 44, 83, 86, 118, 128):
        bw.ue(1)  # chroma_format_idc = 4:2:0
        bw.ue(0)  # bit_depth_luma_minus8
        bw.ue(0)  # bit_depth_chroma_minus8
        bw.bit(0)  # qpprime_y_zero_transform_bypass_flag
        bw.bit(0)  # seq_scaling_matrix_present_flag
    bw.ue(log2_max_frame_num_minus4)
    bw.ue(0)  # pic_order_cnt_type = 0
    bw.ue(log2_max_poc_lsb_minus4)
    bw.ue(max_num_ref_frames)
    bw.bit(0)  # gaps_in_frame_num_value_allowed_flag
    w_mbs = (width + 15) // 16
    h_mbs = (height + 15) // 16
    bw.ue(w_mbs - 1)
    bw.ue(h_mbs - 1)
    bw.bit(1)  # frame_mbs_only_flag = 1
    bw.bit(1)  # direct_8x8_inference_flag = 1
    crop_r = (w_mbs * 16 - width) // 2
    crop_b = (h_mbs * 16 - height) // 2
    if crop_r > 0 or crop_b > 0:
        bw.bit(1)
        bw.ue(0); bw.ue(crop_r); bw.ue(0); bw.ue(crop_b)
    else:
        bw.bit(0)
    bw.bit(0)  # vui_parameters_present_flag
    bw.rbsp_trailing_bits()
    return b"\x00\x00\x00\x01\x67" + ebsp_from_rbsp(bw.to_bytes())


def encode_h264_pps(qp: int = 26, cabac: bool = True, transform_8x8: bool = False) -> bytes:
    """Build an Annex-B H.264 PPS NAL unit (`00 00 00 01 68 ...`)."""
    bw = BitWriter()
    bw.ue(0)  # pps_id
    bw.ue(0)  # sps_id
    bw.bit(1 if cabac else 0)  # entropy_coding_mode_flag
    bw.bit(0)  # bottom_field_pic_order_in_frame_present_flag
    bw.ue(0)  # num_slice_groups_minus1
    bw.ue(0)  # num_ref_idx_l0_default_active_minus1
    bw.ue(0)  # num_ref_idx_l1_default_active_minus1
    bw.bit(0)  # weighted_pred_flag
    bw.bits(0, 2)  # weighted_bipred_idc
    bw.se(max(-26, min(25, qp - 26)))  # pic_init_qp_minus26
    bw.se(0)  # pic_init_qs_minus26
    bw.se(0)  # chroma_qp_index_offset
    bw.bit(1)  # deblocking_filter_control_present_flag
    bw.bit(0)  # constrained_intra_pred_flag
    bw.bit(0)  # redundant_pic_cnt_present_flag
    if transform_8x8:
        bw.bit(1)  # transform_8x8_mode_flag
        bw.bit(0)  # pic_scaling_matrix_present_flag
        bw.se(0)   # second_chroma_qp_index_offset
    bw.rbsp_trailing_bits()
    return b"\x00\x00\x00\x01\x68" + ebsp_from_rbsp(bw.to_bytes())


def _write_hevc_ptl(bw: BitWriter, level_idc: int = 120) -> None:
    """Write HEVC `profile_tier_level(1, 0)` for Main 8-bit profile."""
    bw.bits(0, 2)   # general_profile_space
    bw.bit(0)       # general_tier_flag
    bw.bits(1, 5)   # general_profile_idc = 1 (Main)
    bw.bits(1 << 30, 32)  # general_profile_compatibility_flag[1] = 1
    bw.bit(1)       # general_progressive_source_flag
    bw.bit(0)       # general_interlaced_source_flag
    bw.bit(0)       # general_non_packed_constraint_flag
    bw.bit(1)       # general_frame_only_constraint_flag
    bw.bits(0, 44)  # reserved_zero_44bits
    bw.bits(level_idc, 8)  # general_level_idc (120 = 4.0)


def encode_hevc_vps(level_idc: int = 120) -> bytes:
    """Build an Annex-B HEVC VPS NAL unit (`00 00 00 01 40 01 ...`)."""
    bw = BitWriter()
    bw.bits(0, 4)   # vps_video_parameter_set_id
    bw.bits(3, 2)   # vps_base_layer_internal_flag | available_flag
    bw.bits(0, 6)   # vps_max_layers_minus1
    bw.bits(0, 3)   # vps_max_sub_layers_minus1
    bw.bit(1)       # vps_temporal_id_nesting_flag
    bw.bits(0xFFFF, 16)
    _write_hevc_ptl(bw, level_idc)
    bw.bit(0)       # vps_sub_layer_ordering_info_present_flag
    bw.ue(1); bw.ue(0); bw.ue(0)
    bw.bits(0, 6)   # vps_max_layer_id
    bw.ue(0)        # vps_num_layer_sets_minus1
    bw.bit(0)       # vps_timing_info_present_flag
    bw.bit(0)       # vps_extension_flag
    bw.rbsp_trailing_bits()
    return b"\x00\x00\x00\x01\x40\x01" + ebsp_from_rbsp(bw.to_bytes())


def encode_hevc_sps(width: int, height: int, log2_max_poc_lsb_minus4: int = 4, level_idc: int = 120) -> bytes:
    """Build an Annex-B HEVC Main 8-bit 4:2:0 SPS NAL unit (`00 00 00 01 42 01 ...`)."""
    bw = BitWriter()
    bw.bits(0, 4)   # sps_video_parameter_set_id
    bw.bits(0, 3)   # sps_max_sub_layers_minus1
    bw.bit(1)       # sps_temporal_id_nesting_flag
    _write_hevc_ptl(bw, level_idc)
    bw.ue(0)        # sps_seq_parameter_set_id
    bw.ue(1)        # chroma_format_idc = 1 (4:2:0)
    w_a = (width + 7) & ~7
    h_a = (height + 7) & ~7
    bw.ue(w_a)
    bw.ue(h_a)
    if w_a != width or h_a != height:
        bw.bit(1)
        bw.ue(0); bw.ue((w_a - width) // 2); bw.ue(0); bw.ue((h_a - height) // 2)
    else:
        bw.bit(0)
    bw.ue(0)        # bit_depth_luma_minus8
    bw.ue(0)        # bit_depth_chroma_minus8
    bw.ue(log2_max_poc_lsb_minus4)
    bw.bit(0)       # sps_sub_layer_ordering_info_present_flag
    bw.ue(1); bw.ue(0); bw.ue(0)  # max_dec_pic_buffering_m1=1, max_num_reorder=0, max_latency=0
    bw.ue(0)        # log2_min_luma_coding_block_size_minus3 (8x8)
    bw.ue(2)        # log2_diff_max_min_luma_coding_block_size (32x32 CTU)
    bw.ue(0)        # log2_min_luma_transform_block_size_minus2 (4x4)
    bw.ue(3)        # log2_diff_max_min_luma_transform_block_size (32x32)
    bw.ue(0)        # max_transform_hierarchy_depth_inter
    bw.ue(0)        # max_transform_hierarchy_depth_intra
    bw.bit(0)       # scaling_list_enabled_flag
    bw.bit(0)       # amp_enabled_flag
    bw.bit(0)       # sample_adaptive_offset_enabled_flag
    bw.bit(0)       # pcm_enabled_flag
    bw.ue(0)        # num_short_term_ref_pic_sets
    bw.bit(0)       # long_term_ref_pics_present_flag
    bw.bit(0)       # sps_temporal_mvp_enabled_flag
    bw.bit(1)       # strong_intra_smoothing_enabled_flag
    bw.bit(0)       # vui_parameters_present_flag
    bw.bit(0)       # sps_extension_present_flag
    bw.rbsp_trailing_bits()
    return b"\x00\x00\x00\x01\x42\x01" + ebsp_from_rbsp(bw.to_bytes())


def encode_hevc_pps(qp: int = 26) -> bytes:
    """Build an Annex-B HEVC PPS NAL unit (`00 00 00 01 44 01 ...`)."""
    bw = BitWriter()
    bw.ue(0)        # pps_pic_parameter_set_id
    bw.ue(0)        # pps_seq_parameter_set_id
    bw.bit(0)       # dependent_slice_segments_enabled_flag
    bw.bit(0)       # output_flag_present_flag
    bw.bits(0, 3)   # num_extra_slice_header_bits
    bw.bit(0)       # sign_data_hiding_enabled_flag
    bw.bit(0)       # cabac_init_present_flag
    bw.ue(0)        # num_ref_idx_l0_default_active_minus1
    bw.ue(0)        # num_ref_idx_l1_default_active_minus1
    bw.se(max(-26, min(25, qp - 26)))  # init_qp_minus26
    bw.bit(0)       # constrained_intra_pred_flag
    bw.bit(0)       # transform_skip_enabled_flag
    bw.bit(0)       # cu_qp_delta_enabled_flag
    bw.se(0); bw.se(0)  # pps_cb_qp_offset, pps_cr_qp_offset
    bw.bit(0)       # pps_slice_chroma_qp_offsets_present_flag
    bw.bit(0)       # weighted_pred_flag
    bw.bit(0)       # weighted_bipred_flag
    bw.bit(0)       # transquant_bypass_enabled_flag
    bw.bit(0)       # tiles_enabled_flag
    bw.bit(0)       # entropy_coding_sync_enabled_flag
    bw.bit(1)       # pps_loop_filter_across_slices_enabled_flag
    bw.bit(0)       # deblocking_filter_control_present_flag
    bw.bit(0)       # pps_scaling_list_data_present_flag
    bw.bit(0)       # lists_modification_present_flag
    bw.ue(0)        # log2_parallel_merge_level_minus2
    bw.bit(0)       # slice_segment_header_extension_present_flag
    bw.bit(0)       # pps_extension_present_flag
    bw.rbsp_trailing_bits()
    return b"\x00\x00\x00\x01\x44\x01" + ebsp_from_rbsp(bw.to_bytes())


def _wrap_av1_obu(obu_type: int, payload: bytes) -> bytes:
    hdr = ((obu_type & 0xF) << 3) | 0x02  # has_size_field=1
    return bytes([hdr]) + encode_leb128(len(payload)) + payload


def encode_av1_ivf_header(width: int, height: int, num_frames: int, fps: int = 30) -> bytes:
    """Build a 32-byte IVF (`DKIF` / `AV01`) container header."""
    return struct.pack("<4sHH4sHHIIII", b"DKIF", 0, 32, b"AV01", width, height, fps, 1, num_frames, 0)


def wrap_ivf_frame(pts: int, payload: bytes) -> bytes:
    """Wrap one AV1 temporal unit in a 12-byte IVF frame header."""
    return struct.pack("<IQ", len(payload), pts) + payload


def encode_av1_temporal_delimiter_obu() -> bytes:
    return _wrap_av1_obu(_AV1_OBU_TEMPORAL_DELIMITER, b"")


def encode_av1_seq_hdr_obu(
    width: int,
    height: int,
    use_128x128_sb: int = 0,
    enable_cdef: int = 1,
    enable_restoration: int = 0,
) -> bytes:
    """Build a Main 8-bit 4:2:0 AV1 `OBU_SEQUENCE_HEADER` matching NVENC AV1 defaults."""
    bw = BitWriter()
    bw.bits(0, 3)   # seq_profile = 0 (Main)
    bw.bit(0)       # still_picture
    bw.bit(0)       # reduced_still_picture_header
    bw.bit(0)       # timing_info_present_flag
    bw.bit(0)       # initial_display_delay_present_flag
    bw.bits(0, 5)   # operating_points_cnt_minus_1
    bw.bits(0, 12)  # operating_point_idc
    bw.bits(8, 5)   # seq_level_idx = 8 (4.0)
    bw.bit(0)       # seq_tier = 0
    w_bits = max(1, (width - 1).bit_length())
    h_bits = max(1, (height - 1).bit_length())
    bw.bits(w_bits - 1, 4)
    bw.bits(h_bits - 1, 4)
    bw.bits(width - 1, w_bits)
    bw.bits(height - 1, h_bits)
    bw.bit(0)       # frame_id_numbers_present_flag
    bw.bit(use_128x128_sb & 1)
    bw.bit(0)       # enable_filter_intra
    bw.bit(0)       # enable_intra_edge_filter
    bw.bit(0)       # enable_interintra_compound
    bw.bit(0)       # enable_masked_compound
    bw.bit(0)       # enable_warped_motion
    bw.bit(0)       # enable_dual_filter
    bw.bit(1)       # enable_order_hint
    bw.bit(0)       # enable_jnt_comp
    bw.bit(0)       # enable_ref_frame_mvs
    bw.bit(0); bw.bit(0)  # seq_choose_screen_content_tools=0, force_screen_content_tools=0
    bw.bits(7, 3)   # order_hint_bits_minus_1 = 7 (8-bit order_hint)
    bw.bit(0)       # enable_superres
    bw.bit(enable_cdef & 1)
    bw.bit(enable_restoration & 1)
    # color_config() for 8-bit 4:2:0
    bw.bit(0)       # high_bitdepth
    bw.bit(0)       # mono_chrome
    bw.bit(0)       # color_description_present_flag
    bw.bit(0)       # color_range (limited)
    bw.bits(0, 2)   # chroma_sample_position
    bw.bit(0)       # separate_uv_delta_q
    bw.bit(0)       # film_grain_params_present
    bw.rbsp_trailing_bits()
    return _wrap_av1_obu(_AV1_OBU_SEQUENCE_HEADER, bw.to_bytes())


def encode_av1_frame_hdr_obu(
    width: int,
    height: int,
    frame_type: int,
    qindex: int,
    order_hint: int,
    refresh_flags: int,
    ref_idx: int = 0,
    filter_level: int = 0,
    cdef_damping_m3: int = 0,
    enable_cdef: int = 1,
    use_128x128_sb: int = 0,
    tile_payload: bytes | None = None,
) -> bytes:
    """Build AV1 `OBU_FRAME_HEADER` (or combined `OBU_FRAME` if `tile_payload` is given)."""
    bw = BitWriter()
    is_intra = frame_type in (_AV1_KEY_FRAME, _AV1_INTRA_ONLY_FRAME)
    bw.bit(0)       # show_existing_frame = 0
    bw.bits(frame_type & 3, 2)
    bw.bit(1)       # show_frame = 1
    if not (frame_type == _AV1_KEY_FRAME):
        bw.bit(0)   # error_resilient_mode = 0
    bw.bit(0)       # disable_cdf_update = 0
    bw.bit(0)       # frame_size_override_flag = 0
    bw.bits(order_hint & 0xFF, 8)
    if not is_intra:
        bw.bits(0, 3)  # primary_ref_frame = 0
        bw.bits(refresh_flags & 0xFF, 8)
        bw.bit(0)   # frame_refs_short_signaling = 0
        for _ in range(7):
            bw.bits(ref_idx & 7, 3)
        bw.bit(0)   # render_and_frame_size_different = 0
        bw.bit(0)   # allow_high_precision_mv = 0
        bw.bit(0); bw.bits(0, 2)  # interp_filter = EIGHTTAP
        bw.bit(0)   # is_motion_mode_switchable = 0
    else:
        bw.bit(0)   # render_and_frame_size_different = 0
    bw.bit(0)       # disable_frame_end_update_cdf = 0
    # tile_info(): 1x1 uniform tile
    mi_cols = 2 * ((width + 7) >> 3)
    mi_rows = 2 * ((height + 7) >> 3)
    sb_cols = ((mi_cols + 31) >> 5) if use_128x128_sb else ((mi_cols + 15) >> 4)
    sb_rows = ((mi_rows + 31) >> 5) if use_128x128_sb else ((mi_rows + 15) >> 4)
    bw.bit(1)       # uniform_tile_spacing_flag = 1
    if _av1_tile_log2(1, min(sb_cols, 64)) > 0:
        bw.bit(0)   # increment_tile_cols_log2 = 0
    if _av1_tile_log2(1, min(sb_rows, 64)) > 0:
        bw.bit(0)   # increment_tile_rows_log2 = 0
    # quantization_params()
    bw.bits(qindex & 0xFF, 8)
    bw.bit(0); bw.bit(0); bw.bit(0)  # y_dc, u_dc, u_ac delta = 0
    bw.bit(0)       # using_qmatrix = 0
    # segmentation_params()
    bw.bit(0)       # segmentation_enabled = 0
    # delta_q_params()
    if qindex > 0:
        bw.bit(0)   # delta_q_present = 0
    # loop_filter_params()
    if qindex > 0:
        bw.bits(filter_level & 0x3F, 6)
        bw.bits(filter_level & 0x3F, 6)
        if filter_level:
            bw.bits(filter_level & 0x3F, 6)
            bw.bits(filter_level & 0x3F, 6)
        bw.bits(0, 3)  # sharpness
        bw.bit(0)      # loop_filter_delta_enabled = 0
    # cdef_params()
    if qindex > 0 and enable_cdef:
        bw.bits(cdef_damping_m3 & 3, 2)
        bw.bits(0, 2)  # cdef_bits = 0 (1 entry)
        bw.bits(0, 4); bw.bits(0, 2)  # y pri/sec = 0
        bw.bits(0, 4); bw.bits(0, 2)  # uv pri/sec = 0
    # read_tx_mode()
    if qindex > 0:
        bw.bit(0)   # TX_MODE_LARGEST
    # frame_reference_mode()
    if not is_intra:
        bw.bit(0)   # SINGLE_REFERENCE
    bw.bit(0)       # reduced_tx_set = 0
    # global_motion_params()
    if not is_intra:
        for _ in range(7):
            bw.bit(0)  # is_global = 0
    if tile_payload is not None:
        bw.byte_align_zero()
        return _wrap_av1_obu(_AV1_OBU_FRAME, bw.to_bytes() + tile_payload)
    bw.rbsp_trailing_bits()
    return _wrap_av1_obu(_AV1_OBU_FRAME_HEADER, bw.to_bytes())


def swizzle_nv12_tile16x16_cpu(y_plane: np.ndarray, u_plane: np.ndarray, v_plane: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Pack linear 4:2:0 Y/U/V into NVENC 16x16 tiled semi-planar NV12 surfaces (`tiled_16x16=1`)."""
    h, w = y_plane.shape
    stride = (w + 63) & ~63
    h_pad = (h + 15) & ~15
    ch_pad = ((h // 2) + 15) & ~15

    y_lin = np.zeros((h_pad, stride), dtype=np.uint8)
    y_lin[:h, :w] = y_plane
    uv_lin = np.zeros((ch_pad, stride), dtype=np.uint8)
    uv_lin[: h // 2, 0:w:2] = u_plane
    uv_lin[: h // 2, 1:w:2] = v_plane

    # Tile 16x16: [ty, tx, 16, 16] flattened
    y_t = y_lin.reshape(h_pad // 16, 16, stride // 16, 16).transpose(0, 2, 1, 3).reshape(-1).copy()
    uv_t = uv_lin.reshape(ch_pad // 16, 16, stride // 16, 16).transpose(0, 2, 1, 3).reshape(-1).copy()
    return y_t, uv_t, stride, h_pad


def build_nvenc_tile16x16_swizzle_kernel(threads_per_block: int = 64, dump_asm: bool = False):
    """Build native Blackwell sm_120 NIR->NAK kernel: pitch-linear uint8 -> 16x16 tiled NVENC surface.

    Constant buffer args:
      0x00 (u64): lin_src_va   (uint8[height, width])
      0x08 (u64): tiled_dst_va (16x16 tiled uint8 surface, stride bytes per row)
      0x10 (u32): width        (multiple of 4)
      0x14 (u32): height
      0x18 (u32): stride       (multiple of 16)
    """
    import os
    import sys

    _comp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compiler")
    if _comp not in sys.path:
        sys.path.insert(0, _comp)
    from nvgpu_nak import NIRKernel

    k = NIRKernel(f"nvenc_tile16x16_swizzle_tpb{threads_per_block}", local_size=(threads_per_block, 1, 1))
    src_ptr = k.load_arg_u64(0x00)
    dst_ptr = k.load_arg_u64(0x08)
    width = k.load_arg_u32(0x10)
    height = k.load_arg_u32(0x14)
    stride = k.load_arg_u32(0x18)

    wg_x = k.channel(k.workgroup_id(), 0)
    tid = k.channel(k.local_invocation_id(), 0)
    gid = k.iadd(k.imul(wg_x, k.imm_u32(threads_per_block)), tid)

    w4 = k.ushr(width, k.imm_u32(2))
    total_w4 = k.imul(w4, height)
    tiles_x = k.ushr(stride, k.imm_u32(4))

    with k.if_(k.ult(gid, total_w4)):
        x4 = k.umod(gid, w4)
        y = k.udiv(gid, w4)
        x = k.ishl(x4, k.imm_u32(2))

        src_off = k.iadd(k.imul(y, width), x)
        px4 = k.load_global(k.iadd(src_ptr, k.u2u64(src_off)), 1, 32, align=4)

        tx = k.ushr(x, k.imm_u32(4))
        ty = k.ushr(y, k.imm_u32(4))
        tile_idx = k.iadd(k.imul(ty, tiles_x), tx)
        in_tile = k.ior(k.ishl(k.iand(y, k.imm_u32(15)), k.imm_u32(4)), k.iand(x, k.imm_u32(15)))
        dst_off = k.iadd(k.ishl(tile_idx, k.imm_u32(8)), in_tile)
        k.store_global(k.iadd(dst_ptr, k.u2u64(dst_off)), px4, align=4)

    return k.compile(dump_asm=dump_asm)


def _pack_nvenc_surface_cfg(
    buf: bytearray,
    offset: int,
    width: int,
    height: int,
    stride: int,
    tiled_16x16: int = 1,
    memory_mode: int = 0,
    block_height: int = 0,
) -> None:
    """Pack 32-byte `nvenc_{h264,h265,av1}_surface_cfg_s` per `nvenc_drv.h`."""
    flags = (block_height & 0x7F) | ((tiled_16x16 & 1) << 7) | ((memory_mode & 3) << 8)
    struct.pack_into(
        "<HHHHHHIIIII",
        buf, offset,
        width - 1, height - 1, stride, stride, 0, 0,
        0, 0, 0, 0, flags,
    )


def build_nvenc_h264_pic_setup(
    width: int,
    height: int,
    stride: int,
    pic_type: int,
    frame_num: int,
    poc_lsb: int,
    qp: int = 26,
    bs_buf_size: int = 1 << 20,
    hist_buf_size: int = 65536,
    cabac: bool = True,
    magic: int = 0xCFB70006,
) -> bytes:
    """Pack `nvenc_h264_drv_pic_setup_s` (512B) + slice/me/md/quant controls (total 1280B, 256B aligned).

    Exact clang-verified offsets against `nvenc_drv.h` (`NV_NVENC_8_2`):
      - 0: magic, 4: refpic_cfg, 36: input_cfg, 68: outputpic_cfg
      - 100: sps_data (4B), 104: pps_data (8B), 112: rate_control (88B), 200: pic_control (276B)
      - 512: slice_control (128B), 640: me_control (192B), 832: md_control (128B), 960: quant_control (192B)
    """
    buf = bytearray(1280)
    struct.pack_into("<I", buf, 0, magic)
    _pack_nvenc_surface_cfg(buf, 4, width, height, stride, tiled_16x16=1)
    _pack_nvenc_surface_cfg(buf, 36, width, height, stride, tiled_16x16=1)
    _pack_nvenc_surface_cfg(buf, 68, width, height, stride, tiled_16x16=1)

    # sps_data (off=100, 4B): High(100), Level 4.1(41), 4:2:0(1), poc_type=0, frame_mbs_only=1
    sps_w = 100 | (41 << 8) | (1 << 16) | (0 << 18) | (0 << 20) | (0 << 24) | (1 << 28)
    struct.pack_into("<I", buf, 100, sps_w)

    # pps_data (off=104, 8B)
    qp_m26 = max(-26, min(25, qp - 26)) & 0x3F
    pps_w0 = 0 | ((1 if cabac else 0) << 8) | (0 << 9) | (0 << 14) | (0 << 19) | (qp_m26 << 21)
    pps_w1 = (1 << 6)  # deblocking_filter_control_present_flag=1
    struct.pack_into("<II", buf, 104, pps_w0, pps_w1)

    # rate_control (off=112, 88B): Constant QP
    struct.pack_into("<BBBBBBBBBB", buf, 112, 0, qp, qp, qp, 0, 0, 0, 51, 51, 51)

    # pic_control (off=200, 276B)
    pc = 200
    buf[pc + 0] = 0 if pic_type == 0 else 0xFF  # l0[0] = ref slot 0 for P-frames
    for i in range(1, 8):
        buf[pc + i] = 0xFF
    for i in range(8):
        buf[pc + 8 + i] = 0xFF
    buf[pc + 16] = 2  # temp_dist_l0[0]
    struct.pack_into("<I", buf, pc + 168, 0)         # max_slice_size
    struct.pack_into("<I", buf, pc + 172, bs_buf_size)  # max_byte_count_before_resid_zero
    struct.pack_into("<HHHH", buf, pc + 180, frame_num & 0xFFFF, poc_lsb & 0xFFFF, 0, 0)
    struct.pack_into("<BBBB", buf, pc + 192, 0, 0, 0, 0)  # num_*_minus1 = 0 (1 entry each)
    struct.pack_into("<IIII", buf, pc + 196, 512, 640, 832, 960)  # slice/me/md/q offsets
    struct.pack_into("<III", buf, pc + 212, hist_buf_size, bs_buf_size, 0)
    # pc+224: pic_struct=0, pic_type(2..3), ref_pic_flag=1(4), slice_mode=1(5)
    w_pc224 = 0 | ((pic_type & 3) << 2) | (1 << 4) | (1 << 5)
    struct.pack_into("<I", buf, pc + 224, w_pc224)
    # pc+230: codec=3 (H264) | e4byteStartCode=1 (bit 3)
    buf[pc + 230] = 3 | (1 << 3)
    struct.pack_into("<II", buf, pc + 236, 128, 128 + 16)  # slice_stat_offset, mpec_stat_offset

    # slice_control (off=512, 128B)
    w_mbs = (width + 15) // 16
    h_mbs = (height + 15) // 16
    num_mbs = w_mbs * h_mbs
    sc = 512
    struct.pack_into("<I", buf, sc + 0, (num_mbs & 0x7FFFF) | ((qp & 0xFF) << 19))
    struct.pack_into("<I", buf, sc + 4, 0)
    force_intra = 1 if pic_type in (2, 3) else 0
    struct.pack_into("<BBH", buf, sc + 8, 0, 0, (51 & 0xFF) | (force_intra << 8))

    # md_control (off=832, 128B): enable all intra 4x4/16x16/chroma + L0 16x16/16x8/8x16/8x8 + pskip
    md = 832
    md_w1 = 0x1FF | (0x1FF << 9) | (0xF << 18) | (0xF << 22)
    md_w2 = 0x0F | (1 << 27)  # l0_part 16x16..8x8 + pskip_enable
    struct.pack_into("<II", buf, md + 4, md_w1, md_w2)
    return bytes(buf)


def build_nvenc_hevc_pic_setup(
    width: int,
    height: int,
    stride: int,
    pic_type: int,
    poc_lsb: int,
    qp: int = 26,
    bs_buf_size: int = 1 << 20,
    hist_buf_size: int = 65536,
    magic: int = 0xCFB70006,
) -> bytes:
    """Pack `nvenc_h265_drv_pic_setup_s` (1024B) + slice/me/md/quant controls (total 1536B, 256B aligned).

    Exact clang-verified offsets against `nvenc_drv.h` (`NV_NVENC_8_2`):
      - 0: magic, 4..99: refpic/input/output surface cfgs, 100: sps_data (8B), 108: pps_data (8B)
      - 116: rate_control (96B), 212: pic_control (536B)
      - 1024: slice_control (64B), 1088: me_control (192B), 1280: md_control (128B), 1408: quant_control (16B)
    """
    buf = bytearray(1536)
    struct.pack_into("<I", buf, 0, magic)
    _pack_nvenc_surface_cfg(buf, 4, width, height, stride, tiled_16x16=1)
    _pack_nvenc_surface_cfg(buf, 36, width, height, stride, tiled_16x16=1)
    _pack_nvenc_surface_cfg(buf, 68, width, height, stride, tiled_16x16=1)

    # sps_data (off=100, 8B): 4:2:0(1), log2_poc_m4=4, min_cu=0(8x8), max_cu=2(32x32), min_tu=0(4x4), max_tu=3(32x32)
    sps_w0 = 1 | (4 << 3) | (0 << 7) | (2 << 9) | (0 << 11) | (3 << 13) | (1 << 24)  # strong_intra_smoothing=1
    sps_w1 = 0
    struct.pack_into("<II", buf, 100, sps_w0, sps_w1)

    # pps_data (off=108, 8B)
    qp_m26 = max(-26, min(25, qp - 26)) & 0x3F
    pps_w0 = 1 << 22  # pps_loop_filter_across_slices_enabled_flag=1
    pps_w1 = qp_m26
    struct.pack_into("<II", buf, 108, pps_w0, pps_w1)

    # rate_control (off=116, 96B)
    struct.pack_into("<BBBBBBBBBB", buf, 116, 0, qp, qp, qp, 0, 0, 0, 51, 51, 51)

    # pic_control (off=212, 536B)
    pc = 212
    buf[pc + 0] = 0 if pic_type == 0 else 0xFF
    for i in range(1, 8):
        buf[pc + i] = 0xFF
    for i in range(8):
        buf[pc + 8 + i] = 0xFF
    buf[pc + 16] = 1
    struct.pack_into("<I", buf, pc + 172, bs_buf_size)
    struct.pack_into("<HH", buf, pc + 176, 1 << 1, poc_lsb & 0xFFFF)  # pic_output_flag=1
    struct.pack_into("<BBBB", buf, pc + 180, 0, 0, 0, 0)
    struct.pack_into("<IIII", buf, pc + 184, 1024, 1088, 1280, 1408)
    struct.pack_into("<III", buf, pc + 200, hist_buf_size, bs_buf_size, 0)

    ctu_w = (width + 31) // 32
    ctu_h = (height + 31) // 32
    num_ctus = ctu_w * ctu_h
    ceil_log2_ctus = max(1, (num_ctus - 1).bit_length())
    # pc+212: pic_type(0..1), ref_pic_flag=1(2), slice_mode=1(3), codec=4(HEVC? or 3)(5..7), ceil_log2_ctbs(8..13)
    w_pc212 = (pic_type & 3) | (1 << 2) | (1 << 3) | (3 << 5) | ((ceil_log2_ctus & 0x3F) << 8)
    struct.pack_into("<I", buf, pc + 212, w_pc212)
    struct.pack_into("<II", buf, pc + 220, 128, 128 + 16)  # slice_stat_offset, mpec_stat_offset
    nal_type = 19 if pic_type == 3 else 1  # IDR_W_RADL=19, TRAIL_R=1
    # pc+232: e4byteStartCode=1(bit 7), nal_unit_type(8..13), nuh_temporal_id_plus1=1(20..22)
    w_pc232 = (1 << 7) | ((nal_type & 0x3F) << 8) | (1 << 20)
    struct.pack_into("<I", buf, pc + 232, w_pc232)

    # short_term_rps at pc+236 (for P-frames: 1 negative ref with delta_poc=-1)
    if pic_type == 0:
        struct.pack_into("<hh hH", buf, pc + 236 + 8, 1, 0, 0, 1)  # num_neg=1, num_pos=0, delta_poc_s0_m1[0]=0, used=1

    # slice_control (off=1024, 64B)
    sc = 1024
    sl_type = 2 if pic_type in (2, 3) else 1  # 2=I, 1=P
    struct.pack_into("<I", buf, sc + 0, (num_ctus & 0x7FFFF) | ((qp & 0xFF) << 19))
    w_sc4 = (sl_type << 1) | (1 << 9) | (51 << 18) | ((1 if pic_type in (2, 3) else 0) << 26)
    struct.pack_into("<I", buf, sc + 4, w_sc4)

    # md_control (off=1280, 128B): enable intra modes & CU 16/32/64 + TU 4..32
    md = 1280
    struct.pack_into("<IIIIII", buf, md + 4, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0x3FFFFFFF)
    struct.pack_into("<BBBB", buf, md + 28, 0x07, 0x07, 0x01, 0x1F)  # CU parts + intra sizes
    struct.pack_into("<I", buf, md + 32, 0x1F | (0xF << 11) | (1 << 16))  # chroma modes + TU 4..32 + pskip
    return bytes(buf)


def build_nvenc_av1_pic_setup(
    width: int,
    height: int,
    stride: int,
    frame_type: int,
    qindex: int = 100,
    bs_buf_size: int = 1 << 20,
    hist_buf_size: int = 65536,
    magic: int = 0xCFB70006,
) -> bytes:
    """Pack `nvenc_av1_drv_pic_setup_s` (768B) + `nvenc_av1_tile_control_s` (32B) (total 1024B, 256B aligned).

    Exact clang-verified offsets against `nvenc_drv.h` (`NV_NVENC_8_2`):
      - 0: magic, 4..99: surface cfgs, 100: seqhdr_data (4B), 104: framehdr_data (64B)
      - 168: rate_control (96B), 264: pic_control (112B), 408: md_control (160B), 568: me_control (192B)
      - 768: nvenc_av1_tile_control_s (32B)
    """
    buf = bytearray(1024)
    struct.pack_into("<I", buf, 0, magic)
    _pack_nvenc_surface_cfg(buf, 4, width, height, stride, tiled_16x16=1)
    _pack_nvenc_surface_cfg(buf, 36, width, height, stride, tiled_16x16=1)
    _pack_nvenc_surface_cfg(buf, 68, width, height, stride, tiled_16x16=1)

    # seqhdr_data (off=100, 4B): min_cu=1(16x16), max_cu=3(64x64), chroma=1(4:2:0), bit_depth_m8=0, enable_cdef=1
    seq_w = 1 | (3 << 2) | (1 << 4) | (1 << 28)
    struct.pack_into("<I", buf, 100, seq_w)

    # framehdr_data (off=104, 64B)
    fh = 104
    fh_w0 = (frame_type & 3) | (1 << 9)  # frame_end_update_cdf=1, frame_tx_mode=0 (LARGEST)
    struct.pack_into("<II", buf, fh + 0, fh_w0, (1 << 11) | (1 << 15))  # mc_hfilter/vfilter=EIGHTTAP
    # quant_cfg at fh+56 (4B): base_q_idx, delta_y_dc=0, delta_uv_dc=0, delta_uv_ac=0
    struct.pack_into("<Bbbb", buf, fh + 56, qindex & 0xFF, 0, 0, 0)

    # rate_control (off=168, 96B)
    struct.pack_into("<BBBBBBBBBB", buf, 168, 0, qindex, qindex, qindex, 0, 0, 0, 255, 255, 255)

    # pic_control (off=264, 112B)
    pc = 264
    is_inter = 1 if frame_type == _AV1_INTER_FRAME else 0
    buf[pc + 0] = 0 if is_inter else 0xFF  # l0[0]
    for i in range(1, 4):
        buf[pc + i] = 0xFF
    for i in range(3):
        buf[pc + 4 + i] = 0xFF
    buf[pc + 7] = 1  # temp_dist_l0[0]
    struct.pack_into("<I", buf, pc + 24, bs_buf_size)  # max_byte_count_before_resid_zero
    # pc+28: pic_output_flag=1(bit 2), num_ref_idx_l0_active(5..7)
    struct.pack_into("<I", buf, pc + 28, (1 << 2) | ((1 if is_inter else 0) << 5))
    struct.pack_into("<I", buf, pc + 32, 0)  # max_tu_depth, num_tiles_minus1=0
    struct.pack_into("<II", buf, pc + 36, 0, 768)  # prob_tables_offset=0, tile_control_offset=768
    struct.pack_into("<III", buf, pc + 44, hist_buf_size, bs_buf_size, 0)
    nv_pic_type = 3 if frame_type == _AV1_KEY_FRAME else 0
    # pc+56: pic_type(0..1), ref_pic_flag=1(2), codec=7(AV1)(3..5), num_tile_cols=1(7..14), num_tile_rows=1(15..22), ctx_update_tile_id=0
    w_pc56 = (nv_pic_type & 3) | (1 << 2) | (7 << 3) | (1 << 7) | (1 << 15)
    struct.pack_into("<I", buf, pc + 56, w_pc56)
    struct.pack_into("<II", buf, pc + 64, 128, 128 + 128 * 16)  # tile_stat_offset, mpec_stat_offset

    sb_w = (width + 63) // 64
    sb_h = (height + 63) // 64
    struct.pack_into("<BBHHHH", buf, pc + 88, 0, 1, sb_w, sb_h, 0, 0)

    # md_control (off=408, 160B): enable 16x16..64x64 inter/intra + TU 4..32 + base intra modes
    md = 408
    md_w0 = 0x3FF | (0xF << 10)  # cu8..64 parts + tu 4..32
    struct.pack_into("<I", buf, md + 0, md_w0)
    struct.pack_into("<HHHHH", buf, md + 68, 0x1FFF, 0x1FFF, 0x1FFF, 0x1FFF, 0x1FFF)

    # tile_control (off=768, 32B): single tile covering full frame [0..sb_w-1, 0..sb_h-1]
    tc = 768
    tile_type = 2 if frame_type == _AV1_KEY_FRAME else 1
    struct.pack_into("<HHHH", buf, tc + 0, 0, 0, sb_w - 1, sb_h - 1)
    w_tc8 = (0 & 0xFF) | (255 << 8) | ((qindex & 0xFF) << 16) | ((tile_type & 3) << 24) | ((1 if frame_type == _AV1_KEY_FRAME else 0) << 26) | (1 << 27)
    struct.pack_into("<I", buf, tc + 8, w_tc8)
    return bytes(buf)


def _validate_nvenc_frames(frames):
    if not frames or len(frames[0]) != 3 or frames[0][0].ndim != 2:
        raise ValueError("Expected at least one planar YUV420 frame")
    h, w = frames[0][0].shape
    if not (0 < w <= 8192 and 0 < h <= 8192) or w % 2 or h % 2:
        raise ValueError("NVENC requires even dimensions up to 8192x8192")
    chroma = (h // 2, w // 2)
    for i, frame in enumerate(frames):
        if (len(frame) != 3 or any(p.dtype != np.uint8 for p in frame)
                or tuple(p.shape for p in frame) != ((h, w), chroma, chroma)):
            raise ValueError(f"Invalid 8-bit YUV420 layout at frame {i}")
    return h, w


class NvencEngineError(RuntimeError):
    """Submission or firmware failure. Do not reuse this encoder channel."""


def _submit_nvenc(dev, job, setup_size):
    # SET_IN_DRV_PIC_SETUP takes bits 8..39. Reject truncation before submit.
    va = job.pic_setup_va
    if not va or va & 255 or va + setup_size > 1 << 40:
        raise ValueError(f"Invalid NVENC picture setup address {va:#x} size={setup_size}")
    try:
        return dev.nvenc_encode(job, timeout_ms=5000)
    except Exception as exc:
        raise NvencEngineError(f"{exc}, setup={va:#x} size={setup_size}") from exc


def _check_nvenc_status(codec: str, frame_idx: int, st: np.ndarray, capacity: int, setup_va=0, setup_size=0) -> tuple[int, int]:
    """Decode `nvenc_*_pic_stat_s` header words: return `(total_bytes, cycles)` or raise on error."""
    if st.ndim != 1 or st.size < 7:
        raise ValueError("Truncated NVENC status")
    err_word = int(st[1])
    err_status = err_word & 0x3
    ucode_err = (err_word >> 2) & 0x3FFFFFFF
    if err_status or ucode_err:
        # Common error codes in nvenc_drv.h. Keep raw codes for other firmware revisions.
        reason = {1: "E_GPTMR_TIMEOUT", 2: "E_MAGIC_NUMBER_MISMATCH",
                  3: "E_PICSETUP_OFFSET", 4: "E_ENC_STATUS_OUTPUT_OFFSET",
                  5: "E_OUTPUT_BITSTREAM_OFFSET"}.get(ucode_err, "unknown")
        raise NvencEngineError(
            f"NVENC0 {codec} frame {frame_idx} error: status={err_status}, "
            f"ucode={ucode_err:#x} ({reason}) setup={setup_va:#x} size={setup_size}"
        )
    total = (int(st[2]) + 7) // 8
    if not 0 < total <= capacity:
        raise ValueError(f"NVENC0 {codec} frame {frame_idx}: {total} bytes for {capacity}-byte output")
    return total, int(st[6])


def nvenc_encode_h264_sequence(
    dev: Device,
    frames_yuv: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    qp: int = 26,
    gop: int = 30,
    magic: int = 0xCFB70006,
) -> EncodedSequenceResult:
    """Encode a sequence of 4:2:0 YUV frames to Annex-B H.264 on 9th-Gen NVENC0 (`0xCFB7`, `app_id=1`)."""
    h, w = _validate_nvenc_frames(frames_yuv)
    stride = (w + 63) & ~63
    h_pad = (h + 15) & ~15
    ch_pad = ((h // 2) + 15) & ~15
    y_sz = stride * h_pad
    uv_sz = stride * ch_pad
    bs_cap = max(256 * 1024, w * h * 2)
    hist_sz = max(65536, ((w + 15) // 16) * 256)

    sps = encode_h264_sps(w, h)
    pps = encode_h264_pps(qp=qp, cabac=True)
    stream = bytearray(sps + pps)

    ref_y = [dev.from_numpy(np.zeros(y_sz, dtype=np.uint8)) for _ in range(2)]
    ref_c = [dev.from_numpy(np.zeros(uv_sz, dtype=np.uint8)) for _ in range(2)]
    d_hist = dev.from_numpy(np.zeros(hist_sz, dtype=np.uint8))
    d_bs = dev.alloc(bs_cap)
    d_st = dev.from_numpy(np.zeros(4096, dtype=np.uint8))
    results: list[EncodedFrameResult] = []
    try:
        for fi, (y, u, v) in enumerate(frames_yuv):
            is_idr = (fi % max(1, gop)) == 0
            pic_type = 3 if is_idr else 0  # 3=IDR, 0=P
            frame_num = 0 if is_idr else (fi % max(1, gop))
            poc_lsb = (frame_num * 2) & 0xF
            cur_slot = fi & 1
            prev_slot = cur_slot ^ 1

            y_t, uv_t, _, _ = swizzle_nv12_tile16x16_cpu(y, u, v)
            pic_b = build_nvenc_h264_pic_setup(
                w, h, stride, pic_type, frame_num, poc_lsb, qp=qp,
                bs_buf_size=bs_cap, hist_buf_size=hist_sz, magic=magic,
            )
            d_pic = dev.from_numpy(np.frombuffer(pic_b, dtype=np.uint8))
            d_in_y = dev.from_numpy(y_t)
            d_in_uv = dev.from_numpy(uv_t)
            try:
                # SET_CONTROL_PARAMS: codec_type=3 (H264) | topLevel(1<<4) | sliceStat(1<<11) | dumpCycles(1<<14)
                ctrl = 3 | (1 << 4) | (1 << 11) | (1 << 14)
                job = NVGPUNvencJob(
                    app_id=1,  # NVC9B7_SET_APPLICATION_ID_ID_NVENC_H264
                    control_params=ctrl,
                    frame_idx=fi,
                    pic_setup_va=d_pic.gpu_va,
                    status_va=d_st.gpu_va,
                    bitstream_va=d_bs.gpu_va,
                    history_va=d_hist.gpu_va,
                    in_luma_va=d_in_y.gpu_va,
                    in_chroma_u_va=d_in_uv.gpu_va,
                    in_chroma_v_va=0,
                    recon_luma_va=ref_y[cur_slot].gpu_va,
                    recon_chroma_va=ref_c[cur_slot].gpu_va,
                )
                extras = [
                    (0x400, ref_y[prev_slot].gpu_va, 0),  # SET_IN_REF_PIC0_LUMA
                    (0x440, ref_c[prev_slot].gpu_va, 0),  # SET_IN_REF_PIC0_CHROMA
                    (0x4C8, 1, 1),                        # SET_TOTAL_CORE_NUM = 1
                    (0x4CC, 0, 1),                        # SET_PER_CORE_SET_CORE_INDEX(0) = 0
                    (0x4D0, d_bs.gpu_va, 0),              # SET_PER_CORE_SET_OUT_BITSTREAM(0)
                ]
                job.num_extra = len(extras)
                for ei, (m, va, is_raw) in enumerate(extras):
                    job.extra_method[ei] = m
                    job.extra_val[ei] = va
                    job.extra_is_raw[ei] = is_raw

                gpu_us = _submit_nvenc(dev, job, len(pic_b))
                st = d_st.to_numpy(np.uint32, (32,))
                nbytes, cycles = _check_nvenc_status("H.264", fi, st, bs_cap, job.pic_setup_va, len(pic_b))
                nal_data = d_bs.to_numpy(np.uint8, (nbytes,)).tobytes()
                stream += nal_data
                results.append(EncodedFrameResult(
                    data=nal_data, frame_type="IDR" if is_idr else "P", gpu_us=gpu_us,
                    extra=dict(bytes=nbytes, cycles=cycles, qp=qp, frame_num=frame_num),
                ))
            finally:
                for b in (d_pic, d_in_y, d_in_uv):
                    b.free()
    finally:
        for b in ref_y + ref_c + [d_hist, d_bs, d_st]:
            b.free()
    return EncodedSequenceResult(bitstream=bytes(stream), frames=results, codec="h264", width=w, height=h)


def nvenc_encode_hevc_sequence(
    dev: Device,
    frames_yuv: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    qp: int = 26,
    gop: int = 30,
    magic: int = 0xCFB70006,
) -> EncodedSequenceResult:
    """Encode a sequence of 4:2:0 YUV frames to Annex-B HEVC (H.265) on 9th-Gen NVENC0 (`0xCFB7`, `app_id=3`)."""
    h, w = _validate_nvenc_frames(frames_yuv)
    stride = (w + 63) & ~63
    h_pad = (h + 15) & ~15
    ch_pad = ((h // 2) + 15) & ~15
    y_sz = stride * h_pad
    uv_sz = stride * ch_pad
    bs_cap = max(256 * 1024, w * h * 2)
    hist_sz = max(65536, ((w + 31) // 32) * 512)

    stream = bytearray(encode_hevc_vps() + encode_hevc_sps(w, h) + encode_hevc_pps(qp=qp))

    ref_y = [dev.from_numpy(np.zeros(y_sz, dtype=np.uint8)) for _ in range(2)]
    ref_c = [dev.from_numpy(np.zeros(uv_sz, dtype=np.uint8)) for _ in range(2)]
    d_hist = dev.from_numpy(np.zeros(hist_sz, dtype=np.uint8))
    d_bs = dev.alloc(bs_cap)
    d_st = dev.from_numpy(np.zeros(4096, dtype=np.uint8))
    results: list[EncodedFrameResult] = []
    try:
        for fi, (y, u, v) in enumerate(frames_yuv):
            is_idr = (fi % max(1, gop)) == 0
            pic_type = 3 if is_idr else 0
            poc_lsb = 0 if is_idr else ((fi % max(1, gop)) & 0xFF)
            cur_slot = fi & 1
            prev_slot = cur_slot ^ 1

            y_t, uv_t, _, _ = swizzle_nv12_tile16x16_cpu(y, u, v)
            pic_b = build_nvenc_hevc_pic_setup(
                w, h, stride, pic_type, poc_lsb, qp=qp,
                bs_buf_size=bs_cap, hist_buf_size=hist_sz, magic=magic,
            )
            d_pic = dev.from_numpy(np.frombuffer(pic_b, dtype=np.uint8))
            d_in_y = dev.from_numpy(y_t)
            d_in_uv = dev.from_numpy(uv_t)
            try:
                ctrl = 3 | (1 << 4) | (1 << 11) | (1 << 14)
                job = NVGPUNvencJob(
                    app_id=3,  # NVC9B7_SET_APPLICATION_ID_ID_NVENC_H265
                    control_params=ctrl,
                    frame_idx=fi,
                    pic_setup_va=d_pic.gpu_va,
                    status_va=d_st.gpu_va,
                    bitstream_va=d_bs.gpu_va,
                    history_va=d_hist.gpu_va,
                    in_luma_va=d_in_y.gpu_va,
                    in_chroma_u_va=d_in_uv.gpu_va,
                    in_chroma_v_va=0,
                    recon_luma_va=ref_y[cur_slot].gpu_va,
                    recon_chroma_va=ref_c[cur_slot].gpu_va,
                )
                extras = [
                    (0x400, ref_y[prev_slot].gpu_va, 0),
                    (0x440, ref_c[prev_slot].gpu_va, 0),
                    (0x4C8, 1, 1),
                    (0x4CC, 0, 1),
                    (0x4D0, d_bs.gpu_va, 0),
                ]
                job.num_extra = len(extras)
                for ei, (m, va, is_raw) in enumerate(extras):
                    job.extra_method[ei] = m
                    job.extra_val[ei] = va
                    job.extra_is_raw[ei] = is_raw

                gpu_us = _submit_nvenc(dev, job, len(pic_b))
                st = d_st.to_numpy(np.uint32, (32,))
                nbytes, cycles = _check_nvenc_status("HEVC", fi, st, bs_cap, job.pic_setup_va, len(pic_b))
                nal_data = d_bs.to_numpy(np.uint8, (nbytes,)).tobytes()
                stream += nal_data
                results.append(EncodedFrameResult(
                    data=nal_data, frame_type="IDR" if is_idr else "P", gpu_us=gpu_us,
                    extra=dict(bytes=nbytes, cycles=cycles, qp=qp, poc=poc_lsb),
                ))
            finally:
                for b in (d_pic, d_in_y, d_in_uv):
                    b.free()
    finally:
        for b in ref_y + ref_c + [d_hist, d_bs, d_st]:
            b.free()
    return EncodedSequenceResult(bitstream=bytes(stream), frames=results, codec="hevc", width=w, height=h)


def nvenc_encode_av1_sequence(
    dev: Device,
    frames_yuv: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
    qindex: int = 100,
    gop: int = 30,
    fps: int = 30,
    magic: int = 0xCFB70006,
) -> EncodedSequenceResult:
    """Encode a sequence of 4:2:0 YUV frames to AV1 IVF (`AV01`) on 9th-Gen NVENC0 (`0xCFB7`, `app_id=7`)."""
    h, w = _validate_nvenc_frames(frames_yuv)
    stride = (w + 63) & ~63
    h_pad = (h + 15) & ~15
    ch_pad = ((h // 2) + 15) & ~15
    y_sz = stride * h_pad
    uv_sz = stride * ch_pad
    bs_cap = max(256 * 1024, w * h * 2)
    hist_sz = max(65536, 8 * 8192 + ((w + 63) // 64) * 1024)

    ivf_stream = bytearray(encode_av1_ivf_header(w, h, len(frames_yuv), fps=fps))
    seq_obu = encode_av1_seq_hdr_obu(w, h, use_128x128_sb=0, enable_cdef=1, enable_restoration=0)
    td_obu = encode_av1_temporal_delimiter_obu()

    ref_y = [dev.from_numpy(np.zeros(y_sz, dtype=np.uint8)) for _ in range(2)]
    ref_c = [dev.from_numpy(np.zeros(uv_sz, dtype=np.uint8)) for _ in range(2)]
    prob = [dev.from_numpy(np.zeros(65536, dtype=np.uint8)) for _ in range(2)]
    d_above_ctx = dev.from_numpy(np.zeros(65536, dtype=np.uint8))
    d_above_mv = dev.from_numpy(np.zeros(65536, dtype=np.uint8))
    d_dblk_top = dev.from_numpy(np.zeros(65536, dtype=np.uint8))
    d_dblk_left = dev.from_numpy(np.zeros(65536, dtype=np.uint8))
    d_cdef_left = dev.from_numpy(np.zeros(65536, dtype=np.uint8))
    d_lr_left = dev.from_numpy(np.zeros(65536, dtype=np.uint8))
    d_hist = dev.from_numpy(np.zeros(hist_sz, dtype=np.uint8))
    d_bs = dev.alloc(bs_cap)
    d_st = dev.from_numpy(np.zeros(8192, dtype=np.uint8))
    results: list[EncodedFrameResult] = []
    try:
        for fi, (y, u, v) in enumerate(frames_yuv):
            is_key = (fi % max(1, gop)) == 0
            ftype = _AV1_KEY_FRAME if is_key else _AV1_INTER_FRAME
            cur_slot = fi & 1
            prev_slot = cur_slot ^ 1

            y_t, uv_t, _, _ = swizzle_nv12_tile16x16_cpu(y, u, v)
            pic_b = build_nvenc_av1_pic_setup(
                w, h, stride, ftype, qindex=qindex,
                bs_buf_size=bs_cap, hist_buf_size=hist_sz, magic=magic,
            )
            d_pic = dev.from_numpy(np.frombuffer(pic_b, dtype=np.uint8))
            d_in_y = dev.from_numpy(y_t)
            d_in_uv = dev.from_numpy(uv_t)
            try:
                ctrl = 7 | (1 << 4) | (1 << 11) | (1 << 14)
                job = NVGPUNvencJob(
                    app_id=7,  # NVC9B7_SET_APPLICATION_ID_ID_NVENC_AV1
                    control_params=ctrl,
                    frame_idx=fi,
                    pic_setup_va=d_pic.gpu_va,
                    status_va=d_st.gpu_va,
                    bitstream_va=d_bs.gpu_va,
                    history_va=d_hist.gpu_va,
                    in_luma_va=d_in_y.gpu_va,
                    in_chroma_u_va=d_in_uv.gpu_va,
                    in_chroma_v_va=0,
                    recon_luma_va=ref_y[cur_slot].gpu_va,
                    recon_chroma_va=ref_c[cur_slot].gpu_va,
                )
                extras = [
                    (0x400, ref_y[prev_slot].gpu_va, 0),  # SET_IN_REF_PIC0_LUMA
                    (0x440, ref_c[prev_slot].gpu_va, 0),  # SET_IN_REF_PIC0_CHROMA
                    (0x480, prob[prev_slot].gpu_va, 0),   # SET_IN_AV1_PROBABILITY_DATA
                    (0x484, prob[cur_slot].gpu_va, 0),    # SET_OUT_AV1_PROBABILITY_DATA
                    (0x488, d_above_ctx.gpu_va, 0),       # SET_IOENTROPY_ABOVE_CTX_DATA
                    (0x48C, d_above_mv.gpu_va, 0),        # SET_IOENTROPY_ABOVE_MV_DATA
                    (0x490, d_dblk_top.gpu_va, 0),        # SET_IODEBLOCK_TOPROW
                    (0x494, d_dblk_left.gpu_va, 0),       # SET_IODEBLOCK_LEFTCOLUMN
                    (0x498, d_cdef_left.gpu_va, 0),       # SET_IOCDEF_LEFTCOLUMN
                    (0x49C, d_lr_left.gpu_va, 0),         # SET_IOLR_LEFTCOLUMN
                    (0x4C8, 1, 1),                        # SET_TOTAL_CORE_NUM = 1 (raw)
                    (0x4CC, 0, 1),                        # SET_PER_CORE_SET_CORE_INDEX(0) = 0 (raw)
                    (0x4D0, d_bs.gpu_va, 0),              # SET_PER_CORE_SET_OUT_BITSTREAM(0)
                ]
                job.num_extra = len(extras)
                for ei, (m, val, is_raw) in enumerate(extras):
                    job.extra_method[ei] = m
                    job.extra_val[ei] = val
                    job.extra_is_raw[ei] = is_raw

                gpu_us = _submit_nvenc(dev, job, len(pic_b))
                st = d_st.to_numpy(np.uint32, (32,))
                nbytes, cycles = _check_nvenc_status("AV1", fi, st, bs_cap, job.pic_setup_va, len(pic_b))
                tile_bytes = d_bs.to_numpy(np.uint8, (nbytes,)).tobytes()
                # Read HW-selected start QP, loop filter level, and CDEF damping from nvenc_av1_pic_stat_s
                w4 = int(st[4])
                av1_start_qp = (w4 >> 16) & 0xFF
                lf_lvl = (w4 >> 24) & 0xFF
                cdef_damp_m3 = (int(st[5]) >> 14) & 0x3
                frame_obu = encode_av1_frame_hdr_obu(
                    w, h, ftype, av1_start_qp if av1_start_qp else qindex, fi & 0xFF,
                    0xFF if is_key else (1 << cur_slot),
                    ref_idx=prev_slot, filter_level=lf_lvl, cdef_damping_m3=cdef_damp_m3,
                    tile_payload=tile_bytes,
                )
                tu = td_obu + (seq_obu if is_key else b"") + frame_obu
                ivf_stream += wrap_ivf_frame(fi, tu)
                results.append(EncodedFrameResult(
                    data=tu, frame_type="KEY" if is_key else "INTER", gpu_us=gpu_us,
                    extra=dict(tile_bytes=nbytes, tu_bytes=len(tu), cycles=cycles, qindex=av1_start_qp or qindex),
                ))
            finally:
                for b in (d_pic, d_in_y, d_in_uv):
                    b.free()
    finally:
        for b in (
            ref_y + ref_c + prob
            + [d_above_ctx, d_above_mv, d_dblk_top, d_dblk_left, d_cdef_left, d_lr_left, d_hist, d_bs, d_st]
        ):
            b.free()
    return EncodedSequenceResult(bitstream=bytes(ivf_stream), frames=results, codec="av1", width=w, height=h)
