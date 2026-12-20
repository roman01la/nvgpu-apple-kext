#!/usr/bin/env python3
"""
Extract exact GB202/GB205 Blackwell GSP firmware blobs:
  1. From NVIDIA open-gpu-kernel-modules generated bindata C files:
     - fmc_image.bin, fmc_hash.bin, fmc_sig.bin, fmc_pkey.bin (GspRmFmcGfwProdSigned_GB202)
     - boot_image.bin, boot_desc.bin (GspRmBoot_GB202 PROD)
  2. From NVIDIA-Linux-aarch64-620.85.02.run (if present):
     - gsp_ga10x.bin, ucodes_ga10x.bin
"""

from __future__ import annotations

import os
import re
import struct
import subprocess
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "ref" / "open-gpu-kernel-modules"
FW = ROOT / "firmware"


def extract_c_bindata_arrays(c_path: Path) -> dict[str, tuple[int, bytes]]:
    text = c_path.read_text()
    # Match comment header with FUNCTION + DATA SIZE followed by NvU64/NvU8 array
    results: dict[str, tuple[int, bytes]] = {}
    blocks = text.split("// FUNCTION: ")
    for blk in blocks[1:]:
        m_label = re.search(r'\("([^"]+)"\)', blk)
        m_size = re.search(r"// DATA SIZE \(bytes\):\s*(\d+)", blk)
        m_comp = re.search(r"// COMPRESSION:\s*(YES|NO)", blk)
        m_csize = re.search(r"// COMPRESSED SIZE \(bytes\):\s*(\d+)", blk)
        m_arr = re.search(r"static BINDATA_CONST.*?=\s*\{(.*?)\};", blk, re.S)
        if not (m_label and m_size and m_arr):
            continue
        label = m_label.group(1)
        data_size = int(m_size.group(1))
        compressed = bool(m_comp and m_comp.group(1) == "YES")
        comp_size = int(m_csize.group(1)) if m_csize else data_size
        decl_head = blk[m_arr.start() - 120 : m_arr.start() + 80]
        vals = re.findall(r"0x([0-9a-fA-F]+)(?:ULL|UL|U)?", m_arr.group(1))
        if "NvU64" in decl_head:
            raw = b"".join(struct.pack("<Q", int(v, 16)) for v in vals)
        elif "NvU32" in decl_head:
            raw = b"".join(struct.pack("<I", int(v, 16)) for v in vals)
        else:
            raw = bytes(int(v, 16) for v in vals)
        if compressed:
            raw = zlib.decompress(raw[:comp_size], -15)
        else:
            raw = raw[:data_size]
        assert len(raw) == data_size, f"{label}: expected {data_size}, got {len(raw)}"
        results[label] = (data_size, raw)
    return results


def extract_bindata() -> None:
    FW.mkdir(parents=True, exist_ok=True)

    fmc_c = REF / "src/nvidia/generated/g_bindata_kgspGetBinArchiveGspRmFmcGfwProdSigned_GB202.c"
    fmc = extract_c_bindata_arrays(fmc_c)
    mapping_fmc = {
        "BINDATA_LABEL_UCODE_IMAGE": "gb202_fmc_image.bin",
        "BINDATA_LABEL_UCODE_HASH": "gb202_fmc_hash.bin",
        "BINDATA_LABEL_UCODE_SIG": "gb202_fmc_sig.bin",
        "BINDATA_LABEL_UCODE_PKEY": "gb202_fmc_pkey.bin",
    }
    for label, fname in mapping_fmc.items():
        sz, data = fmc[label]
        (FW / fname).write_bytes(data)
        print(f"  wrote {fname:24s} ({sz} bytes)")

    boot_c = REF / "src/nvidia/generated/g_bindata_kgspGetBinArchiveGspRmBoot_GB202.c"
    boot = extract_c_bindata_arrays(boot_c)
    mapping_boot = {
        "BINDATA_LABEL_UCODE_IMAGE_PROD": "gb202_boot_image.bin",
        "BINDATA_LABEL_UCODE_DESC_PROD": "gb202_boot_desc.bin",
    }
    for label, fname in mapping_boot.items():
        sz, data = boot[label]
        (FW / fname).write_bytes(data)
        print(f"  wrote {fname:24s} ({sz} bytes)")

    # Print parsed RM_RISCV_UCODE_DESC fields
    desc = (FW / "gb202_boot_desc.bin").read_bytes()
    fields = struct.unpack("<24I", desc[:96])
    print(
        f"  RM_RISCV_UCODE_DESC: ver={fields[0]} appVer=0x{fields[7]:x} "
        f"manifestOff=0x{fields[8]:x} (sz=0x{fields[9]:x}) "
        f"monDataOff=0x{fields[10]:x} (sz=0x{fields[11]:x}) "
        f"monCodeOff=0x{fields[12]:x} (sz=0x{fields[13]:x})"
    )


def extract_driver_run() -> None:
    run_file = FW / "driver.run"
    if not run_file.exists():
        print("  driver.run not found; skipping gsp_ga10x.bin extraction")
        return
    data = run_file.read_bytes()
    # Find shell script end (`skip=` line count) or zstd/xz magic
    hdr = data[:65536].decode("latin1", errors="ignore")
    skip_lines = None
    compress = None
    for line in hdr.splitlines():
        if line.startswith("skip="):
            skip_lines = int(line.split("=", 1)[1].strip().strip('"'))
        elif line.startswith("COMPRESS="):
            compress = line.split("=", 1)[1].strip().strip('"')
    print(f"  driver.run header: skip_lines={skip_lines}, compress={compress}")

    offset = 0
    if skip_lines is not None:
        pos = 0
        for _ in range(skip_lines):
            pos = data.index(b"\n", pos) + 1
        offset = pos
    else:
        for magic in (b"\x28\xb5\x2f\xfd", b"\xfd\x37\x7a\x58\x5a\x00", b"\x1f\x8b\x08"):
            idx = data.find(magic, 1024)
            if idx > 0:
                offset = idx
                break

    magic = data[offset : offset + 6]
    print(f"  archive starts at offset {offset}, magic={magic.hex()}")
    tmp_arch = FW / "driver_payload.tar"
    if magic[:4] == b"\x28\xb5\x2f\xfd":
        decomp = ["zstd", "-d", "-c"]
    elif magic[:6] == b"\xfd\x37\x7a\x58\x5a\x00":
        decomp = ["xz", "-d", "-c"]
    else:
        decomp = ["gzip", "-d", "-c"]

    # Stream directly into tar to extract only firmware/*
    p1 = subprocess.Popen(decomp, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    p2 = subprocess.Popen(
        ["tar", "-xf", "-", "-C", str(FW), "--strip-components=1", "firmware/gsp_ga10x.bin", "firmware/ucodes_ga10x.bin"],
        stdin=p1.stdout,
        stderr=subprocess.PIPE,
    )
    assert p1.stdin is not None and p1.stdout is not None
    p1.stdout.close()
    try:
        p1.stdin.write(data[offset:])
        p1.stdin.close()
    except BrokenPipeError:
        pass
    _, err = p2.communicate()
    p1.wait()
    if p2.returncode != 0:
        print("  tar stderr:", err.decode(errors="ignore"))
        # Fallback: list firmware entries
        p1 = subprocess.Popen(decomp, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        p2 = subprocess.Popen(["tar", "-tf", "-"], stdin=p1.stdout, stdout=subprocess.PIPE)
        assert p1.stdin is not None and p1.stdout is not None
        p1.stdout.close()
        try:
            p1.stdin.write(data[offset:])
            p1.stdin.close()
        except BrokenPipeError:
            pass
        out, _ = p2.communicate()
        p1.wait()
        for line in out.decode(errors="ignore").splitlines():
            if "firmware" in line or "gsp" in line or "ucode" in line:
                print("   entry:", line)
    else:
        for fn in ("gsp_ga10x.bin", "ucodes_ga10x.bin"):
            p = FW / fn
            if p.exists():
                print(f"  extracted {fn:24s} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    extract_bindata()
    extract_driver_run()
