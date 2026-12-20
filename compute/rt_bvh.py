"""
compute/rt_bvh.py

Standalone Blackwell (sm_120 / RTX 5070) 4th-Gen RT Core Hardware BVH Builder.

Constructs native 12-wide quantized Blackwell hardware BLAS (Bottom-Level
Acceleration Structure) and TLAS (Top-Level Acceleration Structure) binaries
directly in Python + NumPy, compatible with sm_120 TTU (Tree Traversal Unit)
compute ray queries (TTUOPEN / TTUMACROFUSE / TTUST / TTUGO / TTULD).

Binary format details (reverse-engineered & live-verified on RTX 5070 GB205):
  - BLAS header: 0x000..0x37F (root AABB at 0x180, self VA at 0x0D0, root node at 0x380)
  - 128-byte 12-wide quantized internal BVH nodes (header type 0x60 for BLAS, 0xA0 for TLAS):
      +0x00 (u32): (exp_z << 24) | (exp_y << 16) | (exp_x << 8) | hdr_type
                   quantized coord = origin + q_u8 * 2^(exp - 135)
      +0x04..+0x0F (3xf32): origin (node AABB min)
      +0x10 (i32): signed byte offset from this node to its first leaf block
      +0x14 (u32): (child_slot_in_parent << 28)  (0xF0000000 for BLAS root)
      +0x18 (i32): signed 128-byte node offset to parent node (0 for root)
      +0x1C (i32): signed 128-byte node offset to first internal child node
                   (BFS node layout keeps all internal children contiguous)
      +0x20..+0x7F (12 x 8B): [qx0, qx1, qy0, qy1, qz0, qz1, 0xFF, child_type]
                   child_type: 0x00 = internal child node,
                               0x01 = 1 triangle leaf block (128 B),
                               0x41 = TLAS instance leaf (64 B)
  - 128-byte uncompressed full-precision IEEE-754 float32 triangle leaf block:
      +0x00..+0x23 (9xf32): v0.xyz, v1.xyz, v2.xyz
      +0x78 (u32): tri_ref = (exp << 29) | (geom_id << prim_bits) | prim_id
                   where prim_bits = 28 - 4 * exp  (exp in 0..4)
      +0x7C (u32): 0x20007FFF (uncompressed float32 triangle block header)
  - TLAS root pointer passed to TTU slot 0x20 MUST set bit 60 (| (1 << 60)).
"""

from __future__ import annotations

import math
import struct
from dataclasses import dataclass
from typing import Sequence

import numpy as np


TTU_TLAS_ROOT_BIT = 1 << 60
BLAS_ROOT_OFFSET = 0x380


def choose_prim_bits(num_prims: int, max_geom_id: int = 0) -> int:
    """Pick a valid Blackwell tri_ref prim_bits in {12, 16, 20, 24, 28}."""
    if num_prims < 1 or max_geom_id < 0:
        raise ValueError("expected a positive count and a non-negative geometry ID")
    for prim_bits in (12, 16, 20, 24, 28):
        if num_prims <= (1 << prim_bits):
            geom_bits = 28 - prim_bits
            if max_geom_id < (1 << geom_bits):
                return prim_bits
    raise ValueError(f"Unsupported prim/geom counts: num_prims={num_prims}, max_geom_id={max_geom_id}")


def encode_tri_ref(prim_id: int, geom_id: int = 0, prim_bits: int = 12) -> int:
    """Encode (prim_id, geom_id) into a Blackwell 32-bit triangle reference word."""
    if prim_bits not in (12, 16, 20, 24, 28):
        raise ValueError(f"prim_bits must be one of 12, 16, 20, 24, 28 (got {prim_bits})")
    exp = (28 - prim_bits) // 4
    if not 0 <= prim_id < (1 << prim_bits) or not 0 <= geom_id < (1 << (28 - prim_bits)):
        raise ValueError(f"triangle reference out of range: {prim_id=}, {geom_id=}, {prim_bits=}")
    return (exp << 29) | (int(geom_id) << prim_bits) | int(prim_id)


def decode_tri_ref(tri_ref: int) -> tuple[int, int]:
    """Decode a Blackwell 32-bit triangle reference word into (prim_id, geom_id)."""
    exp = (tri_ref >> 29) & 0x7
    prim_bits = 28 - 4 * exp
    prim_mask = (1 << prim_bits) - 1
    geom_bits = max(0, 28 - prim_bits)
    geom_mask = (1 << geom_bits) - 1 if geom_bits > 0 else 0
    prim_id = tri_ref & prim_mask
    geom_id = (tri_ref >> prim_bits) & geom_mask if geom_bits > 0 else 0
    return prim_id, geom_id


def make_tri_block_f32(
    v0: Sequence[float],
    v1: Sequence[float],
    v2: Sequence[float],
    prim_id: int,
    geom_id: int = 0,
    prim_bits: int = 12,
) -> bytes:
    """Pack one uncompressed IEEE-754 float32 triangle into a 128-byte Blackwell leaf block."""
    blk = bytearray(128)
    struct.pack_into(
        "<9f",
        blk,
        0x00,
        float(v0[0]), float(v0[1]), float(v0[2]),
        float(v1[0]), float(v1[1]), float(v1[2]),
        float(v2[0]), float(v2[1]), float(v2[2]),
    )
    struct.pack_into("<II", blk, 0x78, encode_tri_ref(prim_id, geom_id, prim_bits), 0x20007FFF)
    return bytes(blk)


def _quantize_axis(origin: float, span: float, lo: float, hi: float) -> tuple[int, int, int]:
    """Compute (exponent_byte, q_min_u8, q_max_u8) for one axis of a 12-wide node."""
    if span <= 1e-7:
        e = 127
    else:
        e = int(math.ceil(math.log2(span / 255.0))) + 135
        e = max(1, min(254, e))
    step = math.ldexp(1.0, e - 135)
    q0 = max(0, min(255, int(math.floor((lo - origin) / step))))
    q1 = max(0, min(255, int(math.ceil((hi - origin) / step))))
    if q1 < q0:
        q1 = q0
    return e, q0, q1


def _quantize_node_exps(bmin: np.ndarray, bmax: np.ndarray) -> tuple[list[int], list[float]]:
    exps = []
    steps = []
    for ax in range(3):
        span = float(bmax[ax] - bmin[ax])
        if span <= 1e-7:
            e = 127
        else:
            e = int(math.ceil(math.log2(span / 255.0))) + 135
            e = max(1, min(254, e))
        exps.append(e)
        steps.append(math.ldexp(1.0, e - 135))
    return exps, steps


def _write_aabb_record(buf: bytearray, off: int, tag: int, bmin: np.ndarray, bmax: np.ndarray) -> None:
    """Write a 32-byte Blackwell BVH AABB record (tag=5 for BLAS, tag=1 for TLAS)."""
    struct.pack_into("<II", buf, off, tag, 0)
    for ax in range(3):
        span = max(float(bmax[ax] - bmin[ax]), 1e-6)
        struct.pack_into("<ff", buf, off + 8 + ax * 8, 8.0 / span, float(bmin[ax]))


@dataclass
class BlackwellBLAS:
    """Built Blackwell 12-wide hardware BLAS ready for GPU relocation and upload."""
    data: bytes
    bmin: np.ndarray
    bmax: np.ndarray
    root_offset: int
    num_nodes: int
    num_tris: int
    prim_bits: int
    depth: int
    is_aabb: bool = False
    aabb_leaf_relocs: tuple[tuple[int, int], ...] = ()

    def relocate(self, blas_va: int) -> bytes:
        """Return BLAS bytes relocated for GPU virtual address `blas_va`."""
        buf = bytearray(self.data)
        struct.pack_into("<Q", buf, 0x0D0, int(blas_va))
        for node_off, meta_off in self.aabb_leaf_relocs:
            addr = int(blas_va) + meta_off
            struct.pack_into("<I", buf, node_off + 0x10, (addr >> 3) & 0xFFFFFFFF)
            old_w = struct.unpack_from("<I", buf, node_off + 0x14)[0]
            struct.pack_into("<I", buf, node_off + 0x14, (old_w & ~0x1FFFF) | ((addr >> 35) & 0x1FFFF))
        return bytes(buf)

    def root_va(self, blas_va: int) -> int:
        return int(blas_va) + self.root_offset


@dataclass
class TLASInstance:
    """One BLAS instance inside a Blackwell TLAS."""
    blas: BlackwellBLAS
    blas_va: int
    instance_id: int = 0
    transform_3x4: np.ndarray | None = None  # Object-to-World (3x4 float32), None = identity


@dataclass
class BlackwellTLAS:
    """Built Blackwell hardware TLAS ready for upload to GPU VRAM."""
    data: bytes
    root_offset: int
    bmin: np.ndarray
    bmax: np.ndarray
    num_instances: int

    def root_va(self, tlas_va: int) -> int:
        return int(tlas_va) + self.root_offset

    def ttu_root_ptr(self, tlas_va: int) -> int:
        """64-bit pointer for TTU slot 0x20 (includes mandatory bit 60 TLAS tag)."""
        return self.root_va(tlas_va) | TTU_TLAS_ROOT_BIT


def build_blackwell_blas(
    triangles: np.ndarray,
    geom_ids: np.ndarray | None = None,
    prim_bits: int | None = None,
) -> BlackwellBLAS:
    """Build an arbitrary-depth 12-wide quantized Blackwell hardware BLAS from triangles.

    Args:
        triangles: float32 array of shape (N, 3, 3) containing N triangles (v0, v1, v2).
        geom_ids: optional uint32 array of shape (N,) giving per-triangle geometry ID.
        prim_bits: optional bit width for prim_id in {12, 16, 20, 24, 28}. Auto-selected if None.

    Returns:
        BlackwellBLAS containing the complete binary (call `.relocate(blas_va)` before upload).
    """
    tris = np.ascontiguousarray(triangles, dtype=np.float32)
    if tris.ndim != 3 or tris.shape[1:] != (3, 3) or tris.shape[0] == 0:
        raise ValueError(f"triangles must have shape (N>=1, 3, 3), got {tris.shape}")

    n_tris = int(tris.shape[0])
    if geom_ids is None:
        gids = np.zeros(n_tris, dtype=np.uint32)
    else:
        raw = np.asarray(geom_ids)
        if raw.dtype.kind not in "iu" or np.any(raw < 0) or np.any(raw > 0xffff):
            raise ValueError("geometry IDs must be non-negative integers fitting in 16 bits")
        gids = np.ascontiguousarray(raw, dtype=np.uint32).reshape(-1)
        if gids.shape[0] != n_tris:
            raise ValueError(f"geom_ids length {gids.shape[0]} != num_tris {n_tris}")

    max_gid = int(gids.max()) if n_tris > 0 else 0
    if prim_bits is None:
        prim_bits = choose_prim_bits(n_tris, max_gid)

    tri_bmin = tris.min(axis=1)  # (N, 3)
    tri_bmax = tris.max(axis=1)  # (N, 3)
    tri_cent = 0.5 * (tri_bmin + tri_bmax)

    # Top-down recursive partition into a 12-way tree (longest-centroid-axis median splits).
    def build_tree(idxs: np.ndarray, depth: int = 1) -> dict:
        bmin = tri_bmin[idxs].min(axis=0)
        bmax = tri_bmax[idxs].max(axis=0)
        if len(idxs) <= 12:
            return {
                "is_leaf": True,
                "bmin": bmin,
                "bmax": bmax,
                "tris": idxs,
                "children": [],
                "depth": depth,
            }

        # Iteratively bisect the largest bucket until we have up to 12 balanced groups.
        buckets = [idxs]
        while len(buckets) < 12:
            best_i = -1
            best_len = 1
            for bi, b in enumerate(buckets):
                if len(b) > best_len:
                    best_len = len(b)
                    best_i = bi
            if best_i < 0:
                break
            b = buckets.pop(best_i)
            c = tri_cent[b]
            ext = c.max(axis=0) - c.min(axis=0)
            ax = int(np.argmax(ext))
            order = np.argsort(c[:, ax], kind="mergesort")
            mid = len(b) // 2
            buckets.append(b[order[:mid]])
            buckets.append(b[order[mid:]])

        children = [build_tree(b, depth + 1) for b in buckets]
        max_depth = max(ch["depth"] for ch in children)
        return {
            "is_leaf": False,
            "bmin": bmin,
            "bmax": bmax,
            "tris": None,
            "children": children,
            "depth": max_depth,
        }

    root = build_tree(np.arange(n_tris, dtype=np.int32), depth=1)

    # Flatten nodes in BFS order so every internal node's children are contiguous!
    # For nodes that contain a mix of single-triangle leaves and multi-triangle subtrees,
    # promote single-tri children to direct leaf slots (type 0x01) or keep them as leaf nodes
    # so all internal children remain strictly contiguous.
    bfs_nodes: list[dict] = []
    parent_idx: list[int] = []
    slot_in_parent: list[int] = []
    first_child_idx: list[int] = []
    leaf_blocks: list[bytes] = []
    node_leaf_start: list[int] = []  # index in leaf_blocks, or -1 if no direct leaves

    # Normalize: if an internal node has children, ensure every child is an internal BVH node
    # (even if it has <=12 tris, it becomes a 12-wide leaf-holder node). This guarantees every
    # node is either purely internal-child or purely triangle-leaf, keeping indexing dead-simple
    # and matching Blackwell hardware traversal invariants 100%.
    queue = [(root, 0, 0xF)]
    bfs_nodes.append(root)
    parent_idx.append(0)
    slot_in_parent.append(0xF)
    first_child_idx.append(-1)
    node_leaf_start.append(-1)

    q_head = 0
    while q_head < len(bfs_nodes):
        node = bfs_nodes[q_head]
        if node["is_leaf"]:
            node_leaf_start[q_head] = len(leaf_blocks)
            for ti in node["tris"]:
                t_int = int(ti)
                leaf_blocks.append(
                    make_tri_block_f32(
                        tris[t_int, 0],
                        tris[t_int, 1],
                        tris[t_int, 2],
                        prim_id=t_int,
                        geom_id=int(gids[t_int]),
                        prim_bits=prim_bits,
                    )
                )
        else:
            first_child_idx[q_head] = len(bfs_nodes)
            for ci, ch in enumerate(node["children"]):
                bfs_nodes.append(ch)
                parent_idx.append(q_head)
                slot_in_parent.append(ci)
                first_child_idx.append(-1)
                node_leaf_start.append(-1)
        q_head += 1

    num_nodes = len(bfs_nodes)
    num_blocks = len(leaf_blocks)
    node_base = BLAS_ROOT_OFFSET
    leaf_base = node_base + num_nodes * 128
    tot_size = leaf_base + num_blocks * 128

    buf = bytearray(tot_size)
    # Header fields (matched against live RTX 5070 Blackwell BLAS)
    struct.pack_into("<I", buf, 0x000, 0x00080003)
    struct.pack_into("<I", buf, 0x004, 0x00000000)
    struct.pack_into("<I", buf, 0x008, tot_size)
    struct.pack_into("<I", buf, 0x010, leaf_base)
    struct.pack_into("<I", buf, 0x020, node_base)
    struct.pack_into("<I", buf, 0x048, 0x00000180)
    struct.pack_into("<I", buf, 0x058, num_nodes)
    struct.pack_into("<I", buf, 0x068, num_blocks)
    struct.pack_into("<I", buf, 0x074, n_tris)
    struct.pack_into("<I", buf, 0x078, max_gid + 1)
    struct.pack_into("<I", buf, 0x07C, max_gid + 1)
    _write_aabb_record(buf, 0x180, tag=5, bmin=root["bmin"], bmax=root["bmax"])

    # Serialize each 128-byte 12-wide quantized BVH node
    for ni, node in enumerate(bfs_nodes):
        off = node_base + ni * 128
        nbmin = node["bmin"]
        nbmax = node["bmax"]
        exps, steps = _quantize_node_exps(nbmin, nbmax)

        hdr = 0x60 | (exps[0] << 8) | (exps[1] << 16) | (exps[2] << 24)
        struct.pack_into("<I3f", buf, off + 0x00, hdr, float(nbmin[0]), float(nbmin[1]), float(nbmin[2]))

        if node["is_leaf"]:
            leaf_byte_off = (leaf_base + node_leaf_start[ni] * 128) - off
            first_ch_rel = 1
        else:
            leaf_byte_off = 0
            first_ch_rel = first_child_idx[ni] - ni

        parent_rel = 0 if ni == 0 else (parent_idx[ni] - ni)
        slot_word = (slot_in_parent[ni] & 0xF) << 28

        struct.pack_into("<iIii", buf, off + 0x10, leaf_byte_off, slot_word, parent_rel, first_ch_rel)

        # Populate child AABB slots (+0x20 .. +0x7F)
        if node["is_leaf"]:
            for ci, ti in enumerate(node["tris"]):
                t_int = int(ti)
                cbmin = tri_bmin[t_int]
                cbmax = tri_bmax[t_int]
                q = []
                for ax in range(3):
                    q0 = max(0, min(255, int(math.floor((float(cbmin[ax]) - float(nbmin[ax])) / steps[ax]))))
                    q1 = max(0, min(255, int(math.ceil((float(cbmax[ax]) - float(nbmin[ax])) / steps[ax]))))
                    q.extend((q0, max(q0, q1)))
                struct.pack_into("<8B", buf, off + 0x20 + ci * 8, *q, 0xFF, 0x01)
        else:
            for ci, ch in enumerate(node["children"]):
                cbmin = ch["bmin"]
                cbmax = ch["bmax"]
                q = []
                for ax in range(3):
                    q0 = max(0, min(255, int(math.floor((float(cbmin[ax]) - float(nbmin[ax])) / steps[ax]))))
                    q1 = max(0, min(255, int(math.ceil((float(cbmax[ax]) - float(nbmin[ax])) / steps[ax]))))
                    q.extend((q0, max(q0, q1)))
                struct.pack_into("<8B", buf, off + 0x20 + ci * 8, *q, 0xFF, 0x00)

    # Copy triangle leaf blocks
    for bi, blk in enumerate(leaf_blocks):
        dst = leaf_base + bi * 128
        buf[dst : dst + 128] = blk

    return BlackwellBLAS(
        data=bytes(buf),
        bmin=root["bmin"].astype(np.float32),
        bmax=root["bmax"].astype(np.float32),
        root_offset=node_base,
        num_nodes=num_nodes,
        num_tris=n_tris,
        prim_bits=prim_bits,
        depth=int(root["depth"]),
    )


def build_blackwell_aabb_blas(
    aabbs: np.ndarray,
    geom_ids: np.ndarray | None = None,
    opaque: bool = False,
) -> BlackwellBLAS:
    """Build an arbitrary-depth 12-wide quantized Blackwell hardware AABB BLAS.

    Args:
        aabbs: float32 array of shape (N, 2, 3) containing N procedural boxes [min_xyz, max_xyz].
        geom_ids: optional uint32 array of shape (N,) giving per-AABB geometry ID.
        opaque: whether AABB metadata encodes the opaque flag bit (bit 24 of metadata_hi).

    Returns:
        BlackwellBLAS (call `.relocate(blas_va)` before upload; sets self VA + per-node metadata VA).
    """
    boxes = np.ascontiguousarray(aabbs, dtype=np.float32)
    if boxes.ndim != 3 or boxes.shape[1:] != (2, 3) or boxes.shape[0] == 0:
        raise ValueError(f"aabbs must have shape (N>=1, 2, 3), got {boxes.shape}")

    n_aabb = int(boxes.shape[0])
    if geom_ids is None:
        gids = np.zeros(n_aabb, dtype=np.uint32)
    else:
        gids = np.ascontiguousarray(geom_ids, dtype=np.uint32).reshape(-1)
        if gids.shape[0] != n_aabb:
            raise ValueError(f"geom_ids length {gids.shape[0]} != num_aabbs {n_aabb}")

    bmins = boxes[:, 0, :]
    bmaxs = boxes[:, 1, :]
    cents = 0.5 * (bmins + bmaxs)

    def build_tree(idxs: np.ndarray, depth: int = 1) -> dict:
        bmin = bmins[idxs].min(axis=0)
        bmax = bmaxs[idxs].max(axis=0)
        if len(idxs) <= 12:
            return {
                "is_leaf": True,
                "bmin": bmin,
                "bmax": bmax,
                "aabbs": idxs,
                "children": [],
                "depth": depth,
            }
        buckets = [idxs]
        while len(buckets) < 12:
            best_i = -1
            best_len = 1
            for bi, b in enumerate(buckets):
                if len(b) > best_len:
                    best_len = len(b)
                    best_i = bi
            if best_i < 0:
                break
            b = buckets.pop(best_i)
            c = cents[b]
            ax = int(np.argmax(c.max(axis=0) - c.min(axis=0)))
            order = np.argsort(c[:, ax], kind="mergesort")
            mid = len(b) // 2
            buckets.append(b[order[:mid]])
            buckets.append(b[order[mid:]])
        children = [build_tree(b, depth + 1) for b in buckets]
        return {
            "is_leaf": False,
            "bmin": bmin,
            "bmax": bmax,
            "aabbs": None,
            "children": children,
            "depth": max(ch["depth"] for ch in children),
        }

    root = build_tree(np.arange(n_aabb, dtype=np.int32), depth=1)

    bfs_nodes: list[dict] = [root]
    parent_idx: list[int] = [0]
    slot_in_parent: list[int] = [0xF]
    first_child_idx: list[int] = [-1]
    meta_entries: list[tuple[int, int]] = []
    node_meta_start: list[int] = [-1]

    q_head = 0
    while q_head < len(bfs_nodes):
        node = bfs_nodes[q_head]
        if node["is_leaf"]:
            node_meta_start[q_head] = len(meta_entries)
            for ai in node["aabbs"]:
                a_int = int(ai)
                hi_word = (int(gids[a_int]) & 0x00FFFFFF) | ((1 << 24) if opaque else 0)
                meta_entries.append((a_int, hi_word))
        else:
            first_child_idx[q_head] = len(bfs_nodes)
            for ci, ch in enumerate(node["children"]):
                bfs_nodes.append(ch)
                parent_idx.append(q_head)
                slot_in_parent.append(ci)
                first_child_idx.append(-1)
                node_meta_start.append(-1)
        q_head += 1

    num_nodes = len(bfs_nodes)
    meta_base = 0x180
    meta_bytes = ((len(meta_entries) * 8 + 0x7F) // 0x80) * 0x80
    aabb_base = max(0x200, meta_base + meta_bytes)
    node_base = max(0x400, ((aabb_base + 0x80 + 0x7F) // 0x80) * 0x80)
    tot_size = node_base + num_nodes * 128

    buf = bytearray(tot_size)
    max_gid = int(gids.max()) if n_aabb > 0 else 0
    # Header matched to Blackwell sm_120 AABB BLAS (Mesa MR !43624 RAY_QUERY_AABB_BLAS_WORDS)
    struct.pack_into("<I", buf, 0x000, 0x00000003)
    struct.pack_into("<I", buf, 0x004, 0x00000007)
    struct.pack_into("<I", buf, 0x008, tot_size)
    struct.pack_into("<I", buf, 0x020, node_base)
    struct.pack_into("<II", buf, 0x040, 0xFFFFFFFF, 0xFFFFFFFF)
    struct.pack_into("<I", buf, 0x048, aabb_base)
    struct.pack_into("<I", buf, 0x058, num_nodes)
    struct.pack_into("<I", buf, 0x05C, n_aabb)
    struct.pack_into("<I", buf, 0x064, n_aabb)
    struct.pack_into("<I", buf, 0x074, n_aabb)
    struct.pack_into("<I", buf, 0x078, max_gid + 1)
    struct.pack_into("<I", buf, 0x07C, max_gid + 1)
    struct.pack_into("<I", buf, 0x0A0, meta_base)
    struct.pack_into("<I", buf, 0x0A8, n_aabb)
    struct.pack_into("<I", buf, 0x0C8, n_aabb)
    struct.pack_into("<I", buf, 0x0D8, 0x00000004)
    struct.pack_into("<I", buf, 0x0DC, 0x01010101)

    for mi, (prim_id, hi_word) in enumerate(meta_entries):
        struct.pack_into("<II", buf, meta_base + mi * 8, prim_id, hi_word)

    _write_aabb_record(buf, aabb_base, tag=5, bmin=root["bmin"], bmax=root["bmax"])

    relocs: list[tuple[int, int]] = []
    for ni, node in enumerate(bfs_nodes):
        off = node_base + ni * 128
        nbmin = node["bmin"]
        nbmax = node["bmax"]
        exps, steps = _quantize_node_exps(nbmin, nbmax)

        hdr_type = 0x00 if node["is_leaf"] else 0x60
        hdr = hdr_type | (exps[0] << 8) | (exps[1] << 16) | (exps[2] << 24)
        struct.pack_into("<I3f", buf, off + 0x00, hdr, float(nbmin[0]), float(nbmin[1]), float(nbmin[2]))

        parent_rel = 0 if ni == 0 else (parent_idx[ni] - ni)
        slot_word = (slot_in_parent[ni] & 0xF) << 28

        if node["is_leaf"]:
            first_ch_rel = 1
            meta_off = meta_base + node_meta_start[ni] * 8
            relocs.append((off, meta_off))
            struct.pack_into("<iIii", buf, off + 0x10, 0, slot_word, parent_rel, first_ch_rel)
            for ci, ai in enumerate(node["aabbs"]):
                a_int = int(ai)
                cbmin = bmins[a_int]
                cbmax = bmaxs[a_int]
                q = []
                for ax in range(3):
                    q0 = max(0, min(255, int(math.floor((float(cbmin[ax]) - float(nbmin[ax])) / steps[ax]))))
                    q1 = max(0, min(255, int(math.ceil((float(cbmax[ax]) - float(nbmin[ax])) / steps[ax]))))
                    q.extend((q0, max(q0, q1)))
                struct.pack_into("<8B", buf, off + 0x20 + ci * 8, *q, 0x00, 0x41)
        else:
            first_ch_rel = first_child_idx[ni] - ni
            struct.pack_into("<iIii", buf, off + 0x10, 0, slot_word, parent_rel, first_ch_rel)
            for ci, ch in enumerate(node["children"]):
                cbmin = ch["bmin"]
                cbmax = ch["bmax"]
                q = []
                for ax in range(3):
                    q0 = max(0, min(255, int(math.floor((float(cbmin[ax]) - float(nbmin[ax])) / steps[ax]))))
                    q1 = max(0, min(255, int(math.ceil((float(cbmax[ax]) - float(nbmin[ax])) / steps[ax]))))
                    q.extend((q0, max(q0, q1)))
                struct.pack_into("<8B", buf, off + 0x20 + ci * 8, *q, 0xFF, 0x00)

    return BlackwellBLAS(
        data=bytes(buf),
        bmin=root["bmin"].astype(np.float32),
        bmax=root["bmax"].astype(np.float32),
        root_offset=node_base,
        num_nodes=num_nodes,
        num_tris=n_aabb,
        prim_bits=28,
        depth=int(root["depth"]),
        is_aabb=True,
        aabb_leaf_relocs=tuple(relocs),
    )


def gpu_blas_layout(n_tris: int) -> dict[str, int]:
    """Compute exact byte layout for a GPU-built 1..3-level 12-wide Blackwell BLAS (1..1728 tris)."""
    if n_tris < 1 or n_tris > 1728:
        raise ValueError(f"GPU BLAS builder supports 1..1728 triangles per BLAS (got {n_tris})")
    num_leaves = (n_tris + 11) // 12
    if num_leaves == 1:
        num_mid = 0
        has_root = 0
        depth = 1
    elif num_leaves <= 12:
        num_mid = 0
        has_root = 1
        depth = 2
    else:
        num_mid = (num_leaves + 11) // 12
        has_root = 1
        depth = 3
    num_nodes = has_root + num_mid + num_leaves
    node_base = BLAS_ROOT_OFFSET
    leaf_base = node_base + num_nodes * 128
    tot_size = leaf_base + n_tris * 128
    return {
        "n_tris": n_tris,
        "num_leaves": num_leaves,
        "num_mid": num_mid,
        "has_root": has_root,
        "num_nodes": num_nodes,
        "node_base": node_base,
        "leaf_base": leaf_base,
        "tot_size": tot_size,
        "depth": depth,
    }


def make_gpu_blas_descriptor(n_tris: int, bmin: np.ndarray, bmax: np.ndarray) -> BlackwellBLAS:
    """Create a BlackwellBLAS handle wrapping a BLAS already built in GDDR7 VRAM by GPU kernel."""
    lay = gpu_blas_layout(n_tris)
    return BlackwellBLAS(
        data=b"",
        bmin=np.asarray(bmin, dtype=np.float32).reshape(3),
        bmax=np.asarray(bmax, dtype=np.float32).reshape(3),
        root_offset=lay["node_base"],
        num_nodes=lay["num_nodes"],
        num_tris=n_tris,
        prim_bits=28,
        depth=lay["depth"],
    )


def _transform_aabb(bmin: np.ndarray, bmax: np.ndarray, m3x4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    corners = np.array(
        [
            [x, y, z]
            for x in (bmin[0], bmax[0])
            for y in (bmin[1], bmax[1])
            for z in (bmin[2], bmax[2])
        ],
        dtype=np.float32,
    )
    rot = m3x4[:, :3]
    trans = m3x4[:, 3]
    world = corners @ rot.T + trans
    return world.min(axis=0).astype(np.float32), world.max(axis=0).astype(np.float32)


def build_blackwell_tlas(instances: Sequence[TLASInstance]) -> BlackwellTLAS:
    """Build a Blackwell hardware TLAS containing 1..12 BLAS instances.

    Each instance supports an optional 3x4 affine object-to-world transform.
    For 1..2 instances, the layout is 0x780 bytes (root at 0x700, leaves at 0x600);
    for 3..12 instances, the leaf/AABB/root sections grow seamlessly at 128-byte alignment.
    """
    n_inst = len(instances)
    if n_inst < 1 or n_inst > 12:
        raise ValueError(f"TLAS supports 1..12 instances in a single root node (got {n_inst})")

    leaf_base = 0x600
    leaf_bytes = max(0x80, ((n_inst * 0x40 + 0x7F) // 0x80) * 0x80)
    aabb_base = leaf_base + leaf_bytes
    root_off = aabb_base + 0x80
    tot_size = root_off + 0x80

    buf = bytearray(tot_size)

    # Header matching Blackwell sm_120 TLAS structure
    struct.pack_into("<I", buf, 0x000, 0x00080003)
    struct.pack_into("<I", buf, 0x004, 0x00000007)
    struct.pack_into("<I", buf, 0x008, tot_size)
    struct.pack_into("<I", buf, 0x020, root_off)
    struct.pack_into("<I", buf, 0x030, 0x00000180)
    struct.pack_into("<I", buf, 0x038, leaf_base)
    struct.pack_into("<II", buf, 0x040, 0xFFFFFFFF, 0xFFFFFFFF)
    struct.pack_into("<I", buf, 0x048, aabb_base)
    struct.pack_into("<I", buf, 0x058, 1)  # 1 TLAS internal root node
    struct.pack_into("<I", buf, 0x070, n_inst)
    struct.pack_into("<I", buf, 0x074, n_inst)
    struct.pack_into("<I", buf, 0x0A8, n_inst)
    struct.pack_into("<I", buf, 0x0C8, n_inst)
    struct.pack_into("<I", buf, 0x0CC, 0x0B110000)
    struct.pack_into("<I", buf, 0x0D0, 0x00000004)
    struct.pack_into("<I", buf, 0x0D4, 0x01010101)
    struct.pack_into("<I", buf, 0x58C, 1)

    inst_bmins = []
    inst_bmaxs = []

    for i, inst in enumerate(instances):
        if inst.transform_3x4 is None:
            o2w = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]], dtype=np.float32)
            w2o = o2w.copy()
        else:
            o2w = np.ascontiguousarray(inst.transform_3x4, dtype=np.float32).reshape(3, 4)
            m4 = np.eye(4, dtype=np.float64)
            m4[:3, :4] = o2w.astype(np.float64)
            w2o = np.linalg.inv(m4)[:3, :4].astype(np.float32)

        wbmin, wbmax = _transform_aabb(inst.blas.bmin, inst.blas.bmax, o2w)
        inst_bmins.append(wbmin)
        inst_bmaxs.append(wbmax)

        # Instance descriptor entry (0x180 + i*8)
        struct.pack_into("<II", buf, 0x180 + i * 8, 0x000001FF, 0x12 + i)
        # BLAS base VA table (0x200 + i*8)
        struct.pack_into("<Q", buf, 0x200 + i * 8, int(inst.blas_va))
        # Object-to-World 3x4 table (0x280 + i*0x30)
        struct.pack_into("<12f", buf, 0x280 + i * 0x30, *o2w.reshape(-1).tolist())

        # 64-byte hardware instance leaf at leaf_base + i*0x40
        loff = leaf_base + i * 0x40
        # +0x00 (u32): 0, +0x04 (u32): instance_id + 1 (non-zero so TTU slot 0x32 reports hit!)
        struct.pack_into("<II", buf, loff + 0x00, 0, int(inst.instance_id) + 1)
        # +0x08 (u64): blas_root_va | flags (0x14<<56 for triangle BLAS, 0x00 for AABB BLAS)
        blas_root_va = inst.blas.root_va(inst.blas_va)
        inst_flags = 0 if inst.blas.is_aabb else (0x14 << 56)
        struct.pack_into("<Q", buf, loff + 0x08, blas_root_va | inst_flags)
        # +0x10..+0x3F (12xf32): World-to-Object 3x4 affine matrix
        struct.pack_into("<12f", buf, loff + 0x10, *w2o.reshape(-1).tolist())

    t_bmin = np.min(np.stack(inst_bmins, axis=0), axis=0).astype(np.float32)
    t_bmax = np.max(np.stack(inst_bmaxs, axis=0), axis=0).astype(np.float32)
    _write_aabb_record(buf, aabb_base, tag=1, bmin=t_bmin, bmax=t_bmax)

    # 128-byte TLAS root node (hdr_type = 0xA0)
    exps, steps = _quantize_node_exps(t_bmin, t_bmax)
    hdr = 0xA0 | (exps[0] << 8) | (exps[1] << 16) | (exps[2] << 24)
    struct.pack_into("<I3f", buf, root_off + 0x00, hdr, float(t_bmin[0]), float(t_bmin[1]), float(t_bmin[2]))
    struct.pack_into("<iIii", buf, root_off + 0x10, leaf_base - root_off, 0xF001FFFF, 0, 1)

    for i in range(n_inst):
        cbmin = inst_bmins[i]
        cbmax = inst_bmaxs[i]
        q = []
        for ax in range(3):
            q0 = max(0, min(255, int(math.floor((float(cbmin[ax]) - float(t_bmin[ax])) / steps[ax]))))
            q1 = max(0, min(255, int(math.ceil((float(cbmax[ax]) - float(t_bmin[ax])) / steps[ax]))))
            q.extend((q0, max(q0, q1)))
        struct.pack_into("<8B", buf, root_off + 0x20 + i * 8, *q, 0xFF, 0x41)

    return BlackwellTLAS(
        data=bytes(buf),
        root_offset=root_off,
        bmin=t_bmin,
        bmax=t_bmax,
        num_instances=n_inst,
    )


def build_single_instance_tlas(
    blas: BlackwellBLAS,
    blas_va: int,
    instance_id: int = 0,
    transform_3x4: np.ndarray | None = None,
) -> BlackwellTLAS:
    """Convenience wrapper for a 1-instance Blackwell TLAS."""
    return build_blackwell_tlas([TLASInstance(blas=blas, blas_va=blas_va, instance_id=instance_id, transform_3x4=transform_3x4)])


def relocate_mesa_gears_bvh(tri_bytes: bytes, tlas_bytes: bytes, tri_va: int) -> tuple[bytes, bytes]:
    """Relocate Mesa's sm_120 ray-query test gears BLAS + 2-instance TLAS to `tri_va`."""
    tri = bytearray(tri_bytes)
    tlas = bytearray(tlas_bytes)
    struct.pack_into("<Q", tri, 0x0D0, int(tri_va))
    blas_root_va = int(tri_va) + struct.unpack_from("<I", tri, 0x020)[0]
    struct.pack_into("<Q", tlas, 0x200, int(tri_va))
    struct.pack_into("<Q", tlas, 0x208, int(tri_va))
    for off in (0x608, 0x648):
        old_hi = struct.unpack_from("<Q", tlas, off)[0] & 0xFF000000_00000000
        struct.pack_into("<Q", tlas, off, old_hi | blas_root_va)
    return bytes(tri), bytes(tlas)


# =============================================================================
# Procedural 3D Meshes & Vectorized CPU Reference Ray Tracer
# =============================================================================

def make_box_triangles(center: Sequence[float], half_extents: Sequence[float]) -> np.ndarray:
    """Return (12, 3, 3) float32 triangles for an axis-aligned 3D box."""
    cx, cy, cz = (float(c) for c in center)
    hx, hy, hz = (float(h) for h in half_extents)
    v = np.array(
        [
            [cx - hx, cy - hy, cz - hz],  # 0
            [cx + hx, cy - hy, cz - hz],  # 1
            [cx + hx, cy + hy, cz - hz],  # 2
            [cx - hx, cy + hy, cz - hz],  # 3
            [cx - hx, cy - hy, cz + hz],  # 4
            [cx + hx, cy - hy, cz + hz],  # 5
            [cx + hx, cy + hy, cz + hz],  # 6
            [cx - hx, cy + hy, cz + hz],  # 7
        ],
        dtype=np.float32,
    )
    faces = [
        (4, 5, 6), (4, 6, 7),  # +Z
        (1, 0, 3), (1, 3, 2),  # -Z
        (5, 1, 2), (5, 2, 6),  # +X
        (0, 4, 7), (0, 7, 3),  # -X
        (7, 6, 2), (7, 2, 3),  # +Y
        (0, 1, 5), (0, 5, 4),  # -Y
    ]
    return np.array([[v[a], v[b], v[c]] for a, b, c in faces], dtype=np.float32)


def make_box_grid_scene(nx: int, ny: int, nz: int, spacing: float = 2.0, half: float = 0.4) -> tuple[np.ndarray, np.ndarray]:
    """Generate an nx*ny*nz grid of 3D boxes (12*nx*ny*nz triangles) with per-box geom_ids."""
    all_tris = []
    all_gids = []
    gid = 0
    ox = 0.5 * (nx - 1) * spacing
    oy = 0.5 * (ny - 1) * spacing
    oz = 0.5 * (nz - 1) * spacing
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                t = make_box_triangles((ix * spacing - ox, iy * spacing - oy, iz * spacing - oz), (half, half, half))
                all_tris.append(t)
                all_gids.append(np.full(12, gid, dtype=np.uint32))
                gid += 1
    return np.concatenate(all_tris, axis=0), np.concatenate(all_gids, axis=0)


def make_gear_triangles(
    inner_r: float = 1.0,
    outer_r: float = 3.2,
    tooth_depth: float = 0.7,
    width: float = 1.0,
    teeth: int = 20,
    center: Sequence[float] = (0.0, 0.0, 0.0),
) -> np.ndarray:
    """Generate a watertight procedural 3D glxgears-style mechanical gear mesh."""
    cx, cy, cz = (float(c) for c in center)
    r0 = float(inner_r)
    r1 = float(outer_r) - float(tooth_depth) * 0.5
    r2 = float(outer_r) + float(tooth_depth) * 0.5
    z0 = cz - 0.5 * float(width)
    z1 = cz + 0.5 * float(width)

    tris = []

    def pt(r: float, ang: float, z: float) -> list[float]:
        return [cx + r * math.cos(ang), cy + r * math.sin(ang), z]

    def add_quad(a, b, c, d):
        tris.append([a, b, c])
        tris.append([a, c, d])

    da = 2.0 * math.pi / teeth
    for i in range(teeth):
        a0 = i * da
        a1 = a0 + 0.25 * da
        a2 = a0 + 0.50 * da
        a3 = a0 + 0.75 * da
        a4 = (i + 1) * da

        # Front (+z1) and back (z0) ring between r0 and r1
        for ang_a, ang_b in ((a0, a1), (a1, a2), (a2, a3), (a3, a4)):
            add_quad(pt(r0, ang_a, z1), pt(r1, ang_a, z1), pt(r1, ang_b, z1), pt(r0, ang_b, z1))
            add_quad(pt(r1, ang_a, z0), pt(r0, ang_a, z0), pt(r0, ang_b, z0), pt(r1, ang_b, z0))
            # Inner bore wall
            add_quad(pt(r0, ang_a, z0), pt(r0, ang_a, z1), pt(r0, ang_b, z1), pt(r0, ang_b, z0))

        # Tooth front & back faces (trapezoidal from r1..r2 across a0..a3)
        add_quad(pt(r1, a0, z1), pt(r2, a1, z1), pt(r2, a2, z1), pt(r1, a3, z1))
        add_quad(pt(r2, a1, z0), pt(r1, a0, z0), pt(r1, a3, z0), pt(r2, a2, z0))

        # Outer perimeter walls of tooth & valley
        ring_pts = [(r1, a0), (r2, a1), (r2, a2), (r1, a3), (r1, a4)]
        for (ra, aa), (rb, ab) in zip(ring_pts[:-1], ring_pts[1:]):
            add_quad(pt(ra, aa, z1), pt(ra, aa, z0), pt(rb, ab, z0), pt(rb, ab, z1))

    return np.array(tris, dtype=np.float32)


def cpu_trace_triangles(
    rays: np.ndarray,
    triangles: np.ndarray,
    geom_ids: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized NumPy CPU Möller–Trumbore ray-triangle intersector.

    Args:
        rays: float32 array of shape (R, 8) -> [ox, oy, oz, tmin, dx, dy, dz, tmax].
        triangles: float32 array of shape (N, 3, 3).
        geom_ids: optional uint32 array of shape (N,).

    Returns:
        (hit_mask, best_t, best_u, best_v, best_prim, best_geom)
    """
    R = rays.shape[0]
    if geom_ids is None:
        geom_ids = np.zeros(triangles.shape[0], dtype=np.uint32)

    orig = rays[:, 0:3].astype(np.float64)   # (R, 3)
    tmin = rays[:, 3].astype(np.float64)     # (R,)
    dirv = rays[:, 4:7].astype(np.float64)   # (R, 3)
    tmax = rays[:, 7].astype(np.float64)     # (R,)

    v0 = triangles[:, 0, :].astype(np.float64)  # (N, 3)
    e1 = triangles[:, 1, :].astype(np.float64) - v0
    e2 = triangles[:, 2, :].astype(np.float64) - v0

    hit = np.zeros(R, dtype=bool)
    best_t = tmax.copy()
    best_u = np.zeros(R, dtype=np.float64)
    best_v = np.zeros(R, dtype=np.float64)
    best_prim = np.full(R, -1, dtype=np.int32)
    best_geom = np.full(R, -1, dtype=np.int32)

    # Chunk triangles to keep peak RAM tiny even on large scenes
    chunk = 512
    for start in range(0, triangles.shape[0], chunk):
        end = min(start + chunk, triangles.shape[0])
        v0c = v0[start:end]  # (C, 3)
        e1c = e1[start:end]
        e2c = e2[start:end]

        # Broadcast: (R, 1, 3) vs (1, C, 3)
        pvec = np.cross(dirv[:, None, :], e2c[None, :, :])        # (R, C, 3)
        det = np.sum(e1c[None, :, :] * pvec, axis=2)              # (R, C)
        valid = np.abs(det) > 1e-12
        inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)

        tvec = orig[:, None, :] - v0c[None, :, :]
        u = np.sum(tvec * pvec, axis=2) * inv_det
        valid &= (u >= -1e-7) & (u <= 1.0 + 1e-7)

        qvec = np.cross(tvec, e1c[None, :, :])
        v = np.sum(dirv[:, None, :] * qvec, axis=2) * inv_det
        valid &= (v >= -1e-7) & ((u + v) <= 1.0 + 1e-7)

        t = np.sum(e2c[None, :, :] * qvec, axis=2) * inv_det
        valid &= (t >= tmin[:, None]) & (t <= best_t[:, None])

        if not np.any(valid):
            continue

        t_masked = np.where(valid, t, np.inf)
        c_idx = np.argmin(t_masked, axis=1)
        c_t = t_masked[np.arange(R), c_idx]
        better = c_t < best_t
        if np.any(better):
            rows = np.nonzero(better)[0]
            cols = c_idx[rows]
            hit[rows] = True
            best_t[rows] = c_t[rows]
            best_u[rows] = u[rows, cols]
            best_v[rows] = v[rows, cols]
            best_prim[rows] = start + cols
            best_geom[rows] = geom_ids[start + cols]

    return (
        hit,
        best_t.astype(np.float32),
        best_u.astype(np.float32),
        best_v.astype(np.float32),
        best_prim,
        best_geom,
    )
