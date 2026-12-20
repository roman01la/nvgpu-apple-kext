"""
nvgpu_compute.py

Standalone native macOS Python SDK for NVIDIA Blackwell (RTX 5070 / GB205, sm_120).
Wraps compute/build/libnvgpu_compute.dylib directly over NVGPUDirect.kext
and compute/compiler/nvgpu_nak.py (Mesa NAK sm_120 compiler).

Supports:
  - Coalescing GDDR7 VRAM allocator (Buffer.free() / context-managed buffers)
  - Synchronous, non-blocking async (64-slot QMD ring), and hardware QMD-chained batch launches
  - On-chip 64-bit GPU PTIMER hardware nanosecond timing
  - Double-buffered overlapped H2D/D2H Copy Engine DMA
  - Native ARM64 GLSL 450 & NIR -> sm_120 SASS + Tensor Core HMMA compilation
"""

from __future__ import annotations

import ctypes
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_DYLIB_PATH = os.path.join(_HERE, "build", "libnvgpu_compute.dylib")
_COMPILER_DIR = os.path.join(_HERE, "compiler")
if _COMPILER_DIR not in sys.path:
    sys.path.insert(0, _COMPILER_DIR)

from nvgpu_nak import CompiledKernel, NIRKernel, compile_glsl, compile_spirv  # noqa: E402

# =============================================================================
# C ABI Structs matching compute/include/nvgpu_compute.h
# =============================================================================
class NVGPUDeviceProps(ctypes.Structure):
    _fields_ = [
        ("vendor_id", ctypes.c_uint32),
        ("device_id", ctypes.c_uint32),
        ("sm_version", ctypes.c_uint32),
        ("num_gpcs", ctypes.c_uint32),
        ("num_tpc_per_gpc", ctypes.c_uint32),
        ("num_sm_per_tpc", ctypes.c_uint32),
        ("total_sms", ctypes.c_uint32),
        ("max_warps_per_sm", ctypes.c_uint32),
        ("vram_size_bytes", ctypes.c_uint64),
    ]

class NVGPUVramStats(ctypes.Structure):
    _fields_ = [
        ("total_bytes", ctypes.c_uint64),
        ("used_bytes", ctypes.c_uint64),
        ("free_list_bytes", ctypes.c_uint64),
        ("active_allocs", ctypes.c_uint32),
        ("free_blocks", ctypes.c_uint32),
    ]

class NVGPUTelemetry(ctypes.Structure):
    _fields_ = [
        ("pstate", ctypes.c_uint32),
        ("gpc_clk_mhz", ctypes.c_uint32),
        ("active_gpc_clk_mhz", ctypes.c_uint32),
        ("dram_clk_mhz", ctypes.c_uint32),
        ("gpu_temp_c", ctypes.c_int32),
        ("gpu_util_pct", ctypes.c_uint32),
        ("fb_util_pct", ctypes.c_uint32),
        ("nvenc_util_pct", ctypes.c_uint32),
        ("nvdec_util_pct", ctypes.c_uint32),
        ("nvjpg_util_pct", ctypes.c_uint32),
        ("nvofa_util_pct", ctypes.c_uint32),
        ("power_mw", ctypes.c_uint32),
        ("inst_power_mw", ctypes.c_uint32),
        ("power_limit_mw", ctypes.c_uint32),
        ("fan_rpm", ctypes.c_uint32),
        ("ptimer_ns", ctypes.c_uint64),
    ]

class NVGPUKernelStruct(ctypes.Structure):
    _fields_ = [
        ("code_gpu_va", ctypes.c_uint64),
        ("code_vram_pa", ctypes.c_uint64),
        ("code_size", ctypes.c_uint32),
        ("num_gprs", ctypes.c_uint32),
        ("smem_size", ctypes.c_uint32),
        ("slm_size", ctypes.c_uint32),
        ("num_barriers", ctypes.c_uint32),
        ("local_size", ctypes.c_uint16 * 3),
        ("_pad", ctypes.c_uint16),
    ]

class NVGPUChainNodeStruct(ctypes.Structure):
    _fields_ = [
        ("kernel", ctypes.POINTER(NVGPUKernelStruct)),
        ("grid_x", ctypes.c_uint32),
        ("grid_y", ctypes.c_uint32),
        ("grid_z", ctypes.c_uint32),
        ("block_x", ctypes.c_uint32),
        ("block_y", ctypes.c_uint32),
        ("block_z", ctypes.c_uint32),
        ("cbuf0_args", ctypes.c_void_p),
        ("cbuf0_size", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]

class NVGPUVideoCaps(ctypes.Structure):
    _fields_ = [
        ("nvdec_caps", ctypes.c_uint8 * 8),
        ("nvenc_caps", ctypes.c_uint8 * 6),
        ("nvjpg_caps", ctypes.c_uint8 * 9),
        ("_pad0", ctypes.c_uint8),
        ("nvdec_ready", ctypes.c_uint32),
        ("nvenc_ready", ctypes.c_uint32),
        ("nvjpg_ready", ctypes.c_uint32),
        ("nvdec_chid", ctypes.c_uint32),
        ("nvenc_chid", ctypes.c_uint32),
        ("nvjpg_chid", ctypes.c_uint32),
        ("ofa_ready", ctypes.c_uint32),
        ("ofa_chid", ctypes.c_uint32),
    ]

class NVGPUNvdecH264Job(ctypes.Structure):
    _fields_ = [
        ("pic_setup_va", ctypes.c_uint64),
        ("bitstream_va", ctypes.c_uint64),
        ("slice_offsets_va", ctypes.c_uint64),
        ("coloc_va", ctypes.c_uint64),
        ("mbhist_va", ctypes.c_uint64),
        ("history_va", ctypes.c_uint64),
        ("status_va", ctypes.c_uint64),
        ("luma_va", ctypes.c_uint64),
        ("chroma_va", ctypes.c_uint64),
        ("frame_idx", ctypes.c_uint32),
        ("all_intra", ctypes.c_uint32),
    ]

class NVGPUNvdecJob(ctypes.Structure):
    _fields_ = [
        ("app_id", ctypes.c_uint32),
        ("control_params", ctypes.c_uint32),
        ("frame_idx", ctypes.c_uint32),
        ("num_extra", ctypes.c_uint32),
        ("pic_setup_va", ctypes.c_uint64),
        ("bitstream_va", ctypes.c_uint64),
        ("slice_offsets_va", ctypes.c_uint64),
        ("coloc_va", ctypes.c_uint64),
        ("history_va", ctypes.c_uint64),
        ("status_va", ctypes.c_uint64),
        ("luma_va", ctypes.c_uint64 * 17),
        ("chroma_va", ctypes.c_uint64 * 17),
        ("extra_method", ctypes.c_uint32 * 24),
        ("extra_is_raw", ctypes.c_uint32 * 24),
        ("extra_val", ctypes.c_uint64 * 24),
    ]

class NVGPUNvjpgJob(ctypes.Structure):
    _fields_ = [
        ("app_id", ctypes.c_uint32),
        ("control_params", ctypes.c_uint32),
        ("total_core_num", ctypes.c_uint32),
        ("core_index", ctypes.c_uint32),
        ("pic_setup_va", ctypes.c_uint64),
        ("status_va", ctypes.c_uint64),
        ("bitstream_va", ctypes.c_uint64),
        ("cur_pic_va", ctypes.c_uint64),
        ("chroma_u_va", ctypes.c_uint64),
        ("chroma_v_va", ctypes.c_uint64),
    ]

class NVGPUNvencJob(ctypes.Structure):
    _fields_ = [
        ("app_id", ctypes.c_uint32),
        ("control_params", ctypes.c_uint32),
        ("frame_idx", ctypes.c_uint32),
        ("num_extra", ctypes.c_uint32),
        ("pic_setup_va", ctypes.c_uint64),
        ("status_va", ctypes.c_uint64),
        ("bitstream_va", ctypes.c_uint64),
        ("history_va", ctypes.c_uint64),
        ("in_luma_va", ctypes.c_uint64),
        ("in_chroma_u_va", ctypes.c_uint64),
        ("in_chroma_v_va", ctypes.c_uint64),
        ("recon_luma_va", ctypes.c_uint64),
        ("recon_chroma_va", ctypes.c_uint64),
        ("extra_method", ctypes.c_uint32 * 24),
        ("extra_is_raw", ctypes.c_uint32 * 24),
        ("extra_val", ctypes.c_uint64 * 24),
    ]

def _load_lib() -> ctypes.CDLL:
    lib = ctypes.CDLL(_DYLIB_PATH)
    lib.nvgpu_ctx_create.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
    lib.nvgpu_ctx_create.restype = ctypes.c_int
    lib.nvgpu_ctx_destroy.argtypes = [ctypes.c_void_p]
    lib.nvgpu_ctx_destroy.restype = None
    lib.nvgpu_ctx_destroy_checked.argtypes = [ctypes.c_void_p]
    lib.nvgpu_ctx_destroy_checked.restype = ctypes.c_int
    lib.nvgpu_ctx_get_props.argtypes = [ctypes.c_void_p, ctypes.POINTER(NVGPUDeviceProps)]
    lib.nvgpu_ctx_get_props.restype = ctypes.c_int
    lib.nvgpu_vram_get_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(NVGPUVramStats)]
    lib.nvgpu_vram_get_stats.restype = ctypes.c_int
    lib.nvgpu_get_telemetry.argtypes = [ctypes.c_void_p, ctypes.POINTER(NVGPUTelemetry)]
    lib.nvgpu_get_telemetry.restype = ctypes.c_int
    lib.nvgpu_buf_alloc.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]
    lib.nvgpu_buf_alloc.restype = ctypes.c_int
    lib.nvgpu_buf_free.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.nvgpu_buf_free.restype = ctypes.c_int
    lib.nvgpu_host_pin.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]
    lib.nvgpu_host_pin.restype = ctypes.c_int
    lib.nvgpu_host_unpin.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
    lib.nvgpu_host_unpin.restype = ctypes.c_int
    lib.nvgpu_memcpy_h2d.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64]
    lib.nvgpu_memcpy_h2d.restype = ctypes.c_int
    lib.nvgpu_memcpy_d2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
    lib.nvgpu_memcpy_d2h.restype = ctypes.c_int
    lib.nvgpu_memcpy_d2d.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64]
    lib.nvgpu_memcpy_d2d.restype = ctypes.c_int
    lib.nvgpu_ce_count.argtypes = [ctypes.c_void_p]
    lib.nvgpu_ce_count.restype = ctypes.c_uint32
    lib.nvgpu_memcpy_async_ce.argtypes = [
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32)
    ]
    lib.nvgpu_memcpy_async_ce.restype = ctypes.c_int
    lib.nvgpu_ce_wait_ticket_ex.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
    lib.nvgpu_ce_wait_ticket_ex.restype = ctypes.c_int
    lib.nvgpu_gr_wait_ce_ex.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.nvgpu_gr_wait_ce_ex.restype = ctypes.c_int
    lib.nvgpu_ce_wait_gr_ex.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.nvgpu_ce_wait_gr_ex.restype = ctypes.c_int
    lib.nvgpu_memcpy_async.argtypes = [
        ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint32)
    ]
    lib.nvgpu_memcpy_async.restype = ctypes.c_int
    lib.nvgpu_ce_wait_ticket.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.nvgpu_ce_wait_ticket.restype = ctypes.c_int
    lib.nvgpu_ce_sync.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nvgpu_ce_sync.restype = ctypes.c_int
    lib.nvgpu_gr_wait_ce.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nvgpu_gr_wait_ce.restype = ctypes.c_int
    lib.nvgpu_ce_wait_gr.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nvgpu_ce_wait_gr.restype = ctypes.c_int
    lib.nvgpu_kernel_load_sass.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(NVGPUKernelStruct),
    ]
    lib.nvgpu_kernel_load_sass.restype = ctypes.c_int
    lib.nvgpu_kernel_unload.argtypes = [ctypes.c_void_p, ctypes.POINTER(NVGPUKernelStruct)]
    lib.nvgpu_kernel_unload.restype = ctypes.c_int
    lib.nvgpu_kernel_launch.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(NVGPUKernelStruct),
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.nvgpu_kernel_launch.restype = ctypes.c_int
    lib.nvgpu_kernel_launch_async.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(NVGPUKernelStruct),
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nvgpu_kernel_launch_async.restype = ctypes.c_int
    lib.nvgpu_kernel_launch_batch.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(NVGPUKernelStruct), ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.nvgpu_kernel_launch_batch.restype = ctypes.c_int
    lib.nvgpu_kernel_launch_chain.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(NVGPUChainNodeStruct), ctypes.c_uint32,
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_double),
    ]
    lib.nvgpu_kernel_launch_chain.restype = ctypes.c_int
    lib.nvgpu_wait_ticket.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.nvgpu_wait_ticket.restype = ctypes.c_int
    lib.nvgpu_sync.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nvgpu_sync.restype = ctypes.c_int
    lib.nvgpu_ticket_gpu_us.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nvgpu_ticket_gpu_us.restype = ctypes.c_double
    lib.nvgpu_video_init.argtypes = [ctypes.c_void_p, ctypes.POINTER(NVGPUVideoCaps)]
    lib.nvgpu_video_init.restype = ctypes.c_int
    lib.nvgpu_video_sync_nop.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_double)]
    lib.nvgpu_video_sync_nop.restype = ctypes.c_int
    lib.nvgpu_nvdec_decode_h264.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(NVGPUNvdecH264Job),
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nvgpu_nvdec_decode_h264.restype = ctypes.c_int
    lib.nvgpu_nvdec_decode_h264_async.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(NVGPUNvdecH264Job), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nvgpu_nvdec_decode_h264_async.restype = ctypes.c_int
    lib.nvgpu_nvdec_decode.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(NVGPUNvdecJob),
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.nvgpu_nvdec_decode.restype = ctypes.c_int
    lib.nvgpu_nvjpg_execute.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(NVGPUNvjpgJob),
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_double),
    ]
    lib.nvgpu_nvjpg_execute.restype = ctypes.c_int
    lib.nvgpu_nvenc_encode.argtypes = [
        ctypes.c_void_p, ctypes.POINTER(NVGPUNvencJob),
        ctypes.c_uint32, ctypes.POINTER(ctypes.c_double),
    ]
    lib.nvgpu_nvenc_encode.restype = ctypes.c_int
    lib.nvgpu_gr_wait_nvdec.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nvgpu_gr_wait_nvdec.restype = ctypes.c_int
    return lib

# =============================================================================
# High-level Device, Buffer, and Kernel Classes
# =============================================================================
class Buffer:
    """GDDR7 VRAM buffer mapped into the Blackwell 57-bit MMU v3 virtual address space."""
    def __init__(self, dev: "Device", gpu_va: int, nbytes: int):
        self.dev = dev
        self.gpu_va = gpu_va
        self.nbytes = nbytes
        self._freed = False

    def free(self):
        if not self._freed and self.gpu_va and self.dev._ctx:
            self._freed = True
            self.dev._lib.nvgpu_buf_free(self.dev._ctx, self.gpu_va)
            self.gpu_va = 0

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass

    def copy_from(self, arr: np.ndarray):
        arr = np.ascontiguousarray(arr)
        if arr.nbytes > self.nbytes:
            raise ValueError(f"Array ({arr.nbytes} B) exceeds buffer ({self.nbytes} B)")
        rc = self.dev._lib.nvgpu_memcpy_h2d(self.dev._ctx, self.gpu_va, arr.ctypes.data, arr.nbytes)
        if rc != 0:
            raise RuntimeError("nvgpu_memcpy_h2d failed")

    def to_numpy(self, dtype=np.float32, shape=None) -> np.ndarray:
        dt = np.dtype(dtype)
        count = self.nbytes // dt.itemsize if shape is None else int(np.prod(shape))
        out = np.empty(count, dtype=dt)
        rc = self.dev._lib.nvgpu_memcpy_d2h(self.dev._ctx, out.ctypes.data, self.gpu_va, out.nbytes)
        if rc != 0:
            raise RuntimeError("nvgpu_memcpy_d2h failed")
        return out.reshape(shape) if shape is not None else out

class PinnedBuffer:
    """Zero-copy PinUserDMA host RAM buffer mapped directly into Blackwell 57-bit MMU v3."""
    def __init__(self, dev: "Device", arr: np.ndarray, gpu_va: int):
        self.dev = dev
        self.array = arr  # Keep strong ref so host memory stays alive while pinned in DART
        self.gpu_va = gpu_va
        self.nbytes = arr.nbytes
        self._unpinned = False

    def unpin(self):
        if not self._unpinned and self.gpu_va and self.dev._ctx:
            self._unpinned = True
            self.dev._lib.nvgpu_host_unpin(self.dev._ctx, self.gpu_va)
            self.gpu_va = 0

    def __del__(self):
        try:
            self.unpin()
        except Exception:
            pass

class Kernel:
    """Loaded sm_120 SASS kernel ready for QMD v5.00 dispatch on BLACKWELL_COMPUTE_B (0xCEC0)."""
    def __init__(self, dev: "Device", compiled: CompiledKernel, handle: NVGPUKernelStruct):
        self.dev = dev
        self.compiled = compiled
        self._handle = handle
        self._unloaded = False

    def unload(self):
        if not self._unloaded and self.dev._ctx:
            self._unloaded = True
            self.dev._lib.nvgpu_kernel_unload(self.dev._ctx, ctypes.byref(self._handle))

    def launch(self, grid: tuple[int, int, int], block: tuple[int, int, int] | None = None,
               cbuf0: bytes = b"", timeout_ms: int = 10000) -> float:
        """Synchronous launch returning exact on-chip GPU hardware PTIMER time (us)."""
        bx, by, bz = block if block is not None else self.compiled.local_size
        gx, gy, gz = grid
        us = ctypes.c_double(0.0)
        arg_ptr = ctypes.c_char_p(cbuf0) if cbuf0 else None
        rc = self.dev._lib.nvgpu_kernel_launch(
            self.dev._ctx, ctypes.byref(self._handle),
            gx, gy, gz, bx, by, bz,
            arg_ptr, len(cbuf0), timeout_ms, ctypes.byref(us),
        )
        if rc != 0:
            raise RuntimeError(f"Kernel '{self.compiled.name}' launch failed (grid={grid}, block={(bx,by,bz)})")
        return float(us.value)

    def launch_async(self, grid: tuple[int, int, int], block: tuple[int, int, int] | None = None,
                     cbuf0: bytes = b"") -> int:
        """Non-blocking launch into 64-slot QMD ring; returns completion ticket."""
        bx, by, bz = block if block is not None else self.compiled.local_size
        gx, gy, gz = grid
        ticket = ctypes.c_uint32(0)
        arg_ptr = ctypes.c_char_p(cbuf0) if cbuf0 else None
        rc = self.dev._lib.nvgpu_kernel_launch_async(
            self.dev._ctx, ctypes.byref(self._handle),
            gx, gy, gz, bx, by, bz,
            arg_ptr, len(cbuf0), ctypes.byref(ticket),
        )
        if rc != 0:
            raise RuntimeError(f"Kernel '{self.compiled.name}' async launch failed")
        return int(ticket.value)

    def launch_batch(self, count: int, grid: tuple[int, int, int], block: tuple[int, int, int] | None = None,
                     cbuf0: bytes = b"", timeout_ms: int = 10000) -> float:
        """Hardware QMD-chained batch launch (`count` kernels, 1 doorbell); returns total GPU PTIMER us."""
        bx, by, bz = block if block is not None else self.compiled.local_size
        gx, gy, gz = grid
        us = ctypes.c_double(0.0)
        arg_ptr = ctypes.c_char_p(cbuf0) if cbuf0 else None
        rc = self.dev._lib.nvgpu_kernel_launch_batch(
            self.dev._ctx, ctypes.byref(self._handle), count,
            gx, gy, gz, bx, by, bz,
            arg_ptr, len(cbuf0), timeout_ms, ctypes.byref(us),
        )
        if rc != 0:
            raise RuntimeError(f"Kernel '{self.compiled.name}' batch launch failed (count={count})")
        return float(us.value)

class Device:
    """Standalone Blackwell RTX 5070 Compute Context (always use as a `with` context manager)."""
    def __init__(self, fw_dir: str | None = None):
        self._lib = _load_lib()
        self._fw_dir = fw_dir or os.path.join(_HERE, "firmware")
        self._ctx = ctypes.c_void_p(0)
        rc = self._lib.nvgpu_ctx_create(self._fw_dir.encode(), ctypes.byref(self._ctx))
        if rc != 0 or not self._ctx:
            raise RuntimeError("nvgpu_ctx_create failed")
        self.props = NVGPUDeviceProps()
        self._lib.nvgpu_ctx_get_props(self._ctx, ctypes.byref(self.props))

    def close(self):
        if self._ctx:
            ctx, self._ctx = self._ctx, ctypes.c_void_p(0)
            if self._lib.nvgpu_ctx_destroy_checked(ctx):
                raise RuntimeError("GPU required recovery during firmware shutdown")

    def __enter__(self) -> "Device":
        return self

    def __exit__(self, *exc):
        self.close()

    def vram_stats(self) -> NVGPUVramStats:
        st = NVGPUVramStats()
        self._lib.nvgpu_vram_get_stats(self._ctx, ctypes.byref(st))
        return st

    def telemetry(self) -> NVGPUTelemetry:
        tel = NVGPUTelemetry()
        self._lib.nvgpu_get_telemetry(self._ctx, ctypes.byref(tel))
        return tel

    def pin_host(self, arr: np.ndarray) -> PinnedBuffer:
        """Zero-copy pin a contiguous NumPy array into DART + Blackwell 57-bit MMU v3."""
        if not arr.flags["C_CONTIGUOUS"]:
            raise ValueError("pin_host requires a C-contiguous NumPy array")
        va = ctypes.c_uint64(0)
        rc = self._lib.nvgpu_host_pin(self._ctx, arr.ctypes.data, arr.nbytes, ctypes.byref(va))
        if rc != 0:
            raise RuntimeError(f"nvgpu_host_pin({arr.nbytes} B) failed")
        return PinnedBuffer(self, arr, int(va.value))

    @property
    def ce_count(self) -> int:
        """Number of online async Copy Engines (2 enables full-duplex H2D + D2H)."""
        return int(self._lib.nvgpu_ce_count(self._ctx))

    def memcpy_async(self, dst, src, nbytes: int | None = None, ce: int = 0) -> int:
        """Non-blocking Copy Engine DMA (ce=0 primary CE5, ce=1 secondary CE for full-duplex H2D+D2H)."""
        dst_va = dst.gpu_va if hasattr(dst, "gpu_va") else int(dst)
        src_va = src.gpu_va if hasattr(src, "gpu_va") else int(src)
        if nbytes is None:
            nbytes = min(dst.nbytes, src.nbytes)
        t = ctypes.c_uint32(0)
        rc = self._lib.nvgpu_memcpy_async_ce(self._ctx, ce, dst_va, src_va, nbytes, ctypes.byref(t))
        if rc != 0:
            raise RuntimeError(f"nvgpu_memcpy_async_ce(ce={ce}) failed")
        return int(t.value)

    def ce_wait(self, ce_ticket: int, timeout_ms: int = 10000, ce: int = 0):
        if self._lib.nvgpu_ce_wait_ticket_ex(self._ctx, ce, ce_ticket, timeout_ms) != 0:
            raise RuntimeError(f"nvgpu_ce_wait_ticket_ex(ce={ce}, ticket={ce_ticket}) timed out")

    def ce_sync(self, timeout_ms: int = 10000):
        if self._lib.nvgpu_ce_sync(self._ctx, timeout_ms) != 0:
            raise RuntimeError("nvgpu_ce_sync timed out")

    def gr_wait_ce(self, ce_ticket: int, ce: int = 0):
        """Hardware GPU semaphore: GR0 compute stream waits for CE[ce] ticket without CPU stall."""
        if self._lib.nvgpu_gr_wait_ce_ex(self._ctx, ce, ce_ticket) != 0:
            raise RuntimeError(f"nvgpu_gr_wait_ce_ex(ce={ce}) failed")

    def ce_wait_gr(self, gr_ticket: int, ce: int = 0):
        """Hardware GPU semaphore: CE[ce] copy stream waits for GR0 compute ticket without CPU stall."""
        if self._lib.nvgpu_ce_wait_gr_ex(self._ctx, ce, gr_ticket) != 0:
            raise RuntimeError(f"nvgpu_ce_wait_gr_ex(ce={ce}) failed")

    def video_init(self) -> NVGPUVideoCaps:
        """Bring up Blackwell 6th-Gen NVDEC0 (0xCFB0), 9th-Gen NVENC0 (0xCFB7), and NVJPEG0 (0xCFD1)."""
        caps = NVGPUVideoCaps()
        if self._lib.nvgpu_video_init(self._ctx, ctypes.byref(caps)) != 0:
            raise RuntimeError("nvgpu_video_init failed")
        return caps

    def video_sync_nop(self, engine_idx: int, timeout_ms: int = 5000) -> float:
        """Execute a hardware semaphore NOP on video engine (0=NVDEC0, 1=NVENC0, 2=NVJPEG0); returns GPU us."""
        us = ctypes.c_double(0.0)
        if self._lib.nvgpu_video_sync_nop(self._ctx, engine_idx, timeout_ms, ctypes.byref(us)) != 0:
            raise RuntimeError(f"nvgpu_video_sync_nop(engine={engine_idx}) failed")
        return float(us.value)

    def nvdec_decode_h264(self, job: NVGPUNvdecH264Job, timeout_ms: int = 5000) -> tuple[float, int]:
        """Submit an H.264 frame to 6th-Gen NVDEC0 (0xCFB0) and wait; returns (gpu_us, nvdec_seq)."""
        us = ctypes.c_double(0.0)
        seq = ctypes.c_uint32(0)
        if self._lib.nvgpu_nvdec_decode_h264(self._ctx, ctypes.byref(job), timeout_ms,
                                             ctypes.byref(us), ctypes.byref(seq)) != 0:
            raise RuntimeError("nvgpu_nvdec_decode_h264 failed")
        return float(us.value), int(seq.value)

    def nvdec_decode_h264_async(self, job: NVGPUNvdecH264Job) -> int:
        """Async H.264 frame submit on 6th-Gen NVDEC0; returns hardware semaphore ticket."""
        seq = ctypes.c_uint32(0)
        if self._lib.nvgpu_nvdec_decode_h264_async(self._ctx, ctypes.byref(job), ctypes.byref(seq)) != 0:
            raise RuntimeError("nvgpu_nvdec_decode_h264_async failed")
        return int(seq.value)

    def gr_wait_nvdec(self, nvdec_seq: int):
        """Hardware GPU semaphore: GR0 compute stream waits for NVDEC0 frame without CPU stall."""
        if self._lib.nvgpu_gr_wait_nvdec(self._ctx, nvdec_seq) != 0:
            raise RuntimeError("nvgpu_gr_wait_nvdec failed")

    def nvdec_decode(self, job: NVGPUNvdecJob, timeout_ms: int = 5000) -> tuple[float, int]:
        """Submit a multi-codec (H.264 DPB / HEVC / VP9 / AV1) hardware decode job on NVDEC0."""
        us = ctypes.c_double(0.0)
        seq = ctypes.c_uint32(0)
        if self._lib.nvgpu_nvdec_decode(self._ctx, ctypes.byref(job), timeout_ms, ctypes.byref(us), ctypes.byref(seq)) != 0:
            raise RuntimeError(f"nvgpu_nvdec_decode(app_id={job.app_id}) failed")
        return float(us.value), int(seq.value)

    def nvjpg_execute(self, job: NVGPUNvjpgJob, timeout_ms: int = 5000) -> float:
        """Submit a hardware JPEG decode/encode job on NVJPEG0 (0xCFD1); returns GPU PTIMER us."""
        us = ctypes.c_double(0.0)
        if self._lib.nvgpu_nvjpg_execute(self._ctx, ctypes.byref(job), timeout_ms, ctypes.byref(us)) != 0:
            raise RuntimeError(f"nvgpu_nvjpg_execute(app_id={job.app_id}) failed")
        return float(us.value)

    def nvenc_encode(self, job: NVGPUNvencJob, timeout_ms: int = 5000) -> float:
        """Submit a hardware video encode job on 9th-Gen NVENC0 (0xCFB7); returns GPU PTIMER us."""
        us = ctypes.c_double(0.0)
        if self._lib.nvgpu_nvenc_encode(self._ctx, ctypes.byref(job), timeout_ms, ctypes.byref(us)) != 0:
            raise RuntimeError(f"nvgpu_nvenc_encode(app_id={job.app_id}) failed")
        return float(us.value)

    def launch_chain(self, nodes: list[tuple], timeout_ms: int = 10000) -> float:
        """
        Heterogeneous hardware QMD chain: dispatches 1..63 DISTINCT kernels + grids + cbuf0 args
        purely in GPU hardware via DEPENDENT_QMD0 with a single doorbell write.
        Each item in `nodes` is either (kernel, grid, cbuf0) or (kernel, grid, block, cbuf0).
        Returns exact total GPU hardware PTIMER elapsed microseconds.
        """
        n = len(nodes)
        arr = (NVGPUChainNodeStruct * n)()
        keepalive = []
        for i, item in enumerate(nodes):
            if len(item) == 3:
                kern, grid, cbuf0 = item
                block = kern.compiled.local_size
            elif len(item) == 4:
                kern, grid, block, cbuf0 = item
            else:
                raise ValueError("Each chain node must be (kernel, grid, cbuf0) or (kernel, grid, block, cbuf0)")
            buf_c = ctypes.create_string_buffer(cbuf0) if cbuf0 else None
            keepalive.append(buf_c)
            arr[i].kernel     = ctypes.pointer(kern._handle)
            arr[i].grid_x     = grid[0];  arr[i].grid_y  = grid[1];  arr[i].grid_z  = grid[2]
            arr[i].block_x    = block[0]; arr[i].block_y = block[1]; arr[i].block_z = block[2]
            arr[i].cbuf0_args = ctypes.cast(buf_c, ctypes.c_void_p) if buf_c is not None else None
            arr[i].cbuf0_size = len(cbuf0)
        us = ctypes.c_double(0.0)
        rc = self._lib.nvgpu_kernel_launch_chain(self._ctx, arr, n, timeout_ms, ctypes.byref(us))
        if rc != 0:
            raise RuntimeError(f"nvgpu_kernel_launch_chain(count={n}) failed")
        return float(us.value)

    def alloc(self, nbytes: int) -> Buffer:
        va = ctypes.c_uint64(0)
        rc = self._lib.nvgpu_buf_alloc(self._ctx, nbytes, ctypes.byref(va))
        if rc != 0:
            raise RuntimeError(f"nvgpu_buf_alloc({nbytes}) failed")
        return Buffer(self, int(va.value), nbytes)

    def from_numpy(self, arr: np.ndarray) -> Buffer:
        arr = np.ascontiguousarray(arr)
        buf = self.alloc(arr.nbytes)
        buf.copy_from(arr)
        return buf

    def memcpy_d2d(self, dst: Buffer, src: Buffer, nbytes: int | None = None):
        sz = nbytes if nbytes is not None else min(dst.nbytes, src.nbytes)
        rc = self._lib.nvgpu_memcpy_d2d(self._ctx, dst.gpu_va, src.gpu_va, sz)
        if rc != 0:
            raise RuntimeError("nvgpu_memcpy_d2d failed")

    def sync(self, timeout_ms: int = 10000):
        if self._lib.nvgpu_sync(self._ctx, timeout_ms) != 0:
            raise RuntimeError("nvgpu_sync timed out")

    def wait_ticket(self, ticket: int, timeout_ms: int = 10000):
        if self._lib.nvgpu_wait_ticket(self._ctx, ticket, timeout_ms) != 0:
            raise RuntimeError(f"nvgpu_wait_ticket({ticket}) timed out")

    def ticket_gpu_us(self, ticket: int) -> float:
        return float(self._lib.nvgpu_ticket_gpu_us(self._ctx, ticket))

    def load_kernel(self, compiled: CompiledKernel) -> Kernel:
        h = NVGPUKernelStruct()
        rc = self._lib.nvgpu_kernel_load_sass(
            self._ctx,
            compiled.sass, len(compiled.sass),
            compiled.num_gprs, compiled.smem_size, compiled.slm_size, compiled.num_barriers,
            ctypes.byref(h),
        )
        if rc != 0:
            raise RuntimeError(f"nvgpu_kernel_load_sass failed for '{compiled.name}'")
        return Kernel(self, compiled, h)

    def compile_glsl(self, glsl_src: str, name: str = "glsl_kernel", dump_asm: bool = False) -> Kernel:
        return self.load_kernel(compile_glsl(glsl_src, name=name, dump_asm=dump_asm))

__all__ = [
    "Device", "Buffer", "PinnedBuffer", "Kernel", "CompiledKernel",
    "NVGPUVramStats", "NVGPUTelemetry", "NVGPUVideoCaps",
    "NVGPUNvdecH264Job", "NVGPUNvdecJob", "NVGPUNvjpgJob", "NVGPUNvencJob",
    "NIRKernel", "compile_glsl", "compile_spirv",
]
