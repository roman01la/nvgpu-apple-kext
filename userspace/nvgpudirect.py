"""
nvgpudirect.py — Python ctypes bindings for libnvgpudirect.dylib

Gives Python direct, zero-copy access to:
  - BAR0 (MMIO registers) & BAR1/BAR3 (write-combined VRAM apertures)
  - Unlimited-pool kernel/user DMA buffers with DART 64-bit IOVA scatter-gather lists
  - Shared primary-ISR IRQ telemetry page
  - PCIe extended config space & FLR reset
"""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import List, Tuple

NVGPU_MAX_BARS = 8
NVGPU_MAX_IRQ_VECTORS = 32
NVGPU_IRQ_RING_SIZE = 256

NVGPU_DMA_DIR_INOUT = 0
NVGPU_DMA_DIR_TO_DEVICE = 1
NVGPU_DMA_DIR_FROM_DEVICE = 2
NVGPU_DMA_FLAG_CONTIGUOUS = 0x10
NVGPU_DMA_FLAG_32BIT_IOVA = 0x20


class NVGPUBarInfo(ctypes.Structure):
    _fields_ = [
        ("phys_addr", ctypes.c_uint64),
        ("length", ctypes.c_uint64),
        ("index", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class NVGPUDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("abi_version", ctypes.c_uint32),
        ("vendor_id", ctypes.c_uint32),
        ("device_id", ctypes.c_uint32),
        ("subsys_vendor_id", ctypes.c_uint32),
        ("subsys_id", ctypes.c_uint32),
        ("revision_id", ctypes.c_uint32),
        ("class_code", ctypes.c_uint32),
        ("pci_bus", ctypes.c_uint32),
        ("pci_device", ctypes.c_uint32),
        ("pci_function", ctypes.c_uint32),
        ("link_speed", ctypes.c_uint32),
        ("link_width", ctypes.c_uint32),
        ("num_bars", ctypes.c_uint32),
        ("num_irq_vectors", ctypes.c_uint32),
        ("irq_type", ctypes.c_uint32),
        ("msix_table_size", ctypes.c_uint32),
        ("dart_page_size", ctypes.c_uint64),
        ("total_dma_bytes", ctypes.c_uint64),
        ("active_dma_count", ctypes.c_uint32),
        ("pcie_mps_bytes", ctypes.c_uint32),
        ("pcie_mpss_bytes", ctypes.c_uint32),
        ("pcie_path_mpss_bytes", ctypes.c_uint32),
        ("pcie_mrrs_bytes", ctypes.c_uint32),
        ("pcie_dev_ctl", ctypes.c_uint32),
        ("bars", NVGPUBarInfo * NVGPU_MAX_BARS),
    ]


class NVGPUDMASegment(ctypes.Structure):
    _fields_ = [
        ("iova", ctypes.c_uint64),
        ("length", ctypes.c_uint64),
    ]


class NVGPUDMABufferInfo(ctypes.Structure):
    _fields_ = [
        ("handle", ctypes.c_uint32),
        ("num_segments", ctypes.c_uint32),
        ("size", ctypes.c_uint64),
        ("first_iova", ctypes.c_uint64),
        ("first_length", ctypes.c_uint64),
        ("flags", ctypes.c_uint64),
        ("total_dma_bytes", ctypes.c_uint64),
    ]


class NVGPUDMABuffer(ctypes.Structure):
    _fields_ = [
        ("info", NVGPUDMABufferInfo),
        ("mapped_ptr", ctypes.c_void_p),
        ("mapped_size", ctypes.c_size_t),
        ("is_kernel_mapped", ctypes.c_bool),
        ("segments", ctypes.POINTER(NVGPUDMASegment)),
    ]


class NVGPUClientStruct(ctypes.Structure):
    _fields_ = [
        ("service", ctypes.c_uint32),
        ("conn", ctypes.c_uint32),
        ("info", NVGPUDeviceInfo),
        ("bar_ptrs", ctypes.c_void_p * NVGPU_MAX_BARS),
        ("bar_sizes", ctypes.c_size_t * NVGPU_MAX_BARS),
        ("irq_page", ctypes.c_void_p),
        ("irq_page_size", ctypes.c_size_t),
        ("notify_port", ctypes.c_void_p),
    ]


class NVGPUDirect:
    def __init__(self, device_index: int = 0, lib_path: str | None = None):
        if lib_path is None:
            lib_path = str(Path(__file__).resolve().parent.parent / "build" / "libnvgpudirect.dylib")
        self._lib = ctypes.CDLL(lib_path)
        self._setup_signatures()
        self._client = NVGPUClientStruct()
        rc = self._lib.nvgpu_open(ctypes.byref(self._client), device_index)
        if rc != 0:
            raise RuntimeError(f"nvgpu_open failed with IOReturn=0x{rc & 0xFFFFFFFF:x}")

    def _setup_signatures(self) -> None:
        L = self._lib
        L.nvgpu_open.argtypes = [ctypes.POINTER(NVGPUClientStruct), ctypes.c_uint32]
        L.nvgpu_open.restype = ctypes.c_int
        L.nvgpu_close.argtypes = [ctypes.POINTER(NVGPUClientStruct)]
        L.nvgpu_cfg_read.argtypes = [ctypes.POINTER(NVGPUClientStruct), ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint32)]
        L.nvgpu_cfg_read.restype = ctypes.c_int
        L.nvgpu_map_bar.argtypes = [ctypes.POINTER(NVGPUClientStruct), ctypes.c_uint32, ctypes.c_bool, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)]
        L.nvgpu_map_bar.restype = ctypes.c_int
        L.nvgpu_mmio_read.argtypes = [ctypes.POINTER(NVGPUClientStruct), ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(ctypes.c_uint64)]
        L.nvgpu_mmio_read.restype = ctypes.c_int
        L.nvgpu_mmio_write.argtypes = [ctypes.POINTER(NVGPUClientStruct), ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint64]
        L.nvgpu_mmio_write.restype = ctypes.c_int
        L.nvgpu_dma_alloc.argtypes = [ctypes.POINTER(NVGPUClientStruct), ctypes.c_uint64, ctypes.c_uint64, ctypes.c_bool, ctypes.POINTER(NVGPUDMABuffer)]
        L.nvgpu_dma_alloc.restype = ctypes.c_int
        L.nvgpu_dma_free.argtypes = [ctypes.POINTER(NVGPUClientStruct), ctypes.POINTER(NVGPUDMABuffer)]
        L.nvgpu_dma_free.restype = ctypes.c_int

    @property
    def info(self) -> NVGPUDeviceInfo:
        return self._client.info

    def map_bar(self, bar_idx: int, write_combine: bool = False) -> memoryview:
        ptr = ctypes.c_void_p()
        sz = ctypes.c_size_t()
        rc = self._lib.nvgpu_map_bar(ctypes.byref(self._client), bar_idx, write_combine, ctypes.byref(ptr), ctypes.byref(sz))
        if rc != 0:
            raise RuntimeError(f"nvgpu_map_bar({bar_idx}) failed: 0x{rc & 0xFFFFFFFF:x}")
        arr = (ctypes.c_uint8 * sz.value).from_address(ptr.value)
        return memoryview(arr)

    def read32(self, offset: int, bar_idx: int = 0) -> int:
        val = ctypes.c_uint64()
        rc = self._lib.nvgpu_mmio_read(ctypes.byref(self._client), bar_idx, offset, 4, ctypes.byref(val))
        if rc != 0:
            raise RuntimeError(f"nvgpu_mmio_read failed: 0x{rc & 0xFFFFFFFF:x}")
        return val.value

    def write32(self, offset: int, value: int, bar_idx: int = 0) -> None:
        rc = self._lib.nvgpu_mmio_write(ctypes.byref(self._client), bar_idx, offset, 4, value)
        if rc != 0:
            raise RuntimeError(f"nvgpu_mmio_write failed: 0x{rc & 0xFFFFFFFF:x}")

    def alloc_dma(self, size: int, flags: int = NVGPU_DMA_DIR_INOUT, map_to_user: bool = True) -> Tuple[NVGPUDMABuffer, List[Tuple[int, int]]]:
        buf = NVGPUDMABuffer()
        rc = self._lib.nvgpu_dma_alloc(ctypes.byref(self._client), size, flags, map_to_user, ctypes.byref(buf))
        if rc != 0:
            raise RuntimeError(f"nvgpu_dma_alloc({size}) failed: 0x{rc & 0xFFFFFFFF:x}")
        segs = [(buf.segments[i].iova, buf.segments[i].length) for i in range(buf.info.num_segments)]
        return buf, segs

    def free_dma(self, buf: NVGPUDMABuffer) -> None:
        self._lib.nvgpu_dma_free(ctypes.byref(self._client), ctypes.byref(buf))

    def close(self) -> None:
        self._lib.nvgpu_close(ctypes.byref(self._client))

    def __enter__(self) -> "NVGPUDirect":
        return self

    def __exit__(self, *args) -> None:
        self.close()


if __name__ == "__main__":
    with NVGPUDirect() as gpu:
        i = gpu.info
        print(f"Opened NVIDIA 0x{i.vendor_id:04x}:0x{i.device_id:04x} (Gen{i.link_speed} x{i.link_width})")
        print(f"NV_PMC_BOOT_0  = 0x{gpu.read32(0x000000):08x}")
        print(f"NV_PMC_BOOT_42 = 0x{gpu.read32(0x000A00):08x}")
