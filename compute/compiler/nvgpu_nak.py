"""
nvgpu_nak.py

Standalone native macOS ARM64 compiler for NVIDIA Blackwell (sm_120) SASS.
Wraps Mesa's open-source NIR + NAK compiler (compute/compiler/libtinymesa.dylib)
directly via ctypes. See TINYMESA.md for native dependencies.

Supports:
  1. NIRKernel: clean Python NIR compute kernel builder (vectorized 128-bit
     global/shared loads & stores, UBO cbuf0 args, shared memory, workgroup
     barriers, structured loops/branches, local vars lowered to SSA).
  2. compile_glsl(): compiles standard GLSL 450 compute shaders via Homebrew
     `glslc --target-env=vulkan1.2` -> SPIR-V -> NIR -> Mesa NAK sm_120 SASS.
"""

from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import os
import struct
import subprocess
import tempfile
from contextlib import contextmanager
from typing import Optional

# Locate libtinymesa.dylib next to this file
_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB_PATH = os.path.join(_HERE, "libtinymesa.dylib")
# The ctypes layouts and raw field offsets below depend on this precise build.
_TINYMESA_SHA256 = "1dd665470e071f40426e26a5e932e9c7b51439defd054fd537eef25d278654c9"

def _verify_tinymesa(data: bytes) -> None:
    actual = hashlib.sha256(data).hexdigest()
    if actual != _TINYMESA_SHA256:
        raise RuntimeError(f"Incompatible libtinymesa.dylib (SHA-256 {actual}, "
                           f"expected {_TINYMESA_SHA256}). See compute/compiler/TINYMESA.md.")


# =============================================================================
# Exact Mesa 25.2.7 ARM64 C ABI structs (verified against libtinymesa.dylib)
# =============================================================================
class NvDeviceInfo(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_ubyte),
        ("_pad0", ctypes.c_ubyte),
        ("device_id", ctypes.c_uint16),
        ("chipset", ctypes.c_uint16),
        ("device_name", ctypes.c_char * 64),
        ("chipset_name", ctypes.c_char * 16),
        ("pci", ctypes.c_ubyte * 6),
        ("sm", ctypes.c_uint8),
        ("gpc_count", ctypes.c_uint8),
        ("tpc_count", ctypes.c_uint16),
        ("mp_per_tpc", ctypes.c_uint8),
        ("max_warps_per_mp", ctypes.c_uint8),
        ("cls_copy", ctypes.c_uint16),
        ("cls_eng2d", ctypes.c_uint16),
        ("cls_eng3d", ctypes.c_uint16),
        ("cls_m2mf", ctypes.c_uint16),
        ("cls_compute", ctypes.c_uint16),
        ("_pad1", ctypes.c_uint32),
        ("vram_size_B", ctypes.c_uint64),
        ("bar_size_B", ctypes.c_uint64),
    ]

class NirCursor(ctypes.Structure):
    _fields_ = [("option", ctypes.c_uint32), ("_pad", ctypes.c_uint32), ("ptr", ctypes.c_void_p)]

class NirBuilder(ctypes.Structure):
    _fields_ = [
        ("cursor", NirCursor),
        ("exact", ctypes.c_bool),
        ("_pad", ctypes.c_ubyte * 3),
        ("fp_fast_math", ctypes.c_uint32),
        ("shader", ctypes.c_void_p),
        ("impl", ctypes.c_void_p),
    ]

class NirIntrinsicInfo(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char_p),
        ("num_srcs", ctypes.c_uint8),
        ("src_components", ctypes.c_int8 * 11),
        ("has_dest", ctypes.c_bool),
        ("dest_components", ctypes.c_uint8),
        ("dest_bit_sizes", ctypes.c_uint8),
        ("bit_size_src", ctypes.c_int8),
        ("num_indices", ctypes.c_uint8),
        ("indices", ctypes.c_uint8 * 8),
        ("index_map", ctypes.c_uint8 * 75),
        ("flags", ctypes.c_uint32),
    ]

class NakShaderInfoCS(ctypes.Structure):
    _fields_ = [("local_size", ctypes.c_uint16 * 3), ("smem_size", ctypes.c_uint16), ("_pad", ctypes.c_ubyte * 4)]

class NakShaderInfo(ctypes.Structure):
    _fields_ = [
        ("stage", ctypes.c_int32),
        ("sm", ctypes.c_uint8),
        ("num_gprs", ctypes.c_uint8),
        ("num_control_barriers", ctypes.c_uint8),
        ("_pad0", ctypes.c_uint8),
        ("max_warps_per_sm", ctypes.c_uint32),
        ("num_instrs", ctypes.c_uint32),
        ("num_static_cycles", ctypes.c_uint32),
        ("num_spills_to_mem", ctypes.c_uint32),
        ("num_fills_from_mem", ctypes.c_uint32),
        ("num_spills_to_reg", ctypes.c_uint32),
        ("num_fills_from_reg", ctypes.c_uint32),
        ("slm_size", ctypes.c_uint32),
        ("crs_size", ctypes.c_uint32),
        ("cs", NakShaderInfoCS),
        ("_rest", ctypes.c_ubyte * (728 - 56)),
    ]

class NakShaderBin(ctypes.Structure):
    _fields_ = [
        ("info", NakShaderInfo),
        ("code_size", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("code", ctypes.c_void_p),
        ("asm_str", ctypes.c_char_p),
    ]

class NirLowerComputeSysvalsOpts(ctypes.Structure):
    _fields_ = [("raw", ctypes.c_ubyte * 32)]

# =============================================================================
# Mesa 25.2.7 NIR Constants
# =============================================================================
MESA_SHADER_COMPUTE = 5

# ALU ops
NIR_OP = {
    "bcsel": 115,
    "f2f16": 156,
    "f2f16_rtne": 157,
    "f2f32": 159,
    "f2i32": 164,
    "fabs":  176,
    "fadd":  177,
    "fdiv":  198,
    "feq":   213,
    "ffma":  223,
    "fge":   226,
    "flt":   240,
    "fmax":  248,
    "fmin":  250,
    "fmul":  253,
    "fneg":  255,
    "fneu":  260,
    "frcp":  270,
    "frsq":  275,
    "fsqrt": 283,
    "fsub":  284,
    "i2f32": 294,
    "i2i64": 300,
    "iadd":  306,
    "iand":  309,
    "idiv":  313,
    "ieq":   314,
    "ige":   320,
    "ilt":   326,
    "imod":  336,
    "imul":  338,
    "ine":   344,
    "ineg":  348,
    "ior":   353,
    "ishl":  356,
    "ishr":  357,
    "isub":  359,
    "ixor":  361,
    "mov":   365,
    "pack_32_2x16_split": 374,
    "pack_half_2x16": 383,
    "pack_half_2x16_split": 385,
    "u2f32": 412,
    "u2u16": 416,
    "u2u32": 417,
    "u2u64": 418,
    "udiv":  427,
    "uge":   435,
    "ult":   441,
    "umod":  451,
    "unpack_32_2x16_split_x": 460,
    "unpack_32_2x16_split_y": 461,
    "ushr":  479,
    "vec2":  484,
    "vec3":  485,
    "vec4":  486,
}

# Intrinsic ops
INTR_BARRIER                 = 46
INTR_CMAT_MULADD_NV          = 86
INTR_GLOBAL_ATOMIC           = 149
INTR_LDC_NV                  = 213
INTR_LOAD_DEREF              = 287
INTR_LOAD_GLOBAL             = 317
INTR_LOAD_GLOBAL_INVOC_ID    = 328
INTR_LOAD_LOCAL_INVOC_ID     = 364
INTR_LOAD_LOCAL_INVOC_INDEX  = 365
INTR_LOAD_NUM_WORKGROUPS     = 378
INTR_LOAD_SHARED             = 489
INTR_LOAD_SUBGROUP_ID        = 515
INTR_LOAD_SUBGROUP_INVOC     = 517
INTR_LOAD_WORKGROUP_ID       = 580
INTR_SHARED_ATOMIC           = 644
INTR_STORE_DEREF             = 667
INTR_STORE_GLOBAL            = 669
INTR_STORE_SHARED            = 689

# Intrinsic index flags
IDX_BASE              = 0
IDX_WRITE_MASK        = 1
IDX_RANGE_BASE        = 4
IDX_RANGE             = 5
IDX_ACCESS            = 17
IDX_ALIGN_MUL         = 20
IDX_ALIGN_OFFSET      = 21
IDX_MEMORY_SEMANTICS  = 37
IDX_MEMORY_MODES      = 38
IDX_MEMORY_SCOPE      = 39
IDX_EXECUTION_SCOPE   = 40
IDX_FLAGS             = 51
IDX_ATOMIC_OP         = 52

# nir_atomic_op values (verified via NAK sm_120 lowering)
ATOMIC_OP_IADD = 0
ATOMIC_OP_IMIN = 1
ATOMIC_OP_UMIN = 2
ATOMIC_OP_IMAX = 3
ATOMIC_OP_UMAX = 4
ATOMIC_OP_FADD = 9
ATOMIC_OP_FMIN = 10
ATOMIC_OP_FMAX = 11

# Blackwell sm_120 Tensor Core cmat_muladd_nv flags:
#   bits [2:0]  = shape  (2=m16n8k32, 3=m16n8k8, 4=m16n8k16)
#   bits [7:3]  = a_type (3=F16, 8=U8, 9=I8)
#   bits [12:8] = b_type (3=F16, 8=U8, 9=I8)
# Accumulator type (.f32 vs .f16) is inferred by NAK from c/d bit_size (32 vs 16).
CMAT_FLAGS_M16N8K16_F16 = 4 | (3 << 3) | (3 << 8)  # 0x31C -> hmma.m16n8k16.{f32,f16}
CMAT_FLAGS_M16N8K32_U8  = 2 | (8 << 3) | (8 << 8)  # 0x842 -> imma.m16n8k32.u8.u8
CMAT_FLAGS_M16N8K32_I8  = 2 | (9 << 3) | (9 << 8)  # 0x94A -> imma.m16n8k32.i8.i8

# Global memory cache access hints (gl_access_qualifier)
ACCESS_DEFAULT      = 0
ACCESS_CAN_REORDER  = 64   # emits ld.global.a64.constant (read-only cache)
ACCESS_NON_TEMPORAL = 128  # emits ld/st.global.a64.strong.gpu.ef (evict-first streaming)

# Variable / barrier / jump constants
NIR_VAR_MEM_SHARED    = 524288
NIR_VAR_FUNCTION_TEMP = 262144
NIR_MEMORY_ACQ_REL    = 3
SCOPE_WORKGROUP       = 4
NIR_JUMP_BREAK        = 2
NIR_JUMP_CONTINUE     = 3
NIR_DEREF_TYPE_VAR    = 0

# =============================================================================
# Singleton libtinymesa Loader
# =============================================================================
_LIB: Optional[ctypes.CDLL] = None
_INTR_INFOS = None

def _load_mesa() -> ctypes.CDLL:
    global _LIB, _INTR_INFOS
    if _LIB is not None:
        return _LIB
    try:
        with open(_LIB_PATH, "rb") as f:
            _verify_tinymesa(f.read())
        lib = ctypes.CDLL(_LIB_PATH)
    except OSError as exc:
        raise RuntimeError(f"Cannot load the pinned ARM64 Mesa NAK compiler: {exc}. "
                           "See compute/compiler/TINYMESA.md for setup.") from exc
    lib.glsl_type_singleton_init_or_ref.restype = None
    lib.glsl_type_singleton_init_or_ref()

    lib.nak_compiler_create.argtypes = [ctypes.POINTER(NvDeviceInfo)]
    lib.nak_compiler_create.restype = ctypes.c_void_p
    lib.nak_compiler_destroy.argtypes = [ctypes.c_void_p]
    lib.nak_nir_options.argtypes = [ctypes.c_void_p]
    lib.nak_nir_options.restype = ctypes.c_void_p
    lib.nak_preprocess_nir.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.nak_compile_shader.argtypes = [ctypes.c_void_p, ctypes.c_bool, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
    lib.nak_compile_shader.restype = ctypes.POINTER(NakShaderBin)
    lib.nak_shader_bin_destroy.argtypes = [ctypes.POINTER(NakShaderBin)]

    lib.nir_builder_init_simple_shader.argtypes = [ctypes.c_int32, ctypes.c_void_p, ctypes.c_char_p]
    lib.nir_builder_init_simple_shader.restype = NirBuilder
    lib.nir_builder_instr_insert.argtypes = [ctypes.POINTER(NirBuilder), ctypes.c_void_p]
    lib.nir_load_const_instr_create.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32]
    lib.nir_load_const_instr_create.restype = ctypes.c_void_p
    lib.nir_intrinsic_instr_create.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nir_intrinsic_instr_create.restype = ctypes.c_void_p
    lib.nir_deref_instr_create.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nir_deref_instr_create.restype = ctypes.c_void_p
    lib.nir_jump_instr_create.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nir_jump_instr_create.restype = ctypes.c_void_p
    lib.nir_def_init.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint8, ctypes.c_uint8]

    lib.nir_build_alu1.argtypes = [ctypes.POINTER(NirBuilder), ctypes.c_uint32, ctypes.c_void_p]
    lib.nir_build_alu1.restype = ctypes.c_void_p
    lib.nir_build_alu2.argtypes = [ctypes.POINTER(NirBuilder), ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p]
    lib.nir_build_alu2.restype = ctypes.c_void_p
    lib.nir_build_alu3.argtypes = [ctypes.POINTER(NirBuilder), ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.nir_build_alu3.restype = ctypes.c_void_p
    lib.nir_build_alu4.argtypes = [ctypes.POINTER(NirBuilder), ctypes.c_uint32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
    lib.nir_build_alu4.restype = ctypes.c_void_p
    lib.nir_alu_instr_create.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.nir_alu_instr_create.restype = ctypes.c_void_p
    lib.nir_builder_alu_instr_finish_and_insert.argtypes = [ctypes.POINTER(NirBuilder), ctypes.c_void_p]
    lib.nir_builder_alu_instr_finish_and_insert.restype = ctypes.c_void_p

    lib.nir_push_if.argtypes = [ctypes.POINTER(NirBuilder), ctypes.c_void_p]
    lib.nir_push_if.restype = ctypes.c_void_p
    lib.nir_push_else.argtypes = [ctypes.POINTER(NirBuilder), ctypes.c_void_p]
    lib.nir_pop_if.argtypes = [ctypes.POINTER(NirBuilder), ctypes.c_void_p]
    lib.nir_push_loop.argtypes = [ctypes.POINTER(NirBuilder)]
    lib.nir_push_loop.restype = ctypes.c_void_p
    lib.nir_pop_loop.argtypes = [ctypes.POINTER(NirBuilder), ctypes.c_void_p]

    lib.nir_local_variable_create.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_char_p]
    lib.nir_local_variable_create.restype = ctypes.c_void_p

    # Optimization & lowering passes
    for fn in [
        "nir_lower_vars_to_ssa",
        "nir_lower_system_values",
        "nir_copy_prop",
        "nir_opt_constant_folding",
        "nir_opt_algebraic",
        "nir_opt_cse",
        "nir_opt_dce",
        "nir_opt_dead_cf",
        "nir_opt_loop_unroll",
    ]:
        f = getattr(lib, fn)
        f.argtypes = [ctypes.c_void_p]
        f.restype = ctypes.c_bool

    lib.nir_lower_compute_system_values.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.nir_lower_compute_system_values.restype = ctypes.c_bool
    lib.nir_validate_shader.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.nir_shader_gather_info.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.ralloc_free.argtypes = [ctypes.c_void_p]

    _INTR_INFOS = (NirIntrinsicInfo * 800).in_dll(lib, "nir_intrinsic_infos")
    _LIB = lib
    return lib

def _glsl_builtin_ptr(lib: ctypes.CDLL, name: str) -> int:
    return ctypes.addressof(ctypes.c_ubyte.in_dll(lib, f"glsl_type_builtin_{name}"))

def _set_src(src_addr: int, def_ptr: int):
    # struct nir_src: { uintptr_t _parent (0), list_head use_link (8..23), nir_def *ssa (24) }
    ctypes.c_uint64.from_address(src_addr + 24).value = def_ptr

def _set_intr_idx(intr_ptr: int, op: int, flag: int, val: int):
    slot = _INTR_INFOS[op].index_map[flag]
    assert slot > 0, f"intrinsic {op} has no index flag {flag}"
    # const_index is int32[8] at offset 76 of struct nir_intrinsic_instr
    ctypes.c_int32.from_address(intr_ptr + 76 + (slot - 1) * 4).value = val

# =============================================================================
# Compiled Kernel Output
# =============================================================================
@dataclasses.dataclass
class CompiledKernel:
    name: str
    sass: bytes
    num_gprs: int
    smem_size: int
    slm_size: int
    num_barriers: int
    local_size: tuple[int, int, int]
    num_instrs: int = 0
    asm: str = ""

# =============================================================================
# Standalone NIR Compute Kernel Builder -> Mesa NAK sm_120 SASS
# =============================================================================
class NIRKernel:
    def __init__(self, name: str, local_size: tuple[int, int, int] = (256, 1, 1),
                 smem_bytes: int = 0, sm: int = 120):
        self.lib = _load_mesa()
        self.name = name
        self.local_size = local_size
        self.sm = sm

        self._dev = NvDeviceInfo(sm=sm, max_warps_per_mp=48 if sm in (86, 87, 89, 120) else 64, cls_compute=0xCEC0)
        self._nak = self.lib.nak_compiler_create(ctypes.byref(self._dev))
        self._opts = self.lib.nak_nir_options(self._nak)

        self._b = self.lib.nir_builder_init_simple_shader(MESA_SHADER_COMPUTE, self._opts, name.encode())
        # shader->info.workgroup_size at offset 48 + 280 = 328
        wg = (ctypes.c_uint16 * 3).from_address(self._b.shader + 48 + 280)
        wg[0], wg[1], wg[2] = local_size[0], local_size[1], local_size[2]
        # shader->info.shared_size at offset 48 + 268 = 316
        ctypes.c_uint32.from_address(self._b.shader + 48 + 268).value = smem_bytes
        self._freed = False

    def _cleanup(self):
        if not self._freed:
            self._freed = True
            self.lib.ralloc_free(self._b.shader)
            self.lib.nak_compiler_destroy(self._nak)

    def __del__(self):
        try:
            self._cleanup()
        except Exception:
            pass

    def set_shared_size(self, smem_bytes: int):
        ctypes.c_uint32.from_address(self._b.shader + 48 + 268).value = smem_bytes

    # --- Constants ---
    def imm_u32(self, v: int) -> int:
        instr = self.lib.nir_load_const_instr_create(self._b.shader, 1, 32)
        ctypes.c_uint32.from_address(instr + 64).value = v & 0xFFFFFFFF
        self.lib.nir_builder_instr_insert(ctypes.byref(self._b), instr)
        return instr + 32  # &_def

    def imm_i32(self, v: int) -> int:
        return self.imm_u32(v & 0xFFFFFFFF)

    def imm_u64(self, v: int) -> int:
        instr = self.lib.nir_load_const_instr_create(self._b.shader, 1, 64)
        ctypes.c_uint64.from_address(instr + 64).value = v & 0xFFFFFFFFFFFFFFFF
        self.lib.nir_builder_instr_insert(ctypes.byref(self._b), instr)
        return instr + 32

    def imm_f32(self, v: float) -> int:
        instr = self.lib.nir_load_const_instr_create(self._b.shader, 1, 32)
        ctypes.c_float.from_address(instr + 64).value = float(v)
        self.lib.nir_builder_instr_insert(ctypes.byref(self._b), instr)
        return instr + 32

    def imm_u16(self, v: int) -> int:
        instr = self.lib.nir_load_const_instr_create(self._b.shader, 1, 16)
        ctypes.c_uint16.from_address(instr + 64).value = v & 0xFFFF
        self.lib.nir_builder_instr_insert(ctypes.byref(self._b), instr)
        return instr + 32

    def imm_bool(self, v: bool) -> int:
        instr = self.lib.nir_load_const_instr_create(self._b.shader, 1, 1)
        ctypes.c_uint8.from_address(instr + 64).value = 1 if v else 0
        self.lib.nir_builder_instr_insert(ctypes.byref(self._b), instr)
        return instr + 32

    # --- Vector helpers ---
    def channel(self, vec_def: int, comp: int) -> int:
        # Build single-component mov with swizzle[0] = comp
        bit_size = ctypes.c_uint8.from_address(vec_def + 29).value
        alu = self.lib.nir_alu_instr_create(self._b.shader, NIR_OP["mov"])
        # nir_alu_instr.src[0] is at offset 72 (size 48: nir_src 32 + swizzle[16])
        _set_src(alu + 72, vec_def)
        ctypes.c_uint8.from_address(alu + 72 + 32).value = comp
        self.lib.nir_def_init(alu, alu + 40, 1, bit_size)
        self.lib.nir_builder_instr_insert(ctypes.byref(self._b), alu)
        return alu + 40

    def vec(self, defs: list[int]) -> int:
        n = len(defs)
        if n == 2:
            return self.lib.nir_build_alu2(ctypes.byref(self._b), NIR_OP["vec2"], defs[0], defs[1])
        if n == 3:
            return self.lib.nir_build_alu3(ctypes.byref(self._b), NIR_OP["vec3"], defs[0], defs[1], defs[2])
        if n == 4:
            return self.lib.nir_build_alu4(ctypes.byref(self._b), NIR_OP["vec4"], defs[0], defs[1], defs[2], defs[3])
        raise ValueError(f"Unsupported vec size {n}")

    # --- ALU ops ---
    def alu1(self, op: str, a: int) -> int:
        return self.lib.nir_build_alu1(ctypes.byref(self._b), NIR_OP[op], a)

    def alu2(self, op: str, a: int, b: int) -> int:
        return self.lib.nir_build_alu2(ctypes.byref(self._b), NIR_OP[op], a, b)

    def alu3(self, op: str, a: int, b: int, c: int) -> int:
        return self.lib.nir_build_alu3(ctypes.byref(self._b), NIR_OP[op], a, b, c)

    def iadd(self, a: int, b: int) -> int: return self.alu2("iadd", a, b)
    def isub(self, a: int, b: int) -> int: return self.alu2("isub", a, b)
    def imul(self, a: int, b: int) -> int: return self.alu2("imul", a, b)
    def ishl(self, a: int, b: int) -> int: return self.alu2("ishl", a, b)
    def ushr(self, a: int, b: int) -> int: return self.alu2("ushr", a, b)
    def ishr(self, a: int, b: int) -> int: return self.alu2("ishr", a, b)
    def iand(self, a: int, b: int) -> int: return self.alu2("iand", a, b)
    def ior(self, a: int, b: int) -> int: return self.alu2("ior", a, b)
    def ixor(self, a: int, b: int) -> int: return self.alu2("ixor", a, b)
    def udiv(self, a: int, b: int) -> int: return self.alu2("udiv", a, b)
    def umod(self, a: int, b: int) -> int: return self.alu2("umod", a, b)
    def u2u64(self, a: int) -> int: return self.alu1("u2u64", a)
    def i2i64(self, a: int) -> int: return self.alu1("i2i64", a)
    def u2u32(self, a: int) -> int: return self.alu1("u2u32", a)
    def i2f32(self, a: int) -> int: return self.alu1("i2f32", a)
    def u2f32(self, a: int) -> int: return self.alu1("u2f32", a)
    def f2i32(self, a: int) -> int: return self.alu1("f2i32", a)
    def f2f16(self, a: int) -> int: return self.alu1("f2f16", a)
    def f2f32(self, a: int) -> int: return self.alu1("f2f32", a)
    def u2u16(self, a: int) -> int: return self.alu1("u2u16", a)
    def pack_half_2x16_split(self, lo_f32: int, hi_f32: int) -> int:
        return self.alu2("pack_half_2x16_split", lo_f32, hi_f32)
    def pack_32_2x16_split(self, lo_u16: int, hi_u16: int) -> int:
        return self.alu2("pack_32_2x16_split", lo_u16, hi_u16)
    def unpack_32_2x16_lo(self, v_u32: int) -> int:
        return self.alu1("unpack_32_2x16_split_x", v_u32)
    def unpack_32_2x16_hi(self, v_u32: int) -> int:
        return self.alu1("unpack_32_2x16_split_y", v_u32)
    def fadd(self, a: int, b: int) -> int: return self.alu2("fadd", a, b)
    def fsub(self, a: int, b: int) -> int: return self.alu2("fsub", a, b)
    def fmul(self, a: int, b: int) -> int: return self.alu2("fmul", a, b)
    def ffma(self, a: int, b: int, c: int) -> int: return self.alu3("ffma", a, b, c)
    def fdiv(self, a: int, b: int) -> int: return self.alu2("fdiv", a, b)
    def fmax(self, a: int, b: int) -> int: return self.alu2("fmax", a, b)
    def fmin(self, a: int, b: int) -> int: return self.alu2("fmin", a, b)
    def fneg(self, a: int) -> int: return self.alu1("fneg", a)
    def fabs(self, a: int) -> int: return self.alu1("fabs", a)
    def fsqrt(self, a: int) -> int: return self.alu1("fsqrt", a)
    def ult(self, a: int, b: int) -> int: return self.alu2("ult", a, b)
    def ilt(self, a: int, b: int) -> int: return self.alu2("ilt", a, b)
    def uge(self, a: int, b: int) -> int: return self.alu2("uge", a, b)
    def ige(self, a: int, b: int) -> int: return self.alu2("ige", a, b)
    def ieq(self, a: int, b: int) -> int: return self.alu2("ieq", a, b)
    def ine(self, a: int, b: int) -> int: return self.alu2("ine", a, b)
    def flt(self, a: int, b: int) -> int: return self.alu2("flt", a, b)
    def fge(self, a: int, b: int) -> int: return self.alu2("fge", a, b)
    def bcsel(self, cond: int, a: int, b: int) -> int: return self.alu3("bcsel", cond, a, b)

    # --- Intrinsics ---
    def _intr(self, op: int, srcs: list[int], num_comp: int = 0, bit_size: int = 0,
              indices: Optional[dict[int, int]] = None) -> int:
        instr = self.lib.nir_intrinsic_instr_create(self._b.shader, op)
        if num_comp > 0:
            if _INTR_INFOS[op].dest_components == 0:
                ctypes.c_uint8.from_address(instr + 72).value = num_comp
            self.lib.nir_def_init(instr, instr + 40, num_comp, bit_size)
        elif srcs and op in (INTR_STORE_GLOBAL, INTR_STORE_SHARED, INTR_STORE_DEREF):
            val_comp = ctypes.c_uint8.from_address(srcs[0] + 28).value
            ctypes.c_uint8.from_address(instr + 72).value = val_comp
        for i, s in enumerate(srcs):
            _set_src(instr + 120 + i * 32, s)
        if indices:
            for flag, val in indices.items():
                _set_intr_idx(instr, op, flag, val)
        self.lib.nir_builder_instr_insert(ctypes.byref(self._b), instr)
        return (instr + 40) if num_comp > 0 else 0

    def workgroup_id(self) -> int:
        return self._intr(INTR_LOAD_WORKGROUP_ID, [], 3, 32)

    def local_invocation_id(self) -> int:
        return self._intr(INTR_LOAD_LOCAL_INVOC_ID, [], 3, 32)

    def global_invocation_id(self) -> int:
        return self._intr(INTR_LOAD_GLOBAL_INVOC_ID, [], 3, 32)

    def num_workgroups(self) -> int:
        return self._intr(INTR_LOAD_NUM_WORKGROUPS, [], 3, 32)

    def local_invocation_index(self) -> int:
        return self._intr(INTR_LOAD_LOCAL_INVOC_INDEX, [], 1, 32)

    def subgroup_id(self) -> int:
        return self._intr(INTR_LOAD_SUBGROUP_ID, [], 1, 32)

    def subgroup_invocation(self) -> int:
        return self._intr(INTR_LOAD_SUBGROUP_INVOC, [], 1, 32)

    # Blackwell sm_120 Tensor Core warp-level MMA:
    #   D[16x8 f32] = A[16x16 f16] * B[16x8 f16] + C[16x8 f32]
    #   a_u32x4: 4 packed u32 (8 FP16) per lane
    #   b_u32x2: 2 packed u32 (4 FP16) per lane
    #   c_f32x4: 4 f32 accumulators per lane -> returns d_f32x4 (4 f32)
    def hmma_m16n8k16_f32(self, a_u32x4: int, b_u32x2: int, c_f32x4: int) -> int:
        return self._intr(
            INTR_CMAT_MULADD_NV,
            [a_u32x4, b_u32x2, c_f32x4],
            num_comp=4,
            bit_size=32,
            indices={IDX_FLAGS: CMAT_FLAGS_M16N8K16_F16},
        )

    #   D[16x8 f16] = A[16x16 f16] * B[16x8 f16] + C[16x8 f16]
    #   c_f16x4: 4 f16 accumulators per lane -> returns d_f16x4 (4 f16, 2 GPRs)
    def hmma_m16n8k16_f16(self, a_u32x4: int, b_u32x2: int, c_f16x4: int) -> int:
        return self._intr(
            INTR_CMAT_MULADD_NV,
            [a_u32x4, b_u32x2, c_f16x4],
            num_comp=4,
            bit_size=16,
            indices={IDX_FLAGS: CMAT_FLAGS_M16N8K16_F16},
        )

    #   D[16x8 i32] = A[16x32 i8] * B[32x8 i8] + C[16x8 i32] (2x FP16->FP16 throughput!)
    #   a_u32x4: 16 packed i8/lane, b_u32x2: 8 packed i8/lane, c_i32x4: 4 i32/lane
    def imma_m16n8k32_i8(self, a_u32x4: int, b_u32x2: int, c_i32x4: int) -> int:
        return self._intr(
            INTR_CMAT_MULADD_NV,
            [a_u32x4, b_u32x2, c_i32x4],
            num_comp=4,
            bit_size=32,
            indices={IDX_FLAGS: CMAT_FLAGS_M16N8K32_I8},
        )

    #   D[16x8 u32] = A[16x32 u8] * B[32x8 u8] + C[16x8 u32]
    def imma_m16n8k32_u8(self, a_u32x4: int, b_u32x2: int, c_u32x4: int) -> int:
        return self._intr(
            INTR_CMAT_MULADD_NV,
            [a_u32x4, b_u32x2, c_u32x4],
            num_comp=4,
            bit_size=32,
            indices={IDX_FLAGS: CMAT_FLAGS_M16N8K32_U8},
        )

    # Constant Buffer 0 kernel arguments (ldc_nv: cbuf=0, byte_offset)
    def load_cbuf0(self, byte_offset: int, bit_size: int = 32, num_comp: int = 1) -> int:
        align = max(4, (bit_size // 8) * num_comp)
        return self._intr(
            INTR_LDC_NV,
            [self.imm_u32(0), self.imm_u32(byte_offset)],
            num_comp=num_comp,
            bit_size=bit_size,
            indices={
                IDX_ACCESS: 0,
                IDX_ALIGN_MUL: align,
                IDX_ALIGN_OFFSET: byte_offset % align,
            },
        )

    def load_arg_u64(self, byte_offset: int) -> int:
        return self.load_cbuf0(byte_offset, bit_size=64, num_comp=1)

    def load_arg_u32(self, byte_offset: int) -> int:
        return self.load_cbuf0(byte_offset, bit_size=32, num_comp=1)

    def load_arg_f32(self, byte_offset: int) -> int:
        return self.load_cbuf0(byte_offset, bit_size=32, num_comp=1)

    # Global memory (64-bit GPU VA)
    def load_global(self, addr_u64: int, num_comp: int = 1, bit_size: int = 32,
                    align: int = 0, access: int = 0) -> int:
        al = align or ((bit_size // 8) * num_comp)
        idx = {IDX_ALIGN_MUL: al, IDX_ALIGN_OFFSET: 0}
        if access:
            idx[IDX_ACCESS] = access
        return self._intr(
            INTR_LOAD_GLOBAL,
            [addr_u64],
            num_comp=num_comp,
            bit_size=bit_size,
            indices=idx,
        )

    def store_global(self, addr_u64: int, val: int, align: int = 0, access: int = 0):
        nc = ctypes.c_uint8.from_address(val + 28).value
        bs = ctypes.c_uint8.from_address(val + 29).value
        al = align or ((bs // 8) * nc)
        idx = {
            IDX_WRITE_MASK: (1 << nc) - 1,
            IDX_ALIGN_MUL: al,
            IDX_ALIGN_OFFSET: 0,
        }
        if access:
            idx[IDX_ACCESS] = access
        self._intr(
            INTR_STORE_GLOBAL,
            [val, addr_u64],
            indices=idx,
        )

    def global_atomic(self, addr_u64: int, val: int, atomic_op: int, bit_size: int = 32) -> int:
        return self._intr(
            INTR_GLOBAL_ATOMIC,
            [addr_u64, val],
            num_comp=1,
            bit_size=bit_size,
            indices={IDX_ATOMIC_OP: atomic_op},
        )

    def global_atomic_add(self, addr_u64: int, val_u32: int) -> int:
        return self.global_atomic(addr_u64, val_u32, ATOMIC_OP_IADD, 32)

    def global_atomic_fadd(self, addr_u64: int, val_f32: int) -> int:
        return self.global_atomic(addr_u64, val_f32, ATOMIC_OP_FADD, 32)

    def global_atomic_fmin(self, addr_u64: int, val_f32: int) -> int:
        return self.global_atomic(addr_u64, val_f32, ATOMIC_OP_FMIN, 32)

    def global_atomic_fmax(self, addr_u64: int, val_f32: int) -> int:
        return self.global_atomic(addr_u64, val_f32, ATOMIC_OP_FMAX, 32)

    def shared_atomic(self, byte_off_u32: int, val: int, atomic_op: int, base: int = 0, bit_size: int = 32) -> int:
        return self._intr(
            INTR_SHARED_ATOMIC,
            [byte_off_u32, val],
            num_comp=1,
            bit_size=bit_size,
            indices={IDX_BASE: base, IDX_ATOMIC_OP: atomic_op},
        )

    def shared_atomic_add(self, byte_off_u32: int, val_u32: int, base: int = 0) -> int:
        return self.shared_atomic(byte_off_u32, val_u32, ATOMIC_OP_IADD, base=base, bit_size=32)

    # Shared memory (32-bit byte offset inside workgroup shared memory)
    def load_shared(self, byte_off_u32: int, num_comp: int = 1, bit_size: int = 32, base: int = 0, align: int = 0) -> int:
        al = align or ((bit_size // 8) * num_comp)
        return self._intr(
            INTR_LOAD_SHARED,
            [byte_off_u32],
            num_comp=num_comp,
            bit_size=bit_size,
            indices={IDX_BASE: base, IDX_ALIGN_MUL: al, IDX_ALIGN_OFFSET: 0},
        )

    def store_shared(self, byte_off_u32: int, val: int, base: int = 0, align: int = 0):
        nc = ctypes.c_uint8.from_address(val + 28).value
        bs = ctypes.c_uint8.from_address(val + 29).value
        al = align or ((bs // 8) * nc)
        self._intr(
            INTR_STORE_SHARED,
            [val, byte_off_u32],
            indices={
                IDX_BASE: base,
                IDX_WRITE_MASK: (1 << nc) - 1,
                IDX_ALIGN_MUL: al,
                IDX_ALIGN_OFFSET: 0,
            },
        )

    def barrier(self, gpu_membar: bool = False):
        if gpu_membar:
            self._intr(
                INTR_BARRIER,
                [],
                indices={
                    IDX_EXECUTION_SCOPE: SCOPE_WORKGROUP,
                    IDX_MEMORY_SCOPE: SCOPE_WORKGROUP,
                    IDX_MEMORY_SEMANTICS: NIR_MEMORY_ACQ_REL,
                    IDX_MEMORY_MODES: NIR_VAR_MEM_SHARED,
                },
            )
        else:
            # Pure CTA execution + shared-memory barrier (bar.sync without GPU-wide membar)
            self._intr(
                INTR_BARRIER,
                [],
                indices={
                    IDX_EXECUTION_SCOPE: SCOPE_WORKGROUP,
                    IDX_MEMORY_SCOPE: 0,
                    IDX_MEMORY_SEMANTICS: 0,
                    IDX_MEMORY_MODES: 0,
                },
            )

    # Mutable local variables (lowered to SSA phi nodes by nir_lower_vars_to_ssa)
    # Supports scalar types ("float", "uint", "int", "uint64_t", "bool") and
    # vector types ("vec2", "vec3", "vec4", "uvec2", "uvec3", "uvec4").
    def var(self, glsl_type_name: str, name: str = "v") -> tuple[int, int, int, int]:
        gtype = _glsl_builtin_ptr(self.lib, glsl_type_name)
        var_ptr = self.lib.nir_local_variable_create(self._b.impl, gtype, name.encode())
        if "64" in glsl_type_name:
            bits = 64
        elif "16" in glsl_type_name:
            bits = 16
        elif glsl_type_name == "bool":
            bits = 1
        else:
            bits = 32
        if glsl_type_name.endswith("vec4"):
            ncomp = 4
        elif glsl_type_name.endswith("vec3"):
            ncomp = 3
        elif glsl_type_name.endswith("vec2"):
            ncomp = 2
        else:
            ncomp = 1
        return (var_ptr, gtype, bits, ncomp)

    def _deref_var(self, v: tuple[int, int, int, int]) -> int:
        var_ptr, gtype, _, _ = v
        d = self.lib.nir_deref_instr_create(self._b.shader, NIR_DEREF_TYPE_VAR)
        ctypes.c_uint32.from_address(d + 36).value = NIR_VAR_FUNCTION_TEMP
        ctypes.c_uint64.from_address(d + 40).value = gtype
        ctypes.c_uint64.from_address(d + 48).value = var_ptr
        self.lib.nir_def_init(d, d + 120, 1, 32)
        self.lib.nir_builder_instr_insert(ctypes.byref(self._b), d)
        return d + 120

    def var_load(self, v: tuple[int, int, int, int]) -> int:
        deref = self._deref_var(v)
        return self._intr(INTR_LOAD_DEREF, [deref], num_comp=v[3], bit_size=v[2])

    def var_store(self, v: tuple[int, int, int, int], val: int):
        deref = self._deref_var(v)
        ncomp = v[3]
        instr = self.lib.nir_intrinsic_instr_create(self._b.shader, INTR_STORE_DEREF)
        ctypes.c_uint8.from_address(instr + 72).value = ncomp
        _set_src(instr + 120, deref)
        _set_src(instr + 152, val)
        _set_intr_idx(instr, INTR_STORE_DEREF, IDX_WRITE_MASK, (1 << ncomp) - 1)
        self.lib.nir_builder_instr_insert(ctypes.byref(self._b), instr)

    # Structured control flow
    @contextmanager
    def if_(self, cond_def: int):
        nif = self.lib.nir_push_if(ctypes.byref(self._b), cond_def)
        try:
            yield nif
        finally:
            self.lib.nir_pop_if(ctypes.byref(self._b), nif)

    @contextmanager
    def loop(self):
        lp = self.lib.nir_push_loop(ctypes.byref(self._b))
        try:
            yield lp
        finally:
            self.lib.nir_pop_loop(ctypes.byref(self._b), lp)

    def break_(self):
        j = self.lib.nir_jump_instr_create(self._b.shader, NIR_JUMP_BREAK)
        self.lib.nir_builder_instr_insert(ctypes.byref(self._b), j)

    # Compile to native sm_120 SASS via Mesa NIR + NAK
    def compile(self, dump_asm: bool = False) -> CompiledKernel:
        sh = self._b.shader
        self.lib.nir_lower_vars_to_ssa(sh)
        self.lib.nir_lower_system_values(sh)
        cs_opts = NirLowerComputeSysvalsOpts()
        self.lib.nir_lower_compute_system_values(sh, ctypes.byref(cs_opts))
        for _ in range(3):
            self.lib.nir_copy_prop(sh)
            self.lib.nir_opt_constant_folding(sh)
            self.lib.nir_opt_algebraic(sh)
            self.lib.nir_opt_cse(sh)
            self.lib.nir_opt_dce(sh)
            self.lib.nir_opt_dead_cf(sh)

        self.lib.nir_shader_gather_info(sh, self._b.impl)
        self.lib.nak_preprocess_nir(sh, self._nak)
        sb = self.lib.nak_compile_shader(sh, bool(dump_asm), self._nak, 0, None)
        if not sb:
            raise RuntimeError(f"nak_compile_shader failed for {self.name}")

        info = sb.contents.info
        sass = ctypes.string_at(sb.contents.code, sb.contents.code_size)
        asm = sb.contents.asm_str.decode("utf-8", "replace") if (dump_asm and sb.contents.asm_str) else ""
        res = CompiledKernel(
            name=self.name,
            sass=sass,
            num_gprs=int(info.num_gprs),
            smem_size=int(info.cs.smem_size),
            slm_size=int(info.slm_size),
            num_barriers=max(1, int(info.num_control_barriers)),
            local_size=(int(info.cs.local_size[0]), int(info.cs.local_size[1]), int(info.cs.local_size[2])),
            num_instrs=int(info.num_instrs),
            asm=asm,
        )
        self.lib.nak_shader_bin_destroy(sb)
        self._cleanup()
        return res


# =============================================================================
# Standalone GLSL 450 -> SPIR-V (glslc) -> NIR -> Mesa NAK sm_120 Compiler
# =============================================================================
_SPV_OP_NAME = 5
_SPV_OP_EXECUTION_MODE = 16
_SPV_OP_TYPE_VOID = 19
_SPV_OP_TYPE_BOOL = 20
_SPV_OP_TYPE_INT = 21
_SPV_OP_TYPE_FLOAT = 22
_SPV_OP_TYPE_VECTOR = 23
_SPV_OP_TYPE_ARRAY = 28
_SPV_OP_TYPE_RUNTIME_ARRAY = 29
_SPV_OP_TYPE_STRUCT = 30
_SPV_OP_TYPE_POINTER = 32
_SPV_OP_CONSTANT_TRUE = 41
_SPV_OP_CONSTANT_FALSE = 42
_SPV_OP_CONSTANT = 43
_SPV_OP_CONSTANT_COMPOSITE = 44
_SPV_OP_FUNCTION = 54
_SPV_OP_FUNCTION_END = 56
_SPV_OP_VARIABLE = 59
_SPV_OP_LOAD = 61
_SPV_OP_STORE = 62
_SPV_OP_ACCESS_CHAIN = 65
_SPV_OP_DECORATE = 71
_SPV_OP_MEMBER_DECORATE = 72
_SPV_OP_COMPOSITE_EXTRACT = 81
_SPV_OP_CONVERT_F_TO_S = 110
_SPV_OP_CONVERT_S_TO_F = 111
_SPV_OP_CONVERT_U_TO_F = 112
_SPV_OP_UCONVERT = 113
_SPV_OP_SCONVERT = 114
_SPV_OP_BITCAST = 124
_SPV_OP_SNEGATE = 126
_SPV_OP_FNEGATE = 127
_SPV_OP_IADD = 128
_SPV_OP_FADD = 129
_SPV_OP_ISUB = 130
_SPV_OP_FSUB = 131
_SPV_OP_IMUL = 132
_SPV_OP_FMUL = 133
_SPV_OP_UDIV = 134
_SPV_OP_SDIV = 135
_SPV_OP_FDIV = 136
_SPV_OP_UMOD = 137
_SPV_OP_IEXT = 12
_SPV_OP_SHIFT_RIGHT_LOGICAL = 194
_SPV_OP_SHIFT_RIGHT_ARITH = 195
_SPV_OP_SHIFT_LEFT_LOGICAL = 196
_SPV_OP_BITWISE_OR = 197
_SPV_OP_BITWISE_XOR = 198
_SPV_OP_BITWISE_AND = 199
_SPV_OP_IEQUAL = 170
_SPV_OP_INOT_EQUAL = 171
_SPV_OP_UGREATER_THAN = 172
_SPV_OP_SGREATER_THAN = 173
_SPV_OP_UGREATER_EQUAL = 174
_SPV_OP_SGREATER_EQUAL = 175
_SPV_OP_ULESS_THAN = 176
_SPV_OP_SLESS_THAN = 177
_SPV_OP_ULESS_EQUAL = 178
_SPV_OP_SLESS_EQUAL = 179
_SPV_OP_FORD_LESS_THAN = 184
_SPV_OP_FORD_GREATER_THAN = 186
_SPV_OP_FORD_LESS_EQUAL = 188
_SPV_OP_FORD_GREATER_EQUAL = 190
_SPV_OP_SELECT = 169
_SPV_OP_CONTROL_BARRIER = 224
_SPV_OP_LABEL = 248
_SPV_OP_BRANCH = 249
_SPV_OP_BRANCH_CONDITIONAL = 250
_SPV_OP_RETURN = 253
_SPV_OP_SELECTION_MERGE = 247

_SPV_SC_WORKGROUP = 4
_SPV_SC_INPUT = 1
_SPV_SC_FUNCTION = 7
_SPV_SC_PUSH_CONSTANT = 9
_SPV_SC_PHYS_STORAGE_BUFFER = 5349

_SPV_BUILTIN_WORKGROUP_ID = 26
_SPV_BUILTIN_LOCAL_INVOC_ID = 27
_SPV_BUILTIN_GLOBAL_INVOC_ID = 28
_SPV_BUILTIN_NUM_WORKGROUPS = 24

def compile_glsl(glsl_src: str, name: str = "glsl_kernel",
                 dump_asm: bool = False, glslc_path: str = "/opt/homebrew/bin/glslc") -> CompiledKernel:
    """
    Compile a GLSL 450 compute shader (using GL_EXT_buffer_reference 64-bit GPU pointers
    passed in `layout(push_constant) uniform Args { ... }`, mapped to cbuf0 offset 0)
    natively on macOS ARM64 to NVIDIA Blackwell sm_120 SASS via `glslc` + Mesa NAK.
    """
    with tempfile.NamedTemporaryFile("w", suffix=".comp", delete=False) as tf:
        tf.write(glsl_src)
        src_path = tf.name
    spv_path = src_path + ".spv"
    try:
        proc = subprocess.run(
            [glslc_path, "--target-env=vulkan1.2", "-O0", "-fshader-stage=compute", src_path, "-o", spv_path],
            capture_output=True, text=True,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"glslc failed:\n{proc.stderr}")
        with open(spv_path, "rb") as f:
            spv_bytes = f.read()
    finally:
        for p in (src_path, spv_path):
            if os.path.exists(p):
                os.unlink(p)

    return compile_spirv(spv_bytes, name=name, dump_asm=dump_asm)


def compile_spirv(spv_bytes: bytes, name: str = "spv_kernel", dump_asm: bool = False) -> CompiledKernel:
    """Translate compute SPIR-V binary into Mesa NIR and compile to sm_120 SASS via NAK."""
    words = struct.unpack(f"<{len(spv_bytes)//4}I", spv_bytes)
    assert words[0] == 0x07230203, "Invalid SPIR-V magic"

    insts = []
    i = 5
    while i < len(words):
        wc = words[i] >> 16
        op = words[i] & 0xFFFF
        insts.append((op, words[i+1:i+wc]))
        i += wc

    local_size = (1, 1, 1)
    types: dict[int, tuple] = {}
    consts: dict[int, tuple] = {}
    decos: dict[int, dict[int, list[int]]] = {}
    mdecos: dict[tuple[int, int], dict[int, list[int]]] = {}
    vars_info: dict[int, tuple[int, int]] = {}  # id -> (ptr_type_id, storage_class)

    # Pass 1: metadata, types, constants, module-scope variables
    fn_start = len(insts)
    for idx, (op, args) in enumerate(insts):
        if op == _SPV_OP_EXECUTION_MODE and args[1] == 17:  # LocalSize
            local_size = (args[2], args[3], args[4])
        elif op == _SPV_OP_DECORATE:
            decos.setdefault(args[0], {})[args[1]] = list(args[2:])
        elif op == _SPV_OP_MEMBER_DECORATE:
            mdecos.setdefault((args[0], args[1]), {})[args[2]] = list(args[3:])
        elif op == _SPV_OP_TYPE_VOID:
            types[args[0]] = ("void",)
        elif op == _SPV_OP_TYPE_BOOL:
            types[args[0]] = ("bool",)
        elif op == _SPV_OP_TYPE_INT:
            types[args[0]] = ("int", args[1], args[2])
        elif op == _SPV_OP_TYPE_FLOAT:
            types[args[0]] = ("float", args[1])
        elif op == _SPV_OP_TYPE_VECTOR:
            types[args[0]] = ("vec", args[1], args[2])
        elif op == _SPV_OP_TYPE_ARRAY:
            types[args[0]] = ("arr", args[1], args[2])
        elif op == _SPV_OP_TYPE_RUNTIME_ARRAY:
            types[args[0]] = ("rarr", args[1])
        elif op == _SPV_OP_TYPE_STRUCT:
            types[args[0]] = ("struct", list(args[1:]))
        elif op == _SPV_OP_TYPE_POINTER:
            types[args[0]] = ("ptr", args[1], args[2])
        elif op == _SPV_OP_CONSTANT_TRUE:
            consts[args[1]] = (args[0], True)
        elif op == _SPV_OP_CONSTANT_FALSE:
            consts[args[1]] = (args[0], False)
        elif op == _SPV_OP_CONSTANT:
            t = types[args[0]]
            if t[0] == "int" and t[1] == 64:
                val = args[2] | (args[3] << 32)
            elif t[0] == "float" and t[1] == 32:
                val = struct.unpack("<f", struct.pack("<I", args[2]))[0]
            else:
                val = args[2]
            consts[args[1]] = (args[0], val)
        elif op == _SPV_OP_VARIABLE and idx < fn_start:
            vars_info[args[1]] = (args[0], args[2])
        elif op == _SPV_OP_FUNCTION:
            fn_start = idx
            break

    def type_size(tid: int) -> int:
        t = types[tid]
        if t[0] in ("int", "float"):
            return t[1] // 8
        if t[0] == "vec":
            return type_size(t[1]) * t[2]
        if t[0] == "ptr" and t[1] == _SPV_SC_PHYS_STORAGE_BUFFER:
            return 8
        if t[0] == "arr":
            stride = decos.get(tid, {}).get(6, [type_size(t[1])])[0]
            return stride * consts[t[2]][1]
        if t[0] == "struct":
            sz = 0
            for mi, mt in enumerate(t[1]):
                off = mdecos.get((tid, mi), {}).get(35, [sz])[0]
                sz = max(sz, off + type_size(mt))
            return sz
        return 4

    def array_stride(tid: int) -> int:
        if 6 in decos.get(tid, {}):
            return decos[tid][6][0]
        return type_size(types[tid][1])

    # Allocate workgroup shared memory offsets
    smem_off = 0
    smem_vars: dict[int, int] = {}
    for vid, (ptid, sc) in vars_info.items():
        if sc == _SPV_SC_WORKGROUP:
            pointee = types[ptid][2]
            smem_off = (smem_off + 15) & ~15
            smem_vars[vid] = smem_off
            smem_off += type_size(pointee)

    k = NIRKernel(name=name, local_size=local_size, smem_bytes=smem_off)

    # Parse basic blocks of the single entry function
    blocks: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
    block_order: list[int] = []
    cur_blk = None
    for op, args in insts[fn_start:]:
        if op == _SPV_OP_FUNCTION_END:
            break
        if op == _SPV_OP_LABEL:
            cur_blk = args[0]
            blocks[cur_blk] = []
            block_order.append(cur_blk)
        elif cur_blk is not None:
            blocks[cur_blk].append((op, args))

    # Value environment: id -> either SSA nir_def (int) or pointer descriptor tuple
    # Pointer descriptors:
    #   ("push", byte_off_int, pointee_tid)
    #   ("phys", addr_u64_def, pointee_tid)
    #   ("shared", off_u32_def, pointee_tid)
    #   ("builtin", builtin_id, comp_or_None)
    #   ("local", nir_var_tuple, pointee_tid)
    env: dict[int, object] = {}

    def get_val(vid: int) -> int:
        if vid in env and isinstance(env[vid], int):
            return env[vid]
        if vid in consts:
            tid, v = consts[vid]
            t = types[tid]
            if t[0] == "bool":
                d = k.imm_bool(bool(v))
            elif t[0] == "float":
                d = k.imm_f32(float(v))
            elif t[0] == "int" and t[1] == 64:
                d = k.imm_u64(int(v))
            else:
                d = k.imm_u32(int(v))
            env[vid] = d
            return d
        raise KeyError(f"Unknown SPIR-V value id %{vid}")

    def init_module_vars():
        for vid, (ptid, sc) in vars_info.items():
            pointee = types[ptid][2]
            if sc == _SPV_SC_PUSH_CONSTANT:
                env[vid] = ("push", 0, pointee)
            elif sc == _SPV_SC_WORKGROUP:
                env[vid] = ("shared", k.imm_u32(smem_vars[vid]), pointee)
            elif sc == _SPV_SC_INPUT:
                bi = decos.get(vid, {}).get(11, [-1])[0]
                env[vid] = ("builtin", bi, None)

    def emit_chain(base_ptr, indices: list[int]):
        kind, addr, cur_tid = base_ptr
        if kind == "builtin":
            assert len(indices) == 1
            return ("builtin", addr, consts[indices[0]][1])
        for idx_id in indices:
            t = types[cur_tid]
            if t[0] == "struct":
                mi = consts[idx_id][1]
                off = mdecos.get((cur_tid, mi), {}).get(35, [0])[0]
                cur_tid = t[1][mi]
                if kind == "push":
                    addr = addr + off
                elif kind == "phys" and off:
                    addr = k.iadd(addr, k.imm_u64(off))
                elif kind == "shared" and off:
                    addr = k.iadd(addr, k.imm_u32(off))
            elif t[0] in ("arr", "rarr"):
                stride = array_stride(cur_tid)
                cur_tid = t[1]
                iv = get_val(idx_id)
                if kind == "phys":
                    iv64 = k.u2u64(iv) if ctypes.c_uint8.from_address(iv + 29).value == 32 else iv
                    byte_off = k.imul(iv64, k.imm_u64(stride))
                    addr = k.iadd(addr, byte_off)
                elif kind == "shared":
                    addr = k.iadd(addr, k.imul(iv, k.imm_u32(stride)))
        return (kind, addr, cur_tid)

    # Structured block emission supporting OpSelectionMerge (if / early-return guard)
    emitted: set[int] = set()

    def emit_block(bid: int, stop_at: Optional[int] = None):
        while bid is not None and bid != stop_at and bid not in emitted:
            emitted.add(bid)
            merge_blk = None
            binsts = blocks[bid]
            for op, args in binsts:
                if op == _SPV_OP_VARIABLE:
                    ptid, sc = args[0], args[2]
                    if sc == _SPV_SC_FUNCTION:
                        pt = types[ptid][2]
                        t = types[pt]
                        gname = "float" if t[0] == "float" else ("uint64_t" if (t[0] == "int" and t[1] == 64) else ("bool" if t[0] == "bool" else "uint"))
                        env[args[1]] = ("local", k.var(gname, f"v{args[1]}"), pt)
                elif op == _SPV_OP_ACCESS_CHAIN:
                    env[args[1]] = emit_chain(env[args[2]], list(args[3:]))
                elif op == _SPV_OP_LOAD:
                    rtid, rid, pid = args[0], args[1], args[2]
                    p = env[pid]
                    kind, addr, _ = p
                    rt = types[rtid]
                    if kind == "builtin":
                        bi, comp = p[1], p[2]
                        if bi == _SPV_BUILTIN_GLOBAL_INVOC_ID:
                            v = k.global_invocation_id()
                        elif bi == _SPV_BUILTIN_LOCAL_INVOC_ID:
                            v = k.local_invocation_id()
                        elif bi == _SPV_BUILTIN_WORKGROUP_ID:
                            v = k.workgroup_id()
                        elif bi == _SPV_BUILTIN_NUM_WORKGROUPS:
                            v = k.num_workgroups()
                        else:
                            raise NotImplementedError(f"Unsupported SPIR-V BuiltIn {bi}")
                        env[rid] = k.channel(v, comp) if comp is not None else v
                    elif kind == "push":
                        if rt[0] == "ptr" and rt[1] == _SPV_SC_PHYS_STORAGE_BUFFER:
                            addr_u64 = k.load_arg_u64(addr)
                            env[rid] = ("phys", addr_u64, rt[2])
                        else:
                            bs = 64 if (rt[0] == "int" and rt[1] == 64) else 32
                            nc = rt[2] if rt[0] == "vec" else 1
                            env[rid] = k.load_cbuf0(addr, bit_size=bs, num_comp=nc)
                    elif kind == "phys":
                        nc = rt[2] if rt[0] == "vec" else 1
                        bs = 64 if (rt[0] == "int" and rt[1] == 64) else 32
                        env[rid] = k.load_global(addr, num_comp=nc, bit_size=bs)
                    elif kind == "shared":
                        nc = rt[2] if rt[0] == "vec" else 1
                        env[rid] = k.load_shared(addr, num_comp=nc, bit_size=32)
                    elif kind == "local":
                        env[rid] = k.var_load(addr)
                elif op == _SPV_OP_STORE:
                    pid, vid = args[0], args[1]
                    p = env[pid]
                    val = get_val(vid)
                    if p[0] == "phys":
                        k.store_global(p[1], val)
                    elif p[0] == "shared":
                        k.store_shared(p[1], val)
                    elif p[0] == "local":
                        k.var_store(p[1], val)
                elif op == _SPV_OP_COMPOSITE_EXTRACT:
                    env[args[1]] = k.channel(get_val(args[2]), args[3])
                elif op == _SPV_OP_UCONVERT:
                    rt = types[args[0]]
                    env[args[1]] = k.u2u64(get_val(args[2])) if rt[1] == 64 else k.u2u32(get_val(args[2]))
                elif op == _SPV_OP_SCONVERT:
                    rt = types[args[0]]
                    env[args[1]] = k.i2i64(get_val(args[2])) if rt[1] == 64 else k.u2u32(get_val(args[2]))
                elif op == _SPV_OP_CONVERT_S_TO_F:
                    env[args[1]] = k.i2f32(get_val(args[2]))
                elif op == _SPV_OP_CONVERT_U_TO_F:
                    env[args[1]] = k.u2f32(get_val(args[2]))
                elif op == _SPV_OP_CONVERT_F_TO_S:
                    env[args[1]] = k.f2i32(get_val(args[2]))
                elif op == _SPV_OP_BITCAST:
                    env[args[1]] = get_val(args[2])
                elif op == _SPV_OP_FNEGATE:
                    env[args[1]] = k.fneg(get_val(args[2]))
                elif op == _SPV_OP_SNEGATE:
                    env[args[1]] = k.alu1("ineg", get_val(args[2]))
                elif op in (
                    _SPV_OP_IADD, _SPV_OP_FADD, _SPV_OP_ISUB, _SPV_OP_FSUB,
                    _SPV_OP_IMUL, _SPV_OP_FMUL, _SPV_OP_UDIV, _SPV_OP_SDIV,
                    _SPV_OP_FDIV, _SPV_OP_UMOD, _SPV_OP_SHIFT_LEFT_LOGICAL,
                    _SPV_OP_SHIFT_RIGHT_LOGICAL, _SPV_OP_SHIFT_RIGHT_ARITH,
                    _SPV_OP_BITWISE_AND, _SPV_OP_BITWISE_OR, _SPV_OP_BITWISE_XOR,
                    _SPV_OP_IEQUAL, _SPV_OP_INOT_EQUAL,
                    _SPV_OP_ULESS_THAN, _SPV_OP_SLESS_THAN,
                    _SPV_OP_UGREATER_EQUAL, _SPV_OP_SGREATER_EQUAL,
                    _SPV_OP_UGREATER_THAN, _SPV_OP_SGREATER_THAN,
                    _SPV_OP_ULESS_EQUAL, _SPV_OP_SLESS_EQUAL,
                    _SPV_OP_FORD_LESS_THAN, _SPV_OP_FORD_GREATER_EQUAL,
                    _SPV_OP_FORD_GREATER_THAN, _SPV_OP_FORD_LESS_EQUAL,
                ):
                    a, b = get_val(args[2]), get_val(args[3])
                    op_map = {
                        _SPV_OP_IADD: ("iadd", False), _SPV_OP_FADD: ("fadd", False),
                        _SPV_OP_ISUB: ("isub", False), _SPV_OP_FSUB: ("fsub", False),
                        _SPV_OP_IMUL: ("imul", False), _SPV_OP_FMUL: ("fmul", False),
                        _SPV_OP_UDIV: ("udiv", False), _SPV_OP_SDIV: ("idiv", False),
                        _SPV_OP_FDIV: ("fdiv", False), _SPV_OP_UMOD: ("umod", False),
                        _SPV_OP_SHIFT_LEFT_LOGICAL: ("ishl", False),
                        _SPV_OP_SHIFT_RIGHT_LOGICAL: ("ushr", False),
                        _SPV_OP_SHIFT_RIGHT_ARITH: ("ishr", False),
                        _SPV_OP_BITWISE_AND: ("iand", False),
                        _SPV_OP_BITWISE_OR: ("ior", False),
                        _SPV_OP_BITWISE_XOR: ("ixor", False),
                        _SPV_OP_IEQUAL: ("ieq", False), _SPV_OP_INOT_EQUAL: ("ine", False),
                        _SPV_OP_ULESS_THAN: ("ult", False), _SPV_OP_SLESS_THAN: ("ilt", False),
                        _SPV_OP_UGREATER_EQUAL: ("uge", False), _SPV_OP_SGREATER_EQUAL: ("ige", False),
                        _SPV_OP_UGREATER_THAN: ("ult", True), _SPV_OP_SGREATER_THAN: ("ilt", True),
                        _SPV_OP_ULESS_EQUAL: ("uge", True), _SPV_OP_SLESS_EQUAL: ("ige", True),
                        _SPV_OP_FORD_LESS_THAN: ("flt", False), _SPV_OP_FORD_GREATER_EQUAL: ("fge", False),
                        _SPV_OP_FORD_GREATER_THAN: ("flt", True), _SPV_OP_FORD_LESS_EQUAL: ("fge", True),
                    }
                    nop, swap = op_map[op]
                    env[args[1]] = k.alu2(nop, b, a) if swap else k.alu2(nop, a, b)
                elif op == _SPV_OP_SELECT:
                    env[args[1]] = k.bcsel(get_val(args[2]), get_val(args[3]), get_val(args[4]))
                elif op == _SPV_OP_CONTROL_BARRIER:
                    k.barrier()
                elif op == _SPV_OP_SELECTION_MERGE:
                    merge_blk = args[0]
                elif op == _SPV_OP_BRANCH:
                    bid = args[0]
                    break
                elif op == _SPV_OP_BRANCH_CONDITIONAL:
                    cond = get_val(args[0])
                    t_blk, f_blk = args[1], args[2]
                    m_blk = merge_blk
                    with k.if_(cond) as nif:
                        if t_blk != m_blk:
                            emit_block(t_blk, stop_at=m_blk)
                        if f_blk != m_blk:
                            k.lib.nir_push_else(ctypes.byref(k._b), nif)
                            emit_block(f_blk, stop_at=m_blk)
                    bid = m_blk
                    break
                elif op == _SPV_OP_RETURN:
                    bid = None
                    break
            else:
                bid = None

    init_module_vars()
    if block_order:
        emit_block(block_order[0])

    return k.compile(dump_asm=dump_asm)
