"""Low-level ctypes bindings for the stable C11 ABI in `include/orbiq/engine.h`.

Zero PyTorch or NumPy dependencies: uses Python standard library `ctypes` only.
"""

from __future__ import annotations

import ctypes
import os
import platform
from enum import IntEnum
from pathlib import Path
from typing import Optional

ORBIQ_ABI_VERSION = 1


class OrbiqStatus(IntEnum):
    OK = 0
    ERR_INVALID_ARG = -1
    ERR_IO = -2
    ERR_CORRUPT_FORMAT = -3
    ERR_UNSUPPORTED = -4
    ERR_OOM = -5
    ERR_CUDA = -6
    ERR_NOT_FOUND = -7
    ERR_CANCELLED = -8
    ERR_INTERNAL = -9


class OrbiqTier(IntEnum):
    AUTO = 0
    S = 1
    M = 2
    H = 3


class OrbiqOpenOptions(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("tier", ctypes.c_uint32),
        ("vram_budget_mb", ctypes.c_uint32),
        ("max_seq_len", ctypes.c_uint32),
        ("max_batch_size", ctypes.c_uint32),
        ("cuda_device_id", ctypes.c_int32),
        ("verify_sha256", ctypes.c_uint32),
        ("enable_uva_zero_copy", ctypes.c_uint32),
        ("disable_prefix_cache", ctypes.c_uint32),
        ("disable_cuda_graph", ctypes.c_uint32),
        ("dac_chunk_frames", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class OrbiqModelInfo(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("format_version", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
        ("active_tier", ctypes.c_uint32),
        ("tensor_count", ctypes.c_uint64),
        ("codec_table_count", ctypes.c_uint32),
        ("num_layers", ctypes.c_uint32),
        ("hidden_size", ctypes.c_uint32),
        ("moe_intermediate_size", ctypes.c_uint32),
        ("vocab_size", ctypes.c_uint32),
        ("num_experts", ctypes.c_uint32),
        ("top_k", ctypes.c_uint32),
        ("has_audio_codec", ctypes.c_uint32),
        ("max_batch_size", ctypes.c_uint32),
        ("lru_slot_count", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("model_file_bytes", ctypes.c_uint64),
        ("vram_used_bytes", ctypes.c_uint64),
        ("vram_budget_bytes", ctypes.c_uint64),
        ("architecture", ctypes.c_char * 64),
        ("release_profile", ctypes.c_char * 64),
        ("default_moe_codec", ctypes.c_char * 64),
        ("shared_expert_codec", ctypes.c_char * 64),
    ]


class OrbiqTtsParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("sample_rate", ctypes.c_uint32),
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("top_k", ctypes.c_uint32),
        ("repetition_penalty", ctypes.c_float),
        ("max_audio_frames", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
        ("seed", ctypes.c_uint64),
        ("reference_wav_path", ctypes.c_char_p),
        ("reference_text", ctypes.c_char_p),
        ("reference_wav_bytes", ctypes.POINTER(ctypes.c_uint8)),
        ("reference_wav_len", ctypes.c_size_t),
    ]


class OrbiqGenParams(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("max_new_tokens", ctypes.c_uint32),
        ("temperature", ctypes.c_float),
        ("top_p", ctypes.c_float),
        ("top_k", ctypes.c_uint32),
        ("repetition_penalty", ctypes.c_float),
        ("seed", ctypes.c_uint64),
        ("stop_token_id", ctypes.c_int32),
        ("reserved", ctypes.c_uint32),
    ]


class OrbiqTelemetry(ctypes.Structure):
    _fields_ = [
        ("struct_size", ctypes.c_uint32),
        ("active_tier", ctypes.c_uint32),
        ("prompt_tokens", ctypes.c_uint64),
        ("generated_tokens", ctypes.c_uint64),
        ("audio_samples", ctypes.c_uint64),
        ("ttfa_ms", ctypes.c_double),
        ("prefill_ms", ctypes.c_double),
        ("decode_ms", ctypes.c_double),
        ("tok_per_sec", ctypes.c_double),
        ("audio_rtf", ctypes.c_double),
        ("peak_vram_bytes", ctypes.c_uint64),
        ("peak_ram_bytes", ctypes.c_uint64),
        ("expert_cache_hits", ctypes.c_uint64),
        ("expert_cache_misses", ctypes.c_uint64),
        ("gpu_clock_mhz", ctypes.c_uint32),
        ("gpu_temp_c", ctypes.c_uint32),
    ]


# Compile-time C11 ABI size assertions (x86_64 / arm64)
assert ctypes.sizeof(OrbiqOpenOptions) == 48
assert ctypes.sizeof(OrbiqModelInfo) == 352
assert ctypes.sizeof(OrbiqGenParams) == 40
assert ctypes.sizeof(OrbiqTelemetry) == 112

PCM_CALLBACK_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t,
    ctypes.c_uint32,
    ctypes.c_void_p,
)

TOKEN_CALLBACK_TYPE = ctypes.CFUNCTYPE(
    ctypes.c_int,
    ctypes.c_int32,
    ctypes.c_char_p,
    ctypes.c_size_t,
    ctypes.c_void_p,
)

_CACHED_LIB: Optional[ctypes.CDLL] = None
_DLL_DIR_HANDLES: list[object] = []


def _default_lib_filename() -> str:
    sys_name = platform.system()
    if sys_name == "Windows":
        return "orbiq_engine.dll"
    if sys_name == "Darwin":
        return "liborbiq_engine.dylib"
    return "liborbiq_engine.so"


def find_library_path(explicit_path: Optional[str | os.PathLike[str]] = None) -> Path:
    if explicit_path is not None:
        p = Path(explicit_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified Orbiq library not found: {p}")

    env_path = os.environ.get("ORBIQ_ENGINE_LIB")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return p
        raise FileNotFoundError(f"ORBIQ_ENGINE_LIB points to missing file: {p}")

    fname = _default_lib_filename()
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent

    candidates = [
        pkg_dir / fname,
        repo_root / "zig-out" / "bin" / fname,
        repo_root / "zig-out" / "lib" / fname,
        repo_root / "build" / "Release" / fname,
        repo_root / "build" / fname,
        repo_root / "build" / "bin" / fname,
        repo_root / "build" / "lib" / fname,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand

    raise FileNotFoundError(
        f"Could not locate {fname}. Build with `zig build` or set ORBIQ_ENGINE_LIB. "
        f"Searched: {', '.join(str(c) for c in candidates)}"
    )


def _bind_signatures(lib: ctypes.CDLL) -> None:
    c_void_p = ctypes.c_void_p
    c_char_p = ctypes.c_char_p
    c_int = ctypes.c_int
    c_uint32 = ctypes.c_uint32
    c_size_t = ctypes.c_size_t

    lib.orbiq_abi_version.argtypes = []
    lib.orbiq_abi_version.restype = c_uint32

    lib.orbiq_status_string.argtypes = [c_int]
    lib.orbiq_status_string.restype = c_char_p

    lib.orbiq_last_error.argtypes = []
    lib.orbiq_last_error.restype = c_char_p

    lib.orbiq_open_options_default.argtypes = [ctypes.POINTER(OrbiqOpenOptions)]
    lib.orbiq_open_options_default.restype = None

    lib.orbiq_tts_params_default.argtypes = [ctypes.POINTER(OrbiqTtsParams)]
    lib.orbiq_tts_params_default.restype = None

    lib.orbiq_gen_params_default.argtypes = [ctypes.POINTER(OrbiqGenParams)]
    lib.orbiq_gen_params_default.restype = None

    lib.orbiq_inspect_path.argtypes = [c_char_p, ctypes.POINTER(OrbiqModelInfo)]
    lib.orbiq_inspect_path.restype = c_int

    lib.orbiq_verify_path.argtypes = [c_char_p, c_int]
    lib.orbiq_verify_path.restype = c_int

    lib.orbiq_engine_open.argtypes = [
        c_char_p,
        ctypes.POINTER(OrbiqOpenOptions),
        ctypes.POINTER(c_void_p),
    ]
    lib.orbiq_engine_open.restype = c_int

    lib.orbiq_engine_close.argtypes = [c_void_p]
    lib.orbiq_engine_close.restype = None

    lib.orbiq_engine_inspect.argtypes = [c_void_p, ctypes.POINTER(OrbiqModelInfo)]
    lib.orbiq_engine_inspect.restype = c_int

    lib.orbiq_engine_verify.argtypes = [c_void_p, c_int]
    lib.orbiq_engine_verify.restype = c_int

    lib.orbiq_engine_synthesize_tts.argtypes = [
        c_void_p,
        c_char_p,
        c_size_t,
        ctypes.POINTER(OrbiqTtsParams),
        PCM_CALLBACK_TYPE,
        c_void_p,
        ctypes.POINTER(OrbiqTelemetry),
    ]
    lib.orbiq_engine_synthesize_tts.restype = c_int

    lib.orbiq_engine_generate.argtypes = [
        c_void_p,
        c_char_p,
        c_size_t,
        ctypes.POINTER(OrbiqGenParams),
        TOKEN_CALLBACK_TYPE,
        c_void_p,
        ctypes.POINTER(OrbiqTelemetry),
    ]
    lib.orbiq_engine_generate.restype = c_int

    lib.orbiq_engine_last_telemetry.argtypes = [c_void_p, ctypes.POINTER(OrbiqTelemetry)]
    lib.orbiq_engine_last_telemetry.restype = c_int

    lib.orbiq_engine_last_error.argtypes = [c_void_p]
    lib.orbiq_engine_last_error.restype = c_char_p

    lib.orbiq_session_create.argtypes = [c_void_p, ctypes.POINTER(c_void_p)]
    lib.orbiq_session_create.restype = c_int

    lib.orbiq_session_close.argtypes = [c_void_p]
    lib.orbiq_session_close.restype = None

    lib.orbiq_session_synthesize_tts.argtypes = [
        c_void_p,
        c_char_p,
        c_size_t,
        ctypes.POINTER(OrbiqTtsParams),
        PCM_CALLBACK_TYPE,
        c_void_p,
        ctypes.POINTER(OrbiqTelemetry),
    ]
    lib.orbiq_session_synthesize_tts.restype = c_int


def load_library(explicit_path: Optional[str | os.PathLike[str]] = None) -> ctypes.CDLL:
    global _CACHED_LIB
    if _CACHED_LIB is not None and explicit_path is None:
        return _CACHED_LIB

    lib_path = find_library_path(explicit_path)
    if platform.system() == "Windows" and hasattr(os, "add_dll_directory"):
        _DLL_DIR_HANDLES.append(os.add_dll_directory(str(lib_path.parent)))

    lib = ctypes.CDLL(str(lib_path))
    _bind_signatures(lib)

    abi_ver = int(lib.orbiq_abi_version())
    if abi_ver != ORBIQ_ABI_VERSION:
        raise RuntimeError(
            f"orbiq_engine ABI version mismatch: expected {ORBIQ_ABI_VERSION}, got {abi_ver}"
        )

    if explicit_path is None:
        _CACHED_LIB = lib
    return lib
