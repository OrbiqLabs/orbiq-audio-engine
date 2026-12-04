"""Zero-PyTorch Python SDK for Orbiq Engine (`orbiq_engine.dll` / `liborbiq_engine.so`).

Example:
    >>> from orbiq_engine import OrbiqEngine
    >>> with OrbiqEngine.from_pretrained("OrbiqProject/drama-3-OMOE", quant="OQ2_M") as eng:
    ...     wav_bytes, telemetry = eng.synthesize_wav("Hello from Orbiq Engine!")
"""

from __future__ import annotations

import array
import ctypes
import io
import math
import os
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Tuple

from ._abi import (
    ORBIQ_ABI_VERSION,
    PCM_CALLBACK_TYPE,
    OrbiqModelInfo,
    OrbiqOpenOptions,
    OrbiqStatus,
    OrbiqTelemetry,
    OrbiqTier,
    OrbiqTtsParams,
    load_library,
)
from .hub import resolve_hf_bundle

__all__ = [
    "ORBIQ_ABI_VERSION",
    "OrbiqTier",
    "OrbiqStatus",
    "OrbiqError",
    "OrbiqInvalidArgError",
    "OrbiqCancelledError",
    "ModelInfo",
    "Telemetry",
    "OrbiqEngine",
    "inspect_path",
    "verify_path",
]


class OrbiqError(RuntimeError):
    """Base exception raised for non-OK `orbiq_status_t` responses."""

    def __init__(self, status: int, message: str):
        self.status = OrbiqStatus(status) if status in OrbiqStatus._value2member_map_ else status
        super().__init__(f"{self.status!r}: {message}")


class OrbiqInvalidArgError(OrbiqError, ValueError):
    """Raised on `ORBIQ_ERR_INVALID_ARG` (also a `ValueError`)."""


class OrbiqCancelledError(OrbiqError):
    """Raised on `ORBIQ_ERR_CANCELLED` when a streaming callback cancels inference."""


def _raise_for_status(lib: ctypes.CDLL, status: int, engine_handle: Optional[ctypes.c_void_p] = None) -> None:
    if status == OrbiqStatus.OK:
        return
    raw_msg = None
    if engine_handle is not None and engine_handle.value:
        raw_msg = lib.orbiq_engine_last_error(engine_handle)
    if not raw_msg:
        raw_msg = lib.orbiq_last_error()
    msg = raw_msg.decode("utf-8", errors="replace") if raw_msg else ""
    if not msg:
        st_name = lib.orbiq_status_string(status)
        msg = st_name.decode("utf-8", errors="replace") if st_name else f"status={status}"

    if status == OrbiqStatus.ERR_INVALID_ARG:
        raise OrbiqInvalidArgError(status, msg)
    if status == OrbiqStatus.ERR_CANCELLED:
        raise OrbiqCancelledError(status, msg)
    raise OrbiqError(status, msg)


@dataclass(frozen=True)
class ModelInfo:
    format_version: int
    flags: int
    active_tier: OrbiqTier
    tensor_count: int
    codec_table_count: int
    num_layers: int
    hidden_size: int
    moe_intermediate_size: int
    vocab_size: int
    num_experts: int
    top_k: int
    has_audio_codec: bool
    max_batch_size: int
    lru_slot_count: int
    model_file_bytes: int
    vram_used_bytes: int
    vram_budget_bytes: int
    architecture: str
    recipe: str
    default_moe_codec: str
    shared_expert_codec: str

    @classmethod
    def _from_c(cls, c: OrbiqModelInfo) -> "ModelInfo":
        return cls(
            format_version=int(c.format_version),
            flags=int(c.flags),
            active_tier=OrbiqTier(int(c.active_tier)),
            tensor_count=int(c.tensor_count),
            codec_table_count=int(c.codec_table_count),
            num_layers=int(c.num_layers),
            hidden_size=int(c.hidden_size),
            moe_intermediate_size=int(c.moe_intermediate_size),
            vocab_size=int(c.vocab_size),
            num_experts=int(c.num_experts),
            top_k=int(c.top_k),
            has_audio_codec=bool(c.has_audio_codec),
            max_batch_size=int(c.max_batch_size),
            lru_slot_count=int(c.lru_slot_count),
            model_file_bytes=int(c.model_file_bytes),
            vram_used_bytes=int(c.vram_used_bytes),
            vram_budget_bytes=int(c.vram_budget_bytes),
            architecture=c.architecture.decode("utf-8", errors="replace"),
            recipe=c.recipe.decode("utf-8", errors="replace"),
            default_moe_codec=c.default_moe_codec.decode("utf-8", errors="replace"),
            shared_expert_codec=c.shared_expert_codec.decode("utf-8", errors="replace"),
        )


@dataclass(frozen=True)
class Telemetry:
    active_tier: OrbiqTier
    prompt_tokens: int
    generated_tokens: int
    audio_samples: int
    ttfa_ms: float
    prefill_ms: float
    decode_ms: float
    tok_per_sec: float
    audio_rtf: float
    peak_vram_bytes: int
    peak_ram_bytes: int
    expert_cache_hits: int
    expert_cache_misses: int
    gpu_clock_mhz: int
    gpu_temp_c: int

    @property
    def expert_cache_hit_pct(self) -> float:
        total = self.expert_cache_hits + self.expert_cache_misses
        return (100.0 * self.expert_cache_hits / total) if total > 0 else 0.0

    @classmethod
    def _from_c(cls, c: OrbiqTelemetry) -> "Telemetry":
        return cls(
            active_tier=OrbiqTier(int(c.active_tier)),
            prompt_tokens=int(c.prompt_tokens),
            generated_tokens=int(c.generated_tokens),
            audio_samples=int(c.audio_samples),
            ttfa_ms=float(c.ttfa_ms),
            prefill_ms=float(c.prefill_ms),
            decode_ms=float(c.decode_ms),
            tok_per_sec=float(c.tok_per_sec),
            audio_rtf=float(c.audio_rtf),
            peak_vram_bytes=int(c.peak_vram_bytes),
            peak_ram_bytes=int(c.peak_ram_bytes),
            expert_cache_hits=int(c.expert_cache_hits),
            expert_cache_misses=int(c.expert_cache_misses),
            gpu_clock_mhz=int(c.gpu_clock_mhz),
            gpu_temp_c=int(c.gpu_temp_c),
        )


def _encode_pcm16_wav(pcm_f32: array.array, sample_rate: int) -> bytes:
    pcm16 = array.array("h")
    pcm16.extend(
        max(-32768, min(32767, int(round(max(-1.0, min(1.0, x if math.isfinite(x) else 0.0)) * 32767.0))))
        for x in pcm_f32
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def _with_quant(bundle_or_omoe_path: str | os.PathLike[str], quant: Optional[str]) -> str:
    raw = os.fspath(bundle_or_omoe_path)
    if quant and quant.strip():
        return f"{raw}:{quant.strip()}"
    return raw


def inspect_path(
    bundle_or_omoe_path: str | os.PathLike[str],
    *,
    quant: Optional[str] = None,
    lib_path: Optional[str | os.PathLike[str]] = None,
) -> ModelInfo:
    """Inspect a local `.omoe` bundle or file without allocating GPU memory."""
    lib = load_library(lib_path)
    info = OrbiqModelInfo()
    info.struct_size = ctypes.sizeof(OrbiqModelInfo)
    path_bytes = _with_quant(bundle_or_omoe_path, quant).encode("utf-8")
    st = int(lib.orbiq_inspect_path(path_bytes, ctypes.byref(info)))
    _raise_for_status(lib, st)
    return ModelInfo._from_c(info)


def verify_path(
    bundle_or_omoe_path: str | os.PathLike[str],
    *,
    quant: Optional[str] = None,
    full_sha256: bool = False,
    lib_path: Optional[str | os.PathLike[str]] = None,
) -> None:
    """Verify `.omoe` header CRC32, bounds, and optional full SHA-256."""
    lib = load_library(lib_path)
    path_bytes = _with_quant(bundle_or_omoe_path, quant).encode("utf-8")
    st = int(lib.orbiq_verify_path(path_bytes, 1 if full_sha256 else 0))
    _raise_for_status(lib, st)


class OrbiqEngine:
    """High-level wrapper around native `orbiq_engine_t` (zero PyTorch)."""

    def __init__(
        self,
        bundle_or_omoe_path: str | os.PathLike[str],
        *,
        quant: Optional[str] = None,
        tier: OrbiqTier = OrbiqTier.AUTO,
        vram_budget_mb: int = 0,
        max_seq_len: int = 0,
        max_batch_size: int = 0,
        cuda_device_id: int = 0,
        verify_sha256: bool = False,
        enable_uva_zero_copy: bool = False,
        disable_prefix_cache: bool = False,
        disable_cuda_graph: bool = False,
        dac_chunk_frames: int = 0,
        lib_path: Optional[str | os.PathLike[str]] = None,
    ) -> None:
        self._lib = load_library(lib_path)
        self._handle = ctypes.c_void_p(None)
        self._model_path = Path(bundle_or_omoe_path)

        opts = OrbiqOpenOptions()
        self._lib.orbiq_open_options_default(ctypes.byref(opts))
        opts.tier = int(tier)
        opts.vram_budget_mb = int(vram_budget_mb)
        opts.max_seq_len = int(max_seq_len)
        opts.max_batch_size = int(max_batch_size)
        opts.cuda_device_id = int(cuda_device_id)
        opts.verify_sha256 = 1 if verify_sha256 else 0
        opts.enable_uva_zero_copy = 1 if enable_uva_zero_copy else 0
        opts.disable_prefix_cache = 1 if disable_prefix_cache else 0
        opts.disable_cuda_graph = 1 if disable_cuda_graph else 0
        opts.dac_chunk_frames = int(dac_chunk_frames)

        path_bytes = _with_quant(bundle_or_omoe_path, quant).encode("utf-8")
        st = int(
            self._lib.orbiq_engine_open(
                path_bytes, ctypes.byref(opts), ctypes.byref(self._handle)
            )
        )
        _raise_for_status(self._lib, st)

    @classmethod
    def from_local(
        cls,
        bundle_or_omoe_path: str | os.PathLike[str],
        **kwargs,
    ) -> "OrbiqEngine":
        """Open a local `.omoe` bundle directory or `model.omoe` file."""
        return cls(bundle_or_omoe_path, **kwargs)

    @classmethod
    def from_pretrained(
        cls,
        repo_id: str,
        *,
        quant: Optional[str] = None,
        revision: Optional[str] = None,
        cache_dir: Optional[str | os.PathLike[str]] = None,
        token: Optional[str] = None,
        local_files_only: bool = False,
        **kwargs,
    ) -> "OrbiqEngine":
        """Download a HuggingFace `.omoe` bundle via `huggingface_hub` and open natively.

        Supports `from_pretrained("OrbiqProject/drama-3-OMOE", quant="OQ2_M")`
        or shorthand `from_pretrained("OrbiqProject/drama-3-OMOE:OQ2_M")`.
        """
        local_bundle = resolve_hf_bundle(
            repo_id,
            quant=quant,
            revision=revision,
            cache_dir=cache_dir,
            token=token,
            local_files_only=local_files_only,
        )
        return cls(local_bundle, **kwargs)

    def close(self) -> None:
        if getattr(self, "_handle", None) and self._handle.value:
            self._lib.orbiq_engine_close(self._handle)
            self._handle = ctypes.c_void_p(None)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self) -> "OrbiqEngine":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _ensure_open(self) -> None:
        if not self._handle or not self._handle.value:
            raise OrbiqError(OrbiqStatus.ERR_INVALID_ARG, "OrbiqEngine is closed")

    def inspect(self) -> ModelInfo:
        self._ensure_open()
        info = OrbiqModelInfo()
        info.struct_size = ctypes.sizeof(OrbiqModelInfo)
        st = int(self._lib.orbiq_engine_inspect(self._handle, ctypes.byref(info)))
        _raise_for_status(self._lib, st, self._handle)
        return ModelInfo._from_c(info)

    def verify(self, *, full_sha256: bool = False) -> None:
        self._ensure_open()
        st = int(self._lib.orbiq_engine_verify(self._handle, 1 if full_sha256 else 0))
        _raise_for_status(self._lib, st, self._handle)

    def last_telemetry(self) -> Telemetry:
        self._ensure_open()
        tel = OrbiqTelemetry()
        tel.struct_size = ctypes.sizeof(OrbiqTelemetry)
        st = int(self._lib.orbiq_engine_last_telemetry(self._handle, ctypes.byref(tel)))
        _raise_for_status(self._lib, st, self._handle)
        return Telemetry._from_c(tel)

    def synthesize_tts(
        self,
        text: str,
        *,
        temperature: float = 0.7,
        top_p: float = 0.8,
        top_k: int = 30,
        repetition_penalty: float = 1.1,
        max_audio_frames: int = 512,
        seed: int = 42,
        reference_wav_path: Optional[str | os.PathLike[str]] = None,
        reference_wav_bytes: Optional[bytes] = None,
        reference_text: Optional[str] = None,
        on_pcm: Optional[Callable[[array.array, int], Optional[int]]] = None,
    ) -> Tuple[array.array, int, Telemetry]:
        """Synthesize mono float32 PCM (`array('f')`, 44.1 kHz).

        If `on_pcm(chunk_f32, sample_rate)` is provided and returns a non-zero
        value (or raises), inference cancels cleanly with `OrbiqCancelledError`
        (or re-raises the callback exception after draining GPU state).
        """
        self._ensure_open()
        if not isinstance(text, str):
            raise OrbiqInvalidArgError(OrbiqStatus.ERR_INVALID_ARG, "text must be a str")

        text_bytes = text.encode("utf-8")
        params = OrbiqTtsParams()
        self._lib.orbiq_tts_params_default(ctypes.byref(params))
        params.temperature = float(temperature)
        params.top_p = float(top_p)
        params.top_k = int(top_k)
        params.repetition_penalty = float(repetition_penalty)
        params.max_audio_frames = int(max_audio_frames)
        params.seed = int(seed)

        # Keep Python byte buffers alive for the duration of the C call.
        ref_path_b = (
            os.fspath(reference_wav_path).encode("utf-8")
            if reference_wav_path is not None
            else None
        )
        ref_text_b = reference_text.encode("utf-8") if reference_text is not None else None
        ref_buf = None
        if ref_path_b is not None:
            params.reference_wav_path = ref_path_b
        if ref_text_b is not None:
            params.reference_text = ref_text_b
        if reference_wav_bytes is not None:
            ref_buf = (ctypes.c_uint8 * len(reference_wav_bytes)).from_buffer_copy(reference_wav_bytes)
            params.reference_wav_bytes = ref_buf
            params.reference_wav_len = len(reference_wav_bytes)

        collected = array.array("f")
        sample_rate_box = [44100]
        cb_error: list[BaseException] = []

        @PCM_CALLBACK_TYPE
        def _c_pcm_cb(pcm_ptr, num_samples: int, sample_rate: int, _ud) -> int:
            if sample_rate > 0:
                sample_rate_box[0] = int(sample_rate)
            chunk = array.array("f")
            if pcm_ptr and num_samples > 0:
                raw = ctypes.string_at(pcm_ptr, num_samples * 4)
                chunk.frombytes(raw)
                collected.extend(chunk)
            if on_pcm is not None:
                try:
                    rc = on_pcm(chunk, sample_rate_box[0])
                    if rc:
                        return int(rc)
                except BaseException as exc:
                    cb_error.append(exc)
                    return 1
            return 0

        tel = OrbiqTelemetry()
        tel.struct_size = ctypes.sizeof(OrbiqTelemetry)
        st = int(
            self._lib.orbiq_engine_synthesize_tts(
                self._handle,
                text_bytes,
                len(text_bytes),
                ctypes.byref(params),
                _c_pcm_cb,
                None,
                ctypes.byref(tel),
            )
        )
        if cb_error:
            raise cb_error[0]
        _raise_for_status(self._lib, st, self._handle)
        return collected, sample_rate_box[0], Telemetry._from_c(tel)

    def synthesize_wav(
        self,
        text: str,
        **kwargs,
    ) -> Tuple[bytes, Telemetry]:
        """Synthesize directly to 44.1 kHz mono 16-bit RIFF WAV bytes."""
        pcm_f32, sr, tel = self.synthesize_tts(text, **kwargs)
        return _encode_pcm16_wav(pcm_f32, sr), tel

    def save_wav(
        self,
        text: str,
        out_path: str | os.PathLike[str],
        **kwargs,
    ) -> Telemetry:
        """Synthesize and write a 44.1 kHz mono 16-bit RIFF WAV file."""
        wav_bytes, tel = self.synthesize_wav(text, **kwargs)
        Path(out_path).write_bytes(wav_bytes)
        return tel
