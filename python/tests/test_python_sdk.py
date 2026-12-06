"""Hermetic CPU unit tests and real-model GPU E2E tests for the zero-PyTorch `orbiq_engine` SDK."""

from __future__ import annotations

import ctypes
import io
import os
import struct
import sys
import wave
import zlib
from pathlib import Path
from unittest import mock

import pytest

# Ensure `python/` is importable even without editable pip install
PYTHON_DIR = Path(__file__).resolve().parents[1]
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

# Hard invariant before importing our SDK: PyTorch must NOT be loaded.
assert "torch" not in sys.modules

import orbiq_engine  # noqa: E402
from orbiq_engine import (  # noqa: E402
    OrbiqCancelledError,
    OrbiqEngine,
    OrbiqError,
    OrbiqInvalidArgError,
    OrbiqStatus,
    inspect_path,
    verify_path,
)
from orbiq_engine._abi import (  # noqa: E402
    OrbiqGenParams,
    OrbiqModelInfo,
    OrbiqOpenOptions,
    OrbiqTelemetry,
    OrbiqTtsParams,
)
from orbiq_engine.hub import resolve_hf_bundle  # noqa: E402


def _resolve_model_bundle() -> tuple[Path, Path, str]:
    env_dir = os.environ.get("ORBIQ_TEST_MODEL_DIR", "").strip()
    quant = os.environ.get("ORBIQ_TEST_QUANT", "OQ2_M").strip() or "OQ2_M"
    if not env_dir:
        pytest.skip("ORBIQ_TEST_MODEL_DIR not set; skipping real-model GPU E2E test")
    base = Path(env_dir)
    if base.is_file():
        return base.parent, base, quant
    if not base.is_dir():
        pytest.fail(f"ORBIQ_TEST_MODEL_DIR does not exist: {base}")
    omoe = base / f"drama-3-{quant}.omoe"
    if not omoe.is_file():
        cands = sorted(base.glob("*.omoe"))
        if not cands:
            pytest.fail(f"No .omoe file found in ORBIQ_TEST_MODEL_DIR: {base}")
        omoe = cands[0]
    return base, omoe, quant


def _write_minimal_synthetic_omoe(dest: Path) -> None:
    """Writes a tiny 100%-valid OMOE0001 container for hermetic CPU inspect/verify tests."""
    header = (
        '{"format_version":1,"created_by":"pytest_synthetic",'
        '"default_moe_codec":"Q2_IHT_F12","shared_expert_codec":"Q4_KWT_L16",'
        '"rht_mode":"rht_256","rms_alpha":1.0,"zero_calib":false,"zero_pruning":true,'
        '"model_metadata":{"architecture":"drama3","recipe":"OQ2_M","num_layers":2,'
        '"hidden_size":256,"moe_intermediate_size":64,"vocab_size":512,'
        '"num_experts":4,"top_k":2},'
        '"codec_tables":[],"tensors":[]}'
    ).encode("utf-8")
    crc = zlib.crc32(header) & 0xFFFFFFFF
    payload_offset = ((32 + len(header) + 63) // 64) * 64
    preamble = struct.pack("<8sIIIIQ", b"OMOE0001", 1, 1, len(header), crc, payload_offset)
    pad = b"\x00" * (payload_offset - 32 - len(header))
    dest.write_bytes(preamble + header + pad)


def test_zero_pytorch_imported_on_sdk_import() -> None:
    assert "torch" not in sys.modules
    assert orbiq_engine.ORBIQ_ABI_VERSION == 1


def test_c11_abi_struct_sizes_match_header() -> None:
    assert ctypes.sizeof(OrbiqOpenOptions) == 48
    assert ctypes.sizeof(OrbiqModelInfo) == 352
    assert ctypes.sizeof(OrbiqGenParams) == 40
    assert ctypes.sizeof(OrbiqTelemetry) == 112
    if ctypes.sizeof(ctypes.c_void_p) == 8:
        assert ctypes.sizeof(OrbiqTtsParams) == 72
    assert "torch" not in sys.modules


def test_offline_inspect_and_verify_synthetic_omoe(tmp_path: Path) -> None:
    omoe_path = tmp_path / "drama-3-OQ2_M.omoe"
    _write_minimal_synthetic_omoe(omoe_path)

    info = inspect_path(tmp_path)
    assert info.format_version == 1
    assert info.tensor_count == 0
    assert info.default_moe_codec == "Q2_IHT_F12"
    assert info.shared_expert_codec == "Q4_KWT_L16"
    assert info.num_layers == 2
    assert info.num_experts == 4
    assert info.top_k == 2

    info_kw = inspect_path(tmp_path, quant="OQ2_M")
    assert info_kw.default_moe_codec == "Q2_IHT_F12"
    info_colon = inspect_path(f"{tmp_path}:OQ2_M")
    assert info_colon.default_moe_codec == "Q2_IHT_F12"
    info_direct = inspect_path(omoe_path)
    assert info_direct.num_layers == 2

    verify_path(omoe_path, full_sha256=True)

    # Native C++ layer must reject remote URLs & missing paths cleanly
    with pytest.raises(OrbiqInvalidArgError):
        inspect_path("https://huggingface.co/OrbiqProject/drama-3-OMOE")
    with pytest.raises(OrbiqInvalidArgError):
        inspect_path("hf://OrbiqProject/drama-3-OMOE")
    with pytest.raises(OrbiqError) as exc_info:
        inspect_path(tmp_path / "does_not_exist.omoe")
    assert exc_info.value.status in (OrbiqStatus.ERR_IO, OrbiqStatus.ERR_NOT_FOUND)

    assert "torch" not in sys.modules


def test_hub_resolve_hf_bundle_mocked_snapshot_download(tmp_path: Path) -> None:
    fake_bundle = tmp_path / "drama-3-OMOE"
    fake_bundle.mkdir()
    fake_omoe = fake_bundle / "drama-3-OQ2_M.omoe"
    _write_minimal_synthetic_omoe(fake_omoe)

    fake_hub = mock.MagicMock()
    fake_hub.snapshot_download.return_value = str(fake_bundle)
    with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
        resolved = resolve_hf_bundle("OrbiqProject/drama-3-OMOE:OQ2_M", revision="main")
    assert resolved == fake_omoe
    fake_hub.snapshot_download.assert_called_once()
    call_kwargs = fake_hub.snapshot_download.call_args.kwargs
    assert call_kwargs["repo_id"] == "OrbiqProject/drama-3-OMOE"
    assert call_kwargs["revision"] == "main"
    assert "*OQ2_M*.omoe" in call_kwargs["allow_patterns"]
    assert "codec.pth" in call_kwargs["allow_patterns"]
    assert "torch" not in sys.modules


@pytest.mark.gpu
def test_offline_inspect_and_verify_real_bundle() -> None:
    bundle_dir, omoe_file, quant = _resolve_model_bundle()
    info = inspect_path(bundle_dir, quant=quant)
    assert info.format_version == 1
    assert info.tensor_count > 1000
    assert info.has_audio_codec is True
    assert info.num_layers == 40
    assert info.num_experts == 256
    assert info.top_k == 8

    info_q = inspect_path(f"{bundle_dir}:{quant}")
    assert info_q.tensor_count == info.tensor_count
    info_f = inspect_path(omoe_file)
    assert info_f.default_moe_codec == info.default_moe_codec

    verify_path(omoe_file, full_sha256=False)
    assert "torch" not in sys.modules


@pytest.mark.gpu
def test_live_from_local_and_from_pretrained_tts_and_cancel() -> None:
    _bundle_dir, omoe_file, quant = _resolve_model_bundle()

    with mock.patch("orbiq_engine.resolve_hf_bundle", return_value=omoe_file) as mock_res:
        with OrbiqEngine.from_pretrained("OrbiqProject/drama-3-OMOE", quant=quant) as eng:
            mock_res.assert_called_once_with(
                "OrbiqProject/drama-3-OMOE",
                quant=quant,
                revision=None,
                cache_dir=None,
                token=None,
                local_files_only=False,
            )

            info = eng.inspect()
            assert info.tensor_count > 1000
            assert info.has_audio_codec is True
            assert info.vram_used_bytes > 0

            # Empty / blank prompt rejected cleanly
            with pytest.raises(OrbiqInvalidArgError):
                eng.synthesize_wav("")
            with pytest.raises(ValueError):
                eng.synthesize_wav("   \t\n  ")

            # Mid-stream callback cancellation returns OrbiqCancelledError
            cb_calls = 0

            def cancel_on_first_chunk(_chunk, _sr):
                nonlocal cb_calls
                cb_calls += 1
                return 1

            with pytest.raises(OrbiqCancelledError):
                eng.synthesize_tts(
                    "This is a longer prompt to exercise mid-stream callback cancellation cleanly across multiple chunks of generated audio.",
                    temperature=0.0,
                    max_audio_frames=64,
                    on_pcm=cancel_on_first_chunk,
                )
            assert cb_calls >= 1

            # Subsequent UTF-8 Vietnamese + speaker tag request succeeds cleanly after cancel
            wav_bytes, tel = eng.synthesize_wav(
                "Xin chào Việt Nam, <|speaker:0|> đây là kiểm thử giọng nói tự nhiên.",
                temperature=0.0,
                max_audio_frames=24,
                seed=42,
            )
            assert wav_bytes[:4] == b"RIFF"
            assert wav_bytes[8:12] == b"WAVE"

            with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
                assert wf.getnchannels() == 1
                assert wf.getsampwidth() == 2
                assert wf.getframerate() == 44100
                assert wf.getnframes() > 0

            assert tel.audio_samples > 0
            assert tel.generated_tokens > 0
            assert tel.peak_vram_bytes > 0
            assert tel.peak_vram_bytes <= 4900 * 1024 * 1024

    assert "torch" not in sys.modules
