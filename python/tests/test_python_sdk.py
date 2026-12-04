"""End-to-end verification tests for the zero-PyTorch `orbiq_engine` Python SDK."""

from __future__ import annotations

import io
import os
import sys
import wave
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
    OrbiqInvalidArgError,
    inspect_path,
    verify_path,
)
from orbiq_engine.hub import resolve_hf_bundle  # noqa: E402

BUNDLE_DRAMA3 = Path(r"E:\Orbiq\models\drama-3-OMOE")
OMOE_OQ2_M = BUNDLE_DRAMA3 / "drama-3-OQ2_M.omoe"


def test_zero_pytorch_imported_on_sdk_import() -> None:
    assert "torch" not in sys.modules
    assert orbiq_engine.ORBIQ_ABI_VERSION == 1


def test_offline_inspect_and_verify_real_bundle() -> None:
    assert BUNDLE_DRAMA3.is_dir(), f"Expected real bundle at {BUNDLE_DRAMA3}"
    assert OMOE_OQ2_M.is_file(), f"Expected OQ2_M binary at {OMOE_OQ2_M}"
    info = inspect_path(BUNDLE_DRAMA3)
    assert info.format_version == 1
    assert info.tensor_count == 31525
    assert info.has_audio_codec is True
    assert info.recipe == "OQ2_M"
    assert info.default_moe_codec == "Q2_IHT_F12"
    assert info.shared_expert_codec == "Q4_KWT_L16"
    assert info.num_layers == 40
    assert info.num_experts == 256
    assert info.top_k == 8

    # Also verify explicit `quant=` kwarg, `<dir>:<QUANT>` shorthand, and direct `.omoe` path
    info_kw = inspect_path(BUNDLE_DRAMA3, quant="OQ2_M")
    assert info_kw.recipe == "OQ2_M"
    info_q = inspect_path(f"{BUNDLE_DRAMA3}:OQ2_M")
    assert info_q.recipe == "OQ2_M"
    info_f = inspect_path(OMOE_OQ2_M)
    assert info_f.default_moe_codec == "Q2_IHT_F12"

    # Fast header CRC32 + bounds + codec table SHA-256 verification
    verify_path(BUNDLE_DRAMA3, full_sha256=False)

    # Native C++ layer must reject remote URLs directly
    with pytest.raises(OrbiqInvalidArgError):
        inspect_path("https://huggingface.co/OrbiqProject/drama-3-OMOE")
    with pytest.raises(OrbiqInvalidArgError):
        inspect_path("hf://OrbiqProject/drama-3-OMOE")

    assert "torch" not in sys.modules


def test_hub_resolve_hf_bundle_mocked_snapshot_download() -> None:
    fake_hub = mock.MagicMock()
    fake_hub.snapshot_download.return_value = str(BUNDLE_DRAMA3)
    with mock.patch.dict(sys.modules, {"huggingface_hub": fake_hub}):
        resolved = resolve_hf_bundle("OrbiqProject/drama-3-OMOE:OQ2_M", revision="main")
    assert resolved == OMOE_OQ2_M
    fake_hub.snapshot_download.assert_called_once()
    call_kwargs = fake_hub.snapshot_download.call_args.kwargs
    assert call_kwargs["repo_id"] == "OrbiqProject/drama-3-OMOE"
    assert call_kwargs["revision"] == "main"
    assert "*OQ2_M*.omoe" in call_kwargs["allow_patterns"]
    assert "codec.pth" in call_kwargs["allow_patterns"]
    assert "torch" not in sys.modules


def test_live_from_local_and_from_pretrained_tts_and_cancel() -> None:
    assert BUNDLE_DRAMA3.is_dir(), f"Expected real bundle at {BUNDLE_DRAMA3}"

    # Verify `from_pretrained` delegates to `resolve_hf_bundle` then opens native engine.
    with mock.patch("orbiq_engine.resolve_hf_bundle", return_value=OMOE_OQ2_M) as mock_res:
        with OrbiqEngine.from_pretrained("OrbiqProject/drama-3-OMOE", quant="OQ2_M") as eng:
            mock_res.assert_called_once_with(
                "OrbiqProject/drama-3-OMOE",
                quant="OQ2_M",
                revision=None,
                cache_dir=None,
                token=None,
                local_files_only=False,
            )

            info = eng.inspect()
            assert info.tensor_count == 31525
            assert info.has_audio_codec is True
            assert info.vram_used_bytes > 0

            # Review Focus #5: empty / blank prompt rejected cleanly
            with pytest.raises(OrbiqInvalidArgError):
                eng.synthesize_wav("")
            with pytest.raises(ValueError):
                eng.synthesize_wav("   \t\n  ")

            # Review Focus #4: mid-stream callback cancellation returns OrbiqCancelledError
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
            assert tel.peak_vram_bytes <= 5200 * 1024 * 1024  # Safe Tier H ceiling

    assert "torch" not in sys.modules
