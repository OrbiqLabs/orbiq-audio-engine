"""HuggingFace Hub bundle downloader for Orbiq Engine.

Downloads `.omoe` release bundles (`model.omoe`, `codec.pth`, `config.json`,
`tokenizer.json`, etc.) locally via `huggingface_hub.snapshot_download` so the
native C++ engine never embeds TLS/HTTP client logic or imports PyTorch.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional

DEFAULT_ALLOW_PATTERNS: tuple[str, ...] = (
    "*.omoe",
    "codec.pth",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "manifest.json",
)


def resolve_hf_bundle(
    repo_id: str,
    *,
    revision: Optional[str] = None,
    cache_dir: Optional[str | os.PathLike[str]] = None,
    token: Optional[str] = None,
    local_files_only: bool = False,
    allow_patterns: Optional[Iterable[str]] = None,
) -> Path:
    """Resolve a local path or download a HuggingFace `.omoe` bundle snapshot."""
    if not repo_id or not repo_id.strip():
        raise ValueError("repo_id must be a non-empty local path or HuggingFace repo ID")

    # Allow passing an existing local directory or .omoe file transparently.
    maybe_local = Path(repo_id)
    if maybe_local.exists():
        return maybe_local.resolve()

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "huggingface-hub is required for OrbiqEngine.from_pretrained(). "
            "Install it with: pip install huggingface-hub"
        ) from exc

    patterns = list(allow_patterns) if allow_patterns is not None else list(DEFAULT_ALLOW_PATTERNS)
    local_dir = snapshot_download(
        repo_id=repo_id,
        revision=revision,
        cache_dir=str(cache_dir) if cache_dir is not None else None,
        token=token,
        local_files_only=local_files_only,
        allow_patterns=patterns,
    )
    return Path(local_dir)
