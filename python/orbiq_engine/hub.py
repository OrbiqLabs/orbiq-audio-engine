"""HuggingFace Hub multi-quant `.omoe` bundle downloader for Orbiq Engine.

Supports single-repo multi-quant layouts modeled after GGUF (`OrbiqProject/drama-3-OMOE`),
downloading only the requested recipe binary (e.g. `drama-3-OQ2_M.omoe`) plus shared
companion files (`codec.pth`, `config.json`, `tokenizer.json`, etc.) via
`huggingface_hub.snapshot_download` — zero PyTorch required.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Optional

COMPANION_PATTERNS: tuple[str, ...] = (
    "codec.pth",
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "generation_config.json",
    "chat_template.jinja",
    "manifest.sha256.json",
    "manifest.json",
)

DEFAULT_ALLOW_PATTERNS: tuple[str, ...] = ("*.omoe",) + COMPANION_PATTERNS


def _split_repo_quant(repo_id: str, quant: Optional[str]) -> tuple[str, Optional[str]]:
    """Split optional `repo_id:QUANT` shorthand (e.g. `OrbiqProject/drama-3-OMOE:OQ2_M`)."""
    if quant is not None:
        return repo_id, quant
    # Avoid splitting Windows drive prefixes like `E:\...`
    if ":" in repo_id:
        idx = repo_id.rfind(":")
        if idx > 1:
            tail = repo_id[idx + 1 :]
            if tail and "/" not in tail and "\\" not in tail:
                return repo_id[:idx], tail
    return repo_id, None


def _select_omoe_in_dir(bundle_dir: Path, quant: Optional[str]) -> Path:
    omoe_files = sorted(p for p in bundle_dir.iterdir() if p.is_file() and p.suffix.lower() == ".omoe")
    if quant:
        ql = quant.lower()
        for cand in omoe_files:
            fn = cand.name.lower()
            st = cand.stem.lower()
            if fn == ql or st == ql or st.endswith("-" + ql) or st.endswith("_" + ql):
                return cand
        avail = ", ".join(p.name for p in omoe_files) or "none"
        raise FileNotFoundError(f"Quant '{quant}' not found in {bundle_dir} (available: {avail})")
    if len(omoe_files) == 1:
        return omoe_files[0]
    return bundle_dir


def resolve_hf_bundle(
    repo_id: str,
    *,
    quant: Optional[str] = None,
    revision: Optional[str] = None,
    cache_dir: Optional[str | os.PathLike[str]] = None,
    token: Optional[str] = None,
    local_files_only: bool = False,
    allow_patterns: Optional[Iterable[str]] = None,
) -> Path:
    """Resolve a local path or download a HuggingFace `.omoe` bundle snapshot.

    Supports both `resolve_hf_bundle("OrbiqProject/drama-3-OMOE", quant="OQ2_M")`
    and shorthand `resolve_hf_bundle("OrbiqProject/drama-3-OMOE:OQ2_M")`.
    """
    if not repo_id or not repo_id.strip():
        raise ValueError("repo_id must be a non-empty local path or HuggingFace repo ID")

    clean_repo, eff_quant = _split_repo_quant(repo_id.strip(), quant)

    # Allow passing an existing local directory or `.omoe` file transparently.
    maybe_local = Path(clean_repo)
    if maybe_local.exists():
        resolved = maybe_local.resolve()
        if resolved.is_dir() and eff_quant:
            return _select_omoe_in_dir(resolved, eff_quant)
        return resolved

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "huggingface-hub is required for OrbiqEngine.from_pretrained(). "
            "Install it with: pip install huggingface-hub"
        ) from exc

    if allow_patterns is not None:
        patterns = list(allow_patterns)
    elif eff_quant:
        q_pat = eff_quant if eff_quant.lower().endswith(".omoe") else f"*{eff_quant}*.omoe"
        patterns = [q_pat, *COMPANION_PATTERNS]
    else:
        patterns = list(DEFAULT_ALLOW_PATTERNS)

    local_dir = Path(
        snapshot_download(
            repo_id=clean_repo,
            revision=revision,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
            token=token,
            local_files_only=local_files_only,
            allow_patterns=patterns,
        )
    )
    if eff_quant and local_dir.is_dir():
        return _select_omoe_in_dir(local_dir, eff_quant)
    return local_dir
