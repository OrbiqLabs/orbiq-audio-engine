#!/usr/bin/env python3
"""Parse `llvm-cov export --summary-only` and enforce line coverage thresholds on CPU layers."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

DEFAULT_SCOPED_PREFIXES = (
    "src/core/",
    "src/format/",
    "src/tokenizer/",
    "src/runtime/memory_planner.cpp",
    "src/runtime/scheduler.cpp",
    "src/api/",
    "src/apps/http_server.cpp",
)


def _normalize(path_str: str) -> str:
    return path_str.replace("\\", "/")


def _matches_scope(filename: str, prefixes: tuple[str, ...]) -> bool:
    norm = _normalize(filename)
    for pref in prefixes:
        if f"/{pref}" in norm or norm.startswith(pref):
            return True
    return False


def main() -> int:
    parser = argparse.ArgumentParser(description="Enforce LLVM source-based line coverage gate.")
    parser.add_argument("--llvm-cov", default="llvm-cov", help="Path to llvm-cov binary")
    parser.add_argument("--profdata", required=True, help="Merged .profdata path")
    parser.add_argument("--bins", nargs="+", required=True, help="Instrumented test binaries")
    parser.add_argument("--min-line-pct", type=float, default=75.0, help="Minimum scoped line coverage %")
    parser.add_argument("--json-out", default="", help="Optional path to save summary JSON")
    args = parser.parse_args()

    cmd = [args.llvm_cov, "export", "--summary-only", f"--instr-profile={args.profdata}", args.bins[0]]
    for extra_bin in args.bins[1:]:
        cmd.extend(["-object", extra_bin])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        sys.stderr.write(f"llvm-cov export failed ({proc.returncode}):\n{proc.stderr}\n")
        return 1

    payload = json.loads(proc.stdout)
    files = payload.get("data", [{}])[0].get("files", [])

    covered_lines = 0
    total_lines = 0
    per_file: list[tuple[str, int, int, float]] = []

    for entry in files:
        fname = entry.get("filename", "")
        if not _matches_scope(fname, DEFAULT_SCOPED_PREFIXES):
            continue
        lines = entry.get("summary", {}).get("lines", {})
        count = int(lines.get("count", 0))
        cov = int(lines.get("covered", 0))
        pct = float(lines.get("percent", 0.0))
        total_lines += count
        covered_lines += cov
        per_file.append((_normalize(fname), cov, count, pct))

    per_file.sort(key=lambda item: item[0])
    overall_pct = (100.0 * covered_lines / total_lines) if total_lines > 0 else 0.0

    print("=== Orbiq Engine CPU Layer Coverage Summary ===")
    for fname, cov, count, pct in per_file:
        print(f"  {pct:6.2f}%  ({cov:5d}/{count:5d})  {fname}")
    print(f"TOTAL SCOPED LINE COVERAGE: {overall_pct:.2f}% ({covered_lines}/{total_lines}), gate >= {args.min_line_pct:.2f}%")

    if args.json_out:
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "overall_line_pct": overall_pct,
                    "covered_lines": covered_lines,
                    "total_lines": total_lines,
                    "min_line_pct": args.min_line_pct,
                    "files": [
                        {"file": f, "covered": c, "total": t, "pct": p}
                        for f, c, t, p in per_file
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    if total_lines == 0:
        sys.stderr.write("ERROR: Zero scoped source lines found in coverage export.\n")
        return 1
    if overall_pct < args.min_line_pct:
        sys.stderr.write(
            f"FAIL: Scoped line coverage {overall_pct:.2f}% < threshold {args.min_line_pct:.2f}%\n"
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
