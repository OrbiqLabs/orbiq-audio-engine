"""Build and package prebuilt orbiq-engine release archives.

Builds Windows x64 (native) and Linux x64 (cross-compiled, glibc 2.28 target) with Zig,
then writes to dist/release/:

  orbiq-engine-<ver>-windows-x64.zip       bin/ (exe + dll), lib/orbiq_engine.lib, include/
  orbiq-engine-<ver>-windows-x64-pdb.zip   debug symbols
  orbiq-engine-<ver>-linux-x64.tar.gz      bin/, lib/liborbiq_engine.so, include/
  SHA256SUMS.txt

Usage: python scripts/package_release.py v0.1.0 [--zig PATH] [--nvrtc-dir DIR] [--skip-build]
"""
import argparse, hashlib, io, os, shutil, subprocess, sys, tarfile, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
OUT = DIST / "release"
TARGETS = {"windows-x64": None, "linux-x64": "x86_64-linux-gnu.2.28"}
EXES = ("orbiq-cli", "orbiq-server", "orbiq-bench")
DOCS = ("LICENSE", "README.md")


def build(zig, nvrtc_dir):
    for name, triple in TARGETS.items():
        prefix = DIST / name
        shutil.rmtree(prefix, ignore_errors=True)
        cmd = [zig, "build", "-p", str(prefix)]
        if triple:
            cmd.append(f"-Dtarget={triple}")
        if nvrtc_dir:
            cmd.append(f"-Dnvrtc-dir={nvrtc_dir}")
        print("+", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)


def scrub_rpath(path: Path):
    """Drop Zig's build-cache RPATH entry, keeping only `$ORIGIN/../lib` (in place, NUL-padded)."""
    data = bytearray(path.read_bytes())
    want = b"$ORIGIN/../lib"
    i = data.find(b":" + want + b"\0")
    if i < 0:
        if data.find(want + b"\0") < 0:
            sys.exit(f"{path}: RPATH $ORIGIN/../lib not found")
        return
    start = data.rfind(b"\0", 0, i) + 1
    old_len = i + 1 + len(want) - start
    data[start:start + old_len] = want + b"\0" * (old_len - len(want))
    path.write_bytes(bytes(data))


def sha256(p: Path):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def package(ver):
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    headers = sorted((ROOT / "include" / "orbiq").glob("*.h"))
    made = []

    # Windows
    win = DIST / "windows-x64"
    top = f"orbiq-engine-{ver}-windows-x64"
    z = OUT / f"{top}.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for e in EXES:
            zf.write(win / "bin" / f"{e}.exe", f"{top}/bin/{e}.exe")
        zf.write(win / "bin" / "orbiq_engine.dll", f"{top}/bin/orbiq_engine.dll")
        zf.write(win / "lib" / "orbiq_engine.lib", f"{top}/lib/orbiq_engine.lib")
        for h in headers:
            zf.write(h, f"{top}/include/orbiq/{h.name}")
        for d in DOCS:
            zf.write(ROOT / d, f"{top}/{d}")
    made.append(z)
    zp = OUT / f"{top}-pdb.zip"
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for pdb in sorted((win / "bin").glob("*.pdb")):
            zf.write(pdb, f"{top}-pdb/{pdb.name}")
    made.append(zp)

    # Linux
    lin = DIST / "linux-x64"
    for e in EXES:
        scrub_rpath(lin / "bin" / e)
    top = f"orbiq-engine-{ver}-linux-x64"
    t = OUT / f"{top}.tar.gz"
    with tarfile.open(t, "w:gz", compresslevel=9) as tf:
        def add(src: Path, arc: str, mode: int):
            info = tf.gettarinfo(str(src), arc)
            info.mode, info.uid, info.gid, info.uname, info.gname = mode, 0, 0, "root", "root"
            with open(src, "rb") as f:
                tf.addfile(info, f)
        for e in EXES:
            add(lin / "bin" / e, f"{top}/bin/{e}", 0o755)
        add(lin / "lib" / "liborbiq_engine.so", f"{top}/lib/liborbiq_engine.so", 0o755)
        for h in headers:
            add(h, f"{top}/include/orbiq/{h.name}", 0o644)
        for d in DOCS:
            add(ROOT / d, f"{top}/{d}", 0o644)
    made.append(t)

    sums = "".join(f"{sha256(p)}  {p.name}\n" for p in made)
    (OUT / "SHA256SUMS.txt").write_text(sums, encoding="utf-8", newline="\n")
    for p in made:
        print(f"{p.stat().st_size / 1e6:8.1f} MB  {p.name}")
    print(sums, end="")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("version")
    ap.add_argument("--zig", default=os.environ.get("ZIG", "zig"))
    ap.add_argument("--nvrtc-dir", default=os.environ.get("ORBIQ_NVRTC_DIR"))
    ap.add_argument("--skip-build", action="store_true")
    a = ap.parse_args()
    if not a.skip_build:
        build(a.zig, a.nvrtc_dir)
    package(a.version)


if __name__ == "__main__":
    main()
