"""Render Manim scenes of algorithm modules into web/public/media/<slug>/.

    uv run inter-ai-render                 # every module that has a scene.py
    uv run inter-ai-render mlp-backprop    # specific modules
    uv run inter-ai-render -q l            # quick low-quality draft
    uv run inter-ai-render --force         # ignore the render cache

Each module's output is cached by a hash of its scene.py, the inter_ai package
and the quality, stored in web/public/media/<slug>/.render-hash.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
REPO = PKG_DIR.parents[1]
CONTENT = REPO / "web" / "content" / "algorithms"
MEDIA = REPO / "web" / "public" / "media"
BUILD = REPO / "python" / ".build"

QUALITY_DIRS = {"l": "480p15", "m": "720p30", "h": "1080p60"}


def _digest(scene: Path, quality: str) -> str:
    h = hashlib.sha256(quality.encode())
    h.update(scene.read_bytes())
    for f in sorted(PKG_DIR.rglob("*.py")):
        h.update(f.relative_to(PKG_DIR).as_posix().encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:16]


def _poster(video: Path) -> None:
    """Grab the last frame as <Scene>.jpg for the <video poster>."""
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-sseof", "-0.1", "-i", str(video),
         "-frames:v", "1", "-q:v", "3", str(video.with_suffix(".jpg"))],
        check=False,
    )


def render(slug: str, quality: str, force: bool) -> bool:
    scene = CONTENT / slug / "scene.py"
    if not scene.exists():
        print(f"[{slug}] no scene.py, skipping")
        return True

    out_dir = MEDIA / slug
    hash_file = out_dir / ".render-hash"
    digest = _digest(scene, quality)
    if not force and hash_file.exists() and hash_file.read_text().strip() == digest:
        print(f"[{slug}] up to date")
        return True

    media_dir = BUILD / slug
    shutil.rmtree(media_dir, ignore_errors=True)
    cmd = [sys.executable, "-m", "manim", "render", f"-q{quality}", "-a",
           "--media_dir", str(media_dir), str(scene)]
    print(f"[{slug}] rendering ({QUALITY_DIRS[quality]})…", flush=True)
    if subprocess.run(cmd, cwd=scene.parent).returncode != 0:
        print(f"[{slug}] FAILED", file=sys.stderr)
        return False

    videos = sorted((media_dir / "videos" / "scene" / QUALITY_DIRS[quality]).glob("*.mp4"))
    if not videos:
        print(f"[{slug}] FAILED: manim produced no videos", file=sys.stderr)
        return False

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in [*out_dir.glob("*.mp4"), *out_dir.glob("*.jpg")]:
        old.unlink()
    for video in videos:
        target = out_dir / video.name
        shutil.copy2(video, target)
        _poster(target)
    hash_file.write_text(digest + "\n")
    print(f"[{slug}] wrote {', '.join(v.name for v in videos)} → {out_dir.relative_to(REPO)}")
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="inter-ai-render", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("slugs", nargs="*", help="module slugs (default: all with scene.py)")
    parser.add_argument("-q", "--quality", choices=QUALITY_DIRS, default="m")
    parser.add_argument("--force", action="store_true", help="re-render even if unchanged")
    args = parser.parse_args(argv)

    slugs = args.slugs or sorted(p.parent.name for p in CONTENT.glob("*/scene.py"))
    unknown = [s for s in slugs if not (CONTENT / s).is_dir()]
    if unknown:
        parser.error(f"unknown module(s): {', '.join(unknown)}")

    ok = all([render(s, args.quality, args.force) for s in slugs])
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
