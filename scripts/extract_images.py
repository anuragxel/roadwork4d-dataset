#!/usr/bin/env python3
"""Decode video/<snippet>.mp4 -> per-frame JPEGs at SOURCE_FPS.

Two output locations are supported:

* `default_frame_dir(snippet)` — under the system tmp tree, gone on
  reboot. Used for one-off, per-snippet extraction.
* `in_tree_frame_dir(release_root, snippet)` —
  <release_root>/images/<snippet>/, persistent. Populated by
  `--all` and preferred by `reader.image()` when present.

Extraction uses the dataset sampling rate, sequential image names, and
a fixed JPEG quality setting. Encoded bytes can vary by ffmpeg version.

Output:  out_dir/seq_000001.jpg … seq_000150.jpg
The i-th JPEG (1-indexed on disk) corresponds to frame_id i-1 (0-indexed
in core/<snippet>/frames.json) and matches frames[i-1].image_name.

Usage:
    # One snippet, to system tmp (default):
    python scripts/extract_images.py --snippet <name>
    python scripts/extract_images.py --snippet <name> --out_dir /tmp/<name>

    # One snippet, into the persistent in-tree location:
    python scripts/extract_images.py --snippet <name> --in_tree

    # Every snippet in snippets.txt, to <release_root>/images/<snippet>/:
    python scripts/extract_images.py --all
    python scripts/extract_images.py --all --skip_existing
"""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

# ---- Configuration --------------------------------------------------------------
# Must match conventions.SOURCE_FPS exactly. Hardcoded here (not imported)
# so this script runs without a numpy install.
SOURCE_FPS = 5

# ffmpeg JPEG quality (-q:v): 1=best, 31=worst. 2 ≈ 95% quality, ~150 KB
# per 1080p frame; the rest of the pipeline was trained on this setting.
JPEG_QUALITY = 2

# Temporary frame cache shared by extraction and visualization utilities.
# Files can be reused across runs but may be removed by system cleanup.
TMP_ROOT = Path(tempfile.gettempdir()) / "roadwork4d_release_images"


def default_frame_dir(snippet: str) -> Path:
    """Per-snippet frame directory under the system tmp tree."""
    return TMP_ROOT / snippet


def in_tree_frame_dir(release_root: Path, snippet: str) -> Path:
    """Persistent per-snippet frame directory under the release tree.

    Populated by `scripts/extract_images.py --all` (or `--snippet ... --in_tree`)
    and preferred by `reader.image()` when it exists.
    """
    return Path(release_root) / "images" / snippet


def extract_images(snippet: str, release_root: Path, out_dir: Path) -> int:
    video = release_root / "video" / f"{snippet}.mp4"
    if not video.exists():
        raise FileNotFoundError(
            f"video not found: {video}. Mount the `video/` package into "
            f"{release_root} before running extract_images."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y",
        "-loglevel", "error",
        "-i", str(video),
        "-vf", f"fps={SOURCE_FPS}",
        "-q:v", str(JPEG_QUALITY),
        str(out_dir / "seq_%06d.jpg"),
    ]
    subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL)
    n = len(list(out_dir.glob("seq_*.jpg")))
    return n


def _read_snippets(path: Path) -> list[str]:
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


def _has_jpegs(d: Path) -> bool:
    return d.is_dir() and any(d.glob("seq_*.jpg"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--snippet", help="single snippet name to extract")
    mode.add_argument(
        "--all", action="store_true",
        help="extract every snippet listed in snippets.txt into "
             "<release_root>/images/<snippet>/.",
    )
    parser.add_argument(
        "--out_dir", type=Path, default=None,
        help=f"(--snippet only) override output directory. "
             f"Default: {TMP_ROOT}/<snippet>/, or "
             f"<release_root>/images/<snippet>/ when --in_tree is set.",
    )
    parser.add_argument(
        "--in_tree", action="store_true",
        help="(--snippet only) write to <release_root>/images/<snippet>/ "
             "instead of the system tmp tree. Implied by --all.",
    )
    parser.add_argument(
        "--snippets_file", type=Path, default=None,
        help="(--all only) list of snippet names, one per line. "
             "Default: <release_root>/snippets.txt.",
    )
    parser.add_argument(
        "--skip_existing", action="store_true",
        help="(--all only) skip snippets whose target directory already "
             "contains seq_*.jpg.",
    )
    args = parser.parse_args()

    release_root = Path(__file__).resolve().parents[1]

    if args.snippet:
        if args.out_dir is not None:
            out_dir = args.out_dir
        elif args.in_tree:
            out_dir = in_tree_frame_dir(release_root, args.snippet)
        else:
            out_dir = default_frame_dir(args.snippet)
        n = extract_images(args.snippet, release_root, out_dir)
        print(f"Extracted {n} frames -> {out_dir}")
        return

    # --all
    if args.out_dir is not None:
        sys.exit("--out_dir is only valid with --snippet; --all writes to "
                 "<release_root>/images/<snippet>/.")
    snippets_file = args.snippets_file or (release_root / "snippets.txt")
    if not snippets_file.exists():
        sys.exit(f"snippets list not found: {snippets_file}")
    snippets = _read_snippets(snippets_file)
    target_root = release_root / "images"
    print(f"Bulk-extracting {len(snippets)} snippet(s) -> {target_root}/")
    failed: list[str] = []
    skipped = 0
    for i, snip in enumerate(snippets, 1):
        out_dir = in_tree_frame_dir(release_root, snip)
        if args.skip_existing and _has_jpegs(out_dir):
            skipped += 1
            print(f"[{i}/{len(snippets)}] {snip}: skip (already extracted)")
            continue
        try:
            n = extract_images(snip, release_root, out_dir)
            print(f"[{i}/{len(snippets)}] {snip}: {n} frames")
        except (FileNotFoundError, subprocess.CalledProcessError) as e:
            print(f"[{i}/{len(snippets)}] {snip}: FAILED ({e})")
            failed.append(snip)
    print(f"Done. {len(snippets) - len(failed) - skipped} extracted, "
          f"{skipped} skipped, {len(failed)} failed.")
    if failed:
        sys.exit(f"{len(failed)} snippet(s) failed; see log above.")


if __name__ == "__main__":
    main()
