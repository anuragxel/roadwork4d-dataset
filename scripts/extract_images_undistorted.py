#!/usr/bin/env python3
"""Extract undistorted + valid-cropped frames into one flat folder.

Unlike `scripts/extract_images.py` (raw SIMPLE_RADIAL frames, ffmpeg, per-snippet
dirs), this produces PINHOLE-canvas crops that match the projection geometry
(`viz.undistort`: undistort_frame + crop_to_valid) — the right input for
models and for pixel-space comparison against projected annotations.

Output: <out_dir>/<snippet>__seq_XXXXXX.jpg  (1-indexed like extract_images).
Requires raw frames to exist (run `scripts/extract_images.py --all` first); reads
them via `reader.image()`. Skips existing files, so it is resumable.

Usage:
    # every annotated frame of every snippet in snippets.txt:
    python scripts/extract_images_undistorted.py --all --out_dir /data/undist

    # frames 25..100, every 5th, for a list of snippets:
    python scripts/extract_images_undistorted.py --snippet_list train.txt \
        --frame_start 25 --frame_end 100 --frame_step 5 --out_dir /data/undist
"""

import argparse
import os
import sys
from multiprocessing import Pool
from pathlib import Path

# Support direct execution from a source checkout.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

import conventions as C
import reader as R
from viz.undistort import make_undistort_maps, undistort_frame, crop_to_valid

ROOT = Path(__file__).resolve().parents[1]
_undist = None                       # Per-worker cache; assumes common intrinsics.


def _do_snippet(job):
    global _undist
    name, (fs, fe, step), out_dir = job
    s = R.Snippet.load(ROOT, name)
    if _undist is None:
        _undist = make_undistort_maps(s.K, *s.image_size)
    crop = (C.VALID_CROP_X, C.VALID_CROP_Y, C.VALID_CROP_W, C.VALID_CROP_H)
    last = s.n_frames - 1 if fe is None else min(fe, s.n_frames - 1)
    n = 0
    for fi in range(fs, last + 1, step):
        dst = Path(out_dir) / f"{name}__seq_{fi + 1:06d}.jpg"
        if dst.exists():
            continue
        img = crop_to_valid(undistort_frame(s.image(fi), _undist), crop)
        tmp = dst.with_name("." + dst.name)      # keeps .jpg ext for imwrite
        cv2.imwrite(str(tmp), img)
        os.replace(tmp, dst)                     # atomic: no truncated dst
        n += 1
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--all", action="store_true",
                    help="every snippet in snippets.txt")
    ap.add_argument("--snippet", default=None)
    ap.add_argument("--snippet_list", default=None,
                    help="file with one snippet name per line")
    ap.add_argument("--frame_start", type=int, default=None)
    ap.add_argument("--frame_end", type=int, default=None)
    ap.add_argument("--frame_step", type=int, default=1)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    if args.frame_step < 1:
        raise SystemExit("--frame_step must be >= 1")

    if args.snippet:
        snips = [args.snippet]
    elif args.snippet_list:
        snips = [l.strip() for l in open(args.snippet_list) if l.strip()]
    elif args.all:
        snips = [l.split()[0] for l in open(ROOT / "snippets.txt") if l.strip()]
    else:
        raise SystemExit("pass --all, --snippet, or --snippet_list")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    window = (args.frame_start or 0, args.frame_end, args.frame_step)
    jobs = [(name, window, str(out_dir)) for name in snips]
    total = 0
    with Pool(args.workers) as pool:
        for i, n in enumerate(pool.imap_unordered(_do_snippet, jobs, chunksize=8)):
            total += n
            if (i + 1) % 200 == 0:
                print(f"  {i + 1}/{len(jobs)} snippets")
    print(f"done: wrote {total} new jpgs -> {out_dir}")


if __name__ == "__main__":
    main()
