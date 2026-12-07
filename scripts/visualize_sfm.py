#!/usr/bin/env python3
"""Sanity-check the SfM package: project sfm_points3D() onto camera frames.

For each requested frame, the sparse COLMAP cloud is projected through that
frame's registered view (`Snippet.sfm_images()`, world->camera in ECEF) and
the PINHOLE K onto the undistorted valid-cropped image. Points are colored
by camera distance (warm = near, cool = far). Static structure should snap
onto image edges; dynamic objects should show background points bleeding
through, since the reconstruction is static.

Usage:
    python scripts/visualize_sfm.py --snippet <name>                 # middle frame
    python scripts/visualize_sfm.py --snippet <name> --frames 20,105
    # -> output/<snippet>_sfm_XXX.jpg
"""

import argparse
from pathlib import Path

# Support direct execution from a source checkout.
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

import conventions as C
from reader import Snippet
from viz.annotate import draw_chip
from viz.undistort import crop_to_valid, make_undistort_maps, undistort_frame

ROOT = Path(__file__).resolve().parents[1]


def render_sfm_overlay(s: Snippet, frame_id: int, min_track: int = 3,
                       near_m: float = 3.0) -> np.ndarray:
    """Undistorted valid-cropped frame with the SfM cloud projected onto it."""
    pts = s.sfm_points3D()
    xyz = pts["xyz"][pts["track_length"] >= min_track]
    im = {v.name: v for v in s.sfm_images()}[s.frame(frame_id).image_name]

    cam = xyz @ C.quat_wxyz_to_rotmat(im.qvec_wxyz).T + im.tvec
    z = cam[:, 2]
    vis = z > 0.5
    u = s.K[0, 0] * cam[vis, 0] / z[vis] + s.K[0, 2] - C.VALID_CROP_X
    v = s.K[1, 1] * cam[vis, 1] / z[vis] + s.K[1, 2] - C.VALID_CROP_Y
    zv = z[vis]
    inside = (u >= 0) & (u < C.VALID_CROP_W) & (v >= 0) & (v < C.VALID_CROP_H)
    u, v, zv = u[inside], v[inside], zv[inside]

    maps = make_undistort_maps(s.K, *s.image_size)
    img = crop_to_valid(undistort_frame(s.image(frame_id), maps),
                        (C.VALID_CROP_X, C.VALID_CROP_Y,
                         C.VALID_CROP_W, C.VALID_CROP_H))

    # Turbo on inverse depth: near_m and closer saturates the warm end.
    t = np.clip((near_m / np.maximum(zv, near_m)), 0, 1)
    cols = cv2.applyColorMap((t * 255).astype(np.uint8).reshape(-1, 1),
                             cv2.COLORMAP_TURBO)
    for k in np.argsort(-zv):                      # far first so near wins
        c = tuple(int(x) for x in cols[k, 0])
        cv2.circle(img, (int(round(u[k])), int(round(v[k]))), 2, c, -1,
                   cv2.LINE_AA)
    draw_chip(img, f"{s.city} · frame {frame_id} · {len(u)} SfM points")
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snippet", required=True)
    ap.add_argument("--frames", default=None,
                    help="comma-separated frame ids (default: middle frame)")
    ap.add_argument("--out_dir", default=str(ROOT / "output"))
    ap.add_argument("--min_track", type=int, default=3,
                    help="drop points observed in fewer registered views")
    args = ap.parse_args()

    s = Snippet.load(ROOT, args.snippet)
    fids = ([int(x) for x in args.frames.split(",")] if args.frames
            else [s.n_frames // 2])
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for fid in fids:
        img = render_sfm_overlay(s, fid, min_track=args.min_track)
        out = out_dir / f"{args.snippet}_sfm_{fid:03d}.jpg"
        cv2.imwrite(str(out), img)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
