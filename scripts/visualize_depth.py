"""Depth-derived point-cloud visualization for individual snippets.

Reads the release tree via reader.Snippet + conventions and produces a
two-panel mp4 per snippet at SOURCE_FPS:

    [left]   Undistorted+cropped image with depth-derived points
             re-projected through PINHOLE intrinsics + camera pose,
             colored by camera-Z.
    [right]  BEV scatter of the same points in vehicle (ROS) coords,
             ego at origin (true bird's-eye, looking down).

3D points come from back-projecting depth.h5 at the depth-canvas
resolution (K scaled accordingly), then transformed CV/RDF -> ROS
vehicle via conventions.M_VEHICLE_FROM_CAMERA.

Usage:
    python scripts/visualize_depth.py --snippet <name>
    python scripts/visualize_depth.py --all
    python scripts/visualize_depth.py --snippet-list snippets.txt
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import os
import traceback
from pathlib import Path

# Support direct execution from a source checkout.
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np

import conventions as C
import reader as R
from scripts.extract_images import default_frame_dir, extract_images as _extract
from viz.undistort import make_undistort_maps, undistort_frame


RELEASE_ROOT = Path(__file__).resolve().parents[1]


# Bird's-eye viewport in vehicle coordinates: X forward, Y left.
BEV_X_RANGE = (-8.0, 35.0)
BEV_Y_RANGE = (-15.0, 15.0)
BEV_GRID_M = 5.0

# Depth gating + reprojection color range (camera Z, metres).
DEPTH_MIN_M = 1.0
DEPTH_MAX_M = 50.0

# Stride over the native depth canvas (~387 x 218). 2 gives ~21k
# samples / frame after gating — dense enough to read scene structure
# without painting over the image.
PIXEL_STRIDE = 2

# Slight floor offset so the road surface itself survives the ego-box
# Ego-vehicle artifact filter (matches scripts/visualize_4d_cloud.py).
EGO_BOX_GROUND_EPS_M = 0.05


def _colormap(values: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    t = np.clip((values - vmin) / max(vmax - vmin, 1e-6), 0.0, 1.0)
    return cv2.applyColorMap(
        (t * 255).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO,
    ).reshape(-1, 3)


def _bev_panel(pts_veh: np.ndarray, w: int, h: int) -> np.ndarray:
    panel = np.full((h, w, 3), 25, dtype=np.uint8)
    xmin, xmax = BEV_X_RANGE
    ymin, ymax = BEV_Y_RANGE

    def to_px(x, y):
        # True bird's-eye (looking DOWN): +Y left in ROS -> screen-left.
        u = ((ymax - y) / (ymax - ymin)) * w
        v = ((xmax - x) / (xmax - xmin)) * h
        return u, v

    for xv in np.arange(xmin, xmax + 1e-6, BEV_GRID_M):
        u0, v0 = to_px(xv, ymin)
        u1, v1 = to_px(xv, ymax)
        cv2.line(panel, (int(u0), int(v0)), (int(u1), int(v1)), (55, 55, 55), 1)
    for yv in np.arange(ymin, ymax + 1e-6, BEV_GRID_M):
        u0, v0 = to_px(xmin, yv)
        u1, v1 = to_px(xmax, yv)
        cv2.line(panel, (int(u0), int(v0)), (int(u1), int(v1)), (55, 55, 55), 1)

    if len(pts_veh):
        col = _colormap(pts_veh[:, 0], 0.0, xmax)
        u = ((ymax - pts_veh[:, 1]) / (ymax - ymin)) * w
        v = ((xmax - pts_veh[:, 0]) / (xmax - xmin)) * h
        m = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        uu = u[m].astype(np.int64)
        vv = v[m].astype(np.int64)
        panel[vv, uu] = col[m]

    eu, ev = to_px(0.0, 0.0)
    cv2.circle(panel, (int(eu), int(ev)), 6, (0, 255, 255), -1)
    cv2.putText(panel, "ego", (int(eu) + 9, int(ev) + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
    return panel


def _ego_garbage_mask(p_cam: np.ndarray, ego) -> np.ndarray:
    # p_cam @ M maps RDF camera coords -> ROS vehicle coords (M is
    # orthonormal so right-multiply equals left-multiply by M.T).
    p_veh = p_cam @ C.M_VEHICLE_FROM_CAMERA
    x_min, x_max = -ego.rear_bumper_offset_m, ego.front_bumper_offset_m
    y_min, y_max = -ego.width_m / 2.0, ego.width_m / 2.0
    z_floor = -ego.camera_height_m + EGO_BOX_GROUND_EPS_M
    z_ceil = -ego.camera_height_m + ego.height_m
    return (
        (p_veh[:, 0] > x_min) & (p_veh[:, 0] < x_max)
        & (p_veh[:, 1] > y_min) & (p_veh[:, 1] < y_max)
        & (p_veh[:, 2] > z_floor) & (p_veh[:, 2] < z_ceil)
    )


def _backproject(depth: np.ndarray, cont: np.ndarray,
                 K_d: np.ndarray, stride: int) -> np.ndarray:
    H, W = depth.shape
    vs, us = np.mgrid[0:H:stride, 0:W:stride]
    z = depth[vs, us]
    c = cont[vs, us]
    valid = c & np.isfinite(z) & (z > DEPTH_MIN_M) & (z < DEPTH_MAX_M)
    us_v = us[valid].astype(np.float64)
    vs_v = vs[valid].astype(np.float64)
    z_v = z[valid].astype(np.float64)
    fx, fy, cx, cy = K_d[0, 0], K_d[1, 1], K_d[0, 2], K_d[1, 2]
    x_v = (us_v - cx) * z_v / fx
    y_v = (vs_v - cy) * z_v / fy
    return np.stack([x_v, y_v, z_v], axis=1)


def render_snippet(release_root: Path, name: str,
                   out_dir: Path, max_frames: int | None) -> str:
    snippet = R.Snippet.load(release_root, name)
    ego = snippet.ego_vehicle
    img_w, img_h = snippet.image_size
    K_full = snippet.K
    K_crop = C.crop_K(K_full)
    crop_w, crop_h = C.VALID_CROP_W, C.VALID_CROP_H

    # Frames live in $TMPDIR (or release_root/images/) and are decoded
    # from video/<snippet>.mp4 on demand. Trigger one extraction up front
    # so the per-frame loop is just disk reads.
    frame_dir = default_frame_dir(name)
    if not (frame_dir / snippet.frame(0).image_name).exists():
        print(f"  extracting frames for {name} -> {frame_dir}")
        _extract(name, release_root, frame_dir)
    undistort_maps = make_undistort_maps()

    bev_w = int(round(crop_w * 0.55))
    out_w = crop_w + bev_w
    out_h = crop_h

    out_dir.mkdir(parents=True, exist_ok=True)
    out_mp4 = out_dir / f"{name}_pseudo_depth.mp4"
    writer = cv2.VideoWriter(
        str(out_mp4), cv2.VideoWriter_fourcc(*"mp4v"),
        float(snippet.fps), (out_w, out_h),
    )
    if not writer.isOpened():
        return f"FAIL {name}: VideoWriter could not open {out_mp4}"

    n_total = snippet.n_frames if max_frames is None else min(max_frames, snippet.n_frames)
    n_written = 0
    pt_counts = []
    for i in range(n_total):
        try:
            img_raw = snippet.image(i)
        except (FileNotFoundError, IOError):
            continue
        img = C.crop_to_valid(undistort_frame(img_raw, undistort_maps))

        depth = snippet.depth(i)
        try:
            cont = snippet.depth_continuity_mask(i).astype(bool)
        except (KeyError, FileNotFoundError):
            cont = np.ones_like(depth, dtype=bool)
        h_d, w_d = depth.shape
        sx = w_d / float(img_w)
        sy = h_d / float(img_h)
        K_d = np.array([
            [K_full[0, 0] * sx, 0.0,               K_full[0, 2] * sx],
            [0.0,               K_full[1, 1] * sy, K_full[1, 2] * sy],
            [0.0,               0.0,               1.0],
        ], dtype=np.float64)

        p_cam = _backproject(depth, cont, K_d, PIXEL_STRIDE)
        if len(p_cam):
            keep = ~_ego_garbage_mask(p_cam, ego)
            p_cam = p_cam[keep]
        p_veh = p_cam @ C.M_VEHICLE_FROM_CAMERA
        pt_counts.append(len(p_veh))

        proj = img.copy()
        if len(p_cam):
            u = K_crop[0, 0] * p_cam[:, 0] / p_cam[:, 2] + K_crop[0, 2]
            v = K_crop[1, 1] * p_cam[:, 1] / p_cam[:, 2] + K_crop[1, 2]
            in_img = (u >= 0) & (u < crop_w) & (v >= 0) & (v < crop_h)
            if np.any(in_img):
                uu = u[in_img].astype(np.int64)
                vv = v[in_img].astype(np.int64)
                zz = p_cam[in_img, 2]
                cols = _colormap(zz, DEPTH_MIN_M, DEPTH_MAX_M)
                for du in (-1, 0, 1):
                    for dv in (-1, 0, 1):
                        uu2 = np.clip(uu + du, 0, crop_w - 1)
                        vv2 = np.clip(vv + dv, 0, crop_h - 1)
                        proj[vv2, uu2] = cols

        bev = _bev_panel(p_veh, bev_w, out_h)
        writer.write(np.concatenate([proj, bev], axis=1))
        n_written += 1

    writer.release()
    median_pts = int(np.median(pt_counts)) if pt_counts else 0
    return (f"OK   {name}: {n_written} frames -> {out_mp4} "
            f"(median pts/frame={median_pts})")


def _worker(args):
    release_root, name, out_dir, max_frames = args
    try:
        return render_snippet(Path(release_root), name, Path(out_dir), max_frames)
    except Exception as e:
        return f"FAIL {name}: {e}\n{traceback.format_exc()}"


def _read_snippet_list(path: Path) -> list[str]:
    out = []
    for ln in path.read_text().splitlines():
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        out.append(ln.split()[0])
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--release-root", type=Path, default=RELEASE_ROOT,
                   help="Root of the roadwork4d_dataset release tree.")
    p.add_argument("--out-dir", type=Path, default=RELEASE_ROOT / "output",
                   help="Where to write <snippet>_pseudo_depth.mp4.")
    p.add_argument("--snippet", type=str, default=None,
                   help="Single snippet name.")
    p.add_argument("--snippet-list", type=Path, default=None,
                   help="File with one snippet name per line.")
    p.add_argument("--all", action="store_true",
                   help="Render every snippet listed in <release_root>/snippets.txt.")
    p.add_argument("--max-frames", type=int, default=None,
                   help="Cap on frames per snippet (debug).")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) // 2))
    args = p.parse_args()

    if args.snippet:
        snippets = [args.snippet]
    elif args.snippet_list:
        snippets = _read_snippet_list(args.snippet_list)
    elif args.all:
        snippets = _read_snippet_list(args.release_root / "snippets.txt")
    else:
        raise SystemExit("Pass one of --snippet / --snippet-list / --all.")
    if not snippets:
        raise SystemExit("No snippets selected.")

    print(f"Rendering pseudo-depth viz for {len(snippets)} snippet(s) "
          f"using release at {args.release_root}")
    payload = [(str(args.release_root), s, str(args.out_dir), args.max_frames)
               for s in snippets]
    if args.workers <= 1 or len(snippets) == 1:
        results = [_worker(x) for x in payload]
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers) as pool:
            results = pool.map(_worker, payload)
    n_fail = sum(1 for r in results if r.startswith("FAIL"))
    for r in results:
        print(r)
    print(f"\nDone. {len(results) - n_fail} OK, {n_fail} FAIL.")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
