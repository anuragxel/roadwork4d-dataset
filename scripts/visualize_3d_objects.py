#!/usr/bin/env python3
"""Render the BEV view (and optionally side-by-side with the ego camera)
for one snippet from the release tree.

Available rendering modes:
  --side_by_side                BEV + raw dashcam, dashcam at native fps
  --ego_view                    dashcam-with-3D-boxes only, at viz fps
  --ego_view --side_by_side     dashcam-with-3D-boxes + BEV, both at viz fps
  (no flags)                    BEV only, at viz fps

All data goes through reader.Snippet. Box drawing uses OpenCV via
viz.box_render.

Output goes to:
  <release_root>/output/<snippet>{_bev,_bev_sbs,_ego,_ego_sbs}.mp4
unless `--output` overrides.
"""

import argparse
from pathlib import Path

# Support direct execution from a source checkout.
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import conventions as C
import reader as R
from viz.bev_renderer import BEVRendererExecutor
from viz.ego_view import render_ego_view_frames
from viz.scene_build import create_combined_scene
from viz.theme import THEMES
from viz.undistort import (
    crop_to_valid, make_undistort_maps, undistort_frame,
)
from viz.video_io import (
    bev_frame_to_bgr, compose_side_by_side, encode_h264, open_source_video,
)


# ---- Configuration --------------------------------------------------------------

RELEASE_ROOT = Path(__file__).resolve().parents[1]

# Output frame rate. In ego-view mode this is also the rate at which 3D
# boxes + ego pose are interpolated between source-fps scene frames.
FPS = 30
DPI = 400
TIME_HORIZON = 4.0     # BEV ego-trajectory horizon in seconds
THEME_NAME = "light"


def _suffix_for_mode(mode: str) -> str:
    return {
        "bev":     "_bev.mp4",
        "sbs":     "_bev_sbs.mp4",
        "ego":     "_ego.mp4",
        "ego_sbs": "_ego_sbs.mp4",
    }[mode]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snippet", required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--side_by_side", action="store_true",
                        help="Render the original camera video next to BEV.")
    parser.add_argument("--ego_view", action="store_true",
                        help="Draw tracked 3D boxes on dashcam frames.")
    parser.add_argument("--crop_margin", type=int, default=0,
                        help="Extra inward shrink (px) on the dashcam crop.")
    parser.add_argument("--png_dir", type=Path, default=None,
                        help="Also save each output frame as PNG in this dir.")
    parser.add_argument("--no_labels", action="store_true",
                        help="Suppress per-box class/score labels.")
    parser.add_argument("--fps", type=int, default=FPS,
                        help=f"Output frame rate (default {FPS}; use {C.SOURCE_FPS} "
                             f"to match the 2D-tracks video for slides).")
    parser.add_argument("--start_time", type=float, default=None,
                        help="Clip start in scene-time seconds (snippet's frame timestamps).")
    parser.add_argument("--end_time", type=float, default=None,
                        help="Clip end in scene-time seconds. Ignored by --side_by_side "
                             "(no --ego_view) since the dashcam is streamed in that mode.")
    args = parser.parse_args()
    fps = args.fps

    snippet = R.Snippet.load(RELEASE_ROOT, args.snippet)
    print(f"Snippet: {snippet}")
    theme = THEMES[THEME_NAME]

    # Determine mode + output path.
    if args.ego_view and args.side_by_side:
        mode = "ego_sbs"
    elif args.ego_view:
        mode = "ego"
    elif args.side_by_side:
        mode = "sbs"
    else:
        mode = "bev"

    out_dir = RELEASE_ROOT / "output"
    if args.output is None:
        args.output = out_dir / f"{args.snippet}{_suffix_for_mode(mode)}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.png_dir is not None:
        args.png_dir.mkdir(parents=True, exist_ok=True)

    # Render ego-view frames if needed.
    ego_frames = None
    if mode in ("ego", "ego_sbs"):
        print(f"Rendering ego-view at {fps} fps ({len(snippet.categories)} classes)...")
        ego_frames = render_ego_view_frames(
            snippet, target_fps=fps,
            palette_rgb=theme.palette,
            crop_margin=args.crop_margin,
            show_labels=not args.no_labels,
        )
        if not ego_frames:
            sys.exit("Error: no ego-view frames rendered.")

    # Render BEV frames if needed.
    bev_frames = None
    if mode != "ego":
        print(f"Building BEV scene + rendering frames at {fps} fps...")
        scene = create_combined_scene(snippet, fps=float(snippet.fps))
        executor = BEVRendererExecutor(
            scene=scene,
            reasonings=None,
            gt_path_traj=scene.ego.traj,
            vid_fps=fps,
            time_horizon=TIME_HORIZON,
            sample_rate=float(snippet.fps),
            dpi=DPI,
        )
        bev_frames = [bev_frame_to_bgr(f) for f in executor.render_frames()]

    # Clip rendered frame lists to [start_time, end_time]. Both renderers
    # emit frame i at scene_ts[0] + i / fps, so the same slice applies.
    if args.start_time is not None or args.end_time is not None:
        scene_ts = [snippet.frame(i).timestamp_s for i in range(snippet.n_frames)]
        t_origin = float(scene_ts[0])
        t_last = float(scene_ts[-1])
        t0 = t_origin if args.start_time is None else max(t_origin, args.start_time)
        t1 = t_last if args.end_time is None else min(t_last, args.end_time)
        if t0 >= t1:
            sys.exit(f"Empty clip window: [{t0:.2f}, {t1:.2f}]s "
                     f"(scene spans [{t_origin:.2f}, {t_last:.2f}]s).")
        i0 = max(0, int(round((t0 - t_origin) * fps)))
        i1 = int(round((t1 - t_origin) * fps)) + 1
        print(f"Clipping to scene-time [{t0:.2f}, {t1:.2f}]s -> frames [{i0}:{i1}].")
        if ego_frames is not None:
            ego_frames = ego_frames[i0:min(i1, len(ego_frames))]
        if bev_frames is not None:
            bev_frames = bev_frames[i0:min(i1, len(bev_frames))]
        if mode == "sbs":
            print("  note: --start_time/--end_time only clipped BEV; dashcam "
                  "is streamed in sbs mode and plays full-length.")

    # Mode-specific output.
    if mode == "bev":
        n = encode_h264(args.output, fps, bev_frames, png_dir=args.png_dir)
        print(f"Saved BEV video to {args.output}")
        return

    if mode == "ego":
        n = encode_h264(args.output, fps, ego_frames, png_dir=args.png_dir)
        print(f"Saved ego-view video to {args.output}")
        return

    if mode == "ego_sbs":
        n_pairs = min(len(ego_frames), len(bev_frames))
        if len(ego_frames) != len(bev_frames):
            print(f"  warn: ego ({len(ego_frames)}) and BEV ({len(bev_frames)}) "
                  f"frame counts differ, truncating to {n_pairs}")
        composed = (
            compose_side_by_side(ego_frames[i], bev_frames[i])
            for i in range(n_pairs)
        )
        n = encode_h264(args.output, fps, composed, png_dir=args.png_dir)
        print(f"Saved ego+BEV video to {args.output}")
        return

    # mode == "sbs": dashcam at its native fps, repeat BEV frames.
    n_bev = len(bev_frames)
    src_mp4 = RELEASE_ROOT / "video" / f"{args.snippet}.mp4"
    cap, src_fps, n_src = open_source_video(src_mp4)
    print(f"Streaming dashcam at {src_fps:.2f} fps ({n_src} frames) -> "
          f"repeating each of {n_bev} BEV frames ~{n_src / max(n_bev, 1):.1f}x.")

    K = snippet.K
    img_w, img_h = snippet.image_size

    def _sbs_frames():
        try:
            ret, first_orig = cap.read()
            if not ret:
                raise RuntimeError("Failed to read the first dashcam frame.")
            undistort_maps = make_undistort_maps(K, img_w, img_h)
            valid_crop = (
                C.VALID_CROP_X + args.crop_margin,
                C.VALID_CROP_Y + args.crop_margin,
                max(C.VALID_CROP_W - 2 * args.crop_margin, 0),
                max(C.VALID_CROP_H - 2 * args.crop_margin, 0),
            )
            first_orig = crop_to_valid(
                undistort_frame(first_orig, undistort_maps), valid_crop,
            )
            yield compose_side_by_side(first_orig, bev_frames[0])
            i = 1
            while True:
                ret, orig = cap.read()
                if not ret:
                    break
                orig = crop_to_valid(
                    undistort_frame(orig, undistort_maps), valid_crop,
                )
                bev_idx = min(
                    int(round(i * (n_bev - 1) / max(n_src - 1, 1))),
                    n_bev - 1,
                )
                yield compose_side_by_side(orig, bev_frames[bev_idx])
                i += 1
        finally:
            cap.release()

    n = encode_h264(args.output, src_fps, _sbs_frames(), png_dir=args.png_dir)
    print(f"Saved BEV+dashcam video to {args.output}")


if __name__ == "__main__":
    main()
