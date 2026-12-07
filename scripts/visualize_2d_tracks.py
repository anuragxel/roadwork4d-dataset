#!/usr/bin/env python3
"""Render 2D bounding boxes and masks on raw dashcam frames.

Annotations are loaded from tracking_2d/<snippet>.json. Masks and boxes use
the original distorted image coordinates, so frames are not undistorted.
Colors follow the dataset category palette, and labels include track IDs.

Usage:
    python scripts/visualize_2d_tracks.py --snippet <name>
    python scripts/visualize_2d_tracks.py --snippet <name> --start_time 0 --end_time 5

Output:
    output/<snippet>_2d_tracks.mp4
"""

import argparse
import subprocess
from pathlib import Path

# Support direct execution from a source checkout.
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
from pycocotools import mask as mask_utils

import conventions as C
import reader as R
from viz.theme import THEMES
from viz.video_io import encode_h264


# ---- Configuration --------------------------------------------------------------

RELEASE_ROOT = Path(__file__).resolve().parents[1]

# Source FPS: the 2D tracks ship at 5 Hz (one detection set per source
# frame). Output mp4 plays at the same rate.
FPS = C.SOURCE_FPS

# Mask compositing alpha (0..1). 0.0 = no fill, 1.0 = opaque.
MASK_ALPHA = 0.45

# Bbox line thickness (px).
BBOX_THICKNESS = 2

# Label font scale + thickness (cv2.putText). Roughly 18 px tall at 0.55.
LABEL_FONT_SCALE = 0.55
LABEL_FONT_THICKNESS = 1
LABEL_PADDING_PX = 4

# Color theme — same hues as the cockpit/4D visualizers so a class is
# the same color everywhere.
THEME_NAME = "dark"

# Drop very-low-confidence detections so the overlay isn't noisy.
SCORE_THRESHOLD = 0.30


# ---- helpers --------------------------------------------------------------

def _decode_rle(rle):
    """COCO RLE -> binary mask. Handles unicode 'counts' from JSON loads."""
    rle_in = dict(rle)
    if isinstance(rle_in.get("counts"), str):
        rle_in["counts"] = rle_in["counts"].encode("utf-8")
    return mask_utils.decode(rle_in)


def _ensure_frames_extracted(snippet_name: str) -> Path:
    """Decode video/<snippet>.mp4 to per-frame JPEGs in $TMPDIR.
    Returns the per-snippet frame directory.
    """
    from scripts.extract_images import default_frame_dir
    frame_dir = default_frame_dir(snippet_name)
    first = frame_dir / "seq_000001.jpg"
    if first.exists():
        return frame_dir
    print(f"Extracting raw dashcam frames at {FPS} fps -> {frame_dir}")
    frame_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-i", str(RELEASE_ROOT / "video" / f"{snippet_name}.mp4"),
         "-vf", f"fps={FPS}",
         "-q:v", "2",
         str(frame_dir / "seq_%06d.jpg")],
        check=True,
        stdin=subprocess.DEVNULL,
    )
    return frame_dir


def _coco_to_conv_id_map(coco_categories):
    """Build coco_id (1..11) -> conventions category_id (0..10) map."""
    out = {}
    for c in coco_categories:
        try:
            out[int(c["id"])] = C.category_id(c["name"])
        except KeyError:
            # Drop rather than fail — the mapping check at startup
            # asserts coverage; this is a defensive fallback for novel
            # snippets that introduce a new category.
            print(f"WARN: COCO category {c['id']!r}={c['name']!r} not in "
                  f"conventions taxonomy; detections of this class will "
                  f"be skipped.", file=sys.stderr)
    return out


def _draw_one_detection(img_bgr, det, color_bgr, conv_name, show_label=True):
    """Composite mask + bbox + label for one detection in place."""
    # Mask: semi-transparent fill over the union region.
    mask = _decode_rle(det["mask_rle"])
    h, w = img_bgr.shape[:2]
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    if mask.any():
        overlay = img_bgr.copy()
        overlay[mask > 0] = color_bgr
        cv2.addWeighted(overlay, MASK_ALPHA, img_bgr, 1.0 - MASK_ALPHA,
                        0, dst=img_bgr)

    # Bbox.
    x0, y0, x1, y1 = det["bbox_xyxy"]
    p0 = (int(round(x0)), int(round(y0)))
    p1 = (int(round(x1)), int(round(y1)))
    cv2.rectangle(img_bgr, p0, p1, color_bgr, BBOX_THICKNESS,
                  lineType=cv2.LINE_AA)

    if not show_label:
        return

    # Label: "category #track_id" above the bbox (or below if it'd clip top).
    label = f"{conv_name} #{det['track_id']}"
    (tw, th), baseline = cv2.getTextSize(
        label, cv2.FONT_HERSHEY_SIMPLEX,
        LABEL_FONT_SCALE, LABEL_FONT_THICKNESS,
    )
    pad = LABEL_PADDING_PX
    label_y = p0[1] - pad
    if label_y - th - pad < 0:
        label_y = p1[1] + th + pad
    label_x = p0[0]
    bg_p0 = (label_x, label_y - th - pad)
    bg_p1 = (label_x + tw + 2 * pad, label_y + pad)
    cv2.rectangle(img_bgr, bg_p0, bg_p1, color_bgr, -1)
    # Black text on the colored pill — readable across all palette hues.
    cv2.putText(img_bgr, label, (label_x + pad, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                LABEL_FONT_SCALE, (0, 0, 0),
                LABEL_FONT_THICKNESS, lineType=cv2.LINE_AA)


# ---- main ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snippet", required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--start_time", type=float, default=None)
    parser.add_argument("--end_time", type=float, default=None)
    parser.add_argument("--score_threshold", type=float,
                        default=SCORE_THRESHOLD,
                        help=f"Drop detections with score below this (default {SCORE_THRESHOLD}).")
    parser.add_argument("--no_labels", action="store_true",
                        help="Suppress per-box class/track_id labels.")
    args = parser.parse_args()

    snippet = R.Snippet.load(RELEASE_ROOT, args.snippet)
    theme = THEMES[THEME_NAME]
    print(f"Snippet: {snippet}")

    # Load + index 2D tracking data.
    tracking = snippet.tracking_2d()
    coco_to_conv = _coco_to_conv_id_map(tracking["categories"])
    name_to_image_id = {im["file_name"]: im["id"] for im in tracking["images"]}

    # Group annotations by image_id.
    by_image = {}
    n_dropped_score = 0
    for ann in tracking["annotations"]:
        score = float(ann.get("score", 1.0))
        if score < args.score_threshold:
            n_dropped_score += 1
            continue
        coco_cat = int(ann["category_id"])
        if coco_cat not in coco_to_conv:
            continue
        x, y, w, h = ann["bbox"]
        by_image.setdefault(int(ann["image_id"]), []).append({
            "track_id":   int(ann.get("track_id", -1)),
            "coco_cat":   coco_cat,
            "conv_cat":   coco_to_conv[coco_cat],
            "bbox_xyxy":  (float(x), float(y), float(x + w), float(y + h)),
            "mask_rle":   ann["segmentation"],
            "score":      score,
        })

    n_dets = sum(len(v) for v in by_image.values())
    print(f"-- 2D detections: {n_dets} kept / "
          f"{n_dropped_score} dropped (score < {args.score_threshold:.2f})")

    # Make sure raw frames exist on disk.
    frame_dir = _ensure_frames_extracted(args.snippet)

    # Time window.
    n_frames = snippet.n_frames
    scene_ts = np.array([snippet.frame(i).timestamp_s for i in range(n_frames)],
                        dtype=np.float64)
    t0 = float(scene_ts[0]) if args.start_time is None else max(float(scene_ts[0]), args.start_time)
    t1 = float(scene_ts[-1]) if args.end_time is None else min(float(scene_ts[-1]), args.end_time)
    if t0 >= t1:
        sys.exit(f"Empty clip window: [{t0:.2f}, {t1:.2f}]s")
    frame_idx_start = int(np.searchsorted(scene_ts, t0, side="left"))
    frame_idx_end = int(np.searchsorted(scene_ts, t1, side="right"))

    # Output.
    if args.output is None:
        args.output = RELEASE_ROOT / "output" / f"{args.snippet}_2d_tracks.mp4"
    args.output.parent.mkdir(parents=True, exist_ok=True)

    palette = theme.palette  # (N, 3) RGB uint8

    def _frames():
        for i in range(frame_idx_start, frame_idx_end):
            fr = snippet.frame(i)
            img_path = frame_dir / fr.image_name
            img_bgr = cv2.imread(str(img_path))
            if img_bgr is None:
                continue
            # Look up image_id by file_name (COCO image_id ≠ frame_id in
            # general — COCO ids are global across the dataset).
            image_id = name_to_image_id.get(fr.image_name)
            if image_id is not None:
                for det in by_image.get(image_id, []):
                    rgb = palette[det["conv_cat"] % len(palette)]
                    bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))
                    _draw_one_detection(
                        img_bgr, det, bgr,
                        conv_name=C.category_name(det["conv_cat"]),
                        show_label=not args.no_labels,
                    )
            yield img_bgr

    n_written = encode_h264(args.output, FPS, _frames())
    print(f"Saved 2D-tracks video to {args.output} ({n_written} frames).")


if __name__ == "__main__":
    main()
