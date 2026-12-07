#!/usr/bin/env python3
"""Render separate overlays for static and dynamic objects.

Static work-zone objects are shown in red, and vehicles and pedestrians are
shown in blue. Videos are written to output/<snippet>_static.mp4 and
output/<snippet>_dynamic.mp4.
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
from viz.video_io import encode_h264

# ---- Configuration ---------------------------------------------------------------

RELEASE_ROOT = Path(__file__).resolve().parents[1]
FPS = C.SOURCE_FPS
MASK_ALPHA = 0.40
BBOX_THICKNESS = 2
SCORE_THRESHOLD = 0.30

COLOR_STATIC_BGR = (60, 60, 220)    # translucent red  (BGR)
COLOR_DYNAMIC_BGR = (220, 120, 40)  # translucent blue (BGR)

SNIPPET = "phoenix_3260d0e922e54187bcb2171a24e885ec_000000_13770_snippet"

# ---- helpers ----------------------------------------------------------------

def _decode_rle(rle):
    rle_in = dict(rle)
    if isinstance(rle_in.get("counts"), str):
        rle_in["counts"] = rle_in["counts"].encode("utf-8")
    return mask_utils.decode(rle_in)


def _ensure_frames_extracted(snippet_name: str) -> Path:
    from scripts.extract_images import default_frame_dir
    frame_dir = default_frame_dir(snippet_name)
    if (frame_dir / "seq_000001.jpg").exists():
        return frame_dir
    print(f"Extracting frames -> {frame_dir}")
    frame_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error",
         "-i", str(RELEASE_ROOT / "video" / f"{snippet_name}.mp4"),
         "-vf", f"fps={FPS}", "-q:v", "2",
         str(frame_dir / "seq_%06d.jpg")],
        check=True, stdin=subprocess.DEVNULL,
    )
    return frame_dir


def _coco_to_conv_id(coco_categories):
    out = {}
    for c in coco_categories:
        try:
            out[int(c["id"])] = C.category_id(c["name"])
        except KeyError:
            pass
    return out


def _draw(img_bgr, det, color_bgr):
    mask = _decode_rle(det["mask_rle"])
    h, w = img_bgr.shape[:2]
    if mask.shape != (h, w):
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
    if mask.any():
        overlay = img_bgr.copy()
        overlay[mask > 0] = color_bgr
        cv2.addWeighted(overlay, MASK_ALPHA, img_bgr, 1.0 - MASK_ALPHA, 0, dst=img_bgr)
    x0, y0, x1, y1 = det["bbox_xyxy"]
    cv2.rectangle(img_bgr,
                  (int(round(x0)), int(round(y0))),
                  (int(round(x1)), int(round(y1))),
                  color_bgr, BBOX_THICKNESS, lineType=cv2.LINE_AA)


# ---- main -------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--snippet", default=SNIPPET)
    parser.add_argument("--start_time", type=float, default=None)
    parser.add_argument("--end_time", type=float, default=None)
    args = parser.parse_args()

    snippet = R.Snippet.load(RELEASE_ROOT, args.snippet)
    tracking = snippet.tracking_2d()
    coco_to_conv = _coco_to_conv_id(tracking["categories"])
    name_to_image_id = {im["file_name"]: im["id"] for im in tracking["images"]}

    static_by_image = {}
    dynamic_by_image = {}
    for ann in tracking["annotations"]:
        if float(ann.get("score", 1.0)) < SCORE_THRESHOLD:
            continue
        coco_cat = int(ann["category_id"])
        if coco_cat not in coco_to_conv:
            continue
        conv_id = coco_to_conv[coco_cat]
        kind = C.CATEGORIES[conv_id].kind
        x, y, w, h = ann["bbox"]
        det = {
            "bbox_xyxy": (float(x), float(y), float(x + w), float(y + h)),
            "mask_rle": ann["segmentation"],
        }
        target = static_by_image if kind == "static" else dynamic_by_image
        target.setdefault(int(ann["image_id"]), []).append(det)

    n_s = sum(len(v) for v in static_by_image.values())
    n_d = sum(len(v) for v in dynamic_by_image.values())
    print(f"Static detections: {n_s}, Dynamic detections: {n_d}")

    frame_dir = _ensure_frames_extracted(args.snippet)

    n_frames = snippet.n_frames
    scene_ts = np.array([snippet.frame(i).timestamp_s for i in range(n_frames)],
                        dtype=np.float64)
    t0 = float(scene_ts[0]) if args.start_time is None else max(float(scene_ts[0]), args.start_time)
    t1 = float(scene_ts[-1]) if args.end_time is None else min(float(scene_ts[-1]), args.end_time)
    frame_idx_start = int(np.searchsorted(scene_ts, t0, side="left"))
    frame_idx_end = int(np.searchsorted(scene_ts, t1, side="right"))

    out_dir = RELEASE_ROOT / "output"
    out_dir.mkdir(parents=True, exist_ok=True)

    def _make_frames(by_image, color_bgr):
        for i in range(frame_idx_start, frame_idx_end):
            fr = snippet.frame(i)
            img_bgr = cv2.imread(str(frame_dir / fr.image_name))
            if img_bgr is None:
                continue
            image_id = name_to_image_id.get(fr.image_name)
            if image_id is not None:
                for det in by_image.get(image_id, []):
                    _draw(img_bgr, det, color_bgr)
            yield img_bgr

    out_static = out_dir / f"{args.snippet}_static.mp4"
    n = encode_h264(out_static, FPS, _make_frames(static_by_image, COLOR_STATIC_BGR))
    print(f"Static  -> {out_static} ({n} frames)")

    out_dynamic = out_dir / f"{args.snippet}_dynamic.mp4"
    n = encode_h264(out_dynamic, FPS, _make_frames(dynamic_by_image, COLOR_DYNAMIC_BGR))
    print(f"Dynamic -> {out_dynamic} ({n} frames)")


if __name__ == "__main__":
    main()
