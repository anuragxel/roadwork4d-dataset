"""Camera-view rendering with interpolated 3D object annotations.

Frames are decoded with ffmpeg and annotated using OpenCV. Translations
are interpolated linearly, and rotations use spherical linear interpolation.
"""

import os
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

import conventions as C
from viz.box_render import draw_annotations
from viz.interpolators import (
    build_ego_interpolators,
    build_instance_interpolators,
    ego_T_at,
)
from viz.undistort import (
    crop_to_valid, make_undistort_maps,
    undistort_frame,
)


def _make_valid_crop_with_margin(margin: int):
    """Default valid crop (from conventions) shrunk inward by `margin`
    pixels per side. None if margin makes the rect empty.
    """
    x = C.VALID_CROP_X + margin
    y = C.VALID_CROP_Y + margin
    w = max(C.VALID_CROP_W - 2 * margin, 0)
    h = max(C.VALID_CROP_H - 2 * margin, 0)
    if w <= 0 or h <= 0:
        return None
    return (x, y, w, h)


def render_ego_view_frames(
    snippet,
    target_fps: int,
    palette_rgb: np.ndarray,
    crop_margin: int = 0,
    show_labels: bool = False,
) -> list[np.ndarray]:
    """Render dashcam frames at `target_fps` with tracked 3D boxes drawn.

    Returns a list of BGR uint8 frames, one per query timestamp.
    Frame extraction is done at `target_fps` (not source_fps), so the
    output stream is dense — no duplicates.

    `palette_rgb`: (N, 3) uint8 — per-class colors. Use
    `conventions.PALETTE_DARK` / `PALETTE_LIGHT` or the chosen
    theme.palette.
    """
    K = snippet.K
    img_w, img_h = snippet.image_size
    snippet_name = snippet.snippet_name
    class_names = [c.name for c in snippet.categories]

    # Source-fps scene timestamps (for interpolators).
    n_scene = snippet.n_frames
    scene_ts = np.array(
        [snippet.frame(i).timestamp_s for i in range(n_scene)],
        dtype=np.float64,
    )

    # Query timestamps at target_fps.
    t0, t1 = float(scene_ts[0]), float(scene_ts[-1])
    query_ts = np.arange(t0, t1, 1.0 / float(target_fps), dtype=np.float64)
    n_query = len(query_ts)

    # Interpolators over per-frame ECEF poses + tracks.
    ego_trans_interp, ego_slerp = build_ego_interpolators(snippet)
    instance_trajs = {
        **build_instance_interpolators(snippet, kind="dynamic"),
        **build_instance_interpolators(snippet, kind="static"),
    }

    # Decode at the requested render rate rather than the 5 Hz scene rate.
    # Cache frames by snippet and rate on local storage to avoid stale reads
    # after network-filesystem writes.
    release_root = Path(__file__).resolve().parent.parent
    frame_dir = (Path(tempfile.gettempdir()) / "roadwork4d_ego_view"
                 / f"{snippet_name}_{target_fps}fps")
    first_img = frame_dir / "seq_000001.jpg"
    extracted_here = not first_img.exists()
    if extracted_here:
        import subprocess
        video_path = release_root / "video" / f"{snippet_name}.mp4"
        if not video_path.exists():
            raise FileNotFoundError(
                f"{video_path} missing — needed for --ego_view"
            )
        frame_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error",
             "-i", str(video_path),
             "-vf", f"fps={target_fps}",
             "-q:v", "2",
             str(frame_dir / "seq_%06d.jpg")],
            check=True,
            stdin=subprocess.DEVNULL,
        )

    rendered = []
    missing = 0
    undistort_maps = None
    valid_crop = None
    for i in range(n_query):
        # ffmpeg's `-vf fps=N` emits seq_000001.jpg, seq_000002.jpg, ...
        img_path = frame_dir / f"seq_{i + 1:06d}.jpg"
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            missing += 1
            continue
        if undistort_maps is None:
            h, w = img_bgr.shape[:2]
            undistort_maps = make_undistort_maps(K, w, h)
            valid_crop = _make_valid_crop_with_margin(crop_margin)
        img_bgr = undistort_frame(img_bgr, undistort_maps)

        t = float(query_ts[i])
        ego_T = ego_T_at(t, ego_trans_interp, ego_slerp)

        # Build annotation list (raw dicts in the same shape draw_annotations
        # expects). Pulls the interpolated translation + rotation per
        # instance at this query time.
        annotations = []
        for iid, meta in instance_trajs.items():
            if t < meta["t_start"] - 1e-6 or t > meta["t_end"] + 1e-6:
                continue
            t_q = float(min(max(t, meta["t_start"]), meta["t_end"]))
            trans = meta["trans_interp"](t_q)
            q_xyzw = meta["slerp"]([t_q]).as_quat()[0]
            annotations.append({
                "instance_id": iid,
                "translation": trans.tolist(),
                "rotation":    C.quat_xyzw_to_wxyz(q_xyzw).tolist(),
                "size":        meta["size"].tolist(),
                "category":    meta["category"],
            })

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil = draw_annotations(
            img_rgb, annotations, ego_T, K, class_names, palette_rgb,
            line_thickness=2, show_labels=show_labels,
        )
        # Crop after drawing so box pixel positions don't need translating.
        pil = crop_to_valid(pil, valid_crop)
        rendered.append(cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR))

    if missing:
        print(f"  warn: {missing}/{n_query} ego-view frames missing on disk")

    if extracted_here and not os.environ.get("KEEP_FRAMES"):
        shutil.rmtree(frame_dir, ignore_errors=True)

    return rendered
