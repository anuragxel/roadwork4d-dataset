"""H.264 video encoding, frame conversion, and side-by-side composition."""

import sys
from pathlib import Path

import av
import cv2
import numpy as np


def encode_h264(path, fps, frames, *, png_dir=None, crf=18) -> int:
    """Encodes BGR frames as an H.264 MP4 using PyAV.

    Frame dimensions are cropped to even values for yuv420p encoding.

    Args:
        path: Destination video path.
        fps: Output frame rate.
        frames: Iterable of BGR uint8 image arrays.
        png_dir: Optional directory for individual PNG frames.
        crf: Constant rate factor passed to the libx264 encoder.

    Returns:
        The number of encoded frames.

    Raises:
        SystemExit: The frame iterable is empty.
    """
    frames = iter(frames)
    first = next(frames, None)
    if first is None:
        sys.exit(f"No frames to encode -> {path}")
    h, w = first.shape[:2]
    h_enc, w_enc = h - (h & 1), w - (w & 1)   # libx264 + yuv420p needs even dims
    crop = (h_enc, w_enc) != (h, w)
    container = av.open(str(path), "w")
    stream = container.add_stream(
        "libx264", rate=fps, options={"crf": str(crf)},
    )
    stream.width, stream.height = w_enc, h_enc
    stream.pix_fmt = "yuv420p"

    def _write(idx, bgr):
        if crop:
            bgr = bgr[:h_enc, :w_enc]
        av_frame = av.VideoFrame.from_ndarray(bgr, format="bgr24")
        for packet in stream.encode(av_frame):
            container.mux(packet)
        if png_dir is not None:
            cv2.imwrite(str(Path(png_dir) / f"frame_{idx:06d}.png"), bgr)

    _write(0, first)
    n = 1
    for bgr in frames:
        _write(n, bgr)
        n += 1
    for packet in stream.encode():
        container.mux(packet)
    container.close()
    return n


def bev_frame_to_bgr(frame: np.ndarray) -> np.ndarray:
    """Normalize a BEV renderer output (RGB[A] float / uint8) to uint8 BGR."""
    if frame.shape[-1] == 4:
        frame = frame[:, :, :3]
    if frame.dtype != np.uint8:
        if frame.max() <= 1.0:
            frame = (frame * 255).astype(np.uint8)
        else:
            frame = frame.astype(np.uint8)
    return cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)


def compose_side_by_side(orig_bgr: np.ndarray, bev_bgr: np.ndarray) -> np.ndarray:
    """Resize the camera frame to BEV height and hstack."""
    target_h = bev_bgr.shape[0]
    orig_h, orig_w = orig_bgr.shape[:2]
    new_w = int(round(orig_w * target_h / orig_h))
    orig_resized = cv2.resize(orig_bgr, (new_w, target_h))
    return np.hstack([orig_resized, bev_bgr])


def open_source_video(video_path):
    """Open a dashcam mp4. Returns (cv2.VideoCapture, fps, n_frames)."""
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found at {video_path}")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open {video_path}.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    return cap, fps, n_frames
