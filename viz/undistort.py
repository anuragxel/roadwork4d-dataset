"""Image remapping from SIMPLE_RADIAL distortion to a pinhole camera model.

Raw video frames use radial distortion. Depth, camera poses, and 3D tracks
use pinhole intrinsics. Remap raw frames before comparing image pixels with
projected 3D annotations.

OpenCV uses distortion coefficients [k1, 0, 0, 0, 0] to represent the radial
model. Remapping arrays are cached by intrinsics, image size, and k1.
"""

from functools import lru_cache

import cv2
import numpy as np

import conventions as C


@lru_cache(maxsize=4)
def _cached_maps(fx, fy, cx, cy, w, h, k1):
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
    D = np.array([k1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return cv2.initUndistortRectifyMap(K, D, None, K, (w, h), cv2.CV_16SC2)


def make_undistort_maps(K=None, w=None, h=None, k1=None):
    """Return `(map1, map2)` for `cv2.remap`. Uses the default
    intrinsics, image size, and distortion from conventions when omitted.
    """
    if K is None:
        K = C.K_matrix()
    if w is None:
        w = C.IMAGE_W
    if h is None:
        h = C.IMAGE_H
    if k1 is None:
        k1 = C.DISTORTION_K1
    if not k1:
        return None
    K = np.asarray(K, dtype=np.float64)
    return _cached_maps(
        float(K[0, 0]), float(K[1, 1]),
        float(K[0, 2]), float(K[1, 2]),
        int(w), int(h), float(k1),
    )


def undistort_frame(frame, maps):
    """Apply the cached remap. Pass-through if maps is None (no distortion)."""
    if maps is None:
        return frame
    return cv2.remap(frame, maps[0], maps[1], interpolation=cv2.INTER_LINEAR)


def crop_to_valid(frame, crop_rect=None):
    """Slice an undistorted (full canvas) frame to the valid crop rect.

    `crop_rect` defaults to `(VALID_CROP_X, VALID_CROP_Y, VALID_CROP_W,
    VALID_CROP_H)` from conventions. Returns the input unchanged if
    crop_rect is None.
    """
    if crop_rect is None:
        crop_rect = (C.VALID_CROP_X, C.VALID_CROP_Y,
                     C.VALID_CROP_W, C.VALID_CROP_H)
    x, y, w, h = crop_rect
    if hasattr(frame, "crop"):
        # PIL.Image
        return frame.crop((x, y, x + w, y + h))
    return frame[y:y + h, x:x + w]
