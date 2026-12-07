"""Projection and drawing of oriented 3D bounding boxes using OpenCV.

Boxes are rendered as colored wireframes with optional labels. Camera-frame
coordinates use RDF axes: X right, Y down, Z forward. ECEF object poses are
transformed into the camera frame before projection.
"""

from typing import Iterable, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

import conventions as C


# 12 edges of a cuboid as pairs of corner indices (8 corners total,
# ordered as: bottom 4 then top 4 in xy with consistent winding).
_EDGES: Sequence[Tuple[int, int]] = (
    (0, 1), (1, 2), (2, 3), (3, 0),  # bottom
    (4, 5), (5, 6), (6, 7), (7, 4),  # top
    (0, 4), (1, 5), (2, 6), (3, 7),  # verticals
)


def _box_corners_local(size_lwh: np.ndarray) -> np.ndarray:
    """8 corners of an axis-aligned box centred at origin, in ROS axes
    (+X fwd, +Y left, +Z up). Order pairs with `_EDGES` above.
    """
    L, W, H = size_lwh
    sx, sy, sz = L / 2.0, W / 2.0, H / 2.0
    return np.array([
        [-sx, -sy, -sz], [+sx, -sy, -sz], [+sx, +sy, -sz], [-sx, +sy, -sz],
        [-sx, -sy, +sz], [+sx, -sy, +sz], [+sx, +sy, +sz], [-sx, +sy, +sz],
    ], dtype=np.float64)


def project_box_corners_to_pixels(
    R_obj_ecef: np.ndarray,
    t_obj_ecef: np.ndarray,
    size_lwh: np.ndarray,
    R_cam_ecef: np.ndarray,
    t_cam_ecef: np.ndarray,
    K: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Project an oriented ECEF box's 8 corners onto pinhole pixels.

    Returns:
        uv     (8, 2) float64 pixel coords
        z_cam  (8,)   camera-frame Z; corner is in front of camera iff z > 0.
    """
    corners_local = _box_corners_local(size_lwh)
    # box-local -> ECEF -> camera frame.
    corners_ecef = corners_local @ R_obj_ecef.T + np.asarray(t_obj_ecef)
    corners_cam = (corners_ecef - np.asarray(t_cam_ecef)) @ R_cam_ecef
    z = corners_cam[:, 2]
    # Avoid divide-by-zero for behind-camera corners; we'll filter them via
    # the returned z array.
    safe_z = np.where(np.abs(z) < 1e-6, 1e-6, z)
    u = K[0, 0] * corners_cam[:, 0] / safe_z + K[0, 2]
    v = K[1, 1] * corners_cam[:, 1] / safe_z + K[1, 2]
    return np.stack([u, v], axis=-1), z


def draw_box_wireframe(
    image: np.ndarray,
    uv: np.ndarray,
    z_cam: np.ndarray,
    color_bgr: Tuple[int, int, int],
    line_thickness: int = 2,
) -> np.ndarray:
    """Draw the 12-edge wireframe of one projected box on `image` (BGR ndarray).

    Edges with either endpoint behind the camera are skipped (hard cull —
    the source primitive does the same; partially-behind boxes can still
    show their forward edges). Returns the same image (modified in place).
    """
    in_front = z_cam > 0.05
    h, w = image.shape[:2]
    for i, j in _EDGES:
        if not (in_front[i] and in_front[j]):
            continue
        p0 = (int(round(uv[i, 0])), int(round(uv[i, 1])))
        p1 = (int(round(uv[j, 0])), int(round(uv[j, 1])))
        # Skip edges entirely outside the image; cv2.line clips, but
        # very large coords can blow up integer overflow paths.
        if not (0 <= p0[0] < w * 4 and 0 <= p1[0] < w * 4):
            continue
        cv2.line(image, p0, p1, color_bgr, line_thickness, lineType=cv2.LINE_AA)
    return image


def draw_annotations(
    image_rgb: np.ndarray,
    annotations: Iterable[dict],
    ego_T_ecef: np.ndarray,
    K: np.ndarray,
    class_names: Sequence[str],
    palette_rgb: np.ndarray,
    line_thickness: int = 2,
    show_labels: bool = False,
) -> Image.Image:
    """Project + draw a list of annotation dicts onto a frame.

    `annotations` items each have:
        translation:  (3,)  ECEF
        rotation:     (4,)  wxyz, object-in-ECEF (ROS axes)
        size:         (3,)  L, W, H (ROS axes)
        category:     str   matched against class_names (case-insensitive)

    `ego_T_ecef`: 4x4 camera-in-ECEF (RDF). Use the SCENE-frame ego pose
    (not interpolated) so projections line up with the image pixel grid.

    Returns a PIL Image (RGB) so the caller can do further compositing
    (e.g. crop, side-by-side stitch).
    """
    img = image_rgb.copy()
    h, w = img.shape[:2]
    R_cam = ego_T_ecef[:3, :3]
    t_cam = ego_T_ecef[:3, 3]

    name_to_idx = {n.lower(): i for i, n in enumerate(class_names)}

    for ann in annotations:
        cat = str(ann.get("category", "")).lower()
        cls_id = name_to_idx.get(cat, 0)
        rgb = palette_rgb[cls_id % len(palette_rgb)].astype(int).tolist()
        bgr = (int(rgb[2]), int(rgb[1]), int(rgb[0]))   # PIL/cv2 -> BGR

        R_obj = C.quat_wxyz_to_rotmat(ann["rotation"])
        t_obj = np.asarray(ann["translation"], dtype=np.float64)
        size = np.asarray(ann["size"], dtype=np.float64)

        uv, z = project_box_corners_to_pixels(
            R_obj, t_obj, size, R_cam, t_cam, K,
        )

        # Convert colors for drawing on an RGB image with OpenCV.
        # by swapping channels at the end. Cheaper to draw on a BGR copy.
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        draw_box_wireframe(img_bgr, uv, z, bgr, line_thickness=line_thickness)
        img = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if show_labels:
            front_uvs = uv[z > 0.05]
            if len(front_uvs):
                u_min, v_min = front_uvs.min(axis=0)
                pil = Image.fromarray(img)
                draw = ImageDraw.Draw(pil)
                draw.text((int(u_min), max(0, int(v_min) - 14)),
                          cat, fill=tuple(rgb))
                img = np.array(pil)

    return Image.fromarray(img)
