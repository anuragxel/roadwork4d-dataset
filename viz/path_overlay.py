"""Projection and drawing of ground-plane paths in camera images.

An Anchor stores the camera and ego geometry for one scene frame. Paths
can be expressed in local ENU or in the anchor's ego frame (X forward,
Y left). Points are placed on the ground plane, projected through pinhole
intrinsics, and shifted to account for the valid image crop.

Ground bands show corridors of fixed metric width. Waypoint paths show
polylines and markers for discrete predictions. Drawing modifies the input
image in place.
"""

from dataclasses import dataclass

import cv2
import numpy as np

import conventions as C


@dataclass(frozen=True)
class Anchor:
    """Per-frame geometry needed to put metric points on camera pixels."""
    p0_xy: np.ndarray                   # (2,) ego ENU east/north at the frame
    heading_rad: float                  # ego heading (0 = +East)
    fwd: np.ndarray                     # (2,) ENU unit forward
    left: np.ndarray                    # (2,) ENU unit left
    ground_C_ecef: np.ndarray           # (3,) camera dropped to the road plane
    R_ecef2enu: np.ndarray              # (3,3)
    pose_ecef: np.ndarray               # (4,4) camera pose at the frame
    K: np.ndarray                       # (3,3) PINHOLE intrinsics


def make_anchor(snippet, frame_id: int) -> Anchor:
    """Anchor geometry for `frame_id` (interpolated ego state + ground drop)."""
    e = snippet.ego_state_at(snippet.frame(frame_id).timestamp_s)
    h0 = e.heading_rad
    pose = snippet.frame(frame_id).pose_ecef
    t_cam = pose[:3, 3]
    n, d = snippet.ground_plane_ecef[:3], float(snippet.ground_plane_ecef[3])
    lat0, lon0 = snippet.projection_origin
    return Anchor(
        p0_xy=e.position_enu[:2],
        heading_rad=h0,
        fwd=np.array([np.cos(h0), np.sin(h0)]),
        left=np.array([-np.sin(h0), np.cos(h0)]),
        ground_C_ecef=t_cam - (n @ t_cam + d) * n,
        R_ecef2enu=C.ecef_to_enu_rotation_matrix(lat0, lon0),
        pose_ecef=pose,
        K=snippet.K,
    )


# ----- metric points -> ground ECEF -> pixels -------------------------------

def enu_xy_to_ground_ecef(anchor: Anchor, xy: np.ndarray) -> np.ndarray:
    """ENU east/north points (N,2) -> points on the road plane in ECEF."""
    xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
    if len(xy) == 0:
        return np.empty((0, 3))
    d3 = np.concatenate([xy - anchor.p0_xy, np.zeros((len(xy), 1))], axis=1)
    return anchor.ground_C_ecef + d3 @ anchor.R_ecef2enu


def ego_to_enu_xy(anchor: Anchor, pts_ego) -> np.ndarray:
    """Ego-frame (x fwd, y left) points -> ENU east/north (N,2).
    Accepts (N,2) or (N,3+) input; extra columns (heading) are ignored."""
    return C.ego_xy_to_enu_xy(anchor.p0_xy, anchor.heading_rad, pts_ego)


def project_ground(anchor: Anchor, pts_ecef: np.ndarray):
    """Ground ECEF points -> pixel (u,v) on the full canvas + camera depth z."""
    if len(pts_ecef) == 0:
        return np.empty((0, 2)), np.empty((0,))
    Rc, tc = anchor.pose_ecef[:3, :3], anchor.pose_ecef[:3, 3]
    cam = (pts_ecef - tc) @ Rc
    z = cam[:, 2]
    safe = np.where(np.abs(z) < 1e-6, 1e-6, z)
    u = anchor.K[0, 0] * cam[:, 0] / safe + anchor.K[0, 2]
    v = anchor.K[1, 1] * cam[:, 1] / safe + anchor.K[1, 2]
    return np.stack([u, v], -1), z


def _origin(origin):
    if origin is None:
        return C.VALID_CROP_X, C.VALID_CROP_Y
    return origin


# ----- renderers -------------------------------------------------------------

def draw_ground_band(img, anchor: Anchor, xy_enu, width_m: float = 0.1,
                     color=(80, 200, 90), alpha: float = 0.7,
                     t_rel=None, fade_start_s: float = None,
                     fade_span_s: float = 4.0, min_z: float = 0.3,
                     origin=None) -> None:
    """Translucent corridor of fixed metric width along an ENU centerline.

    The centerline (N,2) is offset perpendicular by ±width_m/2 in the world,
    both edges are projected, and each segment becomes a filled quad — so the
    band tapers with perspective and its width means meters of road. Blending
    uses a per-segment alpha mask (far segments drawn first so near wins).
    If `t_rel` (N,) and `fade_start_s` are given, alpha fades linearly to 0
    over `fade_span_s` after `fade_start_s`. Draws on `img` in place.
    """
    ox, oy = _origin(origin)
    xy = np.asarray(xy_enu, dtype=np.float64).reshape(-1, 2)
    if len(xy) < 2:
        return
    d = np.gradient(xy, axis=0)
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    perp = np.stack([-d[:, 1], d[:, 0]], -1)
    uv_l, z_l = project_ground(anchor, enu_xy_to_ground_ecef(anchor, xy + perp * width_m / 2))
    uv_r, z_r = project_ground(anchor, enu_xy_to_ground_ecef(anchor, xy - perp * width_m / 2))
    mask = np.zeros(img.shape[:2], np.float32)
    for i in range(len(xy) - 1, 0, -1):
        if min(z_l[i], z_l[i - 1], z_r[i], z_r[i - 1]) <= min_z:
            continue
        a = alpha
        if t_rel is not None and fade_start_s is not None and t_rel[i] > fade_start_s:
            a = alpha * max(0.0, 1.0 - (t_rel[i] - fade_start_s) / fade_span_s)
        if a <= 0.0:
            continue
        quad = np.array([uv_l[i - 1], uv_l[i], uv_r[i], uv_r[i - 1]], np.float64)
        quad -= (ox, oy)
        cv2.fillPoly(mask, [quad.round().astype(np.int32)], float(a), cv2.LINE_AA)
    m = mask[..., None]
    img[:] = (img * (1 - m) + np.array(color, np.float32) * m).astype(np.uint8)


def draw_waypoint_path(img, anchor: Anchor, pts_ego, color=(30, 140, 255),
                       n_lead: int = 0, line_px: int = 5, halo_px: int = 9,
                       dot_px: int = 6, min_z: float = 0.3,
                       origin=None) -> None:
    """Haloed polyline + dots for ego-frame waypoints (x fwd, y left[, ...]).

    The first `n_lead` points are connectors (e.g. a near-ego point that ties
    the path to the vehicle) — they shape the line but get no dot. Points
    with camera depth <= min_z are culled. Draws on `img` in place.
    """
    ox, oy = _origin(origin)
    xy_enu = ego_to_enu_xy(anchor, pts_ego)
    uv, z = project_ground(anchor, enu_xy_to_ground_ecef(anchor, xy_enu))
    keep = [(int(round(u - ox)), int(round(v - oy)), i >= n_lead)
            for i, ((u, v), zz) in enumerate(zip(uv, z)) if zz > min_z]
    pts = [(x, y) for x, y, _ in keep]
    if len(pts) >= 2:
        arr = np.array(pts, np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [arr], False, (0, 0, 0), halo_px, cv2.LINE_AA)
        cv2.polylines(img, [arr], False, color, line_px, cv2.LINE_AA)
    for x, y, is_wp in keep:
        if is_wp:
            cv2.circle(img, (x, y), dot_px + 2, (0, 0, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (x, y), dot_px, color, -1, cv2.LINE_AA)


def draw_paths(img, anchor: Anchor, paths, frame: str = "enu") -> None:
    """Render a `BEVSnapshot.render`-style path spec on the camera image.

    `paths` = [(xy, style)]. `style` is a dict whose `kind` key selects the
    renderer — 'band' (default, `draw_ground_band`) or 'path'
    (`draw_waypoint_path`) — with the remaining keys forwarded to it.
    `frame` says how xy is expressed: 'enu' east/north or 'ego' x-fwd/y-left
    at the anchor. Draws on `img` in place.
    """
    if frame not in ("enu", "ego"):
        raise ValueError(f"frame must be 'enu' or 'ego', got {frame!r}")
    for xy, style in paths:
        st = dict(style)
        kind = st.pop("kind", "band")
        if kind == "band":
            xy_enu = ego_to_enu_xy(anchor, xy) if frame == "ego" else xy
            draw_ground_band(img, anchor, xy_enu, **st)
        elif kind == "path":
            pts_ego = xy if frame == "ego" else C.enu_xy_to_ego_xy(
                anchor.p0_xy, anchor.heading_rad, xy)
            draw_waypoint_path(img, anchor, pts_ego, **st)
        else:
            raise ValueError(f"kind must be 'band' or 'path', got {kind!r}")
