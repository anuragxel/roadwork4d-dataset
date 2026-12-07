"""Coordinate conventions, calibration constants, and geometry conversions.

Coordinate systems:
    WGS84: Latitude and longitude in degrees, altitude in meters.
    ECEF: Earth-centered Cartesian coordinates in meters.
    Camera (RDF): X right, Y down, Z forward.
    Vehicle (ROS): X forward, Y left, Z up.
    Local ENU: X east, Y north, Z up.

Stored quaternions use Hamilton ordering (w, x, y, z). SciPy and Rerun use
(x, y, z, w); convert explicitly at library boundaries. Box dimensions are
(length, width, height) along the object's local X, Y, and Z axes.

Released ground planes are normalized and shifted to the assumed camera
height. Use stored planes directly rather than normalizing them again.
"""

from collections import namedtuple

import numpy as np


# ---------------------------------------------------------------------------
# Sampling rates
# ---------------------------------------------------------------------------

SOURCE_FPS = 5             # rate at which video frames, depth.h5, tracks are sampled
EGO_TRAJECTORY_FPS = 10    # ego_trajectory.json is upsampled (planner convention)
VIDEO_FPS = 30              # original video framerate (not necessarily the same as SOURCE_FPS)


# ---------------------------------------------------------------------------
# Categories — single dataset-wide taxonomy. Stable IDs across all snippets,
# combining dynamic (vehicle, pedestrian) and static (workzone props). The
# `kind` field lets consumers filter without hardcoding the boundary.
#
# Category names use lowercase words separated by spaces.
# ---------------------------------------------------------------------------

Category = namedtuple("Category", ["id", "name", "kind"])

CATEGORIES = [
    Category( 0, "vehicle",                                    "dynamic"),
    Category( 1, "pedestrian",                                 "dynamic"),
    Category( 2, "cone",                                       "static"),
    Category( 3, "drum",                                       "static"),
    Category( 4, "barricade",                                  "static"),
    Category( 5, "barrier",                                    "static"),
    Category( 6, "vertical panel",                             "static"),
    Category( 7, "tubular marker",                             "static"),
    Category( 8, "arrow board",                                "static"),
    Category( 9, "temporary traffic control sign",             "static"),
    Category(10, "temporary traffic control message board",    "static"),
]

# Lookup by name (case-insensitive). Built once at import time.
_NAME_TO_ID = {c.name: c.id for c in CATEGORIES}
# Aliases: source files use mixed case, plus "Person" appears in 2D COCO
# but maps to "pedestrian" in the 3D tracker. Keep these tight — every
# alias is a place a typo can flow through unchecked.
_ALIASES = {
    "person": "pedestrian",
}


def category_id(name: str) -> int:
    """Look up a category id by name. Case-insensitive; resolves aliases."""
    key = name.lower().strip()
    key = _ALIASES.get(key, key)
    if key not in _NAME_TO_ID:
        raise KeyError(f"Unknown category: {name!r} (normalized: {key!r}). "
                       f"Known: {sorted(_NAME_TO_ID)}")
    return _NAME_TO_ID[key]


def category_name(id: int) -> str:
    """Look up a category name by id."""
    return CATEGORIES[id].name


# ---------------------------------------------------------------------------
# Per-category color palettes. Indexed by CATEGORIES.id, so PALETTE_DARK[3]
# is the "drum" color in both palettes. Two palettes shipped — pick `dark`
# for dark backgrounds and `light` for light backgrounds.
#
# RGB uint8. Full theme chrome (lane colors, building tints, ego marker) is
# a viz-specific concern and lives outside this file.
# ---------------------------------------------------------------------------

# High-contrast category colors for dark backgrounds.
PALETTE_DARK = np.array([
    [255,  64, 200],   #  0 vehicle              magenta
    [ 80, 255, 140],   #  1 pedestrian           green
    [255, 220,  60],   #  2 cone                 yellow
    [255, 200, 230],   #  3 drum                 pink-blush
    [255, 180,  80],   #  4 barricade            amber
    [255,  80,  80],   #  5 barrier              red
    [180, 100, 255],   #  6 vertical panel       purple
    [255, 130,  40],   #  7 tubular marker       orange
    [ 80, 255, 255],   #  8 arrow board          aqua
    [ 80, 200, 255],   #  9 ttc sign             cyan
    [200, 255, 100],   # 10 ttc message board    lime
], dtype=np.uint8)

# Category colors for light backgrounds, with matching category IDs.
PALETTE_LIGHT = np.array([
    [215,   0,  60],   #  0 vehicle              crimson
    [  0, 120,  45],   #  1 pedestrian           forest
    [220, 140,   0],   #  2 cone                 mustard
    [170,  70, 110],   #  3 drum                 rose
    [130,  90,   0],   #  4 barricade            olive
    [175,  20,  20],   #  5 barrier              dark red
    [ 95,  25, 170],   #  6 vertical panel       deep purple
    [205,  75,  10],   #  7 tubular marker       burnt orange
    [  0, 100, 110],   #  8 arrow board          teal
    [  0,  80, 185],   #  9 ttc sign             deep blue
    [ 80, 130,  20],   # 10 ttc message board    dark lime
], dtype=np.uint8)

assert len(PALETTE_DARK) == len(CATEGORIES) == len(PALETTE_LIGHT)


def category_color(name_or_id, theme: str = "dark") -> np.ndarray:
    """RGB uint8 color for a category. theme = 'dark' or 'light'."""
    cid = name_or_id if isinstance(name_or_id, int) else category_id(name_or_id)
    palette = PALETTE_DARK if theme == "dark" else PALETTE_LIGHT
    return palette[cid]


# ---------------------------------------------------------------------------
# Reference vehicle dimensions, in meters.
# ---------------------------------------------------------------------------

EGO_LENGTH_M = 4.674
EGO_WIDTH_M = 1.802
EGO_HEIGHT_M = 1.415
EGO_WHEELBASE_M = 2.735
EGO_FRONT_OVERHANG_M = 0.90    # rear axle to front bumper, minus wheelbase
EGO_REAR_OVERHANG_M = 1.039    # rear axle to rear bumper

# Camera mount: roughly midpoint of wheelbase (windshield base).
EGO_CAMERA_X_FROM_REAR_AXLE_M = EGO_WHEELBASE_M / 2.0
EGO_FRONT_BUMPER_OFFSET_M = (
    EGO_WHEELBASE_M + EGO_FRONT_OVERHANG_M - EGO_CAMERA_X_FROM_REAR_AXLE_M
)
EGO_REAR_BUMPER_OFFSET_M = (
    EGO_CAMERA_X_FROM_REAR_AXLE_M + EGO_REAR_OVERHANG_M
)
# Assumed camera height above the road, used when shifting ground planes.
EGO_CAMERA_HEIGHT_M = 1.5


# ---------------------------------------------------------------------------
# Default camera calibration.
#
# Raw video frames use radial distortion. Geometry projection uses pinhole
# intrinsics. Apply the radial model when projecting onto raw frames, or
# undistort the frames before drawing pinhole projections.
#
# Forward projection (3D world point -> pixel in RAW image):
#
#       x = X / Z,  y = Y / Z,  r^2 = x^2 + y^2
#       x' = x * (1 + k1 * r^2)
#       y' = y * (1 + k1 * r^2)
#       u  = fx * x' + cx
#       v  = fy * y' + cy
#
#   For the PINHOLE image just drop the k1 step (set k1 = 0).
# ---------------------------------------------------------------------------

# Default image dimensions in pixels.
IMAGE_W = 1920
IMAGE_H = 1080

# Default focal lengths, principal point, and radial distortion coefficient.
FX = 1883.86
FY = 1883.86
CX = 938.80
CY = 552.08
DISTORTION_K1 = 0.27


def K_matrix():
    """3x3 intrinsic matrix. Same for both PINHOLE and SIMPLE_RADIAL."""
    return np.array(
        [[FX, 0.0, CX],
         [0.0, FY, CY],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


# ---------------------------------------------------------------------------
# Default crop used to exclude invalid borders after undistortion.
# Recompute the crop if the intrinsics, image dimensions, or distortion change.
#
# For cropped-image projections, subtract the crop origin from pixel
# coordinates or shift the principal point using crop_K(). A validity mask
# obtained by remapping an all-white image can be used to determine the crop.
# ---------------------------------------------------------------------------

VALID_CROP_X = 68
VALID_CROP_Y = 42
VALID_CROP_W = 1777
VALID_CROP_H = 998


def crop_K(K=None):
    """Return the K' that lets you project directly into cropped-pixel coords.
    Pass `None` to use the dataset's standard K_matrix()."""
    if K is None:
        K = K_matrix()
    K = K.copy()
    K[0, 2] -= VALID_CROP_X
    K[1, 2] -= VALID_CROP_Y
    return K


def crop_to_valid(frame):
    """Slice an undistorted (1920x1080) frame down to the valid crop.

    Works on any 2D-or-3D ndarray (grayscale or BGR). For PIL Images use
    `frame.crop((VALID_CROP_X, VALID_CROP_Y,
                 VALID_CROP_X + VALID_CROP_W,
                 VALID_CROP_Y + VALID_CROP_H))`.
    """
    return frame[VALID_CROP_Y:VALID_CROP_Y + VALID_CROP_H,
                 VALID_CROP_X:VALID_CROP_X + VALID_CROP_W]


# ---------------------------------------------------------------------------
# Camera (CV/RDF) <-> Vehicle (ROS) rigid offset.
# Columns are vehicle basis vectors expressed in camera coords:
#   M @ p_vehicle = p_camera
# Use as  R_vehicle_world = R_camera_world @ M_VEHICLE_FROM_CAMERA
# to lift a camera pose into a vehicle pose.
# ---------------------------------------------------------------------------

M_VEHICLE_FROM_CAMERA = np.array(
    [
        [0.0, -1.0, 0.0],
        [0.0, 0.0, -1.0],
        [1.0, 0.0, 0.0],
    ],
    dtype=np.float64,
)


# ---------------------------------------------------------------------------
# WGS84
# ---------------------------------------------------------------------------

WGS84_A = 6378137.0
WGS84_F = 1.0 / 298.257223563
WGS84_B = WGS84_A * (1.0 - WGS84_F)
WGS84_E2 = (WGS84_A**2 - WGS84_B**2) / (WGS84_A**2)
WGS84_EP2 = (WGS84_A**2 - WGS84_B**2) / (WGS84_B**2)


# ---------------------------------------------------------------------------
# Quaternion helpers. All on-disk quaternions are wxyz; scipy / rerun use
# xyzw. Convert quaternion ordering at library boundaries.
# ---------------------------------------------------------------------------

def quat_wxyz_to_xyzw(q):
    q = np.asarray(q, dtype=np.float64)
    return q[..., [1, 2, 3, 0]]


def quat_xyzw_to_wxyz(q):
    q = np.asarray(q, dtype=np.float64)
    return q[..., [3, 0, 1, 2]]


def quat_wxyz_to_rotmat(quat):
    """[w, x, y, z] -> 3x3 rotation matrix (float64)."""
    w, x, y, z = quat
    return np.array(
        [
            [1 - 2*y*y - 2*z*z,  2*x*y - 2*w*z,    2*x*z + 2*w*y],
            [2*x*y + 2*w*z,      1 - 2*x*x - 2*z*z, 2*y*z - 2*w*x],
            [2*x*z - 2*w*y,      2*y*z + 2*w*x,    1 - 2*x*x - 2*y*y],
        ],
        dtype=np.float64,
    )


def rotmat_to_quat_wxyz(R):
    """3x3 rotation matrix -> [w, x, y, z] quaternion (float64)."""
    trace = R[0, 0] + R[1, 1] + R[2, 2]
    if trace > 0.0:
        s = 0.5 / np.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return np.array([w, x, y, z], dtype=np.float64)


def yaw_from_rotmat(R):
    """Yaw (rad) about ENU +Z. Object's local +X axis is its forward direction."""
    return float(np.arctan2(R[1, 0], R[0, 0]))


# ---------------------------------------------------------------------------
# ECEF / ENU conversions.
# ---------------------------------------------------------------------------

def ecef_to_geodetic(ecef):
    """ECEF (x, y, z) in metres -> (lat_deg, lon_deg, alt_m). Bowring's closed-form."""
    x, y, z = float(ecef[0]), float(ecef[1]), float(ecef[2])
    p = np.hypot(x, y)
    th = np.arctan2(z * WGS84_A, p * WGS84_B)
    lon = np.arctan2(y, x)
    lat = np.arctan2(
        z + WGS84_EP2 * WGS84_B * np.sin(th) ** 3,
        p - WGS84_E2 * WGS84_A * np.cos(th) ** 3,
    )
    N = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat) ** 2)
    alt = p / np.cos(lat) - N
    return float(np.degrees(lat)), float(np.degrees(lon)), float(alt)


def ecef_to_enu_rotation_matrix(lat0_deg, lon0_deg):
    """3x3 matrix that takes ECEF basis vectors into local ENU basis."""
    lat = np.radians(lat0_deg)
    lon = np.radians(lon0_deg)
    sl, cl = np.sin(lat), np.cos(lat)
    so, co = np.sin(lon), np.cos(lon)
    return np.array(
        [
            [-so, co, 0.0],
            [-sl * co, -sl * so, cl],
            [cl * co, cl * so, sl],
        ],
        dtype=np.float64,
    )


def ecef_to_enu(ecef_pos, lat0, lon0, alt0=0.0):
    """ECEF point in metres -> local ENU at (lat0, lon0, alt0)."""
    lat0_rad = np.radians(lat0)
    lon0_rad = np.radians(lon0)
    N = WGS84_A / np.sqrt(1.0 - WGS84_E2 * np.sin(lat0_rad) ** 2)
    x0 = (N + alt0) * np.cos(lat0_rad) * np.cos(lon0_rad)
    y0 = (N + alt0) * np.cos(lat0_rad) * np.sin(lon0_rad)
    z0 = (N * (1.0 - WGS84_E2) + alt0) * np.sin(lat0_rad)

    dx = ecef_pos[0] - x0
    dy = ecef_pos[1] - y0
    dz = ecef_pos[2] - z0

    sl, cl = np.sin(lat0_rad), np.cos(lat0_rad)
    so, co = np.sin(lon0_rad), np.cos(lon0_rad)
    east = -so * dx + co * dy
    north = -sl * co * dx - sl * so * dy + cl * dz
    up = cl * co * dx + cl * so * dy + sl * dz
    return np.array([east, north, up], dtype=np.float64)


def _wgs84_local_radii(lat0):
    lat0_rad = np.radians(lat0)
    sin_lat = np.sin(lat0_rad)
    cos_lat = np.cos(lat0_rad)
    M = WGS84_A * (1 - WGS84_E2) / (1 - WGS84_E2 * sin_lat ** 2) ** 1.5
    N = WGS84_A / np.sqrt(1 - WGS84_E2 * sin_lat ** 2)
    return M, N, cos_lat


def enu_to_geodetic(enu_xy, lat0, lon0):
    """Inverse of ecef_to_enu for the (E, N) plane.

    Sub-metre accurate within a few hundred metres of the origin via
    small-angle WGS84 linearisation. Snippet geometry sits well inside
    that range.
    """
    M, N, cos_lat = _wgs84_local_radii(lat0)
    enu_xy = np.asarray(enu_xy)
    east = enu_xy[..., 0]
    north = enu_xy[..., 1]
    lat = lat0 + np.degrees(north / M)
    lon = lon0 + np.degrees(east / (N * cos_lat))
    return np.stack([lat, lon], axis=-1)


def geodetic_to_enu(latlon, lat0, lon0):
    """Inverse of enu_to_geodetic, same linearisation."""
    M, N, cos_lat = _wgs84_local_radii(lat0)
    latlon = np.asarray(latlon)
    lat = latlon[..., 0]
    lon = latlon[..., 1]
    east = np.radians(lon - lon0) * N * cos_lat
    north = np.radians(lat - lat0) * M
    return np.stack([east, north], axis=-1)


# ---------------------------------------------------------------------------
# Ground plane normalization. Run ONCE at repackage time; consumers must
# treat the on-disk plane as canonical and not re-flip.
# ---------------------------------------------------------------------------

def normalize_ground_plane(plane, ego_translations_ecef,
                           target_camera_height_m=EGO_CAMERA_HEIGHT_M):
    """Normalizes and shifts a plane to the assumed camera height.

    Released ground planes already have this transformation applied.

    Args:
        plane: ECEF plane coefficients (a, b, c, d).
        ego_translations_ecef: Camera positions with shape (T, 3), in meters.
        target_camera_height_m: Desired mean signed distance above the plane.

    Returns:
        Float64 plane coefficients with a unit normal and mean signed camera
        distance equal to target_camera_height_m.
    """
    plane = np.asarray(plane, dtype=np.float64)
    plane = plane / np.linalg.norm(plane[:3])
    n, d = plane[:3].copy(), float(plane[3])

    ego = np.asarray(ego_translations_ecef, dtype=np.float64)
    signed = ego @ n + d
    if np.mean(signed) < 0:
        n, d = -n, -d
        signed = -signed
    d += float(target_camera_height_m) - float(np.mean(signed))
    return np.array([n[0], n[1], n[2], d], dtype=np.float64)


# ---------------------------------------------------------------------------
# Camera-pose -> Vehicle-pose helper
# ---------------------------------------------------------------------------

def vehicle_pose_enu(R_cam_ecef, t_ecef, lat0, lon0,
                     R_ecef2enu=None, ground_plane=None):
    """Camera-in-ECEF (RDF) -> vehicle-in-ENU (ROS) 4x4 pose.

    If ground_plane is provided, the z component is replaced with the
    signed distance to that plane (so the camera lands at its true
    height-above-road regardless of road slope). The plane must already
    be in canonical form (see normalize_ground_plane).
    """
    if R_ecef2enu is None:
        R_ecef2enu = ecef_to_enu_rotation_matrix(lat0, lon0)
    R_veh_enu = R_ecef2enu @ R_cam_ecef @ M_VEHICLE_FROM_CAMERA
    t_ecef = np.asarray(t_ecef, dtype=np.float64)
    t_enu = ecef_to_enu(t_ecef, lat0, lon0)
    if ground_plane is not None:
        n = np.asarray(ground_plane[:3], dtype=np.float64)
        d = float(ground_plane[3])
        t_enu[2] = float(n @ t_ecef + d)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_veh_enu
    T[:3, 3] = t_enu
    return T


def ego_xy_to_enu_xy(p0_xy, heading_rad, pts_ego):
    """Transforms ego-frame points into local ENU coordinates.

    Args:
        p0_xy: Ego position as (east, north), in meters.
        heading_rad: Counterclockwise heading from east, in radians.
        pts_ego: Array of shape (N, 2) or (N, K), where K >= 2. The first two
            columns are forward and left distances; other columns are ignored.

    Returns:
        A float64 array of shape (N, 2) containing east and north coordinates.
    """
    pts = np.asarray(pts_ego, dtype=np.float64)
    if pts.size == 0:
        return np.empty((0, 2))
    pts = pts.reshape(len(pts), -1)
    fwd = np.array([np.cos(heading_rad), np.sin(heading_rad)])
    left = np.array([-np.sin(heading_rad), np.cos(heading_rad)])
    return np.asarray(p0_xy, dtype=np.float64) + pts[:, :1] * fwd + pts[:, 1:2] * left


def enu_xy_to_ego_xy(p0_xy, heading_rad, pts_enu):
    """Transforms local ENU points into ego-frame coordinates.

    Args:
        p0_xy: Ego position as (east, north), in meters.
        heading_rad: Counterclockwise heading from east, in radians.
        pts_enu: East and north coordinates with shape (N, 2).

    Returns:
        A float64 array of shape (N, 2) containing forward and left distances.
    """
    pts = np.asarray(pts_enu, dtype=np.float64).reshape(-1, 2)
    if len(pts) == 0:
        return np.empty((0, 2))
    d = pts - np.asarray(p0_xy, dtype=np.float64)
    fwd = np.array([np.cos(heading_rad), np.sin(heading_rad)])
    left = np.array([-np.sin(heading_rad), np.cos(heading_rad)])
    return np.stack([d @ fwd, d @ left], -1)
