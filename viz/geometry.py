"""Mesh and line geometry for 3D scene visualization.

Polylines and building footprints use local ENU coordinates at the snippet's
projection origin. Functions return arrays suitable for rendering lane
surfaces, path ribbons, buildings, and bounding boxes.
"""

import numpy as np
from scipy.spatial import Delaunay
from shapely.geometry import Point, Polygon


# ---- lane geometry --------------------------------------------------------

def centerline_to_lane_boundaries(centerline: np.ndarray, lane_width: float = 3.5):
    """Offset a road centerline (Nx2 or Nx3 ENU) into left/right boundaries.

    Returns two (N, 3) arrays at z=0, suitable for rr.LineStrips3D.
    """
    centerline = np.asarray(centerline, dtype=np.float64)
    half_w = lane_width / 2.0
    dx = np.diff(centerline[:, 0])
    dy = np.diff(centerline[:, 1])
    dx = np.append(dx, dx[-1])
    dy = np.append(dy, dy[-1])
    lengths = np.sqrt(dx**2 + dy**2)
    lengths = np.where(lengths == 0, 1e-6, lengths)
    nx = -dy / lengths
    ny = dx / lengths
    n = len(centerline)
    left = np.column_stack([
        centerline[:, 0] + half_w * nx,
        centerline[:, 1] + half_w * ny,
        np.zeros(n),
    ])
    right = np.column_stack([
        centerline[:, 0] - half_w * nx,
        centerline[:, 1] - half_w * ny,
        np.zeros(n),
    ])
    return left, right


def lane_surface_mesh(left, right):
    """Triangle strip between left/right boundary polylines for one lane.

    Returns (vertices [2N, 3], triangles [2(N-1), 3]) or None if the
    polylines are too short.
    """
    left = np.asarray(left, dtype=np.float32)
    right = np.asarray(right, dtype=np.float32)
    n = min(len(left), len(right))
    if n < 2:
        return None
    verts = np.vstack([left[:n], right[:n]])
    tris = []
    for i in range(n - 1):
        tris.append([i, n + i, i + 1])
        tris.append([n + i, n + i + 1, i + 1])
    return verts, np.asarray(tris, dtype=np.uint32)


# ---- predicted-path ribbon -------------------------------------------------

def predicted_path_ribbon(centerline, half_width, z_lift,
                          rgb=(100, 200, 255),
                          alpha_start=200, alpha_end=0):
    """Perspective flat ribbon with an alpha fade toward the horizon.

    Centerline is (N, 3) ENU; the z component is overwritten with
    z_lift so the ribbon floats just above the lane surface mesh.
    Returns (vertices, triangles, vertex_colors uint8) or None.
    """
    centerline = np.asarray(centerline, dtype=np.float32).copy()
    n = len(centerline)
    if n < 2:
        return None
    centerline[:, 2] = z_lift
    tangents = np.empty((n, 2), dtype=np.float32)
    tangents[1:-1] = centerline[2:, :2] - centerline[:-2, :2]
    tangents[0] = centerline[1, :2] - centerline[0, :2]
    tangents[-1] = centerline[-1, :2] - centerline[-2, :2]
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-9
    perps = np.zeros((n, 3), dtype=np.float32)
    perps[:, 0] = -tangents[:, 1]
    perps[:, 1] = tangents[:, 0]
    left = centerline + half_width * perps
    right = centerline - half_width * perps
    verts = np.vstack([left, right])
    tris = np.empty((2 * (n - 1), 3), dtype=np.uint32)
    idx = np.arange(n - 1, dtype=np.uint32)
    tris[0::2, 0] = idx
    tris[0::2, 1] = n + idx
    tris[0::2, 2] = idx + 1
    tris[1::2, 0] = n + idx
    tris[1::2, 1] = n + idx + 1
    tris[1::2, 2] = idx + 1
    alphas = np.linspace(alpha_start, alpha_end, n).astype(np.uint8)
    rgb_row = np.array(rgb, dtype=np.uint8)
    cl_colors = np.column_stack([np.tile(rgb_row, (n, 1)), alphas])
    colors = np.vstack([cl_colors, cl_colors])
    return verts, tris, colors


# ---- building extrusion ---------------------------------------------------

def _triangulate_2d(footprint_xy):
    """Triangulate a (potentially concave) 2D polygon, masking outside-tris.

    Delaunay over the polygon vertices, drop simplices whose centroid
    sits outside the polygon. Handles concave shapes without earcut.
    """
    n = len(footprint_xy)
    if n < 3:
        return np.empty((0, 3), dtype=np.uint32)
    poly = Polygon(footprint_xy)
    try:
        tri = Delaunay(footprint_xy)
    except Exception:
        return np.empty((0, 3), dtype=np.uint32)
    keep = []
    for simplex in tri.simplices:
        cx, cy = footprint_xy[simplex].mean(axis=0)
        if poly.contains(Point(float(cx), float(cy))):
            keep.append(simplex)
    if not keep:
        return np.empty((0, 3), dtype=np.uint32)
    return np.asarray(keep, dtype=np.uint32)


def extrude_building(footprint_xy, height, base_z=0.0):
    """Extrude a 2D ENU footprint into a 3D prism (top + side walls).

    `footprint_xy`: (N, 2) ENU polygon exterior, no closing duplicate.
    `height`: extrusion in metres above `base_z`.
    Returns (vertices [V, 3] float32, triangles [T, 3] uint32) or None
    for degenerate input.
    """
    footprint_xy = np.asarray(footprint_xy, dtype=np.float32)
    if (len(footprint_xy) >= 2
            and np.allclose(footprint_xy[0], footprint_xy[-1])):
        footprint_xy = footprint_xy[:-1]
    n = len(footprint_xy)
    if n < 3 or height < 1.0:
        return None

    bottom = np.column_stack([footprint_xy, np.full(n, base_z)])
    top = np.column_stack([footprint_xy, np.full(n, base_z + height)])
    verts = np.vstack([bottom, top]).astype(np.float32)

    tris = []
    # Side walls — quad per edge as two triangles.
    for i in range(n):
        j = (i + 1) % n
        tris.append([i, j, n + j])
        tris.append([i, n + j, n + i])
    # Top face — Delaunay-with-mask triangulation.
    top_tris = _triangulate_2d(footprint_xy)
    for simplex in top_tris:
        tris.append([n + simplex[0], n + simplex[1], n + simplex[2]])

    return verts, np.asarray(tris, dtype=np.uint32)


# ---- box wireframe scaling ------------------------------------------------

# Reference volume for box wireframe thickness: cube root of volume relative
# to a typical sedan (~10 m^3). Cube-root keeps the dynamic range across
# pedestrian / car / truck at ~6x rather than ~200x.
_BOX_VOLUME_REF_M3 = 10.0


def box_wireframe_radius(half_sizes, base):
    """Wireframe line thickness scaled by box volume cube root."""
    volume = 8.0 * float(np.prod(np.asarray(half_sizes, dtype=np.float64)))
    return float(base) * (volume / _BOX_VOLUME_REF_M3) ** (1.0 / 3.0)


# ---- quaternion adapter ---------------------------------------------------

def rotmat_to_quat_xyzw(R):
    """3x3 rotation matrix -> [qx, qy, qz, qw] (rerun's convention).

    Local copy because rerun expects xyzw and our on-disk convention is
    wxyz. For wxyz <-> rotmat use conventions.{rotmat_to_quat_wxyz,
    quat_wxyz_to_rotmat}.
    """
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    return np.array([qx, qy, qz, qw])
