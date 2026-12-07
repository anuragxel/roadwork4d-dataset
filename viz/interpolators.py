"""Interpolation of camera and tracked-object poses over scene time.

Translations use linear interpolation and rotations use spherical linear
interpolation.
"""

from collections import defaultdict

import numpy as np
from scipy.interpolate import interp1d
from scipy.spatial.transform import Rotation, Slerp

import conventions as C


def build_ego_interpolators(snippet):
    """(trans_interp, slerp) over the snippet's per-frame ECEF camera pose.

    Inputs come from `snippet.frames()` — each FrameRecord carries the
    full 4x4 camera-in-ECEF (RDF) pose. Extracts the rotation matrix
    and translation columns and feed them to scipy.

    Returns (interp1d, Slerp) callables. Use them as:
        T_cam_ecef = ego_T_at(t, trans_interp, slerp)  # 4x4 float64
    """
    frames = snippet.frames()
    ts = np.array([f.timestamp_s for f in frames], dtype=np.float64)
    trans = np.array([f.pose_ecef[:3, 3] for f in frames], dtype=np.float64)
    rotmats = np.array([f.pose_ecef[:3, :3] for f in frames], dtype=np.float64)
    trans_interp = interp1d(
        ts, trans, axis=0, bounds_error=False,
        fill_value=(trans[0], trans[-1]),
    )
    slerp = Slerp(ts, Rotation.from_matrix(rotmats))
    return trans_interp, slerp


def ego_T_at(t, trans_interp, slerp):
    """Sample the ego pose at time t. Returns 4x4 float64 camera-in-ECEF."""
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = slerp([t]).as_matrix()[0]
    T[:3, 3] = trans_interp(t)
    return T


def build_instance_interpolators(snippet, kind="dynamic"):
    """Per-instance ECEF (translation + rotation) interpolators.

    For each instance of `kind` ("dynamic" / "static" / None), build an
    interp1d over translation_ecef and a Slerp over rotation_wxyz across
    every frame the instance is detected in. Single-frame tracks are
    folded to a degenerate two-sample interpolator at the same pose.

    Returns dict { instance_id ->
        {trans_interp, slerp, size_lwh, category, t_start, t_end} }.
    """
    by_iid = defaultdict(list)
    for fr in snippet.frames():
        for box in snippet.boxes_at(fr.frame_id, kind=kind):
            by_iid[box.instance_id].append((fr.timestamp_s, box))

    out = {}
    for iid, entries in by_iid.items():
        entries.sort(key=lambda e: e[0])
        ts = np.array([e[0] for e in entries], dtype=np.float64)
        trans = np.array([e[1].translation_ecef for e in entries], dtype=np.float64)
        q_xyzw = np.array(
            [C.quat_wxyz_to_xyzw(e[1].rotation_wxyz) for e in entries],
            dtype=np.float64,
        )
        sizes = np.array([e[1].size_lwh for e in entries], dtype=np.float64)

        # scipy needs ≥ 2 samples; fold single-frame tracks.
        if len(ts) == 1:
            ts = np.array([ts[0], ts[0] + 1e-3], dtype=np.float64)
            trans = np.vstack([trans, trans])
            q_xyzw = np.vstack([q_xyzw, q_xyzw])
            sizes = np.vstack([sizes, sizes])

        out[iid] = {
            "trans_interp": interp1d(
                ts, trans, axis=0, bounds_error=False,
                fill_value=(trans[0], trans[-1]),
            ),
            "slerp":     Slerp(ts, Rotation.from_quat(q_xyzw)),
            "size":      sizes.mean(axis=0),
            "category":  entries[0][1].category,
            "t_start":   float(ts[0]),
            "t_end":     float(ts[-1]),
        }
    return out
