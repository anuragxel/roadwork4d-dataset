"""Conversion of snippet records into bird's-eye-view scene models.

Loads ego trajectories, tracked objects, and lanes through reader.Snippet
and constructs the scene types defined in viz.bev_renderer.
"""

from collections import defaultdict
from typing import Optional

import numpy as np

import conventions as C
from viz.bev_renderer import (
    Asset, AssetType, Lane, Pose, Scene, Trajectory, Vecmap,
)


# Lowercase canonical category names (matches conventions.CATEGORIES) ->
# bev_renderer.AssetType. Unknown names fall back to GENERIC_OBJECT.
_CATEGORY_TO_ASSET_TYPE = {
    "vehicle":                                "VEHICLE",
    "pedestrian":                             "PEDESTRIAN",
    "person":                                 "PEDESTRIAN",
    "cone":                                   "TRAFFIC_CONE",
    "tubular marker":                         "TRAFFIC_CONE",
    "drum":                                   "GENERIC_OBJECT",
    "vertical panel":                         "GENERIC_OBJECT",
    "barricade":                              "BARRIER",
    "barrier":                                "BARRIER",
    "arrow board":                            "CZONE_SIGN",
    "temporary traffic control sign":         "CZONE_SIGN",
    "temporary traffic control message board": "CZONE_SIGN",
}


def _asset_type_for(category: str) -> AssetType:
    name = _CATEGORY_TO_ASSET_TYPE.get(category.lower(), "GENERIC_OBJECT")
    return getattr(AssetType, name)


# ---- ego ------------------------------------------------------------------

def _bev_pose_from_xy_heading(x: float, y: float, heading: float) -> Pose:
    """Build a 4x4 pose where local +X is forward in ENU XY (BEV convention)."""
    c, s = np.cos(heading), np.sin(heading)
    T = np.eye(4, dtype=np.float32)
    T[0, 0] = c
    T[0, 1] = -s
    T[1, 0] = s
    T[1, 1] = c
    T[0, 3] = x
    T[1, 3] = y
    return Pose(T)


def build_ego_asset(snippet) -> tuple[Asset, list]:
    """Build the ego Asset + per-frame timestamps from a Snippet.

    Uses the per-frame `pose_enu_vehicle` already in frames.json (vehicle
    in ENU, ROS axes — z snapped to height-above-road). Projects the
    vehicle's local +X axis onto the ENU XY plane to get yaw, then build
    the BEV pose.
    """
    poses = []
    timestamps = []
    fps = snippet.fps
    for fi in snippet.frames():
        T_veh = fi.pose_enu_vehicle           # 4x4
        x, y = float(T_veh[0, 3]), float(T_veh[1, 3])
        # Vehicle ROS +X axis projected into ENU XY -> yaw.
        fwd = T_veh[:3, :3] @ np.array([1.0, 0.0, 0.0])
        heading = float(np.arctan2(fwd[1], fwd[0]))
        poses.append(_bev_pose_from_xy_heading(x, y, heading))
        timestamps.append(fi.timestamp_s)
    ego_traj = Trajectory.from_poses(poses, np.array(timestamps, dtype=np.float32))
    ego_asset = Asset(
        asset_id="ego",
        asset_size=(snippet.ego_vehicle.length_m,
                    snippet.ego_vehicle.width_m,
                    snippet.ego_vehicle.height_m),
        traj=ego_traj,
        asset_type=AssetType.VEHICLE,
    )
    return ego_asset, timestamps


# ---- per-instance object assets -------------------------------------------

def _ann_to_enu_pose(box, R_ecef2enu: np.ndarray) -> Pose:
    """Per-frame Box from reader -> ENU 4x4 Pose."""
    R_obj_enu = R_ecef2enu @ C.quat_wxyz_to_rotmat(box.rotation_wxyz)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R_obj_enu.astype(np.float32)
    T[:3, 3] = np.asarray(box.translation_enu, dtype=np.float32)
    return Pose(T)


def build_object_assets(snippet, timestamps, kind: str,
                        span_all_frames: bool = False) -> list[Asset]:
    """One Asset per instance of `kind` ('dynamic' or 'static').

    `span_all_frames=False` (dynamic): trajectory only over the frames
    where the track was seen. `span_all_frames=True` (static): each
    instance collapses to a single pose extended over the snippet, since
    static fits don't move.
    """
    R_ecef2enu = C.ecef_to_enu_rotation_matrix(*snippet.projection_origin)

    by_iid: dict[int, list] = defaultdict(list)
    for fi in snippet.frames():
        for box in snippet.boxes_at(fi.frame_id, kind=kind):
            by_iid[box.instance_id].append((fi.frame_id, box))

    assets = []
    for iid, records in by_iid.items():
        records.sort(key=lambda x: x[0])
        category = records[0][1].category

        if span_all_frames:
            poses = [_ann_to_enu_pose(records[0][1], R_ecef2enu)]
            t0, t1 = timestamps[0], timestamps[-1]
            traj_ts = [t0, t1 if t1 > t0 else t0 + 1e-6]
            poses.append(poses[0])
            sizes = [records[0][1].size_lwh]
        else:
            poses, traj_ts, sizes = [], [], []
            for fid, box in records:
                poses.append(_ann_to_enu_pose(box, R_ecef2enu))
                traj_ts.append(timestamps[fid])
                sizes.append(box.size_lwh)
            if len(poses) == 1:
                poses = [poses[0], poses[0]]
                traj_ts = [traj_ts[0], traj_ts[0] + 1e-3]

        L, W, H = (float(x) for x in np.mean(sizes, axis=0))
        assets.append(Asset(
            asset_id=f"{kind}_{category.replace(' ', '_')}_{iid}",
            asset_size=(L, W, H),
            traj=Trajectory.from_poses(
                poses, np.array(traj_ts, dtype=np.float32),
            ),
            asset_type=_asset_type_for(category),
        ))
    return assets


# ---- lanes ----------------------------------------------------------------

def build_lanes(snippet) -> list[Lane]:
    """Builds lane boundaries from the snippet's ENU centerlines."""
    lanes = []
    for j, centerline_enu in enumerate(snippet.lanes()):
        if len(centerline_enu) < 2:
            continue
        # Lane class wants left + right boundaries — derive them by
        # offsetting the centerline.
        from viz.geometry import centerline_to_lane_boundaries
        left, right = centerline_to_lane_boundaries(centerline_enu)
        lanes.append(Lane(lane_id=f"lane_{j}", left=left, right=right))
    return lanes


# ---- top-level ------------------------------------------------------------

def create_combined_scene(snippet, fps: Optional[float] = None) -> Scene:
    """Build a full BEV Scene from a Snippet (ego + dyn + static + lanes)."""
    if fps is None:
        fps = float(snippet.fps)

    ego_asset, timestamps = build_ego_asset(snippet)
    dynamic_assets = build_object_assets(snippet, timestamps, "dynamic")
    static_assets = build_object_assets(snippet, timestamps, "static",
                                        span_all_frames=True)
    vecmap = Vecmap(lanes=build_lanes(snippet))
    return Scene(
        ego=ego_asset,
        objects=dynamic_assets + static_assets,
        vecmap=vecmap,
    )
