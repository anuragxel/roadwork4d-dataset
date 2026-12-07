#!/usr/bin/env python3
"""Interactive 4D point-cloud and scene visualization in Rerun.

Reads exclusively from this release tree via reader.py + conventions.py.
All data access goes through the release schema.

Output rrd has three views:
  Top         dashcam video panel (raw mp4 logged once as AssetVideo)
  Bottom-L    Cockpit · Chase / FP — boxes + lanes + buildings + predicted-path
  Bottom-R    4D cloud · FP / Chase — accumulated voxel cloud, 3 layers

Three voxel-cloud layers per scene_frame:
  background     — everything not inside a tracked box
  static-object  — inside a static_tracks box (workzone props)
  dynamic        — inside a dynamic_tracks box, OR pixels under a 2D
                   person/vehicle mask that overlap a dynamic box's
                   projected image bbox

Static voxels are voxelized + dedup'd then logged once at scene_idx
(rerun retains the value forward). Dynamic voxels are logged per tick
and replaced. Boxes are interpolated per tick at args.fps so motion
stays smooth at the AssetVideo's playback rate.

Usage:
    python scripts/visualize_4d_cloud.py --snippet <name>
    python scripts/visualize_4d_cloud.py --snippet <name> --start_time 5 --end_time 15
    python scripts/visualize_4d_cloud.py --snippet <name> --image_scale 0.5
"""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

# Support direct execution from a source checkout.
import sys
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import av
import cv2
import numpy as np
import rerun as rr
import rerun.blueprint as rrb
from pycocotools import mask as mask_utils

import conventions as C
import reader as R
from viz import geometry as G
from viz import interpolators as INTERP
from viz.theme import THEMES
from viz.undistort import make_undistort_maps, undistort_frame


# ---- Configuration --------------------------------------------------------------

# Dataset root. Set via __file__ so the script is portable inside the
# release tree.
RELEASE_ROOT = Path(__file__).resolve().parents[1]

# Theme — drives background, lane / building / ego_box colors. Per-class
# palette comes from conventions.PALETTE_DARK / PALETTE_LIGHT.
THEME_NAME = "light"

# Pixel stride when back-projecting depth. stride=2 -> ~520k samples /
# frame at 1080p (processing uses the depth resolution, approximately 387 x 218).
PIXEL_STRIDE = 2

# Voxel size for the persistent static cloud. 10 cm: pavement texture
# survives, foliage looks solid, voxel counts drop ~10x vs 5 cm.
STATIC_VOXEL_M = 0.10

# Point radii (m). All under STATIC_VOXEL_M so adjacent voxels read as
# discrete points. Dynamic slightly larger so moving objects pop.
BACKGROUND_POINT_RADIUS_M = 0.035
STATIC_OBJECT_POINT_RADIUS_M = 0.050
DYNAMIC_POINT_RADIUS_M = 0.050

# 3D box overlay radii: thinner here than the static / dynamic point
# radii so wireframes stay distinct from the cloud.
BOX_WIREFRAME_BASE_RADIUS_M = 0.04

# Cockpit-tab geometry.
LANE_RADIUS_M = 80.0          # clip lanes to a generous neighbourhood of ego
BUILD_BUFFER_DEG = 0.0025     # ENU bbox buffer for building loading (≈250 m)
PREDICT_HORIZON_S = 4.0
PREDICT_DT_S = 0.25
PREDICT_HALF_WIDTH_M = 0.5
PREDICT_Z_LIFT_M = 0.05

# Depth gating.
DEPTH_MIN_M = 0.5
DEPTH_MAX_M = 30.0

# 2D tracking class names (lowercased) whose masks contribute to the
# dynamic image-mask refinement. Match the COCO category names in
# tracking_2d/<snippet>.json (which uses "person", "vehicle", not the
# 3D "pedestrian" name). 3D tracks are split via `kind="dynamic"` on the
# release reader, so this set is only the 2D filter.
DYNAMIC_CLASSES = {"person", "vehicle"}

# Pad the projected image bbox of each dynamic 3D box before
# intersecting with the undistorted person/vehicle mask.
DYNAMIC_BBOX_PAD_PX = 8

# Saturation boost on cloud RGB before voxelization (1.0 = off).
COLOR_SATURATION_BOOST = 1.6

# Swept-ego-cull box. Drop background voxels inside this AABB at any
# pose along the trajectory (in vehicle frame, X=fwd Y=left Z=up,
# origin at camera mount). Vertical extent in metres-above-road.
EGO_CULL_DISABLE = False
EGO_CULL_Z_FLOOR_M = 0.8
EGO_CULL_Z_CEIL_M = 5.00
EGO_CULL_LATERAL_BUFFER_M = 0.1
EGO_CULL_FORWARD_BUFFER_M = 0.0

# Camera-frame ego-body cull for backprojected pixels. Tighter band than
# the swept cull — only the actual chassis volume above the ground band.
EGO_BOX_GROUND_EPS_M = 0.20


# ---- helpers ---------------------------------------------------------------

def _path_slug(s):
    return s.replace(" ", "_")


def _ecef_to_enu_with_snap(t_ecef, lat0, lon0, n_ground, d_ground):
    """ENU position with z replaced by signed distance to the (already-
    normalized) ground plane. The resulting z coordinate
    represents height above the plane."""
    t_ecef = np.asarray(t_ecef, dtype=np.float64)
    t_enu = C.ecef_to_enu(t_ecef, lat0, lon0)
    t_enu[2] = float(n_ground @ t_ecef + d_ground)
    return t_enu


def _vehicle_pose_enu_snapped(R_cam_ecef, t_ecef, lat0, lon0,
                              R_ecef2enu, n_ground, d_ground):
    """Camera-in-ECEF (RDF) -> 4x4 vehicle-in-ENU (ROS) with z snapped."""
    R_veh_enu = R_ecef2enu @ R_cam_ecef @ C.M_VEHICLE_FROM_CAMERA
    t_ecef = np.asarray(t_ecef, dtype=np.float64)
    t_enu = C.ecef_to_enu(t_ecef, lat0, lon0)
    t_enu[2] = float(n_ground @ t_ecef + d_ground)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_veh_enu
    T[:3, 3] = t_enu
    return T


def _voxels_in_swept_ego_box(voxels_enu, ego_t_enu, ego_R_veh_enu,
                             ego_vehicle):
    """True for each voxel that lies inside the swept-cull AABB at any
    pose along the trajectory.
    """
    if len(voxels_enu) == 0 or len(ego_t_enu) == 0:
        return np.zeros(len(voxels_enu), dtype=bool)
    in_box = np.zeros(len(voxels_enu), dtype=bool)
    x_min = -ego_vehicle.rear_bumper_offset_m - EGO_CULL_FORWARD_BUFFER_M
    x_max =  ego_vehicle.front_bumper_offset_m + EGO_CULL_FORWARD_BUFFER_M
    y_min = -ego_vehicle.width_m / 2.0 - EGO_CULL_LATERAL_BUFFER_M
    y_max =  ego_vehicle.width_m / 2.0 + EGO_CULL_LATERAL_BUFFER_M
    z_floor = -ego_vehicle.camera_height_m + EGO_CULL_Z_FLOOR_M
    z_ceil = -ego_vehicle.camera_height_m + EGO_CULL_Z_CEIL_M
    voxels_enu = np.asarray(voxels_enu, dtype=np.float64)
    for i in range(len(ego_t_enu)):
        delta = voxels_enu - ego_t_enu[i]
        p_veh = delta @ ego_R_veh_enu[i]
        in_pose = (
            (p_veh[:, 0] > x_min) & (p_veh[:, 0] < x_max)
            & (p_veh[:, 1] > y_min) & (p_veh[:, 1] < y_max)
            & (p_veh[:, 2] > z_floor) & (p_veh[:, 2] < z_ceil)
        )
        in_box |= in_pose
    return in_box


def _ego_box_garbage_mask(p_cam, ego_vehicle):
    """True for backprojected camera-frame points that fall inside the
    ego body above the road. Depth-net hallucinations at the windshield /
    hood / dashboard end up here.
    """
    p_veh = p_cam @ C.M_VEHICLE_FROM_CAMERA
    x_min, x_max = -ego_vehicle.rear_bumper_offset_m, ego_vehicle.front_bumper_offset_m
    y_min, y_max = -ego_vehicle.width_m / 2.0, ego_vehicle.width_m / 2.0
    z_floor = -ego_vehicle.camera_height_m + EGO_BOX_GROUND_EPS_M
    z_ceil = -ego_vehicle.camera_height_m + ego_vehicle.height_m
    return (
        (p_veh[:, 0] > x_min) & (p_veh[:, 0] < x_max)
        & (p_veh[:, 1] > y_min) & (p_veh[:, 1] < y_max)
        & (p_veh[:, 2] > z_floor) & (p_veh[:, 2] < z_ceil)
    )


def _boost_saturation(rgb, factor):
    """Bump HSV saturation; rgb is (N, 3) uint8 RGB. factor=1.0 is no-op."""
    if factor == 1.0 or len(rgb) == 0:
        return rgb
    arr = np.ascontiguousarray(rgb).reshape(1, -1, 3)
    hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[..., 1] = np.clip(hsv[..., 1] * factor, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB).reshape(-1, 3)


def _decode_rle_mask(rle):
    rle_in = dict(rle)
    if isinstance(rle_in.get("counts"), str):
        rle_in["counts"] = rle_in["counts"].encode("utf-8")
    return mask_utils.decode(rle_in)


def _union_pv_mask(dets, h, w):
    """Union of person/vehicle 2D masks at this frame in distorted space."""
    out = np.zeros((h, w), dtype=np.uint8)
    for d in dets:
        if d["class_name"].lower() not in DYNAMIC_CLASSES:
            continue
        m = _decode_rle_mask(d["mask_rle"])
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
        out |= (m > 0).astype(np.uint8)
    return out


def _project_box_image_bbox(R_box_ecef, t_box_ecef, size_lwh,
                            R_cam_ecef, t_cam_ecef, K, w, h):
    """Project a single oriented ECEF box into pinhole pixels. Returns
    (x0, y0, x1, y1) clipped + padded, or None if no front-of-camera projection."""
    L, W, H = size_lwh
    sx, sy, sz = L / 2.0, W / 2.0, H / 2.0
    corners_local = np.array([
        [-sx, -sy, -sz], [+sx, -sy, -sz], [+sx, +sy, -sz], [-sx, +sy, -sz],
        [-sx, -sy, +sz], [+sx, -sy, +sz], [+sx, +sy, +sz], [-sx, +sy, +sz],
    ], dtype=np.float64)
    corners_ecef = corners_local @ R_box_ecef.T + np.asarray(t_box_ecef)
    corners_cam = (corners_ecef - np.asarray(t_cam_ecef)) @ R_cam_ecef
    z = corners_cam[:, 2]
    in_front = z > 0.1
    if not np.any(in_front):
        return None
    cf = corners_cam[in_front]
    u = K[0, 0] * cf[:, 0] / cf[:, 2] + K[0, 2]
    v = K[1, 1] * cf[:, 1] / cf[:, 2] + K[1, 2]
    x0 = max(0, int(np.floor(u.min())) - DYNAMIC_BBOX_PAD_PX)
    y0 = max(0, int(np.floor(v.min())) - DYNAMIC_BBOX_PAD_PX)
    x1 = min(w - 1, int(np.ceil(u.max())) + DYNAMIC_BBOX_PAD_PX)
    y1 = min(h - 1, int(np.ceil(v.max())) + DYNAMIC_BBOX_PAD_PX)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _points_inside_box_world(p_world, center_world, half_sizes, R_box_world):
    """Vectorized AABB-in-rotated-frame containment for a batch of points."""
    if len(p_world) == 0:
        return np.zeros(0, dtype=bool)
    local = (p_world - center_world[None, :]) @ R_box_world
    return np.all(np.abs(local) <= half_sizes[None, :], axis=1)


def _voxelize_avg(pts, rgb, voxel_m, seen=None):
    """Bucket points into voxels of side voxel_m. Returns voxel-centre XYZ
    + RGB averaged within each voxel. Optional `seen` set dedups across calls."""
    if len(pts) == 0:
        return pts.reshape(0, 3), rgb.reshape(0, 3)
    idx = np.floor(pts / voxel_m).astype(np.int64)
    BITS = 21
    OFFSET = 1 << (BITS - 1)
    keys = (((idx[:, 0] + OFFSET) << (2 * BITS))
            | ((idx[:, 1] + OFFSET) << BITS)
            | (idx[:, 2] + OFFSET))
    uniq, inv = np.unique(keys, return_inverse=True)
    M = len(uniq)
    sum_xyz = np.zeros((M, 3), dtype=np.float64)
    sum_rgb = np.zeros((M, 3), dtype=np.float64)
    counts = np.zeros(M, dtype=np.int64)
    np.add.at(sum_xyz, inv, pts.astype(np.float64))
    np.add.at(sum_rgb, inv, rgb.astype(np.float64))
    np.add.at(counts, inv, 1)
    avg_xyz = (sum_xyz / counts[:, None]).astype(np.float32)
    avg_rgb = np.clip(sum_rgb / counts[:, None], 0, 255).astype(np.uint8)
    if seen is None:
        return avg_xyz, avg_rgb
    keep = np.array([k not in seen for k in uniq.tolist()], dtype=bool)
    seen.update(uniq[keep].tolist())
    return avg_xyz[keep], avg_rgb[keep]


def _backproject_depth_native(depth, cont, K_d, stride):
    """Native-resolution back-projection. Returns (p_cam (N, 3), pixel_idx
    (N, 2) of (v, u) at depth resolution)."""
    H, W = depth.shape
    vs, us = np.mgrid[0:H:stride, 0:W:stride]
    z = depth[vs, us]
    c = cont[vs, us]
    valid = c & np.isfinite(z) & (z > DEPTH_MIN_M) & (z < DEPTH_MAX_M)
    vs_v = vs[valid]
    us_v = us[valid]
    z_v = z[valid].astype(np.float64)
    fx, fy, cx, cy = K_d[0, 0], K_d[1, 1], K_d[0, 2], K_d[1, 2]
    x_v = (us_v - cx) * z_v / fx
    y_v = (vs_v - cy) * z_v / fy
    p_cam = np.stack([x_v, y_v, z_v], axis=1)
    pixel_idx_d = np.stack([vs_v, us_v], axis=1)
    return p_cam, pixel_idx_d


def _index_2d_tracking_by_image(snippet):
    """Re-shape the COCO video_coco file into {image_name: [det, ...]}.
    Each det carries class_name, track_id, bbox_xyxy, mask_rle.
    """
    try:
        data = snippet.tracking_2d()
    except FileNotFoundError:
        return {}
    cat = {c["id"]: c["name"].lower() for c in data["categories"]}
    img = {im["id"]: im["file_name"] for im in data["images"]}
    by_image = {}
    for ann in data["annotations"]:
        cls = cat[ann["category_id"]]
        x, y, w, h = ann["bbox"]
        by_image.setdefault(img[ann["image_id"]], []).append({
            "class_name": cls,
            "track_id": int(ann.get("track_id", -1)),
            "bbox_xyxy": (float(x), float(y), float(x + w), float(y + h)),
            "mask_rle": ann["segmentation"],
        })
    return by_image


# ---- main ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--snippet", required=True)
    parser.add_argument("--save", type=Path, default=None,
                        help="Output .rrd path (default: output/<snippet>_4d_cloud.rrd).")
    parser.add_argument("--fps", type=int, default=30,
                        help="Logging tick rate (Hz). Cloud refreshes at native source FPS.")
    parser.add_argument("--start_time", type=float, default=None)
    parser.add_argument("--end_time", type=float, default=None)
    parser.add_argument("--image_scale", type=float, default=1.0,
                        help="Resize the dashcam image by this factor "
                             "(scales Pinhole intrinsics + the per-tick image, "
                             "or re-encodes --driver_view_mp4).")
    parser.add_argument(
        "--driver_view_mp4", type=Path, default=None,
        help="Pre-rendered MP4 (e.g. scripts/visualize_3d_objects.py's _ego_sbs.mp4 "
             "with BEV + boxes already drawn) to use as the dashcam panel. "
             "Defaults to RELEASE_ROOT/video/<snippet>.mp4 (raw 30 FPS "
             "dashcam) so the panel scrubs smoothly at MP4-native rate."
    )
    args = parser.parse_args()
    if args.image_scale <= 0 or args.image_scale > 1.0:
        sys.exit(f"--image_scale must be in (0, 1], got {args.image_scale}.")
    src_mp4 = (args.driver_view_mp4
               or (RELEASE_ROOT / "video" / f"{args.snippet}.mp4"))
    if not src_mp4.exists():
        sys.exit(f"Dashcam MP4 not found at {src_mp4}")

    # ---- Load snippet through the release reader -------------------------
    snippet = R.Snippet.load(RELEASE_ROOT, args.snippet)
    print(f"Snippet: {snippet}")

    K = snippet.K
    img_w, img_h = snippet.image_size
    n_scene = snippet.n_frames
    lat0, lon0 = snippet.projection_origin
    R_ecef2enu = C.ecef_to_enu_rotation_matrix(lat0, lon0)
    plane = snippet.ground_plane_ecef       # already normalized at repackage
    n_ground, d_ground = plane[:3], float(plane[3])
    ego_vehicle = snippet.ego_vehicle
    theme = THEMES[THEME_NAME]

    # ---- Make sure dashcam frames are extracted --------------------------
    # The release ships only video/<snippet>.mp4 (no pre-baked JPEGs).
    # scripts/extract_images.py decodes distorted frames. Apply
    # SIMPLE_RADIAL undistortion at read time below. Frames live in
    # $TMPDIR (outside the release tree).
    from scripts.extract_images import default_frame_dir, extract_images as _extract
    frame_dir = default_frame_dir(args.snippet)
    expected_first = frame_dir / snippet.frame(0).image_name
    if not expected_first.exists():
        print(f"Extracting frames -> {frame_dir}")
        _extract(args.snippet, RELEASE_ROOT, frame_dir)
    undistort_maps = make_undistort_maps()

    # ---- 2D tracking masks (distorted space) -----------------------------
    tracking_2d = _index_2d_tracking_by_image(snippet)
    if tracking_2d:
        print(f"-- 2D tracking: {sum(len(v) for v in tracking_2d.values())} dets "
              f"across {len(tracking_2d)} frames")

    # ---- Rerun init ------------------------------------------------------
    if args.save is None:
        args.save = RELEASE_ROOT / "output" / f"{args.snippet}_4d_cloud.rrd"
    args.save.parent.mkdir(parents=True, exist_ok=True)
    rr.init(f"4d_cloud_{args.snippet}")
    rr.save(str(args.save))

    rr.log("/world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    rr.log(
        "/world/ego/camera",
        rr.Transform3D(
            translation=[0.0, 0.0, 0.0],
            quaternion=rr.Quaternion(
                xyzw=G.rotmat_to_quat_xyzw(C.M_VEHICLE_FROM_CAMERA.T),
            ),
        ),
        static=True,
    )

    # ---- Class palette + AnnotationContext ------------------------------
    class_names = [c.name for c in snippet.categories]
    name_to_class_id = {c.name: c.id for c in snippet.categories}
    rr.log(
        "/",
        rr.AnnotationContext([
            (c.id, c.name, theme.palette[c.id % len(theme.palette)].tolist())
            for c in snippet.categories
        ]),
        static=True,
    )
    print(f"Class palette ({THEME_NAME}): {class_names}")

    # ---- Ego footprint box (orange "you-are-here" marker) ---------------
    ego_box_cx = (ego_vehicle.front_bumper_offset_m
                  - ego_vehicle.rear_bumper_offset_m) / 2.0
    ego_box_cz = -ego_vehicle.camera_height_m + ego_vehicle.height_m / 2.0
    rr.log(
        "/world/ego/box",
        rr.Boxes3D(
            centers=[[ego_box_cx, 0.0, ego_box_cz]],
            half_sizes=[[
                ego_vehicle.length_m / 2.0,
                ego_vehicle.width_m / 2.0,
                ego_vehicle.height_m / 2.0,
            ]],
            colors=[list(theme.ego_box)],
            radii=theme.box_radius,
            fill_mode=rr.components.FillMode.TransparentFillMajorWireframe,
            show_labels=False,
        ),
        static=True,
    )

    # ---- Driver-video panel ---------------------------------------------
    # Log src_mp4 (raw video/<snippet>.mp4 by default, or --driver_view_mp4
    # if given) as a single rr.AssetVideo. The dashcam panel is a
    # Spatial2DView at origin=/dashboard/driver_video, scrubbing at the
    # MP4's native rate (raw video is 30 FPS, bev_renderer's _ego_sbs.mp4
    # is also 30 FPS). Re-encoded to a local /tmp staging file first to
    # avoid network-filesystem flush and attribute-cache races.
    driver_tmp_dir = Path(tempfile.mkdtemp(prefix="roadwork4d_4d_"))
    if args.image_scale != 1.0:
        driver_mp4 = driver_tmp_dir / f"{args.snippet}_scale{args.image_scale:.2f}.mp4"
        src_container = av.open(str(src_mp4))
        src_stream = src_container.streams.video[0]
        src_w, src_h = src_stream.width, src_stream.height
        out_w = int(round(src_w * args.image_scale)) & ~1
        out_h = int(round(src_h * args.image_scale)) & ~1
        dst_container = av.open(str(driver_mp4), "w")
        dst_stream = dst_container.add_stream(
            "libx264", rate=src_stream.average_rate,
            options={"crf": "18"},
        )
        dst_stream.width = out_w
        dst_stream.height = out_h
        dst_stream.pix_fmt = "yuv420p"
        print(f"Re-encoding driver-view at {out_w}x{out_h} "
              f"(scale={args.image_scale}) -> {driver_mp4}")
        n_written = 0
        for frame in src_container.decode(src_stream):
            img = frame.to_ndarray(format="bgr24")
            if (out_w, out_h) != (src_w, src_h):
                img = cv2.resize(img, (out_w, out_h),
                                 interpolation=cv2.INTER_AREA)
            new_frame = av.VideoFrame.from_ndarray(img, format="bgr24")
            for packet in dst_stream.encode(new_frame):
                dst_container.mux(packet)
            n_written += 1
        for packet in dst_stream.encode():
            dst_container.mux(packet)
        dst_container.close()
        src_container.close()
        print(f"  wrote {n_written} frames "
              f"({driver_mp4.stat().st_size / 1e6:.1f} MB)")
    else:
        driver_mp4 = driver_tmp_dir / src_mp4.name
        shutil.copyfile(src_mp4, driver_mp4)
    print(f"Driver video: {driver_mp4}")
    video_asset = rr.AssetVideo(path=str(driver_mp4))
    rr.log("/dashboard/driver_video", video_asset, static=True)
    frame_ts_ns = video_asset.read_frame_timestamps_nanos()
    # rerun has copied the bytes into the rrd; the staged file is no
    # longer needed.
    shutil.rmtree(driver_tmp_dir, ignore_errors=True)

    # ---- Time window -----------------------------------------------------
    scene_ts = np.array([snippet.frame(i).timestamp_s for i in range(n_scene)],
                        dtype=np.float64)
    clip_t0 = float(scene_ts[0]) if args.start_time is None else max(float(scene_ts[0]), args.start_time)
    clip_t1 = float(scene_ts[-1]) if args.end_time is None else min(float(scene_ts[-1]), args.end_time)
    if clip_t0 >= clip_t1:
        sys.exit(f"Empty clip window: [{clip_t0:.2f}, {clip_t1:.2f}]s")

    in_window = (
        (frame_ts_ns >= int(clip_t0 * 1e9))
        & (frame_ts_ns <= int(clip_t1 * 1e9))
    )
    ts_window_ns = frame_ts_ns[in_window]
    rr.send_columns(
        "/dashboard/driver_video",
        indexes=[rr.TimeColumn("scene_time", duration=ts_window_ns * 1e-9)],
        columns=rr.VideoFrameReference.columns_nanos(ts_window_ns),
    )

    # ---- Ego + dynamic-box interpolators --------------------------------
    ego_trans_interp, ego_slerp = INTERP.build_ego_interpolators(snippet)
    dyn_interps = INTERP.build_instance_interpolators(snippet, kind="dynamic")
    print(f"Built interpolators: 1 ego + {len(dyn_interps)} dynamic instances.")

    # ---- Cockpit-tab static layers: lanes + buildings -------------------
    # Pre-compute ENU ego trajectory (positions + rotations) once. Used
    # for the lane neighborhood clip AND the swept-ego-box cull.
    ego_traj_enu = np.empty((n_scene, 3), dtype=np.float64)
    ego_R_veh_enu = np.empty((n_scene, 3, 3), dtype=np.float64)
    for i in range(n_scene):
        fr = snippet.frame(i)
        T_veh_i = _vehicle_pose_enu_snapped(
            fr.pose_ecef[:3, :3], fr.pose_ecef[:3, 3],
            lat0, lon0, R_ecef2enu, n_ground, d_ground,
        )
        ego_traj_enu[i] = T_veh_i[:3, 3]
        ego_R_veh_enu[i] = T_veh_i[:3, :3]
    ego_xy = ego_traj_enu[:, :2]

    # Lanes from reader.lanes() (already projected to ENU).
    lanes = snippet.lanes()
    n_lanes_logged = 0
    for j, centerline in enumerate(lanes):
        if len(centerline) < 2:
            continue
        cl_xy = np.asarray(centerline)[:, :2]
        dx = cl_xy[None, :, 0] - ego_xy[:, None, 0]
        dy = cl_xy[None, :, 1] - ego_xy[:, None, 1]
        if np.min(dx * dx + dy * dy) > LANE_RADIUS_M ** 2:
            continue
        # centerline is (Ni, 2) ENU; the boundaries function expects
        # (Ni, 2) or (Ni, 3) — pass a 2D array.
        left, right = G.centerline_to_lane_boundaries(centerline)
        rr.log(
            f"/world/map/lanes/{j}/boundary",
            rr.LineStrips3D([left, right],
                             colors=[list(theme.lane_boundary)], radii=0.025),
            static=True,
        )
        mesh = G.lane_surface_mesh(left, right)
        if mesh is not None:
            verts, tris = mesh
            rr.log(
                f"/world/map/lanes/{j}/surface",
                rr.Mesh3D(
                    vertex_positions=verts,
                    triangle_indices=tris,
                    albedo_factor=list(theme.lane_surface),
                ),
                static=True,
            )
        n_lanes_logged += 1
    print(f"Lanes: {n_lanes_logged}/{len(lanes)} within {LANE_RADIUS_M} m of ego path.")

    # Buildings — reader.buildings() already gives ENU footprints + heights.
    buildings = snippet.buildings()
    n_buildings_logged = 0
    for b_idx, b in enumerate(buildings):
        footprint_enu = b.footprint_enu.astype(np.float32)
        mesh = G.extrude_building(footprint_enu, b.height_m, base_z=0.0)
        if mesh is None:
            continue
        verts, tris = mesh
        rr.log(
            f"/world/map/buildings/{b_idx}",
            rr.Mesh3D(
                vertex_positions=verts,
                triangle_indices=tris,
                albedo_factor=list(theme.building),
            ),
            static=True,
        )
        if theme.building_edge is not None:
            fp = footprint_enu
            if len(fp) >= 2 and np.allclose(fp[0], fp[-1]):
                fp = fp[:-1]
            top_z = float(b.height_m)
            top = np.column_stack([fp, np.full(len(fp), top_z)]).astype(np.float32)
            top_closed = np.vstack([top, top[:1]])
            verticals = [
                np.array([[p[0], p[1], 0.0], [p[0], p[1], top_z]],
                         dtype=np.float32)
                for p in fp
            ]
            rr.log(
                f"/world/map/buildings/{b_idx}/edges",
                rr.LineStrips3D([top_closed, *verticals],
                                colors=[list(theme.building_edge)], radii=0.04),
                static=True,
            )
        n_buildings_logged += 1
    print(f"Buildings: {n_buildings_logged}/{len(buildings)} logged.")

    # ---- Static-object boxes: log once at first-seen --------------------
    # Same one-shot persist-forward pattern as the source visualizer.
    n_static_obj_boxes = 0
    seen_static_iids = set()
    for i in range(n_scene):
        first_seen_t = float(i) / float(C.SOURCE_FPS)
        if first_seen_t > clip_t1:
            break
        rr.set_time("scene_time", duration=max(first_seen_t, clip_t0))
        for box in snippet.boxes_at(i, kind="static"):
            iid = box.instance_id
            if iid in seen_static_iids:
                continue
            seen_static_iids.add(iid)
            cat_slug = _path_slug(box.category)
            cls_id = name_to_class_id.get(box.category, 0)
            R_obj_ecef = C.quat_wxyz_to_rotmat(box.rotation_wxyz)
            t_obj_enu = _ecef_to_enu_with_snap(
                box.translation_ecef, lat0, lon0, n_ground, d_ground,
            )
            R_obj_enu = R_ecef2enu @ R_obj_ecef
            half = box.size_lwh / 2.0
            rr.log(
                f"/world/boxes/static_object/{cat_slug}/{iid}",
                rr.Boxes3D(
                    centers=[t_obj_enu],
                    half_sizes=[half],
                    quaternions=[rr.Quaternion(
                        xyzw=G.rotmat_to_quat_xyzw(R_obj_enu),
                    )],
                    class_ids=[cls_id],
                    radii=G.box_wireframe_radius(half, BOX_WIREFRAME_BASE_RADIUS_M),
                    fill_mode=rr.components.FillMode.TransparentFillMajorWireframe,
                    show_labels=False,
                ),
            )
            n_static_obj_boxes += 1
    print(f"Logged {n_static_obj_boxes} static-object boxes (persist forward).")

    # ---- Per-tick loop --------------------------------------------------
    query_ts = np.arange(clip_t0, clip_t1 + 1e-9, 1.0 / float(args.fps))
    print(f"Logging {len(query_ts)} ticks at {args.fps} Hz "
          f"(cloud refresh at {C.SOURCE_FPS} Hz).")

    seen_background_voxels = set()
    seen_static_obj_voxels = set()
    last_scene_idx = -1
    n_background_logged = 0
    n_background_culled = 0
    n_static_obj_logged = 0
    n_dynamic_logged = 0
    active_dyn_box_paths = set()
    first_frame_diag = True

    for tick_idx, t in enumerate(query_ts):
        rr.set_time("scene_time", duration=float(t))

        # Smooth ego transform every tick.
        cam_T = INTERP.ego_T_at(float(t), ego_trans_interp, ego_slerp)
        T_veh = _vehicle_pose_enu_snapped(
            cam_T[:3, :3], cam_T[:3, 3],
            lat0, lon0, R_ecef2enu, n_ground, d_ground,
        )
        rr.log(
            "/world/ego",
            rr.Transform3D(
                translation=T_veh[:3, 3],
                quaternion=rr.Quaternion(
                    xyzw=G.rotmat_to_quat_xyzw(T_veh[:3, :3]),
                ),
            ),
        )

        # ---- Predicted-path ribbon ---------------------------------------
        t_end_predict = min(float(t) + PREDICT_HORIZON_S, scene_ts[-1])
        predict_t = np.arange(float(t), t_end_predict + 1e-9, PREDICT_DT_S)
        path = None
        if len(predict_t) >= 2:
            predict_ecef = ego_trans_interp(predict_t)
            predict_enu = np.array(
                [C.ecef_to_enu(p, lat0, lon0) for p in predict_ecef]
            )
            predict_enu[:, 2] = PREDICT_Z_LIFT_M
            fwd_world = T_veh[:3, :3] @ np.array([1.0, 0.0, 0.0])
            ego_xy_now = T_veh[:2, 3]
            bumper_d = ego_vehicle.front_bumper_offset_m
            front_bumper = np.array([
                ego_xy_now[0] + bumper_d * fwd_world[0],
                ego_xy_now[1] + bumper_d * fwd_world[1],
                PREDICT_Z_LIFT_M,
            ])
            along_fwd = (predict_enu[:, :2] - ego_xy_now[None, :]) @ fwd_world[:2]
            ahead = predict_enu[along_fwd > bumper_d]
            if len(ahead) >= 1:
                path = np.vstack([front_bumper[None, :], ahead])
        ribbon = (G.predicted_path_ribbon(
            path, PREDICT_HALF_WIDTH_M, PREDICT_Z_LIFT_M,
            rgb=theme.predicted_path_rgb,
        ) if path is not None else None)
        if ribbon is not None:
            verts, tris, colors = ribbon
            rr.log("/world/predicted_path",
                   rr.Mesh3D(vertex_positions=verts, triangle_indices=tris,
                              vertex_colors=colors))
        else:
            rr.log("/world/predicted_path", rr.Clear(recursive=False))

        # ---- Per-tick interpolated dynamic boxes -------------------------
        # Each instance is logged as a full Boxes3D at world-frame center +
        # quaternion, replaced every tick. Stale paths are cleared when an
        # instance leaves the scene.
        seen_box_paths_this_tick = set()
        for iid, meta in dyn_interps.items():
            if t < meta["t_start"] - 1e-6 or t > meta["t_end"] + 1e-6:
                continue
            t_q = float(min(max(t, meta["t_start"]), meta["t_end"]))
            trans = meta["trans_interp"](t_q)
            R_obj_ecef_t = meta["slerp"]([t_q]).as_matrix()[0]
            category = meta["category"]
            cat_slug = _path_slug(category)
            cls_id = name_to_class_id.get(category, 0)
            t_obj_enu = _ecef_to_enu_with_snap(
                trans, lat0, lon0, n_ground, d_ground,
            )
            R_obj_enu = R_ecef2enu @ R_obj_ecef_t
            half = np.asarray(meta["size"], dtype=np.float64) / 2.0
            entity = f"/world/boxes/dynamic/{cat_slug}/{iid}"
            rr.log(
                entity,
                rr.Boxes3D(
                    centers=[t_obj_enu],
                    half_sizes=[half],
                    quaternions=[rr.Quaternion(
                        xyzw=G.rotmat_to_quat_xyzw(R_obj_enu),
                    )],
                    class_ids=[cls_id],
                    radii=G.box_wireframe_radius(
                        half, BOX_WIREFRAME_BASE_RADIUS_M,
                    ),
                    fill_mode=rr.components.FillMode.TransparentFillMajorWireframe,
                    show_labels=False,
                ),
            )
            seen_box_paths_this_tick.add(entity)
            active_dyn_box_paths.add(entity)
        stale = active_dyn_box_paths - seen_box_paths_this_tick
        for p in stale:
            rr.log(p, rr.Clear(recursive=True))
        active_dyn_box_paths -= stale

        # Cloud + image only refresh on scene-frame changes.
        scene_idx = max(0, min(n_scene - 1, int(round(t * C.SOURCE_FPS))))
        if scene_idx == last_scene_idx:
            continue
        last_scene_idx = scene_idx

        fr = snippet.frame(scene_idx)
        img_name = fr.image_name
        img_path = frame_dir / img_name
        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            continue
        img_bgr_undist = undistort_frame(img_bgr, undistort_maps)
        h, w = img_bgr_undist.shape[:2]

        # Native depth canvas (~387 x 218 for 1920 x 1080 cameras).
        depth_metric = snippet.depth(scene_idx)
        cont = snippet.depth_continuity_mask(scene_idx).astype(bool)
        h_d, w_d = depth_metric.shape

        sx = w_d / float(img_w)
        sy = h_d / float(img_h)
        K_d = np.array([
            [K[0, 0] * sx, 0.0,           K[0, 2] * sx],
            [0.0,          K[1, 1] * sy,  K[1, 2] * sy],
            [0.0,          0.0,           1.0],
        ], dtype=np.float64)

        p_cam, pixel_idx_d = _backproject_depth_native(
            depth_metric, cont, K_d, PIXEL_STRIDE,
        )
        if len(p_cam) == 0:
            continue

        # Cull windshield/hood/dashboard depth-net hallucinations.
        garbage = _ego_box_garbage_mask(p_cam, ego_vehicle)
        n_garbage = int(garbage.sum())
        if n_garbage:
            keep = ~garbage
            p_cam = p_cam[keep]
            pixel_idx_d = pixel_idx_d[keep]
        if len(p_cam) == 0:
            continue

        # Map depth-canvas pixels back to full-res image for RGB lookup.
        u_img = np.clip((pixel_idx_d[:, 1] / sx).astype(np.int64), 0, img_w - 1)
        v_img = np.clip((pixel_idx_d[:, 0] / sy).astype(np.int64), 0, img_h - 1)
        rgb = img_bgr_undist[v_img, u_img][:, ::-1]   # BGR -> RGB
        rgb = _boost_saturation(np.ascontiguousarray(rgb), COLOR_SATURATION_BOOST)
        pixel_idx = np.stack([v_img, u_img], axis=1)

        if first_frame_diag:
            first_frame_diag = False
            print(f"  first frame: {len(rgb)} pts after ego-box cull "
                  f"({n_garbage} dropped)  "
                  f"R[{rgb[:, 0].min()}-{rgb[:, 0].max()}]  "
                  f"G[{rgb[:, 1].min()}-{rgb[:, 1].max()}]  "
                  f"B[{rgb[:, 2].min()}-{rgb[:, 2].max()}]")

        # Camera (RDF) -> world ENU using SCENE-frame ego pose.
        T_scene_veh = _vehicle_pose_enu_snapped(
            fr.pose_ecef[:3, :3], fr.pose_ecef[:3, 3],
            lat0, lon0, R_ecef2enu, n_ground, d_ground,
        )
        R_world_cam = T_scene_veh[:3, :3] @ C.M_VEHICLE_FROM_CAMERA.T
        p_world = p_cam @ R_world_cam.T + T_scene_veh[:3, 3]

        # ---- Cloud-classification at this scene_idx ----------------------
        # Stamp pixel containment in dynamic / static-object boxes. Dynamic
        # bboxes are also kept so the 2D pv-mask refinement below can union
        # them.
        dyn_xyz = np.zeros(len(p_world), dtype=bool)
        static_obj_xyz = np.zeros(len(p_world), dtype=bool)
        R_cam_ecef = fr.pose_ecef[:3, :3]
        t_cam_ecef = fr.pose_ecef[:3, 3]

        dyn_box_infos = []
        for box in snippet.boxes_at(scene_idx, kind="dynamic"):
            R_obj_ecef = C.quat_wxyz_to_rotmat(box.rotation_wxyz)
            t_obj_ecef = box.translation_ecef
            t_obj_enu = _ecef_to_enu_with_snap(
                t_obj_ecef, lat0, lon0, n_ground, d_ground,
            )
            R_obj_enu = R_ecef2enu @ R_obj_ecef
            half = box.size_lwh / 2.0
            dyn_xyz |= _points_inside_box_world(
                p_world, t_obj_enu, half, R_obj_enu,
            )
            bbox = _project_box_image_bbox(
                R_obj_ecef, t_obj_ecef, box.size_lwh,
                R_cam_ecef, t_cam_ecef, K, w, h,
            )
            dyn_box_infos.append({"bbox": bbox})

        for box in snippet.boxes_at(scene_idx, kind="static"):
            R_obj_ecef = C.quat_wxyz_to_rotmat(box.rotation_wxyz)
            t_obj_enu = _ecef_to_enu_with_snap(
                box.translation_ecef, lat0, lon0, n_ground, d_ground,
            )
            R_obj_enu = R_ecef2enu @ R_obj_ecef
            half = box.size_lwh / 2.0
            inside = _points_inside_box_world(p_world, t_obj_enu, half, R_obj_enu)
            static_obj_xyz |= inside

        # 2D person/vehicle mask, undistorted to image coords. Intersected
        # with the union of dynamic-box image-bboxes to decide which
        # backprojected pixels belong to the dynamic bucket.
        pv_undist_bool = None
        any_dyn_bbox = any(b["bbox"] is not None for b in dyn_box_infos)
        if tracking_2d and any_dyn_bbox:
            dets = tracking_2d.get(img_name, [])
            if any(d["class_name"] in DYNAMIC_CLASSES for d in dets):
                pv_dist = _union_pv_mask(dets, img_h, img_w)
                pv_undist = (undistort_frame(pv_dist, undistort_maps)
                             if undistort_maps is not None else pv_dist)
                pv_undist = (pv_undist > 0).astype(np.uint8)
                if pv_undist.shape != (h, w):
                    pv_undist = cv2.resize(pv_undist, (w, h),
                                           interpolation=cv2.INTER_NEAREST)
                pv_undist_bool = pv_undist.astype(bool)

        dynamic = dyn_xyz.copy()
        if pv_undist_bool is not None:
            # Pixels that are inside the pv-mask AND inside ANY dynamic-box
            # image-bbox count as dynamic. The bboxes are already padded by
            # DYNAMIC_BBOX_PAD_PX inside _project_box_image_bbox.
            union_box_img = np.zeros((h, w), dtype=bool)
            for info in dyn_box_infos:
                if info["bbox"] is None:
                    continue
                x0, y0, x1, y1 = info["bbox"]
                union_box_img[y0:y1 + 1, x0:x1 + 1] = True
            pixel_dyn_mask = pv_undist_bool & union_box_img
            dynamic |= pixel_dyn_mask[pixel_idx[:, 0], pixel_idx[:, 1]]

        # Disjoint buckets: dynamic > static-object > background.
        static_obj_mask = static_obj_xyz & ~dynamic
        background_mask = ~dynamic & ~static_obj_mask

        # ---- Log background slice (voxelized, swept-cull) ---------------
        if np.any(background_mask):
            bg_xyz, bg_rgb = _voxelize_avg(
                p_world[background_mask], rgb[background_mask],
                STATIC_VOXEL_M, seen=seen_background_voxels,
            )
            if len(bg_xyz):
                if not EGO_CULL_DISABLE:
                    in_swept = _voxels_in_swept_ego_box(
                        bg_xyz, ego_traj_enu, ego_R_veh_enu, ego_vehicle,
                    )
                    keep = ~in_swept
                    n_background_culled += int(in_swept.sum())
                    bg_xyz = bg_xyz[keep]
                    bg_rgb = bg_rgb[keep]
                if len(bg_xyz):
                    rr.log(
                        f"/world/cloud/background/{scene_idx:06d}",
                        rr.Points3D(positions=bg_xyz, colors=bg_rgb,
                                    radii=BACKGROUND_POINT_RADIUS_M),
                    )
                    n_background_logged += len(bg_xyz)

        # ---- Log static-object slice (voxelized, persists) -------------
        if np.any(static_obj_mask):
            so_xyz, so_rgb = _voxelize_avg(
                p_world[static_obj_mask], rgb[static_obj_mask],
                STATIC_VOXEL_M, seen=seen_static_obj_voxels,
            )
            if len(so_xyz):
                rr.log(
                    f"/world/cloud/static_object/{scene_idx:06d}",
                    rr.Points3D(positions=so_xyz, colors=so_rgb,
                                radii=STATIC_OBJECT_POINT_RADIUS_M),
                )
                n_static_obj_logged += len(so_xyz)

        # ---- Log dynamic slice (per-tick, replaces previous) ------------
        if np.any(dynamic):
            dyn_xyz_pts = p_world[dynamic].astype(np.float32)
            dyn_rgb_pts = rgb[dynamic].astype(np.uint8)
            rr.log(
                "/world/cloud/dynamic",
                rr.Points3D(
                    positions=dyn_xyz_pts, colors=dyn_rgb_pts,
                    radii=DYNAMIC_POINT_RADIUS_M,
                ),
            )
            n_dynamic_logged += len(dyn_xyz_pts)
        else:
            rr.log("/world/cloud/dynamic", rr.Clear(recursive=False))

        if (scene_idx + 1) % 20 == 0 or scene_idx == 0:
            print(f"  scene_idx {scene_idx + 1}/{n_scene} (t={t:.2f}s, "
                  f"cum bg voxels={len(seen_background_voxels):,}, "
                  f"obj voxels={len(seen_static_obj_voxels):,})")

    print(f"Total: {len(seen_background_voxels):,} background voxels logged "
          f"({n_background_culled:,} dropped by swept-ego-box), "
          f"{len(seen_static_obj_voxels):,} static-object voxels, "
          f"{n_dynamic_logged:,} dynamic point-instances")

    # ---- Blueprint: top dashcam + bottom split (Cockpit | Cloud) -------
    bg = rrb.Background(color=list(theme.background))
    chase_eye = rrb.EyeControls3D(
        kind=rrb.components.Eye3DKind.Orbital,
        tracking_entity="/world/ego",
        position=[-14.0, 0.0, 6.0],
        look_target=[25.0, 0.0, 0.5],
        eye_up=[0.0, 0.0, 1.0],
    )
    fp_eye = rrb.EyeControls3D(
        kind=rrb.components.Eye3DKind.FirstPerson,
        position=[0.0, 0.0, 0.0],
        look_target=[10.0, 0.0, 0.0],
        eye_up=[0.0, 0.0, 1.0],
    )
    cockpit_chase_contents = [
        "/world/ego/box",
        "/world/boxes/**",
        "/world/map/**",
        "/world/predicted_path",
    ]
    cockpit_fp_contents = [
        "/world/boxes/**",
        "/world/map/**",
        "/world/predicted_path",
    ]
    cloud_contents = ["/world/cloud/**", "/world/boxes/**"]

    def _3d(name, contents, eye):
        return rrb.Spatial3DView(
            name=name, origin="/world/ego", contents=contents,
            eye_controls=eye, background=bg,
            line_grid=rrb.LineGrid3D(visible=False),
        )

    ego_camera_view = rrb.Spatial2DView(
        name="Ego camera",
        origin="/dashboard/driver_video",
    )
    blueprint = rrb.Blueprint(
        rrb.Vertical(
            ego_camera_view,
            rrb.Horizontal(
                rrb.Tabs(
                    _3d("Cockpit · Chase", cockpit_chase_contents, chase_eye),
                    _3d("Cockpit · FP",    cockpit_fp_contents,    fp_eye),
                ),
                rrb.Tabs(
                    _3d("Cloud · FP",    cloud_contents, fp_eye),
                    _3d("Cloud · Chase", cloud_contents, chase_eye),
                ),
            ),
            row_shares=[2, 3],
        ),
        collapse_panels=True,
    )
    rr.send_blueprint(blueprint)
    print(f"Saved Rerun session to {args.save}")
    print("View it: scp the file locally + drag onto https://app.rerun.io")


if __name__ == "__main__":
    main()
