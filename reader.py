"""Dataset records and lazy-loading accessors for ROADWork4D.

Snippet provides access to camera poses, object tracks, ego trajectories,
map geometry, images, depth, and sparse reconstructions. Coordinate and
quaternion conversions are defined in conventions.

Data is organized by snippet under core/, video/, depth/, sfm/, tracking_2d/,
and osm/. Optional packages are loaded only when requested. Extracted images
are read from images/<snippet>/ or the temporary frame cache populated by
scripts/extract_images.py.

Example:
    from reader import Snippet

    snippet = Snippet.load(release_root, snippet_name)
    frame = snippet.frame(10)
    boxes = snippet.boxes_at(10, kind="dynamic")
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import conventions as C

# Snippet names are <city>_<32-hex video id>_<seg>_<offset>_snippet, where
# <city> itself may contain underscores (san_antonio, new_york_city, ...).
_SNIPPET_NAME_RE = re.compile(
    r"^(?P<city>.+?)_(?P<video_id>[0-9a-f]{32})"
    r"_(?P<segment>\d+)_(?P<offset>\d+)_snippet$")


@dataclass(frozen=True)
class SnippetName:
    """Structured fields of a snippet name (see `parse_snippet_name`)."""
    city_raw: str        # 'new_york_city'
    city: str            # 'New York City'
    video_id: str        # 32-hex source video id
    segment: int
    offset: int


def parse_snippet_name(snippet_name: str) -> SnippetName:
    """Split a snippet name into its fields.

    >>> parse_snippet_name(
    ...     "san_antonio_0dcb23fcd9c643bc9b41ec533abf0959_000001_09690_snippet"
    ... ).city
    'San Antonio'
    """
    m = _SNIPPET_NAME_RE.match(snippet_name)
    if m is None:
        raise ValueError(f"not a snippet name: {snippet_name!r}")
    return SnippetName(
        city_raw=m["city"],
        city=m["city"].replace("_", " ").title(),
        video_id=m["video_id"],
        segment=int(m["segment"]),
        offset=int(m["offset"]),
    )


def snippet_city(snippet_name: str) -> str:
    """Human-readable city from a snippet name.

    >>> snippet_city("san_antonio_0dcb23fcd9c643bc9b41ec533abf0959_000001_09690_snippet")
    'San Antonio'
    """
    return parse_snippet_name(snippet_name).city


# COLMAP camera model table: model_id -> (name, num_params).
_COLMAP_MODELS = {
    0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5), 4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12), 7: ("FOV", 5), 8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12),
}


# ---------------------------------------------------------------------------
# Lightweight records returned by Snippet methods
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EgoVehicle:
    length_m: float
    width_m: float
    height_m: float
    wheelbase_m: float
    camera_height_m: float
    front_bumper_offset_m: float
    rear_bumper_offset_m: float


@dataclass(frozen=True)
class Category:
    id: int
    name: str
    kind: str           # "dynamic" | "static"


@dataclass(frozen=True)
class FrameRecord:
    frame_id: int                       # 0-indexed
    image_name: str                     # "seq_000001.jpg" (1-indexed)
    timestamp_s: float
    pose_ecef: np.ndarray               # (4, 4) camera-in-ECEF, RDF
    pose_enu_vehicle: np.ndarray        # (4, 4) vehicle-in-ENU, ROS


@dataclass(frozen=True)
class Box:
    instance_id: int
    category: str
    kind: str                           # "dynamic" | "static"
    translation_ecef: np.ndarray        # (3,)
    translation_enu: np.ndarray         # (3,)
    rotation_wxyz: np.ndarray           # (4,) object-in-ECEF, ROS object axes
    yaw_enu: float
    size_lwh: np.ndarray                # (3,) L, W, H
    confidence: float


@dataclass(frozen=True)
class Track:
    instance_id: int
    category: str
    category_id: int
    kind: str
    first_frame: int
    last_frame: int
    size_lwh: np.ndarray
    mean_confidence: float              # averaged across all per-frame detections of this track
    original_instance_id: int           # pre-renumber id, for traceability


@dataclass(frozen=True)
class SfmCamera:
    camera_id: int
    model: str                          # COLMAP model name, e.g. "PINHOLE"
    width: int
    height: int
    params: np.ndarray                  # model-specific, COLMAP order


@dataclass(frozen=True)
class SfmImage:
    image_id: int
    name: str                           # "seq_000042.jpg"
    qvec_wxyz: np.ndarray               # (4,) world->camera rotation
    tvec: np.ndarray                    # (3,) world->camera translation
    camera_id: int

    @property
    def camera_center(self) -> np.ndarray:
        """Camera position in the SfM world frame: C = -R^T t."""
        R = C.quat_wxyz_to_rotmat(self.qvec_wxyz)
        return -(R.T @ self.tvec)


@dataclass(frozen=True)
class EgoState:
    timestamp_s: float
    position_enu: np.ndarray            # (3,)
    position_gps: tuple[float, float, float]   # (lat, lon, alt)
    heading_rad: float                  # 0 = +East, π/2 = +North
    velocity_enu: np.ndarray            # (2,) m/s
    acceleration_enu: np.ndarray        # (2,) m/s^2


@dataclass(frozen=True)
class Building:
    footprint_enu: np.ndarray           # (N, 2) east/north
    height_m: float


# ---------------------------------------------------------------------------
# Snippet
# ---------------------------------------------------------------------------

class Snippet:
    """Lazy access to one snippet's metadata and data packages.

    The manifest is supplied at construction. Frame records, tracks, and map
    geometry are loaded on first access and cached. Images and depth slices
    are read on demand without caching the full sequence in memory.
    """

    def __init__(self, release_root: Path, name: str, manifest: dict):
        self._root = Path(release_root)
        self.snippet_name = name
        self._manifest = manifest

        # Eager fields from manifest
        self.fps: int = int(manifest["source_fps"])
        self.n_frames: int = int(manifest["n_frames"])
        self.duration_s: float = float(manifest["duration_s"])
        self.image_size: tuple[int, int] = (
            int(manifest["image"]["width"]),
            int(manifest["image"]["height"]),
        )
        # Two cameras: PINHOLE (undistorted, the workhorse) and SIMPLE_RADIAL
        # (the raw mp4). See conventions.py "Camera rig" for the full story.
        intr = manifest["cameras"]["pinhole"]["intrinsics"]
        self.K: np.ndarray = np.array(
            [[intr["fx"], 0.0, intr["cx"]],
             [0.0, intr["fy"], intr["cy"]],
             [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        self.k1: float = float(
            manifest["cameras"]["simple_radial"]["intrinsics"]["k1"]
        )
        # Fleet-wide constants surfaced from conventions for convenience.
        self.valid_crop: tuple[int, int, int, int] = (
            C.VALID_CROP_X, C.VALID_CROP_Y, C.VALID_CROP_W, C.VALID_CROP_H,
        )
        self.projection_origin: tuple[float, float] = (
            float(manifest["projection_origin"]["lat"]),
            float(manifest["projection_origin"]["lon"]),
        )
        self.ground_plane_ecef: np.ndarray = np.array(
            manifest["ground_plane_ecef"], dtype=np.float64,
        )
        self.ego_vehicle: EgoVehicle = EgoVehicle(
            length_m=manifest["ego_vehicle"]["length_m"],
            width_m=manifest["ego_vehicle"]["width_m"],
            height_m=manifest["ego_vehicle"]["height_m"],
            wheelbase_m=manifest["ego_vehicle"]["wheelbase_m"],
            camera_height_m=manifest["ego_vehicle"]["camera_height_m"],
            front_bumper_offset_m=manifest["ego_vehicle"]["front_bumper_offset_m"],
            rear_bumper_offset_m=manifest["ego_vehicle"]["rear_bumper_offset_m"],
        )
        self.categories: list[Category] = [
            Category(c["id"], c["name"], c["kind"])
            for c in manifest["categories"]
        ]

        # Lazy caches
        self._frames_data_cache: dict[str, Any] | None = None  # raw frames.json
        self._frames_records_cache: list[FrameRecord] | None = None  # parsed
        self._tracks_data_cache: dict[str, Any] | None = None  # raw tracks.json
        self._ego_traj_cache: list[EgoState] | None = None
        self._ego_interp_cache: dict | None = None
        self._lanes_cache: list[np.ndarray] | None = None
        self._buildings_cache: list[Building] | None = None
        self._depth_h5 = None                                  # h5py.File
        self._tracking_2d_cache: dict | None = None

    # ----- identity ---------------------------------------------------------

    @property
    def city(self) -> str:
        """Human-readable city, e.g. 'San Antonio' (see `snippet_city`)."""
        return snippet_city(self.snippet_name)

    @property
    def video_id(self) -> str:
        """32-hex id of the source video (shared by sibling snippets).
        Group by this to build splits that do not leak across a video."""
        return parse_snippet_name(self.snippet_name).video_id

    @property
    def segment(self) -> int:
        """Segment index within the source video."""
        return parse_snippet_name(self.snippet_name).segment

    @property
    def offset(self) -> int:
        """Frame offset of the snippet within its segment."""
        return parse_snippet_name(self.snippet_name).offset

    # ----- factory ---------------------------------------------------------

    @classmethod
    def load(cls, release_root: str | Path, name: str) -> "Snippet":
        """Loads a snippet from its manifest.

        Args:
            release_root: Directory containing the dataset packages.
            name: Snippet identifier matching its directory under core/.

        Returns:
            A snippet with manifest metadata loaded.

        Raises:
            FileNotFoundError: The snippet manifest is missing.
        """
        release_root = Path(release_root)
        manifest_path = release_root / "core" / name / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(
                f"manifest.json missing for {name}. Expected at {manifest_path}. "
                f"Mount the `core/` package."
            )
        with open(manifest_path) as f:
            manifest = json.load(f)
        return cls(release_root, name, manifest)

    # ----- frames + ego pose ----------------------------------------------

    def _frames_data(self) -> dict:
        """Raw frames.json dict, lazily loaded."""
        if self._frames_data_cache is None:
            with open(self._core("frames.json")) as f:
                self._frames_data_cache = json.load(f)
        return self._frames_data_cache

    def frames(self) -> list[FrameRecord]:
        if self._frames_records_cache is None:
            self._frames_records_cache = self._load_frames()
        return self._frames_records_cache

    def frame(self, i: int) -> FrameRecord:
        return self.frames()[i]

    def _load_frames(self) -> list[FrameRecord]:
        data = self._frames_data()
        out: list[FrameRecord] = []
        for fi in data["frames"]:
            t = fi["pose_ecef"]["translation"]
            q = fi["pose_ecef"]["rotation_wxyz"]
            T_ecef = np.eye(4, dtype=np.float64)
            T_ecef[:3, :3] = C.quat_wxyz_to_rotmat(q)
            T_ecef[:3, 3] = np.asarray(t, dtype=np.float64)

            pe = fi.get("pose_enu_vehicle")
            if pe is None:
                # Derived if absent
                T_enu = C.vehicle_pose_enu(
                    T_ecef[:3, :3], T_ecef[:3, 3],
                    *self.projection_origin,
                    ground_plane=self.ground_plane_ecef,
                )
            else:
                T_enu = np.eye(4, dtype=np.float64)
                T_enu[:3, :3] = C.quat_wxyz_to_rotmat(pe["rotation_wxyz"])
                T_enu[:3, 3] = np.asarray(pe["translation"], dtype=np.float64)

            out.append(FrameRecord(
                frame_id=int(fi["frame_id"]),
                image_name=fi["image_name"],
                timestamp_s=float(fi["timestamp_s"]),
                pose_ecef=T_ecef,
                pose_enu_vehicle=T_enu,
            ))
        return out

    # ----- tracks ----------------------------------------------------------

    def tracks(self, kind: str | None = None) -> list[Track]:
        """Return tracks (per-instance metadata), optionally filtered by kind."""
        data = self._tracks_data()
        out = []
        for iid_str, inst in data["instances"].items():
            if kind is not None and inst["kind"] != kind:
                continue
            out.append(Track(
                instance_id=int(iid_str),
                category=inst["category"],
                category_id=int(inst["category_id"]),
                kind=inst["kind"],
                first_frame=int(inst["first_frame"]),
                last_frame=int(inst["last_frame"]),
                size_lwh=np.asarray(inst["size_lwh"], dtype=np.float64),
                mean_confidence=float(inst["mean_confidence"]),
                original_instance_id=int(inst.get("original_instance_id", iid_str)),
            ))
        return out

    def boxes_at(self, frame_id: int, kind: str | None = None) -> list[Box]:
        """Returns object boxes for a scene frame.

        Per-frame annotations are joined with track metadata by instance ID.

        Args:
            frame_id: Scene-frame identifier.
            kind: Optional track kind, such as "static" or "dynamic".

        Returns:
            Boxes visible in the requested frame, filtered by kind if provided.
        """
        frames_data = self._frames_data()
        tracks_data = self._tracks_data()
        frame = frames_data["frames"][frame_id]
        instances = tracks_data["instances"]
        out = []
        for ann in frame["annotations"]:
            iid = int(ann["instance_id"])
            inst = instances.get(str(iid))
            if inst is None:
                # Skip annotations without matching track metadata.
                continue
            if kind is not None and inst["kind"] != kind:
                continue
            out.append(Box(
                instance_id=iid,
                category=inst["category"],
                kind=inst["kind"],
                translation_ecef=np.asarray(ann["translation_ecef"], dtype=np.float64),
                translation_enu=np.asarray(ann["translation_enu"], dtype=np.float64),
                rotation_wxyz=np.asarray(ann["rotation_wxyz"], dtype=np.float64),
                yaw_enu=float(ann["yaw_enu"]),
                size_lwh=np.asarray(ann["size_lwh"], dtype=np.float64),
                confidence=float(ann["confidence"]),
            ))
        return out

    def _tracks_data(self) -> dict:
        """Raw tracks.json dict, lazily loaded."""
        if self._tracks_data_cache is None:
            with open(self._core("tracks.json")) as f:
                self._tracks_data_cache = json.load(f)
        return self._tracks_data_cache

    # ----- ego trajectory (planner-shaped, 10 Hz, ENU) --------------------

    def ego_trajectory(self) -> list[EgoState]:
        if self._ego_traj_cache is None:
            with open(self._core("ego_trajectory.json")) as f:
                data = json.load(f)
            out = []
            for fi in data["frames"]:
                gps = fi["position_gps"]
                out.append(EgoState(
                    timestamp_s=float(fi["timestamp_s"]),
                    position_enu=np.asarray(fi["position_enu"], dtype=np.float64),
                    position_gps=(float(gps["lat"]), float(gps["lon"]), float(gps["alt"])),
                    heading_rad=float(fi["heading_rad"]),
                    velocity_enu=np.asarray(fi["velocity_enu"], dtype=np.float64),
                    acceleration_enu=np.asarray(fi["acceleration_enu"], dtype=np.float64),
                ))
            self._ego_traj_cache = out
        return self._ego_traj_cache

    def _ego_interp_arrays(self) -> dict:
        """Stacked ego-trajectory arrays for interpolation, lazily built.
        Heading is unwrapped so linear interpolation is safe across ±π."""
        if self._ego_interp_cache is None:
            ego = self.ego_trajectory()
            self._ego_interp_cache = {
                "t": np.array([e.timestamp_s for e in ego]),
                "pos": np.array([e.position_enu for e in ego]),
                "head": np.unwrap(np.array([e.heading_rad for e in ego])),
                "vel": np.array([e.velocity_enu for e in ego]),
                "acc": np.array([e.acceleration_enu for e in ego]),
            }
        return self._ego_interp_cache

    def ego_state_at(self, t: float) -> EgoState:
        """Interpolates the ego state at a scene timestamp.

        Position, velocity, acceleration, and unwrapped heading are interpolated
        linearly. GPS coordinates come from the nearest trajectory sample.
        Timestamps outside the trajectory span use the corresponding endpoint.

        Args:
            t: Scene time in seconds.

        Returns:
            An ego state with heading wrapped to [-pi, pi).
        """
        a = self._ego_interp_arrays()
        nearest = int(np.argmin(np.abs(a["t"] - t)))
        head = float(np.interp(t, a["t"], a["head"]))
        head = (head + np.pi) % (2 * np.pi) - np.pi
        return EgoState(
            timestamp_s=float(t),
            position_enu=np.array([np.interp(t, a["t"], a["pos"][:, k])
                                   for k in range(a["pos"].shape[1])]),
            position_gps=self.ego_trajectory()[nearest].position_gps,
            heading_rad=head,
            velocity_enu=np.array([np.interp(t, a["t"], a["vel"][:, k])
                                   for k in range(a["vel"].shape[1])]),
            acceleration_enu=np.array([np.interp(t, a["t"], a["acc"][:, k])
                                       for k in range(a["acc"].shape[1])]),
        )

    def future_xy(self, frame_id: int, horizon_s: float = 4.0,
                  dt: float = 0.1, frame: str = "enu"
                  ) -> tuple[np.ndarray, np.ndarray]:
        """Returns sampled future ego positions.

        Samples outside the trajectory span are omitted.

        Args:
            frame_id: Zero-based scene-frame index used as the time origin.
            horizon_s: Sampling duration in seconds.
            dt: Sampling interval in seconds; must be positive.
            frame: "enu" for east/north coordinates, or "ego" for coordinates
                relative to the ego pose at the reference frame.

        Returns:
            A tuple containing an (N, 2) array of positions and an
            (N,) array of timestamps relative to the reference frame, in seconds.

        Raises:
            ValueError: The requested coordinate frame is unsupported.
        """
        a = self._ego_interp_arrays()
        t0 = self.frame(frame_id).timestamp_s
        ts = t0 + np.arange(dt, horizon_s + 1e-9, dt)
        ts = ts[ts <= a["t"][-1]]
        return self._xy_at(ts, t0, frame), ts - t0

    def past_xy(self, frame_id: int, history_s: float = 2.0,
                dt: float = 0.1, frame: str = "enu"
                ) -> tuple[np.ndarray, np.ndarray]:
        """Returns sampled past ego positions.

        Samples outside the trajectory span are omitted. Samples are ordered
        from oldest to newest and have negative relative timestamps.

        Args:
            frame_id: Zero-based scene-frame index used as the time origin.
            history_s: Sampling duration in seconds.
            dt: Sampling interval in seconds; must be positive.
            frame: "enu" for east/north coordinates, or "ego" for coordinates
                relative to the ego pose at the reference frame.

        Returns:
            A tuple containing an (N, 2) array of positions and an
            (N,) array of timestamps relative to the reference frame, in seconds.

        Raises:
            ValueError: The requested coordinate frame is unsupported.
        """
        a = self._ego_interp_arrays()
        t0 = self.frame(frame_id).timestamp_s
        ts = t0 - np.arange(dt, history_s + 1e-9, dt)[::-1]
        ts = ts[ts >= a["t"][0]]
        return self._xy_at(ts, t0, frame), ts - t0

    def future_poses(self, frame_id: int, horizon_s: float = 4.0,
                     dt: float = 0.1, frame: str = "enu"
                     ) -> tuple[np.ndarray, np.ndarray]:
        """Returns sampled future ego poses.

        Samples outside the trajectory span are omitted. Headings are
        interpolated after unwrapping and returned in [-pi, pi).

        Args:
            frame_id: Zero-based scene-frame index used as the time origin.
            horizon_s: Sampling duration in seconds.
            dt: Sampling interval in seconds; must be positive.
            frame: "enu" for east/north coordinates, or "ego" for coordinates
                relative to the ego pose at the reference frame.

        Returns:
            A tuple containing an (N, 3) array of (x, y, heading) poses and an
            (N,) array of timestamps relative to the reference frame, in seconds.

        Raises:
            ValueError: The requested coordinate frame is unsupported.
        """
        a = self._ego_interp_arrays()
        t0 = self.frame(frame_id).timestamp_s
        ts = t0 + np.arange(dt, horizon_s + 1e-9, dt)
        ts = ts[ts <= a["t"][-1]]
        xy = self._xy_at(ts, t0, frame)
        head = np.interp(ts, a["t"], a["head"])
        if frame == "ego":
            head = head - float(np.interp(t0, a["t"], a["head"]))
        head = (head + np.pi) % (2 * np.pi) - np.pi
        return np.concatenate([xy, head[:, None]], 1), ts - t0

    def _xy_at(self, ts: np.ndarray, t0: float, frame: str) -> np.ndarray:
        """Interpolated ego east/north at times `ts`, in 'enu' or the
        'ego' frame anchored at time `t0`."""
        a = self._ego_interp_arrays()
        xy = np.stack([np.interp(ts, a["t"], a["pos"][:, 0]),
                       np.interp(ts, a["t"], a["pos"][:, 1])], -1)
        if frame == "ego":
            e0 = self.ego_state_at(t0)
            xy = C.enu_xy_to_ego_xy(e0.position_enu[:2], e0.heading_rad, xy)
        elif frame != "enu":
            raise ValueError(f"frame must be 'enu' or 'ego', got {frame!r}")
        return xy

    # ----- map: lanes + buildings -----------------------------------------

    def lanes(self) -> list[np.ndarray]:
        if self._lanes_cache is None:
            with open(self._core("lanes.json")) as f:
                data = json.load(f)
            self._lanes_cache = [
                np.asarray(lane["centerline_enu"], dtype=np.float64)
                for lane in data["lanes"]
            ]
        return self._lanes_cache

    def buildings(self) -> list[Building]:
        if self._buildings_cache is None:
            with open(self._core("buildings.json")) as f:
                data = json.load(f)
            self._buildings_cache = [
                Building(
                    footprint_enu=np.asarray(b["footprint_enu"], dtype=np.float64),
                    height_m=float(b["height_m"]),
                )
                for b in data["buildings"]
            ]
        return self._buildings_cache

    # ----- images ----------------------------------------------------------

    def image(self, frame_id: int) -> np.ndarray:
        """Reads an extracted frame as a BGR image.

        Searches images/<snippet>/ before the temporary extraction cache.
        Use scripts/extract_images.py to populate either location.

        Args:
            frame_id: Zero-based scene-frame index.

        Returns:
            An image array with shape (height, width, 3) and dtype uint8.

        Raises:
            FileNotFoundError: The frame has not been extracted.
            OSError: The image file cannot be decoded.
        """
        import cv2  # lazy import
        from scripts.extract_images import default_frame_dir, in_tree_frame_dir  # lazy
        fr = self.frame(frame_id)
        for cand in (
            in_tree_frame_dir(self._root, self.snippet_name) / fr.image_name,
            default_frame_dir(self.snippet_name) / fr.image_name,
        ):
            if cand.exists():
                img = cv2.imread(str(cand))
                if img is None:
                    raise IOError(f"cv2 failed to decode {cand}")
                return img
        raise FileNotFoundError(
            f"Frame {fr.image_name} for {self.snippet_name} not extracted. "
            f"Run one of:\n"
            f"  python {self._root}/scripts/extract_images.py --snippet {self.snippet_name}\n"
            f"  python {self._root}/scripts/extract_images.py --all   "
            f"# bulk-extract every snippet to {self._root}/images/"
        )

    # ----- depth -----------------------------------------------------------

    def _open_depth(self):
        if self._depth_h5 is None:
            import h5py  # lazy
            import hdf5plugin  # noqa: F401  registers bitshuffle+zstd filter
            path = self._root / "depth" / self.snippet_name / "depth.h5"
            if not path.exists():
                raise FileNotFoundError(
                    f"depth.h5 missing at {path}. Mount the `depth/` package."
                )
            self._depth_h5 = h5py.File(path, "r")
        return self._depth_h5

    def depth(self, frame_id: int) -> np.ndarray:
        """Reads metric depth for a scene frame.

        Args:
            frame_id: Zero-based index into the depth sequence.

        Returns:
            A float32 array of shape (height, width), with depths in meters.

        Raises:
            FileNotFoundError: The snippet's depth package is missing.
        """
        return np.asarray(self._open_depth()["depths"][frame_id])

    def depth_uncertainty(self, frame_id: int) -> np.ndarray:
        return np.asarray(self._open_depth()["uncertainty"][frame_id])

    def depth_continuity_mask(self, frame_id: int) -> np.ndarray:
        return np.asarray(self._open_depth()["continuity"][frame_id])

    # ----- SfM (COLMAP binary format) --------------------------------------

    def _sfm(self, fname: str) -> Path:
        path = self._root / "sfm" / self.snippet_name / fname
        if not path.exists():
            raise FileNotFoundError(
                f"{fname} missing at {path}. Mount the `sfm/` package."
            )
        return path

    def sfm_cameras(self) -> dict[int, SfmCamera]:
        """COLMAP camera models from sfm/<snippet>/cameras.bin, by camera_id."""
        buf = self._sfm("cameras.bin").read_bytes()
        (n,) = struct.unpack_from("<Q", buf, 0)
        off = 8
        out: dict[int, SfmCamera] = {}
        for _ in range(n):
            cam_id, model_id, w, h = struct.unpack_from("<iiQQ", buf, off)
            off += 24
            npar = _COLMAP_MODELS[model_id][1]
            params = np.array(struct.unpack_from(f"<{npar}d", buf, off))
            off += 8 * npar
            out[cam_id] = SfmCamera(cam_id, _COLMAP_MODELS[model_id][0],
                                    int(w), int(h), params)
        return out

    def sfm_images(self) -> list[SfmImage]:
        """Registered views from sfm/<snippet>/images.bin, sorted by name.

        Poses are COLMAP world->camera (qvec_wxyz, tvec); the SfM world frame
        is ECEF (`SfmImage.camera_center` matches `frame(i).pose_ecef[:3, 3]`
        for the same seq_*.jpg). Per-image 2D keypoints are skipped.
        """
        buf = self._sfm("images.bin").read_bytes()
        (n,) = struct.unpack_from("<Q", buf, 0)
        off = 8
        out: list[SfmImage] = []
        for _ in range(n):
            image_id = struct.unpack_from("<i", buf, off)[0]
            qt = struct.unpack_from("<7d", buf, off + 4)
            cam_id = struct.unpack_from("<i", buf, off + 60)[0]
            off += 64
            end = buf.index(b"\x00", off)
            name = buf[off:end].decode("utf-8")
            off = end + 1
            (n2d,) = struct.unpack_from("<Q", buf, off)
            off += 8 + 24 * n2d          # skip points2D: (x, y, point3D_id)
            out.append(SfmImage(image_id, name, np.array(qt[:4]),
                                np.array(qt[4:]), cam_id))
        out.sort(key=lambda im: im.name)
        return out

    def sfm_points3D(self) -> dict[str, np.ndarray]:
        """Sparse SfM cloud from sfm/<snippet>/points3D.bin (ECEF).

        Returns arrays keyed "id" (N,), "xyz" (N, 3), "rgb" (N, 3) uint8,
        "error" (N,) reprojection error px, "track_length" (N,). Per-point
        observation tracks are skipped.
        """
        buf = self._sfm("points3D.bin").read_bytes()
        (n,) = struct.unpack_from("<Q", buf, 0)
        off = 8
        ids = np.empty(n, np.int64)
        xyz = np.empty((n, 3), np.float64)
        rgb = np.empty((n, 3), np.uint8)
        err = np.empty(n, np.float64)
        tlen = np.empty(n, np.int64)
        for i in range(n):
            pid, x, y, z, r, g, b, e, tl = struct.unpack_from("<q3d3BdQ", buf, off)
            off += 51 + 8 * tl           # skip track: (image_id, point2D_idx)
            ids[i], xyz[i], rgb[i], err[i], tlen[i] = pid, (x, y, z), (r, g, b), e, tl
        return {"id": ids, "xyz": xyz, "rgb": rgb, "error": err,
                "track_length": tlen}

    # ----- OSM road graph ---------------------------------------------------

    def osm(self):
        """OSMnx road graph around the snippet (networkx.MultiDiGraph, WGS84).

        Nodes are OSM intersections (attrs: y=lat, x=lon, highway,
        street_count); edges carry osmid / highway / lanes / maxspeed / name /
        oneway / length plus a shapely `geometry` in EPSG:4326. Unpickling
        needs `networkx` + `shapely` (pip install roadwork4d[osm]).
        """
        path = self._root / "osm" / f"{self.snippet_name}.pkl"
        if not path.exists():
            raise FileNotFoundError(
                f"osm pickle missing at {path}. Mount the `osm/` package."
            )
        import pickle  # lazy; the pickle pulls in networkx + shapely
        with open(path, "rb") as f:
            return pickle.load(f)

    # ----- 2D tracking (COCO video_coco) ----------------------------------

    def tracking_2d(self) -> dict:
        if self._tracking_2d_cache is None:
            path = self._root / "tracking_2d" / f"{self.snippet_name}.json"
            if not path.exists():
                raise FileNotFoundError(
                    f"tracking_2d missing at {path}. Mount the `tracking_2d/` package."
                )
            with open(path) as f:
                self._tracking_2d_cache = json.load(f)
        return self._tracking_2d_cache

    # ----- helpers --------------------------------------------------------

    def _core(self, fname: str) -> Path:
        path = self._root / "core" / self.snippet_name / fname
        if not path.exists():
            raise FileNotFoundError(
                f"{fname} missing at {path}. Repackage the `core/` package "
                f"for this snippet."
            )
        return path

    def __repr__(self) -> str:
        return (f"Snippet(name={self.snippet_name!r}, fps={self.fps}, "
                f"n_frames={self.n_frames}, image={self.image_size})")
