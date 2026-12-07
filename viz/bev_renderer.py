"""Scene models and parallel rendering utilities for bird's-eye views."""

from random import sample
from typing import List, Optional, Union, Tuple

from copy import deepcopy
import os
import uuid
import concurrent.futures
import multiprocessing as mp
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.collections as mcoll
from matplotlib.backends.backend_agg import FigureCanvasAgg as MatplotlibFigureCanvas
from scipy.spatial.transform import Rotation as R_, Slerp
from scipy.interpolate import interp1d
from tqdm import tqdm
import io
from PIL import Image
import textwrap

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import colorsys

def adjust_lightness(color, factor=1.0):
   """Adjust lightness of a color by a given factor (0=darker, >1=lighter)."""
   r, g, b = mcolors.to_rgb(color)
   h, l, s = colorsys.rgb_to_hls(r, g, b)
   l = max(0, min(1, l * factor))  # Clamp to [0,1]
   return colorsys.hls_to_rgb(h, l, s)

def generate_tab10_brightness_variants(brightness_factors=(1.0, 0.6)):
   """Generates lightness variants of the tab10 color palette.

   Args:
       brightness_factors: Multipliers applied to each color's HLS lightness.

   Returns:
       RGB tuples ordered by multiplier, then by palette index.
   """
   base_colors = plt.get_cmap('tab10').colors
   all_colors = []
   for factor in brightness_factors:
       for color in base_colors:
           all_colors.append(adjust_lightness(color, factor))
   return all_colors

class Pose:
    def __init__(self, transform: np.ndarray):
        assert transform.shape == (4, 4), "Pose must be a 4x4 matrix"
        self.transform = transform.astype(np.float32)

    @classmethod
    def from_translation_quaternion(cls, translation: np.ndarray, quaternion: np.ndarray) -> "Pose":
        assert translation.shape == (3,), "translation must be shape (3,)"
        assert quaternion.shape == (4,), "quaternion must be shape (4,) in [x, y, z, w] format"

        rot_matrix = R_.from_quat(quaternion).as_matrix()
        transform = np.eye(4, dtype=np.float32)
        transform[:3, :3] = rot_matrix
        transform[:3, 3] = translation
        return cls(transform)

    @classmethod
    def nan(cls) -> "Pose":
        """Create a Pose with all values as NaN."""
        return cls(np.full((4, 4), np.nan, dtype=np.float32))

    def isnan(self) -> bool:
        """Check if this Pose contains any NaNs in its transform."""
        return np.isnan(self.transform).any()

    def yaw(self):
        return Pose.yaw_from_transform(self.transform)

    def translation(self):
        return Pose.translation_from_transform(self.transform)

    def rotation(self):
        return Pose.rotation_from_transform(self.transform)

    def quaternion(self, fmt: Optional[str] = 'xyzw') -> np.ndarray:
        return Pose.quaternion_from_transform(self.transform, fmt=fmt)

    @staticmethod
    def yaw_from_transform(transform: np.ndarray) -> float:
        return np.arctan2(transform[1, 0], transform[0, 0])

    @staticmethod
    def translation_from_transform(transform: np.ndarray) -> np.ndarray:
        return transform[:3, 3]

    @staticmethod
    def rotation_from_transform(transform: np.ndarray) -> np.ndarray:
        return transform[:3, :3]

    @staticmethod
    def quaternion_from_transform(transform: np.ndarray, fmt: Optional[str] = 'xyzw') -> np.ndarray:
        m = transform
        w = np.sqrt(1 + m[0, 0] + m[1, 1] + m[2, 2]) / 2
        x = (m[2, 1] - m[1, 2]) / (4 * w)
        y = (m[0, 2] - m[2, 0]) / (4 * w)
        z = (m[1, 0] - m[0, 1]) / (4 * w)

        quat_xyzw = np.array([x, y, z, w], dtype=np.float32)

        if fmt == 'xyzw':
            return quat_xyzw
        elif fmt == 'wxyz':
            return np.array([w, x, y, z], dtype=np.float32)
        else:
            raise ValueError(f"Unsupported quaternion format: '{fmt}'. Use 'xyzw' or 'wxyz'.")

    def __repr__(self):
        return f"Pose(\n{self.transform}\n)"



class Trajectory:
    def __init__(
        self,
        poses: Optional[List[Pose]] = None,
        timestamps: Optional[Union[List[float], np.ndarray]] = None,
    ):
        if poses is not None and timestamps is None:
            raise ValueError("Timestamps must be provided if poses are given")
        if timestamps is not None and poses is None:
            raise ValueError("Poses must be provided if timestamps are given")
        if poses is not None and len(poses) != len(timestamps):
            raise ValueError("Length of poses and timestamps must match")

        self.poses: List[Pose] = poses if poses is not None else []
        self.timestamps: Optional[np.ndarray] = (
            np.array(timestamps, dtype=np.float32) if timestamps is not None else None
        )

    def __len__(self):
        return len(self.poses)

    def __getitem__(self, index) -> Pose:
        return self.poses[index]

    # ----- Constructors -----
    @classmethod
    def from_poses(cls, poses: List[Pose], timestamps: np.ndarray):
        return cls(poses=poses, timestamps=timestamps)

    @classmethod
    def from_transforms(cls, transforms: np.ndarray, timestamps: np.ndarray):
        poses = [Pose(transform) for transform in transforms]
        return cls.from_poses(poses, timestamps)


    # ----- Add methods -----
    def add(self, poses: List[Pose], timestamps: np.ndarray, remove_overlaps: bool = True):
        if len(poses) != len(timestamps):
            raise ValueError("Length of poses and timestamps must match")
        if not isinstance(timestamps, np.ndarray) or timestamps.ndim != 1:
            raise ValueError("Timestamps must be a 1D numpy array")
        if any(not isinstance(p, Pose) for p in poses):
            raise ValueError("All elements in poses must be of type Pose")

        if self.timestamps is None:
            self.poses = poses
            self.timestamps = timestamps
        else:
            if remove_overlaps:
                start = np.min(timestamps)
                end = np.max(timestamps)
                # Keep only entries outside the [start, end] range
                mask = (self.timestamps < start) | (self.timestamps > end)
                self.poses = [self.poses[i] for i in range(len(self.poses)) if mask[i]]
                self.timestamps = self.timestamps[mask]

            # Append new data
            self.poses.extend(poses)
            self.timestamps = np.append(self.timestamps, timestamps)

            # Sort by timestamp
            idx = np.argsort(self.timestamps)
            self.poses = [self.poses[i] for i in idx]
            self.timestamps = self.timestamps[idx]

    def add_transforms(self, transforms: np.ndarray, timestamps: np.ndarray, remove_overlaps: bool = True):
        if len(transforms) != len(timestamps):
            raise ValueError("Length of transforms and timestamps must match")
        if not isinstance(timestamps, np.ndarray) or timestamps.ndim != 1:
            raise ValueError("Timestamps must be a 1D numpy array")
        if transforms.ndim != 3 or transforms.shape[1:] != (4, 4):
            raise ValueError("Transforms must be a 3D numpy array of shape (N, 4, 4)")

        poses = [Pose(t) for t in transforms]
        self.add(poses, timestamps, remove_overlaps=remove_overlaps)



    def remove(self, timestamps: np.ndarray):
        if self.timestamps is None:
            raise ValueError("No timestamps to remove from")

        # Find indices to remove
        idx_to_remove = np.isin(self.timestamps, timestamps)
        if not np.any(idx_to_remove):
            raise ValueError("No matching timestamps found to remove")

        # Remove poses and timestamps
        self.poses = [p for i, p in enumerate(self.poses) if not idx_to_remove[i]]
        self.timestamps = self.timestamps[~idx_to_remove]

    def remove_range(self, start: float, end: float):
        if self.timestamps is None:
            raise ValueError("No timestamps to remove from")

        # Find indices to remove
        idx_to_remove = np.logical_and(self.timestamps >= start, self.timestamps <= end)
        if not np.any(idx_to_remove):
            raise ValueError("No matching timestamps found to remove")

        # Remove poses and timestamps
        self.poses = [p for i, p in enumerate(self.poses) if not idx_to_remove[i]]
        self.timestamps = self.timestamps[~idx_to_remove]


    # ----- Getters -----
    def translations(self) -> np.ndarray:
        return np.stack([p.translation() for p in self.poses], axis=0)

    def yaws(self) -> np.ndarray:
        return np.array([p.yaw() for p in self.poses], dtype=np.float32)

    def quaternions(self) -> np.ndarray:
        return np.stack([p.quaternion() for p in self.poses], axis=0)

    def rotations(self) -> np.ndarray:
        return np.stack([p.rotation() for p in self.poses], axis=0)

    def get(
        self,
        timestamps: np.ndarray = None,
        extrapolate_past: bool = False,
        extrapolate_future: bool = False,
    ) -> List[Pose]:
        
        if timestamps is None:
            return self.poses

        if len(timestamps) == 0:
            raise ValueError("Timestamps array is empty")

        if np.isin(timestamps, self.timestamps).all():
            idx = np.searchsorted(self.timestamps, timestamps)
            return [self.poses[i] for i in idx]

        transforms = self.get_transforms(
            timestamps,
            extrapolate_past=extrapolate_past,
            extrapolate_future=extrapolate_future
        )

        poses = []
        for i in range(len(transforms)):
            if np.isnan(transforms[i]).any():
                poses.append(Pose.nan())
            else:
                poses.append(Pose(transforms[i]))

        return poses


    def get_transforms(
        self,
        timestamps: np.ndarray = None,
        extrapolate_past: bool = False,
        extrapolate_future: bool = False,
    ) -> np.ndarray:
        
        if timestamps is None:
            return np.stack([p.transform for p in self.poses], axis=0)

        if len(timestamps) == 0:
            raise ValueError("Timestamps array is empty")

        if self.timestamps is None or len(self.poses) == 0:
            return np.full((len(timestamps), 4, 4), np.nan, dtype=np.float32)

        output = np.full((len(timestamps), 4, 4), np.nan, dtype=np.float32)

        if len(self.timestamps) == 1:
            mask = self.timestamps[0] == timestamps
            if np.any(mask):
                idx = np.nonzero(mask)[0][0]
                output[idx] = self.poses[0].transform

        t_orig = self.timestamps
        translations = self.translations()  # (N, 3)
        rotations = self.rotations()        # (N, 4) or (N, 3, 3)

        # Convert to quaternions if needed
        if rotations.shape[1:] == (3, 3):
            rot_quat = R_.from_matrix(rotations).as_quat()
        elif rotations.shape[1] == 4:
            rot_quat = rotations
        else:
            raise ValueError("Unsupported rotation format")

        # Filter out invalid (zero-norm) quaternions
        norms = np.linalg.norm(rot_quat, axis=1)
        valid_mask = norms > 1e-6
        if not np.any(valid_mask):
            raise ValueError("No valid rotations available for interpolation.")

        t_valid = t_orig[valid_mask]
        trans_valid = translations[valid_mask]
        quat_valid = rot_quat[valid_mask]

        if len(t_valid) == 1:
            # Only one valid pose — handle separately
            if extrapolate_past or extrapolate_future:
                T = np.eye(4, dtype=np.float32)
                T[:3, :3] = R_.from_quat(quat_valid[0]).as_matrix()
                T[:3, 3] = trans_valid[0]
                output[:] = T
            return output

        # Interpolation path (more than one pose)
        rot_objs = R_.from_quat(quat_valid)

        # Interpolate translations
        fill_value_trans = (
            trans_valid[0] if extrapolate_past else np.nan,
            trans_valid[-1] if extrapolate_future else np.nan,
        )
        interp_trans = interp1d(
            t_valid,
            trans_valid,
            axis=0,
            bounds_error=False,
            fill_value=fill_value_trans,
        )
        trans_interp = interp_trans(timestamps)

        # Interpolate rotations with extrapolation logic
        slerp = Slerp(t_valid, rot_objs)
        rot_interp = []
        for t in timestamps:
            if t < t_valid[0]:
                rot = rot_objs[0] if extrapolate_past else None
            elif t > t_valid[-1]:
                rot = rot_objs[-1] if extrapolate_future else None
            else:
                rot = slerp([t])[0]
            rot_interp.append(rot)

        # Assemble transformation matrices
        for i, (trans, rot) in enumerate(zip(trans_interp, rot_interp)):
            if np.any(np.isnan(trans)) or rot is None:
                continue
            T = np.eye(4, dtype=np.float32)
            T[:3, :3] = rot.as_matrix()
            T[:3, 3] = trans
            output[i] = T

        return output


    def __repr__(self):
        return f"Trajectory(num_poses={len(self.poses)}, timestamped={self.timestamps is not None})"


###############################################################################
# Asset Classes
###############################################################################

class AssetType:
    VEHICLE = "vehicle"
    PEDESTRIAN = "pedestrian" 
    BICYCLE = "bicycle"
    TRAFFIC_CONE = "traffic_cone"
    BARRIER = "barrier"
    CZONE_SIGN = "czone_sign"
    GENERIC_OBJECT = "generic_object"
    
    # Associated colors for each asset type
    COLORS = {
        VEHICLE: "#729BD9",      # Light blue/cornflower blue
        PEDESTRIAN: "#D07463",   # Salmon pink/coral
        BICYCLE: "#98D8C8",      # Mint green/seafoam
        TRAFFIC_CONE: "#FF4500", # Bright orange-red
        BARRIER: "#BB8FCE",      # Light purple/lavender
        CZONE_SIGN: "#FFD300",   # Bright yellow
        GENERIC_OBJECT: "#964B00" # Brown
    }

class Asset:
    def __init__(self, asset_id: str, asset_size: Tuple[float, float, float], traj: Trajectory, asset_type: AssetType = None,
                 proposals: Optional[List[Trajectory]] = None,
                 proposal_scores: Optional[np.ndarray] = None,
                 proposal_validities: Optional[np.ndarray] = None):
        self.id = asset_id if asset_id is not None else str(uuid.uuid4())
        self.size = asset_size
        self.traj = traj
        self.type = asset_type
        self.proposals = proposals
        self.proposal_scores = proposal_scores
        self.proposal_validities = proposal_validities
        
class Lane:
    def __init__(self, lane_id: str, left: np.ndarray, right: np.ndarray):
        self.id = lane_id if lane_id is not None else str(uuid.uuid4())
        self.left = left  # (N, 3) array of points in world coordinates
        self.right = right  # (N, 3) array of points in world coordinates

class Vecmap:
    def __init__(self, lanes: Optional[List[Lane]] = None, crosswalks_polygons: Optional[List[np.ndarray]] = None, intersection_polygons: Optional[List[np.ndarray]] = None):
        self.lanes = lanes if lanes is not None else []
        self.crosswalks = crosswalks_polygons if crosswalks_polygons is not None else []
        self.intersection = intersection_polygons if intersection_polygons is not None else []

class Scene:
    def __init__(self, ego: Optional[Asset] = None, objects: Optional[List[Asset]] = None, vecmap: Optional[Vecmap] = None):
        self.vecmap = vecmap
        self.objects = {} if objects is None else {obj.id:obj for obj in objects}
        self.ego = ego
        # Optional overlays
        self.uncertainty_overlays = []
        self.overlay_uncertainty = None


################################################################################
# Renderer Classes
################################################################################

class BEVRenderer():
    def __init__(self):
        pass
    
    @staticmethod
    def get_map_corners(vecmap: Vecmap) -> np.ndarray:
        all_map_pts = []
                
        for lane in vecmap.lanes:
            all_map_pts.append(lane.left)
            all_map_pts.append(lane.right)

        for crosswalk in vecmap.crosswalks:
            all_map_pts.append(crosswalk)

        for intersection in vecmap.intersection:
            all_map_pts.append(intersection)

        all_map_pts = np.vstack(all_map_pts)

        map_corners = np.array([
            [all_map_pts[:, 0].min(), all_map_pts[:, 1].min(), 0],
            [all_map_pts[:, 0].max(), all_map_pts[:, 1].min(), 0],
            [all_map_pts[:, 0].max(), all_map_pts[:, 1].max(), 0],
            [all_map_pts[:, 0].min(), all_map_pts[:, 1].max(), 0]
        ], dtype=np.float32)
        return map_corners
    
    @staticmethod
    def _resample_polyline(source_pts: np.ndarray, target_pts: np.ndarray) -> np.ndarray:
        """Resamples source_pts to have the same number of points as target_pts,
        based on normalized arc length.
        """
        # Compute arc lengths for both boundaries
        s_source = np.cumsum(np.linalg.norm(np.diff(source_pts, axis=0), axis=1))
        s_source = np.insert(s_source, 0, 0)
        
        s_target = np.cumsum(np.linalg.norm(np.diff(target_pts, axis=0), axis=1))
        s_target = np.insert(s_target, 0, 0)
        
        # Normalize arc lengths to handle boundaries of different lengths
        s_source_norm = s_source / s_source[-1]
        s_target_norm = s_target / s_target[-1]
        
        # Interpolate the sparser boundary to match the denser one
        interp_func = interp1d(s_source_norm, source_pts, axis=0, bounds_error=False, fill_value="extrapolate")
        interpolated_pts = interp_func(s_target_norm)
        
        return interpolated_pts

    def set_scene(self, scene: Scene):
        self.scene = scene
        self.map_corners = BEVRenderer.get_map_corners(scene.vecmap)


    @staticmethod
    def _create_bev_transform(
        map_corners: np.ndarray,
        target_center: Tuple[float, float] = (0.0, 0.0),
        target_heading: float = 0.0,
        x_range: Tuple[float, float] = None,
        y_range: Tuple[float, float] = None,
        resolution: float = 0.2,
    ):
        # 1. Rotation to align ego heading up (+Y)
        theta = -target_heading + np.pi / 2  # rotate heading to face Y+
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        R = np.array([
            [cos_t, -sin_t, 0, 0],
            [sin_t,  cos_t, 0, 0],
            [    0,      0, 1, 0],
            [    0,      0, 0, 1]
        ], dtype=np.float32)

        # 2. Translation to move ego center to origin
        T = np.eye(4, dtype=np.float32)
        T[:2, 3] = -np.array(target_center[:2])

        # 3. Compose transform: rotate after translating
        world2bev_transform = R @ T

        # 4. Compute projected corners
        pts_h = np.hstack([map_corners[:, :3], np.ones((4, 1))])
        bev_pts = (world2bev_transform @ pts_h.T).T
        x_pts, y_pts = bev_pts[:, 0], bev_pts[:, 1]

        if x_range is None:
            x_range = (x_pts.min(), x_pts.max())
        if y_range is None:
            y_range = (y_pts.min(), y_pts.max())

        W = int(np.ceil((x_range[1] - x_range[0]) / resolution))
        H = int(np.ceil((y_range[1] - y_range[0]) / resolution))

        return world2bev_transform, x_range, y_range, H, W

    @staticmethod
    def pts_world_to_bev(
        pts_world: np.ndarray,          # (N,3) points in world coordinates
        world2bev_transform: np.ndarray,# (4,4) full BEV map transform
        x_range:   Tuple[float,float],  # (min_x, max_x) in BEV coords
        y_range:   Tuple[float,float],  # (min_y, max_y) in BEV coords
        resolution: float,              # meters (or world units) per pixel
    ) -> np.ndarray:
        """Returns:
        pts_px : (N,2) int array of pixel positions in BEV coordinates.
        """
        offset = np.array([x_range[0], y_range[0]], dtype=float)
        pts_h = np.hstack([pts_world[:, :3], np.ones((pts_world.shape[0], 1))])
        bev_pts = (world2bev_transform @ pts_h.T).T
        pts_px = (bev_pts[:, :2] - offset) / resolution
        return pts_px    


    @staticmethod
    def obj_world_to_bev(
        T_world: np.ndarray,            # (N,4,4) poses of the object in world
        size:      np.ndarray,          # (l,w,h) in world units
        world2bev_transform: np.ndarray,# (4,4) full BEV map transform
        x_range:   Tuple[float,float],  # (min_x, max_x) in BEV coords
        y_range:   Tuple[float,float],  # (min_y, max_y) in BEV coords
        resolution: float,              # meters (or world units) per pixel
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Returns:
        traj_px    : (N,2) int array of object-center pixels for each frame
        corners_px : (4,2) int array of the 4 footprint corners for the first frame,
                    ordered [front-left, front-right, back-right, back-left].
        """
        N = T_world.shape[0]

        traj_px = BEVRenderer.pts_world_to_bev(
            T_world[:, :3, 3],  # (N,3) positions in world coordinates
            world2bev_transform,
            x_range,
            y_range,
            resolution
        )

        l, w = size[0], size[1]
        local_corners = np.array([
            [ l/2,  w/2, 0],
            [ l/2, -w/2, 0],
            [-l/2, -w/2, 0],
            [-l/2,  w/2, 0]
        ], dtype=np.float32)  # (4,3)

        corners_world = (T_world[:, :3, :3] @ local_corners.T[None, :, :]) + T_world[:, :3, 3:4]
        corners_world = corners_world.transpose(0, 2, 1)  # (N,4,3)

        corners_px = BEVRenderer.pts_world_to_bev(
            corners_world.reshape(-1, 3),  # (N*4,3) points in world coordinates
            world2bev_transform,
            x_range,
            y_range,
            resolution
        ).reshape(N, 4, 2)

        return traj_px, corners_px[0]  # Only return the first box (current frame)



    @staticmethod
    def draw_traj(ax, traj: np.ndarray, cmap: str, linewidth: float, alpha: float, zorder: int):
        ax.add_collection(mcoll.LineCollection(np.stack([traj[:-1, :2], traj[1:, :2]], axis=1), array=np.linspace(0, 1, len(traj)), cmap=cmap, linewidths=linewidth, alpha=alpha, norm=plt.Normalize(0.0, 1.0), clip_on=True, zorder=zorder))

    @staticmethod    
    def draw_box(ax, corners: np.ndarray, linewidth: float, color: Tuple[int], zorder: int):
        ax.add_patch(patches.Polygon(corners, closed=True, linewidth=linewidth, edgecolor='black', facecolor=color, zorder=zorder))

    @staticmethod
    def draw_txt(ax, text: str, x: float, y: float, fontsize: int, color: str, weight: str, zorder: int):
        ax.text(x, y, text, ha='center', va='center', fontsize=fontsize, color=color, weight=weight, zorder=zorder)

    
    @staticmethod
    def draw_obj(
        ax,
        font_size_pt,
        font_color,
        font_weight,
        font_zorder,
        box_linewidth,
        box_color,
        box_zorder,
        traj_cmap,
        traj_linewidth,
        traj_alpha,
        traj_zorder,
        traj=None,
        box=None,
        txt=None,
        txt_offset=[0,0]
    ):
        if traj is not None: 
            BEVRenderer.draw_traj(ax, traj, cmap=traj_cmap, linewidth=traj_linewidth, alpha=traj_alpha, zorder=traj_zorder)
        if box is not None: 
            BEVRenderer.draw_box(ax, box, linewidth=box_linewidth, color=box_color, zorder=box_zorder)
            if txt is not None:
                x,y = np.mean(box, axis=0)+np.array(txt_offset)
                BEVRenderer.draw_txt(ax, txt, x, y, fontsize=font_size_pt, color=font_color, weight=font_weight, zorder=font_zorder)

    @staticmethod
    def draw_ego_proposals(
        ax,
        proposals: List[Trajectory],
        scores: np.ndarray,
        valids: np.ndarray,
        world2bev_transform: np.ndarray,
        x_range: Tuple[float, float],
        y_range: Tuple[float, float],
        resolution: float,
        proposal_traj_zorder: int = 3,
        invalid_alpha: float = 0.3,
        proposal_linewidth: float = 0.75,
        min_proposal_alpha: float = 0.3,
        max_proposal_alpha: float = 1.0,
        hide_invalid_proposals: bool = False,
    ):
        if proposals is None or len(proposals) == 0:
            return

        drawable_proposals = []
        drawable_indices = []
        for i, prop in enumerate(proposals):
            if len(prop.poses) >= 2:
                drawable_proposals.append(prop)
                drawable_indices.append(i)
        
        if not drawable_proposals:
            return
            
        drawable_scores = scores[drawable_indices]
        drawable_valids = valids[drawable_indices]

        all_lines_px = []
        lengths = []
        for prop in drawable_proposals:
            traj_world = prop.translations()
            if len(traj_world) >= 2:
                lengths.append(np.sum(np.linalg.norm(np.diff(traj_world[:,:2], axis=0), axis=1)))
            else:
                lengths.append(0)

            traj_px = BEVRenderer.pts_world_to_bev(
                traj_world, world2bev_transform, x_range, y_range, resolution
            )
            all_lines_px.append(traj_px)

        lengths = np.array(lengths)
        valid_mask = (drawable_valids == 1)
        
        if np.any(valid_mask):
            # Normalize scores for color mapping
            valid_scores = drawable_scores[valid_mask]
            min_score, max_score = np.min(valid_scores), np.max(valid_scores)
            norm_scores = np.zeros_like(drawable_scores, dtype=float)
            if max_score - min_score > 1e-6:
                norm_scores[valid_mask] = (valid_scores - min_score) / (max_score - min_score)
            else:
                norm_scores[valid_mask] = 1.0

            # Normalize lengths for linewidth mapping
            valid_lengths = lengths[valid_mask]
            min_len, max_len = np.min(valid_lengths), np.max(valid_lengths)
            norm_lengths = np.zeros_like(lengths, dtype=float)
            if max_len - min_len > 1e-6:
                norm_lengths[valid_mask] = (valid_lengths - min_len) / (max_len - min_len)
            else:
                norm_lengths[valid_mask] = 1.0

            prob_cmap = plt.get_cmap('autumn')

        # Draw invalid proposals first, at the bottom
        if not hide_invalid_proposals:
            invalid_indices = np.where(drawable_valids == 0)[0]
            for i in invalid_indices:
                line_px = all_lines_px[i]
                lc = mcoll.LineCollection(
                    [line_px], 
                    colors=[(0, 0, 0, invalid_alpha)], 
                    linewidths=[proposal_linewidth], 
                    zorder=proposal_traj_zorder
                )
                ax.add_collection(lc)

        # Draw valid proposals on top
        valid_drawable_indices = np.where(valid_mask)[0]
        
        # Sort by score to draw high-probability trajectories on top
        sorted_indices = valid_drawable_indices[np.argsort(drawable_scores[valid_mask])]

        for i in sorted_indices:
            zorder = proposal_traj_zorder + 1 + norm_scores[i] # Higher score = higher z-order

            line_px = all_lines_px[i]
            
            if drawable_valids[i]:
                # Probability -> Color (autumn cmap)
                r, g, b, _ = prob_cmap(norm_scores[i])
                
                # Length -> Alpha
                alpha = min_proposal_alpha + (max_proposal_alpha - min_proposal_alpha) * (1.0 - norm_lengths[i])
                color = (r, g, b, alpha)
            
                lc = mcoll.LineCollection([line_px], colors=[color], linewidths=[proposal_linewidth], zorder=zorder)
                ax.add_collection(lc)

    @staticmethod
    def render(
        scene: Scene,
        map_corners: np.ndarray,
        save_path: Optional[str] = None,
        show_ids: bool = True,
        show_boxes: bool = True,
        show_traj: bool = True,
        timestamps: np.ndarray = np.array([0]),
        follow_ego: bool = True,
        figsize: Tuple[float, float] = (4, 4),
        dpi: int = 384,
        target_center: Tuple[float, float] = (0.0, 0.0),
        target_heading: float = 0.0,
        x_range: Tuple[float, float] = (-50, 50),
        y_range: Tuple[float, float] = (-25, 75),
        resolution: float = 0.1,
        font_size_meters = 2.0,
        font_color = 'black',
        font_weight = 'bold',
        font_zorder = 9,
        box_linewidth = 0.25,
        box_color_obj = '#729BD9',
        box_color_ego = '#D07463',
        box_zorder = 8,
        traj_cmap_obj = 'viridis',
        traj_cmap_ego = 'inferno',
        traj_linewidth: float = 1.0,
        traj_alpha: float = 1.0,
        traj_zorder: int = 7,
        proposal_traj_zorder: int = 4,
        proposal_linewidth: float = 0.75,
        min_proposal_alpha: float = 0.3,
        max_proposal_alpha: float = 1.0,
        lane_fill_color = '#D3D3D3',
        lane_edge_color = '#757575',
        lane_center_color = '#757575',
        crosswalk_color = '#C4B9C2',
        intersection_color = '#5a7a7a',
        lane_edge_width: float = 0.0,
        lane_center_width: float = 0.25,
        crosswalk_edge_width: float = 0.0,
        intersection_edge_width: float = 0.0,
        crosswalk_alpha: float = 0.75,
        intersection_alpha: float = 0.5,
        show_primary_traj: Optional[bool] = None,
        hide_invalid_proposals: bool = False,
        top_text: Optional[str] = None,
        top_text_size: float = 1.0,
        top_text_color: str = 'red',
        top_text_wrap_chars: Optional[int] = 80,
        proposals=None,
        proposal_scores=None,
        proposal_validities=None,
        overlay_uncertainty: Optional[dict] = None
    ) -> Tuple[plt.Figure, plt.Axes, np.ndarray, tuple, tuple, int, int]:

        if scene.ego is not None:
            ego_T = scene.ego.traj.get_transforms(timestamps)
            if follow_ego:
                target_center = ego_T[0, :2, 3]
                target_heading = np.arctan2(ego_T[0, 1, 0], ego_T[0, 0, 0])

        world2bev_transform, x_range, y_range, H, W = BEVRenderer._create_bev_transform(
            map_corners=map_corners,
            target_center=target_center,
            target_heading=target_heading,
            x_range=x_range,
            y_range=y_range,
            resolution=resolution
        )

        figsize = (W / dpi, H / dpi)
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        fig.canvas.header_visible = False
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_xlim(0, W)
        ax.set_ylim(0, H)
        fig.canvas.manager.set_window_title('')

        if top_text is not None:
            # Build list of lines, removing any empty lines
            lines = [ln for ln in top_text.split('\n') if ln.strip() != '']

            # Simple character-based wrapping controlled by top_text_wrap_chars
            if top_text_wrap_chars is not None and top_text_wrap_chars > 0:
                wrapped = []
                for ln in lines:
                    if len(ln) <= top_text_wrap_chars:
                        wrapped.append(ln)
                    else:
                        wrapped.extend(
                            textwrap.wrap(
                                ln,
                                width=top_text_wrap_chars,
                                break_long_words=True,
                                break_on_hyphens=False,
                            )
                        )
                # Remove any empties introduced by wrapping (defensive)
                lines = [ln for ln in wrapped if ln.strip() != '']

            # If nothing remains after filtering, skip drawing
            if len(lines) > 0:
                y_offset = 0.95
                line_height = 0.03
                padding = 0.01
                total_height = len(lines) * line_height + 2 * padding
                rect_y = y_offset - len(lines) * line_height - padding
                rect_y = max(0.0, rect_y)
                ax.add_patch(
                    patches.Rectangle(
                        (0.0, rect_y),
                        1.0,
                        total_height,
                        transform=ax.transAxes,
                        facecolor='black',
                        edgecolor='none',
                        alpha=0.75,
                        zorder=9
                    )
                )
                for i, line in enumerate(lines):
                    ax.text(
                        0.5,
                        y_offset - i * line_height,
                        line,
                        transform=ax.transAxes,
                        ha='center',
                        va='top',
                        fontsize=top_text_size,
                        color=top_text_color,
                        zorder=10
                    )

        for lane in scene.vecmap.lanes:
            left_pts = BEVRenderer.pts_world_to_bev(lane.left, world2bev_transform, x_range, y_range, resolution)
            right_pts = BEVRenderer.pts_world_to_bev(lane.right, world2bev_transform, x_range, y_range, resolution)
            
            all_pts = np.vstack((left_pts, right_pts))
            x_min, x_max = np.min(all_pts[:, 0]), np.max(all_pts[:, 0])
            y_min, y_max = np.min(all_pts[:, 1]), np.max(all_pts[:, 1])
            if x_max < 0 or x_min > W or y_max < 0 or y_min > H:
                continue
            
            if left_pts.shape[0] < 2 or right_pts.shape[0] < 2:
                continue

            # Ensure consistent direction of lane boundaries
            dist_start_start = np.linalg.norm(left_pts[0] - right_pts[0])
            dist_start_end = np.linalg.norm(left_pts[0] - right_pts[-1])
            if dist_start_end < dist_start_start:
                right_pts = np.ascontiguousarray(right_pts[::-1])

            # Interpolate boundaries to have the same number of points
            if left_pts.shape[0] != right_pts.shape[0]:
                # Avoid division by zero for single-point lines by checking arc length
                left_arc_len = np.sum(np.linalg.norm(np.diff(left_pts, axis=0), axis=1))
                right_arc_len = np.sum(np.linalg.norm(np.diff(right_pts, axis=0), axis=1))
                if left_arc_len == 0 or right_arc_len == 0:
                    continue
                
                # Determine which boundary has more points
                if left_pts.shape[0] > right_pts.shape[0]:
                    right_pts = BEVRenderer._resample_polyline(right_pts, left_pts)
                else:
                    left_pts = BEVRenderer._resample_polyline(left_pts, right_pts)

            center_pts = (left_pts + right_pts) / 2

            # Fill the lane polygon (between left and right boundaries)
            ax.fill(np.concatenate([left_pts, right_pts[::-1]], axis=0)[:,0], 
                    np.concatenate([left_pts, right_pts[::-1]], axis=0)[:,1], 
                    color=lane_fill_color, zorder=0)

            # Draw the left and right lane boundary lines
            ax.plot(left_pts[:, 0], left_pts[:, 1], color=lane_edge_color, linewidth=lane_edge_width, zorder=1)
            ax.plot(right_pts[:, 0], right_pts[:, 1], color=lane_edge_color, linewidth=lane_edge_width, zorder=1)

            # Draw the dotted center line of the lane
            ax.plot(center_pts[:, 0], center_pts[:, 1], '--', color=lane_center_color, linewidth=lane_center_width, zorder=1)

        # Draw crosswalk polygons
        for crosswalk in scene.vecmap.crosswalks:
            pts = BEVRenderer.pts_world_to_bev(crosswalk, world2bev_transform, x_range, y_range, resolution)
            x_min, x_max = np.min(pts[:, 0]), np.max(pts[:, 0])
            y_min, y_max = np.min(pts[:, 1]), np.max(pts[:, 1])
            if x_max < 0 or x_min > W or y_max < 0 or y_min > H:
                continue
            ax.fill(pts[:, 0], pts[:, 1], color=crosswalk_color, zorder=3, alpha=crosswalk_alpha, linewidth=crosswalk_edge_width)

        # Draw intersection polygons
        for intersection in scene.vecmap.intersection:
            pts = BEVRenderer.pts_world_to_bev(intersection, world2bev_transform, x_range, y_range, resolution)
            x_min, x_max = np.min(pts[:, 0]), np.max(pts[:, 0])
            y_min, y_max = np.min(pts[:, 1]), np.max(pts[:, 1])
            if x_max < 0 or x_min > W or y_max < 0 or y_min > H:
                continue
            ax.fill(pts[:, 0], pts[:, 1], color=intersection_color, zorder=2, alpha=intersection_alpha, linewidth=intersection_edge_width)


        font_size_px = font_size_meters / resolution
        font_size_pt = font_size_px / ax.figure.dpi * 72

        for _, (k, v) in enumerate(scene.objects.items()):
            obj_T = v.traj.get_transforms(timestamps)
            mask = ~np.any(np.isnan(obj_T), axis=(1, 2))
            if not np.any(mask) or not mask[0]:
                continue

            traj_map, bbox_map = BEVRenderer.obj_world_to_bev(
                obj_T[mask],
                np.array(v.size),
                world2bev_transform,
                x_range,
                y_range,
                resolution
            )

            traj = traj_map[:, :2] if show_traj else None
            box = bbox_map if show_boxes else None

            if traj is not None and len(traj) > 0:
                W_px = (x_range[1] - x_range[0]) / resolution
                H_px = (y_range[1] - y_range[0]) / resolution
                in_x = (traj[:, 0] >= 0) & (traj[:, 0] < W_px)
                in_y = (traj[:, 1] >= 0) & (traj[:, 1] < H_px)
                if not np.any(in_x & in_y):
                    continue

            # Additional box center filter
            if box is not None:
                box_center = np.mean(box, axis=0)
                W_px = (x_range[1] - x_range[0]) / resolution
                H_px = (y_range[1] - y_range[0]) / resolution

                x_min, x_max = np.min(box[:, 0]), np.max(box[:, 0])
                y_min, y_max = np.min(box[:, 1]), np.max(box[:, 1])

                if x_max < 0 or x_min > W_px or y_max < 0 or y_min > H_px:
                    continue

            box_max_halflen = np.max(np.linalg.norm(box - np.mean(box, axis=0)[None], axis=1))
            txt_offset = [0, 0] if box_max_halflen * 2 > font_size_px else [box_max_halflen * 1.2, box_max_halflen * 1.2]

            traj_cmap = traj_cmap_obj
            if v.type is not None:
                box_color = AssetType.COLORS[v.type]
            else:
                box_color = box_color_obj

            txt = str(k) if show_ids else None

            BEVRenderer.draw_obj(
                ax, font_size_pt, font_color, font_weight, font_zorder,
                box_linewidth, box_color, box_zorder,
                traj_cmap, traj_linewidth, traj_alpha, traj_zorder,
                traj=traj, box=box, txt=txt, txt_offset=txt_offset
            )

            # Overlay uncertainty as a small circle at box center
            if overlay_uncertainty is not None and k in overlay_uncertainty and box is not None:
                s = float(overlay_uncertainty[k])
                s = 0.0 if s < 0.0 else (1.0 if s > 1.0 else s)
                cx, cy = np.mean(box, axis=0)
                r_px = 5.0
                color = plt.get_cmap('RdYlGn_r')(s)
                ax.add_patch(patches.Circle((cx, cy), radius=r_px, color=color, alpha=0.9, zorder=box_zorder + 2))

        if scene.ego is not None:
            # Determine whether to show the ego's primary trajectory
            _show_primary_traj = True
            if scene.ego.proposals:
                _show_primary_traj = False
            if show_primary_traj is not None:
                _show_primary_traj = show_primary_traj
            
            traj_map, bbox_map = BEVRenderer.obj_world_to_bev(
                ego_T,
                np.array(scene.ego.size),
                world2bev_transform,
                x_range,
                y_range,
                resolution
            )

            if traj_map is not None:
                W_px = (x_range[1] - x_range[0]) / resolution
                H_px = (y_range[1] - y_range[0]) / resolution
                in_x = (traj_map[:, 0] >= 0) & (traj_map[:, 0] < W_px)
                in_y = (traj_map[:, 1] >= 0) & (traj_map[:, 1] < H_px)
                if not np.any(in_x & in_y):
                    traj_map = None
                    bbox_map = None

            if traj_map is not None and bbox_map is not None:
                BEVRenderer.draw_obj(
                    ax, font_size_pt, font_color, font_weight, font_zorder,
                    box_linewidth, box_color_ego, box_zorder,
                    traj_cmap_ego, traj_linewidth, traj_alpha, traj_zorder,
                    traj=traj_map if _show_primary_traj else None, box=bbox_map, txt=None
                )

            if proposals is not None:
                BEVRenderer.draw_ego_proposals(
                    ax,
                    proposals,
                    proposal_scores,
                    proposal_validities,
                    world2bev_transform,
                    x_range,
                    y_range,
                    resolution,
                    proposal_traj_zorder=proposal_traj_zorder,
                    proposal_linewidth=proposal_linewidth,
                    min_proposal_alpha=min_proposal_alpha,
                    max_proposal_alpha=max_proposal_alpha,
                    hide_invalid_proposals=hide_invalid_proposals,
                )

        if save_path is not None:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            fig.savefig(save_path, bbox_inches='tight', pad_inches=0)
            plt.close(fig)


        return fig, ax, world2bev_transform, x_range, y_range, H, W


################################################################################
# Executor
################################################################################

# Global variable for worker processes
_bev_renderer_worker_executor: Optional['BEVRendererExecutor'] = None


def _init_bev_renderer_worker(executor: 'BEVRendererExecutor') -> None:
    """Initializer for each worker process in the process pool.
    Sets a global executor for the worker to use.
    """
    global _bev_renderer_worker_executor
    _bev_renderer_worker_executor = executor


def _render_bev_frame_wrapper(frame_index: int) -> np.ndarray:
    """Renders a single frame using the global executor.
    This function is intended to be called by a worker process.
    """
    if _bev_renderer_worker_executor is None:
        raise RuntimeError("Worker executor not initialized. Call init_worker first.")
    return _bev_renderer_worker_executor._render_single_frame(frame_index)


def fig_to_ndarray(fig: plt.Figure) -> np.ndarray:
    """Convert a matplotlib figure to an RGBA numpy array."""
    with io.BytesIO() as buf:
        fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
        buf.seek(0)
        img = Image.open(buf)
        return np.asarray(img)

def _ray_task_ncpus(default=1):
    try:
        import ray
        import math
        r = ray.get_runtime_context().get_assigned_resources()
        # Ray reports fractional CPUs; be conservative
        return max(1, int(math.floor(r.get("CPU", default))))
    except Exception:
        return default

class BEVRendererExecutor:
    """Renders bird's-eye-view frames using a process pool."""
    def __init__(
        self,
        scene: Scene,
        reasonings: List[str],
        gt_path_traj: Trajectory,
        vid_fps: int = 30,
        time_horizon: float = 4.0,
        sample_rate: float = 10,
        dpi: int = 384,
        hide_invalid_proposals: bool = False,
        proposals=None,
        proposal_scores=None,
        proposal_validities=None,
        uncertainty_overlays: Optional[List[dict]] = None,
    ):
        """Initializes scene rendering and optional overlays.

        Args:
            scene: Scene geometry and tracked agents.
            reasonings: Optional per-frame text annotations.
            gt_path_traj: Reference ego trajectory.
            vid_fps: Output video frame rate.
            time_horizon: Trajectory display horizon in seconds.
            sample_rate: Trajectory samples per second.
            dpi: Resolution of the Matplotlib figure.
            hide_invalid_proposals: Whether to omit invalid trajectory proposals.
            proposals: Optional trajectory proposals indexed by frame.
            proposal_scores: Optional scores for the proposals.
            proposal_validities: Optional validity flags for the proposals.
            uncertainty_overlays: Optional per-frame uncertainty annotations.
        """
        self.scene = scene
        self.reasonings = reasonings
        self.map_corners = BEVRenderer.get_map_corners(scene.vecmap)
        self.gt_path_traj = gt_path_traj
        self.time_horizon = time_horizon
        self.sample_rate = sample_rate
        self.t_steps = int(self.time_horizon * self.sample_rate)
        self.vid_fps = vid_fps
        self.dt = 1 / float(vid_fps)
        self.dpi = dpi
        self.hide_invalid_proposals = hide_invalid_proposals
        self.proposals = proposals
        self.proposal_scores = proposal_scores
        self.proposal_validities = proposal_validities
        self.uncertainty_overlays = uncertainty_overlays


    def _render_single_frame(self, start_time: float) -> np.ndarray:
        """Renders a single frame for a given index."""
        num_pts = int(self.sample_rate * self.time_horizon)

        # closest previous index to start_time
        closest_index = np.argmin(np.abs(self.gt_path_traj.timestamps - start_time))

        if start_time + self.time_horizon >= self.gt_path_traj.timestamps[-1]:
            timestamps = self.gt_path_traj.timestamps[closest_index:]
        else:
            timestamps = self.gt_path_traj.timestamps[closest_index:closest_index + num_pts]

        try:
            if self.reasonings is not None:
                textual_reasoning = self.reasonings[closest_index]
            else:
                textual_reasoning = None
        except:
            textual_reasoning = None

        # Per-frame overlay uncertainty mapping (track_token -> score)
        if self.uncertainty_overlays:
            idx = min(closest_index, len(self.uncertainty_overlays) - 1)
            overlay_uncertainty = self.uncertainty_overlays[idx]
        else:
            overlay_uncertainty = None

        if self.proposals is not None:
            proposal_index = min(closest_index, len(self.scene.ego.all_proposals)-1)
            
        fig, ax, _, _, _, _, _ = BEVRenderer.render(
            scene=self.scene,
            map_corners=self.map_corners,
            timestamps=timestamps,
            show_ids=False,
            dpi=self.dpi,
            hide_invalid_proposals=self.hide_invalid_proposals,
            top_text=textual_reasoning,
            top_text_size=3.0,
            top_text_color='white',
            proposals=self.proposals if self.proposals is not None else None,
            proposal_scores=self.proposal_scores if self.proposal_scores is not None else None,
            proposal_validities=self.proposal_validities if self.proposal_validities is not None else None,
            overlay_uncertainty=overlay_uncertainty,
        )

        frame = fig_to_ndarray(fig)
        plt.close(fig)
        return frame

    def render_frames(self) -> List[np.ndarray]:
        """Renders all frames in parallel and returns them as a list of numpy arrays.
        """
        desc = "Rendering BEV Frames (Parallel)"

        all_timestamps = np.arange(
            self.gt_path_traj.timestamps[0],
            self.gt_path_traj.timestamps[-1],
            self.dt
        )

        with concurrent.futures.ProcessPoolExecutor(max_workers=4, initializer=_init_bev_renderer_worker, initargs=(self,)) as executor:
            renders = list(
                tqdm(
                    executor.map(_render_bev_frame_wrapper, all_timestamps),
                    total=len(all_timestamps),
                    desc=desc,
                )
            )
        return renders



    def render_frames_stream(self):
        """Yields rendered frames in timestamp order using a process pool."""
        desc = "Rendering BEV Frames (Parallel)"
        all_timestamps = np.arange(
            self.gt_path_traj.timestamps[0],
            self.gt_path_traj.timestamps[-1],
            self.dt,
        )

        # Limit worker count to the CPU allocation and memory budget.
        try:
            import ray
            import math
            r = ray.get_runtime_context().get_assigned_resources()
            ncpus = max(1, int(math.floor(r.get("CPU", 1))))
        except Exception:
            ncpus = 1

        max_workers = min(16, ncpus)  # Bound concurrent renderer memory usage.
        chunksize = 8
        ctx = mp.get_context("forkserver")

        with concurrent.futures.ProcessPoolExecutor(
            max_workers=max_workers,
            mp_context=ctx,
            initializer=_init_bev_renderer_worker,
            initargs=(self,),   # Initialize each worker with the renderer state.
        ) as ex:
            for frame in tqdm(
                ex.map(_render_bev_frame_wrapper, all_timestamps, chunksize=chunksize),
                total=len(all_timestamps), desc=desc
            ):
                yield frame  # Avoid retaining all rendered frames.
