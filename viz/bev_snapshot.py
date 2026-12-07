"""Single-timestamp bird's-eye views with caller-provided paths.

Lanes are drawn below paths, and agents are drawn above them. Paths use
local ENU coordinates. Optional size locking resizes subsequent renders to
the first frame's dimensions for video encoding.

Example:
    snapshot = BEVSnapshot(snippet)
    image = snapshot.render(timestamp_s, paths=[
        (xy_enu, {"color": "green", "linewidth": 2.0}),
    ])
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from viz.bev_renderer import BEVRenderer, fig_to_ndarray
from viz.scene_build import create_combined_scene
from viz.video_io import bev_frame_to_bgr


class BEVSnapshot:
    def __init__(self, snippet, x_range=(-25.0, 25.0), y_range=(-10.0, 50.0),
                 resolution=0.06, dpi=400):
        """x_range = lateral (m), y_range = behind..ahead (m), forward = up."""
        self.snippet = snippet
        self.scene = create_combined_scene(snippet, fps=float(snippet.fps))
        self.map_corners = BEVRenderer.get_map_corners(self.scene.vecmap)
        self.x_range = x_range
        self.y_range = y_range
        self.resolution = resolution
        self.dpi = dpi
        self._size = None            # (w, h) lock for video use

    def render(self, t: float, paths=(), frame: str = "enu",
               lock_size: bool = False):
        """Map at scene-time `t` as a BGR ndarray.

        `paths` is a sequence of `(xy, style)`: xy = east/north points (N,2)
        or (N,3) in ENU (`frame="enu"`) or ego x-fwd/y-left at scene-time
        `t` (`frame="ego"`); style = dict passed to `ax.plot` (color,
        linewidth, alpha, zorder ...). Default zorders stack the paths
        between the road (0-1) and the agent boxes (8), first path lowest.
        """
        if frame not in ("enu", "ego"):
            raise ValueError(f"frame must be 'enu' or 'ego', got {frame!r}")
        if frame == "ego" and len(paths):
            import conventions as C
            e0 = self.snippet.ego_state_at(t)
            paths = [(C.ego_xy_to_enu_xy(e0.position_enu[:2],
                                         e0.heading_rad, xy), style)
                     for xy, style in paths]
        fig, ax, w2b, xr, yr, H, W = BEVRenderer.render(
            scene=self.scene, map_corners=self.map_corners,
            timestamps=np.array([t]), show_ids=False, show_traj=False,
            dpi=self.dpi, x_range=self.x_range, y_range=self.y_range,
            resolution=self.resolution)
        for i, (xy, style) in enumerate(paths):
            xy = np.asarray(xy, dtype=np.float64)
            if len(xy) < 2:
                continue
            if xy.shape[1] == 2:
                xy = np.concatenate([xy, np.zeros((len(xy), 1))], axis=1)
            px = BEVRenderer.pts_world_to_bev(xy, w2b, xr, yr, self.resolution)
            kw = dict(solid_capstyle="round", zorder=4 + i)
            kw.update(style)
            ax.plot(px[:, 0], px[:, 1], **kw)
        frame = fig_to_ndarray(fig)
        plt.close(fig)
        frame = bev_frame_to_bgr(frame)
        if lock_size:
            if self._size is None:
                self._size = (frame.shape[1], frame.shape[0])
            elif (frame.shape[1], frame.shape[0]) != self._size:
                import cv2
                frame = cv2.resize(frame, self._size)
        return frame
