"""Colors and rendering styles for light and dark scene visualizations.

Category colors come from conventions and are indexed by category ID.
Themes also define backgrounds, lane surfaces, building colors, and ego
vehicle markers.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

import conventions as C


@dataclass(frozen=True)
class CockpitTheme:
    background: tuple                     # RGB — 3D view background
    lane_boundary: tuple                  # RGBA — lane stripe lines
    lane_surface: tuple                   # RGB — road mesh albedo
    building: tuple                       # RGBA — building extrusion albedo
    building_edge: Optional[tuple]        # RGB — silhouette outlines (None = skip)
    predicted_path_rgb: tuple             # RGB — Perspective ribbon
    ego_box: tuple                        # RGB — ego footprint marker
    palette: np.ndarray                   # (N, 3) uint8 — per-class colors
    box_radius: float                     # wireframe line thickness


THEMES: dict[str, CockpitTheme] = {
    "dark": CockpitTheme(
        background=(8, 10, 16),
        # Dimmer than pure white + ~50% alpha so lines read as guides,
        # not glowing rails.
        lane_boundary=(170, 175, 195, 130),
        lane_surface=(35, 38, 48),
        building=(55, 60, 75, 80),
        building_edge=None,
        predicted_path_rgb=(100, 200, 255),
        # Dim warm amber — darker than every neon class color so the ego
        # reads as a marker, not another agent.
        ego_box=(140, 80, 10),
        palette=C.PALETTE_DARK,
        box_radius=0.03,
    ),
    "light": CockpitTheme(
        background=(248, 248, 250),
        lane_boundary=(110, 115, 130, 140),
        lane_surface=(205, 210, 220),
        # Higher alpha (160) — buildings on white need density to read as
        # solids; ghosting just looks like fog.
        building=(150, 145, 140, 160),
        building_edge=(75, 75, 90),
        predicted_path_rgb=(40, 110, 210),
        # Dark burnt orange — clearly an ego marker, but a couple stops
        # down from any tracked-class hue.
        ego_box=(140, 55, 0),
        palette=C.PALETTE_LIGHT,
        box_radius=0.06,
    ),
}
