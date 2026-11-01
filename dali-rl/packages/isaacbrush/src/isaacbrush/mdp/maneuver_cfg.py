"""Configuration of the maneuver command: targets of the brush top and tip for grasp, carry and stow."""

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.managers import CommandTermCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.utils import configclass

MANEUVERS = ("grasp", "carry", "stow")
"""Maneuvers in the order of their one-hot encoding."""


def _sphere_markers(prim_path: str, color: tuple[float, float, float]) -> VisualizationMarkersCfg:
    """Small colored sphere marker."""
    return VisualizationMarkersCfg(
        prim_path=prim_path,
        markers={
            "sphere": sim_utils.SphereCfg(
                radius=0.008, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color)
            )
        },
    )


@configclass
class BrushGeometryCfg:
    """Brush, hand and jar geometry shared by the maneuver terms."""

    brush_length: float = MISSING
    """Distance between the brush top and tip points [m]."""

    grasp_point: tuple[float, float, float] = MISSING
    """Center between the jaw pads in the hand body frame [m]."""

    grasp_axis: tuple[float, float, float] = MISSING
    """Unit direction from the brush tip to its top in the standard grasp, in the hand body frame."""

    grasp_from_top: float = MISSING
    """Distance from the brush top to the pads in the standard grasp [m]."""

    jar_floor: float = MISSING
    """Height of the jar inner floor above its root [m]."""

    jar_height: float = MISSING
    """Height of the jar rim above its root [m]."""

    table_top: float = MISSING
    """Height of the table top in the environment frame [m]."""


@configclass
class ManeuverCommandCfg(CommandTermCfg):
    """Target positions of the brush top and tip in the robot root frame, for one maneuver."""

    class_type: type | str = "{DIR}.maneuver:ManeuverCommand"

    resampling_time_range: tuple[float, float] = (1.0e6, 1.0e6)

    maneuver: str = MISSING
    """Maneuver, one of :data:`MANEUVERS`."""

    geometry: BrushGeometryCfg = MISSING
    """Brush, hand and jar geometry."""

    robot_name: str = "robot"
    brush_name: str = "object"
    jar_name: str = "jar"
    sheet_name: str = "sheet"
    palette_name: str = "palette"

    hand_body: str = "gripper"
    """Robot body of the fixed jaw, the last link of the arm."""

    finger_sensors: list[str] = MISSING
    """Contact sensors of the two jaws, filtered on the brush."""

    hold_force: float = 0.1
    """Contact force on each jaw above which the brush counts as held [N]."""

    success_radius: tuple[float, float] = MISSING
    """Distance of the top and of the tip to their target under which the maneuver may succeed [m]."""

    success_hold: bool = True
    """Value of the held flag required for success."""

    success_steps: int = 10
    """Consecutive control steps the success condition must hold."""

    release_radius: float = 0.02
    """Stow only: tip distance to its target under which the brush is in the jar and must be released [m]."""

    stow_tip_height: float = 0.01
    """Stow only: height of the tip target above the jar floor [m]."""

    carry_tip_height: tuple[float, float] = (0.03, 0.3)
    """Carry only: range of the tip target height above the table [m]."""

    carry_jar_clearance: float = 0.03
    """Carry only: least height of the tip target above the jar rim when drawn over the jar [m]."""

    carry_max_tilt: float = 0.5236
    """Carry only: largest angle of the tip-to-top direction from vertical [rad]."""

    carry_margin: float = 0.02
    """Carry only: inset of the target footprint from the edges of the sheet, palette or jar [m]."""

    carry_max_reach: float = 0.4
    """Carry only: largest distance from the shoulder to the pads for a target to be kept [m]."""

    carry_candidates: int = 16
    """Carry only: target draws per environment, the first reachable one being kept."""

    sheet_size: tuple[float, float] = MISSING
    palette_size: tuple[float, float] = MISSING
    jar_radius: float = MISSING

    near_start_banks: list[str] = []
    """Carry only: reset banks whose episodes get a target next to the starting brush pose."""

    near_start_noise: tuple[float, float] = (0.03, 0.1)
    """Carry only: tip offset [m] and axis tilt [rad] of a target drawn next to the starting brush pose."""

    bank_term: str = "reset_from_banks"
    """Event term restoring the banked starts, read for :attr:`near_start_banks`."""

    top_visualizer_cfg: VisualizationMarkersCfg = _sphere_markers("/Visuals/Maneuver/top", (1.0, 0.5, 0.0))
    tip_visualizer_cfg: VisualizationMarkersCfg = _sphere_markers("/Visuals/Maneuver/tip", (0.1, 0.3, 1.0))
