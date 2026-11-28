"""Configuration of the maneuver command: targets of the brush top and tip for grasp, carry and stow, and the steps
of a mission played without reset."""

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.managers import CommandTermCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.utils import configclass

MANEUVERS = ("grasp", "carry", "stow")
"""Maneuvers in the order of their one-hot encoding."""

ADVANTAGE_GROUPS = ("grasp", "carry", "dip", "stow")
"""Groups whose advantages are normalized apart, in the order of their one-hot: the maneuvers, carry split into the
episodes that dip the brush and the others."""

CARRY_TARGETS = ("sheet", "palette", "jar", "paint", "above_paint")
"""Where a carry target of a mission step is drawn: over the sheet, the palette or the jar as the carry targets are
drawn over that region, in the paint dab, or above it as the second target of a dip."""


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

    jar_inner_radius: float = MISSING
    """Inner radius of the jar [m]."""

    table_top: float = MISSING
    """Height of the table top in the environment frame [m]."""

    paint_pos: tuple[float, float, float] = MISSING
    """Center of the paint dab on the palette board, in the palette root frame [m]."""

    paint_radius: float = MISSING
    """Radius of the paint dab [m]."""


@configclass
class MissionStepCfg:
    """One step of a mission: the maneuver played and, for carry, where its targets are."""

    name: str = MISSING
    """Name of the step in the evaluation."""

    maneuver: str = MISSING
    """Maneuver played, among :data:`MANEUVERS`."""

    targets: list[str] = []
    """Carry only: where each target of the step is drawn, among :data:`CARRY_TARGETS`, each target drawn once the
    previous one is reached."""

    tip_height: tuple[float, float] | None = None
    """Carry only: range of the tip target height above the table over the sheet, the palette or the jar;
    ``carry_tip_height`` when ``None`` [m]."""


@configclass
class ManeuverCommandCfg(CommandTermCfg):
    """Target positions of the brush top and tip in the robot root frame, for the maneuver each environment plays."""

    class_type: type | str = "{DIR}.maneuver:ManeuverCommand"

    resampling_time_range: tuple[float, float] = (1.0e6, 1.0e6)

    maneuvers: list[str] = MISSING
    """Maneuvers of the task, among :data:`MANEUVERS`; an environment plays the first one until a bank is drawn."""

    geometry: BrushGeometryCfg = MISSING
    """Brush, hand and jar geometry."""

    robot_name: str = "robot"
    brush_name: str = "object"
    jar_name: str = "jar"
    sheet_name: str = "sheet"
    palette_name: str = "palette"

    hand_body: str = "gripper"
    """Robot body of the fixed jaw, the last link of the arm."""

    arm_joints: list[str] = MISSING
    """Arm joints, in the order of the kinematic chain."""

    finger_sensors: list[str] = MISSING
    """Contact sensors of the two jaws, filtered on the brush."""

    gripper_action: str = "gripper"
    """Action term of the gripper, open when its raw action is non-negative."""

    hold_force: float = 0.1
    """Contact force on each jaw above which the brush counts as held [N]."""

    hold_grace_steps: int = 2
    """Control steps at the start of an episode whose held flag is that of the start state, before the contact
    sensors have read the restored state and the jaws have settled on the brush."""

    success_radius: dict[str, tuple[float, float]] = MISSING
    """Per maneuver but stow, distance of the top and of the tip to their target under which the maneuver may succeed
    [m]."""

    success_steps: int = 10
    """Consecutive control steps the success condition must hold."""

    grasp_tolerance: float = 0.04
    """Mean distance of the top and the tip of a held brush to their standard-grasp position under which the
    maneuver may succeed [m]."""

    release_radius: float = 0.02
    """Stow only: tip distance to its target under which the brush is in the jar and must be released [m]."""

    stow_floor_height: float = 0.01
    """Stow only: height of the tip above the jar floor under which, within the jar, the brush is at the bottom of the
    jar and the stow succeeds [m]."""

    stow_tip_height: float = 0.003
    """Stow only: height of the tip target above the jar floor [m]."""

    landing_speed: float = 0.4
    """Stow only: speed at which the released brush reaches the jar floor that scales the release reward [m/s]."""

    carry_tip_height: tuple[float, float] = (0.03, 0.3)
    """Carry only: range of the tip target height above the table [m]."""

    carry_jar_clearance: float = 0.03
    """Carry only: least height of the tip target above the jar rim when drawn over the jar [m]."""

    max_lean: float = 0.03
    """Carry only: largest horizontal distance between the top and the tip of a target [m]."""

    carry_margin: float = 0.02
    """Carry only: inset of the target footprint from the edges of the sheet, palette or jar [m]."""

    carry_limit_margin: float = 0.05
    """Carry only: distance from the joint limits kept by the arm holding the brush at a target [rad]."""

    carry_candidates: int = 16
    """Carry only: target draws per environment, one the arm can reach being kept."""

    carry_targets: int = 2
    """Carry only: targets of an episode, each drawn once the previous one is reached."""

    sheet_size: tuple[float, float] = MISSING
    palette_size: tuple[float, float] = MISSING
    jar_radius: float = MISSING

    near_start_banks: list[str] = []
    """Carry only: reset banks (``<maneuver>/<bank>``) whose episodes get a target next to the starting brush pose."""

    near_start_noise: tuple[float, float] = (0.03, 0.1)
    """Carry only: tip offset [m] and axis tilt [rad] of a target drawn next to the current brush pose."""

    free_hand_tip_radius: float = 0.03
    """Carry only: distance of the tip to its target under which an empty hand may succeed [m]."""

    free_hand_banks: list[str] = []
    """Carry only: reset banks (``<maneuver>/<bank>``) whose episodes start with an empty hand, carried in place of
    the brush."""

    paint_banks: list[str] = []
    """Carry only: reset banks (``<maneuver>/<bank>``) whose episodes dip the brush: first target in the paint, the
    next ones above it."""

    dip_depth: tuple[float, float] = (0.001, 0.006)
    """Carry only: range of the tip depth below the palette board, under the paint, that loads the brush [m]."""

    dip_lift: tuple[float, float] = (0.03, 0.06)
    """Carry only: range of the tip height above the palette board of a target above the paint [m]."""

    dip_margin: float = 0.004
    """Carry only: inset of a target in the paint from the edge of the dab [m]."""


    mission: list[MissionStepCfg] | None = None
    """Steps every episode plays in a row, each started once the last target of the previous one is reached; the
    first step plays the maneuver of the reset banks. ``None`` plays the maneuver of the reset bank, one per episode."""

    bank_term: str = "reset_from_banks"
    """Event term restoring the banked starts, read for the lists of banks above."""

    top_visualizer_cfg: VisualizationMarkersCfg = _sphere_markers("/Visuals/Maneuver/top", (1.0, 0.5, 0.0))
    tip_visualizer_cfg: VisualizationMarkersCfg = _sphere_markers("/Visuals/Maneuver/tip", (0.1, 0.3, 1.0))
