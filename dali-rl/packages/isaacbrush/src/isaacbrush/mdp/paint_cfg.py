"""Configuration of the paint mission: its model (observations, rewards, episode end), its command and the
library of reference paintings its episodes start from."""

from __future__ import annotations

from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.managers import CommandTermCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.utils import configclass

from leo.brush.canvas import LOAD_AREA, RADIUS_MAX, CanvasCfg

from .maneuver_cfg import BrushGeometryCfg

SHAPES = ("segment", "arc", "quadratic", "cubic", "circle")
"""Centerline shapes of the strokes of a reference painting."""

MAX_STROKES = 3
"""Largest number of strokes of a reference painting."""

STARTS = ("begin", "anywhere")
"""Where an episode starts on a reference execution: at its beginning, or at any recorded instant."""


@configclass
class PaintModelCfg:
    """Paint mission written as functions of tensors, shared by the environment and by the agent's imagination."""

    canvas: CanvasCfg = CanvasCfg()
    """Window and paint deposit of the simulated canvas."""

    geometry: BrushGeometryCfg = MISSING
    """Brush and hand geometry."""

    arm_action_scale: float = MISSING
    """Change of each arm joint position target per unit action [rad]."""

    step_dt: float = MISSING
    """Control step, which scales every reward term as the reward manager does [s]."""

    fovea: int = 32
    """Side of the crop of the canvas centered on the tip [pixel]."""

    periphery_block: int = 6
    """Side of the blocks the whole window is averaged over for the global view [pixel]."""

    error_scales: tuple[int, ...] = (1, 4, 16)
    """Block sides of the canvas error pyramid, the first being the pixel [pixel]."""

    excess_weight: float = 2.0
    """Cost of paint in excess relative to paint lacking."""

    reach_block: int = 3
    """Side of the blocks the remaining work is averaged over for the reach field [pixel]."""

    reach_scale: float = 0.01
    """Distance at which the reach field of a block of remaining work halves [m]."""

    rest_height: float = 0.03
    """Tip height above the sheet at which the rest term saturates [m]."""

    rest_lack: float = 0.05
    """Share of the target still lacking under which the work counts as done."""

    lost_gap: float = 0.04
    """Mean distance of the brush top and tip to their standard-grasp position beyond which the brush is lost [m]."""

    lost_gap_blur: float = 0.002
    """Width of the smooth version of the lost-brush distance bound [m]."""

    lost_action_blur: float = 0.1
    """Width of the smooth version of the gripper command sign."""

    weights: dict[str, float] = MISSING
    """Weight of each reward term: ``canvas``, ``reach``, ``rest``, ``over_press``, ``action_rate``, ``brush_lost``."""

    success_fidelity: float = MISSING
    """Fidelity (1 - canvas error) a successful episode ends above."""

    success_excess: float = MISSING
    """Share of the target laid in excess a successful episode ends under."""

    success_height: float = 0.02
    """Tip height above the sheet a successful episode ends above [m]."""

    domain_params: bool = False
    """Whether the context ends with the privileged vector of the domain randomization (``isaacbrush.dr.layout``)."""

    rma_params: tuple[int, ...] = ()
    """Positions, within the privileged vector, of the columns observed as the group ``rma_params`` (RMA's extrinsics
    encoder); no group when empty."""


@configclass
class PaintCommandCfg(CommandTermCfg):
    """Window, target and canvas of each environment, advanced once per control step."""

    class_type: type | str = "{DIR}.paint:PaintCommand"

    resampling_time_range: tuple[float, float] = (1.0e6, 1.0e6)

    model: PaintModelCfg = MISSING
    """Paint mission handed to the agent."""

    geometry: BrushGeometryCfg = MISSING
    """Brush and hand geometry, the same as the model's."""

    robot_name: str = "robot"
    brush_name: str = "object"
    sheet_name: str = "sheet"
    jar_name: str = "jar"
    palette_name: str = "palette"

    hand_body: str = "gripper"
    """Robot body of the fixed jaw, the last link of the arm."""

    jaw_bodies: list[str] = MISSING
    """Robot bodies of the two jaws, whose friction is part of the context."""

    arm_joints: list[str] = MISSING
    """Arm joints, in the order of the kinematic chain."""

    gripper_joint: str = MISSING
    """Joint of the moving jaw."""

    arm_action: str = "arm"
    """Action term holding the position target of the arm joints."""

    sheet_size: tuple[float, float, float] = MISSING
    """Sheet extent along x, y, z [m]."""

    palette_size: tuple[float, float] = MISSING
    jar_radius: float = MISSING

    radius_max: float = RADIUS_MAX
    """Nominal laid radius of a fully pressed tip [m]."""

    load_area: float = LOAD_AREA
    """Nominal area a full brush load covers [m^2]."""

    brush_scale: tuple[float, float] = (0.8, 1.2)
    """Range of the factors drawn per episode on the laid radius and on the load area."""

    library_term: str = "reset_from_library"
    """Event term restoring the starts of the library of reference paintings."""

    visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Paint",
        markers={
            "target": sim_utils.CuboidCfg(
                size=(0.001, 0.001, 0.0004),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.98, 0.62, 0.45)),
            ),
            "paint": sim_utils.CuboidCfg(
                size=(0.001, 0.001, 0.0008),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.07, 0.12, 0.42)),
            ),
            "frame": sim_utils.CuboidCfg(
                size=(0.001, 0.001, 0.0002),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.55, 0.55)),
            ),
        },
    )
    """Debug markers drawn on the sheet, one per pixel of the window: target, paint laid, window border."""

    visualizer_threshold: float = 0.3
    """Coverage above which a pixel of the target or of the canvas is drawn."""


@configclass
class StrokeCfg:
    """Draw of the strokes of a reference painting and of the tip path that paints them."""

    strokes: tuple[float, ...] = (0.2, 0.4, 0.4)
    """Probability of a painting of 1, 2, 3 strokes."""

    shapes: tuple[str, ...] = SHAPES
    """Centerline shapes drawn, with equal probabilities, among ``SHAPES``."""

    length: tuple[float, float] = (0.015, 0.07)
    """Range of the centerline length of a stroke that is not a circle [m]."""

    circle_radius: tuple[float, float] = (0.01, 0.02)
    """Range of the radius of a circle stroke, a full turn [m]."""

    min_curvature_radius: float = 0.01
    """Smallest radius of curvature of a centerline [m]."""

    margin: float = 0.008
    """Distance kept between a centerline and the window edge [m]."""

    depth: tuple[float, float] = (0.001, 0.006)
    """Range of the tip depth aimed at along a stroke [m]."""

    profiles: tuple[str, ...] = ("constant", "tapered", "bulged")
    """Depth profiles along a stroke, drawn with equal probabilities."""

    speed: tuple[float, float] = (0.01, 0.04)
    """Range of the tip speed along a stroke [m/s]."""

    air_speed: float = 0.06
    """Tip speed between two strokes [m/s]."""

    lift: tuple[float, float] = (0.015, 0.03)
    """Range of the tip height above the sheet between two strokes [m]."""

    rest_height: float = 0.04
    """Tip height above the sheet once the painting is done [m]."""

    plunge_time: float = 0.5
    """Time to bring the tip from above the sheet to its depth, and back [s]."""

    candidates: int = 32
    """Centerline draws per stroke, one meeting the bounds being kept."""

    samples: int = 48
    """Points a centerline is checked and measured on."""

    start_height: tuple[float, float] = (0.02, 0.05)
    """Range of the tip height above the sheet at the start of an execution [m]."""

    load: tuple[float, float] = (0.6, 1.0)
    """Range of the brush load at the start of an execution."""

    max_lean: float = 0.03
    """Largest horizontal distance between the brush top and tip aimed at by the painter [m]."""
