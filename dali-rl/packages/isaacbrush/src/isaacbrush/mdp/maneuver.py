"""Maneuver command of the brush tasks: where the brush top and tip must go, whether the brush is held, success.

Each environment plays one maneuver per episode, the one of the reset bank it started from. The brush is described
by two points, its top (handle end) and its tip (bristle end), both on its axis. Every target and every offset is
about these two points. The command keeps the targets in the base frame, which has the
world axes and its origin at the root of the arm:

- ``grasp``: the points' positions in the standard grasp of the current hand, so the target follows the hand;
- ``carry``: tip at a point B drawn above the sheet, the palette or the jar, top along a direction near vertical,
  among the poses the arm can reach; once B is reached, the next target of the episode is drawn. An episode that
  starts with an empty hand carries the hand instead: the two points are those of a brush it would hold. An
  episode that dips the brush has its first target in the paint dab, tip pressed on the palette, and the next
  one above the dab;
- ``stow``: tip just above the jar floor center, top straight above it.

The command also says whether the brush must be held and whether its release is asked for. Both are worked out
once per control step, after the physics, so the terms of the next step judge an action on the state it was chosen
from.

It also tracks the success metric: both points within their radius of the target (the tip in the paint, for a
target in the paint), the held flag as asked and a held brush near its standard grasp, for a number of consecutive
control steps, on the last target of the episode; stow only asks for the tip at the bottom of the jar, the brush held
or let go. Success is sticky over the episode and never ends it. The same condition, read on the current target in
the current state, and the targets already reached are what the rewards pay for.

A task with a mission plays several maneuvers in a row within one episode, without reset: once the last target of a
step is reached, the next step starts from the state the previous one left, with its own maneuver and targets. The
success of the episode is that of the last step.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers
from isaaclab.utils.math import sample_uniform

from .. import kinematics
from .brush import (  # noqa: F401
    BrushReader,
    brush_points,
    hand_vector,
    pads_position,
    standard_grasp_brush_pose,
    standard_grasp_points,
)
from .maneuver_cfg import CARRY_TARGETS, MANEUVERS

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv

    from .maneuver_cfg import ManeuverCommandCfg, MissionStepCfg
    from .reset_banks import MultiResetManager


def grasp_reachable(
    tip_w: torch.Tensor, axis: torch.Tensor, root_pos: torch.Tensor, cfg: ManeuverCommandCfg, limits: torch.Tensor
) -> torch.Tensor:
    """Whether the arm can hold, in the standard grasp, brushes given by their tip and tip-to-top direction.

    Args:
        tip_w: Brush tips in the world frame, shape (N, K, 3) [m].
        axis: Unit tip-to-top directions, shape (N, K, 3).
        root_pos: Arm root position in the world frame, shape (N, 3) [m].
        cfg: Command configuration.
        limits: Arm joint position limits, shape (5, 2) [rad].

    Returns:
        Flags of shape (N, K).
    """
    geometry = cfg.geometry
    pads_b = tip_w + (geometry.brush_length - geometry.grasp_from_top) * axis - root_pos[:, None, :]
    flags = kinematics.reachable(
        pads_b.reshape(-1, 3),
        axis.reshape(-1, 3),
        limits,
        torch.tensor(geometry.grasp_point),
        torch.tensor(geometry.grasp_axis),
        cfg.carry_limit_margin,
    )
    return flags.reshape(tip_w.shape[:2])


def max_tilt(cfg: ManeuverCommandCfg) -> float:
    """Largest angle from vertical of the tip-to-top direction of a target, from the largest lean [rad]."""
    return math.asin(min(cfg.max_lean / cfg.geometry.brush_length, 1.0))


def limit_lean(axis: torch.Tensor, cfg: ManeuverCommandCfg) -> torch.Tensor:
    """Unit tip-to-top directions tilted back toward vertical to at most :func:`max_tilt`, same shape."""
    limit = math.sin(max_tilt(cfg))
    horizontal = axis[..., :2]
    norm = torch.linalg.norm(horizontal, dim=-1, keepdim=True)
    horizontal = torch.where(norm > limit, horizontal * limit / norm.clamp(min=1e-9), horizontal)
    vertical = (1.0 - (horizontal**2).sum(dim=-1, keepdim=True)).clamp(min=0.0).sqrt()
    return torch.cat((horizontal, vertical), dim=-1)


def sample_carry_targets(
    root_pos: torch.Tensor,
    sheet_xy: torch.Tensor,
    palette_xy: torch.Tensor,
    jar_xy: torch.Tensor,
    cfg: ManeuverCommandCfg,
    table_top: torch.Tensor,
    limits: torch.Tensor,
    region: torch.Tensor | None = None,
    tip_height: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw carry targets in the world frame: tip position and unit tip-to-top direction, each of shape (N, 3).

    Each environment draws ``carry_candidates`` targets, each over the sheet, the palette or the jar, and keeps one
    the arm can reach holding the brush in the standard grasp: over the region of its first draw if there is one,
    over any region otherwise.

    Args:
        root_pos: Arm root position, shape (N, 3) [m].
        sheet_xy: Sheet center, shape (N, 2) [m].
        palette_xy: Palette center, shape (N, 2) [m].
        jar_xy: Jar center, shape (N, 2) [m].
        cfg: Command configuration.
        table_top: Table top height, shape (N,) [m].
        limits: Arm joint position limits, shape (5, 2) [rad].
        region: Region of every target of each environment, 0 sheet, 1 palette, 2 jar, -1 drawn, shape (N,);
            all drawn when ``None``.
        tip_height: Range of the tip height above the table of each environment, shape (N, 2) [m];
            ``carry_tip_height`` when ``None``.
    """
    num, device = root_pos.shape[0], root_pos.device
    geometry = cfg.geometry
    candidates = cfg.carry_candidates
    margin = cfg.carry_margin

    # footprint center and half extent of each region: sheet, palette, jar
    centers = torch.stack((sheet_xy, palette_xy, jar_xy), dim=1)
    half = torch.tensor(
        (
            (cfg.sheet_size[0] / 2 - margin, cfg.sheet_size[1] / 2 - margin),
            (cfg.palette_size[0] / 2 - margin, cfg.palette_size[1] / 2 - margin),
            (cfg.jar_radius - margin, cfg.jar_radius - margin),
        ),
        device=device,
    )
    drawn = torch.randint(0, 3, (num, candidates), device=device)
    region = drawn if region is None else torch.where(region[:, None] >= 0, region[:, None], drawn)
    rows = torch.arange(num, device=device)[:, None]
    xy = centers[rows, region] + (2 * torch.rand(num, candidates, 2, device=device) - 1) * half[region]

    # tip height above the table, kept above the jar rim over the jar
    if tip_height is None:
        tip_height = torch.tensor(cfg.carry_tip_height, device=device).expand(num, 2)
    low = tip_height[:, :1].expand(num, candidates)
    low = torch.where(region == 2, low.clamp(min=geometry.jar_height + cfg.carry_jar_clearance), low)
    high = torch.maximum(tip_height[:, 1:].expand(num, candidates), low)
    z =table_top[:, None] + low + torch.rand_like(low) * (high - low)
    tip = torch.cat((xy, z.unsqueeze(-1)), dim=-1)

    # direction uniform over the cap of directions within the largest tilt
    cos_tilt = 1.0 - torch.rand(num, candidates, device=device) * (1.0 - math.cos(max_tilt(cfg)))
    sin_tilt = (1.0 - cos_tilt**2).clamp(min=0.0).sqrt()
    heading = sample_uniform(-torch.pi, torch.pi, (num, candidates), device=device)
    axis = torch.stack((sin_tilt * heading.cos(), sin_tilt * heading.sin(), cos_tilt), dim=-1)

    # a reachable candidate, preferably over the region of the first draw
    reachable = grasp_reachable(tip, axis, root_pos, cfg, limits)
    same_region = region == region[:, :1]
    choice = (reachable.float() + (reachable & same_region).float()).argmax(dim=1)
    return tip[rows[:, 0], choice], axis[rows[:, 0], choice]


def sample_paint_targets(
    paint_w: torch.Tensor, dip: torch.Tensor, root_pos: torch.Tensor, cfg: ManeuverCommandCfg, limits: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw carry targets on the paint dab: tip position and unit tip-to-top direction, each of shape (N, 3).

    The tip is pressed into the palette under the paint (``dip``) or lifted above it. Each environment draws
    ``carry_candidates`` targets and keeps one the arm can reach, the first draw when none is.

    Args:
        paint_w: Center of the paint dab on the palette board in the world frame, shape (N, 3) [m].
        dip: Whether the tip goes in the paint rather than above it, shape (N,).
        root_pos: Arm root position, shape (N, 3) [m].
        cfg: Command configuration.
        limits: Arm joint position limits, shape (5, 2) [rad].
    """
    num, candidates, device = paint_w.shape[0], cfg.carry_candidates, paint_w.device
    # point uniform over the dab, away from its edge
    radius = (cfg.geometry.paint_radius - cfg.dip_margin) * torch.rand(num, candidates, device=device).sqrt()
    angle = sample_uniform(-torch.pi, torch.pi, (num, candidates), device=device)
    lift = sample_uniform(*cfg.dip_lift, (num, candidates), device=device)
    height = torch.where(dip[:, None], -sum(cfg.dip_depth) / 2, lift)
    tip = paint_w[:, None, :] + torch.stack((radius * angle.cos(), radius * angle.sin(), height), dim=-1)

    cos_tilt = 1.0 - torch.rand(num, candidates, device=device) * (1.0 - math.cos(max_tilt(cfg)))
    sin_tilt = (1.0 - cos_tilt**2).clamp(min=0.0).sqrt()
    heading = sample_uniform(-torch.pi, torch.pi, (num, candidates), device=device)
    axis = torch.stack((sin_tilt * heading.cos(), sin_tilt * heading.sin(), cos_tilt), dim=-1)

    rows = torch.arange(num, device=device)
    choice = grasp_reachable(tip, axis, root_pos, cfg, limits).float().argmax(dim=1)
    return tip[rows, choice], axis[rows, choice]


def tip_in_paint(
    tip_w: torch.Tensor, paint_w: torch.Tensor, radius: float, depth: tuple[float, float]
) -> torch.Tensor:
    """Whether brush tips are in the paint: over the dab and pressed into the palette within a depth range, (N,).

    Args:
        tip_w: Brush tips in the world frame, shape (N, 3) [m].
        paint_w: Center of the paint dab on the palette board in the world frame, shape (N, 3) [m].
        radius: Radius of the dab [m].
        depth: Lowest and highest depth of the tip below the palette board [m].
    """
    over = torch.linalg.norm(tip_w[:, :2] - paint_w[:, :2], dim=-1) < radius
    pressed = paint_w[:, 2] - tip_w[:, 2]
    return over & (pressed >= depth[0]) & (pressed <= depth[1])


def paint_error(tip_offset: torch.Tensor, radius: float, depth: tuple[float, float]) -> torch.Tensor:
    """Distance of brush tips to their target in the paint, in units of the paint region, shape (N,).

    The larger of the horizontal distance to the target over the dab radius and of the vertical distance over half
    the depth range of :func:`tip_in_paint`; the target lies in the middle of that range, so the vertical part is
    below 1 exactly when the depth is within it.

    Args:
        tip_offset: Target minus brush tip, shape (N, 3) [m].
        radius: Radius of the dab [m].
        depth: Lowest and highest depth of the tip below the palette board [m].
    """
    horizontal = torch.linalg.norm(tip_offset[:, :2], dim=-1) / radius
    vertical = tip_offset[:, 2].abs() / ((depth[1] - depth[0]) / 2)
    return torch.maximum(horizontal, vertical)


def sample_near_targets(
    tip_w: torch.Tensor, axis: torch.Tensor, root_pos: torch.Tensor, cfg: ManeuverCommandCfg, limits: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw carry targets a small move away from brush poses: tip position and unit tip-to-top direction.

    Each environment draws ``carry_candidates`` targets around its pose and keeps one the arm can reach; the pose
    itself is the target when none is.

    Args:
        tip_w: Brush tips in the world frame, shape (N, 3) [m].
        axis: Unit tip-to-top directions, shape (N, 3).
        root_pos: Arm root position, shape (N, 3) [m].
        cfg: Command configuration.
        limits: Arm joint position limits, shape (5, 2) [rad].
    """
    num, candidates = tip_w.shape[0], cfg.carry_candidates
    pos_noise, tilt_noise = cfg.near_start_noise
    noise = 2 * torch.rand(2, num, candidates, 3, device=tip_w.device) - 1
    tips = tip_w[:, None, :] + pos_noise * noise[0]
    axes = limit_lean(torch.nn.functional.normalize(axis[:, None, :] + tilt_noise * noise[1], dim=-1), cfg)
    reachable = grasp_reachable(tips, axes, root_pos, cfg, limits)
    rows = torch.arange(num, device=tip_w.device)
    choice = reachable.float().argmax(dim=1)
    found = reachable.any(dim=1, keepdim=True)
    return torch.where(found, tips[rows, choice], tip_w), torch.where(found, axes[rows, choice], limit_lean(axis, cfg))


def check_mission(steps: Sequence[MissionStepCfg], maneuvers: Sequence[str]):
    """Raise if a mission step plays a maneuver the task does not have, or has targets its maneuver cannot draw."""
    for step in steps:
        if step.maneuver not in maneuvers:
            raise ValueError(f"Mission step '{step.name}' plays '{step.maneuver}', not among {list(maneuvers)}.")
        unknown = set(step.targets) - set(CARRY_TARGETS)
        if step.maneuver == "carry" and (unknown or not step.targets):
            raise ValueError(f"Mission step '{step.name}' needs carry targets among {CARRY_TARGETS}, got {step.targets}.")
        if step.maneuver != "carry" and step.targets:
            raise ValueError(f"Mission step '{step.name}' plays '{step.maneuver}', which takes no targets.")


class ManeuverCommand(BrushReader, CommandTerm):
    """Targets of the brush top and tip in the base frame, with the held flag and the success metric.

    The maneuver of each environment is read at each reset from the bank it was restored from, then, with a mission,
    from the step it plays. The command buffer has shape ``(num_envs, 6)``: top target then tip target. The metrics
    are the mean distance of the two points to their target (``distance``), the sticky success flag (``success``),
    whether the success condition still holds (``final_success``) and the held flag (``hold``), all taken at the end
    of the episode; a task with stow adds whether the brush was let go softly (``soft_release``, 1 for the other
    maneuvers).
    """

    cfg: ManeuverCommandCfg

    def __init__(self, cfg: ManeuverCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        unknown = set(cfg.maneuvers) - set(MANEUVERS)
        if unknown or not cfg.maneuvers:
            raise ValueError(f"Unknown maneuvers {sorted(unknown)}, expected some of {MANEUVERS}.")
        check_mission(cfg.mission or [], cfg.maneuvers)
        if not cfg.dip_depth[0] < cfg.dip_depth[1]:
            raise ValueError(f"dip_depth must be an increasing range, got {cfg.dip_depth}.")
        self.robot: Articulation = env.scene[cfg.robot_name]
        self.brush: RigidObject = env.scene[cfg.brush_name]
        self.jar: RigidObject = env.scene[cfg.jar_name]
        self.sheet: RigidObject = env.scene[cfg.sheet_name]
        self.palette: RigidObject = env.scene[cfg.palette_name]
        self.hand_id = self.robot.find_bodies(cfg.hand_body)[0][0]
        self.arm_ids = self.robot.find_joints(cfg.arm_joints, preserve_order=True)[0]
        self.gravity = abs(env.sim.cfg.gravity[2])

        # top and tip targets in the base frame
        self.targets_b = torch.zeros(self.num_envs, 2, 3, device=self.device)
        # index in MANEUVERS of the maneuver of each environment, and its one-hot
        self.maneuver_ids = torch.full((self.num_envs,), MANEUVERS.index(cfg.maneuvers[0]), device=self.device)
        self.one_hot = torch.nn.functional.one_hot(self.maneuver_ids, len(MANEUVERS)).float()
        # success radius of the top and the tip of each maneuver
        self.radii = torch.zeros(len(MANEUVERS), 2, device=self.device)
        for name in cfg.maneuvers:
            if name in cfg.success_radius:
                self.radii[MANEUVERS.index(name)] = torch.tensor(cfg.success_radius[name], device=self.device)
        # consecutive control steps meeting the success condition, and the sticky success flag
        self.success_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.succeeded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # gripper commanded open at the previous control step of the episode
        self.was_open = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # empty hand carried in place of the brush
        self.free_hand = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # brush in the hand at the start of the episode
        self.held_start = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # current target in the paint, reached by a tip in the paint
        self.in_paint = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # a target in the paint reached earlier in the maneuver
        self.dipped = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # targets of the current maneuver, and those still to draw
        self.targets_total = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
        self.targets_left = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # brush to hold (1) or not (0), and release asked for, as of the last command update
        self.hold = torch.ones(self.num_envs, device=self.device)
        self.release = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # speed the brush would reach the jar floor at if let go, as of the last command update, and at its release
        self.drop_speed = torch.zeros(self.num_envs, device=self.device)
        self.landing_speed = torch.full((self.num_envs,), torch.inf, device=self.device)
        # mission step each environment plays
        self.mission_step = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # per mission step: its maneuver as an index in MANEUVERS, its carry targets as indices in CARRY_TARGETS
        # (-1 past the last one), their number, and the range of their tip height above the table
        steps = cfg.mission or []
        width = max([len(step.targets) for step in steps], default=1)
        self._step_maneuvers = torch.tensor(
            [MANEUVERS.index(step.maneuver) for step in steps], dtype=torch.long, device=self.device
        )
        self._step_targets = torch.tensor(
            [[CARRY_TARGETS.index(name) for name in step.targets] + [-1] * (width - len(step.targets)) for step in steps],
            dtype=torch.long,
            device=self.device,
        ).reshape(len(steps), width)
        self._step_counts = torch.tensor([len(step.targets) for step in steps], dtype=torch.long, device=self.device)
        self._step_heights = torch.tensor(
            [step.tip_height or cfg.carry_tip_height for step in steps], device=self.device
        ).reshape(len(steps), 2)

        self.metrics["distance"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["success"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["final_success"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["hold"] = torch.zeros(self.num_envs, device=self.device)
        if "stow" in cfg.maneuvers:
            self.metrics["soft_release"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        return f"ManeuverCommand: {', '.join(self.cfg.maneuvers)}"

    """
    Properties.
    """

    @property
    def command(self) -> torch.Tensor:
        """Top and tip targets in the base frame, shape (num_envs, 6)."""
        return self.target_points_b().flatten(1)

    """
    State of the brush and the hand.
    """

    def plays(self, maneuver: str) -> torch.Tensor:
        """Whether each environment plays ``maneuver``, shape (N,)."""
        return self.maneuver_ids == MANEUVERS.index(maneuver)

    def paint_pos_w(self) -> torch.Tensor:
        """Center of the paint dab on the palette board in the world frame, shape (N, 3)."""
        paint = torch.tensor(self.cfg.geometry.paint_pos, device=self.device)
        return self.palette.data.root_link_pos_w.torch + paint

    def tip_in_paint(self) -> torch.Tensor:
        """Whether the brush tip is in the paint, shape (N,)."""
        geometry = self.cfg.geometry
        return tip_in_paint(self.brush_points_w()[:, 1], self.paint_pos_w(), geometry.paint_radius, self.cfg.dip_depth)

    def finger_forces(self) -> torch.Tensor:
        """Normal contact force of the brush on each jaw, shape (N, 2) [N]."""
        forces = [
            self._env.scene.sensors[name].data.normal_force_matrix_w.torch.view(self.num_envs, 3)
            for name in self.cfg.finger_sensors
        ]
        return torch.linalg.norm(torch.stack(forces, dim=1), dim=-1)

    def brush_held(self) -> torch.Tensor:
        """Whether both jaws press on the brush, shape (N,).

        Over the first :attr:`ManeuverCommandCfg.hold_grace_steps` steps of an episode, whether it started held.
        """
        pressed = (self.finger_forces() > self.cfg.hold_force).all(dim=1)
        return torch.where(self._env.episode_length_buf < self.cfg.hold_grace_steps, self.held_start, pressed)

    def target_points_b(self, grasp_b: torch.Tensor | None = None) -> torch.Tensor:
        """Top and tip targets in the base frame, shape (N, 2, 3): the standard grasp of the hand for grasp.

        ``grasp_b`` stands for the standard grasp points of the hand when given, shape (N, 2, 3).
        """
        grasp = self.grasp_points_b() if grasp_b is None else grasp_b
        return torch.where(self.plays("grasp")[:, None, None], grasp, self.targets_b)

    def tracked_points_b(self, brush_b: torch.Tensor | None = None, grasp_b: torch.Tensor | None = None) -> torch.Tensor:
        """Top and tip brought to the target, in the base frame, shape (N, 2, 3).

        Those of the brush, or those of a brush in the standard grasp of an empty hand that is carried. ``brush_b``
        and ``grasp_b`` stand for the brush points and the standard grasp points of the hand when given.
        """
        brush = self.brush_points_b() if brush_b is None else brush_b
        grasp = self.grasp_points_b() if grasp_b is None else grasp_b
        return torch.where(self.free_hand[:, None, None], grasp, brush)

    def target_offset_b(self, brush_b: torch.Tensor | None = None, grasp_b: torch.Tensor | None = None) -> torch.Tensor:
        """Target minus current position of the top and the tip, in the base frame, shape (N, 2, 3).

        ``brush_b`` and ``grasp_b``, shape (N, 2, 3), stand for the brush points and the standard grasp points of the
        hand when given (what the policy reads of them); the simulation's otherwise.
        """
        return self.target_points_b(grasp_b) - self.tracked_points_b(brush_b, grasp_b)

    def hold_command(self) -> torch.Tensor:
        """Whether the brush must be held (1) or not (0), as of the last command update, shape (N,).

        The brush of an empty hand is not to be held; stow stops asking once the release is asked for.
        """
        return self.hold

    def gripper_open(self) -> torch.Tensor:
        """Whether the current action commands the gripper open, shape (N,)."""
        return self._env.action_manager.get_term(self.cfg.gripper_action).raw_actions[:, 0] >= 0.0

    def release_event(self) -> torch.Tensor:
        """Whether the gripper is commanded open at this step after being commanded closed, shape (N,).

        The previous command counts as closed at the first step of an episode.
        """
        return self.gripper_open() & ~self.was_open

    def let_go_event(self) -> torch.Tensor:
        """Whether the brush is let go at this step: first release event of the episode while asked for, shape (N,)."""
        return self.release_event() & self.release & self.landing_speed.isinf()

    def switch_event(self) -> torch.Tensor:
        """Whether the gripper command changes between open and closed at this step, shape (N,).

        The first step of an episode has no previous command and never counts.
        """
        return (self.gripper_open() != self.was_open) & (self._env.episode_length_buf > 1)

    def settled(self) -> torch.Tensor:
        """Whether the last target of the episode has been reached and still is, shape (N,).

        Reached means the success condition has held over the last :attr:`ManeuverCommandCfg.success_steps` steps;
        with a mission, the last target of the episode is that of its last step.
        """
        return self.reached() & (self.targets_left == 0) & (self.steps_left() == 0)

    def steps_left(self) -> torch.Tensor:
        """Mission steps still to play after the current one, shape (N,); 0 without a mission."""
        return (len(self._step_maneuvers) - 1 - self.mission_step).clamp(min=0)

    def reached(self) -> torch.Tensor:
        """Whether the success condition has held on the current target over the last steps, shape (N,)."""
        return self.success_counter >= self.cfg.success_steps

    def targets_done(self) -> torch.Tensor:
        """Targets of the current maneuver already reached, shape (N,)."""
        return self.targets_total - 1 - self.targets_left

    def success_radii(self) -> torch.Tensor:
        """Distance of the top and of the tip to their target under which they count as at the target, shape (N, 2)
        [m]; zero for a maneuver whose success is not a distance (stow)."""
        radius = self.radii[self.maneuver_ids]
        radius[:, 1] = torch.where(self.free_hand, self.cfg.free_hand_tip_radius, radius[:, 1])
        return radius

    def target_errors(self) -> torch.Tensor:
        """Distance of the top and of the tip to their success region, in units of its size, shape (N, 2).

        Below 1 when the point counts as at the target: the distance to the target over the success radius, or for a
        target in the paint, the tip's :func:`paint_error`. Meaningless where the radii are zero (stow).
        """
        offset = self.target_offset_b()
        errors = torch.linalg.norm(offset, dim=-1) / self.success_radii().clamp(min=1e-6)
        paint = paint_error(offset[:, 1], self.cfg.geometry.paint_radius, self.cfg.dip_depth)
        errors[:, 1] = torch.where(self.in_paint, paint, errors[:, 1])
        return errors

    def success_now(self) -> torch.Tensor:
        """Whether the success condition holds on the current target in the current state, shape (N,).

        Both points within their radius (the tip in the paint, for a target in the paint), the held flag as asked and
        a held brush near its standard grasp; for stow, the tip at the bottom of the jar.
        """
        offset = torch.linalg.norm(self.target_offset_b(), dim=-1)
        at_target = offset < self.success_radii()
        # a target in the paint is reached by its tip once the tip is in the paint
        at_target[:, 1] = torch.where(self.in_paint, self.tip_in_paint(), at_target[:, 1])
        hold = self.hold > 0.5
        in_grasp = ~hold | (self.grasp_gap() <= self.cfg.grasp_tolerance)
        success = at_target.all(dim=1) & (self.brush_held() == hold) & in_grasp
        if "stow" in self.cfg.maneuvers:
            success = torch.where(self.plays("stow"), self.tip_at_jar_bottom(), success)
        return success

    def jar_points_w(self) -> torch.Tensor:
        """Center of the jar opening and of its inner floor in the world frame, shape (N, 2, 3)."""
        root = self.jar.data.root_link_pos_w.torch
        geometry = self.cfg.geometry
        up = torch.tensor((0.0, 0.0, 1.0), device=self.device)
        return torch.stack((root + geometry.jar_height * up, root + geometry.jar_floor * up), dim=1)

    """
    Implementation specific functions.
    """

    def tip_at_jar_bottom(self) -> torch.Tensor:
        """Whether the brush tip is at the bottom of the jar: within the jar, at most ``stow_floor_height`` above its
        floor, shape (N,)."""
        tip = self.brush_points_w()[:, 1]
        floor = self.jar_points_w()[:, 1]
        inside = torch.linalg.norm(tip[:, :2] - floor[:, :2], dim=-1) < self.cfg.geometry.jar_inner_radius
        return inside & (tip[:, 2] - floor[:, 2] <= self.cfg.stow_floor_height)

    def _hold_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Brush to hold (1) or not (0), and release asked for, from the current state, each of shape (N,)."""
        stow = self.plays("stow")
        tip_distance = torch.linalg.norm(self.target_offset_b()[:, 1], dim=-1)
        release = stow & (tip_distance <= self.cfg.release_radius)
        return torch.where(stow, ~release, ~self.free_hand).float(), release

    def _drop_speed(self) -> torch.Tensor:
        """Speed the brush tip would reach the jar floor at if the brush were let go now, shape (N,) [m/s]."""
        brush = self.brush.data
        tip = self.brush_points_w()[:, 1]
        lever = tip - brush.root_link_pos_w.torch
        velocity = brush.root_link_lin_vel_w.torch + torch.cross(brush.root_link_ang_vel_w.torch, lever, dim=-1)
        height = (tip[:, 2] - self.jar_points_w()[:, 1, 2]).clamp(min=0.0)
        return ((velocity**2).sum(dim=-1) + 2 * self.gravity * height).sqrt()

    def _update_state(self, env_ids: torch.Tensor | slice = slice(None)):
        """Work out the hold command, the release command and the drop speed from the current state."""
        hold, release = self._hold_state()
        self.hold[env_ids], self.release[env_ids] = hold[env_ids], release[env_ids]
        if "stow" in self.cfg.maneuvers:
            self.drop_speed[env_ids] = self._drop_speed()[env_ids]

    def _update_metrics(self):
        # brush let go at this step: it lands at the speed worked out before the gripper was commanded open
        let_go = self.let_go_event() & (self._env.episode_length_buf > 0)
        self.landing_speed[let_go] = self.drop_speed[let_go]
        self._update_state()

        offset = torch.linalg.norm(self.target_offset_b(), dim=-1)
        held = self.brush_held()
        success_now = self.success_now()
        if "stow" in self.cfg.maneuvers:
            soft = ~self.plays("stow") | (self.landing_speed <= self.cfg.landing_speed)
            self.metrics["soft_release"][:] = soft.float()
        self.success_counter = torch.where(success_now, self.success_counter + 1, torch.zeros_like(self.success_counter))
        self.succeeded |= self.settled()
        self.metrics["distance"][:] = offset.mean(dim=1)
        self.metrics["success"][:] = self.succeeded.float()
        self.metrics["final_success"][:] = self.settled().float()
        self.metrics["hold"][:] = held.float()

    def _resample_command(self, env_ids: Sequence[int] | torch.Tensor):
        env_ids = self._env.scene._ALL_INDICES[env_ids]
        self.succeeded[env_ids] = False
        self.was_open[env_ids] = False
        self.landing_speed[env_ids] = torch.inf
        banks = self._bank_term()
        if banks is not None:
            drawn = banks.maneuver_ids(env_ids)
            self.maneuver_ids[env_ids] = torch.where(drawn >= 0, drawn, self.maneuver_ids[env_ids])
        # grasp starts with the brush in its jar, stow with the brush in the hand, carry with either
        self.free_hand[env_ids] = self._from_banks(env_ids, self.cfg.free_hand_banks)
        self.held_start[env_ids] = ~self.free_hand[env_ids] & ~self.plays("grasp")[env_ids]
        if self.cfg.mission is None:
            self._begin(env_ids)
        else:
            self._start_step(env_ids, torch.zeros_like(env_ids))

    def _start_step(self, env_ids: torch.Tensor, steps: torch.Tensor):
        """Start the mission step ``steps`` in each environment of ``env_ids``, from the current state."""
        self.mission_step[env_ids] = steps
        self.maneuver_ids[env_ids] = self._step_maneuvers[steps]
        self._begin(env_ids)

    def set_maneuver(self, env_ids: torch.Tensor, maneuver: str, targets_b: torch.Tensor | None = None):
        """Start ``maneuver`` in some environments from the current state, the brush in the hand or in its jar.

        Args:
            env_ids: Environments, shape (M,).
            maneuver: One of the maneuvers of the task.
            targets_b: Top then tip target in the base frame, shape (M, 2, 3) [m]; drawn as at a reset when
                ``None``, unused by grasp.
        """
        if maneuver not in self.cfg.maneuvers:
            raise ValueError(f"Maneuver '{maneuver}' not among {self.cfg.maneuvers}.")
        self.maneuver_ids[env_ids] = MANEUVERS.index(maneuver)
        self.free_hand[env_ids] = False
        self._begin(env_ids, targets_b)

    def _begin(self, env_ids: torch.Tensor, targets_b: torch.Tensor | None = None):
        """Start the maneuver each environment plays: its one-hot, its targets (given, or drawn when ``targets_b`` is
        ``None``), the hold and release commands."""
        self.success_counter[env_ids] = 0
        self.one_hot[env_ids] = torch.nn.functional.one_hot(self.maneuver_ids[env_ids], len(MANEUVERS)).float()
        self.targets_total[env_ids] = 1
        self.targets_left[env_ids] = 0
        self.in_paint[env_ids] = False
        self.dipped[env_ids] = False
        if targets_b is not None:
            self.targets_b[env_ids] = targets_b
        else:
            carry = env_ids[self.plays("carry")[env_ids]]
            if len(carry) > 0:
                self.targets_total[carry] = self._target_counts(carry)
                self.targets_left[carry] = self.targets_total[carry] - 1
                self._resample_carry(carry)
            stow = env_ids[self.plays("stow")[env_ids]]
            if len(stow) > 0:
                self._resample_stow(stow)
        self._update_state(env_ids)

    def _target_counts(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Carry targets of the maneuver each environment starts: those of its mission step, or ``carry_targets``."""
        if self.cfg.mission is None:
            return torch.full_like(env_ids, self.cfg.carry_targets)
        return self._step_counts[self.mission_step[env_ids]]

    def _resample_stow(self, env_ids: torch.Tensor):
        floor = self.jar_points_w()[env_ids, 1]
        up = torch.tensor((0.0, 0.0, 1.0), device=self.device)
        tip = floor + self.cfg.stow_tip_height * up
        top = tip + self.cfg.geometry.brush_length * up
        self._set_targets_w(env_ids, top, tip)

    def _resample_carry(self, env_ids: torch.Tensor):
        root_pos = self.robot.data.root_pos_w.torch[env_ids]
        limits = self.robot.data.soft_joint_pos_limits.torch[0, self.arm_ids]
        table_top = self._env.scene.env_origins[env_ids, 2] + self.cfg.geometry.table_top
        if self.cfg.mission is None:
            region = tip_height = None
            # episodes of the near-start banks: the target is a small move away from the current pose
            near = self._from_banks(env_ids, self.cfg.near_start_banks)
            # episodes of the paint banks: the first target is in the paint, the next ones above it
            paint = self._from_banks(env_ids, self.cfg.paint_banks)
            dip = paint & (self.targets_left[env_ids] == self.cfg.carry_targets - 1)
        else:
            # target of the mission step: over a region of the table, in the paint or above it
            steps = self.mission_step[env_ids]
            kind = self._step_targets[steps, self._step_counts[steps] - 1 - self.targets_left[env_ids]]
            region = torch.where(kind < CARRY_TARGETS.index("paint"), kind, -1)
            tip_height = self._step_heights[steps]
            near = torch.zeros_like(kind, dtype=torch.bool)
            paint = kind >= CARRY_TARGETS.index("paint")
            dip = kind == CARRY_TARGETS.index("paint")
        tip, axis = sample_carry_targets(
            root_pos,
            self.sheet.data.root_link_pos_w.torch[env_ids, :2],
            self.palette.data.root_link_pos_w.torch[env_ids, :2],
            self.jar.data.root_link_pos_w.torch[env_ids, :2],
            self.cfg,
            table_top,
            limits,
            region,
            tip_height,
        )

        if near.any():
            top_now, tip_now = self.from_base(self.tracked_points_b())[env_ids[near]].unbind(dim=1)
            axis_now = torch.nn.functional.normalize(top_now - tip_now, dim=-1)
            tip[near], axis[near] = sample_near_targets(tip_now, axis_now, root_pos[near], self.cfg, limits)

        self.in_paint[env_ids] = dip
        if paint.any():
            paint_w = self.paint_pos_w()[env_ids[paint]]
            tip[paint], axis[paint] = sample_paint_targets(paint_w, dip[paint], root_pos[paint], self.cfg, limits)

        self._set_targets_w(env_ids, tip + self.cfg.geometry.brush_length * axis, tip)

    def _bank_term(self) -> MultiResetManager | None:
        """Reset term restoring the banked starts, ``None`` when the task has none."""
        if self.cfg.bank_term not in self._env.event_manager.active_terms.get("reset", []):
            return None
        return self._env.event_manager.get_term_cfg(self.cfg.bank_term).func

    def _from_banks(self, env_ids: torch.Tensor, names: list[str]) -> torch.Tensor:
        """Whether each environment restarted from one of the reset banks ``names`` (``<maneuver>/<bank>``)."""
        drawn = torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
        banks = self._bank_term()
        if banks is None:
            return drawn
        for name in names:
            if name in banks.bank_names:
                drawn |= banks.bank_ids[env_ids] == banks.bank_names.index(name)
        return drawn

    def _set_targets_w(self, env_ids: torch.Tensor, top_w: torch.Tensor, tip_w: torch.Tensor):
        root_pos = self.robot.data.root_pos_w.torch[env_ids]
        self.targets_b[env_ids, 0] = top_w - root_pos
        self.targets_b[env_ids, 1] = tip_w - root_pos

    def _update_command(self):
        started = self._env.episode_length_buf > 0
        self.was_open = self.gripper_open() & started
        # target reached with more to come in the step: draw the next one; last target of a mission step reached:
        # start the next step
        reached = self.reached()
        next_target = (reached & (self.targets_left > 0)).nonzero().flatten()
        next_step = (reached & (self.targets_left == 0) & (self.steps_left() > 0)).nonzero().flatten()
        if len(next_target) > 0:
            self.dipped[next_target] |= self.in_paint[next_target]
            self.success_counter[next_target] = 0
            self.targets_left[next_target] -= 1
            self._resample_carry(next_target)
        if len(next_step) > 0:
            self._start_step(next_step, self.mission_step[next_step] + 1)

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "top_visualizer"):
                self.top_visualizer = VisualizationMarkers(self.cfg.top_visualizer_cfg)
                self.tip_visualizer = VisualizationMarkers(self.cfg.tip_visualizer_cfg)
            self.top_visualizer.set_visibility(True)
            self.tip_visualizer.set_visibility(True)
        elif hasattr(self, "top_visualizer"):
            self.top_visualizer.set_visibility(False)
            self.tip_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        environment_ids = self._env.scene._ALL_INDICES
        top_w, tip_w = self.from_base(self.target_points_b()).unbind(dim=1)
        self.top_visualizer.visualize(top_w, environment_ids=environment_ids)
        self.tip_visualizer.visualize(tip_w, environment_ids=environment_ids)
