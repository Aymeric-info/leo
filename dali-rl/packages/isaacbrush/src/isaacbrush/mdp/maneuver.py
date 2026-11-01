"""Maneuver command of the brush tasks: where the brush top and tip must go, whether the brush is held, success.

The brush is described by two points, its top (handle end) and its tip (bristle end), both on its axis. Every
target and every offset is about these two points. The command keeps the targets in the base frame, which has the
world axes and its origin at the root of the arm:

- ``grasp``: the points' positions in the standard grasp of the current hand, so the target follows the hand;
- ``carry``: tip at a point B drawn above the sheet, the palette or the jar, top along a direction near vertical;
- ``stow``: tip just above the jar floor center, top straight above it.

It also tracks the success metric: both points within their radius of the target and the held flag at its final
value for a number of consecutive control steps. Success is sticky over the episode and never ends it.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers
from isaaclab.utils.math import combine_frame_transforms, quat_apply, quat_from_angle_axis, sample_uniform

from .maneuver_cfg import MANEUVERS

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject
    from isaaclab.envs import ManagerBasedRLEnv

    from .maneuver_cfg import BrushGeometryCfg, ManeuverCommandCfg

SHOULDER = (0.04, 0.01, 0.149)
"""Shoulder lift joint at the zero pan angle, in the base frame [m]."""


def brush_points(pos: torch.Tensor, quat: torch.Tensor, length: float) -> torch.Tensor:
    """Top and tip of a brush whose axis is its frame's z axis, top toward +z, shape (N, 2, 3)."""
    half = quat_apply(quat, torch.tensor((0.0, 0.0, length / 2), device=pos.device).expand(pos.shape[0], 3))
    return torch.stack((pos + half, pos - half), dim=1)


def hand_vector(hand_quat: torch.Tensor, vector: tuple[float, float, float]) -> torch.Tensor:
    """A vector fixed in the hand body frame, expressed in the frame of the hand orientation, shape (N, 3)."""
    return quat_apply(hand_quat, torch.tensor(vector, device=hand_quat.device).expand(hand_quat.shape[0], 3))


def pads_position(hand_pos: torch.Tensor, hand_quat: torch.Tensor, geometry: BrushGeometryCfg) -> torch.Tensor:
    """Center between the jaw pads of a hand, shape (N, 3)."""
    return hand_pos + hand_vector(hand_quat, geometry.grasp_point)


def standard_grasp_points(hand_pos: torch.Tensor, hand_quat: torch.Tensor, geometry: BrushGeometryCfg) -> torch.Tensor:
    """Top and tip of a brush held in the standard grasp of a hand, shape (N, 2, 3).

    The brush axis is the grasp axis of the hand, the pads clamp it ``grasp_from_top`` below the top, and the tip
    sticks out on the other side.
    """
    axis = hand_vector(hand_quat, geometry.grasp_axis)
    pads = pads_position(hand_pos, hand_quat, geometry)
    top = pads + geometry.grasp_from_top * axis
    tip = pads - (geometry.brush_length - geometry.grasp_from_top) * axis
    return torch.stack((top, tip), dim=1)


def standard_grasp_brush_pose(
    hand_pos: torch.Tensor, hand_quat: torch.Tensor, geometry: BrushGeometryCfg
) -> tuple[torch.Tensor, torch.Tensor]:
    """Brush frame pose in the standard grasp of a hand: center between top and tip, brush +z toward the top."""
    top, tip = standard_grasp_points(hand_pos, hand_quat, geometry).unbind(dim=1)
    # rotation taking the brush +z onto the grasp axis, in the hand body frame
    z_axis = torch.tensor((0.0, 0.0, 1.0), device=hand_pos.device)
    grasp_axis = torch.tensor(geometry.grasp_axis, device=hand_pos.device)
    rotation_axis = torch.cross(z_axis, grasp_axis, dim=0)
    if rotation_axis.norm() < 1e-6:
        rotation_axis = torch.tensor((1.0, 0.0, 0.0), device=hand_pos.device)
    angle = torch.atan2(torch.cross(z_axis, grasp_axis, dim=0).norm(), z_axis @ grasp_axis)
    local = quat_from_angle_axis(angle[None], rotation_axis[None] / rotation_axis.norm()).expand(hand_pos.shape[0], 4)
    _, quat = combine_frame_transforms(hand_pos, hand_quat, torch.zeros_like(hand_pos), local)
    return (top + tip) / 2, quat


def sample_carry_targets(
    shoulder: torch.Tensor,
    sheet_xy: torch.Tensor,
    palette_xy: torch.Tensor,
    jar_xy: torch.Tensor,
    cfg: ManeuverCommandCfg,
    table_top: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw carry targets in the world frame: tip position and unit tip-to-top direction, each of shape (N, 3).

    Each environment draws ``carry_candidates`` targets over the sheet, the palette or the jar (one of the three
    at random) and keeps the first whose standard-grasp pads lie within ``carry_max_reach`` of the shoulder.

    Args:
        shoulder: Shoulder joint position, shape (N, 3) [m].
        sheet_xy: Sheet center, shape (N, 2) [m].
        palette_xy: Palette center, shape (N, 2) [m].
        jar_xy: Jar center, shape (N, 2) [m].
        cfg: Command configuration.
        table_top: Table top height, shape (N,) [m].
    """
    num, device = shoulder.shape[0], shoulder.device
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
    region = torch.randint(0, 3, (num, candidates), device=device)
    rows = torch.arange(num, device=device)[:, None]
    xy = centers[rows, region] + (2 * torch.rand(num, candidates, 2, device=device) - 1) * half[region]

    # tip height above the table, kept above the jar rim over the jar
    low = torch.full((num, candidates), cfg.carry_tip_height[0], device=device)
    low = torch.where(region == 2, max(cfg.carry_tip_height[0], geometry.jar_height + cfg.carry_jar_clearance), low)
    high = torch.full_like(low, cfg.carry_tip_height[1])
    z = table_top[:, None] + low + torch.rand_like(low) * (high - low)
    tip = torch.cat((xy, z.unsqueeze(-1)), dim=-1)

    # direction uniform over the cap of directions within the largest tilt
    cos_tilt = 1.0 - torch.rand(num, candidates, device=device) * (1.0 - math.cos(cfg.carry_max_tilt))
    sin_tilt = (1.0 - cos_tilt**2).clamp(min=0.0).sqrt()
    heading = sample_uniform(-torch.pi, torch.pi, (num, candidates), device=device)
    axis = torch.stack((sin_tilt * heading.cos(), sin_tilt * heading.sin(), cos_tilt), dim=-1)

    # pads position of the standard grasp of a brush at that target
    pads = tip + (geometry.brush_length - geometry.grasp_from_top) * axis
    reachable = torch.linalg.norm(pads - shoulder[:, None, :], dim=-1) <= cfg.carry_max_reach
    first = torch.where(reachable.any(dim=1), reachable.float().argmax(dim=1), torch.zeros_like(rows[:, 0]))
    return tip[rows[:, 0], first], axis[rows[:, 0], first]


class ManeuverCommand(CommandTerm):
    """Targets of the brush top and tip in the base frame, with the held flag and the success metric.

    The command buffer has shape ``(num_envs, 6)``: top target then tip target. The metrics are the mean distance
    of the two points to their target (``distance``), the sticky success flag (``success``) and the held flag
    (``hold``), all taken at the end of the episode.
    """

    cfg: ManeuverCommandCfg

    def __init__(self, cfg: ManeuverCommandCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        if cfg.maneuver not in MANEUVERS:
            raise ValueError(f"Unknown maneuver '{cfg.maneuver}', expected one of {MANEUVERS}.")
        self.maneuver_index = MANEUVERS.index(cfg.maneuver)
        self.robot: Articulation = env.scene[cfg.robot_name]
        self.brush: RigidObject = env.scene[cfg.brush_name]
        self.jar: RigidObject = env.scene[cfg.jar_name]
        self.sheet: RigidObject = env.scene[cfg.sheet_name]
        self.palette: RigidObject = env.scene[cfg.palette_name]
        self.hand_id = self.robot.find_bodies(cfg.hand_body)[0][0]

        # top and tip targets in the base frame
        self.targets_b = torch.zeros(self.num_envs, 2, 3, device=self.device)
        # one-hot of the maneuver
        self.one_hot = torch.zeros(self.num_envs, len(MANEUVERS), device=self.device)
        self.one_hot[:, self.maneuver_index] = 1.0
        # consecutive control steps meeting the success condition, and the sticky success flag
        self.success_counter = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.succeeded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        self.metrics["distance"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["success"] = torch.zeros(self.num_envs, device=self.device)
        self.metrics["hold"] = torch.zeros(self.num_envs, device=self.device)

    def __str__(self) -> str:
        return f"ManeuverCommand: {self.cfg.maneuver}"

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

    def to_base(self, pos_w: torch.Tensor) -> torch.Tensor:
        """World positions of shape (N, ..., 3) expressed in the base frame."""
        root_pos = self.robot.data.root_pos_w.torch.reshape(self.num_envs, *([1] * (pos_w.ndim - 2)), 3)
        return pos_w - root_pos

    def from_base(self, pos_b: torch.Tensor) -> torch.Tensor:
        """Base frame positions of shape (N, ..., 3) expressed in the world frame."""
        root_pos = self.robot.data.root_pos_w.torch.reshape(self.num_envs, *([1] * (pos_b.ndim - 2)), 3)
        return pos_b + root_pos

    def hand_pose_w(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Hand body frame position and orientation in the world frame."""
        return (
            self.robot.data.body_link_pos_w.torch[:, self.hand_id],
            self.robot.data.body_link_quat_w.torch[:, self.hand_id],
        )

    def pads_pos_w(self) -> torch.Tensor:
        """Center between the jaw pads in the world frame, shape (N, 3)."""
        return pads_position(*self.hand_pose_w(), self.cfg.geometry)

    def pads_lin_vel_w(self) -> torch.Tensor:
        """Linear velocity of the center between the finger pads in the world frame, shape (N, 3)."""
        hand_pos, _ = self.hand_pose_w()
        lin_vel = self.robot.data.body_link_lin_vel_w.torch[:, self.hand_id]
        ang_vel = self.robot.data.body_link_ang_vel_w.torch[:, self.hand_id]
        return lin_vel + torch.cross(ang_vel, self.pads_pos_w() - hand_pos, dim=-1)

    def brush_points_w(self) -> torch.Tensor:
        """Current top and tip of the brush in the world frame, shape (N, 2, 3)."""
        return brush_points(
            self.brush.data.root_link_pos_w.torch, self.brush.data.root_link_quat_w.torch, self.cfg.geometry.brush_length
        )

    def brush_points_b(self) -> torch.Tensor:
        """Current top and tip of the brush in the base frame, shape (N, 2, 3)."""
        return self.to_base(self.brush_points_w())

    def grasp_points_b(self) -> torch.Tensor:
        """Top and tip in the standard grasp of the current hand, in the base frame, shape (N, 2, 3)."""
        return self.to_base(standard_grasp_points(*self.hand_pose_w(), self.cfg.geometry))

    def finger_forces(self) -> torch.Tensor:
        """Normal contact force of the brush on each jaw, shape (N, 2) [N]."""
        forces = [
            self._env.scene.sensors[name].data.normal_force_matrix_w.torch.view(self.num_envs, 3)
            for name in self.cfg.finger_sensors
        ]
        return torch.linalg.norm(torch.stack(forces, dim=1), dim=-1)

    def brush_held(self) -> torch.Tensor:
        """Whether both jaws press on the brush, shape (N,)."""
        return (self.finger_forces() > self.cfg.hold_force).all(dim=1)

    def target_points_b(self) -> torch.Tensor:
        """Top and tip targets in the base frame, shape (N, 2, 3)."""
        if self.cfg.maneuver == "grasp":
            return self.grasp_points_b()
        return self.targets_b

    def target_offset_b(self) -> torch.Tensor:
        """Target minus current position of the top and the tip, in the base frame, shape (N, 2, 3)."""
        return self.target_points_b() - self.brush_points_b()

    def hold_command(self) -> torch.Tensor:
        """Whether the brush must be held (1) or released (0), shape (N,).

        Stow asks for the release once the tip is within :attr:`ManeuverCommandCfg.release_radius` of its target.
        """
        if self.cfg.maneuver != "stow":
            return torch.ones(self.num_envs, device=self.device)
        tip_distance = torch.linalg.norm(self.target_offset_b()[:, 1], dim=-1)
        return (tip_distance > self.cfg.release_radius).float()

    def jar_points_w(self) -> torch.Tensor:
        """Center of the jar opening and of its inner floor in the world frame, shape (N, 2, 3)."""
        root = self.jar.data.root_link_pos_w.torch
        geometry = self.cfg.geometry
        up = torch.tensor((0.0, 0.0, 1.0), device=self.device)
        return torch.stack((root + geometry.jar_height * up, root + geometry.jar_floor * up), dim=1)

    """
    Implementation specific functions.
    """

    def _update_metrics(self):
        offset = torch.linalg.norm(self.target_offset_b(), dim=-1)
        held = self.brush_held()
        radius = torch.tensor(self.cfg.success_radius, device=self.device)
        success_now = (offset < radius).all(dim=1) & (held == self.cfg.success_hold)
        self.success_counter = torch.where(success_now, self.success_counter + 1, torch.zeros_like(self.success_counter))
        self.succeeded |= self.success_counter >= self.cfg.success_steps
        self.metrics["distance"][:] = offset.mean(dim=1)
        self.metrics["success"][:] = self.succeeded.float()
        self.metrics["hold"][:] = held.float()

    def _resample_command(self, env_ids: Sequence[int] | torch.Tensor):
        env_ids = self._env.scene._ALL_INDICES[env_ids]
        self.success_counter[env_ids] = 0
        self.succeeded[env_ids] = False
        if self.cfg.maneuver == "carry":
            self._resample_carry(env_ids)
        elif self.cfg.maneuver == "stow":
            self._resample_stow(env_ids)

    def _resample_stow(self, env_ids: torch.Tensor):
        floor = self.jar_points_w()[env_ids, 1]
        up = torch.tensor((0.0, 0.0, 1.0), device=self.device)
        tip = floor + self.cfg.stow_tip_height * up
        top = tip + self.cfg.geometry.brush_length * up
        self._set_targets_w(env_ids, top, tip)

    def _resample_carry(self, env_ids: torch.Tensor):
        shoulder = self.robot.data.root_pos_w.torch[env_ids] + torch.tensor(SHOULDER, device=self.device)
        table_top = self._env.scene.env_origins[env_ids, 2] + self.cfg.geometry.table_top
        tip, axis = sample_carry_targets(
            shoulder,
            self.sheet.data.root_link_pos_w.torch[env_ids, :2],
            self.palette.data.root_link_pos_w.torch[env_ids, :2],
            self.jar.data.root_link_pos_w.torch[env_ids, :2],
            self.cfg,
            table_top,
        )

        # starts drawn next to their target: the target is a small move away from the starting brush pose
        near = self._near_start(env_ids)
        if near.any():
            ids = env_ids[near]
            top_now, tip_now = self.brush_points_w()[ids].unbind(dim=1)
            pos_noise, tilt_noise = self.cfg.near_start_noise
            axis_now = torch.nn.functional.normalize(top_now - tip_now, dim=-1)
            tip[near] = tip_now + (2 * torch.rand_like(tip_now) - 1) * pos_noise
            axis[near] = torch.nn.functional.normalize(axis_now + (2 * torch.rand_like(axis_now) - 1) * tilt_noise, dim=-1)

        self._set_targets_w(env_ids, tip + self.cfg.geometry.brush_length * axis, tip)

    def _near_start(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Whether each environment restarted from one of :attr:`ManeuverCommandCfg.near_start_banks`."""
        near = torch.zeros(len(env_ids), dtype=torch.bool, device=self.device)
        if not self.cfg.near_start_banks or self.cfg.bank_term not in self._env.event_manager.active_terms.get(
            "reset", []
        ):
            return near
        banks = self._env.event_manager.get_term_cfg(self.cfg.bank_term).func
        for name in self.cfg.near_start_banks:
            near |= banks.bank_ids[env_ids] == banks.bank_names.index(name)
        return near

    def _set_targets_w(self, env_ids: torch.Tensor, top_w: torch.Tensor, tip_w: torch.Tensor):
        root_pos = self.robot.data.root_pos_w.torch[env_ids]
        self.targets_b[env_ids, 0] = top_w - root_pos
        self.targets_b[env_ids, 1] = tip_w - root_pos

    def _update_command(self):
        pass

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
