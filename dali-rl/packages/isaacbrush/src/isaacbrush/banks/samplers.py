"""Candidate start states of the reset banks, one sampler per bank, written straight into the simulation.

Every sampler starts from a scene whose props are laid out and whose brush has settled in its jar. It places the
hand (by inverse kinematics on the center between the jaw pads and the brush axis direction) and, for the held
banks, the brush in the standard grasp of the hand with some noise and the jaws already closed on it. It returns
the gripper command to hold during validation and whether each candidate passed the geometric checks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_apply, quat_from_angle_axis, quat_mul, sample_uniform

from leo.brush import scene

from .. import kinematics
from ..mdp.maneuver import brush_points, sample_carry_targets, standard_grasp_brush_pose

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from ..mdp.maneuver import ManeuverCommand


@dataclass
class BankSettings:
    """Ranges of the candidate states."""

    brush_radius: float
    """Radius of the brush handle [m]."""

    jar_inner_radius: float
    """Inner apothem of the jar wall [m]."""

    palette_top: float
    """Height of the paint dabs above the table [m]."""

    hold_angle: float
    """Moving jaw position when it touches the brush in the standard grasp [rad]."""

    closed_angle: float
    """Moving jaw position of the closed gripper without the brush [rad]."""

    ready_pose: tuple[float, ...]
    """Arm joint positions of the parking pose and center of the inverse kinematics seeds [rad]."""

    open_angle: float = 1.0
    """Moving jaw position of the open gripper [rad]."""

    closed_share: float = 0.5
    """Share of the empty-hand candidates whose gripper is closed."""

    pads_box: tuple[tuple[float, float], tuple[float, float]] = ((0.08, 0.40), (-0.30, 0.30))
    """Range of the pads center x and y in the base frame [m]."""

    free_hand_height: tuple[float, float] = (0.05, 0.30)
    """Range of the pads height above the table for a hand without the brush [m]."""

    held_hand_height: tuple[float, float] = (0.17, 0.36)
    """Range of the pads height above the table for a hand holding the brush [m]."""

    max_hand_tilt: float = math.radians(60.0)
    """Largest angle of the grasp axis from vertical for a hand without the brush [rad]."""

    max_held_tilt: float = math.radians(45.0)
    """Largest angle of the grasp axis from vertical for a hand holding the brush [rad]."""

    grasp_slide: tuple[float, float] = (-0.01, 0.01)
    """Range of the shift of the brush along its axis from the standard grasp, positive toward its top [m]."""

    grasp_tilt: float = math.radians(10.0)
    """Largest tilt of the brush from the standard grasp, about the pads center [rad]."""

    near_grasp_offset: tuple[float, float, float] = (0.02, -0.01, 0.04)
    """Lateral offset, then lowest and highest offset toward the base, of an open hand near the grasp [m]."""

    near_grasp_closed_offset: tuple[float, float] = (0.05, 0.09)
    """Lowest and highest offset along the brush axis of a closed hand near the grasp, pads above the brush top [m]."""

    near_grasp_tilt: float = math.radians(15.0)
    """Largest tilt of the grasp axis of a hand near the grasp [rad]."""

    in_jar_noise: tuple[float, float] = (0.003, math.radians(3.0))
    """Position [m] and axis tilt [rad] noise of the hand grasping the brush in its jar."""

    above_jar: tuple[float, float, float] = (0.01, 0.01, 0.08)
    """Horizontal offset of the tip from the jar axis, lowest and highest tip height above the rim [m]."""

    above_jar_tilt: float = math.radians(15.0)
    """Largest tilt of the brush axis over the jar [rad]."""

    in_jar: tuple[float, float, float] = (0.005, 0.02, 0.09)
    """Horizontal offset of the tip from the jar axis, lowest and highest tip height above the jar floor [m]."""

    in_jar_tilt: float = math.radians(4.0)
    """Largest tilt of the brush axis partly in the jar [rad]."""

    above_paint: tuple[float, float, float] = (0.01, 0.01, 0.04)
    """Horizontal offset of the tip from the paint dab center, lowest and highest tip height above the board [m]."""

    above_paint_tilt: float = math.radians(15.0)
    """Largest tilt of the brush axis over the paint [rad]."""

    ik_margin: float = 0.05
    """Distance kept from the joint limits by the inverse kinematics [rad]."""

    ik_tolerance: tuple[float, float] = (0.003, 0.03)
    """Largest position [m] and axis [rad] error of an accepted inverse kinematics solution."""


def random_tilt(num: int, max_angle: float, device: str) -> torch.Tensor:
    """Rotations about a random horizontal axis by an angle uniform over the cap of directions, (x, y, z, w)."""
    cos_angle = 1.0 - torch.rand(num, device=device) * (1.0 - math.cos(max_angle))
    heading = sample_uniform(-math.pi, math.pi, (num,), device=device)
    axis = torch.stack((heading.cos(), heading.sin(), torch.zeros_like(heading)), dim=-1)
    return quat_from_angle_axis(cos_angle.clamp(-1.0, 1.0).acos(), axis)


def random_rotation(num: int, max_angle: float, device: str) -> torch.Tensor:
    """Rotations about a uniformly random axis by an angle uniform in [0, max_angle], (x, y, z, w)."""
    axis = torch.nn.functional.normalize(torch.randn(num, 3, device=device), dim=-1)
    return quat_from_angle_axis(torch.rand(num, device=device) * max_angle, axis)


def yaw(num: int, device: str) -> torch.Tensor:
    """Rotations about z by a uniform angle, (x, y, z, w)."""
    angle = sample_uniform(-math.pi, math.pi, (num,), device=device)
    return quat_from_angle_axis(angle, torch.tensor((0.0, 0.0, 1.0), device=device).expand(num, 3))


class BankSampler:
    """Places the hand and the brush of candidate start states; methods named after the banks."""

    def __init__(self, env: ManagerBasedRLEnv, settings: BankSettings, command_name: str = "maneuver"):
        self.env = env
        self.settings = settings
        self.command: ManeuverCommand = env.command_manager.get_term(command_name)
        self.geometry = self.command.cfg.geometry
        self.robot = self.command.robot
        self.brush = self.command.brush
        self.device = env.device
        self.num = env.num_envs
        self.arm_ids = self.robot.find_joints(list(scene.ARM_JOINTS), preserve_order=True)[0]
        self.gripper_id = self.robot.find_joints(scene.GRIPPER_JOINT)[0]
        limits = self.robot.data.soft_joint_pos_limits.torch[0, self.arm_ids].cpu()
        self.ik_limits = torch.stack((limits[:, 0] + settings.ik_margin, limits[:, 1] - settings.ik_margin), dim=-1)
        self.grasp_point = torch.tensor(self.geometry.grasp_point)
        self.grasp_axis = torch.tensor(self.geometry.grasp_axis)
        self.ready = torch.tensor(settings.ready_pose)
        self.table_top = env.scene.env_origins[:, 2] + self.geometry.table_top
        self.up = torch.tensor((0.0, 0.0, 1.0), device=self.device).expand(self.num, 3)

    """
    Writers.
    """

    def place_hand(self, pads_w: torch.Tensor, axis_w: torch.Tensor, gripper: float | torch.Tensor) -> torch.Tensor:
        """Solve the arm for a pads position and grasp axis, write it with the jaw opening; IK success."""
        pads_b = self.command.to_base(pads_w)
        seed = self.ready.expand(self.num, len(self.ready)) + 0.3 * torch.randn(self.num, len(self.ready))
        seed = torch.clamp(seed, self.ik_limits[:, 0], self.ik_limits[:, 1])
        q, pos_error, axis_error = kinematics.inverse_kinematics(
            pads_b.cpu(), axis_w.cpu(), seed, self.ik_limits, self.grasp_point, self.grasp_axis
        )
        joint_pos = self.robot.data.joint_pos.torch.clone()
        joint_pos[:, self.arm_ids] = q.to(self.device)
        joint_pos[:, self.gripper_id] = torch.as_tensor(gripper, device=self.device).reshape(-1, 1).float()
        self.write_joints(joint_pos)
        tolerance = self.settings.ik_tolerance
        return ((pos_error < tolerance[0]) & (axis_error < tolerance[1])).to(self.device)

    def write_joints(self, joint_pos: torch.Tensor):
        """Write joint positions at rest and hold them with the position targets."""
        self.robot.write_joint_state_to_sim_index(position=joint_pos, velocity=torch.zeros_like(joint_pos))
        self.robot.set_joint_position_target_index(target=joint_pos)

    def park(self):
        """Arm in the parking pose, gripper open."""
        joint_pos = self.robot.data.joint_pos.torch.clone()
        joint_pos[:, self.arm_ids] = self.ready.to(self.device)
        joint_pos[:, self.gripper_id] = self.settings.open_angle
        self.write_joints(joint_pos)

    def place_brush(self, pos_w: torch.Tensor, quat_w: torch.Tensor):
        self.brush.write_root_pose_to_sim_index(root_pose=torch.cat((pos_w, quat_w), dim=-1))
        self.brush.write_root_velocity_to_sim_index(root_velocity=torch.zeros(self.num, 6, device=self.device))

    """
    Poses.
    """

    def free_hand(self, height: tuple[float, float], max_tilt: float) -> tuple[torch.Tensor, torch.Tensor]:
        """Pads position anywhere in the workspace box and grasp axis within a tilt of vertical, world frame."""
        box = self.settings.pads_box
        pads_b = torch.stack(
            (
                sample_uniform(*box[0], (self.num,), device=self.device),
                sample_uniform(*box[1], (self.num,), device=self.device),
                torch.zeros(self.num, device=self.device),
            ),
            dim=-1,
        )
        pads_w = self.command.from_base(pads_b)
        pads_w[:, 2] = self.table_top + sample_uniform(*height, (self.num,), device=self.device)
        return pads_w, quat_apply(random_tilt(self.num, max_tilt, self.device), self.up)

    def empty_jaws(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Jaws of an empty hand, closed for a share of the candidates: closed flag, jaw angle, gripper command."""
        closed = torch.rand(self.num, device=self.device) < self.settings.closed_share
        angle = torch.where(closed, self.settings.closed_angle, self.settings.open_angle)
        return closed, angle, torch.where(closed, -1.0, 1.0)

    def hand_for_brush(self, pos_w: torch.Tensor, quat_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Pads position and grasp axis of the hand holding a brush pose in the standard grasp."""
        top, _ = brush_points(pos_w, quat_w, self.geometry.brush_length).unbind(dim=1)
        axis = quat_apply(quat_w, self.up)
        return top - self.geometry.grasp_from_top * axis, axis

    def noisy_grasp(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Brush pose in the standard grasp of the current hand, slid along and tilted about the pads center."""
        hand_pos, hand_quat = self.command.hand_pose_w()
        pos, quat = standard_grasp_brush_pose(hand_pos, hand_quat, self.geometry)
        pads = self.command.pads_pos_w()
        axis = quat_apply(quat, self.up)
        slide = sample_uniform(*self.settings.grasp_slide, (self.num, 1), device=self.device)
        tilt = random_rotation(self.num, self.settings.grasp_tilt, self.device)
        pos = pads + quat_apply(tilt, pos + slide * axis - pads)
        return pos, quat_mul(tilt, quat)

    def held(self, brush_pos: torch.Tensor, brush_quat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Hand holding a brush pose, then the brush in a noisy grasp of that hand; IK success and brush clear."""
        pads, axis = self.hand_for_brush(brush_pos, brush_quat)
        ok = self.place_hand(pads, axis, self.settings.hold_angle)
        pos, quat = self.noisy_grasp()
        self.place_brush(pos, quat)
        return ok & self.brush_clear(pos, quat)

    """
    Geometric checks of the brush against the props.
    """

    def brush_clear(self, pos_w: torch.Tensor, quat_w: torch.Tensor, margin: float = 0.003) -> torch.Tensor:
        """Whether a brush pose clears the table, the jar walls and floor, and the palette."""
        radius = self.settings.brush_radius
        length = self.geometry.brush_length
        steps = torch.linspace(-0.5, 0.5, 23, device=self.device)
        axis = quat_apply(quat_w, self.up)
        points = pos_w[:, None, :] + (length - 2 * radius) * steps[None, :, None] * axis[:, None, :]
        height = points[..., 2] - radius - self.table_top[:, None]

        jar = self.command.jar.data.root_link_pos_w.torch
        jar_distance = torch.linalg.norm(points[..., :2] - jar[:, None, :2], dim=-1)
        inside_jar = jar_distance < self.settings.jar_inner_radius - radius - margin
        near_jar = jar_distance < self.command.cfg.jar_radius + radius + margin
        below_rim = height < self.geometry.jar_height + margin
        jar_ok = ~(near_jar & below_rim) | inside_jar
        floor_ok = ~inside_jar | (height > self.geometry.jar_floor + margin)
        table_ok = inside_jar | (height > margin)

        palette = self.command.palette.data.root_link_pos_w.torch
        half = torch.tensor(self.command.cfg.palette_size, device=self.device) / 2 + radius
        over_palette = ((points[..., :2] - palette[:, None, :2]).abs() < half).all(dim=-1)
        palette_ok = ~over_palette | (height > self.settings.palette_top + margin)
        return (jar_ok & floor_ok & table_ok & palette_ok).all(dim=1)

    """
    Banks. Each returns the gripper command during validation (+1 open, -1 close) and the candidate validity.
    """

    def jar_hand_anywhere(self) -> tuple[torch.Tensor, torch.Tensor]:
        pads, axis = self.free_hand(self.settings.free_hand_height, self.settings.max_hand_tilt)
        closed, angle, gripper = self.empty_jaws()
        ok = self.place_hand(pads, axis, angle)
        return gripper, ok

    def jar_hand_near_grasp(self) -> tuple[torch.Tensor, torch.Tensor]:
        pads, axis = self.hand_for_brush(self.brush.data.root_link_pos_w.torch, self.brush.data.root_link_quat_w.torch)
        lateral, low, high = self.settings.near_grasp_offset
        closed_low, closed_high = self.settings.near_grasp_closed_offset
        closed, angle, gripper = self.empty_jaws()

        # open hand: slid sideways and pulled back toward the base; closed hand: lifted above the brush top
        horizontal = torch.tensor((1.0, 1.0, 0.0), device=self.device)
        toward_base = -torch.nn.functional.normalize(self.command.to_base(pads) * horizontal, dim=-1)
        pulled = sample_uniform(low, high, (self.num, 1), device=self.device) * toward_base
        sideways = sample_uniform(-lateral, lateral, (self.num, 3), device=self.device) * horizontal
        lifted = sample_uniform(closed_low, closed_high, (self.num, 1), device=self.device) * axis
        pads = pads + torch.where(closed[:, None], lifted, pulled + sideways)
        axis = quat_apply(random_rotation(self.num, self.settings.near_grasp_tilt, self.device), axis)
        ok = self.place_hand(pads, axis, angle)
        return gripper, ok

    def held_anywhere(self) -> tuple[torch.Tensor, torch.Tensor]:
        pads, axis = self.free_hand(self.settings.held_hand_height, self.settings.max_held_tilt)
        ok = self.place_hand(pads, axis, self.settings.hold_angle)
        pos, quat = self.noisy_grasp()
        self.place_brush(pos, quat)
        return -torch.ones(self.num, device=self.device), ok & self.brush_clear(pos, quat)

    def held_in_jar(self) -> tuple[torch.Tensor, torch.Tensor]:
        pads, axis = self.hand_for_brush(self.brush.data.root_link_pos_w.torch, self.brush.data.root_link_quat_w.torch)
        position_noise, tilt_noise = self.settings.in_jar_noise
        pads = pads + sample_uniform(-position_noise, position_noise, (self.num, 3), device=self.device)
        axis = quat_apply(random_rotation(self.num, tilt_noise, self.device), axis)
        ok = self.place_hand(pads, axis, self.settings.hold_angle)
        return -torch.ones(self.num, device=self.device), ok

    def held_near_target(self) -> tuple[torch.Tensor, torch.Tensor]:
        tip, axis = sample_carry_targets(
            self.robot.data.root_pos_w.torch,
            self.command.sheet.data.root_link_pos_w.torch[:, :2],
            self.command.palette.data.root_link_pos_w.torch[:, :2],
            self.command.jar.data.root_link_pos_w.torch[:, :2],
            self.command.cfg,
            self.table_top,
            self.robot.data.soft_joint_pos_limits.torch[0, self.arm_ids],
        )
        return -torch.ones(self.num, device=self.device), self.held(*self._brush_pose(tip, axis))

    def held_above_jar(self) -> tuple[torch.Tensor, torch.Tensor]:
        offset, low, high = self.settings.above_jar
        height = self.geometry.jar_height + sample_uniform(low, high, (self.num,), device=self.device)
        tip, axis = self._over(self._jar(), offset, height, self.settings.above_jar_tilt)
        return -torch.ones(self.num, device=self.device), self.held(*self._brush_pose(tip, axis))

    def held_partly_in_jar(self) -> tuple[torch.Tensor, torch.Tensor]:
        offset, low, high = self.settings.in_jar
        height = self.geometry.jar_floor + sample_uniform(low, high, (self.num,), device=self.device)
        tip, axis = self._over(self._jar(), offset, height, self.settings.in_jar_tilt)
        return -torch.ones(self.num, device=self.device), self.held(*self._brush_pose(tip, axis))

    def held_above_paint(self) -> tuple[torch.Tensor, torch.Tensor]:
        offset, low, high = self.settings.above_paint
        height = sample_uniform(low, high, (self.num,), device=self.device)
        tip, axis = self._over(self.command.paint_pos_w(), offset, height, self.settings.above_paint_tilt)
        return -torch.ones(self.num, device=self.device), self.held(*self._brush_pose(tip, axis))

    def _jar(self) -> torch.Tensor:
        """Jar root position in the world frame, shape (N, 3)."""
        return self.command.jar.data.root_link_pos_w.torch

    def _over(
        self, point: torch.Tensor, offset: float, height: torch.Tensor, max_tilt: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Tip position above a point and brush axis within a tilt of vertical, in the world frame."""
        tip = point + torch.stack(
            (
                sample_uniform(-offset, offset, (self.num,), device=self.device),
                sample_uniform(-offset, offset, (self.num,), device=self.device),
                height,
            ),
            dim=-1,
        )
        return tip, quat_apply(random_tilt(self.num, max_tilt, self.device), self.up)

    def _brush_pose(self, tip: torch.Tensor, axis: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Brush frame pose from its tip and its unit tip-to-top direction, random roll about the axis."""
        rotation_axis = torch.cross(self.up, axis, dim=-1)
        sin_angle = torch.linalg.norm(rotation_axis, dim=-1)
        angle = torch.atan2(sin_angle, (self.up * axis).sum(dim=-1))
        rotation_axis = torch.where(
            sin_angle[:, None] > 1e-6,
            rotation_axis / sin_angle.clamp(min=1e-6)[:, None],
            torch.tensor((1.0, 0.0, 0.0), device=self.device).expand(self.num, 3),
        )
        quat = quat_mul(quat_from_angle_axis(angle, rotation_axis), yaw(self.num, self.device))
        return tip + self.geometry.brush_length / 2 * axis, quat
