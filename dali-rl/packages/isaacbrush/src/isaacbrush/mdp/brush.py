"""Brush and hand geometry shared by the brush tasks: the two points of the brush, the standard grasp, and the
reading of both from the simulation.

The brush is described by two points on its axis, its top (handle end) and its tip (bristle end). The standard grasp
is the pose the brush has in the hand when the jaws clamp it across their pads.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import combine_frame_transforms, quat_apply, quat_from_angle_axis

if TYPE_CHECKING:
    from isaaclab.assets import Articulation, RigidObject

    from .maneuver_cfg import BrushGeometryCfg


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


class BrushReader:
    """Reads the hand and the brush of a command term from the simulation.

    The term provides ``robot``, ``brush``, ``hand_id`` (index of the hand body), ``num_envs`` and a configuration
    with a ``geometry`` field.
    """

    robot: Articulation
    brush: RigidObject
    hand_id: int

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

    def grasp_gap(self) -> torch.Tensor:
        """Mean distance of the brush top and tip to their standard-grasp position, shape (N,) [m]."""
        return torch.linalg.norm(self.grasp_points_b() - self.brush_points_b(), dim=-1).mean(dim=1)
