"""Batched forward and inverse kinematics of the SO-101 arm, in its base frame, without the simulator.

The base frame has the world axes (x forward, z up) and its origin at the root of the articulation. The forward
kinematics chains the URDF joint origins of the five arm joints; the inverse kinematics is a damped least-squares
descent on a grasp point and a grasp axis fixed in the gripper body, which uses the five joints exactly: three for
the point, two for the axis direction.
"""

from __future__ import annotations

import torch

JOINT_ORIGINS = (
    # (x, y, z, roll, pitch, yaw) of each arm joint frame in the previous link frame, from the SO-101 URDF
    (0.0388353, -8.97657e-09, 0.0624, 3.14159, 4.18253e-17, -3.14159),
    (-0.0303992, -0.0182778, -0.0542, -1.5708, -1.5708, 0.0),
    (-0.11257, -0.028, 1.73763e-16, -3.63608e-16, 8.74301e-16, 1.5708),
    (-0.1349, 0.0052, 3.62355e-17, 4.02456e-15, 8.67362e-16, -1.5708),
    (5.55112e-17, -0.0611, 0.0181, 1.5708, 0.0486795, 3.14159),
)
"""Pose of each joint frame in its parent link frame [m, rad]; every joint turns about the z axis of its frame."""

BASE_LINK_IN_BASE = (-0.0157, 0.0208, 0.0325)
"""Position of the URDF base link origin in the base frame [m]."""

GRIPPER_BODY_YAW = 0.0486795
"""Rotation of the simulated gripper body frame about the z axis of the URDF gripper link frame [rad]."""


def rotation_from_rpy(roll: float, pitch: float, yaw: float) -> torch.Tensor:
    """Rotation matrix of fixed-axis roll, pitch, yaw angles (URDF convention), shape (3, 3)."""
    cr, sr = torch.cos(torch.tensor(roll)), torch.sin(torch.tensor(roll))
    cp, sp = torch.cos(torch.tensor(pitch)), torch.sin(torch.tensor(pitch))
    cy, sy = torch.cos(torch.tensor(yaw)), torch.sin(torch.tensor(yaw))
    return torch.stack(
        (
            torch.stack((cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr)),
            torch.stack((sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr)),
            torch.stack((-sp, cp * sr, cp * cr)),
        )
    )


def _origin_transforms(dtype: torch.dtype, device: torch.device | str) -> torch.Tensor:
    """Joint origin transforms, shape (5, 4, 4)."""
    transforms = torch.eye(4, dtype=dtype, device=device).repeat(len(JOINT_ORIGINS), 1, 1)
    for index, (x, y, z, roll, pitch, yaw) in enumerate(JOINT_ORIGINS):
        transforms[index, :3, :3] = rotation_from_rpy(roll, pitch, yaw).to(dtype=dtype, device=device)
        transforms[index, :3, 3] = torch.tensor((x, y, z), dtype=dtype, device=device)
    return transforms


def _rotation_z(angle: torch.Tensor) -> torch.Tensor:
    """Homogeneous rotation about z, batched over the angle, shape (..., 4, 4)."""
    cos, sin = angle.cos(), angle.sin()
    zero, one = torch.zeros_like(angle), torch.ones_like(angle)
    rows = ((cos, -sin, zero, zero), (sin, cos, zero, zero), (zero, zero, one, zero), (zero, zero, zero, one))
    return torch.stack([torch.stack(row, dim=-1) for row in rows], dim=-2)


def joint_frames(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Joint frames before their rotation and gripper link frame, in the base frame.

    Args:
        q: Arm joint positions, shape (N, 5) [rad].

    Returns:
        Joint frames (origin and z axis are the joint position and axis), shape (N, 5, 4, 4), and gripper body
        frame, shape (N, 4, 4).
    """
    origins = _origin_transforms(q.dtype, q.device)
    transform = torch.eye(4, dtype=q.dtype, device=q.device).expand(q.shape[0], 4, 4).clone()
    transform[:, :3, 3] = torch.tensor(BASE_LINK_IN_BASE, dtype=q.dtype, device=q.device)
    frames = []
    for index in range(len(JOINT_ORIGINS)):
        transform = transform @ origins[index]
        frames.append(transform)
        transform = transform @ _rotation_z(q[:, index])
    body_yaw = torch.tensor(GRIPPER_BODY_YAW, dtype=q.dtype, device=q.device)
    return torch.stack(frames, dim=1), transform @ _rotation_z(body_yaw)


def forward_kinematics(
    q: torch.Tensor, point: torch.Tensor, axis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Grasp point, grasp axis and gripper body rotation matrix in the base frame.

    Args:
        q: Arm joint positions, shape (N, 5) [rad].
        point: Grasp point in the gripper body frame, shape (3,) [m].
        axis: Unit grasp axis in the gripper body frame, shape (3,).
    """
    _, link = joint_frames(q)
    rotation = link[:, :3, :3]
    return link[:, :3, 3] + rotation @ point.to(q), rotation @ axis.to(q), rotation


def jacobian(q: torch.Tensor, point: torch.Tensor, axis: torch.Tensor) -> torch.Tensor:
    """Jacobian of the grasp point (rows 0-2) and of the grasp axis vector (rows 3-5), shape (N, 6, 5)."""
    frames, link = joint_frames(q)
    point_w = link[:, :3, 3] + link[:, :3, :3] @ point.to(q)
    axis_w = link[:, :3, :3] @ axis.to(q)
    joint_axes = frames[:, :, :3, 2]
    joint_pos = frames[:, :, :3, 3]
    linear = torch.cross(joint_axes, point_w[:, None, :] - joint_pos, dim=-1)
    angular = torch.cross(joint_axes, axis_w[:, None, :].expand_as(joint_axes), dim=-1)
    return torch.cat((linear, angular), dim=-1).transpose(1, 2)


def inverse_kinematics(
    point_target: torch.Tensor,
    axis_target: torch.Tensor,
    seed: torch.Tensor,
    limits: torch.Tensor,
    point: torch.Tensor,
    axis: torch.Tensor,
    iterations: int = 200,
    damping: float = 0.05,
    max_step: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Joint positions placing the grasp point at a position with the grasp axis along a direction.

    Args:
        point_target: Target grasp point, shape (N, 3) [m].
        axis_target: Target unit grasp axis, shape (N, 3).
        seed: Initial joint positions, shape (N, 5) [rad].
        limits: Joint position limits, shape (5, 2) or (N, 5, 2) [rad].
        point: Grasp point in the gripper body frame, shape (3,) [m].
        axis: Unit grasp axis in the gripper body frame, shape (3,).
        iterations: Number of descent steps.
        damping: Damping of the least-squares solve.
        max_step: Largest joint change per step [rad].

    Returns:
        Joint positions, position error norm [m] and axis error angle [rad].
    """
    q = seed.clone()
    eye = torch.eye(6, device=q.device, dtype=q.dtype)
    for _ in range(iterations):
        current_point, current_axis, _ = forward_kinematics(q, point, axis)
        error = torch.cat((point_target - current_point, axis_target - current_axis), dim=-1)
        jac = jacobian(q, point, axis)
        gram = jac @ jac.transpose(1, 2) + damping**2 * eye
        step = (jac.transpose(1, 2) @ torch.linalg.solve(gram, error.unsqueeze(-1))).squeeze(-1)
        q = torch.clamp(q + step.clamp(-max_step, max_step), limits[..., 0], limits[..., 1])
    current_point, current_axis, _ = forward_kinematics(q, point, axis)
    point_error = torch.linalg.norm(point_target - current_point, dim=-1)
    axis_error = torch.linalg.norm(torch.cross(current_axis, axis_target, dim=-1), dim=-1).clamp(max=1.0).asin()
    return q, point_error, axis_error
