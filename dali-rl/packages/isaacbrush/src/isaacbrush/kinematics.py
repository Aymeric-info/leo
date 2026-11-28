"""Batched forward and inverse kinematics of the SO-101 arm, in its base frame, without the simulator.

The base frame has the world axes (x forward, z up) and its origin at the root of the articulation. The forward
kinematics chains the URDF joint origins of the five arm joints; the inverse kinematics is a damped least-squares
descent on a grasp point and a grasp axis fixed in the gripper body, which uses the five joints exactly: three for
the point, two for the axis direction.
"""

from __future__ import annotations

import functools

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


@functools.lru_cache(maxsize=None)
def _origin_transforms(dtype: torch.dtype, device: torch.device | str) -> torch.Tensor:
    """Joint origin transforms, shape (5, 4, 4); shared between calls, not to be written to."""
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


def _wrap(angle: torch.Tensor) -> torch.Tensor:
    """Angle brought back to [-pi, pi)."""
    return (angle + torch.pi) % (2 * torch.pi) - torch.pi


def _rotate(vector: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """Planar vector of shape (..., 2) turned counterclockwise by an angle of shape (...)."""
    cos, sin = angle.cos(), angle.sin()
    return torch.stack((cos * vector[..., 0] - sin * vector[..., 1], sin * vector[..., 0] + cos * vector[..., 1]), dim=-1)


def _angle(vector: torch.Tensor) -> torch.Tensor:
    """Polar angle of a planar vector of shape (..., 2)."""
    return torch.atan2(vector[..., 1], vector[..., 0])


def _planar_model(point: torch.Tensor, axis: torch.Tensor) -> dict[str, torch.Tensor]:
    """Geometry of the arm read from its zero pose, for the closed-form inverse kinematics.

    The shoulder pan turns a vertical plane about the base; the shoulder lift, elbow and wrist flex axes are
    parallel to the normal of that plane and move a three-link chain inside it; the wrist roll turns the grasp axis
    about a direction of the plane. Planar vectors are written along the horizontal direction of the plane, then up.
    """
    frames, link = joint_frames(torch.zeros(1, 5, dtype=torch.float64))
    frames, link = frames[0], link[0]
    origins, joint_axes = frames[:, :3, 3], frames[:, :3, 2]
    up = torch.tensor((0.0, 0.0, 1.0), dtype=torch.float64)
    normal = joint_axes[1]
    forward = torch.cross(up, normal, dim=0)

    def planar(vector: torch.Tensor) -> torch.Tensor:
        return torch.stack((vector @ forward, vector[2]))

    grasp_point = link[:3, 3] + link[:3, :3] @ point.double()
    hand = grasp_point - origins[3]
    tool = planar(grasp_point - origins[4])
    tool_side = torch.stack((-tool[1], tool[0])) / torch.linalg.norm(tool)
    # the grasp axis is cos(phase) * normal + sin(phase) * tool side, with phase = offset + sense * wrist roll
    quarter_roll = torch.tensor([[0.0, 0.0, 0.0, 0.0, torch.pi / 2]], dtype=torch.float64)
    rested = link[:3, :3] @ axis.double()
    rolled = joint_frames(quarter_roll)[1][0, :3, :3] @ axis.double()
    rested_phase = torch.atan2(planar(rested) @ tool_side, rested @ normal)
    rolled_phase = torch.atan2(planar(rolled) @ tool_side, rolled @ normal)

    # quantities that vanish for a planar arm whose grasp point is on the roll axis
    residuals = (
        joint_axes[0, :2].abs().max(),
        normal[2].abs(),
        (joint_axes[2] - normal).abs().max(),
        (joint_axes[3] - normal).abs().max(),
        ((origins[2] - origins[1]) @ normal).abs(),
        ((origins[3] - origins[2]) @ normal).abs(),
        ((grasp_point - origins[4]) @ normal).abs(),
        (planar(rested) @ tool).abs(),
    )
    if max(residuals) > 1e-4:
        raise ValueError("The closed-form inverse kinematics needs a planar arm and a grasp point on the roll axis.")
    return {
        "pan_origin": origins[0, :2],
        "pan_sense": joint_axes[0, 2].sign(),
        "reach_sense": ((grasp_point - origins[0]) @ forward).sign(),
        "forward_angle": _angle(forward[:2]),
        "shoulder": torch.stack(((origins[1] - origins[0]) @ forward, origins[1, 2])),
        "side_offset": (origins[1] - origins[0]) @ normal + hand @ normal,
        "upper_arm": planar(origins[2] - origins[1]),
        "forearm": planar(origins[3] - origins[2]),
        "hand": planar(hand),
        "tool_side": tool_side,
        "roll_offset": rested_phase,
        "roll_sense": _wrap(rolled_phase - rested_phase).sign(),
    }


def analytic_inverse_kinematics(
    point_target: torch.Tensor, axis_target: torch.Tensor, point: torch.Tensor, axis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every joint solution placing the grasp point at a position with the grasp axis along a direction, in closed form.

    The five joints are fixed by the point (3) and the axis direction (2) up to four branches: the two senses of the
    wrist roll and the two bends of the elbow. The arm reaching backward over its base is left out.

    Args:
        point_target: Target grasp point in the base frame, shape (N, 3) [m].
        axis_target: Target unit grasp axis, shape (N, 3).
        point: Grasp point in the gripper body frame, on the wrist roll axis, shape (3,) [m].
        axis: Unit grasp axis in the gripper body frame, perpendicular to the wrist roll axis, shape (3,).

    Returns:
        Joint positions wrapped to [-pi, pi), shape (N, 4, 5) [rad], and whether each branch exists, shape (N, 4).
    """
    dtype, device = point_target.dtype, point_target.device
    model = {name: value.to(dtype=dtype, device=device) for name, value in _planar_model(point, axis).items()}

    # shoulder pan: the grasp point lies in the arm plane, at a fixed side offset from the pan axis
    offset = point_target[:, :2] - model["pan_origin"]
    side = model["side_offset"]
    reach_squared = (offset**2).sum(dim=-1) - side**2
    reach = model["reach_sense"] * reach_squared.clamp(min=0.0).sqrt()
    forward = torch.nn.functional.normalize(
        torch.stack((reach * offset[:, 0] - side * offset[:, 1], side * offset[:, 0] + reach * offset[:, 1]), dim=-1),
        dim=-1,
    )
    normal = torch.stack((forward[:, 1], -forward[:, 0]), dim=-1)
    pan = model["pan_sense"] * _wrap(_angle(forward) - model["forward_angle"])

    # grasp axis split along the plane normal and inside the plane
    along_normal = (axis_target[:, :2] * normal).sum(dim=-1).clamp(-1.0, 1.0)
    in_plane = torch.stack(((axis_target[:, :2] * forward).sum(dim=-1), axis_target[:, 2]), dim=-1)
    wrist_target = torch.stack((reach, point_target[:, 2]), dim=-1) - model["shoulder"]
    upper, fore = torch.linalg.norm(model["upper_arm"]), torch.linalg.norm(model["forearm"])
    bend_offset = _angle(model["forearm"]) - _angle(model["upper_arm"])
    defined = (reach_squared > 0.0) & (torch.linalg.norm(in_plane, dim=-1) > 1e-6)

    solutions, exists = [], []
    for roll_branch in (1.0, -1.0):
        phase = roll_branch * along_normal.acos()
        roll = _wrap(model["roll_sense"] * (phase - model["roll_offset"]))
        # rotation of the hand in the plane, the sum of the shoulder lift, elbow and wrist flex angles
        pitch = _angle(roll_branch * in_plane) - _angle(model["tool_side"])
        wrist = wrist_target - _rotate(model["hand"], pitch)
        cos_bend = ((wrist**2).sum(dim=-1) - upper**2 - fore**2) / (2 * upper * fore)
        for elbow_branch in (1.0, -1.0):
            bend = elbow_branch * cos_bend.clamp(-1.0, 1.0).acos()
            lift = _angle(wrist) - _angle(model["upper_arm"]) - torch.atan2(fore * bend.sin(), upper + fore * bend.cos())
            elbow = bend - bend_offset
            flex = pitch - lift - elbow
            solutions.append(torch.stack((pan, _wrap(lift), _wrap(elbow), _wrap(flex), roll), dim=-1))
            exists.append(defined & (cos_bend.abs() <= 1.0))
    return torch.stack(solutions, dim=1), torch.stack(exists, dim=1)


def reachable(
    point_target: torch.Tensor,
    axis_target: torch.Tensor,
    limits: torch.Tensor,
    point: torch.Tensor,
    axis: torch.Tensor,
    margin: float = 0.0,
) -> torch.Tensor:
    """Whether the arm can place the grasp point at a position with the grasp axis along a direction, shape (N,).

    Args:
        point_target: Target grasp point in the base frame, shape (N, 3) [m].
        axis_target: Target unit grasp axis, shape (N, 3).
        limits: Joint position limits, shape (5, 2) or (N, 5, 2) [rad].
        point: Grasp point in the gripper body frame, shape (3,) [m].
        axis: Unit grasp axis in the gripper body frame, shape (3,).
        margin: Distance kept from the joint limits [rad].
    """
    q, exists = analytic_inverse_kinematics(point_target, axis_target, point, axis)
    limits = limits.to(q).expand(q.shape[0], 5, 2)[:, None]
    within = ((q >= limits[..., 0] + margin) & (q <= limits[..., 1] - margin)).all(dim=-1)
    return (exists & within).any(dim=1)
