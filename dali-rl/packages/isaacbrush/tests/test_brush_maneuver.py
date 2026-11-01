"""Checks, without the simulator, the arm kinematics, the standard grasp geometry and the carry targets of policy A."""

import math

import torch

from isaaclab.utils.math import quat_apply, quat_from_angle_axis, random_orientation

from isaacbrush.banks import kinematics
from isaacbrush.mdp.maneuver import (
    SHOULDER,
    brush_points,
    pads_position,
    sample_carry_targets,
    standard_grasp_brush_pose,
    standard_grasp_points,
)
from isaacbrush.tasks.so101 import maneuver_env_cfg as maneuver
from leo.brush import scene

NUM = 2048
GEOMETRY = maneuver.GEOMETRY
POINT = torch.tensor(GEOMETRY.grasp_point)
AXIS = torch.tensor(GEOMETRY.grasp_axis)
LIMITS = torch.tensor(
    [[-1.91986, 1.91986], [-1.74533, 1.74533], [-1.69, 1.69], [-1.65806, 1.65806], [-2.74385, 2.84121]]
)
READY = torch.tensor(maneuver.BANK_SETTINGS.ready_pose)


def test_forward_kinematics_zero_pose():
    _, link = kinematics.joint_frames(torch.zeros(1, 5))
    # position of the gripper body of the USD asset at the zero pose, in the base frame
    assert torch.allclose(link[0, :3, 3], torch.tensor([0.2775, 0.0206, 0.2669]), atol=1e-3)
    point, axis, _ = kinematics.forward_kinematics(torch.zeros(1, 5), POINT, AXIS)
    assert torch.allclose(axis.norm(dim=-1), torch.ones(1), atol=1e-6)
    assert torch.allclose((point - link[:, :3, 3]).norm(dim=-1), POINT.norm().expand(1), atol=1e-6)


def test_parking_pose_holds_the_grasp_axis_up_over_the_table():
    point, axis, _ = kinematics.forward_kinematics(READY[None], POINT, AXIS)
    assert axis[0, 2] > math.cos(math.radians(20.0))
    assert point[0, 2] - 0.03008 > 0.1


def test_jacobian_matches_finite_differences():
    torch.manual_seed(0)
    q = LIMITS[:, 0] + (LIMITS[:, 1] - LIMITS[:, 0]) * torch.rand(8, 5, dtype=torch.float64)
    jac = kinematics.jacobian(q, POINT.double(), AXIS.double())
    step = 1e-6
    for joint in range(5):
        delta = torch.zeros_like(q)
        delta[:, joint] = step
        high_point, high_axis, _ = kinematics.forward_kinematics(q + delta, POINT.double(), AXIS.double())
        low_point, low_axis, _ = kinematics.forward_kinematics(q - delta, POINT.double(), AXIS.double())
        assert torch.allclose((high_point - low_point) / (2 * step), jac[:, :3, joint], atol=1e-6)
        assert torch.allclose((high_axis - low_axis) / (2 * step), jac[:, 3:, joint], atol=1e-6)


def test_inverse_kinematics_recovers_reachable_poses():
    torch.manual_seed(0)
    seed = READY.expand(256, 5)
    target_q = (seed + 0.5 * (2 * torch.rand(256, 5) - 1)).clamp(0.9 * LIMITS[:, 0], 0.9 * LIMITS[:, 1])
    point, axis, _ = kinematics.forward_kinematics(target_q, POINT, AXIS)
    _, point_error, axis_error = kinematics.inverse_kinematics(point, axis, seed, LIMITS, POINT, AXIS)
    assert ((point_error < 0.003) & (axis_error < 0.03)).float().mean() > 0.95


def test_standard_grasp_geometry():
    hand_pos = torch.randn(NUM, 3)
    hand_quat = random_orientation(NUM, device="cpu")
    top, tip = standard_grasp_points(hand_pos, hand_quat, GEOMETRY).unbind(dim=1)
    pads = pads_position(hand_pos, hand_quat, GEOMETRY)
    axis = quat_apply(hand_quat, AXIS.expand(NUM, 3))
    assert torch.allclose(torch.linalg.norm(top - tip, dim=-1), torch.tensor(GEOMETRY.brush_length), atol=1e-5)
    assert torch.allclose(torch.linalg.norm(pads - top, dim=-1), torch.tensor(GEOMETRY.grasp_from_top), atol=1e-5)
    # top on the grasp axis side of the pads, tip on the other side
    assert ((top - pads) * axis).sum(dim=-1).min() > 0
    assert ((tip - pads) * axis).sum(dim=-1).max() < 0
    # the brush frame of the grasp yields the same points
    pos, quat = standard_grasp_brush_pose(hand_pos, hand_quat, GEOMETRY)
    assert torch.allclose(brush_points(pos, quat, GEOMETRY.brush_length), torch.stack((top, tip), dim=1), atol=1e-5)


def test_carry_targets_in_range():
    torch.manual_seed(0)
    cfg = maneuver.BrushCarryEnvCfg().commands.maneuver
    shoulder = (torch.tensor(SHOULDER) + torch.tensor([0.0, 0.0, scene.TABLE_TOP_Z + scene.ARM_MOUNT_Z])).expand(NUM, 3)
    sheet = torch.tensor([0.28, 0.0]).expand(NUM, 2)
    palette = torch.tensor([0.2, 0.22]).expand(NUM, 2)
    jar = torch.tensor([0.28, 0.2]).expand(NUM, 2)
    table_top = torch.full((NUM,), GEOMETRY.table_top)
    tip, axis = sample_carry_targets(shoulder, sheet, palette, jar, cfg, table_top)
    assert torch.allclose(torch.linalg.norm(axis, dim=-1), torch.ones(NUM), atol=1e-5)
    assert axis[:, 2].min() >= math.cos(cfg.carry_max_tilt) - 1e-5
    height = tip[:, 2] - GEOMETRY.table_top
    assert height.min() >= cfg.carry_tip_height[0] - 1e-6 and height.max() <= cfg.carry_tip_height[1] + 1e-6
    # over the jar the tip stays above the rim
    over_jar = torch.linalg.norm(tip[:, :2] - jar, dim=-1) < cfg.jar_radius
    assert height[over_jar].min() >= GEOMETRY.jar_height + cfg.carry_jar_clearance - 1e-6
    # the pads of the standard grasp at the target are within reach
    pads = tip + (GEOMETRY.brush_length - GEOMETRY.grasp_from_top) * axis
    assert (torch.linalg.norm(pads - shoulder, dim=-1) <= cfg.carry_max_reach).float().mean() > 0.99


def test_tilt_helpers_stay_within_bounds():
    from isaacbrush.banks.samplers import random_tilt

    tilt = random_tilt(NUM, math.radians(30.0), "cpu")
    up = quat_apply(tilt, torch.tensor([0.0, 0.0, 1.0]).expand(NUM, 3))
    assert up[:, 2].min() >= math.cos(math.radians(30.0)) - 1e-5
    quat = quat_from_angle_axis(torch.full((1,), math.pi), torch.tensor([[1.0, 0.0, 0.0]]))
    assert torch.allclose(quat, torch.tensor([[1.0, 0.0, 0.0, 0.0]]), atol=1e-6)
