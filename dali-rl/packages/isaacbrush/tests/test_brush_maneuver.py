"""Checks, without the simulator, the arm kinematics, the standard grasp geometry, the carry targets and the speed
penalty of policy A."""

import math
from types import SimpleNamespace

import torch

from isaaclab.utils.math import quat_apply, quat_from_angle_axis, random_orientation

from isaacbrush import kinematics
from isaacbrush.banks.samplers import random_tilt
from isaacbrush.mdp.maneuver import (
    brush_points,
    grasp_reachable,
    max_tilt,
    pads_position,
    sample_carry_targets,
    sample_near_targets,
    sample_paint_targets,
    standard_grasp_brush_pose,
    standard_grasp_points,
    tip_in_paint,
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


def test_closed_form_inverse_kinematics_reproduces_its_targets():
    torch.manual_seed(0)
    q = (LIMITS[:, 0] + (LIMITS[:, 1] - LIMITS[:, 0]) * torch.rand(NUM, 5)).double()
    point, axis, _ = kinematics.forward_kinematics(q, POINT.double(), AXIS.double())
    solutions, exists = kinematics.analytic_inverse_kinematics(point, axis, POINT, AXIS)
    assert solutions.shape == (NUM, 4, 5) and exists.shape == (NUM, 4)
    for branch in range(4):
        found_point, found_axis, _ = kinematics.forward_kinematics(solutions[:, branch], POINT.double(), AXIS.double())
        keep = exists[:, branch]
        assert torch.linalg.norm(found_point - point, dim=-1)[keep].max() < 1e-4
        assert torch.linalg.norm(found_axis - axis, dim=-1)[keep].max() < 1e-3
    # a pose reached with the hand in front of the base is found again among the branches
    frames, _ = kinematics.joint_frames(q)
    heading = torch.cross(torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64).expand(NUM, 3), frames[:, 1, :3, 2], dim=-1)
    in_front = ((point - frames[:, 0, :3, 3]) * heading).sum(dim=-1) < 0
    found = ((kinematics._wrap(solutions - q[:, None]).abs().amax(dim=-1) < 1e-3) & exists).any(dim=1)
    assert found[in_front].float().mean() > 0.98
    assert kinematics.reachable(point.float(), axis.float(), LIMITS, POINT, AXIS)[in_front].float().mean() > 0.99


def test_closed_form_reach_agrees_with_the_iterative_solver():
    torch.manual_seed(0)
    cfg = maneuver.BrushCarryEnvCfg().commands.maneuver
    tip = torch.tensor([0.28, 0.0, 0.03]) + torch.rand(512, 3) * torch.tensor([0.2, 0.5, 0.15]) - torch.tensor([0.1, 0.25, 0.0])
    axis = quat_apply(random_tilt(512, max_tilt(cfg), "cpu"), torch.tensor([0.0, 0.0, 1.0]).expand(512, 3))
    pads = tip + (GEOMETRY.brush_length - GEOMETRY.grasp_from_top) * axis
    closed = kinematics.reachable(pads, axis, LIMITS, POINT, AXIS)
    solved = torch.zeros(512, dtype=torch.bool)
    for _ in range(4):
        seed = (READY + 0.6 * torch.randn(512, 5)).clamp(LIMITS[:, 0], LIMITS[:, 1])
        _, point_error, axis_error = kinematics.inverse_kinematics(pads, axis, seed, LIMITS, POINT, AXIS)
        solved |= (point_error < 1e-4) & (axis_error < 1e-3)
    assert 0.2 < closed.float().mean() < 0.95
    # every pose the closed form calls reachable is solved, and it misses few of the solved ones
    assert (closed & ~solved).float().mean() < 0.01
    assert (solved & ~closed).float().mean() < 0.02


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
    root_pos = torch.tensor([0.0, 0.0, scene.TABLE_TOP_Z + scene.ARM_MOUNT_Z]).expand(NUM, 3)
    sheet = torch.tensor([0.28, 0.0]).expand(NUM, 2)
    palette = torch.tensor([0.2, 0.22]).expand(NUM, 2)
    jar = torch.tensor([0.28, 0.2]).expand(NUM, 2)
    table_top = torch.full((NUM,), GEOMETRY.table_top)
    tip, axis = sample_carry_targets(root_pos, sheet, palette, jar, cfg, table_top, LIMITS)
    assert torch.allclose(torch.linalg.norm(axis, dim=-1), torch.ones(NUM), atol=1e-5)
    assert axis[:, 2].min() >= math.cos(max_tilt(cfg)) - 1e-5
    # the top is at most max_lean away from above the tip
    assert (GEOMETRY.brush_length * torch.linalg.norm(axis[:, :2], dim=-1)).max() <= cfg.max_lean + 1e-5
    height = tip[:, 2] - GEOMETRY.table_top
    assert height.min() >= cfg.carry_tip_height[0] - 1e-6 and height.max() <= cfg.carry_tip_height[1] + 1e-6
    # over the jar the tip stays above the rim
    over_jar = torch.linalg.norm(tip[:, :2] - jar, dim=-1) < cfg.jar_radius
    assert height[over_jar].min() >= GEOMETRY.jar_height + cfg.carry_jar_clearance - 1e-6
    # the arm can hold the brush at the target
    assert grasp_reachable(tip[:, None], axis[:, None], root_pos, cfg, LIMITS).float().mean() > 0.99
    # the three regions keep their share of the targets
    over_sheet = ((tip[:, :2] - sheet).abs() < torch.tensor(cfg.sheet_size) / 2).all(dim=-1)
    assert 0.25 < over_jar.float().mean() < 0.42 and 0.25 < over_sheet.float().mean() < 0.42


def test_near_targets_stay_close_and_reachable():
    torch.manual_seed(0)
    cfg = maneuver.BrushCarryEnvCfg().commands.maneuver
    root_pos = torch.tensor([0.0, 0.0, scene.TABLE_TOP_Z + scene.ARM_MOUNT_Z]).expand(NUM, 3)
    start_tip = torch.tensor([0.28, 0.0, GEOMETRY.table_top + 0.08]).expand(NUM, 3)
    up = torch.tensor([0.0, 0.0, 1.0]).expand(NUM, 3)
    tip, axis = sample_near_targets(start_tip, up, root_pos, cfg, LIMITS)
    assert (tip - start_tip).abs().max() <= cfg.near_start_noise[0] + 1e-6
    assert torch.allclose(torch.linalg.norm(axis, dim=-1), torch.ones(NUM), atol=1e-5)
    assert grasp_reachable(tip[:, None], axis[:, None], root_pos, cfg, LIMITS).all()
    # out of reach, the pose itself is kept
    far_tip = torch.tensor([0.9, 0.0, GEOMETRY.table_top + 0.08]).expand(NUM, 3)
    tip, axis = sample_near_targets(far_tip, up, root_pos, cfg, LIMITS)
    assert torch.equal(tip, far_tip) and torch.allclose(axis, up)
    # a pose leaning more than allowed gives targets brought back within the lean
    leaning = torch.nn.functional.normalize(torch.tensor([0.5, 0.0, 1.0]), dim=0).expand(NUM, 3)
    _, axis = sample_near_targets(start_tip, leaning, root_pos, cfg, LIMITS)
    assert (GEOMETRY.brush_length * torch.linalg.norm(axis[:, :2], dim=-1)).max() <= cfg.max_lean + 1e-5


def test_paint_targets_dip_in_the_dab_then_lift_above_it():
    torch.manual_seed(0)
    cfg = maneuver.BrushCarryEnvCfg().commands.maneuver
    assert cfg.paint_banks == ["carry/held_above_paint"]
    assert "held_above_paint" in maneuver.BrushCarryEnvCfg().maneuvers["carry"]
    root_pos = torch.tensor([0.0, 0.0, scene.TABLE_TOP_Z + scene.ARM_MOUNT_Z]).expand(NUM, 3)
    paint = torch.tensor([0.2, 0.22, GEOMETRY.table_top]) + torch.tensor(GEOMETRY.paint_pos)
    paint = paint.expand(NUM, 3)
    dip = torch.arange(NUM) % 2 == 0
    tip, axis = sample_paint_targets(paint, dip, root_pos, cfg, LIMITS)
    assert torch.allclose(torch.linalg.norm(axis, dim=-1), torch.ones(NUM), atol=1e-5)
    assert axis[:, 2].min() >= math.cos(max_tilt(cfg)) - 1e-5
    # every target is over the dab, away from its edge
    assert torch.linalg.norm(tip[:, :2] - paint[:, :2], dim=-1).max() <= GEOMETRY.paint_radius - cfg.dip_margin + 1e-6
    # a dip target is in the paint, a lift target clears it
    assert tip_in_paint(tip[dip], paint[dip], GEOMETRY.paint_radius, cfg.dip_depth).all()
    height = tip[~dip, 2] - paint[~dip, 2]
    assert height.min() >= cfg.dip_lift[0] - 1e-6 and height.max() <= cfg.dip_lift[1] + 1e-6
    assert not tip_in_paint(tip[~dip], paint[~dip], GEOMETRY.paint_radius, cfg.dip_depth).any()
    assert grasp_reachable(tip[:, None], axis[:, None], root_pos, cfg, LIMITS).float().mean() > 0.99


def test_tip_in_paint_needs_the_dab_and_the_depth():
    paint = torch.tensor([[0.2, 0.2, 0.3]]).expand(5, 3)
    low, high = 0.001, 0.006
    offsets = torch.tensor(
        [[0.0, 0.0, -0.003], [0.0, 0.0, 0.002], [0.0, 0.0, -0.008], [0.011, 0.0, -0.003], [0.013, 0.0, -0.003]]
    )
    flags = tip_in_paint(paint + offsets, paint, 0.012, (low, high))
    assert flags.tolist() == [True, False, False, True, False]


def test_paint_geometry_matches_the_world():
    assert GEOMETRY.paint_pos == (*scene.PAINT_POS, scene.PALETTE_SIZE[2])
    assert GEOMETRY.paint_radius == scene.PAINT_SIZE[0]
    assert GEOMETRY.brush_length == 2 * scene.BRUSH_HALF_LENGTH
    # the handle carries the standard grasp
    assert GEOMETRY.grasp_from_top < scene.HANDLE_LENGTH - scene.BRUSH_RADIUS


def test_tilt_helpers_stay_within_bounds():
    tilt = random_tilt(NUM, math.radians(30.0), "cpu")
    up = quat_apply(tilt, torch.tensor([0.0, 0.0, 1.0]).expand(NUM, 3))
    assert up[:, 2].min() >= math.cos(math.radians(30.0)) - 1e-5
    quat = quat_from_angle_axis(torch.full((1,), math.pi), torch.tensor([[1.0, 0.0, 0.0]]))
    assert torch.allclose(quat, torch.tensor([[1.0, 0.0, 0.0, 0.0]]), atol=1e-6)


def test_dip_bank_starts_as_high_as_a_mission_dip_does():
    # a mission dip starts where the target above the paint left the tip
    _, low, high = maneuver.BANK_SETTINGS.above_paint
    lift = maneuver.ManeuverCommandsCfg().maneuver.dip_lift
    assert low <= lift[0] and high >= lift[1]
