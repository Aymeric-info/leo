"""Checks, without the simulator, the rewards that pay for the success condition: the precision on the worse of the
two points and the share of the maneuver done."""

from types import SimpleNamespace

import pytest
import torch

from isaacbrush.mdp import rewards
from isaacbrush.mdp.maneuver import ManeuverCommand, paint_error, tip_in_paint
from isaacbrush.mdp.maneuver_cfg import MANEUVERS

RADIUS = 0.015
PAINT_RADIUS = 0.012
DEPTH = (0.001, 0.006)


def errors_command(
    top_mm: list[float], tip_mm: list[float], radii: list[tuple[float, float]], tip_z_mm=None, in_paint=None
) -> SimpleNamespace:
    """Maneuver command whose top and tip are the given distances from their targets, along x (the tip also
    ``tip_z_mm`` along z), with the given radii, and targets in the paint where ``in_paint``."""
    num = len(top_mm)
    offset = torch.zeros(num, 2, 3)
    offset[:, 0, 0] = torch.tensor(top_mm) / 1000
    offset[:, 1, 0] = torch.tensor(tip_mm) / 1000
    if tip_z_mm is not None:
        offset[:, 1, 2] = torch.tensor(tip_z_mm) / 1000
    command = SimpleNamespace(
        target_offset_b=lambda: offset,
        success_radii=lambda: torch.tensor(radii),
        in_paint=torch.zeros(num, dtype=torch.bool) if in_paint is None else torch.tensor(in_paint),
        cfg=SimpleNamespace(geometry=SimpleNamespace(paint_radius=PAINT_RADIUS), dip_depth=DEPTH),
    )
    command.target_errors = lambda: ManeuverCommand.target_errors(command)
    return command


def precision_env(top_mm: list[float], tip_mm: list[float], radii: list[tuple[float, float]], **paint) -> SimpleNamespace:
    """Environment holding :func:`errors_command`."""
    command = errors_command(top_mm, tip_mm, radii, **paint)
    return SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda name: command))


def progress_env(total: list[int], left: list[int], success: list[bool]) -> SimpleNamespace:
    """Environment whose maneuver has ``total`` targets, ``left`` still to draw, and the success condition now."""
    command = SimpleNamespace(targets_total=torch.tensor(total), targets_left=torch.tensor(left))
    command.targets_done = lambda: ManeuverCommand.targets_done(command)
    command.success_now = lambda: torch.tensor(success)
    return SimpleNamespace(command_manager=SimpleNamespace(get_term=lambda name: command))


def test_precision_prefers_both_points_in_radius_to_a_precise_tip_with_the_top_out():
    env = precision_env([17.5, 11.0, 5.0], [3.5, 10.0, 5.0], [(RADIUS, RADIUS)] * 3)
    tip_only, both_in, both_close = rewards.target_precision(env, scale=1.0).tolist()
    assert tip_only < both_in < both_close


def test_precision_is_one_at_the_target_and_zero_without_a_distance_success():
    env = precision_env([0.0, 0.0], [0.0, 0.0], [(RADIUS, RADIUS), (0.0, 0.0)])
    assert rewards.target_precision(env, scale=1.0).tolist() == pytest.approx([1.0, 0.0])


def test_precision_reads_each_point_in_units_of_its_radius():
    # an empty hand's tip radius is twice the top's: the same tip error weighs half
    env = precision_env([0.0, 0.0], [20.0, 20.0], [(RADIUS, RADIUS), (RADIUS, 2 * RADIUS)])
    brush, free_hand = rewards.target_precision(env, scale=1.0).tolist()
    assert free_hand > brush


def test_progress_counts_the_targets_reached_and_the_current_success():
    env = progress_env(total=[2, 2, 2, 2, 1, 1], left=[1, 1, 0, 0, 0, 0], success=[False, True, False, True, False, True])
    assert rewards.progress(env).tolist() == pytest.approx([0.0, 0.5, 0.5, 1.0, 0.0, 1.0])


def test_holding_the_first_target_never_pays_more_than_moving_on():
    # first target held: at most 1/2; first reached, travelling to the second: 1/2; second held: 1
    held_first = rewards.progress(progress_env([2], [1], [True])).item()
    travelling = rewards.progress(progress_env([2], [0], [False])).item()
    held_last = rewards.progress(progress_env([2], [0], [True])).item()
    assert held_first <= travelling < held_last


def test_success_radii_widen_the_tip_of_an_empty_hand_and_are_zero_for_stow():
    radii = torch.zeros(len(MANEUVERS), 2)
    radii[MANEUVERS.index("carry")] = torch.tensor((RADIUS, RADIUS))
    ids = torch.tensor([MANEUVERS.index("carry"), MANEUVERS.index("carry"), MANEUVERS.index("stow")])
    command = SimpleNamespace(
        radii=radii,
        maneuver_ids=ids,
        free_hand=torch.tensor([False, True, False]),
        cfg=SimpleNamespace(free_hand_tip_radius=0.03),
    )
    expected = torch.tensor([[RADIUS, RADIUS], [RADIUS, 0.03], [0.0, 0.0]])
    assert torch.allclose(ManeuverCommand.success_radii(command), expected)
    # the command's own radii are left as they were
    assert radii[MANEUVERS.index("carry"), 1].item() == pytest.approx(RADIUS)


def test_paint_error_matches_tip_in_paint_for_a_target_at_the_dab_center():
    generator = torch.Generator().manual_seed(0)
    paint = torch.tensor([[0.2, 0.2, 0.3]]).expand(2000, 3)
    target = paint - torch.tensor([0.0, 0.0, sum(DEPTH) / 2])
    tips = paint + (torch.rand(2000, 3, generator=generator) - 0.5) * torch.tensor([0.04, 0.04, 0.02])
    error = paint_error(target - tips, PAINT_RADIUS, DEPTH)
    assert ((error < 1.0) == tip_in_paint(tips, paint, PAINT_RADIUS, DEPTH)).all()


def test_a_tip_on_its_paint_target_has_no_error():
    # the target may lie off the dab center: the error is read from the tip's own target, which the policy observes
    assert paint_error(torch.zeros(3, 3), PAINT_RADIUS, DEPTH).tolist() == pytest.approx([0.0, 0.0, 0.0])


def test_pressing_the_tip_into_the_dab_raises_the_precision():
    # tip at its target horizontally, top at its target: on the board (target 3.5 mm below), then at the target depth
    env = precision_env([0.0, 0.0], [0.0, 0.0], [(RADIUS, RADIUS)] * 2, tip_z_mm=[-3.5, 0.0], in_paint=[True, True])
    on_board, pressed = rewards.target_precision(env, scale=1.0).tolist()
    assert on_board < 0.2 and pressed == pytest.approx(1.0)


def test_a_target_out_of_the_paint_keeps_the_tip_distance():
    command = errors_command([0.0], [7.5], [(RADIUS, RADIUS)], in_paint=[False])
    assert command.target_errors()[0].tolist() == pytest.approx([0.0, 0.5])
