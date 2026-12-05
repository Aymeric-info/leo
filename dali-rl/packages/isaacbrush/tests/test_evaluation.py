"""Checks, without the simulator, the statistics of the policy evaluation."""

import json
from types import SimpleNamespace

import pytest
import torch

from isaacbrush.evaluation import (
    MISSION_PASS_RATE,
    PASS_RATE,
    max_return,
    report,
    summarize,
    summarize_mission,
    switch_policies,
    wilson_interval,
)


def test_wilson_interval_brackets_the_rate():
    low, high = wilson_interval(90, 100)
    assert low < 0.9 < high
    assert 0.82 < low < 0.84 and 0.94 < high < 0.96


def test_wilson_interval_stays_in_bounds_at_the_extremes():
    assert wilson_interval(0, 50)[0] == 0.0
    assert wilson_interval(50, 50)[1] == 1.0
    assert wilson_interval(0, 0) == (0.0, 1.0)


def test_wilson_interval_narrows_with_more_episodes():
    small = wilson_interval(9, 10)
    large = wilson_interval(900, 1000)
    assert large[1] - large[0] < small[1] - small[0]


@pytest.mark.parametrize(("successes", "passed"), [(91, True), (90, False), (50, False)])
def test_a_bank_passes_above_the_pass_rate_only(successes, passed):
    success = torch.arange(100) < successes
    ones, zeros = torch.ones(100, dtype=torch.bool), torch.zeros(100, dtype=torch.bool)
    result = summarize("bank", success, success, ones, torch.full((100,), 0.02), zeros, zeros)
    assert PASS_RATE == 0.9
    assert result.passed is passed
    assert result.success_rate == pytest.approx(successes / 100)
    assert result.distance == pytest.approx(0.02)


def test_final_success_is_reported_beside_the_sticky_success():
    ones, zeros = torch.ones(10, dtype=torch.bool), torch.zeros(10, dtype=torch.bool)
    result = summarize("bank", ones, torch.arange(10) < 7, ones, torch.zeros(10), zeros, zeros)
    assert result.success_rate == pytest.approx(1.0)
    assert result.final_success_rate == pytest.approx(0.7)


def test_the_maneuver_passes_when_every_bank_passes():
    ones, zeros = torch.ones(10, dtype=torch.bool), torch.zeros(10, dtype=torch.bool)
    good = summarize("good", ones, ones, ones, torch.zeros(10), zeros, zeros)
    bad = summarize("bad", zeros, zeros, ones, torch.zeros(10), zeros, zeros)
    assert report([good])["passed"]
    assert not report([good, bad])["passed"]
    assert set(report([good, bad])["banks"]) == {"good", "bad"}


def test_mission_steps_report_their_completion_and_their_time():
    # control step each of three steps was completed at, -1 when it was not, for four episodes
    completed_at = torch.tensor([[10, 30, 60], [5, 25, -1], [20, -1, -1], [-1, -1, -1]])
    success = torch.tensor([True, False, False, False])
    zeros = torch.zeros(4, dtype=torch.bool)
    outcomes = {
        "success": success,
        "final_success": success,
        "hold": zeros,
        "distance": torch.zeros(4),
        "abnormal": zeros,
        "dropped": torch.tensor([False, True, False, False]),
        "completed_at": completed_at,
    }
    steps = [("grasp", "grasp"), ("to_sheet", "carry"), ("stow", "stow")]
    result = summarize_mission("grasp/bank", steps, outcomes, step_dt=0.1)
    assert MISSION_PASS_RATE == 0.8
    assert result.success_rate == pytest.approx(0.25) and not result.passed
    assert result.dropped_rate == pytest.approx(0.25)
    assert [step.step for step in result.steps] == ["grasp", "to_sheet", "stow"]
    assert [step.completed_rate for step in result.steps] == pytest.approx([0.75, 0.5, 0.25])
    # each step lasts from the end of the previous one
    assert [step.time for step in result.steps] == pytest.approx([3.5 / 3, 2.0, 3.0])
    assert json.loads(json.dumps(report([result])))["banks"]["grasp/bank"]["steps"][2]["completed_rate"] == 0.25


def test_a_step_no_episode_completed_has_no_time():
    zeros = torch.zeros(2, dtype=torch.bool)
    outcomes = {name: zeros for name in ("success", "final_success", "hold", "abnormal", "dropped")}
    outcomes.update(distance=torch.zeros(2), completed_at=torch.tensor([[4, -1], [-1, -1]]))
    result = summarize_mission("bank", [("grasp", "grasp"), ("stow", "stow")], outcomes, step_dt=0.1)
    assert result.steps[1].completed_rate == 0.0 and result.steps[1].time is None


def test_the_return_is_the_sum_of_its_terms():
    ones, zeros = torch.ones(4, dtype=torch.bool), torch.zeros(4, dtype=torch.bool)
    returns = {"target_dist": torch.tensor([10.0, 12.0, 14.0, 16.0]), "joint_vel": torch.full((4,), -1.0)}
    result = summarize("bank", ones, ones, ones, torch.zeros(4), zeros, zeros, returns=returns, return_bound=24.0)
    assert result.return_terms == pytest.approx({"target_dist": 13.0, "joint_vel": -1.0})
    assert result.episode_return == pytest.approx(12.0) and result.max_return == 24.0


def _env_rewarding(weights: dict[str, float]) -> SimpleNamespace:
    """Stand-in of an environment of 16 s at 10 Hz whose reward terms have ``weights``."""
    manager = SimpleNamespace(
        active_terms=list(weights), get_term_cfg=lambda name: SimpleNamespace(weight=weights[name])
    )
    return SimpleNamespace(reward_manager=manager, step_dt=0.1, max_episode_length_s=16.0)


def test_the_largest_return_pays_each_positive_term_every_step_and_the_release_once_in_stow():
    env = _env_rewarding(
        {"target_dist": 1.0, "reach": 0.5, "target_precision": 1.0, "progress": 2.0, "joint_vel": -0.1, "release": 10.0}
    )
    assert max_return(env, ["carry"]) == pytest.approx(72.0)
    # the precision term is paid only by the maneuvers whose success is a distance
    assert max_return(env, ["stow"]) == pytest.approx(57.0)
    assert max_return(env, ["grasp", "stow"]) == pytest.approx(73.0)


def _env_playing(maneuver_ids: list[int], maneuvers: list[str]) -> SimpleNamespace:
    """Stand-in of an environment wrapper whose maneuver command plays ``maneuver_ids``."""
    command = SimpleNamespace(
        maneuver_ids=torch.tensor(maneuver_ids),
        cfg=SimpleNamespace(maneuvers=maneuvers),
        device="cpu",
        num_envs=len(maneuver_ids),
    )
    managers = SimpleNamespace(get_term=lambda name: command)
    return SimpleNamespace(unwrapped=SimpleNamespace(command_manager=managers)), command


def _constant(value: float):
    return lambda obs: torch.full((len(obs), 2), value)


def test_each_environment_acts_with_the_policy_of_its_maneuver():
    env, command = _env_playing([0, 1, 2, 1], ["grasp", "carry", "stow"])
    policy = switch_policies(env, {"stow": _constant(3.0), "grasp": _constant(1.0), "carry": _constant(2.0)})
    obs = torch.zeros(4, 5)
    assert policy(obs)[:, 0].tolist() == [1.0, 2.0, 3.0, 2.0]
    # the network follows the maneuver once it changes
    command.maneuver_ids[0] = 1
    assert policy(obs)[:, 0].tolist() == [2.0, 2.0, 3.0, 2.0]


def test_switching_needs_a_policy_for_every_maneuver_of_the_task():
    env, _ = _env_playing([0, 1], ["grasp", "carry"])
    with pytest.raises(ValueError, match="carry"):
        switch_policies(env, {"grasp": _constant(1.0)})
