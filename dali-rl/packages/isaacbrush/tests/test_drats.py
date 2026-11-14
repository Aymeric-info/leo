"""Checks, without the simulator, the DRATS draw of the maneuvers: gaps, mirror-ascent step and least probability."""

import math

import pytest
import torch

from isaacbrush.mdp.drats import DratsSampler, project_floor
from isaacbrush.tasks.so101 import maneuver_env_cfg as maneuver

NAMES = ["grasp", "carry", "stow"]


REFERENCES = {"grasp": 12.0, "carry": 12.0, "stow": 12.0}


def make(**kwargs):
    settings = {**maneuver.DRATS, "window": 30, "references": REFERENCES} | kwargs
    return DratsSampler(NAMES, **settings)


def feed(sampler, returns, per_maneuver=10):
    """One window of episodes: ``per_maneuver`` episodes of each maneuver at the given return."""
    maneuvers = torch.arange(len(NAMES)).repeat_interleave(per_maneuver)
    returns = torch.tensor(returns, dtype=torch.float).repeat_interleave(per_maneuver)
    return sampler.update(maneuvers, returns)


def test_starts_uniform_and_waits_for_a_full_window():
    sampler = make()
    assert torch.allclose(sampler.probs, torch.full((3,), 1 / 3, dtype=torch.float64))
    assert feed(sampler, [1.0, 1.0, 1.0], per_maneuver=3) is False
    assert torch.allclose(sampler.probs, torch.full((3,), 1 / 3, dtype=torch.float64))


def test_equal_gaps_keep_the_draw_uniform():
    sampler = make()
    for _ in range(5):
        feed(sampler, [2.0, 2.0, 2.0])
    assert torch.allclose(sampler.probs, torch.full((3,), 1 / 3, dtype=torch.float64))


def test_the_maneuver_furthest_from_its_reference_gets_the_most_episodes():
    sampler = make(temperature=8.0, step=4.0)
    # first window: the returns of the initial policy
    feed(sampler, [2.0, 2.0, 2.0])
    # grasp is solved, carry has progressed half way, stow not at all
    for _ in range(10):
        feed(sampler, [12.0, 7.0, 2.0])
    assert sampler.gaps.tolist() == pytest.approx([0.0, 0.5, 1.0])
    assert sampler.gaps[0].item() == pytest.approx(0.0)
    assert sampler.probs[2] > sampler.probs[1] >= sampler.probs[0]
    assert sampler.probs.sum().item() == pytest.approx(1.0)
    # at a high temperature the solved maneuver falls to its least probability
    assert sampler.probs[0].item() == pytest.approx(maneuver.DRATS["floor"])
    # a lower temperature spreads the draw by the gaps
    mild = make(temperature=1.0, step=0.5)
    feed(mild, [2.0, 2.0, 2.0])
    for _ in range(10):
        feed(mild, [12.0, 7.0, 2.0])
    assert mild.probs[2] > mild.probs[1] > mild.probs[0] > maneuver.DRATS["floor"]


def test_reference_is_the_expert_return_until_a_window_beats_it():
    sampler = make(references={"grasp": 12.0, "carry": 10.0, "stow": 8.0})
    feed(sampler, [2.0, 2.0, 2.0])
    assert sampler.references.tolist() == [12.0, 10.0, 8.0]
    # a better window raises the reference, a worse one does not lower it
    feed(sampler, [9.0, 11.0, 3.0])
    assert sampler.references.tolist() == pytest.approx([12.0, 11.0, 8.0])
    feed(sampler, [9.0, 10.5, 3.0])
    assert sampler.references.tolist() == pytest.approx([12.0, 11.0, 8.0])


def test_task_references_are_the_expert_returns_of_its_maneuvers():
    assert set(maneuver.DRATS["references"]) == set(maneuver.MANEUVER_BANKS)


@pytest.mark.parametrize("returns", [[2.0, 12.0, 12.0], [12.0, 2.0, 2.0]])
def test_task_draw_stays_within_five_points_of_uniform(returns):
    sampler = make()
    feed(sampler, [2.0, 2.0, 2.0])
    for _ in range(50):
        feed(sampler, returns)
    assert sampler.probs.tolist() == pytest.approx([1 / 3] * 3, abs=0.05)


def test_a_maneuver_without_episodes_keeps_its_last_estimate():
    sampler = make()
    feed(sampler, [2.0, 2.0, 2.0])
    feed(sampler, [12.0, 8.0, 2.0])
    gaps = sampler.gaps.clone()
    # a window of carry and stow episodes only
    sampler.update(torch.tensor([1, 2] * 15), torch.tensor([8.0, 2.0] * 15))
    assert sampler.gaps[0].item() == pytest.approx(gaps[0].item())
    assert not math.isnan(sampler.returns[0].item())


def test_one_step_moves_halfway_to_the_best_response_in_log_space():
    sampler = make()
    feed(sampler, [2.0, 2.0, 2.0])
    feed(sampler, [12.0, 8.0, 2.0])
    sampler.floor = 0.0
    before = sampler.probs.clone()
    feed(sampler, [12.0, 8.0, 2.0])
    best = torch.softmax(maneuver.DRATS["temperature"] * sampler.gaps, dim=0)
    expected = (before * best).sqrt()
    assert maneuver.DRATS["step"] == pytest.approx(maneuver.DRATS["temperature"] / 2)
    assert torch.allclose(sampler.probs, expected / expected.sum(), atol=1e-9)


def test_floor_projection_lifts_small_probabilities_and_keeps_the_others_proportional():
    probs = torch.tensor([0.9, 0.08, 0.02], dtype=torch.float64)
    projected = project_floor(probs, 0.1)
    assert projected.sum().item() == pytest.approx(1.0)
    assert projected[1:].tolist() == pytest.approx([0.1, 0.1])
    assert projected[0].item() == pytest.approx(0.8)
    assert torch.equal(project_floor(torch.tensor([0.5, 0.3, 0.2]), 0.1), torch.tensor([0.5, 0.3, 0.2]))
    with pytest.raises(ValueError):
        project_floor(probs, 0.5)
