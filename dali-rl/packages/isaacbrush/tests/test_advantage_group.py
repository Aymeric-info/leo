"""Checks, without the simulator, the advantage group of each environment: its maneuver, a dipping carry apart."""

from types import SimpleNamespace

import torch

from isaacbrush.mdp import observations
from isaacbrush.mdp.maneuver_cfg import ADVANTAGE_GROUPS, MANEUVERS


def fake_env(maneuvers: list[str], in_paint: list[bool], dipped: list[bool]) -> SimpleNamespace:
    """Environment whose maneuver command holds the given maneuvers and dip flags."""
    ids = torch.tensor([MANEUVERS.index(name) for name in maneuvers])
    command = SimpleNamespace(
        maneuver_ids=ids,
        in_paint=torch.tensor(in_paint),
        dipped=torch.tensor(dipped),
        plays=lambda name: ids == MANEUVERS.index(name),
    )
    return SimpleNamespace(device="cpu", command_manager=SimpleNamespace(get_term=lambda name: command))


def test_a_carry_that_dips_is_in_its_own_group():
    env = fake_env(
        ["grasp", "carry", "carry", "carry", "stow"],
        in_paint=[False, False, True, False, False],
        dipped=[False, False, False, True, False],
    )
    groups = observations.advantage_group(env).argmax(dim=-1).tolist()
    assert [ADVANTAGE_GROUPS[i] for i in groups] == ["grasp", "carry", "dip", "dip", "stow"]


def test_the_group_is_a_one_hot():
    env = fake_env(["grasp", "carry", "stow"], in_paint=[False, True, False], dipped=[False, False, False])
    one_hot = observations.advantage_group(env)
    assert one_hot.shape == (3, len(ADVANTAGE_GROUPS))
    assert (one_hot.sum(dim=-1) == 1).all()
