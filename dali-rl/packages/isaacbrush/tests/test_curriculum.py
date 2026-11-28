"""Checks, without the simulator, the bank curriculum: weights over the banks and the rise of the level."""

import pytest
import torch

from isaacbrush.mdp.curriculum import BankCurriculum, maneuver_settings
from isaacbrush.tasks.so101 import maneuver_env_cfg as maneuver


def make(num_banks=3, **kwargs):
    settings = {"threshold": 0.7, "step": 0.5, "window": 10} | kwargs
    return BankCurriculum(num_banks, **settings)


def outcomes(successes, total=10):
    return torch.arange(total) < successes


def test_starts_on_the_first_bank_only():
    assert make().probs().tolist() == [1.0, 0.0, 0.0]


def test_banks_enter_progressively_and_stay():
    curriculum = make(initial_level=0.5)
    assert curriculum.weights().tolist() == [1.0, 0.5, 0.0]
    curriculum.level = 1.0
    assert curriculum.weights().tolist() == [1.0, 1.0, 0.0]
    curriculum.level = 1.5
    assert curriculum.weights().tolist() == [1.0, 1.0, 0.5]
    assert curriculum.probs().sum().item() == pytest.approx(1.0)


def test_initial_share_starts_the_first_bank_there_and_plays_every_bank():
    curriculum = make(initial_share=0.8)
    assert torch.allclose(curriculum.probs(), torch.tensor([0.8, 0.1, 0.1]))
    assert torch.allclose(make(num_banks=2, initial_share=0.8).probs(), torch.tensor([0.8, 0.2]))


def test_first_bank_share_falls_as_the_level_rises_and_order_is_kept():
    curriculum = make(initial_share=0.8)
    shares = []
    for level in (0.0, 0.5, 1.0, 1.5, 2.0):
        curriculum.level = level
        probs = curriculum.probs()
        assert probs.sum().item() == pytest.approx(1.0)
        assert (probs[:-1] >= probs[1:] - 1e-6).all()
        shares.append(probs[0].item())
    assert shares == sorted(shares, reverse=True)
    assert shares[-1] == pytest.approx(1 / 3)


def test_initial_share_below_the_equal_share_is_rejected():
    with pytest.raises(ValueError):
        make(initial_share=0.2)


def test_full_level_draws_every_bank_equally():
    curriculum = make(initial_level=2.0)
    assert torch.allclose(curriculum.probs(), torch.full((3,), 1 / 3))


def test_level_rises_when_the_window_reaches_the_threshold():
    curriculum = make()
    assert curriculum.update(outcomes(7)) is True
    assert curriculum.level == 0.5
    assert curriculum.rate == pytest.approx(0.7)


def test_level_holds_below_the_threshold():
    curriculum = make()
    assert curriculum.update(outcomes(6)) is False
    assert curriculum.level == 0.0
    assert curriculum.rate == pytest.approx(0.6)


def test_a_window_is_filled_across_calls_and_then_starts_over():
    curriculum = make()
    assert curriculum.update(outcomes(4, 4)) is False
    assert curriculum.update(outcomes(3, 6)) is True
    # the old window is gone: failures now are judged on their own
    assert curriculum.update(outcomes(0)) is False
    assert curriculum.level == 0.5


def test_level_stops_at_the_last_bank():
    curriculum = make(initial_level=1.8)
    curriculum.update(outcomes(10))
    assert curriculum.level == 2.0
    assert curriculum.update(outcomes(10)) is False
    assert curriculum.level == 2.0


def test_one_bank_has_nothing_to_raise():
    curriculum = make(num_banks=1)
    assert curriculum.probs().tolist() == [1.0]
    assert curriculum.update(outcomes(10)) is False


@pytest.mark.parametrize(
    "cfg", [maneuver.BrushEnvCfg, maneuver.BrushGraspEnvCfg, maneuver.BrushCarryEnvCfg, maneuver.BrushStowEnvCfg]
)
def test_task_orders_its_banks_under_the_curriculum_and_play_mode_drops_it(cfg):
    env_cfg = cfg()
    params = env_cfg.events.reset_from_banks.params
    assert params["maneuvers"] == env_cfg.maneuvers
    assert env_cfg.commands.maneuver.maneuvers == list(env_cfg.maneuvers)
    assert params["curriculum"] == maneuver.CURRICULUM
    for name, banks in env_cfg.maneuvers.items():
        assert banks == maneuver.MANEUVER_BANKS[name]
        curriculum = BankCurriculum(len(banks), **maneuver_settings(params["curriculum"], name))
        assert curriculum.probs()[0].item() == pytest.approx(maneuver.CURRICULUM["initial_share"])
    env_cfg.play_mode()
    assert env_cfg.events.reset_from_banks.params["curriculum"] is None
    assert env_cfg.events.reset_from_banks.params["drats"] is None


def test_only_the_task_of_every_maneuver_draws_them_by_drats():
    assert maneuver.BrushEnvCfg().maneuvers == maneuver.MANEUVER_BANKS
    assert maneuver.BrushEnvCfg().events.reset_from_banks.params["drats"] == maneuver.DRATS
    for cfg in (maneuver.BrushGraspEnvCfg, maneuver.BrushCarryEnvCfg, maneuver.BrushStowEnvCfg):
        env_cfg = cfg()
        assert len(env_cfg.maneuvers) == 1
        assert env_cfg.events.reset_from_banks.params["drats"] is None


def test_every_maneuver_has_its_own_threshold():
    settings = maneuver.CURRICULUM
    assert set(settings["threshold"]) == set(maneuver.MANEUVER_BANKS)
    for name, threshold in settings["threshold"].items():
        assert maneuver_settings(settings, name)["threshold"] == threshold
        assert maneuver_settings(settings, name)["window"] == settings["window"]
