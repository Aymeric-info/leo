"""Checks, without the simulator, the early stop condition and its place in the maneuver runner configuration."""

import pytest

from dali.early_stop import BestReturn, EarlyStop
from dali.rsl_rl_ppo_cfg import EARLY_STOP, CarryPPORunnerCfg


def logs(*rates):
    return [{f"Metrics/bank/b{i}/success_rate": rate for i, rate in enumerate(rates)} | {"Curriculum/level": 0.0}]


def make(patience):
    return EarlyStop("Metrics/bank/", threshold=0.98, patience=patience)


def test_stops_after_patience_iterations_with_every_rate_high():
    stop = make(patience=3)
    assert [stop.update(logs(0.99, 0.985)) for _ in range(3)] == [False, False, True]


def test_one_low_bank_resets_the_streak():
    stop = make(patience=2)
    assert stop.update(logs(0.99, 0.99)) is False
    assert stop.update(logs(0.99, 0.97)) is False
    assert stop.streak == 0
    assert stop.update(logs(0.99, 0.99)) is False
    assert stop.update(logs(0.99, 0.99)) is True


def test_rates_are_averaged_over_the_steps_of_an_iteration():
    stop = make(patience=1)
    assert stop.update(logs(1.0) + logs(0.95)) is False
    assert stop.rates["Metrics/bank/b0/success_rate"] == pytest.approx(0.975)


def test_no_rate_logged_never_stops():
    stop = make(patience=1)
    assert stop.update([{"Curriculum/level": 1.0}]) is False
    assert stop.update([]) is False


def test_best_return_waits_for_a_full_window_then_keeps_the_highest_mean():
    best = BestReturn(window=3)
    assert best.update([5.0, 6.0], iteration=1) is False
    assert best.update([1.0, 2.0, 3.0], iteration=2) is True
    assert (best.best, best.iteration) == (2.0, 2)
    assert best.update([1.0, 1.0, 1.0], iteration=3) is False
    assert best.update([2.0, 2.0, 2.0], iteration=4) is False
    assert best.update([3.0, 3.0, 3.0], iteration=5) is True
    assert (best.best, best.iteration) == (3.0, 5)


def test_maneuver_runners_carry_the_early_stop():
    assert CarryPPORunnerCfg().early_stop == EARLY_STOP

