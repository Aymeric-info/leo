"""Checks the switch criterion of a state on synthetic error sequences."""

from orchestrator.guard import Guard, GuardCfg, Outcome


def run(guard: Guard, errors, ready=True):
    """Feed errors until the state ends; the outcome and the step it ended at."""
    for step, error in enumerate(errors, start=1):
        outcome = guard.update(error, ready)
        if outcome is not None:
            return outcome, step
    return None, len(errors)


def test_strict_needs_consecutive_steps():
    guard = Guard(GuardCfg(strict=0.01, soft=0.03, hold=3, stall=100, budget=100))
    assert run(guard, [0.005, 0.005, 0.02, 0.005, 0.005, 0.005]) == (Outcome.STRICT, 6)


def test_stalled_within_soft_tolerance():
    guard = Guard(GuardCfg(strict=0.01, soft=0.03, hold=3, stall=5, progress=0.001, budget=100))
    assert run(guard, [0.05, 0.04, 0.025] + [0.025] * 10) == (Outcome.STALLED, 8)


def test_small_moves_are_not_progress():
    guard = Guard(GuardCfg(strict=None, soft=0.03, stall=5, progress=0.001, budget=100))
    assert run(guard, [0.025 - 0.0001 * k for k in range(10)]) == (Outcome.STALLED, 6)


def test_slow_moves_add_up_to_progress():
    guard = Guard(GuardCfg(strict=None, soft=0.03, stall=5, progress=0.001, budget=100))
    assert run(guard, [0.025 - 0.0005 * k for k in range(10)]) == (None, 10)


def test_stalled_outside_soft_tolerance_fails_at_budget():
    guard = Guard(GuardCfg(strict=0.01, soft=0.03, stall=5, budget=20))
    assert run(guard, [0.035] * 30) == (Outcome.FAILED, 20)


def test_budget_within_soft_tolerance():
    guard = Guard(GuardCfg(strict=0.01, soft=0.03, stall=100, progress=0.0, budget=20))
    assert run(guard, [0.03 - 0.0001 * k for k in range(30)]) == (Outcome.BUDGET, 20)


def test_not_ready_never_hands_over():
    guard = Guard(GuardCfg(strict=0.01, soft=0.03, hold=2, stall=3, budget=10))
    assert run(guard, [0.0] * 30, ready=False) == (Outcome.FAILED, 10)


def test_reset_starts_over():
    guard = Guard(GuardCfg(strict=0.01, soft=0.5, hold=2, stall=100, budget=5))
    assert run(guard, [1.0] * 10) == (Outcome.FAILED, 5)
    guard.reset()
    assert run(guard, [0.0] * 10) == (Outcome.STRICT, 2)
