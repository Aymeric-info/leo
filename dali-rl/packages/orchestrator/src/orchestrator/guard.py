"""Switch criterion of an orchestrator state: when the running policy hands over, and how.

Each control step the state reports an error to its goal (lower is better) and whether it is ready to hand over (the
hard conditions of the state). The state ends:

- ``STRICT``: error within the strict tolerance and ready, held ``hold`` consecutive steps;
- ``STALLED``: error within the soft tolerance and ready, with no progress for ``stall`` steps;
- ``BUDGET``: error within the soft tolerance and ready when the step budget runs out;
- ``FAILED``: the step budget runs out outside the soft tolerance, or not ready.

Progress is a decrease of the best error seen in the state by at least ``progress``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum


class Outcome(Enum):
    """How a state ended."""

    STRICT = "strict"
    STALLED = "stalled"
    BUDGET = "budget"
    FAILED = "failed"


@dataclass(frozen=True)
class GuardCfg:
    """Tolerances and step counts of a switch criterion; errors in the unit the state reports."""

    strict: float | None
    """Error at most this, held ``hold`` steps, ends the state; ``None``: no strict end."""
    soft: float = math.inf
    """Error at most this allows an end when progress stalls or the budget runs out."""
    hold: int = 10
    """Consecutive steps within the strict tolerance."""
    stall: int = 20
    """Steps without progress that make the state stalled."""
    progress: float = 0.0
    """Least decrease of the best error that counts as progress."""
    budget: int = 160
    """Control steps the state may last."""


class Guard:
    """Running switch criterion of one state, fed one error per control step."""

    def __init__(self, cfg: GuardCfg):
        self.cfg = cfg
        self.reset()

    def reset(self):
        """Start the state over."""
        # control steps played in the state
        self.steps = 0
        # best error seen in the state
        self.best = math.inf
        # steps since the best error last improved
        self.since_progress = 0
        # consecutive steps within the strict tolerance
        self.strict_run = 0

    def update(self, error: float, ready: bool = True) -> Outcome | None:
        """Count one control step; the outcome when the state ends at this step, ``None`` while it goes on."""
        cfg = self.cfg
        self.steps += 1
        if error < self.best - cfg.progress or self.best == math.inf:
            self.best = error
            self.since_progress = 0
        else:
            self.since_progress += 1
        within_strict = cfg.strict is not None and error <= cfg.strict and ready
        self.strict_run = self.strict_run + 1 if within_strict else 0
        if self.strict_run >= cfg.hold:
            return Outcome.STRICT
        within_soft = ready and error <= cfg.soft
        if within_soft and self.since_progress >= cfg.stall:
            return Outcome.STALLED
        if self.steps >= cfg.budget:
            return Outcome.BUDGET if within_soft else Outcome.FAILED
        return None
