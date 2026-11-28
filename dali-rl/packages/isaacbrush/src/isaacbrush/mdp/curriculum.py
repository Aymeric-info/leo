"""Curriculum over the reset banks of a maneuver: starts move away from the goal as the policy succeeds.

The banks of a maneuver are ordered from the nearest to the farthest from the goal. The curriculum holds a level
between 0 and ``num_banks - 1`` (all banks, equal probabilities). Bank ``i`` enters the draw as the level goes from
``i - 1`` to ``i`` and keeps its full weight afterward, so the banks already learned stay in the mix. This draw is
mixed with the equal draw so that the first bank starts at ``initial_share`` of the episodes and every bank is played
from the start. The level rises by ``step`` each time the success rate over a window of finished episodes reaches
``threshold``.

One instance holds the state of one maneuver: a policy trained on several maneuvers keeps one per maneuver, each with
its own threshold (see :func:`maneuver_settings`).
"""

from __future__ import annotations

import torch


def maneuver_settings(curriculum: dict, maneuver: str) -> dict:
    """Settings of the curriculum of one maneuver: those shared by every maneuver, and the threshold of this one.

    Args:
        curriculum: Shared settings of :class:`BankCurriculum`, ``threshold`` mapping each maneuver to its threshold.
        maneuver: Name of the maneuver.
    """
    return {**curriculum, "threshold": curriculum["threshold"][maneuver]}


class BankCurriculum:
    """Level of a maneuver over its ordered banks, raised by the success of the episodes played at that level."""

    def __init__(
        self,
        num_banks: int,
        threshold: float,
        step: float,
        window: int,
        initial_level: float = 0.0,
        initial_share: float = 1.0,
    ):
        if num_banks > 1 and not 1.0 / num_banks <= initial_share <= 1.0:
            raise ValueError(f"initial_share must lie in [1/{num_banks}, 1], got {initial_share}.")
        self.max_level = float(num_banks - 1)
        # weight of the equal draw in the mix
        self.uniform_mix = (1.0 - initial_share) * num_banks / (num_banks - 1) if num_banks > 1 else 0.0
        self.threshold = threshold
        self.step = step
        self.window = window
        self.level = min(max(initial_level, 0.0), self.max_level)
        # successes and episodes counted in the current window
        self._successes = 0.0
        self._episodes = 0
        # success rate of the last full window
        self.rate = 0.0

    def weights(self, device: str | torch.device = "cpu") -> torch.Tensor:
        """Weight of each bank in the level draw, shape (num_banks,); the first bank always has weight 1."""
        index = torch.arange(int(self.max_level) + 1, device=device)
        return (self.level - index + 1.0).clamp(0.0, 1.0)

    def probs(self, device: str | torch.device = "cpu") -> torch.Tensor:
        """Probability of each bank, the level draw mixed with the equal draw, shape (num_banks,)."""
        weights = self.weights(device)
        equal = torch.full_like(weights, 1.0 / len(weights))
        return (1.0 - self.uniform_mix) * weights / weights.sum() + self.uniform_mix * equal

    def update(self, success: torch.Tensor) -> bool:
        """Count the outcomes of finished episodes, shape (N,), and raise the level when a window is full.

        Returns:
            Whether the level rose.
        """
        self._successes += success.float().sum().item()
        self._episodes += len(success)
        if self._episodes < self.window:
            return False
        self.rate = self._successes / self._episodes
        self._successes, self._episodes = 0.0, 0
        if self.rate < self.threshold or self.level >= self.max_level:
            return False
        self.level = min(self.level + self.step, self.max_level)
        return True
