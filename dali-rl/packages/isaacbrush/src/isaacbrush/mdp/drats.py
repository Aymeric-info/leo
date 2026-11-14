"""DRATS task sampling: the maneuver of each episode is drawn by how far its return is from the best one reached.

Distributionally Robust Adaptive Task Sampling (Corrado, Huang and Hanna, 2026, https://arxiv.org/abs/2605.14350).
Each maneuver ``i`` has a normalized return gap ``g_i = (J_ref_i - J_i) / (J_ref_i - J_rand_i)``, clipped to [0, 1],
where ``J_i`` is the mean return of its last episodes, ``J_rand_i`` the mean return of its first episodes and
``J_ref_i`` its reference return: the larger of ``references[i]`` and the best mean return of a window. Once
``window`` episodes have finished, the draw probabilities ``q`` take one mirror-ascent step on
``E_q[g] - KL(q || uniform) / temperature``:

    q_i <- q_i * exp(step * (g_i - log(k * q_i) / temperature)) / Z

then the KL projection onto ``q_i >= floor``. A maneuver without finished episodes in a window keeps its last
estimate. The sampler only chooses which maneuver an episode plays; it never weighs the loss.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch


def project_floor(probs: torch.Tensor, floor: float) -> torch.Tensor:
    """KL projection of a distribution onto the distributions whose every probability is at least ``floor``.

    The projection is ``max(floor, c * p)``, with ``c`` set so that the probabilities sum to one.
    """
    if floor * len(probs) > 1.0:
        raise ValueError(f"floor {floor} is above the equal share of {len(probs)} maneuvers.")
    clamped = torch.zeros_like(probs, dtype=torch.bool)
    for _ in range(len(probs)):
        free = probs[~clamped]
        scale = (1.0 - floor * clamped.sum()) / free.sum()
        newly = ~clamped & (probs * scale < floor)
        if not newly.any():
            break
        clamped |= newly
    return torch.where(clamped, torch.full_like(probs, floor), probs * scale)


class DratsSampler:
    """Draw probabilities of the maneuvers, updated by DRATS from the returns of the finished episodes."""

    def __init__(
        self,
        names: Sequence[str],
        temperature: float,
        step: float,
        floor: float,
        window: int,
        references: dict[str, float],
    ):
        self.names = list(names)
        k = len(self.names)
        self.temperature = temperature
        self.step = step
        self.floor = floor
        self.window = window
        # draw probability of each maneuver
        self.probs = torch.full((k,), 1.0 / k, dtype=torch.float64)
        # mean return of the last window with episodes, of the first one, and the reference return
        self.returns = torch.full((k,), math.nan, dtype=torch.float64)
        self.random_returns = torch.full((k,), math.nan, dtype=torch.float64)
        self.references = torch.tensor([float(references[name]) for name in self.names], dtype=torch.float64)
        # normalized return gap of each maneuver
        self.gaps = torch.ones(k, dtype=torch.float64)
        # return sum and episode count of the current window
        self._sums = torch.zeros(k, dtype=torch.float64)
        self._counts = torch.zeros(k, dtype=torch.float64)

    def update(self, maneuvers: torch.Tensor, returns: torch.Tensor) -> bool:
        """Count finished episodes, each of shape (N,), and update the probabilities once a window is full.

        Args:
            maneuvers: Index of the maneuver of each episode, in the order of ``names``.
            returns: Return of each episode.

        Returns:
            Whether the probabilities were updated.
        """
        k = len(self.names)
        maneuvers = maneuvers.long().cpu()
        self._sums += torch.bincount(maneuvers, weights=returns.double().cpu(), minlength=k)
        self._counts += torch.bincount(maneuvers, minlength=k).double()
        if self._counts.sum() < self.window:
            return False

        played = self._counts > 0
        means = self._sums / self._counts.clamp(min=1.0)
        self.returns = torch.where(played, means, self.returns)
        self.random_returns = torch.where(played & self.random_returns.isnan(), means, self.random_returns)
        # the reference rises to the best mean return reached
        self.references = torch.where(played, torch.maximum(self.references, means), self.references)
        self._sums.zero_()
        self._counts.zero_()

        span = (self.references - self.random_returns).clamp(min=1e-6)
        gaps = ((self.references - self.returns) / span).clamp(0.0, 1.0)
        self.gaps = torch.where(self.returns.isnan(), torch.ones_like(gaps), gaps)
        ascent = self.gaps - torch.log(k * self.probs) / self.temperature
        logits = torch.log(self.probs) + self.step * ascent
        self.probs = project_floor(torch.softmax(logits, dim=0), self.floor)
        return True
