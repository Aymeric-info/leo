"""Imagined rollouts of the short-horizon analytic-gradient actor-critic, their objective and the critic targets.

From start states read in the simulator, the actor acts for ``H`` steps in imagination: the task's model observes
the state, the learned dynamics predicts the next mechanical state, and the task's model lays the paint and gives the
reward and the probability that the episode ends. Every step is differentiable, so the imagined return is maximized
by backpropagating it to the actor weights:

    J = E[ sum_{t<H} gamma^t c_t r_{t+1} + gamma^H c_H V(s_H) ],    c_0 = 1,  c_{t+1} = c_t (1 - d_{t+1})

The critic is fitted on the lambda-returns of the same rollouts, with fixed targets:

    R_t = r_{t+1} + gamma (1 - d_{t+1}) [(1 - lambda) V_{t+1} + lambda R_{t+1}],    R_H = V_H

The task model is any object with the methods ``observe(state)``, ``project(rigid, action, rigid_next)`` and
``advance(state, action, rigid_next)`` of the environment contract; states are tensordicts with ``rigid`` and
``context`` entries.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from .world_model import WorldModel


@dataclass
class Rollout:
    """What an imagined rollout leaves for the critic, all detached."""

    observations: list[dict[str, torch.Tensor]]
    """Critic observation groups of the states ``s_0`` to ``s_H``."""

    rewards: torch.Tensor
    """Rewards ``r_1`` to ``r_H``, shape (H, N)."""

    ends: torch.Tensor
    """Probabilities ``d_1`` to ``d_H`` that the episode ends, shape (H, N)."""

    survival: torch.Tensor
    """Survival weights ``c_0`` to ``c_H``, shape (H + 1, N)."""


def imagine(
    model: Any,
    world: WorldModel,
    actor: nn.Module,
    critic: nn.Module,
    start: Any,
    horizon: int,
    gamma: float,
) -> tuple[torch.Tensor, Rollout]:
    """Roll the actor out in imagination from ``start`` and return the imagined objective, to be maximized.

    Gradients reach the actor through the actions; the dynamics and the critic are only differentiated through.
    """
    state = start
    survival = torch.ones(state["rigid"].shape[0], device=state["rigid"].device)
    objective = torch.zeros_like(survival)
    observations, rewards, ends, weights = [], [], [], [survival]
    for step in range(horizon):
        obs = model.observe(state)
        observations.append({name: value.detach() for name, value in obs.items()})
        action = actor(obs)
        rigid = state["rigid"]
        rigid_next = world.step(rigid, action, state["context"], model.project)
        state, reward, end, _ = model.advance(state, action, rigid_next)
        objective = objective + gamma**step * survival * reward
        survival = survival * (1.0 - end)
        rewards.append(reward.detach())
        ends.append(end.detach())
        weights.append(survival.detach())
    obs = model.observe(state)
    observations.append({name: value.detach() for name, value in obs.items()})
    objective = objective + gamma**horizon * survival * critic(obs).squeeze(-1)
    rollout = Rollout(observations, torch.stack(rewards), torch.stack(ends), torch.stack(weights))
    return objective.mean(), rollout


def lambda_returns(
    values: torch.Tensor, rewards: torch.Tensor, ends: torch.Tensor, gamma: float, lam: float
) -> torch.Tensor:
    """Critic targets ``R_0`` to ``R_{H-1}``, shape (H, N), from the values ``V_0`` to ``V_H``, shape (H + 1, N)."""
    horizon = rewards.shape[0]
    targets = torch.empty_like(rewards)
    following = values[horizon]
    for step in reversed(range(horizon)):
        following = rewards[step] + gamma * (1.0 - ends[step]) * (
            (1.0 - lam) * values[step + 1] + lam * following
        )
        targets[step] = following
    return targets


@torch.no_grad()
def critic_targets(critic: nn.Module, rollout: Rollout, gamma: float, lam: float) -> torch.Tensor:
    """Lambda-returns of a rollout under the current critic, shape (H, N)."""
    values = torch.stack([critic(obs).squeeze(-1) for obs in rollout.observations])
    return lambda_returns(values, rollout.rewards, rollout.ends, gamma, lam)
