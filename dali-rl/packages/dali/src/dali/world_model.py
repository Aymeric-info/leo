"""Learned rigid dynamics of the imagination: an MLP predicting the change of the mechanical state over a control step.

The network reads the mechanical state, the action and the per-episode context, each normalized by running
statistics, and predicts the normalized change of the mechanical state. It is fitted on windows of consecutive
recorded steps: from the first recorded state it rolls out on its own predictions under the recorded actions, and
the loss is the squared error at every step of the window, each component divided by the spread of its one-step
change.

The task fixes what it knows exactly (``project``): the model only predicts, the task then puts its own values in
place of what follows from the action alone, such as the accumulated joint position target.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
from torch import nn

Project = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
"""``project(rigid, action, rigid_next)``: the predicted next state with the exactly known parts put in place."""


class RunningNorm(nn.Module):
    """Running mean and standard deviation of a batch of vectors, fixed during backpropagation."""

    def __init__(self, dim: int, eps: float = 1e-4, max_count: float = 1e7):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(0.0))
        self.eps = eps
        self.max_count = max_count

    @torch.no_grad()
    def update(self, values: torch.Tensor):
        """Fold a batch of shape (..., dim) into the statistics."""
        values = values.reshape(-1, values.shape[-1]).to(self.mean)
        count = values.shape[0]
        if count == 0:
            return
        mean, var = values.mean(dim=0), values.var(dim=0, unbiased=False)
        total = self.count + count
        delta = mean - self.mean
        self.mean += delta * count / total
        self.var = (self.var * self.count + var * count + delta.square() * self.count * count / total) / total
        self.count = total.clamp(max=self.max_count)

    @property
    def std(self) -> torch.Tensor:
        return (self.var + self.eps).sqrt()

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return (values - self.mean) / self.std

    def inverse(self, values: torch.Tensor) -> torch.Tensor:
        return values * self.std + self.mean


def mlp(dims: list[int], activation: type[nn.Module] = nn.ELU) -> nn.Sequential:
    """Fully connected layers of the given widths, an activation between two of them."""
    layers: list[nn.Module] = []
    for index, (width_in, width_out) in enumerate(zip(dims[:-1], dims[1:])):
        layers.append(nn.Linear(width_in, width_out))
        if index < len(dims) - 2:
            layers.append(activation())
    return nn.Sequential(*layers)


class WorldModel(nn.Module):
    """``rigid_next = rigid + delta``, the normalized ``delta`` predicted from the normalized rigid state, the action
    and the context."""

    def __init__(self, rigid_dim: int, action_dim: int, context_dim: int, hidden_dims: list[int]):
        super().__init__()
        self.rigid_norm = RunningNorm(rigid_dim)
        self.context_norm = RunningNorm(context_dim)
        self.delta_norm = RunningNorm(rigid_dim)
        self.net = mlp([rigid_dim + action_dim + context_dim, *hidden_dims, rigid_dim])

    @torch.no_grad()
    def update_normalization(self, rigid: torch.Tensor, context: torch.Tensor, rigid_next: torch.Tensor):
        """Fold recorded transitions into the input and output statistics."""
        self.rigid_norm.update(rigid)
        self.context_norm.update(context)
        self.delta_norm.update(rigid_next - rigid)

    def forward(self, rigid: torch.Tensor, action: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """Predicted mechanical state after one control step, shape (N, rigid_dim)."""
        inputs = torch.cat((self.rigid_norm(rigid), action, self.context_norm(context)), dim=-1)
        return rigid + self.delta_norm.inverse(self.net(inputs))

    def step(self, rigid: torch.Tensor, action: torch.Tensor, context: torch.Tensor, project: Project) -> torch.Tensor:
        """Predicted mechanical state after one control step, the exactly known parts set by the task."""
        return project(rigid, action, self(rigid, action, context))

    def rollout(
        self, rigid: torch.Tensor, actions: torch.Tensor, context: torch.Tensor, project: Project
    ) -> torch.Tensor:
        """States predicted from ``rigid`` (N, rigid_dim) under ``actions`` (N, k, action_dim), shape (N, k, rigid_dim)."""
        states = []
        for index in range(actions.shape[1]):
            rigid = self.step(rigid, actions[:, index], context, project)
            states.append(rigid)
        return torch.stack(states, dim=1)

    def loss(
        self, rigid: torch.Tensor, actions: torch.Tensor, context: torch.Tensor, project: Project
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Multi-step loss on recorded windows.

        Args:
            rigid: Recorded mechanical states, shape (N, k + 1, rigid_dim).
            actions: Recorded actions, shape (N, k, action_dim).
            context: Context of each window, shape (N, context_dim).
            project: The task's exact parts.

        Returns:
            The mean normalized squared error over the window, and the predicted states, shape (N, k, rigid_dim).
        """
        predicted = self.rollout(rigid[:, 0], actions, context, project)
        error = (predicted - rigid[:, 1:]) / self.delta_norm.std
        return error.square().mean(), predicted
