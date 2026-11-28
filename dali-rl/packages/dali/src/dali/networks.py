"""Actor and critic of the imagination runner: a small convolutional encoder per image group, the vector groups
normalized by running statistics, then an MLP.

Observations are dictionaries (or tensordicts) of groups: images of shape (C, H, W) and vectors of shape (D,). The
actor is deterministic and ends with a hyperbolic tangent; the critic outputs one value.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import nn

from .world_model import RunningNorm, mlp


class ImageEncoder(nn.Module):
    """Convolutions with an activation after each, flattened."""

    def __init__(self, shape: Sequence[int], channels: Sequence[int], kernels: Sequence[int], strides: Sequence[int]):
        super().__init__()
        layers: list[nn.Module] = []
        width = shape[0]
        for out, kernel, stride in zip(channels, kernels, strides):
            layers += [nn.Conv2d(width, out, kernel, stride=stride, padding=kernel // 2), nn.ELU()]
            width = out
        layers.append(nn.Flatten())
        self.net = nn.Sequential(*layers)
        with torch.no_grad():
            self.dim = self.net(torch.zeros(1, *shape)).shape[1]

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.net(image)


class ObservationNet(nn.Module):
    """Encoders of the image groups and normalization of the vector groups, concatenated, then an MLP.

    Args:
        shapes: Shape of one sample of each observation group used, by group name.
        encoders: Convolutions of each image group: ``channels``, ``kernels`` and ``strides`` lists.
        hidden_dims: Widths of the hidden layers of the MLP.
        out_dim: Width of the output.
        squash: Whether the output goes through a hyperbolic tangent.
        out_bias: Initial bias of the output, one value per output, or ``None`` for zeros.
        out_scale: Factor on the initial weights of the output layer.
    """

    def __init__(
        self,
        shapes: Mapping[str, Sequence[int]],
        encoders: Mapping[str, Mapping[str, Sequence[int]]],
        hidden_dims: Sequence[int],
        out_dim: int,
        squash: bool = False,
        out_bias: Sequence[float] | None = None,
        out_scale: float = 1.0,
    ):
        super().__init__()
        self.image_groups = [name for name in shapes if len(shapes[name]) == 3]
        self.vector_groups = [name for name in shapes if len(shapes[name]) == 1]
        self.encoders = nn.ModuleDict({name: ImageEncoder(shapes[name], **encoders[name]) for name in self.image_groups})
        self.norms = nn.ModuleDict({name: RunningNorm(shapes[name][0]) for name in self.vector_groups})
        width = sum(encoder.dim for encoder in self.encoders.values()) + sum(shapes[n][0] for n in self.vector_groups)
        self.net = mlp([width, *hidden_dims, out_dim])
        last: nn.Linear = self.net[-1]
        with torch.no_grad():
            last.weight.mul_(out_scale)
            last.bias.zero_()
            if out_bias is not None:
                last.bias.copy_(torch.tensor(out_bias))
        self.squash = squash

    @property
    def groups(self) -> list[str]:
        return self.image_groups + self.vector_groups

    @torch.no_grad()
    def update_normalization(self, obs: Mapping[str, torch.Tensor]):
        """Fold a batch of observations into the statistics of the vector groups."""
        for name in self.vector_groups:
            self.norms[name].update(obs[name])

    def forward(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        features = [self.encoders[name](obs[name]) for name in self.image_groups]
        features += [self.norms[name](obs[name]) for name in self.vector_groups]
        out = self.net(torch.cat(features, dim=-1))
        return torch.tanh(out) if self.squash else out
