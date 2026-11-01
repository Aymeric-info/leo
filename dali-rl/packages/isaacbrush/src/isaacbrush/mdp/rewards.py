"""Reward terms of the brush maneuver tasks, shared by grasp, carry and stow."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .maneuver import ManeuverCommand


def target_dist(env: ManagerBasedRLEnv, std: float, command_name: str = "maneuver") -> torch.Tensor:
    """1 - tanh(d / std), where d is the mean distance of the brush top and tip to their target."""
    command: ManeuverCommand = env.command_manager.get_term(command_name)
    distance = torch.linalg.norm(command.target_offset_b(), dim=-1).mean(dim=1)
    return 1.0 - torch.tanh(distance / std)


def reach(env: ManagerBasedRLEnv, std: float, command_name: str = "maneuver") -> torch.Tensor:
    """Hold the brush in the standard grasp when asked to, or let go of it when asked to.

    Equals ``h * held * (1 - tanh(g / std)) + (1 - h) * (1 - held)``, where ``h`` is the hold command, ``held``
    the held flag and ``g`` the mean distance of the brush top and tip to their standard-grasp position.
    """
    command: ManeuverCommand = env.command_manager.get_term(command_name)
    hold = command.hold_command()
    held = command.brush_held().float()
    grasp_gap = torch.linalg.norm(command.grasp_points_b() - command.brush_points_b(), dim=-1).mean(dim=1)
    return hold * held * (1.0 - torch.tanh(grasp_gap / std)) + (1.0 - hold) * (1.0 - held)
