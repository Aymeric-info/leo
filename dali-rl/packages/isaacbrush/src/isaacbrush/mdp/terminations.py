"""Termination terms of the brush maneuver tasks."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .maneuver import ManeuverCommand


def brush_dropped(
    env: ManagerBasedRLEnv, maneuvers: Sequence[str] = ("carry", "stow"), command_name: str = "maneuver"
) -> torch.Tensor:
    """Gripper commanded open, or brush no longer held, while the maneuver asked to hold it when the action was chosen.

    Only environments playing one of ``maneuvers`` can end this way.
    """
    command: ManeuverCommand = env.command_manager.get_term(command_name)
    played = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in maneuvers:
        played |= command.plays(name)
    asked = played & (command.hold_command() > 0.5)
    return asked & (command.gripper_open() | ~command.brush_held())
