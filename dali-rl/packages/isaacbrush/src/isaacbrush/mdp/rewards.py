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
    """Hold the brush in the standard grasp when asked to, or do not hold it when asked not to.

    Equals ``h * held * (1 - tanh(g / std)) + (1 - h) * (1 - held)``, where ``h`` is the hold command, ``held``
    the held flag and ``g`` the mean distance of the brush top and tip to their standard-grasp position.
    """
    command: ManeuverCommand = env.command_manager.get_term(command_name)
    hold = command.hold_command()
    held = command.brush_held().float()
    return hold * held * (1.0 - torch.tanh(command.grasp_gap() / std)) + (1.0 - hold) * (1.0 - held)


def target_precision(env: ManagerBasedRLEnv, scale: float, command_name: str = "maneuver") -> torch.Tensor:
    """1 - tanh(e / scale), where e is the larger of the distances of the brush top and tip to their success region,
    each in units of its size (below 1 at the target); 0 for a maneuver whose success is not a distance (stow)."""
    command: ManeuverCommand = env.command_manager.get_term(command_name)
    graded = (command.success_radii() > 0.0).all(dim=1)
    error = command.target_errors().amax(dim=1)
    return graded.float() * (1.0 - torch.tanh(error / scale))


def progress(env: ManagerBasedRLEnv, command_name: str = "maneuver") -> torch.Tensor:
    """Share of the maneuver done: ``(k + s) / n``, where ``n`` is the number of targets of the maneuver, ``k`` those
    already reached and ``s`` whether the success condition holds on the current target."""
    command: ManeuverCommand = env.command_manager.get_term(command_name)
    done = command.targets_done().float() + command.success_now().float()
    return done / command.targets_total.float()


def release(env: ManagerBasedRLEnv, command_name: str = "maneuver") -> torch.Tensor:
    """Let go of the brush when its release is asked for, the more softly the better; paid once per episode.

    Equals ``1 - tanh(v / landing_speed)`` at the first step the gripper is commanded open while the release is
    asked for, where ``v`` is the speed the brush would reach the jar floor at, worked out before that step.
    """
    command: ManeuverCommand = env.command_manager.get_term(command_name)
    softness = 1.0 - torch.tanh(command.drop_speed / command.cfg.landing_speed)
    return command.let_go_event().float() * softness


def gripper_switch(env: ManagerBasedRLEnv, command_name: str = "maneuver") -> torch.Tensor:
    """1 at each step the gripper command changes between open and closed."""
    command: ManeuverCommand = env.command_manager.get_term(command_name)
    return command.switch_event().float()

