"""Incremental joint position action of the brush maneuver tasks: the action moves the position target of the arm.

The target is the previous target plus the scaled action, so a zero action holds the pose commanded so far (the
way a position-controlled servo keeps its goal position) instead of the pose the arm sagged to. The target lives in
the frame the joint sensors read; the domain randomizer turns it into what the servos reach (delay, zero offset).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.joint_actions import JointAction

from ..dr.randomizer import randomizer

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from ..dr.randomizer import DomainRandomizer
    from .actions_cfg import IncrementalJointPositionActionCfg


class IncrementalJointPositionAction(JointAction):
    """Joint position targets that accumulate the scaled actions, kept within the soft joint limits."""

    cfg: IncrementalJointPositionActionCfg

    def __init__(self, cfg: IncrementalJointPositionActionCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        # position target of the joints, in the frame the sensors read
        self._target = torch.zeros_like(self._raw_actions)
        # target of the previous control step
        self._previous = torch.zeros_like(self._raw_actions)
        # physics steps applied since the last action
        self._substep = 0
        # environments whose target restarts from the joint positions at the next action
        self._restart = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self._randomizer: DomainRandomizer | None = None

    @property
    def randomizer(self) -> DomainRandomizer:
        if self._randomizer is None:
            self._randomizer = randomizer(self._env)
        return self._randomizer

    def _joint_pos(self) -> torch.Tensor:
        """Positions the sensors of the joints read, shape (num_envs, num_joints)."""
        return self.randomizer.joint_pos(self._joint_ids)

    @property
    def target(self) -> torch.Tensor:
        """Position target of the joints, shape (num_envs, num_joints): their sensed position where it restarts."""
        return torch.where(self._restart[:, None], self._joint_pos(), self._target)

    def target_gap(self) -> torch.Tensor:
        """Position target minus sensed position of the joints, shape (num_envs, num_joints)."""
        return self.target - self._joint_pos()

    def restore(self, env_ids: torch.Tensor, target: torch.Tensor):
        """Set the position target of some environments, in place of its restart from the joint positions."""
        self._target[env_ids] = target
        self._restart[env_ids] = False

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        self._target = torch.where(self._restart[:, None], self._joint_pos(), self._target)
        self._previous = self._target.clone()
        self._restart[:] = False
        limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
        self._target = (self._target + self._processed_actions).clamp(limits[..., 0], limits[..., 1])
        self._substep = 0

    def apply_actions(self):
        target = self.randomizer.target(self._joint_ids, self._target, self._previous, self._substep)
        self._asset.set_joint_position_target_index(target=target, joint_ids=self._joint_ids)
        self._substep += 1

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        if env_ids is None:
            self._restart[:] = True
        else:
            self._restart[env_ids] = True
