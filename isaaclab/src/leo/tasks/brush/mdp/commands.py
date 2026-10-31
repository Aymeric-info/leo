"""Target command of the brush task: a position sampled around the palette, in the robot root frame."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.utils.math import subtract_frame_transforms

from isaaclab_tasks.core.lift.mdp.commands.pose_commands import ObjectUniformPoseCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv

    from .commands_cfg import AnchoredUniformPoseCommandCfg


class AnchoredUniformPoseCommand(ObjectUniformPoseCommand):
    """Lift object pose command with the sampled position offset by the anchor's position."""

    cfg: AnchoredUniformPoseCommandCfg

    def __init__(self, cfg: AnchoredUniformPoseCommandCfg, env: ManagerBasedEnv):
        super().__init__(cfg, env)
        self.anchor = env.scene[cfg.anchor_name]

    def _resample_command(self, env_ids: Sequence[int]):
        super()._resample_command(env_ids)
        # anchor position in the robot root frame
        anchor_pos_b, _ = subtract_frame_transforms(
            self.robot.data.root_pos_w.torch[env_ids],
            self.robot.data.root_quat_w.torch[env_ids],
            self.anchor.data.root_pos_w.torch[env_ids],
        )
        self.pose_command_b[env_ids, :3] += anchor_pos_b
