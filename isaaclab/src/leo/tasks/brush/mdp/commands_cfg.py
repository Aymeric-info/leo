"""Configuration of the palette-anchored target command."""

from dataclasses import MISSING

from isaaclab.utils import configclass

from isaaclab_tasks.core.lift.mdp.commands.pose_commands_cfg import ObjectUniformPoseCommandCfg


@configclass
class AnchoredUniformPoseCommandCfg(ObjectUniformPoseCommandCfg):
    """Uniform object pose command whose position ranges are offsets from an anchor asset's root position."""

    class_type: type | str = "{DIR}.commands:AnchoredUniformPoseCommand"

    anchor_name: str = MISSING
    """Scene asset the position ranges are measured from."""
