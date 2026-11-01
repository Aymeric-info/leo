"""Configuration of the incremental joint position action."""

from isaaclab.envs.mdp.actions.actions_cfg import JointActionCfg
from isaaclab.utils import configclass


@configclass
class IncrementalJointPositionActionCfg(JointActionCfg):
    """Joint position action whose scaled command is added to the previous position target."""

    class_type: type | str = "{DIR}.actions:IncrementalJointPositionAction"
