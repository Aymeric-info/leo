"""RSL-RL PPO configuration of the Franka brush task, reusing the Franka lift runner."""

from isaaclab.utils import configclass, replace

from isaaclab_tasks.core.lift.config.franka.agents.rsl_rl_ppo_cfg import FrankaPPORunnerCfg
from isaaclab_tasks.utils import PresetCfg


@configclass
class BrushPPORunnerCfg(PresetCfg):
    default = replace(FrankaPPORunnerCfg().default, experiment_name="brush_franka")
