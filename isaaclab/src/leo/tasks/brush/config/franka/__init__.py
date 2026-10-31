"""Franka brush task registration."""

import gymnasium as gym

from . import agents

gym.register(
    id="Leo-Brush-Franka",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:BrushFrankaEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:BrushPPORunnerCfg",
        "default_agent": "rsl_rl",
    },
)
