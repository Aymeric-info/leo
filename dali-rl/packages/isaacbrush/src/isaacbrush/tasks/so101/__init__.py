"""SO-101 brush task registration: policy A on every maneuver, one expert task per maneuver, and the mission task
that plays policy A on the maneuvers in a row.

The agent configurations are named by module path and resolved by Isaac Lab when a run starts.
"""

import gymnasium as gym

AGENTS = "dali.rsl_rl_ppo_cfg"
"""Module of the RSL-RL runner configurations."""

TASKS = {
    "": "Brush",
    "-Grasp": "BrushGrasp",
    "-Carry": "BrushCarry",
    "-Stow": "BrushStow",
    "-Mission": "BrushMission",
}
"""Suffix of each task identifier, and prefix of its environment configuration class."""

AGENT_CFGS = {"": "Brush", "-Grasp": "Grasp", "-Carry": "Carry", "-Stow": "Stow", "-Mission": "Brush"}
"""Suffix of each task identifier, and prefix of its runner configuration class."""

for suffix, env_cfg in TASKS.items():
    gym.register(
        id=f"Leo-Brush{suffix}-SO101",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.maneuver_env_cfg:{env_cfg}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{AGENTS}:{AGENT_CFGS[suffix]}PPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
