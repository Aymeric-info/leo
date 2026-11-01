"""SO-101 brush task registration: the grasp, carry and stow maneuvers of policy A.

The agent configurations are named by module path and resolved by Isaac Lab when a run starts.
"""

import gymnasium as gym

AGENTS = "dali.rsl_rl_ppo_cfg"
"""Module of the RSL-RL runner configurations."""

for maneuver in ("Grasp", "Carry", "Stow"):
    gym.register(
        id=f"Leo-Brush-{maneuver}-SO101",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.maneuver_env_cfg:Brush{maneuver}EnvCfg",
            "rsl_rl_cfg_entry_point": f"{AGENTS}:{maneuver}PPORunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
