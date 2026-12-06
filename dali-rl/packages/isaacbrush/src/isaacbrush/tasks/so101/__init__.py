"""SO-101 brush task registration: policy A on every maneuver, one expert task per maneuver, the mission task that
plays policy A on the maneuvers in a row, the paint tasks of policy B (every painting, one straight stroke), the
``-RMA`` variant of each (whole domain randomization, RMA's groups), and the paint mission that plays policies A and B
in one environment.

The agent configurations are named by module path and resolved by Isaac Lab when a run starts. An ``-RMA`` task names
two: ``rsl_rl_cfg_entry_point`` trains the policy with its extrinsics encoder (RMA phase 1), and
``rsl_rl_adapt_cfg_entry_point`` trains its adaptation module from a phase-1 checkpoint (RMA phase 2).
"""

import gymnasium as gym

AGENTS = "dali.rsl_rl_ppo_cfg"
"""Module of the RSL-RL runner configurations."""

ADAPT_ENTRY_POINT = "rsl_rl_adapt_cfg_entry_point"
"""Agent entry point of RMA's phase 2 in the ``-RMA`` tasks."""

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
    gym.register(
        id=f"Leo-Brush{suffix}-RMA-SO101",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.maneuver_env_cfg:{env_cfg}RmaEnvCfg",
            "rsl_rl_cfg_entry_point": f"{AGENTS}:{AGENT_CFGS[suffix]}RmaPPORunnerCfg",
            ADAPT_ENTRY_POINT: f"{AGENTS}:{AGENT_CFGS[suffix]}RmaAdaptRunnerCfg",
            "default_agent": "rsl_rl",
        },
    )

PAINT_TASKS = {"": "Paint", "-Straight": "PaintStraight"}
"""Suffix of each paint task identifier, and prefix of its environment and runner configuration classes."""

for suffix, name in PAINT_TASKS.items():
    gym.register(
        id=f"Leo-Paint{suffix}-SO101",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.paint_env_cfg:{name}EnvCfg",
            "rsl_rl_cfg_entry_point": f"dali.paint_cfg:{name}RunnerCfg",
            "default_agent": "rsl_rl",
        },
    )
    gym.register(
        id=f"Leo-Paint{suffix}-RMA-SO101",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.paint_env_cfg:{name}RmaEnvCfg",
            "rsl_rl_cfg_entry_point": f"dali.paint_cfg:{name}RmaRunnerCfg",
            ADAPT_ENTRY_POINT: f"dali.paint_cfg:{name}RmaAdaptRunnerCfg",
            "default_agent": "rsl_rl",
        },
    )

# played by an outside orchestrator with the checkpoints of the brush and paint tasks: no agent of its own
gym.register(
    id="Leo-Paint-Mission-SO101",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={"env_cfg_entry_point": f"{__name__}.paint_mission_env_cfg:PaintMissionEnvCfg"},
)
