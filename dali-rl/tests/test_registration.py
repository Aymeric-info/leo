"""Checks that the brush tasks are registered with gym and point at loadable task and agent configurations."""

import gymnasium as gym

import isaacbrush.tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

TASKS = [f"Leo-Brush-{maneuver}-SO101" for maneuver in ("Grasp", "Carry", "Stow")]


def test_brush_registrations():
    for task in TASKS:
        spec = gym.spec(task)
        assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
        assert spec.kwargs["default_agent"] == "rsl_rl"
        assert spec.kwargs["env_cfg_entry_point"].startswith("isaacbrush.tasks.so101.")
        assert spec.kwargs["rsl_rl_cfg_entry_point"].startswith("dali.rsl_rl_ppo_cfg:")


def test_agent_configs_load():
    for task in TASKS:
        assert load_cfg_from_registry(task, "rsl_rl_cfg_entry_point") is not None
