"""Checks that the Leo tasks are registered with gym and point at loadable configurations."""

import gymnasium as gym

import leo.tasks  # noqa: F401


def test_brush_franka_registration():
    spec = gym.spec("Leo-Brush-Franka")
    assert spec.entry_point == "isaaclab.envs:ManagerBasedRLEnv"
    assert spec.kwargs["env_cfg_entry_point"] == "leo.tasks.brush.config.franka.env_cfg:BrushFrankaEnvCfg"
    assert spec.kwargs["default_agent"] == "rsl_rl"
