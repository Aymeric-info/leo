"""Checks that the brush tasks are registered with gym and point at loadable task and agent configurations."""

import gymnasium as gym

import isaacbrush.tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

TASKS = ["Leo-Brush-SO101"] + [f"Leo-Brush-{name}-SO101" for name in ("Grasp", "Carry", "Stow", "Mission")]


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


def test_agent_reads_the_maneuver_one_hot_where_the_task_puts_it():
    from isaaclab.managers import ObservationTermCfg

    from isaacbrush.mdp.maneuver_cfg import MANEUVERS
    from isaacbrush.tasks.so101.maneuver_env_cfg import BrushEnvCfg

    agent = load_cfg_from_registry("Leo-Brush-SO101", "rsl_rl_cfg_entry_point")
    assert tuple(agent.algorithm.task_names) == MANEUVERS
    # dimension of each actor term before the one-hot
    dims = {"target_offset": 6, "brush_hold": 1, "arm_pos": 3, "jar_pos": 6, "joint_pos": 6}
    policy = BrushEnvCfg().observations.policy
    terms = [name for name, term in vars(policy).items() if isinstance(term, ObservationTermCfg)]
    start = terms.index("maneuver")
    assert all(name in dims for name in terms[:start])
    offset = sum(dims[name] for name in terms[:start])
    assert tuple(agent.algorithm.task_encoding_slice) == (offset, offset + len(MANEUVERS))
