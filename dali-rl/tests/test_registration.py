"""Checks that the brush tasks are registered with gym and point at loadable task and agent configurations, and that
the ``-RMA`` tasks and their agents agree on the groups and the history RMA reads."""

import gymnasium as gym

import isaacbrush.tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

TASKS = ["Leo-Brush-SO101"] + [f"Leo-Brush-{name}-SO101" for name in ("Grasp", "Carry", "Stow", "Mission")]
RMA_TASKS = [task.replace("-SO101", "-RMA-SO101") for task in TASKS + ["Leo-Paint-SO101", "Leo-Paint-Straight-SO101"]]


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


def test_paint_registration_names_the_imagination_runner():
    for task, env_cfg in (("Leo-Paint-SO101", "PaintEnvCfg"), ("Leo-Paint-Straight-SO101", "PaintStraightEnvCfg")):
        spec = gym.spec(task)
        assert spec.kwargs["env_cfg_entry_point"].endswith(f"paint_env_cfg:{env_cfg}")
        agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
        assert agent.class_name == "dali.imagination_runner:ImaginationRunner"
        assert agent.model_term == "paint"


def test_straight_task_starts_from_the_straight_library():
    from isaacbrush.tasks.so101.paint_env_cfg import STRAIGHT_LIBRARY, PaintEnvCfg, PaintStraightEnvCfg

    straight = PaintStraightEnvCfg().events.reset_from_library.params["path"]
    assert straight.endswith(f"{STRAIGHT_LIBRARY}.pt")
    assert PaintEnvCfg().events.reset_from_library.params["path"] != straight


def test_paint_agent_reads_the_groups_the_task_provides():
    from isaacbrush.tasks.so101.paint_env_cfg import GROUPS, PaintEnvCfg

    agent = load_cfg_from_registry("Leo-Paint-SO101", "rsl_rl_cfg_entry_point")
    observations = PaintEnvCfg().observations
    for groups in agent.obs_groups.values():
        assert all(name in GROUPS and getattr(observations, name) is not None for name in groups)
    assert set(agent.actor_network.encoders) <= set(GROUPS)


def test_agent_reads_the_advantage_group_one_hot_where_the_task_puts_it():
    from isaaclab.managers import ObservationTermCfg

    from isaacbrush.mdp.maneuver_cfg import ADVANTAGE_GROUPS
    from isaacbrush.tasks.so101.maneuver_env_cfg import BrushEnvCfg

    agent = load_cfg_from_registry("Leo-Brush-SO101", "rsl_rl_cfg_entry_point")
    assert tuple(agent.algorithm.task_names) == ADVANTAGE_GROUPS
    group = getattr(BrushEnvCfg().observations, agent.algorithm.task_encoding_obs_group)
    terms = [name for name, term in vars(group).items() if isinstance(term, ObservationTermCfg)]
    assert terms == ["advantage_group"]
    assert tuple(agent.algorithm.task_encoding_slice) == (0, len(ADVANTAGE_GROUPS))
    # the group feeds no network
    assert all(agent.algorithm.task_encoding_obs_group not in groups for groups in agent.obs_groups.values())


def test_rma_tasks_name_both_phases():
    from isaacbrush.tasks.so101 import ADAPT_ENTRY_POINT

    for task in RMA_TASKS:
        spec = gym.spec(task)
        assert "Rma" in spec.kwargs["env_cfg_entry_point"]
        phase_one = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
        phase_two = load_cfg_from_registry(task, ADAPT_ENTRY_POINT)
        assert phase_two.class_name == "dali.rma:AdaptationRunner"
        assert phase_two.policy_class_name == phase_one.class_name


def test_rma_agents_read_the_groups_and_history_the_tasks_stack():
    from isaacbrush.tasks.so101.maneuver_env_cfg import PROPRIO_JOINTS, RMA_HISTORY, ManeuverActionsCfg
    from dali.rma_cfg import DR_GROUP, HISTORY_GROUP, PARAMS_GROUP, RMA
    from dali.rma_cfg import RMA_HISTORY as AGENT_HISTORY

    assert RMA_HISTORY == AGENT_HISTORY == RMA["steps"]
    for task in RMA_TASKS:
        env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
        observations = env_cfg.observations
        history = getattr(observations, HISTORY_GROUP)
        assert history.history_length == RMA_HISTORY and history.history_order == "time"
        assert getattr(observations, PARAMS_GROUP) is not None
        agent = load_cfg_from_registry(task, "rsl_rl_cfg_entry_point")
        rma = agent.actor.rma if hasattr(agent, "actor") else agent.actor_network.rma
        assert (rma["params_group"], rma["history_group"]) == (PARAMS_GROUP, HISTORY_GROUP)
        assert env_cfg.dr is not None
        if hasattr(agent, "actor"):
            # policy A's critic reads the whole privileged vector
            assert DR_GROUP in agent.obs_groups["critic"] and getattr(observations, DR_GROUP) is not None
    # the frame: sensed position and velocity of the joints, the arm target gap, the whole action
    actions = ManeuverActionsCfg()
    assert len(PROPRIO_JOINTS) == len(actions.arm.joint_names) + len(actions.gripper.joint_names)


def test_rma_paint_tasks_carry_the_privileged_vector_in_the_context():
    for task in ("Leo-Paint-RMA-SO101", "Leo-Paint-Straight-RMA-SO101"):
        env_cfg = load_cfg_from_registry(task, "env_cfg_entry_point")
        model = env_cfg.commands.paint.model
        assert model.domain_params and model.rma_params
        assert not env_cfg.dr.get("env", {}).get("camera", {}).get("enabled", True)
        assert env_cfg.events.reset_from_library.params["path"].endswith("_rma.pt")
    plain = load_cfg_from_registry("Leo-Paint-SO101", "env_cfg_entry_point")
    assert not plain.commands.paint.model.domain_params
