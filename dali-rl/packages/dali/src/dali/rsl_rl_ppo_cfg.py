"""RSL-RL PPO configurations of the SO-101 brush tasks: the OmniReset runner for policy A, with its early stop.

Policy A on every maneuver normalizes the advantages separately for each advantage group (the maneuvers, carry split
into the episodes that dip the brush and the others); the experts of one maneuver use plain PPO.
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

MANEUVER_HIDDEN_DIMS = [512, 256, 128, 64]
"""Hidden layers of the maneuver actor and critic."""

EARLY_STOP = {"prefix": "Metrics/bank/", "threshold": 0.95, "patience": 50}
"""Training stops once every per-bank success rate has stayed at or above ``threshold`` for ``patience`` iterations."""

ADVANTAGE_GROUPS = ("grasp", "carry", "dip", "stow")
"""Advantage groups in the order of their one-hot."""

BALANCE_GROUP = "balance"
"""Observation group holding the advantage group one-hot alone."""

PPO = {
    "value_loss_coef": 1.0,
    "use_clipped_value_loss": True,
    "clip_param": 0.2,
    "entropy_coef": 0.006,
    "num_learning_epochs": 5,
    "num_mini_batches": 4,
    "learning_rate": 1.0e-4,
    "schedule": "adaptive",
    "gamma": 0.99,
    "lam": 0.95,
    "desired_kl": 0.01,
    "max_grad_norm": 1.0,
}
"""PPO settings of every brush task."""


@configclass
class ManeuverBalancedPpoCfg(RslRlPpoAlgorithmCfg):
    """PPO whose advantages are normalized separately for each advantage group, read from its own observation group."""

    class_name: str = "isaaclab_tasks.contrib.multitask_manipulation.agents.ppo:TaskBalancedPPO"

    task_names: tuple[str, ...] = ADVANTAGE_GROUPS
    """Advantage groups in the order of the one-hot."""

    task_encoding_obs_group: str = BALANCE_GROUP
    """Observation group holding the one-hot."""

    task_encoding_slice: tuple[int, int] = (0, len(ADVANTAGE_GROUPS))
    """Half-open slice of the one-hot in the observation group."""


@configclass
class ManeuverPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """MLP actor with a predicted action standard deviation, asymmetric MLP critic, PPO."""

    num_steps_per_env = 32
    max_iterations = 1000
    save_interval = 100
    experiment_name = "brush_maneuver_so101"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    early_stop: dict | None = EARLY_STOP
    """Stop condition read by :class:`dali.early_stop.EarlyStopRunner`; ``None`` trains for ``max_iterations``."""
    actor = RslRlMLPModelCfg(
        hidden_dims=MANEUVER_HIDDEN_DIMS,
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.HeteroscedasticGaussianDistributionCfg(
            init_std=1.0, std_type="log", std_range=(0.001, 2.0)
        ),
    )
    critic = RslRlMLPModelCfg(hidden_dims=MANEUVER_HIDDEN_DIMS, activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(**PPO)


@configclass
class BrushPPORunnerCfg(ManeuverPPORunnerCfg):
    """Policy A on every maneuver: advantages normalized per advantage group."""

    experiment_name = "brush_so101"
    algorithm = ManeuverBalancedPpoCfg(**PPO)


@configclass
class GraspPPORunnerCfg(ManeuverPPORunnerCfg):
    experiment_name = "brush_grasp_so101"


@configclass
class CarryPPORunnerCfg(ManeuverPPORunnerCfg):
    experiment_name = "brush_carry_so101"


@configclass
class StowPPORunnerCfg(ManeuverPPORunnerCfg):
    experiment_name = "brush_stow_so101"
