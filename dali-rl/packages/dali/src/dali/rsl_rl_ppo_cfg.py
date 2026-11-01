"""RSL-RL PPO configurations of the SO-101 brush tasks: the OmniReset runner for policy A."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

MANEUVER_HIDDEN_DIMS = [512, 256, 128, 64]
"""Hidden layers of the maneuver actor and critic."""


@configclass
class ManeuverPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """MLP actor with a predicted action standard deviation, asymmetric MLP critic, PPO."""

    num_steps_per_env = 32
    max_iterations = 10000
    save_interval = 100
    experiment_name = "brush_maneuver_so101"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    actor = RslRlMLPModelCfg(
        hidden_dims=MANEUVER_HIDDEN_DIMS,
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.HeteroscedasticGaussianDistributionCfg(
            init_std=1.0, std_type="log", std_range=(0.001, 2.0)
        ),
    )
    critic = RslRlMLPModelCfg(hidden_dims=MANEUVER_HIDDEN_DIMS, activation="elu", obs_normalization=True)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.006,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class GraspPPORunnerCfg(ManeuverPPORunnerCfg):
    experiment_name = "brush_grasp_so101"


@configclass
class CarryPPORunnerCfg(ManeuverPPORunnerCfg):
    experiment_name = "brush_carry_so101"


@configclass
class StowPPORunnerCfg(ManeuverPPORunnerCfg):
    experiment_name = "brush_stow_so101"
