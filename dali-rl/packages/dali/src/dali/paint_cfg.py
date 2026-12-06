"""Agent configurations of the paint tasks (policy B): the imagination runner, its networks and its learning settings.

The task registration names :class:`PaintRunnerCfg` by string; ``scripts/train.py`` builds the runner it names. The
RMA variants of the ``-RMA`` tasks give the actor RMA's extrinsics encoder (phase 1), or train its adaptation module
from a phase-1 checkpoint (phase 2, ``dali.rma.AdaptationRunner``).
"""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg

from .rma_cfg import ADAPT, ADAPT_ITERATIONS, ADAPT_SAVE_INTERVAL, HISTORY_GROUP, PARAMS_GROUP, RMA

FOVEA_ENCODER = {"channels": [16, 32, 32], "kernels": [5, 3, 3], "strides": [2, 2, 2]}
"""Convolutions of the fovea crop."""

PERIPHERY_ENCODER = {"channels": [16, 32], "kernels": [3, 3], "strides": [2, 2]}
"""Convolutions of the block-averaged window."""

HIDDEN_DIMS = [512, 256, 128]
"""Hidden layers of the actor and critic MLPs."""


@configclass
class NetworkCfg:
    """Image encoders per image group, then an MLP."""

    encoders: dict = {"fovea": FOVEA_ENCODER, "periphery": PERIPHERY_ENCODER}
    """Convolutions of each image group: ``channels``, ``kernels``, ``strides``."""

    hidden_dims: list[int] = HIDDEN_DIMS
    """Hidden layers of the MLP."""


@configclass
class WorldModelCfg:
    """Learned rigid dynamics."""

    hidden_dims: list[int] = [512, 512, 512]
    """Hidden layers of the dynamics MLP."""

    learning_rate: float = 1.0e-3
    """Adam step size."""

    window: int = 8
    """Steps of a training window, the model rolling out on its own predictions."""

    batches: int = 4
    """Gradient steps per iteration."""

    batch_size: int = 1024
    """Windows per gradient step."""

    warmup_updates: int = 20000
    """Gradient steps on the data of the warm-up and the recorded executions, before the first policy update."""

    recorded_share: float = 0.25
    """Share of each batch drawn from the executions recorded by the task, when it has some."""

    max_grad_norm: float = 1.0
    """Bound on the gradient norm."""


@configclass
class ImaginationAlgorithmCfg:
    """Short-horizon analytic-gradient actor-critic."""

    class_name: str = "ShortHorizonActorCritic"

    horizon: int = 16
    """Imagined control steps per rollout."""

    num_rollouts: int = 1024
    """Imagined rollouts per policy update."""

    gamma: float = 0.99
    lam: float = 0.95

    actor_learning_rate: float = 2.0e-4
    """Adam step size of the actor, decayed to zero along a cosine over the training."""

    critic_learning_rate: float = 2.0e-4
    """Adam step size of the critic, decayed the same way."""

    max_grad_norm: float = 1.0
    """Bound on the norm of the actor gradient."""

    max_grad_value: float = 0.1
    """Bound on each component of the actor gradient, after the norm bound."""

    critic_epochs: int = 5
    critic_mini_batches: int = 4

    action_noise: float = 0.1
    """Standard deviation of the Gaussian noise on the actions taken in the simulator."""

    initial_action: list[float] = [0.0, 0.0, 0.0, 0.0, 0.0, -2.0]
    """Initial bias of the actor output before its hyperbolic tangent."""

    dynamics_capacity: int = 500
    """Control steps per environment in the dynamics buffer."""

    start_capacity: int = 32
    """Task states per environment in the start buffer."""

    warmup_steps: int = 64
    """Control steps collected before the first update."""


@configclass
class PaintRunnerCfg(RslRlBaseRunnerCfg):
    """Imagination runner of ``Leo-Paint-SO101``."""

    class_name: str = "dali.imagination_runner:ImaginationRunner"

    model_term: str = "paint"
    """Command term whose ``model`` attribute is the task model handed to the agent."""

    num_steps_per_env = 1
    max_iterations = 20000
    save_interval = 1000
    experiment_name = "paint_so101"
    empirical_normalization = False
    obs_groups = {
        "actor": ["fovea", "periphery", "policy"],
        "critic": ["fovea", "periphery", "policy", "state", "context"],
    }

    log_interval: int = 10
    """Iterations between two writes of the logs."""

    model_eval_interval: int = 100
    """Iterations between two measures of the dynamics on 16-step windows."""

    actor_network: NetworkCfg = NetworkCfg()
    critic_network: NetworkCfg = NetworkCfg()
    world_model: WorldModelCfg = WorldModelCfg()
    algorithm: ImaginationAlgorithmCfg = ImaginationAlgorithmCfg()


@configclass
class PaintStraightRunnerCfg(PaintRunnerCfg):
    """Imagination runner of ``Leo-Paint-Straight-SO101``, one straight stroke."""

    max_iterations = 5000
    experiment_name = "paint_straight_so101"


##
# RMA
##

RMA_ACTOR_GROUPS = ["fovea", "periphery", "policy", PARAMS_GROUP, HISTORY_GROUP]
"""Observation groups of the RMA actor: those of the paint actor, then the privileged vector and the history."""

@configclass
class RmaNetworkCfg(NetworkCfg):
    """Image encoders, then an MLP that also reads RMA's z."""

    rma: dict = RMA
    """Settings of the extrinsics encoder (``dali.rma.Extrinsics``)."""


@configclass
class PaintRmaRunnerCfg(PaintRunnerCfg):
    """Imagination runner of ``Leo-Paint-RMA-SO101``, RMA phase 1: the actor reads z; the critic and the dynamics read
    the context, which ends with the privileged vector."""

    experiment_name = "paint_rma_so101"
    obs_groups = {"actor": RMA_ACTOR_GROUPS, "critic": ["fovea", "periphery", "policy", "state", "context"]}
    actor_network: RmaNetworkCfg = RmaNetworkCfg()


@configclass
class PaintStraightRmaRunnerCfg(PaintRmaRunnerCfg):
    """Imagination runner of ``Leo-Paint-Straight-RMA-SO101``, RMA phase 1."""

    max_iterations = 5000
    experiment_name = "paint_straight_rma_so101"


@configclass
class PaintRmaAdaptRunnerCfg(PaintRmaRunnerCfg):
    """RMA phase 2 of policy B."""

    class_name: str = "dali.rma:AdaptationRunner"
    policy_class_name: str = "dali.imagination_runner:ImaginationRunner"
    """Runner of the phase-1 policy."""
    adapt: dict = ADAPT
    """Settings of phase 2."""
    experiment_name = "paint_rma_adapt_so101"
    max_iterations = ADAPT_ITERATIONS
    save_interval = ADAPT_SAVE_INTERVAL


@configclass
class PaintStraightRmaAdaptRunnerCfg(PaintRmaAdaptRunnerCfg):
    experiment_name = "paint_straight_rma_adapt_so101"
