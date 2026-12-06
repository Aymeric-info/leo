"""RMA settings common to the agents of policies A and B (``dali.rma``): the extrinsics encoder, the RSL-RL actor
model of policy A that reads it, and the adaptation phase."""

from isaaclab.utils import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg

RMA_HISTORY = 30
"""Control steps of the proprioceptive history the ``-RMA`` tasks stack."""

PARAMS_GROUP = "rma_params"
"""Observation group of the columns of the privileged vector the extrinsics encoder reads."""

HISTORY_GROUP = "rma_history"
"""Observation group of the proprioceptive history."""

DR_GROUP = "dr_params"
"""Observation group of the whole privileged vector, read by policy A's critic."""

RMA = {
    "z_dim": 8,
    "hidden": [256, 128],
    "steps": RMA_HISTORY,
    "channels": 32,
    "convs": [[6, 2], [4, 1], [4, 1]],
    "params_group": PARAMS_GROUP,
    "history_group": HISTORY_GROUP,
    "source": "params",
}
"""Extrinsics encoder: width of z, hidden layers of mu, history steps, channels and convolutions (kernel, stride) of
phi, observation groups read, source of z at construction."""

ADAPT = {"train_every": 32, "epochs": 1, "mini_batches": 4, "learning_rate": 5.0e-3, "lr_step": 200, "lr_gamma": 0.1}
"""Phase 2: control steps collected per iteration, passes and mini-batches over them, Adam step and its decay (factor
``lr_gamma`` every ``lr_step`` iterations)."""

ADAPT_ITERATIONS = 600
"""Iterations of phase 2."""

ADAPT_SAVE_INTERVAL = 100
"""Iterations between two checkpoints of phase 2."""


@configclass
class RmaMLPModelCfg(RslRlMLPModelCfg):
    """MLP model whose MLP reads the observation groups followed by RMA's z."""

    class_name: str = "dali.rma:RmaMLPModel"

    rma: dict = RMA
    """Settings of the extrinsics encoder."""
