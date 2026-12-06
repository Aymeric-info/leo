"""Runner of the brush trainings: PPO that keeps its best model and stops once every logged success rate stays high.

Best model: after each iteration, when the mean return of the last ``window`` finished episodes (the
``Train/mean_reward`` curve) is above every earlier one, the model is saved as ``model_best.pt`` with that return and
its iteration. The return is only read once the window is full.

Early stop: the environment logs one success rate per reset bank under a common key prefix. Each iteration, the stop
takes the mean of every such rate over the iteration's steps; training stops when all of them have been at or above
the threshold for ``patience`` consecutive iterations. The runner saves the last model as at the normal end of
training.

The runner is used by ``scripts/train.py`` and ``scripts/play.py``, which run the Isaac Lab RSL-RL entry points with
:func:`create_runner`; that function also builds the runners other configurations name by string.
"""

from __future__ import annotations

import importlib
import os
import statistics
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.utils import to_dict
from isaaclab_rl.rsl_rl import create_rsl_rl_runner
from rsl_rl.runners import OnPolicyRunner

if TYPE_CHECKING:
    from isaaclab_rl.rsl_rl import RslRlBaseRunnerCfg
    from rsl_rl.env import VecEnv

BEST_MODEL = "model_best.pt"
"""File name of the best model, next to the periodic checkpoints."""


class EarlyStop:
    """Counts the consecutive iterations whose logged rates under ``prefix`` are all at or above ``threshold``."""

    def __init__(self, prefix: str, threshold: float, patience: int):
        self.prefix = prefix
        self.threshold = threshold
        self.patience = patience
        # consecutive iterations meeting the condition
        self.streak = 0
        # rates of the last iteration, by log key
        self.rates: dict[str, float] = {}

    def update(self, step_logs: list[dict]) -> bool:
        """Read the logs of one iteration's steps; whether the condition has held for ``patience`` iterations."""
        values: dict[str, list[float]] = {}
        for log in step_logs:
            for key, value in log.items():
                if key.startswith(self.prefix):
                    values.setdefault(key, []).append(torch.as_tensor(value, dtype=torch.float).mean().item())
        self.rates = {key: sum(v) / len(v) for key, v in values.items()}
        met = bool(self.rates) and min(self.rates.values()) >= self.threshold
        self.streak = self.streak + 1 if met else 0
        return self.streak >= self.patience


class BestReturn:
    """Best mean return over a full window of finished episodes, and the iteration it was reached at."""

    def __init__(self, window: int):
        self.window = window
        self.best = -float("inf")
        self.iteration = -1

    def update(self, returns: Sequence[float], iteration: int) -> bool:
        """Read the returns of the last finished episodes; whether their mean is a new best."""
        if len(returns) < self.window:
            return False
        mean = statistics.mean(returns)
        if mean <= self.best:
            return False
        self.best, self.iteration = mean, iteration
        return True


class _Converged(Exception):
    """Leaves the learning loop once the stop condition holds."""


class EarlyStopRunner(OnPolicyRunner):
    """On-policy runner that saves its best model, and stops when the ``early_stop`` settings are met."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu"):
        super().__init__(env, train_cfg, log_dir=log_dir, device=device)
        settings = train_cfg.get("early_stop")
        self.early_stop = EarlyStop(**settings) if settings else None
        self.best_return = BestReturn(self.logger.rewbuffer.maxlen)
        # the logger is called once per iteration with that iteration's step logs
        self._logger_log = self.logger.log
        self.logger.log = self._log_and_check

    @property
    def extrinsics(self):
        """RMA's extrinsics encoder of the actor, or ``None``."""
        from .rma import extrinsics_of

        return extrinsics_of(self.alg.get_policy())

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        try:
            super().learn(num_learning_iterations, init_at_random_ep_len)
        except _Converged:
            if self.logger.writer is not None:
                self.save(os.path.join(self.logger.log_dir, f"model_{self.current_learning_iteration}.pt"))
                self.logger.stop_logging_writer()

    def _log_and_check(self, *args, **kwargs) -> None:
        # the logger clears the step logs once written
        stop = self.early_stop is not None and self.early_stop.update(self.logger.ep_extras)
        self._logger_log(*args, **kwargs)
        iteration = self.current_learning_iteration
        if self.best_return.update(list(self.logger.rewbuffer), iteration) and self.logger.writer is not None:
            infos = {"best_return": self.best_return.best, "best_iteration": iteration}
            self.save(os.path.join(self.logger.log_dir, BEST_MODEL), infos=infos)
        if stop:
            rates = ", ".join(f"{key} {rate:.3f}" for key, rate in self.early_stop.rates.items())
            print(
                f"[INFO] Early stop at iteration {iteration}: every rate at or above "
                f"{self.early_stop.threshold} for {self.early_stop.patience} iterations ({rates})."
            )
            raise _Converged


def build_runner(env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu"):
    """The runner a configuration dictionary names: :class:`EarlyStopRunner` for ``OnPolicyRunner``, the class
    ``<module>:<Class>`` otherwise."""
    name = train_cfg["class_name"]
    if name == "OnPolicyRunner":
        return EarlyStopRunner(env, train_cfg, log_dir=log_dir, device=device)
    module, attribute = name.split(":")
    return getattr(importlib.import_module(module), attribute)(env, train_cfg, log_dir=log_dir, device=device)


def create_runner(
    env: VecEnv, agent_cfg: RslRlBaseRunnerCfg, log_dir: str | None = None
) -> OnPolicyRunner:
    """The dali runner for on-policy configurations, the runner named ``<module>:<Class>`` by the configuration,
    Isaac Lab's runner otherwise."""
    if agent_cfg.class_name == "OnPolicyRunner" or ":" in agent_cfg.class_name:
        return build_runner(env, to_dict(agent_cfg), log_dir=log_dir, device=agent_cfg.device)
    return create_rsl_rl_runner(env, agent_cfg, log_dir=log_dir)
