"""RMA (Kumar et al. 2021), common to policies A and B: the extrinsics encoder, the actor of policy A that reads it,
and the runner of the adaptation phase.

Phase 1 trains the policy under domain randomization with ``z = mu(p)``; phase 2 freezes everything but ``phi`` and
regresses ``phi(history)`` onto ``mu(p)`` while the policy acts on ``phi``'s own estimate.

    mu    the privileged vector p of the domain randomization (observation group ``params_group``, (N, P)) through an
          MLP (``hidden``, ELU) to ``z_dim``, tanh-bounded
    phi   the proprioceptive history (group ``history_group``, (N, steps x frame), oldest frame first): each frame
          through a Linear to ``channels`` (LeakyReLU), then 1-D convolutions over time (``convs``, kernel and stride
          of each, LeakyReLU), flattened, through a Linear to ``z_dim``, tanh-bounded

``source`` says which one the actor acts on: ``params`` (mu on the draw, phase 1) or ``history`` (phi, the real arm).
It is a buffer of the module, so a checkpoint acts on what it was trained for: phase 2 saves ``history``.

`RmaMLPModel` is the RSL-RL actor of policy A: its MLP reads the normalized observation groups followed by z, the
weights of z starting at zero so that the actor first computes what it would without it. Its JIT and ONNX exports
act on the source of the checkpoint: ``(obs, history)`` through phi, or ``(obs, params)`` through mu. The actor of policy B reads z the same way (``dali.networks.ObservationNet``).

`AdaptationRunner` is phase 2 for either policy: it builds the runner the configuration names in
``policy_class_name``, loads the phase-1 checkpoint into it, and trains phi on the frames that runner's deterministic
actor collects. Each iteration collects ``train_every`` steps of every environment, then takes ``epochs`` passes over
them in ``mini_batches``; Adam at ``learning_rate``, times ``lr_gamma`` every ``lr_step`` iterations. Its checkpoints
have the format of that runner's.
"""

from __future__ import annotations

import copy
import os
import statistics
import time
from collections import deque
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import torch
from torch import nn

from rsl_rl.models import MLPModel

if TYPE_CHECKING:
    from rsl_rl.env import VecEnv

SOURCES = ("params", "history")
"""What the actor's z comes from: mu on the privileged vector, or phi on the history."""


class AdaptationModule(nn.Module):
    """phi: history ``(B, steps x frame)``, oldest frame first, to ``(B, z_dim)``."""

    def __init__(self, steps: int, frame_dim: int, z_dim: int, channels: int, convs: Sequence[Sequence[int]]):
        super().__init__()
        self.steps, self.frame_dim = int(steps), int(frame_dim)
        self.project = nn.Sequential(nn.Linear(self.frame_dim, int(channels)), nn.LeakyReLU())
        layers: list[nn.Module] = []
        length = self.steps
        for kernel, stride in convs:
            if length < kernel:
                raise ValueError(f"AdaptationModule: a history of {steps} steps is too short for its convolutions")
            layers += [nn.Conv1d(int(channels), int(channels), int(kernel), int(stride)), nn.LeakyReLU()]
            length = (length - int(kernel)) // int(stride) + 1
        self.convs = nn.Sequential(*layers, nn.Flatten())
        self.out = nn.Linear(int(channels) * length, int(z_dim))

    def forward(self, history: torch.Tensor) -> torch.Tensor:
        frames = self.project(history.reshape(-1, self.steps, self.frame_dim))  # (B, steps, channels)
        return torch.tanh(self.out(self.convs(frames.transpose(1, 2))))


class Extrinsics(nn.Module):
    """mu and phi, and the source the actor's z comes from."""

    def __init__(
        self,
        params_dim: int,
        history_dim: int,
        z_dim: int,
        hidden: Sequence[int],
        steps: int,
        channels: int,
        convs: Sequence[Sequence[int]],
        params_group: str,
        history_group: str,
        source: str = "params",
    ):
        super().__init__()
        if params_dim <= 0:
            raise ValueError("Extrinsics: the privileged vector is empty, enable a domain-randomization group")
        if history_dim % steps:
            raise ValueError(f"Extrinsics: a history of width {history_dim} is not {steps} frames")
        self.z_dim = int(z_dim)
        self.params_group, self.history_group = params_group, history_group
        layers: list[nn.Module] = []
        width = int(params_dim)
        for units in hidden:
            layers += [nn.Linear(width, int(units)), nn.ELU()]
            width = int(units)
        layers += [nn.Linear(width, self.z_dim), nn.Tanh()]
        self.mu = nn.Sequential(*layers)
        self.phi = AdaptationModule(steps, history_dim // steps, self.z_dim, channels, convs)
        self.register_buffer("source_index", torch.tensor(0))
        self.set_source(source)

    @classmethod
    def from_shapes(cls, shapes: Mapping[str, Sequence[int]], **rma) -> Extrinsics:
        """The encoder of the observation groups of the given widths, settings of ``rma``."""
        return cls(shapes[rma["params_group"]][-1], shapes[rma["history_group"]][-1], **rma)

    def set_source(self, source: str) -> None:
        if source not in SOURCES:
            raise ValueError(f"Extrinsics: source must be one of {SOURCES}, got {source!r}")
        self.source = source
        self.source_index.fill_(SOURCES.index(source))

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)
        self.source = SOURCES[int(self.source_index)]

    def target(self, params: torch.Tensor) -> torch.Tensor:
        """mu on the privileged vector, without gradient: the regression target of phi."""
        with torch.no_grad():
            return self.mu(params)

    def forward(self, obs: Mapping[str, torch.Tensor]) -> torch.Tensor:
        if self.source == "history":
            return self.phi(obs[self.history_group])
        return self.mu(obs[self.params_group])


def extrinsics_of(module: nn.Module) -> Extrinsics | None:
    """The `Extrinsics` module inside a network, or ``None``."""
    return next((m for m in module.modules() if isinstance(m, Extrinsics)), None)


def neutral_init_(layer: nn.Linear, z_dim: int) -> None:
    """Zero the weights of the last ``z_dim`` inputs of a layer, so that it first ignores them."""
    with torch.no_grad():
        layer.weight[:, -z_dim:].zero_()


class RmaMLPModel(MLPModel):
    """RSL-RL MLP model whose MLP reads the normalized observation groups followed by RMA's z.

    Args:
        rma: Settings of the extrinsics encoder (`Extrinsics`): ``z_dim``, ``hidden``, ``steps``, ``channels``,
            ``convs``, ``params_group``, ``history_group``, ``source``.
    """

    def __init__(
        self,
        obs,
        obs_groups: dict[str, list[str]],
        obs_set: str,
        output_dim: int,
        hidden_dims: tuple[int, ...] | list[int] = (256, 256, 256),
        activation: str = "elu",
        obs_normalization: bool = False,
        distribution_cfg: dict | None = None,
        rma: dict | None = None,
    ):
        if rma is None:
            raise ValueError("RmaMLPModel: the `rma` settings are missing")
        # read by the MLP width before the module exists
        self.z_dim = int(rma["z_dim"])
        super().__init__(obs, obs_groups, obs_set, output_dim, hidden_dims, activation, obs_normalization, distribution_cfg)
        self.extrinsics = Extrinsics.from_shapes({name: obs[name].shape for name in obs.keys()}, **rma)
        neutral_init_(self.mlp[0], self.z_dim)

    def get_latent(self, obs, masks=None, hidden_state=None) -> torch.Tensor:
        latent = super().get_latent(obs, masks, hidden_state)
        return torch.cat((latent, self.extrinsics(obs)), dim=-1)

    def _get_latent_dim(self) -> int:
        return self.obs_dim + self.z_dim

    def as_jit(self) -> nn.Module:
        return _ExportRmaModel(self)

    def as_onnx(self, verbose: bool) -> nn.Module:
        return _ExportRmaModel(self)


class _ExportRmaModel(nn.Module):
    """Deterministic actor on the concatenated observation groups and the input of its source: the flattened history
    (phi) or the privileged columns (mu)."""

    is_recurrent: bool = False
    __jit_unused_properties__ = ["input_names", "output_names"]

    def __init__(self, model: RmaMLPModel):
        super().__init__()
        self.obs_normalizer = copy.deepcopy(model.obs_normalizer)
        extrinsics = model.extrinsics
        self.source = extrinsics.source
        self.encoder = copy.deepcopy(extrinsics.phi if self.source == "history" else extrinsics.mu)
        self.mlp = copy.deepcopy(model.mlp)
        if model.distribution is not None:
            self.deterministic_output = model.distribution.as_deterministic_output_module()
        else:
            self.deterministic_output = nn.Identity()
        self.input_size = model.obs_dim
        if self.source == "history":
            self.source_size = extrinsics.phi.steps * extrinsics.phi.frame_dim
        else:
            self.source_size = extrinsics.mu[0].in_features

    def forward(self, x: torch.Tensor, source: torch.Tensor) -> torch.Tensor:
        latent = torch.cat((self.obs_normalizer(x), self.encoder(source)), dim=-1)
        return self.deterministic_output(self.mlp(latent))

    @torch.jit.export
    def reset(self) -> None:
        pass

    def get_dummy_inputs(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.zeros(1, self.input_size), torch.zeros(1, self.source_size)

    @property
    def input_names(self) -> list[str]:
        return ["obs", self.source]

    @property
    def output_names(self) -> list[str]:
        return ["actions"]


class AdaptationRunner:
    """RMA phase 2: phi of a phase-1 policy regressed onto mu, the policy acting on phi."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu"):
        from .early_stop import build_runner

        self.env = env
        self.cfg = train_cfg
        self.adapt = train_cfg["adapt"]
        self.device = device
        self.log_dir = log_dir
        self.writer = None
        self.policy_runner = build_runner(env, {**train_cfg, "class_name": train_cfg["policy_class_name"]}, None, device)
        self.extrinsics = self.policy_runner.extrinsics
        if self.extrinsics is None:
            raise ValueError("AdaptationRunner: the policy's actor has no extrinsics encoder")
        self.loaded = False
        self.current_learning_iteration = 0

    def load(self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None):
        """Load the phase-1 checkpoint (or a phase-2 one) into the policy runner."""
        infos = self.policy_runner.load(path, load_cfg=load_cfg, strict=strict, map_location=map_location)
        self.loaded = True
        return infos

    def save(self, path: str, infos: dict | None = None) -> None:
        self.policy_runner.current_learning_iteration = self.current_learning_iteration
        self.policy_runner.save(path, infos=infos)

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        if not self.loaded:
            raise RuntimeError("AdaptationRunner: phase 2 starts from a phase-1 checkpoint, pass --checkpoint")
        if self.log_dir is not None and self.writer is None:
            from torch.utils.tensorboard import SummaryWriter

            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        adapt, ext = self.adapt, self.extrinsics
        ext.set_source("history")
        phi = ext.phi
        optimizer = torch.optim.Adam(phi.parameters(), lr=adapt["learning_rate"])
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=adapt["lr_step"], gamma=adapt["lr_gamma"])
        policy = self.policy_runner.get_inference_policy(self.device)
        obs = self.env.get_observations().to(self.device)
        num = self.env.num_envs
        episode_return = torch.zeros(num, device=self.device)
        episode_length = torch.zeros(num, device=self.device)
        returns: deque[float] = deque(maxlen=100)
        lengths: deque[float] = deque(maxlen=100)
        for iteration in range(num_learning_iterations):
            tic = time.time()
            histories, params, logs = [], [], {}
            for _ in range(adapt["train_every"]):
                histories.append(obs[ext.history_group])
                params.append(obs[ext.params_group])
                with torch.no_grad():
                    actions = policy(obs)
                obs, rewards, dones, extras = self.env.step(actions.to(self.env.device))
                obs, rewards, dones = obs.to(self.device), rewards.to(self.device), dones.to(self.device)
                episode_return += rewards
                episode_length += 1
                done = dones.bool()
                if done.any():
                    returns.extend(episode_return[done].tolist())
                    lengths.extend(episode_length[done].tolist())
                    episode_return[done] = 0.0
                    episode_length[done] = 0.0
                for key, value in extras.get("log", {}).items():
                    logs.setdefault(key, []).append(torch.as_tensor(value, dtype=torch.float).mean().item())
            history, target = torch.cat(histories), ext.target(torch.cat(params))
            errors = []
            for _ in range(adapt["epochs"]):
                order = torch.randperm(history.shape[0], device=history.device)
                for chunk in order.chunk(adapt["mini_batches"]):
                    error = (phi(history[chunk]) - target[chunk]).square()
                    optimizer.zero_grad()
                    error.mean().backward()
                    optimizer.step()
                    errors.append(error.detach().mean(dim=0))
            scheduler.step()
            self.current_learning_iteration = iteration + 1
            per_dim = torch.stack(errors).mean(dim=0)
            values = {key: statistics.mean(v) for key, v in logs.items()}
            values["Adapt/mse"] = per_dim.mean().item()
            values.update({f"Adapt/mse_z{index}": value.item() for index, value in enumerate(per_dim)})
            values["Adapt/learning_rate"] = optimizer.param_groups[0]["lr"]
            if returns:
                values["Train/mean_reward"] = statistics.mean(returns)
                values["Train/mean_episode_length"] = statistics.mean(lengths)
            values["Perf/iteration_time"] = time.time() - tic
            self._write(values, iteration)
            last = iteration + 1 == num_learning_iterations
            if self.log_dir is not None and (last or (iteration + 1) % self.cfg["save_interval"] == 0):
                self.save(os.path.join(self.log_dir, f"model_{iteration + 1}.pt"), infos={"adapt_mse": values["Adapt/mse"]})
        if self.writer is not None:
            self.writer.flush()

    def _write(self, values: dict[str, float], iteration: int) -> None:
        if self.writer is not None:
            for key, value in values.items():
                self.writer.add_scalar(key, value, iteration)
        reward = values.get("Train/mean_reward", float("nan"))
        print(
            f"[adapt] iteration {iteration + 1}: mse {values['Adapt/mse']:.4g}, reward {reward:.4g}, "
            f"{values['Perf/iteration_time']:.2f} s/it"
        )

    def get_inference_policy(self, device: str | None = None):
        return self.policy_runner.get_inference_policy(device)

    def export_policy_to_jit(self, path: str, filename: str = "policy.pt") -> None:
        self.policy_runner.export_policy_to_jit(path, filename)

    def export_policy_to_onnx(self, path: str, filename: str = "policy.onnx", verbose: bool = False) -> None:
        self.policy_runner.export_policy_to_onnx(path, filename)

    def add_git_repo_to_log(self, repo_file_path: str) -> None:
        self.policy_runner.add_git_repo_to_log(repo_file_path)
