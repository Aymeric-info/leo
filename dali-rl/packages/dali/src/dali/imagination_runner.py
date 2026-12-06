"""Runner of policy B: short-horizon analytic-gradient actor-critic in a learned dynamics model.

Each iteration:

1. collect: the environments step with the actor plus Gaussian action noise; the transitions go to the dynamics
   buffer, the full task states to the start buffer;
2. fit the dynamics on windows of consecutive recorded steps;
3. improve the actor on rollouts imagined from recorded states (``dali.imagination``);
4. fit the critic on the lambda-returns of the same rollouts.

The task model comes from the environment: the ``model`` attribute of the command term named by ``model_term``. It
reads the simulated state (``read``), observes a state (``observe``), puts the exactly known parts in a predicted
mechanical state (``project``), advances a state by one step (``advance``), builds a state (``begin``) and hands
over the executions the task recorded (``recorded``). These executions are drawn with the collected transitions to
fit the dynamics, from the warm-up on.

The runner offers what the Isaac Lab RSL-RL entry points call: ``learn``, ``save``, ``load``,
``add_git_repo_to_log``, ``get_inference_policy`` and the policy exports.
"""

from __future__ import annotations

import math
import os
import statistics
import subprocess
import time
from collections import deque
from typing import TYPE_CHECKING, Any

import torch
from torch.utils.tensorboard import SummaryWriter

from .imagination import critic_targets, imagine
from .networks import ObservationNet
from .replay import DynamicsBuffer, RecordedWindows, StartBuffer
from .world_model import WorldModel

if TYPE_CHECKING:
    from rsl_rl.env import VecEnv

TIP = slice(20, 23)
"""Brush tip in the mechanical state."""


def rebuild(model: Any, stored: Any) -> Any:
    """Task state from a stored one: error and reach field worked out again, history and previous action kept."""
    state = model.begin(
        stored["rigid"],
        stored["context"],
        stored["window"],
        stored["target"],
        stored["canvas"],
        stored["load"],
        stored["outside"],
        stored["brush"],
    )
    state["history"] = stored["history"]
    state["action"] = stored["action"]
    return state


class InferencePolicy:
    """Actor of a trained runner, called on the observation groups; it keeps no state between steps."""

    def __init__(self, actor: torch.nn.Module, groups: list[str]):
        self.actor, self.groups = actor, groups

    @torch.no_grad()
    def __call__(self, obs) -> torch.Tensor:
        return self.actor({name: obs[name] for name in self.groups})

    def reset(self, dones: torch.Tensor | None = None):
        pass


class ImaginationRunner:
    """Collects in the simulator, fits the dynamics, improves the actor in imagination."""

    def __init__(self, env: VecEnv, train_cfg: dict, log_dir: str | None = None, device: str = "cpu"):
        self.env = env
        self.cfg = train_cfg
        self.alg = train_cfg["algorithm"]
        self.device = device
        self.log_dir = log_dir
        self.writer: SummaryWriter | None = None
        self.git_repos: list[str] = []
        self.current_learning_iteration = 0

        self.model = env.unwrapped.command_manager.get_term(train_cfg["model_term"]).model
        state = self.model.read()
        obs = self.model.observe(state)
        num = state.batch_size[0]
        self.actor_groups = train_cfg["obs_groups"]["actor"]
        self.critic_groups = train_cfg["obs_groups"]["critic"]
        # groups the task model does not observe (RMA's history) come from the environment
        missing = [name for name in self.actor_groups + self.critic_groups if name not in obs]
        if missing:
            env_obs = env.get_observations()
            obs.update({name: env_obs[name] for name in missing})
        action_dim = env.num_actions
        rigid_dim, context_dim = state["rigid"].shape[1], state["context"].shape[1]

        def network(cfg: dict, groups: list[str], out_dim: int, **kwargs) -> ObservationNet:
            shapes = {name: tuple(obs[name].shape[1:]) for name in groups}
            return ObservationNet(
                shapes, cfg["encoders"], cfg["hidden_dims"], out_dim, rma=cfg.get("rma"), **kwargs
            ).to(device)

        self.actor = network(
            train_cfg["actor_network"], self.actor_groups, action_dim, squash=True,
            out_bias=self.alg["initial_action"], out_scale=0.01,
        )
        self.critic = network(train_cfg["critic_network"], self.critic_groups, 1)
        world_cfg = train_cfg["world_model"]
        self.world = WorldModel(rigid_dim, action_dim, context_dim, world_cfg["hidden_dims"]).to(device)

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.alg["actor_learning_rate"])
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.alg["critic_learning_rate"])
        self.world_optimizer = torch.optim.Adam(self.world.parameters(), lr=world_cfg["learning_rate"])

        self.dynamics = DynamicsBuffer(
            num, self.alg["dynamics_capacity"], {"rigid": rigid_dim, "action": action_dim, "context": context_dim},
            device,
        )
        self.starts = StartBuffer(num, self.alg["start_capacity"])
        recorded = self.model.recorded() if hasattr(self.model, "recorded") else None
        self.recorded = RecordedWindows(recorded, device) if recorded is not None else None
        if self.recorded is not None:
            print(f"[paint] {self.recorded.count} recorded executions of {self.recorded.steps} steps seed the dynamics")
            data = self.recorded.data
            self.world.update_normalization(
                data["rigid"][:, :-1].flatten(0, 1),
                data["context"],
                data["rigid"][:, 1:].flatten(0, 1),
            )

        # episode statistics of the environments
        self.episode_return = torch.zeros(num, device=device)
        self.episode_length = torch.zeros(num, device=device)
        self.returns: deque[float] = deque(maxlen=100)
        self.lengths: deque[float] = deque(maxlen=100)
        # sums of the logged values since the last write, and their counts
        self.sums: dict[str, float] = {}
        self.counts: dict[str, int] = {}

    """
    Entry points.
    """

    def learn(self, num_learning_iterations: int, init_at_random_ep_len: bool = False) -> None:
        if self.log_dir is not None and self.writer is None:
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
            self._store_code_state()
        if init_at_random_ep_len:
            self.env.episode_length_buf = torch.randint_like(
                self.env.episode_length_buf, high=int(self.env.max_episode_length)
            )
        start = self.current_learning_iteration
        total = start + num_learning_iterations
        schedulers = [
            torch.optim.lr_scheduler.LambdaLR(
                optimizer, lambda it: 0.5 * (1.0 + math.cos(math.pi * min((start + it) / max(total, 1), 1.0)))
            )
            for optimizer in (self.actor_optimizer, self.critic_optimizer)
        ]
        if self.dynamics.written == 0:
            self._warm_up()
        tic = time.time()
        for iteration in range(start, total):
            self.current_learning_iteration = iteration
            for _ in range(self.cfg["num_steps_per_env"]):
                self._collect_step(noise=self.alg["action_noise"])
            self._fit_dynamics(self.cfg["world_model"]["batches"])
            self._update_policy()
            for scheduler in schedulers:
                scheduler.step()
            if (iteration + 1) % self.cfg["model_eval_interval"] == 0:
                self._evaluate_dynamics()
            if (iteration + 1) % self.cfg["log_interval"] == 0:
                self._write_logs(iteration, time.time() - tic)
                tic = time.time()
            if self.log_dir is not None and (iteration + 1) % self.cfg["save_interval"] == 0:
                self.save(os.path.join(self.log_dir, f"model_{iteration + 1}.pt"))
        self.current_learning_iteration = total
        if self.log_dir is not None:
            self.save(os.path.join(self.log_dir, f"model_{total}.pt"))
        if self.writer is not None:
            self.writer.flush()

    def save(self, path: str, infos: dict | None = None) -> None:
        torch.save(
            {
                "actor_state_dict": self.actor.state_dict(),
                "critic_state_dict": self.critic.state_dict(),
                "world_model_state_dict": self.world.state_dict(),
                "actor_optimizer_state_dict": self.actor_optimizer.state_dict(),
                "critic_optimizer_state_dict": self.critic_optimizer.state_dict(),
                "world_model_optimizer_state_dict": self.world_optimizer.state_dict(),
                "iter": self.current_learning_iteration,
                "infos": infos,
            },
            path,
        )

    def load(self, path: str, load_cfg: dict | None = None, strict: bool = True, map_location: str | None = None):
        """Restore a checkpoint; ``load_cfg`` selects ``actor``, ``critic``, ``world_model``, ``optimizer`` and
        ``iteration``, all by default."""
        loaded = torch.load(path, map_location=map_location, weights_only=False)
        selected = {"actor": True, "critic": True, "world_model": True, "optimizer": True, "iteration": True}
        selected.update(load_cfg or {})
        parts = {"actor": self.actor, "critic": self.critic, "world_model": self.world}
        optimizers = {"actor": self.actor_optimizer, "critic": self.critic_optimizer, "world_model": self.world_optimizer}
        for name, module in parts.items():
            if selected.get(name, False):
                module.load_state_dict(loaded[f"{name}_state_dict"], strict=strict)
                if selected["optimizer"]:
                    optimizers[name].load_state_dict(loaded[f"{name}_optimizer_state_dict"])
        if selected["iteration"]:
            self.current_learning_iteration = loaded["iter"]
        return loaded.get("infos")

    @property
    def extrinsics(self):
        """RMA's extrinsics encoder of the actor, or ``None``."""
        return self.actor.extrinsics

    def get_inference_policy(self, device: str | None = None) -> InferencePolicy:
        """Deterministic actor, called on the observation groups of the environment."""
        self.actor.eval()
        if device is not None:
            self.actor.to(device)
        return InferencePolicy(self.actor, self.actor_groups)

    def export_policy_to_jit(self, path: str, filename: str = "policy.pt") -> None:
        """Save the actor traced on the current observations of the environment."""
        os.makedirs(path, exist_ok=True)
        obs = self.env.get_observations()
        example = {name: obs[name][:1] for name in self.actor_groups}
        try:
            traced = torch.jit.trace(self.actor.eval(), (example,), strict=False)
            traced.save(os.path.join(path, filename))
        except (RuntimeError, TypeError) as error:
            print(f"[WARNING] Actor not exported to TorchScript: {error}")

    def export_policy_to_onnx(self, path: str, filename: str = "policy.onnx") -> None:
        """No ONNX export: the actor takes a dictionary of image and vector groups."""
        print("[INFO] The paint actor is not exported to ONNX.")

    def add_git_repo_to_log(self, repo_file_path: str) -> None:
        self.git_repos.append(repo_file_path)

    """
    Steps of an iteration.
    """

    def _warm_up(self):
        """Collect the first steps with the initial actor, then fit the dynamics on them."""
        for _ in range(self.alg["warmup_steps"]):
            self._collect_step(noise=self.alg["action_noise"])
        self._fit_dynamics(self.cfg["world_model"]["warmup_updates"])

    @torch.no_grad()
    def _collect_step(self, noise: float):
        """One step of every environment with the actor plus action noise, recorded in both buffers."""
        state = self.model.read()
        obs = self.model.observe(state)
        self.actor.update_normalization(obs)
        self.critic.update_normalization(obs)
        action = self.actor(obs)
        action = (action + noise * torch.randn_like(action)).clamp(-1.0, 1.0)
        self.starts.add(state)
        self.dynamics.add(
            {
                "rigid": state["rigid"],
                "action": action,
                "context": state["context"],
                "window": state["window"],
                "brush": state["brush"],
                "load": state["load"],
            }
        )
        _, reward, dones, extras = self.env.step(action)
        self.dynamics.end_episodes(dones.bool())

        self.episode_return += reward
        self.episode_length += 1
        done = dones.bool()
        if done.any():
            self.returns.extend(self.episode_return[done].tolist())
            self.lengths.extend(self.episode_length[done].tolist())
            self.episode_return[done] = 0.0
            self.episode_length[done] = 0.0
        for key, value in extras.get("log", {}).items():
            self._accumulate(key, torch.as_tensor(value, dtype=torch.float).mean().item())

    def _fit_dynamics(self, batches: int):
        """Gradient steps of the dynamics on recorded windows."""
        cfg = self.cfg["world_model"]
        for _ in range(batches):
            windows = self._sample_windows(cfg["batch_size"], cfg["window"])
            if windows is None:
                return
            rigid, actions, context = windows["rigid"], windows["action"][:, :-1], windows["context"][:, 0]
            self.world.update_normalization(rigid[:, :-1].flatten(0, 1), context, rigid[:, 1:].flatten(0, 1))
            loss, _ = self.world.loss(rigid, actions, context, self.model.project)
            self.world_optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.world.parameters(), cfg["max_grad_norm"])
            self.world_optimizer.step()
            self._accumulate("Loss/world_model", loss.item())

    def _update_policy(self):
        """One actor step on imagined rollouts, then the critic fitted on their lambda-returns."""
        alg = self.alg
        start = rebuild(self.model, self.starts.sample(alg["num_rollouts"]))
        self.world.requires_grad_(False)
        self.critic.requires_grad_(False)
        objective, rollout = imagine(
            self.model, self.world, self._actor_input, self._critic_input, start, alg["horizon"], alg["gamma"]
        )
        self.world.requires_grad_(True)
        self.critic.requires_grad_(True)
        self.actor_optimizer.zero_grad()
        (-objective).backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), alg["max_grad_norm"])
        torch.nn.utils.clip_grad_value_(self.actor.parameters(), alg["max_grad_value"])
        self.actor_optimizer.step()

        targets = critic_targets(self._critic_input, rollout, alg["gamma"], alg["lam"])
        observations = {
            name: torch.cat([obs[name] for obs in rollout.observations[:-1]]) for name in self.critic_groups
        }
        flat_targets = targets.flatten()
        samples = flat_targets.shape[0]
        batch = max(samples // alg["critic_mini_batches"], 1)
        for _ in range(alg["critic_epochs"]):
            order = torch.randperm(samples, device=flat_targets.device)
            for first in range(0, samples, batch):
                index = order[first : first + batch]
                value = self.critic({name: obs[index] for name, obs in observations.items()}).squeeze(-1)
                loss = (value - flat_targets[index]).square().mean()
                self.critic_optimizer.zero_grad()
                loss.backward()
                self.critic_optimizer.step()
                self._accumulate("Loss/critic", loss.item())

        self._accumulate("Imagination/objective", objective.item())
        self._accumulate("Imagination/reward", rollout.rewards.mean().item())
        self._accumulate("Imagination/survival", rollout.survival[-1].mean().item())
        self._accumulate("Imagination/actor_grad_norm", float(grad_norm))

    @torch.no_grad()
    def _evaluate_dynamics(self, length: int = 16, count: int = 512):
        """Tip error of the dynamics rolled out on recorded actions, in the air and in contact, at 8 and ``length``
        steps [mm], and overlap of the canvases painted by the predicted and the recorded tips."""
        windows = self.dynamics.sample(count, length)
        if windows is None:
            return
        rigid, actions, context = windows["rigid"], windows["action"][:, :-1], windows["context"][:, 0]
        predicted = self.world.rollout(rigid[:, 0], actions, context, self.model.project)
        window = windows["window"][:, 0]
        error = torch.linalg.norm(predicted[..., TIP] - rigid[:, 1:, TIP], dim=-1) * 1e3
        contact = rigid[:, 1:, TIP.stop - 1] < window[:, None, 2]
        for step in (8, length):
            if step > length:
                continue
            for name, mask in (("contact", contact[:, step - 1]), ("air", ~contact[:, step - 1])):
                if mask.any():
                    self._accumulate(f"WorldModel/tip_error_{step}_{name}_mm", error[mask, step - 1].mean().item())

        size = self.model.cfg.canvas.size
        blank = torch.zeros(rigid.shape[0], size, size, device=rigid.device)
        canvases = []
        for tips in (rigid[:, 1:], predicted):
            state = self.model.begin(
                rigid[:, 0], context, window, blank, blank, windows["load"][:, 0, 0],
                torch.zeros_like(blank[:, 0, 0]), windows["brush"][:, 0],
            )
            for step in range(length):
                state, _, _, _ = self.model.advance(state, actions[:, step], tips[:, step])
            canvases.append(state["canvas"] > 0.5)
        real, imagined = canvases
        union = (real | imagined).sum(dim=(1, 2))
        painted = union > 0
        if painted.any():
            overlap = (real & imagined).sum(dim=(1, 2))[painted] / union[painted]
            self._accumulate(f"WorldModel/canvas_overlap_{length}", overlap.float().mean().item())

    """
    Helpers.
    """

    def _sample_windows(self, count: int, length: int) -> dict[str, torch.Tensor] | None:
        """Windows of the dynamics buffer mixed with windows of the recorded executions, ``recorded_share`` of
        them; only recorded ones while the buffer holds none."""
        share = self.cfg["world_model"]["recorded_share"] if self.recorded is not None else 0.0
        online = self.dynamics.sample(count - int(share * count), length)
        if self.recorded is None:
            return online
        if online is None:
            return self.recorded.sample(count, length)
        offline = self.recorded.sample(count - online["rigid"].shape[0], length)
        return {name: torch.cat((online[name], offline[name])) for name in online}

    def _actor_input(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        # the task model's states hold no history: the actor of phase 1 reads the privileged vector instead
        return self.actor({name: obs[name] for name in self.actor_groups if name in obs})

    def _critic_input(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.critic({name: obs[name] for name in self.critic_groups})

    def _accumulate(self, key: str, value: float):
        self.sums[key] = self.sums.get(key, 0.0) + value
        self.counts[key] = self.counts.get(key, 0) + 1

    def _write_logs(self, iteration: int, elapsed: float):
        values = {key: self.sums[key] / self.counts[key] for key in self.sums}
        self.sums, self.counts = {}, {}
        if self.returns:
            values["Train/mean_reward"] = statistics.mean(self.returns)
            values["Train/mean_episode_length"] = statistics.mean(self.lengths)
        values["Perf/iteration_time"] = elapsed / self.cfg["log_interval"]
        values["Loss/actor_learning_rate"] = self.actor_optimizer.param_groups[0]["lr"]
        if self.writer is not None:
            for key, value in values.items():
                self.writer.add_scalar(key, value, iteration)
        shown = ("Train/mean_reward", "Imagination/objective", "Loss/world_model", "Loss/critic")
        summary = ", ".join(f"{key.split('/')[-1]} {values[key]:.4g}" for key in shown if key in values)
        print(f"[paint] iteration {iteration + 1}: {summary}, {values['Perf/iteration_time']:.3f} s/it")

    def _store_code_state(self):
        """Write the diff of each logged repository next to the logs."""
        folder = os.path.join(self.log_dir, "git")
        os.makedirs(folder, exist_ok=True)
        for path in self.git_repos:
            directory = os.path.dirname(os.path.abspath(path))
            try:
                root = subprocess.check_output(["git", "rev-parse", "--show-toplevel"], cwd=directory, text=True).strip()
                diff = subprocess.check_output(["git", "diff", "HEAD"], cwd=root, text=True)
                head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True)
            except (OSError, subprocess.CalledProcessError):
                continue
            name = os.path.basename(root)
            with open(os.path.join(folder, f"{name}.diff"), "w", encoding="utf-8") as file:
                file.write(f"--- HEAD {head}\n{diff}")
