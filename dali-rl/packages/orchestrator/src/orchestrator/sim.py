"""Plays the orchestrator on the simulated paint mission, one orchestrator per environment of
``Leo-Paint-Mission-SO101``.

The environment is reached through its two command terms only: ``maneuver`` (brush, scene and the targets of policy
A, started by ``set_maneuver``) and ``paint`` (the sheet canvas of policy B, started by ``set_episode``). Policies are
callables returning one action per environment: those of A (``grasp``, ``carry``, ``stow``) read the observations
of the environment, that of B (``paint``) the observation groups of the paint command. Each control step reads the
state, steps every orchestrator, starts the states they enter, then acts in each environment with the policy of its
state, the gripper kept closed while the brush must stay in the hand. The scripted states keep the arm still and open
the gripper (``release``), or move the arm joint targets straight toward the parking pose of the robot, the gripper
command kept (``home``). An environment whose mission is over
keeps its arm target and its gripper command.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import torch

from orchestrator.config import OrchestratorCfg
from orchestrator.machine import HELD_STATES, Command, Observed, Orchestrator, Transition, plan

GRIPPER = 5
"""Index of the gripper in the action."""


@dataclass
class Painting:
    """Canvas left by one ``paint`` state."""

    canvas: int
    """Index k of the canvas C_k aimed at."""
    fidelity: float
    lack: float
    excess: float
    load: float
    """Brush load left."""
    image: torch.Tensor
    """Sheet canvas at the end of the state, shape (size, size)."""


@dataclass
class MissionResult:
    """Mission played in one environment."""

    status: str
    """``done``, ``aborted``, or ``running`` when the step limit came first."""
    steps: int
    """Control steps played until the mission ended."""
    transitions: list[Transition]
    paintings: list[Painting] = field(default_factory=list)


class SimMission:
    """Orchestrators of the environments of a paint mission task, with the policies they switch between."""

    def __init__(
        self,
        env,
        policies: Mapping[str, Callable],
        canvases: torch.Tensor,
        cfg: OrchestratorCfg | None = None,
        states: list[tuple[str, int | None]] | None = None,
        seed: int = 0,
    ):
        """
        Args:
            env: Vectorized environment wrapper of ``Leo-Paint-Mission-SO101``.
            policies: Policy of ``grasp``, ``carry``, ``stow`` and ``paint``; ``paint`` may be left out when no state
                plays policy B.
            canvases: Coverage of the canvases C_1 ... C_N on the sheet canvas, shape (N, size, size); N may be 0.
            cfg: Orchestrator settings.
            states: States of each mission, ``plan`` of the canvases when ``None``.
            seed: Seed of the orchestrator of the first environment, the next ones counting up from it.
        """
        self.env = env
        self.base = env.unwrapped
        self.maneuver = self.base.command_manager.get_term("maneuver")
        self.paint = self.base.command_manager.get_term("paint")
        self.policies = policies
        self.canvases = canvases.to(self.base.device)
        self.cfg = cfg or OrchestratorCfg()
        self.states = plan(len(canvases)) if states is None else states
        self.seed = seed
        # arm action term, its joints and their parking pose
        self.arm = self.base.action_manager.get_term("arm")
        robot = self.base.scene["robot"]
        self.arm_ids, _ = robot.find_joints(self.arm.cfg.joint_names, preserve_order=True)
        self.ready = robot.data.default_joint_pos.torch[:, self.arm_ids]

    @torch.no_grad()
    def run(
        self, max_steps: int, on_step: Callable[[int, list[Command | None]], None] | None = None
    ) -> list[MissionResult]:
        """Play the mission in every environment from its reset, for at most ``max_steps`` control steps.

        Args:
            max_steps: Control steps before the missions are stopped.
            on_step: Called at each control step once its states are started, before the action, with the step and the
                command of each environment.
        """
        num, device = self.base.num_envs, self.base.device
        orchestrators = [Orchestrator(self.states, self.cfg, self.seed + index) for index in range(num)]
        results = [MissionResult("running", 0, orchestrator.log) for orchestrator in orchestrators]
        # state of each environment at the previous step, None once its mission is over
        previous: list[str | None] = [None] * num
        actions = torch.zeros(num, self.env.num_actions, device=device)
        # gripper closed at the start: grasp closes it on the brush
        actions[:, GRIPPER] = -1.0
        obs = self.env.get_observations()
        for step in range(max_steps):
            observed = self._observe()
            commands = [orchestrator.step(seen) for orchestrator, seen in zip(orchestrators, observed, strict=True)]
            for index, command in enumerate(commands):
                if previous[index] == "paint" and (command is None or command.entered):
                    results[index].paintings.append(self._painting(index, orchestrators[index]))
                if command is None:
                    if orchestrators[index].status != "running" and results[index].status == "running":
                        results[index].status, results[index].steps = orchestrators[index].status, step
                    previous[index] = None
                    continue
                if command.entered:
                    self._enter(index, command)
                previous[index] = command.state
            if all(command is None for command in commands):
                break
            if any(command is not None and command.entered for command in commands):
                self.base.obs_buf = self.base.observation_manager.compute()
                obs = self.env.get_observations()
            if on_step is not None:
                on_step(step, commands)
            actions = self._act(obs, commands, actions)
            obs, _, dones, _ = self.env.step(actions)
            if dones.any():
                for index in dones.nonzero().flatten().tolist():
                    orchestrators[index].status = "aborted"
        for index, result in enumerate(results):
            if result.status == "running":
                result.steps = max_steps
        return results

    def _observe(self) -> list[Observed]:
        """State of every environment read from the command terms."""
        maneuver, paint = self.maneuver, self.paint
        points = maneuver.brush_points_b()
        jar = maneuver.to_base(maneuver.jar_points_w())
        state = paint.state
        columns = {
            "top": points[:, 0],
            "tip": points[:, 1],
            "held": maneuver.brush_held(),
            "grasp_gap": maneuver.grasp_gap(),
            "paint": maneuver.to_base(maneuver.paint_pos_w()),
            "sheet": paint.sheet_window(),
            "jar_opening": jar[:, 0],
            "jar_bottom": jar[:, 1],
            "canvas_error": paint.model.error(state["error"], state["outside"], state["target_sum"]),
            "joints": self.base.scene["robot"].data.joint_pos.torch[:, self.arm_ids],
            "ready": self.ready,
        }
        values = {name: value.tolist() for name, value in columns.items()}
        work = self._work_points().tolist()
        return [
            Observed(
                tip=tuple(values["tip"][index]),
                top=tuple(values["top"][index]),
                held=bool(values["held"][index]),
                grasp_gap=values["grasp_gap"][index],
                paint=tuple(values["paint"][index]),
                sheet=tuple(values["sheet"][index]),
                jar_opening=tuple(values["jar_opening"][index]),
                jar_bottom=tuple(values["jar_bottom"][index]),
                canvas_error=values["canvas_error"][index],
                work=tuple(tuple(point) for point in work[index]),
                joints=tuple(values["joints"][index]),
                ready=tuple(values["ready"][index]),
            )
            for index in range(self.base.num_envs)
        ]

    def _work_points(self) -> torch.Tensor:
        """Per environment and canvas, the center of the square of the sheet canvas where most of the canvas' paint
        still lacks, on the sheet surface in the base frame, the window center when none lacks, shape (N, K, 3)."""
        state, canvas_cfg, cfg = self.paint.state, self.paint.model.cfg.canvas, self.cfg
        num, size = state["canvas"].shape[0], canvas_cfg.size
        if len(self.canvases) == 0:
            return state["window"].new_zeros(num, 0, 3)
        lacking = torch.relu(self.canvases[None] - state["canvas"][:, None])
        pooled = torch.nn.functional.avg_pool2d(lacking.flatten(0, 1)[:, None], cfg.work_block, cfg.work_stride)
        cells = pooled.shape[-1]
        pooled = pooled.view(num, len(self.canvases), -1)
        best = pooled.argmax(dim=-1)
        # square center relative to the window center, rows along x and columns along y
        cell = torch.stack((best // cells, best % cells), dim=-1).float()
        offset = (cell * cfg.work_stride + cfg.work_block / 2 - size / 2) * canvas_cfg.pixel
        offset = offset * (pooled.amax(dim=-1) > 0)[..., None]
        return state["window"][:, None] + torch.cat((offset, torch.zeros_like(offset[..., :1])), dim=-1)

    def _enter(self, index: int, command: Command):
        """Start the state of a command in one environment."""
        ids = torch.tensor([index], device=self.base.device)
        if command.policy == "a":
            targets = None
            if command.tip is not None:
                targets = torch.tensor([[command.top, command.tip]], device=self.base.device)
            self.maneuver.set_maneuver(ids, command.maneuver, targets)
            return
        if command.policy == "script":
            return
        # policy B paints toward C_k from the canvas laid so far, the brush just dipped
        state = self.paint.state
        self.paint.set_episode(
            ids,
            self.paint.sheet_window()[ids],
            self.canvases[command.canvas][None],
            state["canvas"][ids].clone(),
            torch.ones(1, device=self.base.device),
            state["outside"][ids].clone(),
        )

    def _act(self, obs, commands: list[Command | None], previous: torch.Tensor) -> torch.Tensor:
        """Action of each environment from the policy of its state; arm still and gripper kept once over."""
        device = self.base.device
        actions = torch.zeros_like(previous)
        actions[:, GRIPPER] = previous[:, GRIPPER]
        # policy or scripted move of each command
        keys = [
            None if command is None else {"a": command.maneuver, "b": "paint", "script": command.state}[command.policy]
            for command in commands
        ]
        for name, policy in {**self.policies, "home": self._home, "release": self._still}.items():
            mask = torch.tensor([key == name for key in keys], device=device)
            if mask.any():
                inputs = self.paint.observation() if name == "paint" else obs
                actions[mask] = policy(inputs)[mask]
        # gripper kept closed while the brush must stay in the hand
        held = torch.tensor([command is not None and command.state in HELD_STATES for command in commands], device=device)
        actions[held, GRIPPER] = -1.0
        # gripper opened by the scripted release
        release = torch.tensor([command is not None and command.state == "release" for command in commands], device=device)
        actions[release, GRIPPER] = 1.0
        return actions

    def _still(self, obs) -> torch.Tensor:
        """Action keeping the arm joint targets; the gripper command is left to the caller."""
        return torch.zeros(self.base.num_envs, self.env.num_actions, device=self.base.device)

    def _home(self, obs) -> torch.Tensor:
        """Action moving the arm joint targets in a straight line toward the parking pose, at most ``home_step`` per
        control step for the joint farthest from it; the gripper command is left to the caller."""
        scale = self.arm.cfg.scale
        delta = self.ready - self.arm.target
        # share of the remaining move played this step
        share = (self.cfg.home_step / delta.abs().amax(dim=-1, keepdim=True).clamp(min=1e-9)).clamp(max=1.0)
        actions = torch.zeros(self.base.num_envs, self.env.num_actions, device=self.base.device)
        actions[:, : delta.shape[-1]] = delta * share / scale
        return actions

    def _painting(self, index: int, orchestrator: Orchestrator) -> Painting:
        """Canvas of one environment at the end of a ``paint`` state."""
        state = self.paint.state
        measures = self.paint.model.metrics(state)
        canvas = next(t.canvas for t in reversed(orchestrator.log) if t.state == "paint")
        return Painting(
            canvas=canvas,
            fidelity=measures["fidelity"][index].item(),
            lack=measures["lack"][index].item(),
            excess=measures["excess"][index].item(),
            load=state["load"][index].item(),
            image=state["canvas"][index].cpu(),
        )
