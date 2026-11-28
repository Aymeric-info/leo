"""Scripted painter of the paint task, and the recording of the library of reference paintings it produces.

The painter follows a tip path with the action of the task: each control step it turns the next position of the
path, corrected by the tip position measured in the simulator, into bounded increments of the arm position target.
What it actually paints is the reference: the final canvas of an execution is the target of the episodes started
from it, whatever the path aimed at.

A recording round runs on every environment at once: lay out the table, draw a window of the sheet the arm can
reach, place the brush in the hand above it, let it settle, draw the strokes, then follow their tip path while
recording the mechanical state and the paint laid at each control step, and the full simulation state at a few
start instants. The executions that kept the brush, painted inside the window and ended lifted are saved.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_apply

from isaaclab_tasks.core.lift.mdp.utils import get_reset_state

from .. import kinematics
from ..mdp.events import reset_table_layout
from ..mdp.paint_model import TIP, TOP
from ..mdp.reset_banks import bank_assets
from . import strokes
from .samplers import BankSampler, BankSettings, random_tilt

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from ..mdp.maneuver_cfg import BrushGeometryCfg
    from ..mdp.paint import PaintCommand
    from ..mdp.paint_cfg import StrokeCfg

UNPAINTED = 255
"""Stamp of a pixel no control step laid paint on."""


class Painter:
    """Follows a tip path with arm position target increments, from the brush measured in the simulator.

    Each step moves the tip by the step of the path, plus a share of the gap between the measured tip and a position
    of the path ``lead`` steps ahead, which makes up for the arm reaching its joint target late. The brush axis is
    kept along a fixed direction. The gap along the height counts more when the tip presses on the sheet, where the
    arm yields far more than the tip moves. When the tip drifts away from its place in the hand, the brush turning in
    the grasp because the tip sticks to the sheet, the aimed height is raised in proportion to that drift per step,
    a raise that then decays from step to step. The joint increments solve the two aims by damped least squares on
    the arm Jacobian.
    """

    def __init__(
        self,
        geometry: BrushGeometryCfg,
        action_scale: float,
        gain: float = 0.5,
        press_gain: float = 2.5,
        axis_gain: float = 0.3,
        axis_weight: float = 0.05,
        damping: float = 0.002,
        max_move: float = 0.02,
        relief_gain: float = 1.5,
        relief_start: float = 0.0005,
        max_relief: float = 0.008,
        relief_decay: float = 0.8,
    ):
        self.geometry = geometry
        self.action_scale = action_scale
        self.gain = gain
        self.press_gain = press_gain
        self.axis_gain = axis_gain
        self.axis_weight = axis_weight
        self.damping = damping
        self.max_move = max_move
        self.relief_gain = relief_gain
        self.relief_start = relief_start
        self.max_relief = max_relief
        self.relief_decay = relief_decay
        # height added to the aim of each environment, decaying from step to step
        self.relief: torch.Tensor | None = None

    def reset(self):
        """Forget the height relief, before a new execution."""
        self.relief = None

    def act(
        self,
        joint_pos: torch.Tensor,
        tip: torch.Tensor,
        axis: torch.Tensor,
        aim: torch.Tensor,
        next_aim: torch.Tensor,
        lead_aim: torch.Tensor,
        axis_aim: torch.Tensor,
        surface: torch.Tensor,
        drift: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Action bringing the tip along its path, gripper closed, shape (N, 6).

        Args:
            joint_pos: Arm joint positions, shape (N, 5) [rad].
            tip: Measured brush tip in the base frame, shape (N, 3) [m].
            axis: Measured unit direction from the tip to the brush top, shape (N, 3).
            aim: Position of the path at this step, in the base frame, shape (N, 3) [m].
            next_aim: Position of the path at the next step, shape (N, 3) [m].
            lead_aim: Position of the path the gap of the tip is measured to, shape (N, 3) [m].
            axis_aim: Direction the brush axis is kept along, shape (N, 3).
            surface: Height of the sheet surface in the base frame, shape (N,) [m].
            drift: Change over the last step of the distance between the tip and its place in the hand, shape (N,)
                [m]; no height relief when ``None``.
        """
        geometry = self.geometry
        if drift is not None:
            raised = (self.relief_gain * (drift - self.relief_start)).clamp(0.0, self.max_relief)
            if self.relief is None or self.relief.shape != raised.shape:
                self.relief = torch.zeros_like(raised)
            self.relief = torch.maximum(self.relief_decay * self.relief, raised)
            lead_aim = lead_aim.clone()
            lead_aim[:, 2] += self.relief
        gap = lead_aim - tip
        pressing = tip[:, 2] < surface
        gain = torch.full_like(gap, self.gain)
        gain[:, 2] = torch.where(pressing, self.press_gain, self.gain)
        move = next_aim - aim + gain * gap
        move = move * (self.max_move / torch.linalg.norm(move, dim=-1, keepdim=True).clamp(min=self.max_move))
        turn = self.axis_gain * (axis_aim - axis)

        point = torch.tensor(geometry.grasp_point, device=tip.device)
        grasp_axis = torch.tensor(geometry.grasp_axis, device=tip.device)
        jacobian = kinematics.jacobian(joint_pos, point, grasp_axis)
        # the tip is one grasp-to-tip length down the grasp axis from the pads
        tip_jacobian = jacobian[:, :3] - (geometry.brush_length - geometry.grasp_from_top) * jacobian[:, 3:]
        matrix = torch.cat((tip_jacobian, self.axis_weight * jacobian[:, 3:]), dim=1)
        wanted = torch.cat((move, self.axis_weight * turn), dim=-1)
        normal = matrix.transpose(1, 2) @ matrix + self.damping**2 * torch.eye(5, device=tip.device)
        increment = torch.linalg.solve(normal, (matrix.transpose(1, 2) @ wanted[..., None])).squeeze(-1)

        arm = increment / self.action_scale
        arm = arm / arm.abs().amax(dim=-1, keepdim=True).clamp(min=1.0)
        return torch.cat((arm, -torch.ones_like(arm[:, :1])), dim=-1)


class LibraryRecorder:
    """Records reference paintings with the scripted painter on an environment of the paint task."""

    def __init__(
        self,
        env: ManagerBasedRLEnv,
        settings: BankSettings,
        layout: dict,
        cfg: StrokeCfg,
        starts: int = 8,
        settle_steps: int = 10,
        window_margin: float = 0.005,
        press_reach: float = 0.02,
        min_paint: float = 20.0,
        max_outside: float = 1.0,
        lifted: float = 0.01,
        lead: int = 1,
    ):
        self.env = env
        self.cfg = cfg
        self.lead = lead
        self.layout = layout
        self.starts = starts
        self.settle_steps = settle_steps
        self.window_margin = window_margin
        self.press_reach = press_reach
        self.min_paint = min_paint
        self.max_outside = max_outside
        self.lifted = lifted
        self.command: PaintCommand = env.command_manager.get_term("paint")
        self.sampler = BankSampler(env, settings, command_name="paint")
        model = self.command.cfg.model
        self.painter = Painter(model.geometry, model.arm_action_scale)
        self.assets = bank_assets(env)
        self.all_ids = torch.arange(env.num_envs, device=env.device)
        self.steps = int(env.max_episode_length)
        self.limits = self.command.robot.data.soft_joint_pos_limits.torch[0, self.command.arm_ids].clone()

    def hold(self) -> torch.Tensor:
        """Zero arm motion, gripper closed."""
        actions = torch.zeros(self.env.num_envs, self.env.action_manager.total_action_dim, device=self.env.device)
        actions[:, -1] = -1.0
        return actions

    def slip(self, rigid: torch.Tensor) -> torch.Tensor:
        """Distance between the brush tip and its place in the standard grasp of the hand, shape (N,) [m]."""
        return torch.linalg.norm(self.command.model.grasp_points(rigid)[:, 1] - rigid[:, TIP], dim=-1)

    def draw_windows(self, candidates: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
        """Window center of each environment in the base frame, shape (N, 3), and whether the arm reaches all of it.

        The window lies within the sheet. It is reachable when the arm can hold the brush upright in the standard
        grasp with its tip at the window center and corners, pressed under the sheet surface and lifted above it.
        """
        command, cfg = self.command, self.cfg
        num, device = self.env.num_envs, self.env.device
        geometry = command.cfg.geometry
        half = command.cfg.model.canvas.extent / 2
        sheet = command.sheet_window()
        slack = torch.tensor(command.cfg.sheet_size[:2], device=device) / 2 - half - self.window_margin
        center = sheet[:, None, :].repeat(1, candidates, 1)
        center[..., :2] += (2 * torch.rand(num, candidates, 2, device=device) - 1) * slack

        corners = torch.tensor(((0, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)), device=device) * half
        heights = torch.tensor((-self.press_reach, cfg.rest_height), device=device)
        offsets = torch.cat(
            (corners.repeat_interleave(len(heights), dim=0), heights.repeat(len(corners))[:, None]), dim=-1
        )
        tips = center[:, :, None, :] + offsets
        up = torch.tensor((0.0, 0.0, 1.0), device=device)
        pads = tips + (geometry.brush_length - geometry.grasp_from_top) * up
        reached = kinematics.reachable(
            pads.reshape(-1, 3),
            up.expand(pads.reshape(-1, 3).shape[0], 3),
            self.limits,
            torch.tensor(geometry.grasp_point),
            torch.tensor(geometry.grasp_axis),
            self.sampler.settings.ik_margin,
        ).reshape(num, candidates, -1).all(dim=-1)
        choice = reached.float().argmax(dim=1)
        return center[self.all_ids, choice], reached.any(dim=1)

    def place_start(self, window: torch.Tensor) -> torch.Tensor:
        """Place the brush in the hand, tip above the window and axis near vertical; whether the placement holds."""
        command, cfg = self.command, self.cfg
        num, device = self.env.num_envs, self.env.device
        half = command.cfg.model.canvas.extent / 2 - cfg.margin
        tip = window.clone()
        tip[:, :2] += (2 * torch.rand(num, 2, device=device) - 1) * half
        tip[:, 2] += cfg.start_height[0] + (cfg.start_height[1] - cfg.start_height[0]) * torch.rand(num, device=device)
        tilt = math.asin(min(cfg.max_lean / command.cfg.geometry.brush_length, 1.0))
        axis = quat_apply(random_tilt(num, tilt, device), self.sampler.up)
        return self.sampler.held(*self.sampler._brush_pose(command.from_base(tip), axis))

    def round(self) -> tuple[dict[str, torch.Tensor], dict[str, int]]:
        """One recording round: the kept executions and the count of executions failing each check."""
        env, command, cfg = self.env, self.command, self.cfg
        num, device, steps = env.num_envs, env.device, self.steps
        size = command.cfg.model.canvas.size
        env.reset()
        reset_table_layout(env, self.all_ids, **self.layout)
        self.sampler.park()
        window, reachable = self.draw_windows()
        placed = self.place_start(window)
        # the arm position target restarts from the placed pose
        env.action_manager.reset()
        lost = torch.zeros(num, dtype=torch.bool, device=device)
        for _ in range(self.settle_steps):
            env.step(self.hold())
            lost |= command.terms["lost"]
        checks = {"window": reachable, "placement": placed, "settle": ~lost}

        blank = torch.zeros(num, size, size, device=device)
        load = cfg.load[0] + (cfg.load[1] - cfg.load[0]) * torch.rand(num, device=device)
        command.set_episode(self.all_ids, window, blank, blank, load, torch.zeros(num, device=device))
        first = command.state["rigid"]
        paintings = strokes.sample_paintings(num, cfg, command.cfg.model.canvas.extent, device)
        path, length = strokes.tip_path(
            first[:, TIP] - window, paintings, cfg, env.step_dt, steps, (steps - self.settle_steps) * env.step_dt
        )
        path = path + window[:, None, :]
        axis_aim = torch.nn.functional.normalize(first[:, TOP] - first[:, TIP], dim=-1)

        rigid = torch.zeros(num, steps + 1, first.shape[1], device=device)
        load_log = torch.zeros(num, steps + 1, device=device)
        outside_log = torch.zeros(num, steps + 1, device=device)
        actions = torch.zeros(num, steps, env.action_manager.total_action_dim, device=device)
        stamp = torch.full((num, size, size), UNPAINTED, dtype=torch.uint8, device=device)
        # start instants: the first step, then steps drawn before the path reaches its rest position
        start_step = (torch.rand(num, self.starts, device=device) * (length[:, None] - 1).clamp(min=1)).long() + 1
        start_step[:, 0] = 0
        start_state = None
        self.painter.reset()
        slip = self.slip(first)
        for step in range(steps):
            state = command.state
            rigid[:, step], load_log[:, step], outside_log[:, step] = state["rigid"], state["load"], state["outside"]
            snapshot = get_reset_state(env, self.all_ids, self.assets, is_relative=True)
            if start_state is None:
                start_state = torch.zeros(num, self.starts, snapshot.shape[1], device=device)
            taken = start_step == step
            start_state[taken] = snapshot[:, None, :].expand(-1, self.starts, -1)[taken]
            tip = state["rigid"][:, TIP]
            axis = torch.nn.functional.normalize(state["rigid"][:, TOP] - tip, dim=-1)
            slip, previous = self.slip(state["rigid"]), slip
            action = self.painter.act(
                state["rigid"][:, :5], tip, axis, path[:, step], path[:, step + 1],
                path[:, min(step + self.lead, steps)], axis_aim, window[:, 2], slip - previous,
            )
            actions[:, step] = action
            env.step(action)
            stamp[command.state["canvas"] - state["canvas"] > 1e-3] = step + 1
            lost |= command.terms["lost"]
        state = command.state
        rigid[:, steps], load_log[:, steps], outside_log[:, steps] = state["rigid"], state["load"], state["outside"]

        target = state["canvas"]
        checks["held"] = ~lost
        checks["painted"] = target.sum(dim=(1, 2)) >= self.min_paint
        checks["inside"] = state["outside"] <= self.max_outside
        checks["lifted"] = state["rigid"][:, TIP.stop - 1] - window[:, 2] > self.lifted
        valid = torch.ones(num, dtype=torch.bool, device=device)
        failures = {}
        for name, passed in checks.items():
            failures[name] = int((valid & ~passed).sum())
            valid &= passed
        records = {
            "target": (255.0 * target).round().to(torch.uint8),
            "stamp": stamp,
            "rigid": rigid,
            "action": actions,
            "plan": path - window[:, None, :],
            "length": length,
            "load": load_log,
            "outside": outside_log,
            "context": state["context"],
            "window": window,
            "brush": state["brush"],
            "start_step": start_step,
            "start_state": start_state,
            "strokes": paintings["count"],
            "shape": paintings["shape"],
        }
        return {name: value[valid].cpu() for name, value in records.items()}, failures

    def record(self, num: int, path: Path, holdout: float = 0.1, max_rounds: int = 200) -> dict:
        """Record a library of ``num`` reference paintings, a share of them held out, and save it."""
        batches, kept, tried = [], 0, 0
        totals: dict[str, int] = {}
        for index in range(max_rounds):
            batch, failures = self.round()
            batches.append(batch)
            kept += batch["length"].shape[0]
            tried += self.env.num_envs
            for name, count in failures.items():
                totals[name] = totals.get(name, 0) + count
            print(f"[library] round {index + 1}: kept {batch['length'].shape[0]}/{self.env.num_envs}, total {kept}/{num}")
            if kept >= num:
                break
            if kept == 0 and index + 1 >= 5:
                raise RuntimeError(f"[library] no valid execution after {index + 1} rounds: {totals}")
        print(f"[library] executions {tried}, kept {kept} ({kept / max(tried, 1):.1%}), first failed check: {totals}")
        library = {name: torch.cat([batch[name] for batch in batches], dim=0)[:num] for name in batches[0]}
        library["holdout"] = torch.rand(library["length"].shape[0]) < holdout
        library["assets"] = self.assets
        library["executions"] = tried
        library["failures"] = totals
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(library, path)
        return library
