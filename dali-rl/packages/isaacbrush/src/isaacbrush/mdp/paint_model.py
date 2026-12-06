"""Paint mission of ``Leo-Paint-SO101`` as functions of tensors: state, observations, rewards and episode end.

The environment and the agent's imagination call the same functions. The environment reads the mechanical state
after each control step from the simulator; the agent predicts it with its learned dynamics. Everything else (canvas,
load, observations, rewards, probability that the episode ends) follows from that state here, differentiably.

The state of a batch of environments is a ``TensorDict``:

- ``rigid`` (29): mechanical state in the base frame, laid out by the slices below;
- ``context`` (8, + P): brush mass, friction of the jaws, friction of the tuft, ferrule and handle, sheet center
  (x, y), height of the sheet surface, then the P columns of the domain randomization's privileged vector when the
  model has them (``PaintModelCfg.domain_params``);
- ``window`` (3): window center on the sheet surface, in the base frame;
- ``target``, ``canvas`` (size, size): coverage to reach and coverage laid since the start of the episode;
- ``load``, ``outside``: brush load, paint laid outside the window [pixel];
- ``brush`` (2): laid radius of a fully pressed tip [m] and area a full load covers [m^2];
- ``history`` (3, 27): actor vector of the last three control steps, oldest first;
- ``action`` (6): previous action;
- ``error`` (4): paint lacking and paint in excess per pixel, then error on each coarser block size [pixel];
- ``potential``: reach field at the tip;
- ``target_sum``: paint of the target [pixel].
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import torch
from tensordict import TensorDict

from leo.brush import canvas as canvas_lib

from .. import kinematics

if TYPE_CHECKING:
    from .paint_cfg import PaintModelCfg

JOINT_POS = slice(0, 6)
"""Arm joints then moving jaw [rad]."""

JOINT_VEL = slice(6, 12)
"""Velocity of the arm joints then of the moving jaw [rad/s]."""

ARM_TARGET = slice(12, 17)
"""Position target of the arm joints [rad]."""

TOP = slice(17, 20)
"""Brush top [m]."""

TIP = slice(20, 23)
"""Brush tip [m]."""

POINT_VEL = slice(23, 29)
"""Velocity of the brush top then of its tip [m/s]."""

RIGID_DIM = 29
CONTEXT_DIM = 8
ACTION_DIM = 6
VECTOR_DIM = 27
HISTORY = 3

REWARD_TERMS = ("canvas", "reach", "rest", "over_press", "action_rate", "brush_lost")
"""Reward terms, in the order of the contract."""

RECORDED = ("rigid", "action", "context", "window", "brush", "load")
"""Entries of the recorded executions handed to the agent."""


class PaintModel:
    """Paint mission of a task: what the environment hands to the agent."""

    rigid_dim = RIGID_DIM
    context_dim = CONTEXT_DIM
    action_dim = ACTION_DIM

    def __init__(
        self,
        cfg: PaintModelCfg,
        limits: torch.Tensor,
        reader: Callable[[], TensorDict] | None = None,
        recorder: Callable[[], dict[str, torch.Tensor] | None] | None = None,
    ):
        """
        Args:
            cfg: Mission settings.
            limits: Position limits of the arm joints, shape (5, 2) [rad].
            reader: Returns the state of the simulated environments.
            recorder: Returns the executions recorded by the task, ``None`` when it has none.
        """
        self.cfg = cfg
        self.limits = limits
        self._reader = reader
        self._recorder = recorder
        self._grasp_point = torch.tensor(cfg.geometry.grasp_point)
        self._grasp_axis = torch.tensor(cfg.geometry.grasp_axis)

    """
    Interface of the agent.
    """

    def read(self) -> TensorDict:
        """State of the simulated environments, as of the last control step."""
        return self._reader().clone()

    def recorded(self) -> dict[str, torch.Tensor] | None:
        """Executions recorded by the task, to fit the dynamics on, or ``None``.

        Each execution is one episode without reset: ``rigid`` (N, T + 1, 29), ``action`` (N, T, 6), ``context``
        (N, 8), ``window`` (N, 3), ``brush`` (N, 2), ``load`` (N, T + 1).
        """
        return None if self._recorder is None else self._recorder()

    def observe(self, state: TensorDict) -> dict[str, torch.Tensor]:
        """Noise-free observation groups of a state.

        ``fovea`` (2, fovea, fovea): target and canvas cropped around the tip, one pixel per canvas pixel;
        ``periphery`` (2, size / block, size / block): target and canvas of the whole window, block-averaged;
        ``policy`` (81): actor vector of the last three steps; ``state`` (29); ``context`` (8, then the privileged
        vector when the model has one); ``rma_params``: the columns of the privileged vector RMA reads, when the model
        names them.
        """
        cfg = self.cfg
        images = torch.stack((state["target"], state["canvas"]), dim=1)
        tip = state["rigid"][:, TIP] - state["window"]
        half = cfg.canvas.extent / 2
        steps = (torch.arange(cfg.fovea, device=tip.device, dtype=tip.dtype) + 0.5 - cfg.fovea / 2) * cfg.canvas.pixel
        # sampling grid: last axis is (column, row), which are (y, x) of the window frame
        rows = (tip[:, 0, None] + steps)[:, :, None].expand(-1, cfg.fovea, cfg.fovea)
        cols = (tip[:, 1, None] + steps)[:, None, :].expand(-1, cfg.fovea, cfg.fovea)
        grid = torch.stack((cols, rows), dim=-1) / half
        fovea = torch.nn.functional.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        periphery = torch.nn.functional.avg_pool2d(images, cfg.periphery_block)
        groups = {
            "fovea": fovea,
            "periphery": periphery,
            "policy": state["history"].flatten(1),
            "state": state["rigid"],
            "context": state["context"],
        }
        if cfg.rma_params:
            groups["rma_params"] = state["context"][:, CONTEXT_DIM:][:, list(cfg.rma_params)]
        return groups

    def project(self, rigid: torch.Tensor, action: torch.Tensor, rigid_next: torch.Tensor) -> torch.Tensor:
        """Mechanical state after a step with what is known exactly put in place of its prediction.

        The arm position target accumulates the scaled action within the joint limits, and the brush top stays one
        brush length away from the tip.
        """
        limits = self.limits.to(rigid)
        target = rigid[:, ARM_TARGET] + self.cfg.arm_action_scale * action[:, :5]
        target = torch.maximum(torch.minimum(target, limits[:, 1]), limits[:, 0])
        tip = rigid_next[:, TIP]
        axis = torch.nn.functional.normalize(rigid_next[:, TOP] - tip, dim=-1)
        top = tip + self.cfg.geometry.brush_length * axis
        return torch.cat((rigid_next[:, : ARM_TARGET.start], target, top, rigid_next[:, TIP.start :]), dim=-1)

    def advance(
        self, state: TensorDict, action: torch.Tensor, rigid_next: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        """State after a control step, from the action taken and the mechanical state it led to.

        Returns:
            The next state; the reward of the step, shape (N,); the probability that the episode ends by a lost
            brush, shape (N,); the value of each reward term before its weight, plus ``lost``, whether the brush is
            lost under the hard rule of the environment.
        """
        cfg = self.cfg
        window, target, total = state["window"], state["target"], state["target_sum"]
        start = state["rigid"][:, TIP] - window
        end = rigid_next[:, TIP] - window
        laid = canvas_lib.deposit(
            state["canvas"], state["load"], state["outside"], start, end, state["brush"][:, 0], state["brush"][:, 1], cfg.canvas
        )

        # per-pixel error changes only on the patch the tip swept
        wanted = target.flatten(1).gather(1, laid.index)
        relu = torch.nn.functional.relu
        lack = state["error"][:, 0] + (laid.inside * (relu(wanted - laid.after) - relu(wanted - laid.before))).sum(dim=1)
        excess = state["error"][:, 1] + (laid.inside * (relu(laid.after - wanted) - relu(laid.before - wanted))).sum(dim=1)
        coarse = [self._block_error(target, laid.canvas, block) for block in cfg.error_scales[1:]]
        error = torch.stack((lack, excess, *coarse), dim=1)
        potential = self._potential(target, laid.canvas, end, total)

        height = end[:, 2]
        working = (lack / (cfg.rest_lack * total)).clamp(max=1.0) * canvas_lib.paint_opacity(laid.load, cfg.canvas)
        gap = self.grasp_gap(rigid_next)
        open_prob = torch.sigmoid(action[:, 5] / cfg.lost_action_blur)
        gap_prob = torch.sigmoid((gap - cfg.lost_gap) / cfg.lost_gap_blur)
        lost_prob = 1.0 - (1.0 - open_prob) * (1.0 - gap_prob)
        terms = {
            "canvas": self.error(state["error"], state["outside"], total) - self.error(error, laid.outside, total),
            "reach": potential - state["potential"],
            "rest": (1.0 - working) * (height / cfg.rest_height).clamp(0.0, 1.0),
            "over_press": relu(-height - cfg.canvas.depth_sat) / cfg.canvas.depth_sat,
            "action_rate": (action - state["action"]).square().sum(dim=1),
            "brush_lost": lost_prob,
        }
        reward = sum(cfg.weights[name] * terms[name] for name in REWARD_TERMS) * cfg.step_dt
        terms["lost"] = (action[:, 5] >= 0.0) | (gap > cfg.lost_gap)

        vector = self._vector(rigid_next, window, action, laid.load)
        next_state = TensorDict(
            {
                "rigid": rigid_next,
                "context": state["context"],
                "window": window,
                "target": target,
                "canvas": laid.canvas,
                "load": laid.load,
                "outside": laid.outside,
                "brush": state["brush"],
                "history": torch.cat((state["history"][:, 1:], vector[:, None]), dim=1),
                "action": action,
                "error": error,
                "potential": potential,
                "target_sum": total,
            },
            batch_size=state.batch_size,
        )
        return next_state, reward, lost_prob, terms

    """
    Interface of the environment.
    """

    def begin(
        self,
        rigid: torch.Tensor,
        context: torch.Tensor,
        window: torch.Tensor,
        target: torch.Tensor,
        canvas: torch.Tensor,
        load: torch.Tensor,
        outside: torch.Tensor,
        brush: torch.Tensor,
    ) -> TensorDict:
        """State at the start of an episode: no previous action, history filled with the first actor vector."""
        cfg = self.cfg
        total = target.sum(dim=(1, 2)).clamp(min=1.0)
        relu = torch.nn.functional.relu
        error = torch.stack(
            (
                relu(target - canvas).sum(dim=(1, 2)),
                relu(canvas - target).sum(dim=(1, 2)),
                *(self._block_error(target, canvas, block) for block in cfg.error_scales[1:]),
            ),
            dim=1,
        )
        action = torch.zeros(rigid.shape[0], ACTION_DIM, dtype=rigid.dtype, device=rigid.device)
        vector = self._vector(rigid, window, action, load)
        return TensorDict(
            {
                "rigid": rigid,
                "context": context,
                "window": window,
                "target": target,
                "canvas": canvas,
                "load": load,
                "outside": outside,
                "brush": brush,
                "history": vector[:, None].repeat(1, HISTORY, 1),
                "action": action,
                "error": error,
                "potential": self._potential(target, canvas, rigid[:, TIP] - window, total),
                "target_sum": total,
            },
            batch_size=[rigid.shape[0]],
        )

    def error(self, error: torch.Tensor, outside: torch.Tensor, total: torch.Tensor) -> torch.Tensor:
        """Canvas error E, 1 on a blank canvas and 0 on a perfect copy, shape (N,)."""
        beta = self.cfg.excess_weight
        pyramid = (error[:, 0] + beta * error[:, 1] + error[:, 2:].sum(dim=1)) / len(self.cfg.error_scales)
        return (pyramid + beta * outside) / total

    def metrics(self, state: TensorDict) -> dict[str, torch.Tensor]:
        """Measures of a painting, each of shape (N,): fidelity, shares of the target lacking and in excess, overlap
        of the thresholded target and canvas, tip height, and whether the success condition holds."""
        cfg = self.cfg
        total = state["target_sum"]
        wanted, painted = state["target"] > 0.5, state["canvas"] > 0.5
        union = (wanted | painted).sum(dim=(1, 2)).clamp(min=1)
        fidelity = 1.0 - self.error(state["error"], state["outside"], total)
        excess = (state["error"][:, 1] + state["outside"]) / total
        height = state["rigid"][:, TIP.stop - 1] - state["window"][:, 2]
        held = self.grasp_gap(state["rigid"]) <= cfg.lost_gap
        success = (fidelity >= cfg.success_fidelity) & (excess <= cfg.success_excess) & (height > cfg.success_height)
        return {
            "fidelity": fidelity,
            "lack": state["error"][:, 0] / total,
            "excess": excess,
            "overlap": (wanted & painted).sum(dim=(1, 2)) / union,
            "height": height,
            "success": (success & held).to(fidelity.dtype),
        }

    def grasp_points(self, rigid: torch.Tensor) -> torch.Tensor:
        """Brush top and tip in the standard grasp of the hand, by forward kinematics, shape (N, 2, 3)."""
        geometry = self.cfg.geometry
        pads, axis = self._hand(rigid)
        top = pads + geometry.grasp_from_top * axis
        tip = pads - (geometry.brush_length - geometry.grasp_from_top) * axis
        return torch.stack((top, tip), dim=1)

    def grasp_gap(self, rigid: torch.Tensor) -> torch.Tensor:
        """Mean distance of the brush top and tip to their standard-grasp position, shape (N,) [m]."""
        points = torch.stack((rigid[:, TOP], rigid[:, TIP]), dim=1)
        return ((self.grasp_points(rigid) - points).square().sum(dim=-1) + 1e-12).sqrt().mean(dim=1)

    """
    Helpers.
    """

    def _hand(self, rigid: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Center of the jaw pads and grasp axis of the hand, by forward kinematics, each of shape (N, 3)."""
        if self._grasp_point.device != rigid.device or self._grasp_point.dtype != rigid.dtype:
            self._grasp_point, self._grasp_axis = self._grasp_point.to(rigid), self._grasp_axis.to(rigid)
        pads, axis, _ = kinematics.forward_kinematics(rigid[:, :5], self._grasp_point, self._grasp_axis)
        return pads, axis

    def _vector(self, rigid: torch.Tensor, window: torch.Tensor, action: torch.Tensor, load: torch.Tensor) -> torch.Tensor:
        """Actor vector of one step: tip, brush axis, pads center, joints, target gap, action, load, shape (N, 27)."""
        tip = rigid[:, TIP]
        axis = torch.nn.functional.normalize(rigid[:, TOP] - tip, dim=-1)
        pads, _ = self._hand(rigid)
        gap = rigid[:, ARM_TARGET] - rigid[:, :5]
        return torch.cat((tip - window, axis, pads - window, rigid[:, JOINT_POS], gap, action, load[:, None]), dim=-1)

    def _block_error(self, target: torch.Tensor, canvas: torch.Tensor, block: int) -> torch.Tensor:
        """Paint lacking plus weighted paint in excess of the block averages, shape (N,) [pixel]."""
        pool = torch.nn.functional.avg_pool2d
        difference = pool(target[:, None], block) - pool(canvas[:, None], block)
        relu = torch.nn.functional.relu
        return block**2 * (relu(difference) + self.cfg.excess_weight * relu(-difference)).sum(dim=(1, 2, 3))

    def _potential(self, target: torch.Tensor, canvas: torch.Tensor, tip: torch.Tensor, total: torch.Tensor) -> torch.Tensor:
        """Reach field at the tip: remaining work of each block, discounted by its distance to the tip, shape (N,)."""
        cfg = self.cfg
        block = cfg.reach_block
        pool = torch.nn.functional.avg_pool2d
        remaining = torch.nn.functional.relu(pool(target[:, None], block) - pool(canvas[:, None], block))[:, 0]
        blocks = cfg.canvas.size // block
        centers = (torch.arange(blocks, device=tip.device, dtype=tip.dtype) + 0.5 - blocks / 2) * block * cfg.canvas.pixel
        squared = (
            (centers[None, :, None] - tip[:, 0, None, None]) ** 2
            + (centers[None, None, :] - tip[:, 1, None, None]) ** 2
            + tip[:, 2, None, None] ** 2
        )
        nearness = 1.0 / (1.0 + (squared + 1e-12).sqrt() / cfg.reach_scale)
        return block**2 * (remaining * nearness).sum(dim=(1, 2)) / total
