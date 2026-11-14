"""Recording and replay of the reset banks of the brush maneuver tasks.

A recording round runs on every environment at once: lay out the table and let the brush settle in its jar with the
arm parked, place the candidate states of one bank, reject those whose robot overlaps a prop or the brush, simulate
the validation steps holding the hand still, and keep the states whose hand stayed put and whose brush stayed put
(not held) or stayed in the hand (held). The kept states are saved after the validation steps.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from isaaclab.utils.math import quat_apply_inverse

from leo.brush import scene

from isaaclab_tasks.core.lift.mdp.events import mesh_clearance
from isaaclab_tasks.core.lift.mdp.events_cfg import MeshClearanceCfg
from isaaclab_tasks.core.lift.mdp.utils import get_reset_state, set_reset_state

from ..mdp.events import reset_table_layout
from ..mdp.reset_banks import bank_assets, load_bank
from .samplers import BankSampler, BankSettings

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

HELD_PREFIX = "held_"
"""Prefix of the banks whose brush starts in the hand."""

ARM_LINKS = ["shoulder", "upper_arm", "lower_arm", "wrist"]
"""Arm bodies between the base, which stands on the table, and the jaws, which hold the brush on purpose."""

JAWS = [scene.FIXED_JAW, scene.MOVING_JAW]
"""Bodies of the two jaws."""


class BankRecorder:
    """Records the banks of one maneuver task."""

    def __init__(
        self,
        env: ManagerBasedRLEnv,
        settings: BankSettings,
        layout: dict,
        settle_steps: int = 10,
        validate_steps: int = 10,
        prop_clearance: float = 0.005,
        brush_clearance: float = 0.002,
        hand_drift: float = 0.02,
        brush_drift: float = 0.01,
    ):
        self.env = env
        self.sampler = BankSampler(env, settings)
        self.command = self.sampler.command
        self.layout = layout
        self.settle_steps = settle_steps
        self.validate_steps = validate_steps
        self.hand_drift = hand_drift
        self.brush_drift = brush_drift
        self.assets = bank_assets(env)
        self.all_ids = torch.arange(env.num_envs, device=env.device)

        def clearance(object_name: str, body_names: str | list[str], min_clearance: float) -> mesh_clearance:
            cfg = MeshClearanceCfg(
                asset_name="robot", body_names=body_names, object_name=object_name, min_clearance=min_clearance
            )
            return mesh_clearance(cfg, env)

        self.prop_criteria = {
            "table": clearance("table", ARM_LINKS + JAWS, prop_clearance),
            "jar": clearance("jar", ".*", prop_clearance),
            "palette": clearance("palette", ".*", prop_clearance),
        }
        self.brush_criterion = clearance("object", ".*", brush_clearance)
        self.arm_brush_criterion = clearance("object", ARM_LINKS, brush_clearance)

    def actions(self, gripper: torch.Tensor | float) -> torch.Tensor:
        """Zero arm motion and the given gripper command."""
        actions = torch.zeros(self.env.num_envs, self.env.action_manager.total_action_dim, device=self.env.device)
        actions[:, -1] = gripper
        return actions

    def brush_in_hand(self) -> torch.Tensor:
        """Brush top and tip in the hand frame, shape (N, 2, 3)."""
        hand_pos, hand_quat = self.command.hand_pose_w()
        points = self.command.brush_points_w()
        return torch.stack(
            [quat_apply_inverse(hand_quat, points[:, index] - hand_pos) for index in range(2)], dim=1
        )

    def round(self, bank: str) -> tuple[torch.Tensor, dict[str, int]]:
        """One recording round of a bank: the kept states and the count of candidates failing each check."""
        env = self.env
        held_bank = bank.startswith(HELD_PREFIX)
        env.reset()
        reset_table_layout(env, self.all_ids, **self.layout)
        self.sampler.park()
        open_gripper = self.actions(1.0)
        for _ in range(self.settle_steps):
            env.step(open_gripper)

        gripper, sampled = getattr(self.sampler, bank)()
        # the arm position target restarts from the placed pose
        env.action_manager.reset()
        checks = {"sampling": sampled}
        for name, criterion in self.prop_criteria.items():
            checks[f"robot_{name}"] = criterion(env, self.all_ids)
        # the jaws press on a held brush on purpose: only its clearance to the other arm links is checked
        if held_bank:
            checks["arm_brush"] = self.arm_brush_criterion(env, self.all_ids)
        else:
            checks["robot_brush"] = self.brush_criterion(env, self.all_ids)

        pads_start = self.command.pads_pos_w().clone()
        brush_start = self.command.brush_points_w().clone()
        in_hand_start = self.brush_in_hand().clone()
        stable = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        actions = self.actions(gripper)
        for _ in range(self.validate_steps):
            _, _, terminated, truncated, _ = env.step(actions)
            stable &= ~(terminated | truncated)
        checks["simulation"] = stable
        checks["hand_still"] = torch.linalg.norm(self.command.pads_pos_w() - pads_start, dim=-1) < self.hand_drift
        if held_bank:
            checks["brush_held"] = self.command.brush_held()
            moved = torch.linalg.norm(self.brush_in_hand() - in_hand_start, dim=-1).amax(dim=1)
        else:
            moved = torch.linalg.norm(self.command.brush_points_w() - brush_start, dim=-1).amax(dim=1)
        checks["brush_still"] = moved < self.brush_drift

        valid = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        failures = {}
        for name, passed in checks.items():
            failures[name] = int((valid & ~passed).sum())
            valid &= passed
        ids = self.all_ids[valid]
        return get_reset_state(env, ids, self.assets, is_relative=True), failures

    def record(self, bank: str, num_states: int, path: Path, max_rounds: int = 200) -> int:
        """Record a bank until it holds ``num_states`` states and save it; the number of candidates tried."""
        states, tried = [], 0
        kept = 0
        totals: dict[str, int] = {}
        for index in range(max_rounds):
            batch, failures = self.round(bank)
            states.append(batch)
            kept += batch.shape[0]
            tried += self.env.num_envs
            for name, count in failures.items():
                totals[name] = totals.get(name, 0) + count
            print(f"[{bank}] round {index + 1}: kept {batch.shape[0]}/{self.env.num_envs}, total {kept}/{num_states}")
            if kept >= num_states:
                break
            if kept == 0 and index + 1 >= 10:
                raise RuntimeError(f"[{bank}] no valid state after {index + 1} rounds: {totals}")
        print(f"[{bank}] candidates {tried}, kept {kept} ({kept / max(tried, 1):.1%}), first failed check: {totals}")
        state = torch.cat(states, dim=0)[:num_states].cpu()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"assets": self.assets, "state": state, "bank": bank, "candidates": tried, "failures": totals}, path)
        return tried


def show_banks(env: ManagerBasedRLEnv, bank_dir: Path, banks: list[str], steps: int = 30, rounds: int = 3):
    """Restore random states of each bank (``<maneuver>/<bank>``) to every environment and simulate them holding the
    hand still."""
    assets = bank_assets(env)
    all_ids = torch.arange(env.num_envs, device=env.device)
    for bank in banks:
        states = load_bank(bank_dir / f"{bank}.pt", assets, env.device)
        gripper = -1.0 if Path(bank).name.startswith(HELD_PREFIX) else 1.0
        actions = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
        actions[:, -1] = gripper
        print(f"[{bank}] {states.shape[0]} states")
        for _ in range(rounds):
            env.reset()
            rows = torch.randint(0, states.shape[0], (env.num_envs,), device=env.device)
            set_reset_state(env, states[rows], all_ids, assets, is_relative=True)
            for _ in range(steps):
                env.step(actions)
