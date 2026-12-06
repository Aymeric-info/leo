"""STATE — the servo interface: delay of a new position target, encoder zero offset.

Profile group ``state.servo`` (``latency_ms``, ``calibration_rad``). Drawn per environment at every episode start.

    latency      a new position target reaches the servo ``lag`` physics steps after the control step starts,
                 ``lag = round(latency / physics_dt)``; the previous target holds until then
    calibration  each calibrated joint reads ``true + offset``; the target it is sent, in the frame it reads, is
                 reached at ``target - offset``

Columns (`layout.py`): servo_latency (lag x physics_dt, seconds), calibration (offset of each calibrated joint).
"""

from __future__ import annotations

import torch

from .config import Section


class Servo:
    def __init__(self, servo: Section, num: int, num_joints: int, calibrated: list[int], physics_dt: float, device):
        self.on = servo.flag()
        self.latency_ms = servo.pair("latency_ms", low=0.0)
        self.calibration = servo.number("calibration_rad", low=0.0)
        servo.done()
        self.physics_dt, self.device = float(physics_dt), device
        self.calibrated = torch.tensor(calibrated, dtype=torch.long, device=device)
        # delay of a new target of each environment [physics steps]
        self.lag = torch.zeros(num, dtype=torch.long, device=device)
        # zero offset of every robot joint, zero on the joints not calibrated [rad]
        self.offset = torch.zeros(num, num_joints, device=device)

    def draw(self, env_ids: torch.Tensor) -> None:
        if not self.on:
            return
        k = len(env_ids)
        lo, hi = self.latency_ms
        latency = torch.rand(k, device=self.device) * (hi - lo) + lo
        self.lag[env_ids] = torch.round(latency * 1e-3 / self.physics_dt).long()
        offset = (torch.rand(k, len(self.calibrated), device=self.device) * 2.0 - 1.0) * self.calibration
        self.offset[env_ids[:, None], self.calibrated[None, :]] = offset

    def target(self, joint_ids, target: torch.Tensor, previous: torch.Tensor, substep: int) -> torch.Tensor:
        """Position target the servos of ``joint_ids`` reach at physics step ``substep`` of the control step."""
        if not self.on:
            return target
        held = (substep < self.lag)[:, None]
        return torch.where(held, previous, target) - self.offset[:, joint_ids]

    def params(self) -> dict[str, torch.Tensor]:
        if not self.on:
            return {}
        return {
            "servo_latency": (self.lag.float() * self.physics_dt)[:, None],
            "calibration": self.offset[:, self.calibrated],
        }
