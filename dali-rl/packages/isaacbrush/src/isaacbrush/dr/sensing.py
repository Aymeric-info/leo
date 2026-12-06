"""What the policies read of the world: joint sensing (STATE) and the camera (ENV).

Joints — profile group ``state.joints`` (``position_noise_rad``, ``velocity_noise``): white Gaussian noise on every
joint's position and velocity, drawn once per control step (every reader of a step sees the same draw). No column:
the noise levels are constants.

Camera — profile group ``env.camera`` (``bias_mm``, ``noise_mm``, ``latency_ms``): every point the cameras see gets the
episode's bias (uniform per axis, common to every point of the environment) and a white Gaussian noise per point,
axis and step, then reaches the policy ``latency`` late: a ring of the last control steps per stream of points, read
between its two nearest rows, never before the episode's first. A stream is pushed once per control step, on its
first read; a fresh episode fills its ring with its first measurement. Columns (`layout.py`): camera_bias,
camera_latency (seconds).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .config import Section


class Joints:
    def __init__(self, joints: Section, num: int, num_joints: int, device):
        self.on = joints.flag()
        self.position_noise = joints.number("position_noise_rad", low=0.0)
        self.velocity_noise = joints.number("velocity_noise", low=0.0)
        joints.done()
        # noise of the current control step on every joint position [rad] and velocity [rad/s]
        self.pos_noise = torch.zeros(num, num_joints, device=device)
        self.vel_noise = torch.zeros(num, num_joints, device=device)
        # control step the noise was drawn at
        self.stamp = -1

    def step(self, stamp: int) -> None:
        """Draw the noise of a new control step."""
        if not self.on or stamp == self.stamp:
            return
        self.stamp = stamp
        self.pos_noise.normal_().mul_(self.position_noise)
        self.vel_noise.normal_().mul_(self.velocity_noise)


@dataclass
class _Stream:
    ring: torch.Tensor  # (size, N, K, 3), measurements of the last control steps
    age: torch.Tensor  # (N,), control steps since the episode start
    fresh: torch.Tensor  # (N,), episodes not yet measured
    stamp: int  # control step of the last push
    out: torch.Tensor  # (N, K, 3), what the policy reads at that step


class Camera:
    def __init__(self, camera: Section, num: int, step_dt: float, device):
        self.on = camera.flag()
        self.bias_range = camera.number("bias_mm", low=0.0) * 1e-3
        self.noise = camera.number("noise_mm", low=0.0) * 1e-3
        self.latency_range = camera.pair("latency_ms", low=0.0)
        camera.done()
        self.num, self.step_dt, self.device = num, float(step_dt), device
        self.size = int(math.ceil(self.latency_range[1] * 1e-3 / self.step_dt)) + 2
        # extrinsic error of each environment's camera, base frame [m]
        self.bias = torch.zeros(num, 3, device=device)
        # capture-to-observation delay [s]
        self.latency = torch.zeros(num, device=device)
        self.streams: dict[str, _Stream] = {}

    def draw(self, env_ids: torch.Tensor) -> None:
        if not self.on:
            return
        k, device = len(env_ids), self.device
        self.bias[env_ids] = (torch.rand(k, 3, device=device) * 2.0 - 1.0) * self.bias_range
        lo, hi = self.latency_range
        self.latency[env_ids] = (torch.rand(k, device=device) * (hi - lo) + lo) * 1e-3
        for stream in self.streams.values():
            stream.fresh[env_ids] = True
            # the next read measures again, even within the control step of a read before the draw
            stream.stamp = -1

    def perceive(self, name: str, points: torch.Tensor, stamp: int) -> torch.Tensor:
        """What the policy reads of the points ``(N, K, 3)`` of stream ``name`` at control step ``stamp``."""
        if not self.on:
            return points
        stream = self.streams.get(name)
        if stream is None:
            stream = _Stream(
                ring=points.new_zeros(self.size, *points.shape),
                age=torch.zeros(self.num, dtype=torch.long, device=self.device),
                fresh=torch.ones(self.num, dtype=torch.bool, device=self.device),
                stamp=-1,
                out=points,
            )
            self.streams[name] = stream
        if stream.stamp == stamp:
            return stream.out
        stream.stamp = stamp
        seen = points + self.bias[:, None, :] + self.noise * torch.randn_like(points)
        fresh = stream.fresh
        stream.age = torch.where(fresh, torch.zeros_like(stream.age), stream.age + 1)
        stream.ring = torch.where(fresh[None, :, None, None], seen[None], stream.ring)
        stream.fresh = torch.zeros_like(fresh)
        envs = torch.arange(self.num, device=self.device)
        stream.ring[stream.age % self.size, envs] = seen
        lag = torch.minimum(self.latency / self.step_dt, stream.age.float())
        back = lag.floor().long()
        frac = (lag - back.float())[:, None, None]
        near = stream.ring[(stream.age - back) % self.size, envs]
        far = stream.ring[(stream.age - torch.minimum(back + 1, stream.age)) % self.size, envs]
        stream.out = near + frac * (far - near)
        return stream.out

    def params(self) -> dict[str, torch.Tensor]:
        if not self.on:
            return {}
        return {"camera_bias": self.bias.clone(), "camera_latency": self.latency[:, None].clone()}
