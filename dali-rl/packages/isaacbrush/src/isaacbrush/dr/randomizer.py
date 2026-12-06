"""DomainRandomizer — the one object the brush tasks talk to about domain randomization, and the only one that draws.

It reads the profile of the environment configuration's ``dr`` field (`config.py`) and composes the modules, each
owning its draws: `plant` (startup), `servo` (per episode), `sensing` (joints per step, camera per episode and step).
It is the event term ``domain_randomization`` (mode ``startup``); the reset term ``domain_randomization_episode``
(`draw_episode`), first of the reset terms, draws the episode before the starts are restored, so that a start reads
the episode it begins.

    __call__ (startup)       draw the plant of every environment (Isaac Lab randomization terms), read it back;
                             before, the plant columns read the nominal plant
    draw(env_ids)            the episode: servo delay and zero offsets, camera bias and latency
    joint_pos / joint_vel    what the joint sensors read: true + zero offset + noise of the control step
    target                   the position target the servos reach at a physics step: delayed, minus the offset
    perceive(name, points)   what the cameras give of points of the base frame: bias, noise, latency
    params(columns)          (N, P), ENV ‖ STATE, the enabled groups' columns only (`layout.py`, `self.layout`), or
                             the named ones among them

Every hook runs without autograd and leaves its input unchanged when its group is disabled, so a task whose profile
only enables the plant groups reads the bare simulator.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import EventTermCfg, ManagerTermBase

from .config import load
from .layout import Layout
from .plant import Plant
from .sensing import Camera, Joints
from .servo import Servo

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

TERM = "domain_randomization"
"""Name of the randomizer's event term in the brush tasks."""


class DomainRandomizer(ManagerTermBase):
    """Plant drawn at startup, episode drawn at every reset, sensing and servo interface per step."""

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        profile = load(env.cfg.dr)
        if profile is None:
            raise ValueError("domain randomization: the environment configuration sets no `dr` profile")
        params = cfg.params
        self.robot = env.scene[params["robot"]]
        num, device = env.num_envs, env.device
        num_joints = self.robot.num_joints
        calibrated = self.robot.find_joints(params["calibrated_joints"], preserve_order=True)[0]
        world, state = profile.sub("env"), profile.sub("state")
        self.plant = Plant(
            state, env, params["robot"], params["brush"], params["joints"], params["jaw_bodies"], params["tuft_shape"]
        )
        self.servo = Servo(state.sub("servo"), num, num_joints, calibrated, env.physics_dt, device)
        self.joints = Joints(state.sub("joints"), num, num_joints, device)
        self.camera = Camera(world.sub("camera"), num, env.step_dt, device)
        for section in (world, state, profile):
            section.done()
        self.layout = Layout.of(profile.data)

    @torch.no_grad()
    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | None,
        robot: str,
        brush: str,
        joints: list[str],
        calibrated_joints: list[str],
        jaw_bodies: list[str],
        tuft_shape: int,
    ):
        if self.servo.on and env.sim.physics_manager.handles_decimation():
            raise RuntimeError("domain randomization: the servo delay needs one action application per physics step")
        self.plant.apply()

    @torch.no_grad()
    def draw(self, env_ids: torch.Tensor) -> None:
        """Draw the episode of some environments."""
        self.servo.draw(env_ids)
        self.camera.draw(env_ids)

    """
    Sensing and servo interface.
    """

    def _stamp(self) -> int:
        return int(self._env.common_step_counter)

    @torch.no_grad()
    def joint_pos(self, joint_ids) -> torch.Tensor:
        """Position the sensors of some joints read, shape (N, len(joint_ids)) [rad]."""
        value = self.robot.data.joint_pos.torch[:, joint_ids]
        if self.servo.on:
            value = value + self.servo.offset[:, joint_ids]
        if self.joints.on:
            self.joints.step(self._stamp())
            value = value + self.joints.pos_noise[:, joint_ids]
        return value

    @torch.no_grad()
    def joint_vel(self, joint_ids) -> torch.Tensor:
        """Velocity the sensors of some joints read, shape (N, len(joint_ids)) [rad/s]."""
        value = self.robot.data.joint_vel.torch[:, joint_ids]
        if self.joints.on:
            self.joints.step(self._stamp())
            value = value + self.joints.vel_noise[:, joint_ids]
        return value

    def target(self, joint_ids, target: torch.Tensor, previous: torch.Tensor, substep: int) -> torch.Tensor:
        """Position target the servos of some joints reach at physics step ``substep`` of the control step, from the
        targets of this control step and of the previous one, in the frame the sensors read."""
        return self.servo.target(joint_ids, target, previous, substep)

    @torch.no_grad()
    def perceive(self, name: str, points: torch.Tensor) -> torch.Tensor:
        """What the cameras give of points ``(N, K, 3)`` of the base frame, stream ``name``."""
        return self.camera.perceive(name, points, self._stamp())

    """
    Privileged vector.
    """

    @torch.no_grad()
    def params(self, columns: list[str] | None = None) -> torch.Tensor:
        """``(N, layout.dim)`` the privileged vector, the enabled groups' columns, ENV then STATE; only the named
        columns (those of them the layout holds) when ``columns`` is given."""
        values = {**self.camera.params(), **self.plant.params(), **self.servo.params()}
        vector = self.layout.assemble(values, self.num_envs, self.device)
        return vector if columns is None else vector[:, self.layout.indices(columns)]


def randomizer(env: ManagerBasedRLEnv) -> DomainRandomizer:
    """The domain randomizer of a brush task."""
    term = env.event_manager.get_term_cfg(TERM).func
    if not isinstance(term, DomainRandomizer):
        raise RuntimeError("domain randomization: the randomizer is read before the simulation starts")
    return term


def draw_episode(env: ManagerBasedRLEnv, env_ids: torch.Tensor):
    """Reset term: draw the episode of the resetting environments."""
    randomizer(env).draw(env.scene._ALL_INDICES[env_ids])
