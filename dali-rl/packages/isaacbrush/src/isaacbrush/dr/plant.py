"""STATE — the plant the physics backend takes at startup: brush mass and contact, robot contact, servo model.

Profile groups ``state.brush`` (``mass``, ``friction``), ``state.tuft`` (``friction``), ``state.contact``
(``robot_friction``) and ``state.actuators`` (``stiffness``, ``damping``, ``friction``, ``armature``). Drawn once per
environment when the simulation starts, through Isaac Lab's randomization terms (which know how each backend writes
the property), in this order:

    robot contact   friction coefficient of every collision shape of the robot
    brush           friction of every collision shape of the brush, then its mass (inertia scaled with it)
    tuft            friction of the tuft shape, drawn again
    actuators       PD stiffness and damping, joint friction (static and viscous) and armature of the listed joints,
                    each a scale of its nominal value

The columns (`layout.py`: brush_mass, brush_friction, jaw_friction, stiffness, damping, joint_friction,
viscous_friction, armature) are
what the simulation holds, relative to the nominal values read when the randomizer is built: read once after the
startup draw, and on demand before it (the nominal plant, which the observation manager reads to size its groups).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs import mdp as envs_mdp
from isaaclab.managers import EventTermCfg, SceneEntityCfg

from ..mdp.events import body_shape_friction, randomize_shape_friction
from .config import Section

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _apply(env: ManagerBasedEnv, term, params: dict) -> None:
    """Build an Isaac Lab randomization term on its parameters and apply it to every environment."""
    for value in params.values():
        if isinstance(value, SceneEntityCfg):
            value.resolve(env.scene)
    cfg = EventTermCfg(func=term, mode="startup", params=params)
    term(cfg, env)(env, None, **params)


def _ratio(value: torch.Tensor, nominal: torch.Tensor) -> torch.Tensor:
    """Value over its nominal, 1 where the nominal is zero."""
    safe = torch.where(nominal.abs() > 1e-12, nominal, torch.ones_like(nominal))
    return torch.where(nominal.abs() > 1e-12, value / safe, torch.ones_like(value))


class Plant:
    def __init__(
        self,
        state: Section,
        env: ManagerBasedEnv,
        robot: str,
        brush: str,
        joints: list[str],
        jaw_bodies: list[str],
        tuft_shape: int,
    ) -> None:
        brush_section, tuft, contact, actuators = (state.sub(name) for name in ("brush", "tuft", "contact", "actuators"))
        self.brush_on = brush_section.flag()
        self.mass = brush_section.pair("mass", low=1e-3)
        self.brush_friction = brush_section.pair("friction", low=0.0)
        self.tuft_on = tuft.flag()
        self.tuft_friction = tuft.pair("friction", low=0.0)
        self.contact_on = contact.flag()
        self.robot_friction = contact.pair("robot_friction", low=0.0)
        self.actuators_on = actuators.flag()
        self.stiffness = actuators.pair("stiffness", low=1e-3)
        self.damping = actuators.pair("damping", low=0.0)
        self.joint_friction = actuators.pair("friction", low=0.0)
        self.armature = actuators.pair("armature", low=0.0)
        for section in (brush_section, tuft, contact, actuators):
            section.done()

        self.env = env
        self.robot_name, self.brush_name = robot, brush
        self.joints, self.jaw_bodies, self.tuft_shape = list(joints), list(jaw_bodies), tuft_shape
        self.robot, self.brush = env.scene[robot], env.scene[brush]
        self.joint_ids = self.robot.find_joints(self.joints, preserve_order=True)[0]
        data = self.robot.data
        # nominal plant, read before any startup draw
        self.nominal = {
            "mass": self._brush_mass().clone(),
            "stiffness": data.joint_stiffness.torch[:, self.joint_ids].clone(),
            "damping": data.joint_damping.torch[:, self.joint_ids].clone(),
            "joint_friction": data.joint_friction_coeff.torch[:, self.joint_ids].clone(),
            "viscous_friction": data.joint_viscous_friction_coeff.torch[:, self.joint_ids].clone(),
            "armature": data.joint_armature.torch[:, self.joint_ids].clone(),
        }
        # columns read back after the startup draw
        self.values: dict[str, torch.Tensor] | None = None

    def _brush_mass(self) -> torch.Tensor:
        return self.brush.data.body_mass.torch.view(self.env.num_envs, -1)[:, :1]

    def apply(self) -> None:
        """Draw the plant of every environment, then read the columns back."""
        env, robot, brush, joints = self.env, self.robot_name, self.brush_name, self.joints
        if self.contact_on:
            _apply(env, envs_mdp.randomize_rigid_body_material, self._material(robot, self.robot_friction))
        if self.brush_on:
            _apply(env, envs_mdp.randomize_rigid_body_material, self._material(brush, self.brush_friction))
            _apply(
                env,
                envs_mdp.randomize_rigid_body_mass,
                {
                    "asset_cfg": SceneEntityCfg(brush),
                    "mass_distribution_params": self.mass,
                    "operation": "scale",
                    "distribution": "uniform",
                    "recompute_inertia": True,
                    "min_mass": 1e-6,
                },
            )
        if self.tuft_on:
            randomize_shape_friction(env, None, self.tuft_shape, self.tuft_friction, SceneEntityCfg(brush))
        if self.actuators_on:
            _apply(
                env,
                envs_mdp.randomize_actuator_gains,
                {
                    "asset_cfg": SceneEntityCfg(robot, joint_names=joints, preserve_order=True),
                    "stiffness_distribution_params": self.stiffness,
                    "damping_distribution_params": self.damping,
                    "operation": "scale",
                    "distribution": "uniform",
                },
            )
            _apply(
                env,
                envs_mdp.randomize_joint_parameters,
                {
                    "asset_cfg": SceneEntityCfg(robot, joint_names=joints, preserve_order=True),
                    "friction_distribution_params": self.joint_friction,
                    "armature_distribution_params": self.armature,
                    "operation": "scale",
                    "distribution": "uniform",
                },
            )
        self.values = self.read()

    def read(self) -> dict[str, torch.Tensor]:
        """Every column as the simulation holds it now."""
        data = self.robot.data
        brush_friction, collision = body_shape_friction(self.env, self.brush)
        if len(collision) != 3:
            raise ValueError(f"domain randomization: the brush has {len(collision)} collision shapes, 3 expected")
        jaws = [body_shape_friction(self.env, self.robot, [name])[0].mean(dim=1) for name in self.jaw_bodies]
        values = {
            "brush_mass": self._brush_mass() / self.nominal["mass"],
            "brush_friction": brush_friction,
            "jaw_friction": torch.stack(jaws, dim=-1),
            "stiffness": _ratio(data.joint_stiffness.torch[:, self.joint_ids], self.nominal["stiffness"]),
            "damping": _ratio(data.joint_damping.torch[:, self.joint_ids], self.nominal["damping"]),
            "joint_friction": _ratio(data.joint_friction_coeff.torch[:, self.joint_ids], self.nominal["joint_friction"]),
            "viscous_friction": _ratio(
                data.joint_viscous_friction_coeff.torch[:, self.joint_ids], self.nominal["viscous_friction"]
            ),
            "armature": _ratio(data.joint_armature.torch[:, self.joint_ids], self.nominal["armature"]),
        }
        return {name: value.clone().float() for name, value in values.items()}

    @staticmethod
    def _material(asset: str, friction: tuple[float, float]) -> dict:
        return {
            "asset_cfg": SceneEntityCfg(asset, body_names=".*"),
            "static_friction_range": friction,
            "dynamic_friction_range": friction,
            "restitution_range": (0.0, 0.0),
            "num_buckets": 250,
            "make_consistent": False,
        }

    def params(self) -> dict[str, torch.Tensor]:
        values = self.values if self.values is not None else self.read()
        out: dict[str, torch.Tensor] = {}
        if self.brush_on:
            out["brush_mass"] = values["brush_mass"]
        if self.brush_on or self.tuft_on:
            out["brush_friction"] = values["brush_friction"]
        if self.contact_on:
            out["jaw_friction"] = values["jaw_friction"]
        if self.actuators_on:
            for name in ("stiffness", "damping", "joint_friction", "viscous_friction", "armature"):
                out[name] = values[name]
        return out
