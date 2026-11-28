"""Observation terms of the brush maneuver tasks, read from the maneuver command, in the base frame."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg

from .maneuver_cfg import ADVANTAGE_GROUPS, MANEUVERS

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject
    from isaaclab.envs import ManagerBasedRLEnv

    from .maneuver import ManeuverCommand


def _command(env: ManagerBasedRLEnv, command_name: str) -> ManeuverCommand:
    return env.command_manager.get_term(command_name)


def target_offset(env: ManagerBasedRLEnv, command_name: str = "maneuver") -> torch.Tensor:
    """Target minus current position of the brush top, then of its tip, shape (N, 6) [m]."""
    return _command(env, command_name).target_offset_b().flatten(1)


def brush_hold(env: ManagerBasedRLEnv, command_name: str = "maneuver") -> torch.Tensor:
    """Whether the tracked brush is in the hand, shape (N, 1): both jaws press on the brush, or the brush is that of an
    empty hand carried in its place."""
    command = _command(env, command_name)
    return (command.brush_held() | command.free_hand).float().unsqueeze(-1)


def arm_pos(env: ManagerBasedRLEnv, command_name: str = "maneuver") -> torch.Tensor:
    """Center between the jaw pads, shape (N, 3) [m]."""
    command = _command(env, command_name)
    return command.to_base(command.pads_pos_w())


def arm_vel(env: ManagerBasedRLEnv, command_name: str = "maneuver") -> torch.Tensor:
    """Linear velocity of the center between the jaw pads, shape (N, 3) [m/s]."""
    return _command(env, command_name).pads_lin_vel_w()


def jar_pos(env: ManagerBasedRLEnv, command_name: str = "maneuver") -> torch.Tensor:
    """Center of the jar opening, then of its inner floor, shape (N, 6) [m]."""
    command = _command(env, command_name)
    return command.to_base(command.jar_points_w()).flatten(1)


def maneuver(env: ManagerBasedRLEnv, command_name: str = "maneuver") -> torch.Tensor:
    """One-hot of the maneuver of each environment: grasp, carry, stow, shape (N, 3)."""
    return _command(env, command_name).one_hot


def advantage_group(env: ManagerBasedRLEnv, command_name: str = "maneuver") -> torch.Tensor:
    """One-hot of the advantage group of each environment: grasp, carry, dip, stow, shape (N, 4).

    A carry that dips the brush (its current target in the paint, or reached in the maneuver) is in ``dip``.
    """
    command = _command(env, command_name)
    groups = torch.tensor([ADVANTAGE_GROUPS.index(name) for name in MANEUVERS], device=env.device)
    ids = groups[command.maneuver_ids]
    dip = command.plays("carry") & (command.in_paint | command.dipped)
    ids = torch.where(dip, ADVANTAGE_GROUPS.index("dip"), ids)
    return torch.nn.functional.one_hot(ids, len(ADVANTAGE_GROUPS)).float()


def brush_vel(env: ManagerBasedRLEnv, command_name: str = "maneuver") -> torch.Tensor:
    """Linear [m/s] then angular [rad/s] velocity of the brush, shape (N, 6)."""
    command = _command(env, command_name)
    brush = command.brush.data
    return torch.cat((brush.root_link_lin_vel_w.torch, brush.root_link_ang_vel_w.torch), dim=-1)


def finger_forces(env: ManagerBasedRLEnv, command_name: str = "maneuver") -> torch.Tensor:
    """Normal contact force of the brush on each jaw, shape (N, 2) [N]."""
    return _command(env, command_name).finger_forces()


def body_mass(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
    """Mass of a single-body rigid object, shape (N, 1) [kg]."""
    asset: RigidObject = env.scene[asset_cfg.name]
    return asset.data.body_mass.torch.view(env.num_envs, -1)[:, :1]


class body_friction(ManagerTermBase):
    """Friction coefficient of the first collision shape of a rigid object, shape (N, 1), on the Newton backend."""

    def __init__(self, cfg: ObservationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        asset: RigidObject = env.scene[cfg.params.get("asset_cfg", SceneEntityCfg("object")).name]
        model = env.sim.physics_manager.get_model()
        # per-environment, per-shape friction coefficients of the asset
        self._friction = asset._root_view.get_attribute("shape_material_mu", model)[:, 0]

    def __call__(self, env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("object")) -> torch.Tensor:
        return wp.to_torch(self._friction)[:, :1].clone()
