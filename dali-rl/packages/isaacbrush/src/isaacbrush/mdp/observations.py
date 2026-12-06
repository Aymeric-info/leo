"""Observation terms of the brush tasks, in the base frame: those of the maneuver command, and those common to every
brush task (sensed joints, the privileged vector and the proprioceptive frame of RMA).

A term with ``sensed=True`` returns what the policy reads on the real arm, through the domain randomizer: joints as
their sensors read them, forward-kinematics quantities from those joints, camera points with their bias, noise and
latency. With ``sensed=False`` (the critic) it returns the simulation's values.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp

from isaaclab.managers import ManagerTermBase, ObservationTermCfg, SceneEntityCfg

from .. import kinematics
from ..dr.randomizer import randomizer
from .maneuver_cfg import ADVANTAGE_GROUPS, MANEUVERS

if TYPE_CHECKING:
    from isaaclab.assets import RigidObject
    from isaaclab.envs import ManagerBasedRLEnv

    from .actions import IncrementalJointPositionAction
    from .maneuver import ManeuverCommand


def _command(env: ManagerBasedRLEnv, command_name: str) -> ManeuverCommand:
    return env.command_manager.get_term(command_name)


def _grasp_geometry(env: ManagerBasedRLEnv, command: ManeuverCommand) -> tuple[torch.Tensor, torch.Tensor]:
    """Grasp point and grasp axis in the gripper body frame, each of shape (3,)."""
    geometry = command.cfg.geometry
    return (
        torch.tensor(geometry.grasp_point, device=env.device),
        torch.tensor(geometry.grasp_axis, device=env.device),
    )


def _hand_error(env: ManagerBasedRLEnv, command: ManeuverCommand) -> tuple[torch.Tensor, torch.Tensor]:
    """Error of the pads center and of the grasp axis that the forward kinematics of the sensed arm joints makes, each
    of shape (N, 3)."""
    point, axis = _grasp_geometry(env, command)
    true = command.robot.data.joint_pos.torch[:, command.arm_ids]
    sensed = randomizer(env).joint_pos(command.arm_ids)
    pads_sensed, axis_sensed, _ = kinematics.forward_kinematics(sensed, point, axis)
    pads_true, axis_true, _ = kinematics.forward_kinematics(true, point, axis)
    return pads_sensed - pads_true, axis_sensed - axis_true


def _sensed_grasp_points(env: ManagerBasedRLEnv, command: ManeuverCommand) -> torch.Tensor:
    """Standard grasp points of the hand from the sensed arm joints, top then tip, shape (N, 2, 3)."""
    geometry = command.cfg.geometry
    pads, axis = _hand_error(env, command)
    top = pads + geometry.grasp_from_top * axis
    tip = pads - (geometry.brush_length - geometry.grasp_from_top) * axis
    return command.grasp_points_b() + torch.stack((top, tip), dim=1)


def target_offset(env: ManagerBasedRLEnv, command_name: str = "maneuver", sensed: bool = True) -> torch.Tensor:
    """Target minus current position of the brush top, then of its tip, shape (N, 6) [m]: the brush as the cameras
    see it, the hand from its sensed joints."""
    command = _command(env, command_name)
    if not sensed:
        return command.target_offset_b().flatten(1)
    brush = randomizer(env).perceive("brush", command.brush_points_b())
    return command.target_offset_b(brush, _sensed_grasp_points(env, command)).flatten(1)


def brush_hold(env: ManagerBasedRLEnv, command_name: str = "maneuver") -> torch.Tensor:
    """Whether the tracked brush is in the hand, shape (N, 1): both jaws press on the brush, or the brush is that of an
    empty hand carried in its place."""
    command = _command(env, command_name)
    return (command.brush_held() | command.free_hand).float().unsqueeze(-1)


def arm_pos(env: ManagerBasedRLEnv, command_name: str = "maneuver", sensed: bool = True) -> torch.Tensor:
    """Center between the jaw pads, shape (N, 3) [m], from the sensed arm joints."""
    command = _command(env, command_name)
    pads = command.to_base(command.pads_pos_w())
    return pads + _hand_error(env, command)[0] if sensed else pads


def arm_vel(env: ManagerBasedRLEnv, command_name: str = "maneuver", sensed: bool = True) -> torch.Tensor:
    """Linear velocity of the center between the jaw pads, shape (N, 3) [m/s], with the error the sensed arm joint
    velocities make through the kinematics."""
    command = _command(env, command_name)
    velocity = command.pads_lin_vel_w()
    if not sensed:
        return velocity
    data = command.robot.data
    noise = randomizer(env).joint_vel(command.arm_ids) - data.joint_vel.torch[:, command.arm_ids]
    linear = kinematics.jacobian(data.joint_pos.torch[:, command.arm_ids], *_grasp_geometry(env, command))[:, :3]
    return velocity + (linear @ noise[:, :, None])[:, :, 0]


def jar_pos(env: ManagerBasedRLEnv, command_name: str = "maneuver", sensed: bool = True) -> torch.Tensor:
    """Center of the jar opening, then of its inner floor, shape (N, 6) [m], as the cameras see them."""
    command = _command(env, command_name)
    points = command.to_base(command.jar_points_w())
    return (randomizer(env).perceive("jar", points) if sensed else points).flatten(1)


def joint_pos(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), sensed: bool = True
) -> torch.Tensor:
    """Position of some joints of the robot, shape (N, joints) [rad], as their sensors read it."""
    if sensed:
        return randomizer(env).joint_pos(asset_cfg.joint_ids)
    return env.scene[asset_cfg.name].data.joint_pos.torch[:, asset_cfg.joint_ids]


def domain_params(env: ManagerBasedRLEnv, columns: list[str] | None = None) -> torch.Tensor:
    """Privileged vector of the domain randomization, ENV then STATE, shape (N, P) (``isaacbrush.dr.layout``), or the
    named columns of it."""
    return randomizer(env).params(columns)


def proprio_frame(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"), action_name: str = "arm"
) -> torch.Tensor:
    """Proprioceptive frame of RMA's history, shape (N, 2 J + A + D): the sensed position, then velocity, of the J
    joints, the target minus the sensed position of the A joints of the incremental action, and the last action (D)."""
    dr = randomizer(env)
    arm: IncrementalJointPositionAction = env.action_manager.get_term(action_name)
    return torch.cat(
        (dr.joint_pos(asset_cfg.joint_ids), dr.joint_vel(asset_cfg.joint_ids), arm.target_gap(), env.action_manager.action),
        dim=-1,
    )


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
