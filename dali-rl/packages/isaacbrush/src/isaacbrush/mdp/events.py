"""Event terms of the brush tasks: random table layout with the brush dropped into its jar, added brush inertia,
friction of one collision shape, and the reading of shape frictions."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_mul, sample_uniform

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def _uniform(bounds: tuple[float, float], num: int, device: str) -> torch.Tensor:
    return sample_uniform(bounds[0], bounds[1], (num,), device=device)


def _place(
    env: ManagerBasedEnv,
    name: str,
    env_ids: torch.Tensor,
    xy: torch.Tensor | None = None,
    pose: torch.Tensor | None = None,
):
    """Write an asset's planar position over its default pose, or a full env-frame pose, with zero velocity."""
    asset = env.scene[name]
    if pose is None:
        pose = asset.data.default_root_pose.torch[env_ids].clone()
        pose[:, :2] = xy
    pose[:, :3] += env.scene.env_origins[env_ids]
    asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
    velocity = torch.zeros(len(env_ids), 6, device=env.device)
    asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)


def add_inertia(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    diagonal: tuple[float, float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
):
    """Add to the diagonal of the inertia tensor of a rigid object, in its body frame [kg m^2]."""
    asset = env.scene[asset_cfg.name]
    env_ids = slice(None) if env_ids is None else env_ids
    inertias = asset.data.body_inertia.torch[env_ids].clone()
    inertias[..., [0, 4, 8]] += torch.tensor(diagonal, device=env.device)
    asset.set_inertias_index(inertias=inertias, body_ids=slice(None), env_ids=env_ids)


def shape_friction(env: ManagerBasedEnv, asset) -> tuple[torch.Tensor, list[int]]:
    """Friction coefficient of every shape of an asset, shape (N, shapes), a writable view, and the indices of its
    collision shapes in shape order; visual-only shapes, loaded when a visualizer runs, are left out (Newton
    backend)."""
    import warp as wp
    from newton import ShapeFlags

    model = env.sim.physics_manager.get_model()
    view = asset._root_view
    friction = wp.to_torch(view.get_attribute("shape_material_mu", model)).view(env.num_envs, -1)
    flags = wp.to_torch(view.get_attribute("shape_flags", model)).reshape(env.num_envs, -1)[0]
    collision = [index for index, flag in enumerate(flags.tolist()) if flag & int(ShapeFlags.COLLIDE_SHAPES)]
    return friction, collision


def body_shape_friction(
    env: ManagerBasedEnv, asset, bodies: list[str] | None = None
) -> tuple[torch.Tensor, list[int]]:
    """Friction coefficient of the collision shapes of an asset, or of those of some of its bodies, shape
    (N, shapes), and their indices among the asset's shapes (Newton backend)."""
    friction, collision = shape_friction(env, asset)
    if bodies is not None:
        view = asset._root_view
        owned = {shape for name, link in zip(view.link_names, view.link_shapes) if name in bodies for shape in link}
        collision = [shape for shape in collision if shape in owned]
    return friction[:, collision].clone(), collision


def randomize_shape_friction(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    shape: int,
    friction_range: tuple[float, float],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
):
    """Draw the friction coefficient of one collision shape of an asset, given by its rank among the collision
    shapes, uniform in a range (Newton backend)."""
    from newton import ModelFlags

    friction, collision = shape_friction(env, env.scene[asset_cfg.name])
    rows = slice(None) if env_ids is None else env_ids
    count = env.num_envs if env_ids is None else len(env_ids)
    friction[rows, collision[shape]] = _uniform(friction_range, count, env.device)
    env.sim.physics_manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)


def reset_table_layout(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    sheet_size: tuple[float, float],
    sheet_x_range: tuple[float, float],
    sheet_shift_range: tuple[float, float],
    palette_size: tuple[float, float],
    jar_radius: float,
    prop_gap_range: tuple[float, float],
    prop_x_range: tuple[float, float],
    brush_tilt_range: tuple[float, float],
    brush_pivot: float,
    sheet_cfg: SceneEntityCfg = SceneEntityCfg("sheet"),
    palette_cfg: SceneEntityCfg = SceneEntityCfg("palette"),
    jar_cfg: SceneEntityCfg = SceneEntityCfg("jar"),
    brush_cfg: SceneEntityCfg = SceneEntityCfg("object"),
):
    """Draw the sheet, palette and jar placement and drop the brush, slightly tilted, into the jar.

    The palette goes left or right of the sheet, the sheet is shifted away from that side, and the palette and
    the jar share the strip between the sheet and that table edge, in random order along x. Heights and
    orientations are the assets' default ones; the brush default pose is upright at its in-jar height, and the
    brush is tilted from it about its bottom cap center toward a random heading.

    Args:
        env: The environment.
        env_ids: Environments to reset.
        sheet_size: Sheet extent along x, y [m].
        sheet_x_range: Range of the sheet center x in the environment frame [m].
        sheet_shift_range: Range of the sheet center offset away from the palette side [m].
        palette_size: Palette extent along x, y [m].
        jar_radius: Radius of the circle enclosing the jar [m].
        prop_gap_range: Range of the gap between the sheet and the prop strip, and minimum gap between the
            palette and the jar [m].
        prop_x_range: Extent along x of the prop strip in the environment frame [m].
        brush_tilt_range: Range of the brush tilt from vertical [rad].
        brush_pivot: Distance from the brush center to its bottom cap center [m].
        sheet_cfg: Sheet asset.
        palette_cfg: Palette asset.
        jar_cfg: Jar asset.
        brush_cfg: Brush asset.
    """
    env_ids = env.scene._ALL_INDICES[env_ids]
    num, device = len(env_ids), env.device

    # palette side: +1 toward +y, -1 toward -y
    side = torch.where(torch.rand(num, device=device) < 0.5, -1.0, 1.0)
    shift = _uniform(sheet_shift_range, num, device)
    sheet_xy = torch.stack((_uniform(sheet_x_range, num, device), -side * shift), dim=-1)

    # distance from the table centerline to the inner edge of the prop strip
    strip_edge = sheet_size[1] / 2 - shift + _uniform(prop_gap_range, num, device)
    jar_length = 2 * jar_radius
    palette_first = torch.rand(num, device=device) < 0.5
    first_length = torch.where(palette_first, palette_size[0], jar_length)
    second_length = torch.where(palette_first, jar_length, palette_size[0])
    slack = (prop_x_range[1] - prop_x_range[0]) - palette_size[0] - jar_length - prop_gap_range[0]
    first_start = prop_x_range[0] + torch.rand(num, device=device) * slack / 2
    second_start = first_start + first_length + prop_gap_range[0] + torch.rand(num, device=device) * slack / 2
    first_x = first_start + first_length / 2
    second_x = second_start + second_length / 2

    palette_xy = torch.stack(
        (torch.where(palette_first, first_x, second_x), side * (strip_edge + palette_size[1] / 2)), dim=-1
    )
    jar_xy = torch.stack((torch.where(palette_first, second_x, first_x), side * (strip_edge + jar_radius)), dim=-1)

    _place(env, sheet_cfg.name, env_ids, sheet_xy)
    _place(env, palette_cfg.name, env_ids, palette_xy)
    _place(env, jar_cfg.name, env_ids, jar_xy)

    # brush tilted about its bottom cap center, above the jar center
    brush = env.scene[brush_cfg.name]
    pose = brush.data.default_root_pose.torch[env_ids].clone()
    tilt = _uniform(brush_tilt_range, num, device)
    heading = _uniform((-math.pi, math.pi), num, device)
    half = (tilt / 2).sin()
    tilt_quat = torch.stack((-heading.sin() * half, heading.cos() * half, torch.zeros_like(half), (tilt / 2).cos()), -1)
    lean = torch.stack((heading.cos() * tilt.sin(), heading.sin() * tilt.sin(), tilt.cos()), dim=-1)
    pose[:, :2] = jar_xy
    pose[:, :3] += brush_pivot * (lean - torch.tensor((0.0, 0.0, 1.0), device=device))
    pose[:, 3:] = quat_mul(tilt_quat, pose[:, 3:])
    _place(env, brush_cfg.name, env_ids, pose=pose)

