"""Reset terms of the brush task: random table layout, brush dropped into its jar or lying on the table."""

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


def lay_brush_down(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor,
    probability: float,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
):
    """Take a share of the brushes out of their jar and lay them flat on the table with a random heading.

    Args:
        env: The environment.
        env_ids: Environments being reset.
        probability: Per-environment probability of the lying start.
        x_range: Range of the brush center x in the environment frame [m].
        y_range: Range of the brush center y in the environment frame [m].
        height: Brush center height in the environment frame [m].
        asset_cfg: Brush asset.
    """
    env_ids = env.scene._ALL_INDICES[env_ids]
    picked = env_ids[torch.rand(len(env_ids), device=env.device) < probability]
    num, device = len(picked), env.device
    if num == 0:
        return

    position = torch.stack(
        (_uniform(x_range, num, device), _uniform(y_range, num, device), torch.full((num,), height, device=device)),
        dim=-1,
    )
    # quarter turn about x lays the capsule axis flat, then a heading about z
    heading = _uniform((-math.pi, math.pi), num, device) / 2
    yaw = torch.stack((torch.zeros_like(heading), torch.zeros_like(heading), heading.sin(), heading.cos()), dim=-1)
    flat = torch.tensor((math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4)), device=device).expand(num, 4)
    _place(env, asset_cfg.name, picked, pose=torch.cat((position, quat_mul(yaw, flat)), dim=-1))
