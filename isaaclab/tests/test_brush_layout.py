"""Checks, without the simulator, that the brush task's random table layout and brush starts stay consistent."""

from types import SimpleNamespace

import torch

from isaaclab.utils.math import quat_apply

from leo.tasks.brush.config.franka import env_cfg as brush
from leo.tasks.brush.mdp import events

NUM_ENVS = 4096
TABLE_X = (-0.95, -0.15)
TABLE_Y = (-0.75, 0.75)


class FakeAsset:
    """Asset stand-in that records the root poses written to it."""

    def __init__(self, pos):
        self.pose = torch.zeros(NUM_ENVS, 7)
        self.pose[:, :3] = torch.tensor(pos)
        self.pose[:, 6] = 1.0
        self.data = SimpleNamespace(default_root_pose=SimpleNamespace(torch=self.pose.clone()))

    def write_root_pose_to_sim_index(self, root_pose, env_ids):
        self.pose[env_ids] = root_pose

    def write_root_velocity_to_sim_index(self, root_velocity, env_ids):
        pass


class FakeScene(dict):
    """Scene stand-in exposing assets by name, environment origins and indices."""

    _ALL_INDICES = torch.arange(NUM_ENVS)
    env_origins = torch.zeros(NUM_ENVS, 3)


def make_env():
    scene_cfg = brush.BrushSceneCfg(num_envs=NUM_ENVS, env_spacing=3)
    scene = FakeScene(
        {name: FakeAsset(getattr(scene_cfg, name).init_state.pos) for name in ("sheet", "palette", "jar", "object")}
    )
    return SimpleNamespace(device="cpu", scene=scene), scene


def layout():
    env, assets = make_env()
    params = brush.BrushFrankaEnvCfg().events.conditional_reset.params["terms"]["reset_object"].params
    events.reset_table_layout(env, torch.arange(NUM_ENVS), **params)
    return env, assets


def boxes(center, half):
    """Axis-aligned rectangles as (xmin, xmax, ymin, ymax)."""
    return center[:, 0] - half[0], center[:, 0] + half[0], center[:, 1] - half[1], center[:, 1] + half[1]


def disjoint(a, b):
    return (a[1] <= b[0]) | (b[1] <= a[0]) | (a[3] <= b[2]) | (b[3] <= a[2])


def inside_table(r):
    return (r[0] >= TABLE_X[0]) & (r[1] <= TABLE_X[1]) & (r[2] >= TABLE_Y[0]) & (r[3] <= TABLE_Y[1])


def test_props_on_table_without_overlap():
    _, assets = layout()
    sheet = boxes(assets["sheet"].pose, (brush.SHEET_SIZE[0] / 2, brush.SHEET_SIZE[1] / 2))
    palette = boxes(assets["palette"].pose, (brush.PALETTE_SIZE[0] / 2, brush.PALETTE_SIZE[1] / 2))
    jar = boxes(assets["jar"].pose, (brush.JAR_RADIUS, brush.JAR_RADIUS))
    for rect in (sheet, palette, jar):
        assert inside_table(rect).all()
    assert disjoint(sheet, palette).all()
    assert disjoint(sheet, jar).all()
    assert disjoint(palette, jar).all()
    # palette drawn on both sides, jar on the palette side
    side = assets["palette"].pose[:, 1].sign()
    assert (side > 0).any() and (side < 0).any()
    assert (assets["jar"].pose[:, 1].sign() == side).all()


def test_props_rest_on_table_and_brush_tilts_in_jar():
    _, assets = layout()
    assert torch.allclose(assets["palette"].pose[:, 2], torch.tensor(brush.TABLE_TOP_Z))
    assert torch.allclose(assets["jar"].pose[:, 2], torch.tensor(brush.TABLE_TOP_Z))
    assert torch.allclose(assets["sheet"].pose[:, 2] - brush.SHEET_SIZE[2] / 2, torch.tensor(brush.TABLE_TOP_Z))
    pose = assets["object"].pose
    axis = quat_apply(pose[:, 3:], torch.tensor([0.0, 0.0, 1.0]).expand(NUM_ENVS, 3))
    pivot_offset = brush.BRUSH_HALF_LENGTH - brush.BRUSH_RADIUS
    pivot = pose[:, :3] - pivot_offset * axis
    # bottom cap center above the jar center, at the upright height, above the jar floor
    assert torch.allclose(pivot[:, :2], assets["jar"].pose[:, :2], atol=1e-5)
    assert torch.allclose(pivot[:, 2], torch.tensor(brush.BRUSH_IN_JAR_Z - pivot_offset), atol=1e-5)
    assert pivot[:, 2].min() - brush.BRUSH_RADIUS > brush.TABLE_TOP_Z + brush.JAR_WALL[2]
    # tilt within its range, headings spread, handle clear of the walls up to the rim
    tilt = axis[:, 2].clamp(max=1.0).acos()
    assert tilt.min() >= brush.BRUSH_IN_JAR_TILT_RANGE[0] - 1e-4
    assert tilt.max() <= brush.BRUSH_IN_JAR_TILT_RANGE[1] + 1e-4
    assert axis[:, 0].min() < -0.9 * tilt.max().sin() and axis[:, 0].max() > 0.9 * tilt.max().sin()
    rim_height = brush.TABLE_TOP_Z + brush.JAR_WALL[1] - pivot[:, 2]
    assert (rim_height * tilt.tan() + brush.BRUSH_RADIUS / tilt.cos() < brush.JAR_INNER_RADIUS).all()


def test_lying_brush_clear_of_props():
    _, assets = layout()
    lying_half = brush.BRUSH_HALF_LENGTH
    lying = (
        brush.LYING_X_RANGE[0] - lying_half,
        brush.LYING_X_RANGE[1] + lying_half,
        brush.LYING_Y_RANGE[0] - lying_half,
        brush.LYING_Y_RANGE[1] + lying_half,
    )
    lying = tuple(torch.full((NUM_ENVS,), v) for v in lying)
    palette = boxes(assets["palette"].pose, (brush.PALETTE_SIZE[0] / 2, brush.PALETTE_SIZE[1] / 2))
    jar = boxes(assets["jar"].pose, (brush.JAR_RADIUS, brush.JAR_RADIUS))
    assert inside_table(lying).all()
    assert disjoint(lying, palette).all()
    assert disjoint(lying, jar).all()
    assert brush.OUT_OF_BOUND_Z_MIN < brush.LYING_Z - brush.BRUSH_RADIUS + 0.02


def test_lay_brush_down_is_flat():
    env, assets = make_env()
    events.lay_brush_down(env, torch.arange(NUM_ENVS), 1.0, brush.LYING_X_RANGE, brush.LYING_Y_RANGE, brush.LYING_Z)
    pose = assets["object"].pose
    axis = quat_apply(pose[:, 3:], torch.tensor([0.0, 0.0, 1.0]).expand(NUM_ENVS, 3))
    assert axis[:, 2].abs().max() < 1e-5
    # headings spread over the full turn
    assert axis[:, 0].min() < -0.9 and axis[:, 0].max() > 0.9
    assert torch.allclose(pose[:, 2], torch.tensor(brush.LYING_Z))
