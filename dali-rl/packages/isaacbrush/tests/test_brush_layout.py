"""Checks, without the simulator, that the random table layout and the brush drop of the brush tasks stay consistent."""

from types import SimpleNamespace

import torch

from isaaclab.utils.math import quat_apply

from isaacbrush.mdp import events
from isaacbrush.tasks.so101 import maneuver_env_cfg as maneuver
from leo.brush import scene

NUM_ENVS = 4096
TABLE_X = (scene.TABLE_CENTER_X - scene.TABLE_SIZE[0] / 2, scene.TABLE_CENTER_X + scene.TABLE_SIZE[0] / 2)
TABLE_Y = (-scene.TABLE_SIZE[1] / 2, scene.TABLE_SIZE[1] / 2)
REACH = 0.45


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
    scene_cfg = scene.BrushSceneCfg(num_envs=NUM_ENVS, env_spacing=3)
    fake_scene = FakeScene(
        {name: FakeAsset(getattr(scene_cfg, name).init_state.pos) for name in ("sheet", "palette", "jar", "object")}
    )
    return SimpleNamespace(device="cpu", scene=fake_scene), fake_scene


def layout():
    env, assets = make_env()
    events.reset_table_layout(env, torch.arange(NUM_ENVS), **maneuver.BANK_LAYOUT)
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
    sheet = boxes(assets["sheet"].pose, (scene.SHEET_SIZE[0] / 2, scene.SHEET_SIZE[1] / 2))
    palette = boxes(assets["palette"].pose, (scene.PALETTE_SIZE[0] / 2, scene.PALETTE_SIZE[1] / 2))
    jar = boxes(assets["jar"].pose, (scene.JAR_RADIUS, scene.JAR_RADIUS))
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
    assert torch.allclose(assets["palette"].pose[:, 2], torch.tensor(scene.TABLE_TOP_Z))
    assert torch.allclose(assets["jar"].pose[:, 2], torch.tensor(scene.TABLE_TOP_Z))
    assert torch.allclose(assets["sheet"].pose[:, 2] - scene.SHEET_SIZE[2] / 2, torch.tensor(scene.TABLE_TOP_Z))
    pose = assets["object"].pose
    axis = quat_apply(pose[:, 3:], torch.tensor([0.0, 0.0, 1.0]).expand(NUM_ENVS, 3))
    pivot_offset = maneuver.BANK_LAYOUT["brush_pivot"]
    pivot = pose[:, :3] - pivot_offset * axis
    # tuft cap center above the jar center, at the upright height, above the jar floor
    assert torch.allclose(pivot[:, :2], assets["jar"].pose[:, :2], atol=1e-5)
    assert torch.allclose(pivot[:, 2], torch.tensor(scene.BRUSH_IN_JAR_Z - pivot_offset), atol=1e-5)
    assert pivot_offset == scene.BRUSH_HALF_LENGTH - scene.TUFT_SIZE[0]
    assert pivot[:, 2].min() - scene.TUFT_SIZE[0] > scene.TABLE_TOP_Z + scene.JAR_WALL[2]
    # tilt within its range, headings spread, handle clear of the walls up to the rim
    tilt = axis[:, 2].clamp(max=1.0).acos()
    assert tilt.min() >= maneuver.BRUSH_IN_JAR_TILT_RANGE[0] - 1e-4
    assert tilt.max() <= maneuver.BRUSH_IN_JAR_TILT_RANGE[1] + 1e-4
    assert axis[:, 0].min() < -0.9 * tilt.max().sin() and axis[:, 0].max() > 0.9 * tilt.max().sin()
    rim_height = scene.TABLE_TOP_Z + scene.JAR_WALL[1] - pivot[:, 2]
    assert (rim_height * tilt.tan() + scene.BRUSH_RADIUS / tilt.cos() < scene.JAR_INNER_RADIUS).all()


def test_props_within_reach_of_the_arm():
    _, assets = layout()
    sheet = assets["sheet"].pose[:, :2]
    corners = torch.tensor([(sx, sy) for sx in (-1, 1) for sy in (-1, 1)]) * torch.tensor(scene.SHEET_SIZE[:2]) / 2
    farthest = torch.linalg.norm(sheet[:, None, :] + corners[None], dim=-1).amax()
    assert farthest < REACH
    # the jar is grasped near its center, the palette near its paint dabs
    assert torch.linalg.norm(assets["jar"].pose[:, :2], dim=-1).max() < REACH
    assert torch.linalg.norm(assets["palette"].pose[:, :2], dim=-1).max() < REACH
    # the sheet leaves room for the arm base
    assert (sheet[:, 0] - scene.SHEET_SIZE[0] / 2).min() > 0.1
