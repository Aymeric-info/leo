"""Checks, without the simulator, the draw of the reference strokes, their tip path and the scripted painter."""

import math

import torch

from isaacbrush.banks import strokes
from isaacbrush.banks.painter import Painter
from isaacbrush.mdp.paint_cfg import MAX_STROKES, SHAPES
from isaacbrush.mdp.paint_model import PaintModel
from isaacbrush.tasks.so101 import maneuver_env_cfg as maneuver
from isaacbrush.tasks.so101 import paint_env_cfg as paint

CFG = paint.STROKES
EXTENT = paint.MODEL.canvas.extent
HALF = EXTENT / 2 - CFG.margin
DT = paint.MODEL.step_dt
STEPS = int(paint.EPISODE_LENGTH / DT)


def test_measures_of_known_polylines():
    along = torch.linspace(0.0, 1.0, 200)
    segment = torch.stack((0.03 * along, 0.01 * along), dim=-1)
    length, radius = strokes.polyline_measures(segment)
    assert abs(length.item() - math.hypot(0.03, 0.01)) < 1e-6
    assert radius.item() > 1.0
    angle = along * math.pi
    circle = 0.02 * torch.stack((angle.cos(), angle.sin()), dim=-1)
    length, radius = strokes.polyline_measures(circle)
    assert abs(length.item() - 0.02 * math.pi) < 1e-4
    assert abs(radius.item() - 0.02) < 1e-4


def test_centerlines_within_bounds():
    torch.manual_seed(0)
    for index in range(len(SHAPES)):
        shape = torch.full((512,), index)
        points, kept = strokes.sample_centerlines(shape, CFG, HALF)
        assert kept.float().mean() > 0.9, SHAPES[index]
        length, radius = strokes.polyline_measures(points[kept])
        assert points.abs().max() <= HALF + 1e-6
        assert (radius >= CFG.min_curvature_radius - 1e-6).all()
        if SHAPES[index] != "circle":
            assert (length >= CFG.length[0] - 1e-6).all() and (length <= CFG.length[1] + 1e-6).all()


def test_circles_close_on_themselves():
    torch.manual_seed(4)
    shape = torch.full((512,), SHAPES.index("circle"))
    points, kept = strokes.sample_centerlines(shape, CFG, HALF)
    assert kept.all()
    assert torch.allclose(points[:, 0], points[:, -1], atol=1e-6)
    length, radius = strokes.polyline_measures(points)
    # a polyline of samples - 1 chords around a circle of the drawn radius
    chord = math.sin(math.pi / (CFG.samples - 1)) / (math.pi / (CFG.samples - 1))
    assert (length >= 2 * math.pi * CFG.circle_radius[0] * chord - 1e-6).all()
    assert (length <= 2 * math.pi * CFG.circle_radius[1] + 1e-6).all()


def test_painting_draw():
    torch.manual_seed(1)
    paintings = strokes.sample_paintings(4096, CFG, EXTENT)
    shares = torch.bincount(paintings["count"] - 1, minlength=MAX_STROKES).float() / 4096
    assert torch.allclose(shares, torch.tensor(CFG.strokes), atol=0.03)
    assert (torch.bincount(paintings["shape"], minlength=len(SHAPES)) > 600).all()
    depth = paintings["depth"]
    assert depth.min() >= CFG.depth[0] - 1e-9 and depth.max() <= CFG.depth[1] + 1e-9
    assert paintings["speed"].min() >= CFG.speed[0] and paintings["speed"].max() <= CFG.speed[1]


def test_straight_preset_draws_single_straight_strokes():
    torch.manual_seed(3)
    cfg = paint.STRAIGHT_STROKES
    paintings = strokes.sample_paintings(512, cfg, EXTENT)
    assert (paintings["count"] == 1).all()
    assert (paintings["shape"] == SHAPES.index("segment")).all()
    first = paintings["depth"][:, 0]
    assert torch.allclose(first, first[:, :1].expand_as(first))
    _, radius = strokes.polyline_measures(paintings["points"][:, 0])
    assert (radius > 1.0).all()


def test_tip_path_paints_then_rests():
    torch.manual_seed(2)
    num = 256
    paintings = strokes.sample_paintings(num, CFG, EXTENT)
    start = torch.tensor([0.0, 0.0, 0.03]).expand(num, 3)
    path, length = strokes.tip_path(start, paintings, CFG, DT, STEPS, (STEPS - 10) * DT)
    assert path.shape == (num, STEPS + 1, 3)
    assert torch.allclose(path[:, 0], start)
    assert (length <= STEPS).all()
    rows = torch.arange(num)
    # at rest above the end of the last painted stroke once the path is over
    last = paintings["points"][rows, paintings["count"] - 1, -1]
    assert torch.allclose(path[:, -1, :2], last, atol=1e-6)
    assert torch.allclose(path[:, -1, 2], torch.full((num,), CFG.rest_height))
    # pressed under the sheet, never deeper than the deepest stroke, never out of the window
    assert (path[..., 2].amin(dim=1) < -CFG.depth[0] + 1e-6).all()
    assert (path[..., 2].amin(dim=1) >= -paintings["depth"].flatten(1).amax(dim=1) - 1e-6).all()
    assert path[..., :2].abs().max() <= HALF + 1e-6
    # the tip never moves faster than the fastest of the strokes and of the travels
    speed = torch.linalg.norm(path[:, 1:] - path[:, :-1], dim=-1) / DT
    plunge = max(CFG.lift[1] + CFG.depth[1], 0.0) / CFG.plunge_time
    assert speed.max() <= max(CFG.speed[1], CFG.air_speed, plunge) * 1.05


def test_tip_path_of_three_circles_fits_in_the_episode():
    torch.manual_seed(5)
    num = 512
    cfg = paint.StrokeCfg(strokes=(0.0, 0.0, 1.0), shapes=("circle",), circle_radius=(CFG.circle_radius[1],) * 2)
    paintings = strokes.sample_paintings(num, cfg, EXTENT)
    start = torch.tensor([0.0, 0.0, 0.03]).expand(num, 3)
    _, length = strokes.tip_path(start, paintings, cfg, DT, STEPS, (STEPS - 10) * DT)
    assert (length < STEPS).all()


def test_painter_moves_the_tip_toward_its_aim():
    geometry = maneuver.GEOMETRY
    limits = torch.tensor(
        [[-1.91986, 1.91986], [-1.74533, 1.74533], [-1.69, 1.69], [-1.65806, 1.65806], [-2.74385, 2.84121]]
    )
    model = PaintModel(paint.MODEL, limits)
    painter = Painter(geometry, maneuver.ARM_ACTION_SCALE)
    rigid = torch.zeros(4, 29)
    rigid[:, :5] = torch.tensor(maneuver.BANK_SETTINGS.ready_pose)
    top, tip = model.grasp_points(rigid).unbind(dim=1)
    axis = torch.nn.functional.normalize(top - tip, dim=-1)
    moves = torch.tensor([[0.01, 0.0, 0.0], [0.0, 0.01, 0.0], [0.0, 0.0, -0.01], [0.005, -0.005, 0.005]])
    aim = tip + moves
    surface = tip[:, 2] - 0.1
    joints = rigid[:, :5].clone()
    target = joints.clone()
    tip_now, axis_now = tip, axis
    for step in range(12):
        action = painter.act(joints, tip_now, axis_now, aim, aim, aim, axis, surface)
        assert action.abs().max() <= 1.0 + 1e-6 and (action[:, 5] == -1.0).all()
        # the arm reaches its target one step late
        joints, target = target, target + action[:, :5] * maneuver.ARM_ACTION_SCALE
        moved = torch.zeros(4, 29)
        moved[:, :5] = joints
        top, tip_now = model.grasp_points(moved).unbind(dim=1)
        axis_now = torch.nn.functional.normalize(top - tip_now, dim=-1)
    assert (torch.linalg.norm(aim - tip_now, dim=-1) < 0.15 * torch.linalg.norm(moves, dim=-1)).all()
