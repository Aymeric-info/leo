"""Checks, without the simulator, the mission task: its steps, its starts and the carry targets of its steps."""

import pytest
import torch

from isaacbrush.mdp.maneuver import check_mission, grasp_reachable, sample_carry_targets
from isaacbrush.mdp.maneuver_cfg import CARRY_TARGETS, MANEUVERS, MissionStepCfg
from isaacbrush.tasks.so101 import maneuver_env_cfg as maneuver
from leo.brush import scene

NUM = 2048
GEOMETRY = maneuver.GEOMETRY
LIMITS = torch.tensor(
    [[-1.91986, 1.91986], [-1.74533, 1.74533], [-1.69, 1.69], [-1.65806, 1.65806], [-2.74385, 2.84121]]
)


def test_mission_task_starts_from_the_grasp_banks_and_plays_every_step():
    cfg = maneuver.BrushMissionEnvCfg()
    command = cfg.commands.maneuver
    assert [step.name for step in command.mission] == ["grasp", "to_paint", "dip", "to_sheet", "to_jar", "stow"]
    assert command.mission[0].maneuver == "grasp" and command.mission[-1].maneuver == "stow"
    assert cfg.maneuvers == {"grasp": maneuver.MANEUVER_BANKS["grasp"]}
    assert cfg.events.reset_from_banks.params["maneuvers"] == cfg.maneuvers
    assert command.maneuvers == list(MANEUVERS)
    check_mission(command.mission, command.maneuvers)
    assert cfg.episode_length_s == len(command.mission) * maneuver.EPISODE_LENGTH
    assert cfg.events.reset_from_banks.params["curriculum"] is None
    assert cfg.events.reset_from_banks.params["drats"] is None
    # the dip is the carry episode of the paint bank: in the paint, then above it
    assert command.mission[2].targets == ["paint", "above_paint"]


def test_the_other_tasks_have_no_mission():
    for cfg in (maneuver.BrushEnvCfg, maneuver.BrushGraspEnvCfg, maneuver.BrushCarryEnvCfg, maneuver.BrushStowEnvCfg):
        assert cfg().commands.maneuver.mission is None


@pytest.mark.parametrize(
    "step",
    [
        MissionStepCfg(name="stow", maneuver="stow"),
        MissionStepCfg(name="carry", maneuver="carry"),
        MissionStepCfg(name="carry", maneuver="carry", targets=["table"]),
        MissionStepCfg(name="grasp", maneuver="grasp", targets=["sheet"]),
    ],
)
def test_a_step_the_task_cannot_play_is_rejected(step):
    with pytest.raises(ValueError):
        check_mission([step], ["grasp", "carry"])


def test_carry_targets_keep_the_region_and_the_height_asked():
    torch.manual_seed(0)
    cfg = maneuver.BrushMissionEnvCfg().commands.maneuver
    # the first carry targets are the regions of the carry draw, in its order
    assert CARRY_TARGETS[:3] == ("sheet", "palette", "jar")
    root_pos = torch.tensor([0.0, 0.0, scene.TABLE_TOP_Z + scene.ARM_MOUNT_Z]).expand(NUM, 3)
    centers = {
        "sheet": torch.tensor([0.28, 0.0]).expand(NUM, 2),
        "palette": torch.tensor([0.2, 0.22]).expand(NUM, 2),
        "jar": torch.tensor([0.28, 0.2]).expand(NUM, 2),
    }
    table_top = torch.full((NUM,), GEOMETRY.table_top)
    region = torch.arange(NUM) % 3
    sheet_height = torch.tensor(maneuver.SHEET_POINT_HEIGHT)
    tip_height = torch.where((region == 0)[:, None], sheet_height, torch.tensor(cfg.carry_tip_height))
    tip, axis = sample_carry_targets(
        root_pos, *centers.values(), cfg, table_top, LIMITS, region=region, tip_height=tip_height
    )
    height = tip[:, 2] - GEOMETRY.table_top
    margin = cfg.carry_margin
    # half extent of each footprint, a square for the jar
    half = {
        "sheet": torch.tensor(cfg.sheet_size) / 2 - margin,
        "palette": torch.tensor(cfg.palette_size) / 2 - margin,
        "jar": torch.full((2,), cfg.jar_radius - margin),
    }
    for index, name in enumerate(("sheet", "palette", "jar")):
        rows = region == index
        assert ((tip[rows, :2] - centers[name][rows]).abs() <= half[name] + 1e-6).all()
    jar = region == 2
    # a little above the sheet, above the jar rim
    sheet = region == 0
    assert height[sheet].min() >= sheet_height[0] - 1e-6 and height[sheet].max() <= sheet_height[1] + 1e-6
    assert height[jar].min() >= GEOMETRY.jar_height + cfg.carry_jar_clearance - 1e-6
    for index in range(3):
        rows = region == index
        assert grasp_reachable(tip[rows, None], axis[rows, None], root_pos[rows], cfg, LIMITS).float().mean() > 0.95


def test_over_the_jar_the_tip_stays_above_the_rim_whatever_the_height_asked():
    cfg = maneuver.BrushMissionEnvCfg().commands.maneuver
    root_pos = torch.tensor([0.0, 0.0, scene.TABLE_TOP_Z + scene.ARM_MOUNT_Z]).expand(64, 3)
    xy = torch.tensor([0.28, 0.2]).expand(64, 2)
    low = torch.tensor([0.03, 0.06]).expand(64, 2)
    tip, _ = sample_carry_targets(
        root_pos, xy, xy, xy, cfg, torch.full((64,), GEOMETRY.table_top), LIMITS, torch.full((64,), 2), low
    )
    height = tip[:, 2] - GEOMETRY.table_top
    assert torch.allclose(height, torch.full((64,), GEOMETRY.jar_height + cfg.carry_jar_clearance))
