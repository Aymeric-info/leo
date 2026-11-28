"""Checks, without the simulator, the sheet canvas of the paint mission against the inputs policy B was trained on."""

import torch

from isaacbrush.mdp import paint_model
from isaacbrush.mdp.paint_model import TIP, TOP, PaintModel
from isaacbrush.tasks.so101 import paint_env_cfg as paint
from isaacbrush.tasks.so101 import paint_mission_env_cfg as mission
from leo.brush import canvas as canvas_lib

LIMITS = torch.tensor([[-2.0, 2.0]] * 5)


def observe(cfg) -> dict[str, torch.Tensor]:
    """Observation groups of a blank canvas of the model settings ``cfg``, tip above the window center."""
    size = cfg.canvas.size
    rigid = torch.zeros(1, paint_model.RIGID_DIM)
    rigid[:, TIP] = torch.tensor([0.0, 0.0, 0.03])
    rigid[:, TOP] = rigid[:, TIP] + torch.tensor([0.0, 0.0, cfg.geometry.brush_length])
    blank = torch.zeros(1, size, size)
    state = PaintModel(cfg, LIMITS).begin(
        rigid,
        torch.zeros(1, paint_model.CONTEXT_DIM),
        torch.zeros(1, 3),
        blank,
        blank.clone(),
        torch.ones(1),
        torch.zeros(1),
        torch.tensor([[canvas_lib.RADIUS_MAX, canvas_lib.LOAD_AREA]]),
    )
    return PaintModel(cfg, LIMITS).observe(state)


def test_sheet_canvas_covers_the_sheet():
    extent = mission.SHEET_MODEL.canvas.extent
    sheet = mission.PaintMissionEnvCfg().commands.paint.sheet_size
    assert extent >= sheet[0] and extent >= 0.95 * sheet[1]
    assert mission.SHEET_PIXELS % mission.PERIPHERY_BLOCKS == 0
    assert all(mission.SHEET_PIXELS % scale == 0 for scale in mission.SHEET_MODEL.error_scales)


def test_policy_b_reads_the_same_shapes_on_the_sheet():
    window, sheet = observe(paint.MODEL), observe(mission.SHEET_MODEL)
    assert {name: value.shape for name, value in window.items()} == {name: value.shape for name, value in sheet.items()}


def test_mission_task_holds_both_commands():
    cfg = mission.PaintMissionEnvCfg()
    assert set(cfg.commands.maneuver.maneuvers) == {"grasp", "carry", "stow"}
    assert cfg.commands.paint.model.canvas.size == mission.SHEET_PIXELS
    assert cfg.events.reset_from_banks.params["maneuvers"] == {"grasp": ["jar_hand_near_grasp", "jar_hand_anywhere"]}
