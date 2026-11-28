"""Checks, without the simulator, the paint mission: canvas error, rewards, lost brush, observations, gradients."""

import pytest
import torch

from isaacbrush.mdp import paint_model
from isaacbrush.mdp.paint_model import ARM_TARGET, TIP, TOP, PaintModel
from isaacbrush.tasks.so101 import maneuver_env_cfg as maneuver
from isaacbrush.tasks.so101 import paint_env_cfg as paint
from leo.brush import canvas as canvas_lib

CFG = paint.MODEL
LIMITS = torch.tensor(
    [[-1.91986, 1.91986], [-1.74533, 1.74533], [-1.69, 1.69], [-1.65806, 1.65806], [-2.74385, 2.84121]]
)
READY = torch.tensor(maneuver.BANK_SETTINGS.ready_pose)
SIZE = CFG.canvas.size


def model(dtype=torch.float32) -> PaintModel:
    return PaintModel(CFG, LIMITS.to(dtype))


def rigid_state(tip_w: torch.Tensor, dtype=torch.float32) -> torch.Tensor:
    """Arm in its parking pose, brush upright with its tip at window-frame positions of a window under the hand."""
    num = tip_w.shape[0]
    rigid = torch.zeros(num, paint_model.RIGID_DIM, dtype=dtype)
    rigid[:, :5] = READY.to(dtype)
    rigid[:, ARM_TARGET] = READY.to(dtype)
    rigid[:, TIP] = WINDOW.to(dtype) + tip_w.to(dtype)
    rigid[:, TOP] = rigid[:, TIP] + torch.tensor([0.0, 0.0, CFG.geometry.brush_length], dtype=dtype)
    return rigid


def start(target: torch.Tensor, tip_w: torch.Tensor, canvas: torch.Tensor | None = None, dtype=torch.float32):
    num = target.shape[0]
    return model(dtype).begin(
        rigid_state(tip_w, dtype),
        torch.zeros(num, paint_model.CONTEXT_DIM, dtype=dtype),
        WINDOW.to(dtype).expand(num, 3),
        target.to(dtype),
        torch.zeros_like(target, dtype=dtype) if canvas is None else canvas.to(dtype),
        torch.ones(num, dtype=dtype),
        torch.zeros(num, dtype=dtype),
        torch.tensor([[canvas_lib.RADIUS_MAX, canvas_lib.LOAD_AREA]], dtype=dtype).expand(num, 2),
    )


def paint_line(y_mm: float, depth_mm: float = 4.0, dtype=torch.float32):
    """Canvas of a line along x at ``y_mm``, painted by 5 steps of 8 mm, and the states it went through."""
    blank = torch.zeros(1, SIZE, SIZE, dtype=dtype)
    points = [torch.tensor([[x * 1e-3, y_mm * 1e-3, -depth_mm * 1e-3]]) for x in range(-20, 21, 8)]
    state = start(blank, points[0], dtype=dtype)
    states = [state]
    for point in points[1:]:
        state, _, _, _ = model(dtype).advance(state, hold_action(dtype), rigid_state(point, dtype))
        states.append(state)
    return state["canvas"], states


def hold_action(dtype=torch.float32) -> torch.Tensor:
    return torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, -1.0]], dtype=dtype)


# window center 2 cm under the standard-grasp tip of the parked arm
_parked = torch.zeros(1, paint_model.RIGID_DIM)
_parked[:, :5] = READY
WINDOW = model().grasp_points(_parked)[0, 1] - torch.tensor([0.0, 0.0, 0.02])


def test_error_is_one_on_a_blank_canvas_and_zero_on_a_copy():
    target, _ = paint_line(0.0)
    tip = torch.tensor([[0.0, 0.0, 0.03]])
    blank = start(target, tip)
    copy = start(target, tip, canvas=target)
    mission = model()
    assert mission.error(blank["error"], blank["outside"], blank["target_sum"]).item() == pytest.approx(1.0, abs=1e-5)
    assert mission.error(copy["error"], copy["outside"], copy["target_sum"]).item() == pytest.approx(0.0, abs=1e-5)
    assert mission.metrics(copy)["fidelity"].item() == pytest.approx(1.0, abs=1e-5)
    assert mission.metrics(copy)["overlap"].item() == pytest.approx(1.0)


def test_canvas_rewards_add_up_to_the_error_drop():
    target, _ = paint_line(0.0)
    mission = model()
    points = [torch.tensor([[x * 1e-3, 0.0, -0.004]]) for x in range(-20, 21, 8)]
    state = start(target, points[0])
    first = mission.error(state["error"], state["outside"], state["target_sum"])
    paid = 0.0
    for point in points[1:]:
        state, _, _, terms = mission.advance(state, hold_action(), rigid_state(point))
        assert terms["canvas"].item() > 0.0
        paid += terms["canvas"].item()
    last = mission.error(state["error"], state["outside"], state["target_sum"])
    assert paid == pytest.approx((first - last).item(), abs=1e-5)
    assert last.item() < 0.02
    # the error kept step by step is the one worked out from the whole canvas
    whole = start(target, points[-1], canvas=state["canvas"])
    assert torch.allclose(state["error"], whole["error"], atol=1e-2)


def test_shifted_stroke_still_lowers_the_error():
    target, _ = paint_line(0.0)
    shifted, _ = paint_line(3.0)
    apart, _ = paint_line(30.0)
    tip = torch.tensor([[0.0, 0.0, 0.03]])
    mission = model()

    def error(canvas):
        state = start(target, tip, canvas=canvas)
        return mission.error(state["error"], state["outside"], state["target_sum"]).item()

    nudged, _ = paint_line(1.0)
    assert error(target) < error(nudged) < error(shifted) < error(apart)
    assert error(nudged) < 1.0 < error(apart)


def test_paint_in_excess_costs_more_than_paint_lacking():
    target, _ = paint_line(0.0)
    tip = torch.tensor([[0.0, 0.0, 0.03]])
    mission = model()
    apart, _ = paint_line(30.0)
    state = start(target, tip, canvas=apart)
    assert mission.metrics(state)["excess"].item() == pytest.approx(1.0, abs=0.05)
    assert mission.error(state["error"], state["outside"], state["target_sum"]).item() > 2.0


def test_reach_field_rises_toward_the_remaining_work():
    target, _ = paint_line(0.0)
    heights = [0.04, 0.02, 0.0]
    values = [start(target, torch.tensor([[0.0, 0.0, z]]))["potential"].item() for z in heights]
    assert values[0] < values[1] < values[2]
    far = start(target, torch.tensor([[0.0, 0.04, 0.0]]))["potential"].item()
    assert far < values[2]
    done = start(target, torch.tensor([[0.0, 0.0, 0.0]]), canvas=target)["potential"].item()
    assert done == pytest.approx(0.0, abs=1e-6)


def test_rest_pays_a_lifted_tip_once_the_work_is_done():
    target, _ = paint_line(0.0)
    mission = model()
    lifted = torch.tensor([[0.0, 0.0, 0.04]])
    working = start(target, lifted)
    done = start(target, lifted, canvas=target)
    _, _, _, terms_working = mission.advance(working, hold_action(), rigid_state(lifted))
    _, _, _, terms_done = mission.advance(done, hold_action(), rigid_state(lifted))
    _, _, _, terms_low = mission.advance(done, hold_action(), rigid_state(torch.tensor([[0.0, 0.0, 0.0]])))
    assert terms_working["rest"].item() == pytest.approx(0.0, abs=1e-6)
    assert terms_done["rest"].item() == pytest.approx(1.0, abs=1e-6)
    assert terms_low["rest"].item() == pytest.approx(0.0, abs=1e-6)


def test_open_gripper_or_slipped_brush_loses_the_brush():
    target, _ = paint_line(0.0)
    mission = model()
    lifted = torch.tensor([[0.0, 0.0, 0.04]])
    state = start(target, lifted)
    _, _, held_prob, held = mission.advance(state, hold_action(), rigid_state(lifted))
    opened = torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.5]])
    _, reward, open_prob, lost = mission.advance(state, opened, rigid_state(lifted))
    assert not held["lost"].item() and held_prob.item() < 1e-3
    assert lost["lost"].item() and open_prob.item() > 0.99
    assert reward.item() < 0.9 * CFG.weights["brush_lost"] * CFG.step_dt
    slipped = rigid_state(lifted + torch.tensor([[0.0, 0.0, -0.09]]))
    _, _, slip_prob, slip = mission.advance(state, hold_action(), slipped)
    assert slip["lost"].item() and slip_prob.item() > 0.9


def test_projection_integrates_the_target_and_keeps_the_brush_length():
    mission = model()
    rigid = rigid_state(torch.tensor([[0.0, 0.0, 0.02]]))
    action = torch.tensor([[1.0, -1.0, 0.5, 0.0, 100.0, -1.0]])
    predicted = rigid.clone()
    predicted[:, ARM_TARGET] = 7.0
    predicted[:, TOP] += torch.tensor([0.0, 0.05, 0.03])
    projected = mission.project(rigid, action, predicted)
    scale = CFG.arm_action_scale
    expected = rigid[0, ARM_TARGET] + scale * action[0, :5]
    expected[4] = LIMITS[4, 1]
    assert torch.allclose(projected[0, ARM_TARGET], expected, atol=1e-6)
    length = torch.linalg.norm(projected[0, TOP] - projected[0, TIP]).item()
    assert length == pytest.approx(CFG.geometry.brush_length, abs=1e-6)
    assert torch.equal(projected[:, TIP], predicted[:, TIP])


def test_observation_groups():
    target, states = paint_line(10.0)
    mission = model()
    state = start(target, torch.tensor([[0.0, 0.01, 0.01]]), canvas=states[2]["canvas"])
    groups = mission.observe(state)
    assert groups["fovea"].shape == (1, 2, CFG.fovea, CFG.fovea)
    assert groups["periphery"].shape == (1, 2, SIZE // CFG.periphery_block, SIZE // CFG.periphery_block)
    assert groups["policy"].shape == (1, paint_model.HISTORY * paint_model.VECTOR_DIM)
    assert groups["state"].shape == (1, paint_model.RIGID_DIM) and groups["context"].shape == (1, 8)
    # the tip is over the target line: the middle of the fovea is painted in the target
    middle = CFG.fovea // 2
    assert groups["fovea"][0, 0, middle - 1 : middle + 1, middle - 1 : middle + 1].min() > 0.9
    assert groups["fovea"][0, 0, middle, 0] < 0.05
    assert groups["periphery"][0, 0].sum().item() * CFG.periphery_block**2 == pytest.approx(target.sum().item(), rel=1e-4)
    # tip position in the window frame, then load, in the newest actor vector
    newest = groups["policy"][0, -paint_model.VECTOR_DIM :]
    assert torch.allclose(newest[:3], torch.tensor([0.0, 0.01, 0.01]), atol=1e-6)
    assert newest[-1].item() == pytest.approx(1.0)


def test_history_keeps_the_last_three_steps():
    target, _ = paint_line(0.0)
    mission = model()
    points = [torch.tensor([[x * 1e-3, 0.0, 0.02]]) for x in (0.0, 1.0, 2.0, 3.0)]
    state = start(target, points[0])
    assert torch.allclose(state["history"][0, :, 0], torch.zeros(3), atol=1e-7)
    for point in points[1:]:
        state, _, _, _ = mission.advance(state, hold_action(), rigid_state(point))
    assert torch.allclose(state["history"][0, :, 0], torch.tensor([1e-3, 2e-3, 3e-3]), atol=1e-7)
    assert torch.allclose(state["history"][0, -1, 20:26], hold_action()[0])


def test_reward_gradient_matches_finite_differences():
    dtype = torch.float64
    target, _ = paint_line(0.0, dtype=dtype)
    mission = model(dtype)
    state = start(target, torch.tensor([[-0.004, 0.002, -0.002]]), dtype=dtype)
    action = torch.tensor([[0.1, -0.2, 0.0, 0.3, 0.0, -0.8]], dtype=dtype)
    base = rigid_state(torch.tensor([[0.004, 0.001, -0.003]]), dtype)

    def reward(tip_shift: torch.Tensor, command: torch.Tensor) -> torch.Tensor:
        rigid = torch.cat((base[:, : TIP.start], base[:, TIP] + tip_shift, base[:, TIP.stop :]), dim=-1)
        return mission.advance(state, command, rigid)[1].sum()

    shift = torch.zeros(1, 3, dtype=dtype, requires_grad=True)
    command = action.clone().requires_grad_(True)
    tip_gradient, action_gradient = torch.autograd.grad(reward(shift, command), (shift, command))
    step = 1e-7
    for index in range(3):
        delta = torch.zeros(1, 3, dtype=dtype)
        delta[0, index] = step
        numeric = (reward(delta, action) - reward(-delta, action)) / (2 * step)
        assert tip_gradient[0, index].item() == pytest.approx(numeric.item(), rel=1e-3, abs=1e-6)
    for index in range(6):
        delta = torch.zeros(1, 6, dtype=dtype)
        delta[0, index] = step
        numeric = (reward(torch.zeros(1, 3, dtype=dtype), action + delta) - reward(torch.zeros(1, 3, dtype=dtype), action - delta)) / (2 * step)
        assert action_gradient[0, index].item() == pytest.approx(numeric.item(), rel=1e-3, abs=1e-8)
    assert tip_gradient.abs().min() > 0
