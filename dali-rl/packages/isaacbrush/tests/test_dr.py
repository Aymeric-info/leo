"""Checks, without the simulator, the domain randomization: strict profile and overrides, the privileged vector's
layout, the servo delay and zero offset, the joint noise of a control step, and the camera's bias and latency."""

import math

import pytest
import torch

from isaacbrush.dr.config import Section, load, merged
from isaacbrush.dr.layout import ENV_COLUMNS, STATE_COLUMNS, Layout, groups
from isaacbrush.dr.sensing import Camera, Joints
from isaacbrush.dr.servo import Servo
from isaacbrush.tasks.so101.maneuver_env_cfg import PLANT_DR, RMA_DR
from isaacbrush.tasks.so101.paint_env_cfg import PAINT_DR, PAINT_RMA_DR


def test_every_profile_key_has_its_reader():
    """The modules read every key of the reference profile, and only those (the plant's own keys are checked through
    its sections, the simulator being absent)."""
    profile = load({"profile": "reference"})
    world, state = profile.sub("env"), profile.sub("state")
    for name, keys in {
        "brush": ("enabled", "mass", "friction"),
        "tuft": ("enabled", "friction"),
        "contact": ("enabled", "robot_friction"),
        "actuators": ("enabled", "stiffness", "damping", "friction", "armature"),
    }.items():
        section = state.sub(name)
        section.flag()
        for key in keys[1:]:
            section.pair(key)
        section.done()
    Servo(state.sub("servo"), 2, 6, [0, 1, 2, 3, 4], 1 / 120, "cpu")
    Joints(state.sub("joints"), 2, 6, "cpu")
    Camera(world.sub("camera"), 2, 0.1, "cpu")
    for section in (world, state, profile):
        section.done()


def test_overrides_must_name_a_profile_key():
    assert merged({"state": {"brush": {"mass": [0.5, 1.5]}}})["state"]["brush"]["mass"] == [0.5, 1.5]
    with pytest.raises(KeyError):
        merged({"state": {"brush": {"masse": [0.5, 1.5]}}})
    with pytest.raises(TypeError):
        merged({"state": {"brush": 1.0}})
    with pytest.raises(FileNotFoundError):
        merged({"profile": "nowhere"})
    assert load(None) is None


def test_section_reads_strictly():
    section = Section({"enabled": True, "range": [2.0, 1.0], "left": 0}, "dr.x")
    assert section.flag()
    with pytest.raises(ValueError):
        section.pair("range")
    with pytest.raises(KeyError):
        section.done()


def test_layout_keeps_the_enabled_groups_only():
    full = Layout.of(merged(RMA_DR))
    assert full.names == tuple(c.name for c in ENV_COLUMNS + STATE_COLUMNS)
    assert full.dim == sum(c.width for c in ENV_COLUMNS + STATE_COLUMNS)
    plant = Layout.of(merged(PLANT_DR))
    assert plant.names == ("brush_mass", "brush_friction", "jaw_friction")
    # the tuft alone keeps the brush frictions
    tuft_only = merged({"state": {"brush": {"enabled": False}}})
    assert "brush_friction" in Layout.of(tuft_only).names and "brush_mass" not in Layout.of(tuft_only).names
    paint = Layout.of(merged(PAINT_RMA_DR))
    assert "camera_bias" not in paint.names and paint.dim == full.dim - 4
    assert groups(merged(PAINT_DR))["state.tuft"] and not groups(merged(PLANT_DR))["state.tuft"]


def test_rma_reads_the_columns_the_history_reveals():
    from isaacbrush.tasks.so101.maneuver_env_cfg import RMA_COLUMNS

    full = Layout.of(merged(RMA_DR))
    kept = full.indices(RMA_COLUMNS)
    offsets = full.offsets()
    hidden = [
        i for name in ("camera_bias", "camera_latency", "calibration") for i in range(*offsets[name].indices(full.dim))
    ]
    assert sorted(kept + hidden) == list(range(full.dim))
    # a column of a disabled group has no position
    assert Layout.of(merged(PLANT_DR)).indices(RMA_COLUMNS) == list(range(6))
    with pytest.raises(KeyError):
        full.indices(["mass"])


def test_layout_centres_and_scales_in_order():
    layout = Layout.of(merged(PLANT_DR))
    values = {
        "brush_mass": torch.tensor([[1.5]]),
        "brush_friction": torch.tensor([[0.3, 0.6, 0.9]]),
        "jaw_friction": torch.tensor([[0.5, 1.0]]),
    }
    vector = layout.assemble(values, 1, "cpu")
    assert torch.allclose(vector, torch.tensor([[1.0, -1.0, 0.0, 1.0, -1.0, 1.0]]))
    with pytest.raises(KeyError):
        layout.assemble({"brush_mass": values["brush_mass"]}, 1, "cpu")
    with pytest.raises(ValueError):
        layout.assemble({**values, "brush_mass": torch.zeros(1, 2)}, 1, "cpu")


def test_servo_holds_the_previous_target_then_reaches_it_offset():
    profile = load({"state": {"servo": {"latency_ms": [25.0, 25.0], "calibration_rad": 0.02}}})
    servo = Servo(profile.sub("state").sub("servo"), 3, 6, [0, 1, 2, 3, 4], 1 / 120, "cpu")
    servo.draw(torch.arange(3))
    assert (servo.lag == 3).all()
    assert servo.offset[:, :5].abs().max() <= 0.02 and (servo.offset[:, 5] == 0).all()
    joints = [0, 1, 2, 3, 4]
    previous, target = torch.zeros(3, 5), torch.ones(3, 5)
    offset = servo.offset[:, :5]
    for substep in range(3):
        assert torch.allclose(servo.target(joints, target, previous, substep), previous - offset)
    assert torch.allclose(servo.target(joints, target, previous, 3), target - offset)
    params = servo.params()
    assert torch.allclose(params["servo_latency"], torch.full((3, 1), 3 / 120))
    assert torch.equal(params["calibration"], offset)


def test_disabled_servo_and_joints_leave_their_input():
    profile = load(PLANT_DR)
    state = profile.sub("state")
    servo = Servo(state.sub("servo"), 2, 6, [0, 1, 2, 3, 4], 1 / 120, "cpu")
    servo.draw(torch.arange(2))
    target = torch.rand(2, 5)
    assert servo.target([0, 1, 2, 3, 4], target, torch.zeros(2, 5), 0) is target
    assert servo.params() == {}
    joints = Joints(state.sub("joints"), 2, 6, "cpu")
    joints.step(1)
    assert (joints.pos_noise == 0).all() and (joints.vel_noise == 0).all()


def test_joint_noise_is_drawn_once_per_control_step():
    joints = Joints(load(RMA_DR).sub("state").sub("joints"), 512, 6, "cpu")
    joints.step(1)
    first = joints.pos_noise.clone()
    joints.step(1)
    assert torch.equal(first, joints.pos_noise)
    joints.step(2)
    assert not torch.equal(first, joints.pos_noise)
    assert math.isclose(first.std().item(), 0.0015, rel_tol=0.1)


def test_camera_adds_its_bias_and_delays_the_points():
    profile = load({"env": {"camera": {"noise_mm": 0.0, "latency_ms": [150.0, 150.0], "bias_mm": 5.0}}})
    camera = Camera(profile.sub("env").sub("camera"), 2, 0.1, "cpu")
    camera.draw(torch.arange(2))
    assert camera.bias.abs().max() <= 0.005
    seen = []
    for step in range(5):
        points = torch.full((2, 1, 3), float(step))
        seen.append(camera.perceive("brush", points, step)[:, 0, 0] - camera.bias[:, 0])
        # a second read within the step changes nothing
        assert torch.equal(camera.perceive("brush", points + 1.0, step), camera.streams["brush"].out)
    # 1.5 steps late, never before the first measurement
    assert torch.allclose(torch.stack(seen)[:, 0], torch.tensor([0.0, 0.0, 0.5, 1.5, 2.5]))
    # a new episode starts again from its own first measurement
    camera.draw(torch.tensor([1]))
    out = camera.perceive("brush", torch.full((2, 1, 3), 10.0), 5)
    assert torch.allclose(out[1, 0, 0] - camera.bias[1, 0], torch.tensor(10.0))
    assert torch.allclose(out[0, 0, 0] - camera.bias[0, 0], torch.tensor(3.5))
    params = camera.params()
    assert torch.allclose(params["camera_latency"], torch.full((2, 1), 0.15))
