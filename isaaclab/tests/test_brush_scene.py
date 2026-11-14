"""Checks, without the simulator, that the brush world builds with the SO-101 on the table and the brush as the only
movable object."""

import pytest

from leo.brush import scene


def test_brush_scene():
    scene_cfg = scene.BrushSceneCfg(num_envs=1, env_spacing=2)
    assert scene_cfg.object.spawn.mass_props.mass == scene.BRUSH_MASS
    for name in ("palette", "jar"):
        assert getattr(scene_cfg, name).init_state.pos[2] == scene.TABLE_TOP_Z
    assert scene_cfg.object.init_state.pos[2] == scene.BRUSH_IN_JAR_Z


def test_brush_parts_span_top_to_tip():
    parts = scene.BRUSH_SPAWN_CFG.parts
    assert list(parts) == ["handle", "ferrule", "tuft"]
    handle, ferrule, tuft = (parts[name] for name in parts)
    half = scene.BRUSH_HALF_LENGTH
    # handle from the top down, ferrule below it, tuft from inside the ferrule down to the tip
    assert handle.pos[2] + handle.shape.height / 2 + handle.shape.radius == pytest.approx(half)
    handle_end = handle.pos[2] - handle.shape.height / 2 - handle.shape.radius
    assert ferrule.pos[2] + ferrule.shape.height / 2 == pytest.approx(handle_end)
    ferrule_end = ferrule.pos[2] - ferrule.shape.height / 2
    assert tuft.pos[2] - tuft.shape.height / 2 - tuft.shape.radius == pytest.approx(-half)
    assert ferrule_end - scene.TUFT_SIZE[1] == pytest.approx(-half)
    assert ferrule_end < tuft.pos[2] + tuft.shape.height / 2 + tuft.shape.radius <= ferrule_end + ferrule.shape.height
    assert tuft.shape.radius < ferrule.shape.radius < handle.shape.radius
    # only the tuft contact is soft, and it overrides the surface it touches
    assert scene.TUFT_CONTACT in tuft.shape.collision_props and scene.TUFT_CONTACT.priority > 0
    assert scene.TUFT_CONTACT.solref[0] > 0.02 and scene.BRUSH_CONTACT.solref is None
    assert 0.02 < scene.BRUSH_MASS < 0.04


def test_palette_holds_one_paint_dab_on_its_board():
    parts = scene.PALETTE_SPAWN_CFG.parts
    assert list(parts) == ["board", "paint"]
    assert parts["paint"].shape.collision_props is None
    assert parts["paint"].pos[2] - scene.PAINT_SIZE[1] / 2 == pytest.approx(scene.PALETTE_SIZE[2])
    for axis in range(2):
        assert abs(scene.PAINT_POS[axis]) + scene.PAINT_SIZE[0] < scene.PALETTE_SIZE[axis] / 2


def test_arm_stands_on_the_table():
    scene_cfg = scene.BrushSceneCfg(num_envs=1, env_spacing=2)
    robot = scene_cfg.robot.init_state
    assert robot.pos[2] == scene.TABLE_TOP_Z + scene.ARM_MOUNT_Z
    assert set(robot.joint_pos) == {*scene.ARM_JOINTS, scene.GRIPPER_JOINT}
    # the table extends behind the arm base and well in front of it
    table_x = (scene.TABLE_CENTER_X - scene.TABLE_SIZE[0] / 2, scene.TABLE_CENTER_X + scene.TABLE_SIZE[0] / 2)
    assert table_x[0] < robot.pos[0] - 0.05 and table_x[1] > robot.pos[0] + 0.5
