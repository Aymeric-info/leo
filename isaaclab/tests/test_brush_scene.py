"""Checks, without the simulator, that the brush world builds with the SO-101 on the table and the brush as the only
movable object."""

from leo.brush import scene


def test_brush_scene():
    scene_cfg = scene.BrushSceneCfg(num_envs=1, env_spacing=2)
    assert scene_cfg.object.spawn.mass_props.mass == scene.BRUSH_MASS
    for name in ("palette", "jar"):
        assert getattr(scene_cfg, name).init_state.pos[2] == scene.TABLE_TOP_Z
    assert scene_cfg.object.init_state.pos[2] == scene.BRUSH_IN_JAR_Z


def test_arm_stands_on_the_table():
    scene_cfg = scene.BrushSceneCfg(num_envs=1, env_spacing=2)
    robot = scene_cfg.robot.init_state
    assert robot.pos[2] == scene.TABLE_TOP_Z + scene.ARM_MOUNT_Z
    assert set(robot.joint_pos) == {*scene.ARM_JOINTS, scene.GRIPPER_JOINT}
    # the table extends behind the arm base and well in front of it
    table_x = (scene.TABLE_CENTER_X - scene.TABLE_SIZE[0] / 2, scene.TABLE_CENTER_X + scene.TABLE_SIZE[0] / 2)
    assert table_x[0] < robot.pos[0] - 0.05 and table_x[1] > robot.pos[0] + 0.5
