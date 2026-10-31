"""Franka brush task: grasp a brush over a finite table and carry it to a target above the palette.

Built on the Isaac Lab Franka lift task, whose rewards, observations, resets and curriculum are kept as is;
this file only swaps the graspable object for a brush, adds the palette and moves the targets above it.
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.utils import clone, configclass

from isaaclab_tasks.core.lift import lift_env_cfg as lift
from isaaclab_tasks.core.lift.config.franka import franka_env_cfg as franka

BRUSH_SPAWN_CFG = sim_utils.MeshCapsuleCfg(
    radius=0.01,
    height=0.2,
    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.35, 0.2)),
    **lift.OBJECT_PHYSICS,
)
"""Brush handle."""

BRUSH_FINGER_OPENING = 0.011
"""Finger opening of the brush pre-grasp [m]."""

BRUSH_HAND_ORIENTATION = (0.0, 2.0**-0.5, 0.0, 2.0**-0.5)
"""Brush orientation in the hand frame of the pre-grasp [xyzw]."""

TABLE_TOP_Z = 0.255
"""Height of the lift table top in the environment frame [m]."""

PALETTE_SIZE = (0.25, 0.18, 0.01)
"""Palette extent along x, y, z [m]."""

PALETTE_POS = (-0.55, -0.35, TABLE_TOP_Z + PALETTE_SIZE[2] / 2)
"""Palette center in the environment frame [m], resting on the table top."""

PALETTE_SPAWN_CFG = sim_utils.CuboidCfg(
    size=PALETTE_SIZE,
    rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
    collision_props=sim_utils.UsdPhysicsCollisionCfg(),
    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.9, 0.88, 0.8)),
)
"""Static palette."""

TARGET_HALF_EXTENT = (0.1, 0.1)
"""Half extent along x, y of the target box above the palette [m]."""

TARGET_HEIGHT = (0.45, 0.65)
"""Height range of the targets [m]."""


@configclass
class BrushSceneCfg(franka.FrankaSceneCfg):
    """Franka lift scene with the brush as the only graspable object and a palette on the table."""

    palette: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Palette",
        spawn=PALETTE_SPAWN_CFG,
        init_state=RigidObjectCfg.InitialStateCfg(pos=PALETTE_POS),
    )

    def __post_init__(self):
        super().__post_init__()
        self.object.spawn.shapes.assets_cfg = [clone(BRUSH_SPAWN_CFG)]
        self.object.spawn.default.assets_cfg = [clone(BRUSH_SPAWN_CFG)]


@configclass
class BrushFrankaEnvCfg(franka.FrankaLiftEnvCfg):
    """Grasp the brush and bring it to a position sampled above the palette."""

    scene: BrushSceneCfg = BrushSceneCfg(num_envs=4096, env_spacing=3, replicate_physics=True)

    def __post_init__(self):
        super().__post_init__()
        reset = self.events.conditional_reset.params

        # pre-grasp starts for the brush only
        reset["terms"]["reset_object_to_target"].params["grasp_configs"] = [
            (clone(BRUSH_SPAWN_CFG), BRUSH_FINGER_OPENING, BRUSH_HAND_ORIENTATION)
        ]

        # palette as an extra obstacle slab for reset clearance
        px, py, pz = PALETTE_POS
        sx, sy, sz = PALETTE_SIZE
        table_clearance = reset["valid_criteria"]["robot_table_clearance"]
        table_clearance.obstacle_slabs = [
            *table_clearance.obstacle_slabs,
            ((px - sx / 2, px + sx / 2), (py - sy / 2, py + sy / 2), pz + sz / 2),
        ]

        # target box above the palette, in the robot root frame (base yawed by 180 deg about z)
        ranges = self.commands.object_pose.ranges
        ranges.pos_x = (-px - TARGET_HALF_EXTENT[0], -px + TARGET_HALF_EXTENT[0])
        ranges.pos_y = (-py - TARGET_HALF_EXTENT[1], -py + TARGET_HALF_EXTENT[1])
        ranges.pos_z = TARGET_HEIGHT
