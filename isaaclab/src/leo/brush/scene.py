"""Simulated world of the brush tasks: the SO-101 arm on a table with a brush, a sheet, a palette and a jar.

The brush is one rigid body made of a wooden handle, a ferrule and a tuft whose contact is soft; its contacts
carry torsional friction. The sheet, palette and jar are static props. The contact model of the MuJoCo-Warp
solver (friction cone and impedance ratio) is part of the world and is applied by every task built on this scene.

The environment frame has its origin on the ground below the arm base, x forward and z up. The arm stands on the
table, facing +x.
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass, replace
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR

from isaaclab_assets.robots.so101 import SO101_CFG
from isaaclab_newton.sim.schemas import MujocoCollisionCfg
from isaaclab_physx.sim.schemas import PhysxCollisionCfg, PhysxRigidBodyCfg

from .compound_cfg import CompoundCfg, CompoundPartCfg

##
# Table and arm
##

TABLE_SIZE = (0.8, 1.5, 0.04)
"""Table extent along x, y, z [m]."""

TABLE_TOP_Z = 0.255
"""Height of the table top in the environment frame [m]."""

TABLE_CENTER_X = 0.3
"""Table center along x in the environment frame [m]."""

STATIC = {
    "rigid_props": sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
}
"""Rigid body properties of the props that never move during an episode."""

ARM_MOUNT_Z = -0.03008
"""Height of the arm root above the table top, so that the arm base rests on the table [m]."""

ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
"""Arm joints of the SO-101, in the order of the kinematic chain."""

GRIPPER_JOINT = "gripper"
"""Joint of the moving jaw."""

FIXED_JAW = "gripper"
"""Body of the fixed jaw, also the last link of the arm."""

MOVING_JAW = "moving_jaw_so101_v1"
"""Body of the moving jaw."""

READY_JOINT_POS = {
    "shoulder_pan": 0.0,
    "shoulder_lift": -0.8,
    "elbow_flex": 1.1,
    "wrist_flex": -0.3,
    "wrist_roll": -1.5,
    GRIPPER_JOINT: 1.0,
}
"""Parking pose of the arm and opening of the gripper [rad]."""

##
# Brush
##

BRUSH_RADIUS = 0.01
"""Brush handle radius [m]."""

BRUSH_HALF_LENGTH = 0.11
"""Half distance between the brush top (handle end) and its tip (tuft end) [m]."""

FERRULE_SIZE = (0.004, 0.028)
"""Ferrule radius and length [m]."""

TUFT_SIZE = (0.0035, 0.024)
"""Tuft radius, and length from the ferrule to the tip [m]."""

HANDLE_LENGTH = 2 * BRUSH_HALF_LENGTH - FERRULE_SIZE[1] - TUFT_SIZE[1]
"""Length of the brush handle, end caps included [m]."""

WOOD_DENSITY = 600.0
"""Density of the brush wood [kg/m^3]."""

BRUSH_VOLUME = math.pi * (
    BRUSH_RADIUS**2 * (HANDLE_LENGTH - 2 * BRUSH_RADIUS + 4 / 3 * BRUSH_RADIUS)
    + FERRULE_SIZE[0] ** 2 * FERRULE_SIZE[1]
    + TUFT_SIZE[0] ** 2 * (TUFT_SIZE[1] + TUFT_SIZE[0] / 3)
)
"""Volume of the handle, the ferrule and the tuft [m^3]."""

BRUSH_MASS = WOOD_DENSITY * BRUSH_VOLUME
"""Nominal brush mass, the wood density times the brush volume [kg]."""

BRUSH_CONTACT = MujocoCollisionCfg(condim=4)
"""Brush contact model: tangential and torsional friction, so a contact patch resists spinning about its normal."""

TUFT_CONTACT = MujocoCollisionCfg(condim=4, priority=1, solref=(0.04, 1.0), solimp=(0.5, 0.95, 0.004, 0.5, 2.0))
"""Tuft contact model: a soft contact that yields under a light press and overrides the surface it touches."""

BRUSH_SPAWN_CFG = CompoundCfg(
    parts={
        "handle": CompoundPartCfg(
            shape=sim_utils.MeshCapsuleCfg(
                radius=BRUSH_RADIUS,
                height=HANDLE_LENGTH - 2 * BRUSH_RADIUS,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.35, 0.2), roughness=0.35),
                physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.5),
                collision_props=[
                    sim_utils.UsdPhysicsCollisionCfg(),
                    sim_utils.UsdPhysicsMeshCollisionCfg(mesh_approximation_name="convexHull"),
                    PhysxCollisionCfg(contact_offset=0.002),
                    BRUSH_CONTACT,
                ],
            ),
            pos=(0.0, 0.0, BRUSH_HALF_LENGTH - HANDLE_LENGTH / 2),
        ),
        "ferrule": CompoundPartCfg(
            shape=sim_utils.CylinderCfg(
                radius=FERRULE_SIZE[0],
                height=FERRULE_SIZE[1],
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.8, 0.8, 0.82), metallic=1.0, roughness=0.3),
                collision_props=[sim_utils.UsdPhysicsCollisionCfg(), BRUSH_CONTACT],
            ),
            pos=(0.0, 0.0, BRUSH_HALF_LENGTH - HANDLE_LENGTH - FERRULE_SIZE[1] / 2),
        ),
        # capsule whose upper cap sits inside the ferrule and whose lower cap ends at the brush tip
        "tuft": CompoundPartCfg(
            shape=sim_utils.CapsuleCfg(
                radius=TUFT_SIZE[0],
                height=TUFT_SIZE[1] - TUFT_SIZE[0],
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.04, 0.04), roughness=0.9),
                collision_props=[sim_utils.UsdPhysicsCollisionCfg(), TUFT_CONTACT],
            ),
            pos=(0.0, 0.0, -BRUSH_HALF_LENGTH + (TUFT_SIZE[1] + TUFT_SIZE[0]) / 2),
        ),
    },
    rigid_props=PhysxRigidBodyCfg(solver_position_iteration_count=16, solver_velocity_iteration_count=0),
    mass_props=sim_utils.MassCfg(mass=BRUSH_MASS),
)
"""Brush along its z axis: wooden handle toward +z, then a metal ferrule and a soft tuft ending at the tip."""

##
# Sheet
##

SHEET_SIZE = (0.21, 0.297, 0.002)
"""Sheet extent along x, y, z [m]."""

SHEET_SPAWN_CFG = sim_utils.CuboidCfg(
    size=SHEET_SIZE,
    collision_props=sim_utils.UsdPhysicsCollisionCfg(),
    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.97, 0.97, 0.95)),
    **STATIC,
)
"""White sheet lying on the table."""

##
# Palette
##

PALETTE_SIZE = (0.12, 0.09, 0.008)
"""Palette board extent along x, y, z [m]."""

PAINT_COLOR = (0.02, 0.02, 0.02)
"""Color of the paint dab."""

PAINT_SIZE = (0.012, 0.003)
"""Paint dab radius and thickness [m]."""

PAINT_POS = (0.0, 0.0)
"""Center of the paint dab along x, y in the palette root frame [m]."""

PALETTE_SPAWN_CFG = CompoundCfg(
    parts={
        "board": CompoundPartCfg(
            shape=sim_utils.CuboidCfg(
                size=PALETTE_SIZE,
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.76, 0.6, 0.42)),
            ),
            pos=(0.0, 0.0, PALETTE_SIZE[2] / 2),
        ),
        "paint": CompoundPartCfg(
            shape=sim_utils.CylinderCfg(
                radius=PAINT_SIZE[0],
                height=PAINT_SIZE[1],
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=PAINT_COLOR),
            ),
            pos=(*PAINT_POS, PALETTE_SIZE[2] + PAINT_SIZE[1] / 2),
        ),
    },
    **STATIC,
)
"""Small wooden palette with one dab of black paint, root frame at the center of its bottom face."""

##
# Jar
##

JAR_INNER_RADIUS = 0.03
"""Inner apothem of the jar wall [m]."""

JAR_WALL = (0.005, 0.1, 0.008)
"""Jar wall thickness, wall height and floor thickness [m]."""

JAR_SIDES = 8
"""Number of flat walls around the jar."""

JAR_RADIUS = (JAR_INNER_RADIUS + JAR_WALL[0]) / math.cos(math.pi / JAR_SIDES)
"""Radius of the circle enclosing the jar [m]."""

JAR_MATERIAL = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.7, 0.82, 0.88))
"""Jar visual material."""


def _jar_wall(index: int) -> CompoundPartCfg:
    """Flat wall of the jar at the given position around its axis."""
    angle = 2 * math.pi * index / JAR_SIDES
    radius = JAR_INNER_RADIUS + JAR_WALL[0] / 2
    width = 2 * (JAR_INNER_RADIUS + JAR_WALL[0]) * math.tan(math.pi / JAR_SIDES)
    return CompoundPartCfg(
        shape=sim_utils.CuboidCfg(
            size=(JAR_WALL[0], width, JAR_WALL[1]),
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=JAR_MATERIAL,
        ),
        pos=(radius * math.cos(angle), radius * math.sin(angle), JAR_WALL[1] / 2),
        rot=(0.0, 0.0, math.sin(angle / 2), math.cos(angle / 2)),
    )


JAR_SPAWN_CFG = CompoundCfg(
    parts={
        "floor": CompoundPartCfg(
            shape=sim_utils.CylinderCfg(
                radius=JAR_INNER_RADIUS + JAR_WALL[0],
                height=JAR_WALL[2],
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                visual_material=JAR_MATERIAL,
            ),
            pos=(0.0, 0.0, JAR_WALL[2] / 2),
        ),
        **{f"wall_{index}": _jar_wall(index) for index in range(JAR_SIDES)},
    },
    **STATIC,
)
"""Open jar with flat walls, root frame at the center of its bottom face."""

##
# Physics and default pose
##

BRUSH_IN_JAR_Z = TABLE_TOP_Z + 0.025 + BRUSH_HALF_LENGTH
"""Center height of the upright brush above the jar, in the environment frame [m]."""

FRICTION_CONE = "elliptic"
"""MuJoCo friction cone of every contact."""

FRICTION_IMPRATIO = 10.0
"""MuJoCo ratio of frictional to normal constraint impedance of every contact."""


@configclass
class BrushSceneCfg(InteractiveSceneCfg):
    """SO-101 on a table with the brush as the only movable object and a sheet, a palette and a jar."""

    robot = replace(
        SO101_CFG,
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=replace(
            SO101_CFG.init_state,
            pos=(0.0, 0.0, TABLE_TOP_Z + ARM_MOUNT_Z),
            rot=(0.0, 0.0, 2**-0.5, 2**-0.5),
            joint_pos=READY_JOINT_POS,
        ),
    )

    object: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Object",
        spawn=BRUSH_SPAWN_CFG,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.3, 0.3, BRUSH_IN_JAR_Z)),
    )

    table: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/table",
        spawn=sim_utils.CuboidCfg(
            size=TABLE_SIZE,
            collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.25, 0.15, 0.15)),
            **STATIC,
        ),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(TABLE_CENTER_X, 0.0, TABLE_TOP_Z - TABLE_SIZE[2] / 2)),
    )

    sheet: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Sheet",
        spawn=SHEET_SPAWN_CFG,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.3, 0.0, TABLE_TOP_Z + SHEET_SIZE[2] / 2)),
    )

    palette: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Palette",
        spawn=PALETTE_SPAWN_CFG,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.25, 0.25, TABLE_TOP_Z)),
    )

    jar: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Jar",
        spawn=JAR_SPAWN_CFG,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.3, 0.3, TABLE_TOP_Z)),
    )

    fixed_jaw_object_s = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + FIXED_JAW, filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"]
    )
    moving_jaw_object_s = ContactSensorCfg(
        prim_path="{ENV_REGEX_NS}/Robot/" + MOVING_JAW, filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"]
    )

    plane = AssetBaseCfg(
        prim_path="/World/GroundPlane",
        init_state=AssetBaseCfg.InitialStateCfg(),
        spawn=sim_utils.GroundPlaneCfg(color=(1.0, 1.0, 1.0)),
        collision_group=-1,
    )

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )
