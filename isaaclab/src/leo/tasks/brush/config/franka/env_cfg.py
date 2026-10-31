"""Franka brush task: take the brush from its jar or from the table and carry it to a target above the palette.

Built on the Isaac Lab Franka lift task, whose rewards, observations, robot resets and curriculum are kept;
this file swaps the graspable object for a brush, lays out a sheet, a palette and a jar at random on the
table, drops the brush into the jar or lays it on the table, and samples the targets above the palette. The
brush weighs what its wood does, its contacts carry torsional friction, and the solver uses an elliptic
friction cone.
"""

import math

import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.utils import clone, configclass

from isaaclab_newton.sim.schemas import MujocoCollisionCfg

from isaaclab_tasks.core.lift import lift_env_cfg as lift
from isaaclab_tasks.core.lift import mdp
from isaaclab_tasks.core.lift.config.franka import franka_env_cfg as franka

from ...compound_cfg import CompoundCfg, CompoundPartCfg
from ...mdp.commands_cfg import AnchoredUniformPoseCommandCfg

TABLE_TOP_Z = 0.255
"""Height of the lift table top in the environment frame [m]."""

STATIC = {
    "rigid_props": sim_utils.UsdPhysicsRigidBodyCfg(kinematic_enabled=True),
}
"""Rigid body properties of the props that never move during an episode."""

##
# Brush
##

BRUSH_RADIUS = 0.01
"""Brush handle radius [m]."""

BRUSH_HALF_LENGTH = 0.11
"""Half length of the brush handle, end caps included [m]."""

WOOD_DENSITY = 600.0
"""Density of the brush wood [kg/m^3]."""

BRUSH_MASS = WOOD_DENSITY * math.pi * BRUSH_RADIUS**2 * (2 * (BRUSH_HALF_LENGTH - BRUSH_RADIUS) + 4 / 3 * BRUSH_RADIUS)
"""Nominal brush mass, the wood density times the capsule volume [kg]."""

BRUSH_CONTACT = MujocoCollisionCfg(condim=4)
"""Brush contact model: tangential and torsional friction, so a contact patch resists spinning about its normal."""

BRUSH_SPAWN_CFG = sim_utils.MeshCapsuleCfg(
    radius=BRUSH_RADIUS,
    height=2 * (BRUSH_HALF_LENGTH - BRUSH_RADIUS),
    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.55, 0.35, 0.2)),
    **lift.OBJECT_PHYSICS,
)
"""Brush handle, a wooden stick along its z axis."""

##
# Sheet
##

SHEET_SIZE = (0.5, 0.7, 0.002)
"""Sheet extent along x, y, z [m]."""

SHEET_X_RANGE = (-0.62, -0.48)
"""Range of the sheet center x in the environment frame [m]."""

SHEET_SHIFT_RANGE = (0.0, 0.12)
"""Range of the sheet center offset along y, away from the palette side [m]."""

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

PALETTE_SIZE = (0.16, 0.12, 0.008)
"""Palette board extent along x, y, z [m]."""

PAINT_COLORS = ((0.8, 0.1, 0.1), (0.95, 0.8, 0.1), (0.1, 0.25, 0.75))
"""Colors of the paint dabs."""

PAINT_SIZE = (0.018, 0.003)
"""Paint dab radius and thickness [m]."""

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
        **{
            f"paint_{index}": CompoundPartCfg(
                shape=sim_utils.CylinderCfg(
                    radius=PAINT_SIZE[0],
                    height=PAINT_SIZE[1],
                    visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color),
                ),
                pos=((index - 1) * 0.045, 0.02, PALETTE_SIZE[2] + PAINT_SIZE[1] / 2),
            )
            for index, color in enumerate(PAINT_COLORS)
        },
    },
    **STATIC,
)
"""Small wooden palette with three paint dabs, root frame at the center of its bottom face."""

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
# Layout and starts
##

PROP_GAP_RANGE = (0.03, 0.05)
"""Range of the gap between the sheet and the palette and jar, also the minimum palette-to-jar gap [m]."""

PROP_X_RANGE = (-0.66, -0.24)
"""Extent along x of the strip holding the palette and the jar, in the environment frame [m]."""

BRUSH_IN_JAR_Z = TABLE_TOP_Z + 0.025 + BRUSH_HALF_LENGTH
"""Center height of the upright brush above the jar, in the environment frame [m]."""

BRUSH_IN_JAR_TILT_RANGE = (0.02, 0.1)
"""Range of the brush tilt from vertical when dropped into the jar [rad]."""

LYING_X_RANGE = (-0.6, -0.35)
"""Range of the lying brush center x in the environment frame [m]."""

LYING_Y_RANGE = (-0.12, 0.12)
"""Range of the lying brush center y in the environment frame [m]."""

LYING_Z = TABLE_TOP_Z + 0.025 + BRUSH_RADIUS
"""Center height of the lying brush in the environment frame [m]."""

LYING_PROBABILITY = (0.0, 0.5)
"""Share of lying starts at the lowest and at the highest curriculum difficulty."""

OUT_OF_BOUND_Z_MIN = 0.27
"""Lowest brush height before termination at the lowest curriculum difficulty, environment frame [m]."""

FRICTION_CONE = "elliptic"
"""MuJoCo friction cone of every contact."""

FRICTION_IMPRATIO = 10.0
"""MuJoCo ratio of frictional to normal constraint impedance of every contact."""

##
# Target
##

TARGET_HALF_EXTENT = (0.05, 0.05)
"""Half extent along x, y of the target box around the palette center [m]."""

TARGET_HEIGHT = (0.2, 0.4)
"""Range of the target height above the table top [m]."""


@configclass
class BrushSceneCfg(franka.FrankaSceneCfg):
    """Franka lift scene with the brush as the only graspable object and a sheet, a palette and a jar on the table."""

    sheet: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Sheet",
        spawn=SHEET_SPAWN_CFG,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.55, 0.0, TABLE_TOP_Z + SHEET_SIZE[2] / 2)),
    )

    palette: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Palette",
        spawn=PALETTE_SPAWN_CFG,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.35, 0.45, TABLE_TOP_Z)),
    )

    jar: RigidObjectCfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Jar",
        spawn=JAR_SPAWN_CFG,
        init_state=RigidObjectCfg.InitialStateCfg(pos=(-0.55, 0.45, TABLE_TOP_Z)),
    )

    def __post_init__(self):
        super().__post_init__()
        self.object.spawn.shapes.assets_cfg = [clone(BRUSH_SPAWN_CFG)]
        self.object.spawn.default.assets_cfg = [clone(BRUSH_SPAWN_CFG)]
        for spawn in (self.object.spawn.shapes, self.object.spawn.default):
            spawn.mass_props = sim_utils.MassCfg(mass=BRUSH_MASS)
            spawn.collision_props = [*spawn.collision_props, clone(BRUSH_CONTACT)]
        # default pose: upright in the jar
        self.object.init_state.pos = (-0.55, 0.45, BRUSH_IN_JAR_Z)
        self.object.init_state.rot = (0.0, 0.0, 0.0, 1.0)


@configclass
class BrushCommandsCfg:
    """Target position above the palette."""

    object_pose = AnchoredUniformPoseCommandCfg(
        asset_name="robot",
        object_name="object",
        anchor_name="palette",
        resampling_time_range=(4.0, 6.0),
        debug_vis=False,
        ranges=AnchoredUniformPoseCommandCfg.Ranges(
            pos_x=(-TARGET_HALF_EXTENT[0], TARGET_HALF_EXTENT[0]),
            pos_y=(-TARGET_HALF_EXTENT[1], TARGET_HALF_EXTENT[1]),
            pos_z=TARGET_HEIGHT,
            roll=(-3.14, 3.14),
            pitch=(-3.14, 3.14),
            yaw=(0.0, 0.0),
        ),
    )


@configclass
class BrushEventCfg(franka.FrankaEventCfg):
    """Franka lift events plus the lying-brush start, applied after the banked reset."""

    lay_brush_down = EventTerm(
        func="leo.tasks.brush.mdp.events:lay_brush_down",
        mode="reset",
        params={
            "probability": LYING_PROBABILITY[0],
            "x_range": LYING_X_RANGE,
            "y_range": LYING_Y_RANGE,
            "height": LYING_Z,
        },
    )


@configclass
class BrushCurriculumCfg(franka.FrankaLiftCurriculumCfg):
    """Franka lift curriculum plus the share of lying-brush starts."""

    lying_start = CurrTerm(
        func=mdp.modify_term_cfg,
        params={
            "address": "events.lay_brush_down.params.probability",
            "modify_fn": mdp.difficulty_interpolate_float,
            "modify_params": {"initial_value": LYING_PROBABILITY[0], "final_value": LYING_PROBABILITY[1]},
        },
    )


@configclass
class BrushFrankaEnvCfg(franka.FrankaLiftEnvCfg):
    """Take the brush from its jar or from the table and bring it to a position sampled above the palette."""

    scene: BrushSceneCfg = BrushSceneCfg(num_envs=4096, env_spacing=3, replicate_physics=True)
    commands: BrushCommandsCfg = BrushCommandsCfg()
    events: BrushEventCfg = BrushEventCfg()
    curriculum: BrushCurriculumCfg | None = BrushCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        reset = self.events.conditional_reset.params
        terms = reset["terms"]

        # friction model of the MuJoCo-Warp solver
        for physics in (self.sim.physics.default, self.sim.physics.newton_mjwarp):
            physics.solver_cfg.cone = FRICTION_CONE
            physics.solver_cfg.impratio = FRICTION_IMPRATIO

        # table layout with the brush dropped into its jar, in place of the lift object draw and pre-grasps
        terms.pop("reset_object_to_target")
        terms["reset_object"] = EventTerm(
            func="leo.tasks.brush.mdp.events:reset_table_layout",
            mode="reset",
            params={
                "sheet_size": SHEET_SIZE[:2],
                "sheet_x_range": SHEET_X_RANGE,
                "sheet_shift_range": SHEET_SHIFT_RANGE,
                "palette_size": PALETTE_SIZE[:2],
                "jar_radius": JAR_RADIUS,
                "prop_gap_range": PROP_GAP_RANGE,
                "prop_x_range": PROP_X_RANGE,
                "brush_tilt_range": BRUSH_IN_JAR_TILT_RANGE,
                "brush_pivot": BRUSH_HALF_LENGTH - BRUSH_RADIUS,
            },
        )

        # robot clear of the jar and of the zone where the brush may be laid down
        criteria = reset["valid_criteria"]
        criteria["robot_jar_clearance"] = mdp.MeshClearanceCfg(
            asset_name="robot", body_names=".*", object_name="jar", min_clearance=0.01
        )
        table_clearance = criteria["robot_table_clearance"]
        table_clearance.obstacle_slabs = [
            *table_clearance.obstacle_slabs,
            (
                (LYING_X_RANGE[0] - BRUSH_HALF_LENGTH, LYING_X_RANGE[1] + BRUSH_HALF_LENGTH),
                (LYING_Y_RANGE[0] - BRUSH_HALF_LENGTH, LYING_Y_RANGE[1] + BRUSH_HALF_LENGTH),
                LYING_Z + BRUSH_RADIUS,
            ),
        ]

        # out-of-bound floor at the lowest difficulty
        self.terminations.object_out_of_bound.params["in_bound_range"]["z"] = (OUT_OF_BOUND_Z_MIN, 2.0)
        if self.curriculum is not None:
            self.curriculum.oob_adr.params["modify_params"]["initial_value"] = (OUT_OF_BOUND_Z_MIN, 2.0)

        # target box above the palette, as offsets from its root at the table top
        ranges = self.commands.object_pose.ranges
        ranges.pos_x = (-TARGET_HALF_EXTENT[0], TARGET_HALF_EXTENT[0])
        ranges.pos_y = (-TARGET_HALF_EXTENT[1], TARGET_HALF_EXTENT[1])
        ranges.pos_z = TARGET_HEIGHT
