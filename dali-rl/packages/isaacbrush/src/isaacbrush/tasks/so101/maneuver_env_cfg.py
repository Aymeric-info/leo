"""SO-101 brush maneuver tasks of policy A: grasp the brush from its jar, carry it to a point, stow it in the jar.

The three tasks share the brush world of ``leo.brush.scene``, a joint position action with a binary gripper, the
same observations and rewards, and differ only by the maneuver command (where the brush top and tip must go) and
by the banks of recorded states their episodes start from.
"""

from dataclasses import MISSING
from pathlib import Path

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as envs_mdp
from isaaclab.envs.mdp.actions.actions_cfg import BinaryJointPositionActionCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

from isaaclab_tasks.core.lift import lift_env_cfg as lift
from isaaclab_tasks.core.lift import mdp as lift_mdp

from leo.brush import scene
from leo.brush.scene import BrushSceneCfg

from ...banks.samplers import BankSettings
from ...mdp import observations, rewards
from ...mdp.actions_cfg import IncrementalJointPositionActionCfg
from ...mdp.maneuver_cfg import BrushGeometryCfg, ManeuverCommandCfg

RESET_BANK_DIR = Path(__file__).resolve().parents[6] / "outputs" / "reset_banks"
"""Directory holding one folder of reset banks per maneuver."""

##
# Geometry
##

GEOMETRY = BrushGeometryCfg(
    brush_length=2 * scene.BRUSH_HALF_LENGTH,
    grasp_point=(0.0, 0.0, -0.0915),
    grasp_axis=(0.0, 1.0, 0.0),
    grasp_from_top=0.03,
    jar_floor=scene.JAR_WALL[2],
    jar_height=scene.JAR_WALL[1],
    table_top=scene.TABLE_TOP_Z,
)
"""Brush, hand and jar geometry of the maneuver terms."""

FINGER_SENSORS = ["fixed_jaw_object_s", "moving_jaw_object_s"]
"""Contact sensors of the two jaws, filtered on the brush."""

GRIPPER_OPEN = 1.0
"""Moving jaw target of the open gripper [rad]."""

GRIPPER_CLOSED = 0.0
"""Moving jaw target of the closed gripper [rad]."""

GRIP_HOLD_ANGLE = 0.002
"""Moving jaw position when it closes on the brush, held in the pocket between the jaws [rad]."""

BRUSH_ADDED_INERTIA = 0.01
"""Inertia added to each diagonal term of the brush inertia tensor [kg m^2]."""

##
# Control
##

CONTROL_DECIMATION = 12
"""Physics steps per control step, 10 Hz at the physics step."""

EPISODE_LENGTH = 16.0
"""Episode duration [s]."""

ARM_ACTION_SCALE = 0.05
"""Change of each arm joint position target per unit action [rad]."""

##
# Layout of the table and reset banks
##

SHEET_X_RANGE = (0.26, 0.30)
"""Range of the sheet center x in the environment frame [m]."""

SHEET_SHIFT_RANGE = (0.0, 0.03)
"""Range of the sheet center offset along y, away from the palette side [m]."""

PROP_GAP_RANGE = (0.03, 0.05)
"""Range of the gap between the sheet and the palette and jar, also the minimum palette-to-jar gap [m]."""

PROP_X_RANGE = (0.08, 0.34)
"""Extent along x of the strip holding the palette and the jar, in the environment frame [m]."""

BRUSH_IN_JAR_TILT_RANGE = (0.02, 0.1)
"""Range of the brush tilt from vertical when dropped into the jar [rad]."""

BANK_LAYOUT = {
    "sheet_size": scene.SHEET_SIZE[:2],
    "sheet_x_range": SHEET_X_RANGE,
    "sheet_shift_range": SHEET_SHIFT_RANGE,
    "palette_size": scene.PALETTE_SIZE[:2],
    "jar_radius": scene.JAR_RADIUS,
    "prop_gap_range": PROP_GAP_RANGE,
    "prop_x_range": PROP_X_RANGE,
    "brush_tilt_range": BRUSH_IN_JAR_TILT_RANGE,
    "brush_pivot": scene.BRUSH_HALF_LENGTH - scene.BRUSH_RADIUS,
}
"""Table layout and brush drop of the recorded states."""

BANK_SETTINGS = BankSettings(
    brush_radius=scene.BRUSH_RADIUS,
    jar_inner_radius=scene.JAR_INNER_RADIUS,
    palette_top=scene.PALETTE_SIZE[2] + scene.PAINT_SIZE[1],
    hold_angle=GRIP_HOLD_ANGLE,
    ready_pose=tuple(scene.READY_JOINT_POS[name] for name in scene.ARM_JOINTS),
)
"""Ranges of the recorded candidate states."""

##
# Rewards
##

TARGET_STD = 0.1
"""Distance scale of the target reward [m]."""

REACH_STD = 0.01
"""Distance scale of the grasp reward [m]."""


@configclass
class ManeuverCommandsCfg:
    """Targets of the brush top and tip."""

    maneuver = ManeuverCommandCfg(
        maneuver=MISSING,
        geometry=GEOMETRY,
        finger_sensors=FINGER_SENSORS,
        success_radius=MISSING,
        sheet_size=scene.SHEET_SIZE[:2],
        palette_size=scene.PALETTE_SIZE[:2],
        jar_radius=scene.JAR_RADIUS,
        carry_tip_height=(0.03, 0.15),
    )


@configclass
class ManeuverActionsCfg:
    """Arm joint position target increments, and open or close the gripper."""

    arm = IncrementalJointPositionActionCfg(
        asset_name="robot", joint_names=list(scene.ARM_JOINTS), scale=ARM_ACTION_SCALE
    )
    gripper = BinaryJointPositionActionCfg(
        asset_name="robot",
        joint_names=[scene.GRIPPER_JOINT],
        open_command_expr={scene.GRIPPER_JOINT: GRIPPER_OPEN},
        close_command_expr={scene.GRIPPER_JOINT: GRIPPER_CLOSED},
    )


@configclass
class ManeuverObservationsCfg:
    """Actor observations (28) and asymmetric critic observations (38)."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations of the actor, available on the real robot."""

        target_offset = ObsTerm(func=observations.target_offset)
        brush_hold = ObsTerm(func=observations.brush_hold)
        arm_pos = ObsTerm(func=observations.arm_pos)
        jar_pos = ObsTerm(func=observations.jar_pos)
        joint_pos = ObsTerm(
            func=envs_mdp.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=[*scene.ARM_JOINTS, scene.GRIPPER_JOINT])},
        )
        maneuver = ObsTerm(func=observations.maneuver)
        arm_vel = ObsTerm(func=observations.arm_vel)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(PolicyCfg):
        """Observations of the actor plus simulation-only quantities."""

        brush_vel = ObsTerm(func=observations.brush_vel)
        finger_forces = ObsTerm(func=observations.finger_forces)
        brush_mass = ObsTerm(func=observations.body_mass)
        brush_friction = ObsTerm(func=observations.body_friction)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


@configclass
class ManeuverRewardsCfg:
    """Same terms and weights for every maneuver."""

    target_dist = RewTerm(func=rewards.target_dist, weight=1.0, params={"std": TARGET_STD})
    reach = RewTerm(func=rewards.reach, weight=0.5, params={"std": REACH_STD})
    action_rate = RewTerm(func=envs_mdp.action_rate_l2, weight=-1e-2)
    joint_vel = RewTerm(
        func=envs_mdp.joint_vel_l2,
        weight=-1e-1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(scene.ARM_JOINTS))},
    )


@configclass
class ManeuverTerminationsCfg:
    """Episode ends: time out, or joint velocities beyond the solver limit."""

    time_out = DoneTerm(func=envs_mdp.time_out, time_out=True)
    abnormal_robot = DoneTerm(
        func=lift_mdp.abnormal_robot_state,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(scene.ARM_JOINTS))},
    )


@configclass
class ManeuverEventCfg:
    """Physics randomization and the banked starts."""

    robot_physics_material = EventTerm(
        func=envs_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": [0.5, 1.0],
            "dynamic_friction_range": [0.5, 1.0],
            "restitution_range": [0.0, 0.0],
            "num_buckets": 250,
        },
    )
    object_physics_material = EventTerm(
        func=envs_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object", body_names=".*"),
            "static_friction_range": [0.5, 1.0],
            "dynamic_friction_range": [0.5, 1.0],
            "restitution_range": [0.0, 0.0],
            "num_buckets": 250,
        },
    )
    object_physics_inertia = EventTerm(
        func=envs_mdp.randomize_rigid_body_inertia,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "inertia_distribution_params": [BRUSH_ADDED_INERTIA, BRUSH_ADDED_INERTIA],
            "operation": "add",
            "diagonal_only": True,
        },
    )
    object_scale_mass = EventTerm(
        func=envs_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("object"),
            "mass_distribution_params": [0.2, 2.5],
            "operation": "scale",
        },
    )

    reset_from_banks = EventTerm(
        func="isaacbrush.mdp.reset_banks:MultiResetManager",
        mode="reset",
        params={"bank_dir": MISSING, "banks": MISSING},
    )


@configclass
class BrushManeuverEnvCfg(ManagerBasedRLEnvCfg):
    """Shared settings of the grasp, carry and stow tasks."""

    scene: BrushSceneCfg = BrushSceneCfg(num_envs=1024, env_spacing=2.0, replicate_physics=True)
    observations: ManeuverObservationsCfg = ManeuverObservationsCfg()
    actions: ManeuverActionsCfg = ManeuverActionsCfg()
    commands: ManeuverCommandsCfg = ManeuverCommandsCfg()
    rewards: ManeuverRewardsCfg = ManeuverRewardsCfg()
    terminations: ManeuverTerminationsCfg = ManeuverTerminationsCfg()
    events: ManeuverEventCfg = ManeuverEventCfg()

    maneuver: str = MISSING
    """Maneuver of the task, also the name of its folder of reset banks."""

    banks: list[str] = MISSING
    """Reset banks of the task, drawn with equal probability."""

    def __post_init__(self):
        self.decimation = CONTROL_DECIMATION
        self.episode_length_s = EPISODE_LENGTH
        self.is_finite_horizon = False

        self.sim.dt = 1 / 120
        self.sim.render_interval = self.decimation
        self.sim.physics = lift.PhysicsCfg()
        for physics in (self.sim.physics.default, self.sim.physics.newton_mjwarp):
            physics.solver_cfg.cone = scene.FRICTION_CONE
            physics.solver_cfg.impratio = scene.FRICTION_IMPRATIO
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.2, -1.2, 0.8), lookat=(0.25, 0.0, 0.3))

        self.commands.maneuver.maneuver = self.maneuver
        self.events.reset_from_banks.params["bank_dir"] = str(RESET_BANK_DIR / self.maneuver)
        self.events.reset_from_banks.params["banks"] = list(self.banks)

    def play_mode(self):
        super().play_mode()
        self.scene.num_envs = 16
        self.commands.maneuver.debug_vis = True


@configclass
class BrushGraspEnvCfg(BrushManeuverEnvCfg):
    """Grasp the brush standing in its jar: bring the hand to the standard grasp and close the jaws."""

    maneuver: str = "grasp"
    banks: list[str] = ["jar_hand_anywhere", "jar_hand_near_grasp"]

    def __post_init__(self):
        super().__post_init__()
        self.commands.maneuver.success_radius = (0.015, 0.015)


@configclass
class BrushCarryEnvCfg(BrushManeuverEnvCfg):
    """Carry the held brush to a tip position B above the sheet, the palette or the jar, the axis near vertical."""

    maneuver: str = "carry"
    banks: list[str] = ["held_anywhere", "held_in_jar", "held_near_target"]

    def __post_init__(self):
        super().__post_init__()
        self.commands.maneuver.success_radius = (0.015, 0.015)
        self.commands.maneuver.near_start_banks = ["held_near_target"]


@configclass
class BrushStowEnvCfg(BrushManeuverEnvCfg):
    """Stow the held brush in its jar, tip down, and let go of it."""

    maneuver: str = "stow"
    banks: list[str] = ["held_anywhere", "held_above_jar", "held_partly_in_jar"]

    def __post_init__(self):
        super().__post_init__()
        self.commands.maneuver.success_radius = (0.06, 0.02)
        self.commands.maneuver.success_hold = False
