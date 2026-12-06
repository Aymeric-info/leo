"""SO-101 brush tasks of policy A: grasp the brush from its jar, carry it or the empty hand to a point (dipping its
tip in the paint is a carry onto the paint dab), stow the brush in the jar.

One task plays every maneuver with one policy, the maneuver of each episode drawn by DRATS; a task of a single
maneuver trains an expert; the mission task plays the maneuvers in a row within one episode, to evaluate the policy
of every maneuver on a continuous sequence. All share the brush world of ``leo.brush.scene``, a joint position action with a binary
gripper, the same observations and rewards, and differ only by the maneuver command (where the brush top and tip
must go) and by the banks of recorded states their episodes start from.

Every task randomizes its world through the domain randomizer of ``isaacbrush.dr`` (profile in its ``dr`` field). The
tasks without suffix draw the plant of the brush and of the robot contact only; their ``-RMA`` variants draw the whole
reference profile (servo model and interface, joint sensing, camera) and add the groups RMA reads, the columns of the
privileged vector the proprioceptive history reveals (``rma_params``) and that history (``rma_history``), and the whole
privileged vector for the critic (``dr_params``).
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
from ...mdp import events, observations, rewards, terminations
from ...mdp.actions_cfg import IncrementalJointPositionActionCfg
from ...dr import randomizer as dr_randomizer
from ...mdp.maneuver_cfg import MANEUVERS, BrushGeometryCfg, ManeuverCommandCfg, MissionStepCfg

RESET_BANK_DIR = Path(__file__).resolve().parents[6] / "outputs" / "politic_a" / "reset_banks"
"""Directory holding one folder of reset banks per maneuver."""

MANEUVER_BANKS = {
    "grasp": ["jar_hand_near_grasp", "jar_hand_anywhere"],
    "carry": ["held_near_target", "jar_hand_anywhere", "held_anywhere", "held_in_jar", "held_above_paint"],
    "stow": ["held_partly_in_jar", "held_above_jar"],
}
"""Reset banks of each maneuver, from the nearest to the farthest from the goal."""

SUCCESS_RADIUS = {"grasp": (0.015, 0.015), "carry": (0.015, 0.015)}
"""Distance of the brush top and of its tip to their target under which grasp and carry may succeed [m]."""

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
    jar_inner_radius=scene.JAR_INNER_RADIUS,
    table_top=scene.TABLE_TOP_Z,
    paint_pos=(*scene.PAINT_POS, scene.PALETTE_SIZE[2]),
    paint_radius=scene.PAINT_SIZE[0],
)
"""Brush, hand and jar geometry of the maneuver terms."""

FINGER_SENSORS = ["fixed_jaw_object_s", "moving_jaw_object_s"]
"""Contact sensors of the two jaws, filtered on the brush."""

GRIPPER_OPEN = 1.0
"""Moving jaw target of the open gripper [rad]."""

GRIPPER_CLOSED = -0.10
"""Moving jaw target of the closed gripper, past the brush so that the jaw squeezes it [rad]."""

GRIP_HOLD_ANGLE = 0.002
"""Moving jaw position when it touches the brush in the standard grasp [rad]."""

BRUSH_ADDED_INERTIA = (3e-4, 3e-4, 3e-4)
"""Inertia added to the brush about its two transverse axes, then about its own axis [kg m^2]."""

TUFT_SHAPE = 0
"""Index of the tuft among the collision shapes of the brush."""

##
# Domain randomization
##

PLANT_DR = {
    "profile": "reference",
    "env": {"camera": {"enabled": False}},
    "state": {
        "tuft": {"enabled": False},
        "actuators": {"enabled": False},
        "servo": {"enabled": False},
        "joints": {"enabled": False},
    },
}
"""Domain randomization of the tasks without RMA: the reference profile reduced to the brush and robot contact."""

RMA_DR = {"profile": "reference"}
"""Domain randomization of the ``-RMA`` tasks: the whole reference profile."""

RMA_HISTORY = 30
"""Control steps of the proprioceptive history RMA's adaptation module reads."""

RMA_COLUMNS = [
    "brush_mass",
    "brush_friction",
    "jaw_friction",
    "stiffness",
    "damping",
    "joint_friction",
    "viscous_friction",
    "armature",
    "servo_latency",
]
"""Columns of the privileged vector RMA's extrinsics encoder reads: those the proprioceptive history reveals (not the
camera's bias and latency, nor the encoder zero offsets, which the joints alone cannot show)."""

PROPRIO_JOINTS = [*scene.ARM_JOINTS, scene.GRIPPER_JOINT]
"""Joints of the proprioceptive frame, in order."""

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
    "brush_pivot": scene.BRUSH_HALF_LENGTH - scene.TUFT_SIZE[0],
}
"""Table layout and brush drop of the recorded states."""

BANK_SETTINGS = BankSettings(
    brush_radius=scene.BRUSH_RADIUS,
    jar_inner_radius=scene.JAR_INNER_RADIUS,
    palette_top=scene.PALETTE_SIZE[2] + scene.PAINT_SIZE[1],
    hold_angle=GRIP_HOLD_ANGLE,
    closed_angle=GRIPPER_CLOSED,
    ready_pose=tuple(scene.READY_JOINT_POS[name] for name in scene.ARM_JOINTS),
)
"""Ranges of the recorded candidate states."""

##
# Curriculum
##

CURRICULUM = {
    "threshold": {"grasp": 0.7, "carry": 0.5, "stow": 0.7},
    "step": 0.05,
    "window": 512,
    "initial_level": 0.0,
    "initial_share": 0.8,
}
"""Share of the first bank at the start, and success rate of each maneuver over ``window`` finished episodes raising
its level by ``step``."""

##
# Rewards
##

TARGET_WEIGHT = 1.0
"""Weight of the target reward."""

REACH_WEIGHT = 0.5
"""Weight of the grasp reward."""

TARGET_STD = 0.1
"""Distance scale of the target reward [m]."""

REACH_STD = 0.04
"""Distance scale of the grasp reward [m]."""

PRECISION_WEIGHT = 1.0
"""Weight of the target precision reward."""

PRECISION_SCALE = 1.0
"""Scale of the target precision reward, in success radii."""

PROGRESS_WEIGHT = 2.0
"""Weight of the progress reward."""

##
# Maneuver sampling
##

EXPERT_RETURNS = {"grasp": 20.12, "carry": 26.61, "stow": 20.07}
"""Least reference return of each maneuver in DRATS: mean return of its successful episodes, banks in equal shares,
under the v2.2 rewards."""

DRATS = {
    "temperature": 0.2,
    "step": 0.1,
    "floor": 1.0 / (4 * len(MANEUVER_BANKS)),
    "window": 1024,
    "references": EXPERT_RETURNS,
}
"""DRATS draw of the maneuvers: inverse temperature, mirror-ascent step, least probability, finished episodes per
update, least reference return of each maneuver."""


##
# Mission
##

SHEET_POINT_HEIGHT = (0.03, 0.06)
"""Range of the tip height above the table of the mission's point over the sheet [m]."""

MISSION = [
    MissionStepCfg(name="grasp", maneuver="grasp"),
    MissionStepCfg(name="to_paint", maneuver="carry", targets=["above_paint"]),
    MissionStepCfg(name="dip", maneuver="carry", targets=["paint", "above_paint"]),
    MissionStepCfg(name="to_sheet", maneuver="carry", targets=["sheet"], tip_height=SHEET_POINT_HEIGHT),
    MissionStepCfg(name="to_jar", maneuver="carry", targets=["jar"]),
    MissionStepCfg(name="stow", maneuver="stow"),
]
"""Test mission: grasp the brush, carry it above the paint, dip it, carry it a little above the sheet, then above
the jar, and stow it."""


@configclass
class ManeuverCommandsCfg:
    """Targets of the brush top and tip."""

    maneuver = ManeuverCommandCfg(
        maneuvers=MISSING,
        geometry=GEOMETRY,
        arm_joints=list(scene.ARM_JOINTS),
        finger_sensors=FINGER_SENSORS,
        success_radius=SUCCESS_RADIUS,
        sheet_size=scene.SHEET_SIZE[:2],
        palette_size=scene.PALETTE_SIZE[:2],
        jar_radius=scene.JAR_RADIUS,
        carry_tip_height=(0.03, 0.15),
        near_start_banks=["carry/held_near_target"],
        free_hand_banks=["carry/jar_hand_anywhere"],
        paint_banks=["carry/held_above_paint"],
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
    """Actor observations (28), asymmetric critic observations (38), and the advantage group (4)."""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations of the actor, as the real robot reads them."""

        target_offset = ObsTerm(func=observations.target_offset)
        brush_hold = ObsTerm(func=observations.brush_hold)
        arm_pos = ObsTerm(func=observations.arm_pos)
        jar_pos = ObsTerm(func=observations.jar_pos)
        joint_pos = ObsTerm(
            func=observations.joint_pos, params={"asset_cfg": SceneEntityCfg("robot", joint_names=PROPRIO_JOINTS)}
        )
        maneuver = ObsTerm(func=observations.maneuver)
        arm_vel = ObsTerm(func=observations.arm_vel)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    @configclass
    class CriticCfg(PolicyCfg):
        """Observations of the actor as simulated, plus simulation-only quantities."""

        target_offset = ObsTerm(func=observations.target_offset, params={"sensed": False})
        arm_pos = ObsTerm(func=observations.arm_pos, params={"sensed": False})
        jar_pos = ObsTerm(func=observations.jar_pos, params={"sensed": False})
        joint_pos = ObsTerm(
            func=observations.joint_pos,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=PROPRIO_JOINTS), "sensed": False},
        )
        arm_vel = ObsTerm(func=observations.arm_vel, params={"sensed": False})
        brush_vel = ObsTerm(func=observations.brush_vel)
        finger_forces = ObsTerm(func=observations.finger_forces)
        brush_mass = ObsTerm(func=observations.body_mass)
        brush_friction = ObsTerm(func=observations.body_friction)

    @configclass
    class BalanceCfg(ObsGroup):
        """Advantage group of each environment, read by the learning algorithm, fed to no network."""

        advantage_group = ObsTerm(func=observations.advantage_group)

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()
    balance: BalanceCfg = BalanceCfg()


@configclass
class DomainParamsCfg(ObsGroup):
    """Privileged vector of the domain randomization, read by the critic."""

    params = ObsTerm(func=observations.domain_params)

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True


@configclass
class RmaParamsCfg(DomainParamsCfg):
    """Columns of the privileged vector read by RMA's extrinsics encoder."""

    params = ObsTerm(func=observations.domain_params, params={"columns": RMA_COLUMNS})


@configclass
class RmaHistoryCfg(ObsGroup):
    """Last ``RMA_HISTORY`` proprioceptive frames, oldest first, flattened time-major: shape (N, steps x frame)."""

    frame = ObsTerm(
        func=observations.proprio_frame, params={"asset_cfg": SceneEntityCfg("robot", joint_names=PROPRIO_JOINTS)}
    )

    def __post_init__(self):
        self.enable_corruption = False
        self.concatenate_terms = True
        self.history_length = RMA_HISTORY
        self.flatten_history_dim = True
        self.history_order = "time"


@configclass
class ManeuverRmaObservationsCfg(ManeuverObservationsCfg):
    """Observations of policy A plus the groups of RMA."""

    dr_params: DomainParamsCfg = DomainParamsCfg()
    rma_params: RmaParamsCfg = RmaParamsCfg()
    rma_history: RmaHistoryCfg = RmaHistoryCfg()


@configclass
class ManeuverRewardsCfg:
    """Same terms and weights for every maneuver; only carry and stow end on a drop, only stow asks for a release."""

    target_dist = RewTerm(func=rewards.target_dist, weight=TARGET_WEIGHT, params={"std": TARGET_STD})
    reach = RewTerm(func=rewards.reach, weight=REACH_WEIGHT, params={"std": REACH_STD})
    target_precision = RewTerm(
        func=rewards.target_precision, weight=PRECISION_WEIGHT, params={"scale": PRECISION_SCALE}
    )
    progress = RewTerm(func=rewards.progress, weight=PROGRESS_WEIGHT)
    action_rate = RewTerm(func=envs_mdp.action_rate_l2, weight=-1e-2)
    joint_vel = RewTerm(
        func=envs_mdp.joint_vel_l2,
        weight=-1e-1,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(scene.ARM_JOINTS))},
    )
    gripper_switch = RewTerm(func=rewards.gripper_switch, weight=-0.2)
    release = RewTerm(func=rewards.release, weight=10.0)
    dropped = RewTerm(func=envs_mdp.is_terminated_term, weight=-50.0, params={"term_keys": "brush_dropped"})


@configclass
class ManeuverTerminationsCfg:
    """Episode ends: time out, joint velocities beyond the solver limit, or brush dropped before its release."""

    time_out = DoneTerm(func=envs_mdp.time_out, time_out=True)
    abnormal_robot = DoneTerm(
        func=lift_mdp.abnormal_robot_state,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(scene.ARM_JOINTS))},
    )
    brush_dropped = DoneTerm(func=terminations.brush_dropped, params={"maneuvers": ["carry", "stow"]})


@configclass
class ManeuverEventCfg:
    """Domain randomization (plant at startup, the episode first at every reset), the brush's added inertia, and the
    banked starts, maneuver drawn first."""

    domain_randomization = EventTerm(
        func=dr_randomizer.DomainRandomizer,
        mode="startup",
        params={
            "robot": "robot",
            "brush": "object",
            "joints": PROPRIO_JOINTS,
            "calibrated_joints": list(scene.ARM_JOINTS),
            "jaw_bodies": [scene.FIXED_JAW, scene.MOVING_JAW],
            "tuft_shape": TUFT_SHAPE,
        },
    )
    domain_randomization_episode = EventTerm(func=dr_randomizer.draw_episode, mode="reset")
    # after the mass draw, which rescales the whole inertia tensor
    object_physics_inertia = EventTerm(
        func=events.add_inertia,
        mode="startup",
        params={"asset_cfg": SceneEntityCfg("object"), "diagonal": BRUSH_ADDED_INERTIA},
    )

    reset_from_banks = EventTerm(
        func="isaacbrush.mdp.reset_banks:MultiResetManager",
        mode="reset",
        params={"bank_dir": str(RESET_BANK_DIR), "maneuvers": MISSING},
    )


@configclass
class BrushManeuverEnvCfg(ManagerBasedRLEnvCfg):
    """Shared settings of the brush tasks; the maneuvers of a task and their banks are set by its subclass."""

    scene: BrushSceneCfg = BrushSceneCfg(num_envs=1024, env_spacing=2.0, replicate_physics=True)
    observations: ManeuverObservationsCfg = ManeuverObservationsCfg()
    actions: ManeuverActionsCfg = ManeuverActionsCfg()
    commands: ManeuverCommandsCfg = ManeuverCommandsCfg()
    rewards: ManeuverRewardsCfg = ManeuverRewardsCfg()
    terminations: ManeuverTerminationsCfg = ManeuverTerminationsCfg()
    events: ManeuverEventCfg = ManeuverEventCfg()

    maneuvers: dict[str, list[str]] = MISSING
    """Maneuvers of the task and their reset banks (the files of the maneuver's folder), from the nearest to the
    farthest from the goal; equal probabilities at full curriculum level."""

    drats: dict | None = None
    """DRATS draw of the maneuvers, see :data:`DRATS`; ``None`` draws them with equal probabilities."""

    dr: dict = PLANT_DR
    """Domain-randomization profile and its overrides (``isaacbrush.dr.config``)."""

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

        self.commands.maneuver.maneuvers = list(self.maneuvers)
        self.events.reset_from_banks.params["maneuvers"] = {name: list(banks) for name, banks in self.maneuvers.items()}
        self.events.reset_from_banks.params["curriculum"] = {**CURRICULUM, "threshold": dict(CURRICULUM["threshold"])}
        self.events.reset_from_banks.params["drats"] = dict(self.drats) if self.drats else None

    def play_mode(self):
        super().play_mode()
        self.scene.num_envs = 16
        self.commands.maneuver.debug_vis = True
        self.events.reset_from_banks.params["curriculum"] = None
        self.events.reset_from_banks.params["drats"] = None


@configclass
class BrushEnvCfg(BrushManeuverEnvCfg):
    """Policy A: grasp, carry and stow with one policy, the maneuver of each episode drawn by DRATS."""

    maneuvers: dict[str, list[str]] = MANEUVER_BANKS
    drats: dict | None = DRATS

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4096


@configclass
class BrushGraspEnvCfg(BrushManeuverEnvCfg):
    """Grasp the brush standing in its jar: bring the hand to the standard grasp and close the jaws."""

    maneuvers: dict[str, list[str]] = {"grasp": MANEUVER_BANKS["grasp"]}


@configclass
class BrushCarryEnvCfg(BrushManeuverEnvCfg):
    """Carry the held brush to tip positions B above the sheet, the palette or the jar, the axis near vertical.

    A share of the episodes starts with an empty hand, which is carried to the pose it would hold the brush in.
    Another share starts above the paint and dips the brush: tip pressed in the paint dab, then lifted above it.
    """

    maneuvers: dict[str, list[str]] = {"carry": MANEUVER_BANKS["carry"]}


@configclass
class BrushStowEnvCfg(BrushManeuverEnvCfg):
    """Stow the held brush in its jar, tip down, and let go of it softly."""

    maneuvers: dict[str, list[str]] = {"stow": MANEUVER_BANKS["stow"]}


@configclass
class BrushMissionEnvCfg(BrushManeuverEnvCfg):
    """Play the steps of a mission in a row, without reset, each started once the previous one succeeds; the episode
    starts from the banks of the first step's maneuver and succeeds with its last step."""

    mission: list[MissionStepCfg] = MISSION
    """Steps of the mission, see :data:`MISSION`."""

    maneuvers: dict[str, list[str]] = {MISSION[0].maneuver: MANEUVER_BANKS[MISSION[0].maneuver]}

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = len(self.mission) * EPISODE_LENGTH
        played = {step.maneuver for step in self.mission}
        self.commands.maneuver.maneuvers = [name for name in MANEUVERS if name in played]
        self.commands.maneuver.mission = list(self.mission)
        self.events.reset_from_banks.params["curriculum"] = None


##
# RMA variants
##


@configclass
class BrushRmaEnvCfg(BrushEnvCfg):
    """Policy A on every maneuver, whole domain randomization, RMA's groups."""

    observations: ManeuverRmaObservationsCfg = ManeuverRmaObservationsCfg()
    dr: dict = RMA_DR


@configclass
class BrushGraspRmaEnvCfg(BrushGraspEnvCfg):
    observations: ManeuverRmaObservationsCfg = ManeuverRmaObservationsCfg()
    dr: dict = RMA_DR


@configclass
class BrushCarryRmaEnvCfg(BrushCarryEnvCfg):
    observations: ManeuverRmaObservationsCfg = ManeuverRmaObservationsCfg()
    dr: dict = RMA_DR


@configclass
class BrushStowRmaEnvCfg(BrushStowEnvCfg):
    observations: ManeuverRmaObservationsCfg = ManeuverRmaObservationsCfg()
    dr: dict = RMA_DR


@configclass
class BrushMissionRmaEnvCfg(BrushMissionEnvCfg):
    observations: ManeuverRmaObservationsCfg = ManeuverRmaObservationsCfg()
    dr: dict = RMA_DR
