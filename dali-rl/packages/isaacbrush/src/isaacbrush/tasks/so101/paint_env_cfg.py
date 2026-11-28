"""SO-101 paint task of policy B: bring the canvas of a window of the sheet to a target, brush in hand and loaded.

The task shares the brush world of ``leo.brush.scene`` and the action of policy A (arm joint position target
increments and a binary gripper). Its command is a window of the sheet and the coverage to reach in it; its
observations, rewards and lost-brush termination are those of the paint model, which the agent also receives to
imagine with. Episodes start from recorded instants of the reference paintings of a library.
"""

from pathlib import Path

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.envs import mdp as envs_mdp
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

from ...mdp import events, paint
from ...mdp.paint_cfg import PaintCommandCfg, PaintModelCfg, StrokeCfg
from .maneuver_env_cfg import (
    ARM_ACTION_SCALE,
    CONTROL_DECIMATION,
    GEOMETRY,
    ManeuverActionsCfg,
    ManeuverEventCfg,
)

LIBRARY_DIR = Path(__file__).resolve().parents[6] / "outputs" / "politic_b" / "paint_library"
"""Directory holding the libraries of reference paintings."""

LIBRARY = "default"
"""Library the episodes start from, the name of its file."""

PHYSICS_DT = 1 / 120
"""Physics step [s]."""

EPISODE_LENGTH = 20.0
"""Episode duration [s]."""

BRUSH_MASS_SCALE = (0.5, 1.5)
"""Range of the factor drawn at startup on the brush mass."""

TUFT_SHAPE = 0
"""Index of the tuft among the collision shapes of the brush."""

TUFT_FRICTION = (0.2, 0.4)
"""Range of the friction coefficient of the loaded tuft, drawn at startup."""

SHEET_SHIFT = 0.001
"""Largest change of the sheet surface height drawn per episode, up or down [m]."""

START_SHARES = (0.4, 0.6)
"""Share of the episodes starting at the beginning of a reference execution, and at any instant of it."""

FAMILY_SAMPLING = {"uniform": 0.5, "focus": 0.4, "memory": 0.1, "temperature": 0.1, "momentum": 0.9, "window": 1024}
"""Draw of the families of paintings: parts of the fixed shares, of the softmax of the family fidelities and of the
previous probabilities; temperature of the softmax; momentum of the running fidelity; finished episodes per update."""

REWARD_WEIGHTS = {
    "canvas": 10.0,
    "reach": 3.0,
    "rest": 0.02,
    "over_press": -0.1,
    "action_rate": -0.01,
    "brush_lost": -10.0,
}
"""Weight of each reward term of the paint model."""

SUCCESS_FIDELITY = 0.5
"""Fidelity a successful episode ends above."""

SUCCESS_EXCESS = 0.45
"""Share of the target laid in excess a successful episode ends under."""

MODEL = PaintModelCfg(
    geometry=GEOMETRY,
    arm_action_scale=ARM_ACTION_SCALE,
    step_dt=CONTROL_DECIMATION * PHYSICS_DT,
    weights=REWARD_WEIGHTS,
    success_fidelity=SUCCESS_FIDELITY,
    success_excess=SUCCESS_EXCESS,
)
"""Paint mission shared by the environment and the agent."""

STROKES = StrokeCfg()
"""Draw of the reference paintings."""

STRAIGHT_STROKES = StrokeCfg(strokes=(1.0, 0.0, 0.0), shapes=("segment",), profiles=("constant",))
"""Draw of the reference paintings of ``Leo-Paint-Straight-SO101``: one straight stroke of constant depth."""

STROKE_PRESETS = {"default": STROKES, "straight": STRAIGHT_STROKES}
"""Draws of reference paintings by name; a library recorded with a draw is named after it."""

STRAIGHT_LIBRARY = "straight"
"""Library the episodes of ``Leo-Paint-Straight-SO101`` start from."""

GROUPS = ("fovea", "periphery", "policy", "state", "context")
"""Observation groups of the paint model."""


@configclass
class PaintCommandsCfg:
    """Window, target and canvas."""

    paint = PaintCommandCfg(
        model=MODEL,
        geometry=GEOMETRY,
        jaw_bodies=[scene.FIXED_JAW, scene.MOVING_JAW],
        arm_joints=list(scene.ARM_JOINTS),
        gripper_joint=scene.GRIPPER_JOINT,
        sheet_size=scene.SHEET_SIZE,
        palette_size=scene.PALETTE_SIZE[:2],
        jar_radius=scene.JAR_RADIUS,
    )


def _group(name: str) -> ObsGroup:
    """Observation group holding one group of the paint model."""

    @configclass
    class GroupCfg(ObsGroup):
        value = ObsTerm(func=paint.observation, params={"group": name})

        def __post_init__(self):
            self.enable_corruption = False
            self.concatenate_terms = True

    return GroupCfg()


@configclass
class PaintObservationsCfg:
    """Actor groups ``fovea``, ``periphery`` and ``policy``; ``state`` and ``context`` for the critic and the
    dynamics."""

    fovea: ObsGroup = _group("fovea")
    periphery: ObsGroup = _group("periphery")
    policy: ObsGroup = _group("policy")
    state: ObsGroup = _group("state")
    context: ObsGroup = _group("context")


@configclass
class PaintRewardsCfg:
    """Reward terms of the paint model; the lost brush is paid on the termination itself."""

    canvas = RewTerm(func=paint.reward, weight=REWARD_WEIGHTS["canvas"], params={"term": "canvas"})
    reach = RewTerm(func=paint.reward, weight=REWARD_WEIGHTS["reach"], params={"term": "reach"})
    rest = RewTerm(func=paint.reward, weight=REWARD_WEIGHTS["rest"], params={"term": "rest"})
    over_press = RewTerm(func=paint.reward, weight=REWARD_WEIGHTS["over_press"], params={"term": "over_press"})
    action_rate = RewTerm(func=paint.reward, weight=REWARD_WEIGHTS["action_rate"], params={"term": "action_rate"})
    brush_lost = RewTerm(
        func=envs_mdp.is_terminated_term, weight=REWARD_WEIGHTS["brush_lost"], params={"term_keys": "brush_lost"}
    )


@configclass
class PaintTerminationsCfg:
    """Episode ends: time out, brush lost, joint velocities beyond the solver limit."""

    time_out = DoneTerm(func=envs_mdp.time_out, time_out=True)
    brush_lost = DoneTerm(func=paint.brush_lost)
    abnormal_robot = DoneTerm(
        func=lift_mdp.abnormal_robot_state,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=list(scene.ARM_JOINTS))},
    )


@configclass
class PaintEventCfg(ManeuverEventCfg):
    """Physics randomization of the brush tasks with a narrower brush mass and a loaded tuft, and the starts of the
    library."""

    reset_from_banks = None

    # after the material randomization of the brush, which draws every shape
    tuft_friction = EventTerm(
        func=events.randomize_shape_friction,
        mode="startup",
        params={"shape": TUFT_SHAPE, "friction_range": TUFT_FRICTION},
    )

    reset_from_library = EventTerm(
        func="isaacbrush.mdp.paint_library:LibraryReset",
        mode="reset",
        params={
            "path": str(LIBRARY_DIR / f"{LIBRARY}.pt"),
            "start_shares": START_SHARES,
            "sampling": FAMILY_SAMPLING,
            "sheet_shift": SHEET_SHIFT,
        },
    )

    def __post_init__(self):
        self.object_scale_mass.params["mass_distribution_params"] = list(BRUSH_MASS_SCALE)


@configclass
class PaintEnvCfg(ManagerBasedRLEnvCfg):
    """Policy B: paint the target of a window of the sheet with the held brush."""

    scene: BrushSceneCfg = BrushSceneCfg(num_envs=1024, env_spacing=2.0, replicate_physics=True)
    observations: PaintObservationsCfg = PaintObservationsCfg()
    actions: ManeuverActionsCfg = ManeuverActionsCfg()
    commands: PaintCommandsCfg = PaintCommandsCfg()
    rewards: PaintRewardsCfg = PaintRewardsCfg()
    terminations: PaintTerminationsCfg = PaintTerminationsCfg()
    events: PaintEventCfg = PaintEventCfg()

    def __post_init__(self):
        self.decimation = CONTROL_DECIMATION
        self.episode_length_s = EPISODE_LENGTH
        self.is_finite_horizon = False

        self.sim.dt = PHYSICS_DT
        self.sim.render_interval = self.decimation
        self.sim.physics = lift.PhysicsCfg()
        for physics in (self.sim.physics.default, self.sim.physics.newton_mjwarp):
            physics.solver_cfg.cone = scene.FRICTION_CONE
            physics.solver_cfg.impratio = scene.FRICTION_IMPRATIO
        self.sim.default_visualizer_cfg = VisualizerCfg(eye=(1.2, -1.2, 0.8), lookat=(0.25, 0.0, 0.3))

    def play_mode(self):
        super().play_mode()
        self.scene.num_envs = 16
        self.commands.paint.debug_vis = True


@configclass
class PaintStraightEnvCfg(PaintEnvCfg):
    """Policy B on one straight stroke of constant depth, the first training of the loop."""

    def __post_init__(self):
        super().__post_init__()
        self.events.reset_from_library.params["path"] = str(LIBRARY_DIR / f"{STRAIGHT_LIBRARY}.pt")
