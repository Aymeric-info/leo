"""SO-101 paint mission: policies A and B in one environment, without reset, driven from outside.

The environment holds the maneuver command of policy A and the paint command of policy B together. Policy A reads the
observation groups ``policy`` and ``critic`` of the environment; policy B reads the groups of the paint model, from the
paint command. Neither command changes on its own during the episode: the caller starts each maneuver
(``ManeuverCommand.set_maneuver``) and each painting (``PaintCommand.set_episode``). The canvas covers the whole sheet
and keeps the paint laid since the start of the episode. Episodes start from the reset banks of grasp and last long
enough for a whole mission; there are no rewards and no failure terminations.
"""

from isaaclab.envs import mdp as envs_mdp
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

from leo.brush.canvas import CanvasCfg

from ...mdp.maneuver_cfg import MANEUVERS
from .maneuver_env_cfg import MANEUVER_BANKS, BrushManeuverEnvCfg, ManeuverCommandsCfg
from .paint_env_cfg import MODEL, PaintCommandsCfg

SHEET_PIXELS = 288
"""Pixels along each side of the canvas, a square centered on the sheet [1 mm pixels]."""

PERIPHERY_BLOCKS = 16
"""Blocks along each side of the global view of policy B, as on its training window."""

MISSION_LENGTH = 3600.0
"""Episode duration, longer than any mission [s]."""

SHEET_MODEL = MODEL.replace(canvas=CanvasCfg(size=SHEET_PIXELS), periphery_block=SHEET_PIXELS // PERIPHERY_BLOCKS)
"""Paint model on the whole sheet."""


@configclass
class PaintMissionCommandsCfg:
    """Targets of policy A and canvas of policy B."""

    maneuver = ManeuverCommandsCfg().maneuver.replace(maneuvers=list(MANEUVERS))
    paint = PaintCommandsCfg().paint.replace(model=SHEET_MODEL)


@configclass
class PaintMissionRewardsCfg:
    """No reward: the task is played, not trained."""


@configclass
class PaintMissionTerminationsCfg:
    """The episode only ends on time out."""

    time_out = DoneTerm(func=envs_mdp.time_out, time_out=True)


@configclass
class PaintMissionEnvCfg(BrushManeuverEnvCfg):
    """Policies A and B on the same brush, sheet and canvas, the mission played by an outside orchestrator."""

    commands: PaintMissionCommandsCfg = PaintMissionCommandsCfg()
    rewards: PaintMissionRewardsCfg = PaintMissionRewardsCfg()
    terminations: PaintMissionTerminationsCfg = PaintMissionTerminationsCfg()

    maneuvers: dict[str, list[str]] = {"grasp": MANEUVER_BANKS["grasp"]}

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4
        self.episode_length_s = MISSION_LENGTH
        self.commands.maneuver.maneuvers = list(MANEUVERS)
        self.events.reset_from_banks.params["curriculum"] = None
