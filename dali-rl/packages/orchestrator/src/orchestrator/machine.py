"""State machine of the orchestrator: which policy runs, with which command, and when it hands over.

The mission paints the planner's canvases C_1 ... C_N in order, dipping the brush in the black paint before each:

    grasp -> [to_paint -> dip -> lift -> to_sheet -> paint(k)] x N -> to_jar -> stow -> release

Every state but ``paint`` and the scripted ones is played by policy A (maneuver and targets of the brush top and tip); ``paint(k)`` is played
by policy B, which brings the current canvas toward C_k. Each control step the machine reads the observed state, feeds
the switch criterion of the running state (``orchestrator.guard``) and returns the command to play. Targets are fixed
when a state is entered. A failed policy A state is played again up to ``retries`` times, then the mission aborts; a
failed ``paint`` is followed by ``raise``, which lifts the brush off the sheet, and the mission goes on. ``to_sheet``
brings the brush over the place where most of the paint of the next canvas still lacks. ``stow`` ends once the tip
is at the bottom of the jar, held or not, as policy A learned it; ``release`` then opens the gripper by script and
ends once the brush is let go.

A brush that looks lost for ``lost_steps`` consecutive steps while it should be held (let go; or, in ``to_sheet`` and
``paint``, turned in the hand away from the standard grasp) starts a recovery within a cycle: a brush still held is lifted off the sheet, carried
over the jar, stowed, released and grasped again, a brush let go is grasped again, then the cycle of the canvas is played again
from the canvas as it is. At most ``recoveries`` per mission; a brush lost outside the cycles, or once they are spent,
aborts the mission.

The demo of policy A plays its whole experience without reset and without policy B:

    grasp -> to_paint -> dip -> lift -> to_point -> to_jar -> stow -> release -> home

``to_point`` carries the brush to a point drawn at random above the sheet, and ``home`` brings the arm joints back to
their parking pose by a scripted move, not by a policy.
"""

from __future__ import annotations

import math
import random
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

from orchestrator.config import OrchestratorCfg
from orchestrator.guard import Guard, Outcome

Vec3 = tuple[float, float, float]

# maneuver of policy A playing each state; states absent here are played by policy B or scripted
MANEUVERS = {
    "grasp": "grasp",
    "to_paint": "carry",
    "dip": "carry",
    "lift": "carry",
    "to_sheet": "carry",
    "to_point": "carry",
    "raise": "carry",
    "to_jar": "carry",
    "stow": "stow",
}
# states played by a scripted move
SCRIPTED = ("release", "home")
# states that paint one canvas, in order
CYCLE = ("to_paint", "dip", "lift", "to_sheet", "paint")
# states that end when both brush points reach their targets
CARRY_STATES = ("to_paint", "lift", "to_sheet", "to_point", "raise", "to_jar")
# states during which the brush must stay near the standard grasp
GAP_STATES = ("to_sheet", "paint")
# states during which the brush must stay in the hand
HELD_STATES = (*CARRY_STATES, "dip", "paint")


@dataclass(frozen=True)
class Observed:
    """State of the arm, brush, scene and canvas read at a control step; positions in the base frame [m]."""

    tip: Vec3
    """Brush tip."""
    top: Vec3
    """Brush top."""
    held: bool
    """Brush held by the jaws."""
    grasp_gap: float
    """Mean gap of the brush top and tip to their standard grasp position in the current hand [m]."""
    paint: Vec3
    """Center of the paint on its top surface."""
    sheet: Vec3
    """Center of the sheet on its surface."""
    jar_opening: Vec3
    """Center of the jar opening."""
    jar_bottom: Vec3
    """Center of the jar inner bottom."""
    canvas_error: float
    """Canvas error of the running ``paint`` state toward its canvas; any value in other states."""
    work: tuple[Vec3, ...]
    """Per canvas C_k, the point of the sheet surface over which most of its paint still lacks, the sheet center when
    none does."""
    joints: tuple[float, ...]
    """Arm joint positions [rad]."""
    ready: tuple[float, ...]
    """Parking pose of the arm joints, in the order of ``joints`` [rad]."""


@dataclass(frozen=True)
class Command:
    """What to play at a control step."""

    state: str
    """Running state."""
    policy: str
    """``"a"``, ``"b"``, or ``"script"`` for a scripted move."""
    maneuver: str | None
    """Maneuver of policy A: ``grasp``, ``carry`` or ``stow``; ``None`` for policy B and scripted moves."""
    tip: Vec3 | None
    """Tip target of policy A; ``None`` for ``grasp`` (the standard grasp in the hand), policy B and scripted
    moves."""
    top: Vec3 | None
    """Top target of policy A, at a brush length straight above the tip target; ``None`` as ``tip``."""
    canvas: int | None
    """Index k, from 0, of the canvas C_k the state works toward: the one policy B paints toward, or the one
    ``to_sheet`` brings the brush over; ``None`` otherwise."""
    entered: bool
    """First control step of the state: policy B starts its episode, policy A its target."""


@dataclass(frozen=True)
class Transition:
    """End of a state, as logged by the machine."""

    state: str
    canvas: int | None
    outcome: str
    """``Outcome`` value, or ``"lost"``."""
    steps: int
    """Control steps the state lasted."""
    error: float
    """Error to the goal at its last step; for ``lost``, the gap of the brush to the standard grasp [m]."""


def plan(num_canvases: int) -> list[tuple[str, int | None]]:
    """States of a mission painting ``num_canvases`` canvases, each with the index of the canvas whose cycle it belongs
    to (``None`` outside the cycles)."""
    states: list[tuple[str, int | None]] = [("grasp", None)]
    for canvas in range(num_canvases):
        states += [(name, canvas) for name in CYCLE]
    return states + [("to_jar", None), ("stow", None), ("release", None)]


def demo_plan() -> list[tuple[str, int | None]]:
    """States of the demo of policy A: grasp, dip, carry above the sheet, stow, then back to the parking pose."""
    names = ("grasp", "to_paint", "dip", "lift", "to_point", "to_jar", "stow", "release", "home")
    return [(name, None) for name in names]


def recovery(state: str, canvas: int, held: bool) -> list[tuple[str, int]]:
    """States that bring a brush lost in ``state`` of the cycle of ``canvas`` back to the standard grasp, then play
    that cycle again: lift it off the sheet, stow and release it and grasp it again when still held; grasp it again
    otherwise."""
    states = [("raise", canvas)] if state == "paint" and held else []
    states += [("to_jar", canvas), ("stow", canvas), ("release", canvas)] if held else []
    return states + [("grasp", canvas)] + [(name, canvas) for name in CYCLE]


def _offset(point: Vec3, height: float) -> Vec3:
    """Point moved up by ``height``."""
    return (point[0], point[1], point[2] + height)


class Orchestrator:
    """Runs the states of a mission, one control step at a time."""

    def __init__(self, states: Sequence[tuple[str, int | None]], cfg: OrchestratorCfg | None = None, seed: int = 0):
        """
        Args:
            states: States to play with their canvas index, ``plan`` or ``demo_plan``.
            cfg: Orchestrator settings.
            seed: Seed of the points drawn by ``to_point``.
        """
        self.cfg = cfg or OrchestratorCfg()
        # states to play: name, canvas index, part of a recovery
        self.queue = deque((name, canvas, False) for name, canvas in states)
        # draws of the ``to_point`` targets
        self.rng = random.Random(seed)
        # ``running``, ``done`` or ``aborted``
        self.status = "running"
        # ended states, in order
        self.log: list[Transition] = []
        self.state: str | None = None
        self.canvas: int | None = None
        self.guard: Guard | None = None
        self.tip: Vec3 | None = None
        self.top: Vec3 | None = None
        # times the running state was played again after a failure
        self.retried = 0
        # consecutive steps the brush has looked lost
        self.slipped = 0
        # running state part of a recovery, and recoveries started
        self.recovering = False
        self.recoveries = 0

    def step(self, observed: Observed) -> Command | None:
        """Read the state after the last action and return the command to play; ``None`` once the mission is over."""
        if self.status != "running":
            return None
        if self.state is None:
            self._enter(*self.queue.popleft(), observed)
            return self._command(entered=True)
        # turned in the hand counts where policy B is about to play or plays, outside a recovery
        turned = self.state in GAP_STATES and not self.recovering and observed.grasp_gap > self.cfg.lost_gap
        slipped = not observed.held or turned
        self.slipped = self.slipped + 1 if self.state in HELD_STATES and slipped else 0
        if self.slipped >= self.cfg.lost_steps:
            self.log.append(Transition(self.state, self.canvas, "lost", self.guard.steps, observed.grasp_gap))
            if self.canvas is None or self.recoveries >= self.cfg.recoveries:
                self.status = "aborted"
                return None
            self.recoveries += 1
            self.slipped = 0
            # the rest of the cycle, and of a recovery under way, is played again after the recovery
            while self.queue and self.queue[0][1] == self.canvas:
                self.queue.popleft()
            states = recovery(self.state, self.canvas, observed.held)
            back = len(states) - len(CYCLE)
            items = [(name, canvas, index < back) for index, (name, canvas) in enumerate(states)]
            self.queue.extendleft(reversed(items))
            self._enter(*self.queue.popleft(), observed)
            return self._command(entered=True)
        error, ready = self._error(observed), self._ready(observed)
        outcome = self.guard.update(error, ready)
        if outcome is None:
            return self._command(entered=False)
        self._end(outcome.value, observed)
        if outcome is Outcome.FAILED:
            if self.state == "paint":
                self.queue.appendleft(("raise", self.canvas, False))
            elif self.retried < self.cfg.retries:
                self._enter(self.state, self.canvas, self.recovering, observed, retried=self.retried + 1)
                return self._command(entered=True)
            else:
                self.status = "aborted"
                return None
        if not self.queue:
            self.status = "done"
            return None
        self._enter(*self.queue.popleft(), observed)
        return self._command(entered=True)

    def _enter(self, state: str, canvas: int | None, recovering: bool, observed: Observed, retried: int = 0):
        """Start ``state``, part of a recovery or not, and fix its targets from the observed scene."""
        cfg = self.cfg
        self.state, self.canvas, self.recovering, self.retried = state, canvas, recovering, retried
        self.guard = Guard(cfg.guards[state])
        tips = {
            "to_paint": _offset(observed.paint, cfg.paint_height),
            "dip": _offset(observed.paint, -cfg.dip_depth),
            "lift": _offset(observed.paint, cfg.paint_height),
            "to_sheet": None if canvas is None else _offset(observed.work[canvas], cfg.sheet_height),
            "to_point": self._sheet_point(observed) if state == "to_point" else None,
            "raise": (observed.tip[0], observed.tip[1], observed.sheet[2] + cfg.raise_height),
            "to_jar": _offset(observed.jar_opening, cfg.jar_height),
            "stow": _offset(observed.jar_bottom, cfg.stow_height),
        }
        self.tip = tips.get(state)
        self.top = None if self.tip is None else _offset(self.tip, cfg.brush_length)

    def _sheet_point(self, observed: Observed) -> Vec3:
        """Tip target drawn at random above the sheet, around its center."""
        cfg = self.cfg
        x, y, z = observed.sheet
        return (
            x + self.rng.uniform(-cfg.point_spread[0], cfg.point_spread[0]),
            y + self.rng.uniform(-cfg.point_spread[1], cfg.point_spread[1]),
            z + self.rng.uniform(*cfg.point_heights),
        )

    def _error(self, observed: Observed) -> float:
        """Error of the running state to its goal: [m], [rad] for ``home``, or the canvas error for ``paint``."""
        state, cfg = self.state, self.cfg
        if state == "grasp":
            return observed.grasp_gap
        if state == "home":
            return max(abs(joint - ready) for joint, ready in zip(observed.joints, observed.ready, strict=True))
        if state == "paint":
            return observed.canvas_error
        if state == "stow":
            # distance from the tip to the region that counts as the bottom of the jar
            horizontal = max(math.dist(observed.tip[:2], observed.jar_bottom[:2]) - cfg.jar_inner_radius, 0.0)
            vertical = max(observed.tip[2] - observed.jar_bottom[2] - cfg.stow_floor_height, 0.0)
            return math.hypot(horizontal, vertical)
        if state == "release":
            return float(observed.held)
        if state == "dip":
            # distance from the tip to the region that counts as in the paint
            horizontal = max(math.dist(observed.tip[:2], observed.paint[:2]) - cfg.paint_radius, 0.0)
            depth = observed.paint[2] - observed.tip[2]
            vertical = max(cfg.dip_depths[0] - depth, depth - cfg.dip_depths[1], 0.0)
            return math.hypot(horizontal, vertical)
        return 0.5 * (math.dist(observed.tip, self.tip) + math.dist(observed.top, self.top))

    def _ready(self, observed: Observed) -> bool:
        """Hard conditions of the running state for handing over."""
        if self.state == "grasp":
            return observed.held
        if self.state == "paint":
            return observed.tip[2] - observed.sheet[2] >= self.cfg.raised_height
        if self.state == "release":
            return not observed.held
        return True

    def _end(self, outcome: str, observed: Observed):
        """Log the end of the running state."""
        error = self._error(observed)
        self.log.append(Transition(self.state, self.canvas, outcome, self.guard.steps, error))

    def _command(self, entered: bool) -> Command:
        """Command of the running state."""
        maneuver = MANEUVERS.get(self.state)
        policy = "a" if maneuver is not None else "script" if self.state in SCRIPTED else "b"
        return Command(
            state=self.state,
            policy=policy,
            maneuver=maneuver,
            tip=self.tip,
            top=self.top,
            canvas=self.canvas,
            entered=entered,
        )
