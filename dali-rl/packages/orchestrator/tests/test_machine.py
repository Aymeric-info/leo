"""Checks the orchestrator state machine against a synthetic world that follows its commands."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from orchestrator.config import OrchestratorCfg
from orchestrator.machine import HELD_STATES, Command, Observed, Orchestrator, demo_plan, plan

PAINT = (0.2, 0.25, 0.27)
SHEET = (0.28, 0.0, 0.257)
JAR_OPENING = (0.15, 0.25, 0.355)
JAR_BOTTOM = (0.15, 0.25, 0.26)
LENGTH = OrchestratorCfg().brush_length
# where the paint of each canvas still lacks
WORK = tuple((0.28, 0.02 * k, 0.257) for k in range(5))
# parking pose of the arm joints
READY = (0.0, -0.8, 1.1, -0.3, -1.5)


@dataclass
class World:
    """Arm and canvas that move a share of the way to the command each step, short of the target by ``miss``."""

    tip: tuple = (0.25, 0.25, 0.30)
    held: bool = False
    grasp_gap: float = 0.08
    canvas_error: float = 1.0
    miss: dict = field(default_factory=dict)
    # canvas error policy B stops improving at
    floor: float = 0.3
    # tip height above the sheet where policy B leaves the brush
    paint_height: float = 0.04
    lost_in: str | None = None
    flicker: int = 0
    # state in which the brush turns in the hand, the first time only
    pivot_in: str | None = None
    steps: int = 0
    joints: tuple = (0.5, 0.2, 0.4, 0.8, 0.0)

    def observe(self) -> Observed:
        top = (self.tip[0], self.tip[1], self.tip[2] + LENGTH)
        return Observed(
            self.tip, top, self.held, self.grasp_gap, PAINT, SHEET, JAR_OPENING, JAR_BOTTOM, self.canvas_error, WORK,
            self.joints, READY,
        )

    def play(self, command: Command):
        self.steps += 1
        if command.state == "release":
            self.held = False
            return
        if command.policy == "script":
            self.joints = tuple(j + max(min(r - j, 0.04), -0.04) for j, r in zip(self.joints, READY, strict=True))
            return
        if command.state == self.pivot_in:
            self.grasp_gap, self.pivot_in = 0.05, None
        if command.entered and command.state == "paint":
            self.canvas_error = 1.0
        if command.state == self.lost_in:
            # contact lost for good, or on one step out of ``flicker``
            self.held = self.flicker > 0 and self.steps % self.flicker != 0
            if not self.flicker:
                return
        elif self.flicker and command.state in HELD_STATES:
            self.held = True
        if command.maneuver == "grasp":
            self.grasp_gap = max(self.grasp_gap - 0.01, 0.005)
            self.held = self.grasp_gap < 0.02
        elif command.policy == "b":
            self.canvas_error = max(self.canvas_error - 0.02, self.floor)
            self.tip = (self.tip[0], self.tip[1], SHEET[2] + self.paint_height)
        else:
            miss = self.miss.get(command.state, 0.0)
            goal = (command.tip[0] + miss, command.tip[1], command.tip[2])
            self.tip = tuple(p + 0.3 * (g - p) for p, g in zip(self.tip, goal, strict=True))


def run(world: World, orchestrator: Orchestrator, max_steps: int = 20_000) -> list[Command]:
    commands = []
    for _ in range(max_steps):
        command = orchestrator.step(world.observe())
        if command is None:
            break
        commands.append(command)
        world.play(command)
    return commands


def states(orchestrator: Orchestrator) -> list[tuple[str, int | None]]:
    return [(transition.state, transition.canvas) for transition in orchestrator.log]


def test_mission_paints_every_canvas_in_order():
    orchestrator = Orchestrator(plan(5))
    run(World(), orchestrator)
    assert orchestrator.status == "done"
    assert states(orchestrator) == plan(5)
    outcomes = {transition.state: transition.outcome for transition in orchestrator.log}
    assert outcomes.pop("paint") == outcomes.pop("dip") == "stalled"
    assert set(outcomes.values()) == {"strict"}


def test_commands_of_each_policy():
    orchestrator = Orchestrator(plan(2))
    commands = run(World(), orchestrator)
    paint = [command for command in commands if command.state == "paint"]
    assert {command.policy for command in paint} == {"b"}
    assert [command.canvas for command in paint if command.entered] == [0, 1]
    assert all(command.tip is None and command.maneuver is None for command in paint)
    carry = [command for command in commands if command.state == "to_sheet"]
    assert {command.maneuver for command in carry} == {"carry"}
    assert carry[0].top == (carry[0].tip[0], carry[0].tip[1], carry[0].tip[2] + LENGTH)
    # the brush goes over the lacking paint of the canvas it is about to paint
    entered = [command for command in carry if command.entered]
    assert [command.tip[:2] for command in entered] == [WORK[0][:2], WORK[1][:2]]
    assert sum(command.entered for command in commands) == len(plan(2))


def test_sheet_approach_a_few_centimeters_off_hands_over():
    orchestrator = Orchestrator(plan(1))
    run(World(miss={"to_sheet": 0.025}), orchestrator)
    assert orchestrator.status == "done"
    to_sheet = next(transition for transition in orchestrator.log if transition.state == "to_sheet")
    assert to_sheet.outcome == "stalled"
    assert abs(to_sheet.error - 0.025) < 1e-3


def test_sheet_approach_too_far_off_retries_then_aborts():
    orchestrator = Orchestrator(plan(1))
    run(World(miss={"to_sheet": 0.05}), orchestrator)
    assert orchestrator.status == "aborted"
    assert [t.outcome for t in orchestrator.log if t.state == "to_sheet"] == ["failed", "failed"]


def test_brush_let_go_is_grasped_again_until_recoveries_run_out():
    orchestrator = Orchestrator(plan(2))
    run(World(lost_in="lift"), orchestrator)
    assert orchestrator.status == "aborted"
    lost = [index for index, t in enumerate(orchestrator.log) if t.outcome == "lost"]
    assert len(lost) == OrchestratorCfg().recoveries + 1
    assert all(orchestrator.log[index].state == "lift" for index in lost)
    assert orchestrator.log[lost[0]].steps == OrchestratorCfg().lost_steps - 1
    # a let-go brush is grasped again, then its cycle starts over
    after = [(t.state, t.canvas) for t in orchestrator.log[lost[0] + 1 : lost[1]]]
    assert after == [("grasp", 0), ("to_paint", 0), ("dip", 0)]


def test_brush_turned_in_the_hand_is_stowed_and_grasped_again():
    orchestrator = Orchestrator(plan(2))
    run(World(pivot_in="paint"), orchestrator)
    assert orchestrator.status == "done"
    names = [(t.state, t.canvas, t.outcome) for t in orchestrator.log]
    lost = names.index(("paint", 0, "lost"))
    assert [name for name, _, _ in names[lost + 1 : lost + 7]] == ["raise", "to_jar", "stow", "release", "grasp", "to_paint"]
    assert [canvas for name, canvas, _ in names if name == "paint"] == [0, 0, 1]


def test_brush_turned_while_carried_is_left_to_policy_a():
    orchestrator = Orchestrator(plan(1))
    run(World(pivot_in="lift"), orchestrator)
    assert "lost" not in [t.outcome for t in orchestrator.log if t.state == "lift"]


def test_contact_flicker_is_not_a_lost_brush():
    orchestrator = Orchestrator(plan(1))
    run(World(lost_in="lift", flicker=4), orchestrator)
    assert orchestrator.status == "done"


def test_paint_left_on_the_sheet_is_raised():
    cfg = OrchestratorCfg()
    guards = dict(cfg.guards, paint=replace(cfg.guards["paint"], budget=60))
    orchestrator = Orchestrator(plan(2), cfg=replace(cfg, guards=guards))
    run(World(paint_height=0.0), orchestrator)
    names = [state for state, _ in states(orchestrator)]
    assert names[names.index("paint") + 1] == "raise"
    assert names.count("paint") == 2
    assert orchestrator.status == "done"


def test_demo_plays_policy_a_then_parks_the_arm():
    orchestrator = Orchestrator(demo_plan(), seed=3)
    commands = run(World(), orchestrator)
    assert orchestrator.status == "done"
    assert states(orchestrator) == demo_plan()
    assert {command.policy for command in commands} == {"a", "script"}
    home = [command for command in commands if command.state == "home"]
    assert {command.policy for command in home} == {"script"}
    assert all(command.tip is None and command.maneuver is None for command in home)
    assert orchestrator.log[-1].error <= OrchestratorCfg().guards["home"].strict


def test_demo_point_is_drawn_above_the_sheet():
    cfg = OrchestratorCfg()
    points = set()
    for seed in range(5):
        orchestrator = Orchestrator(demo_plan(), seed=seed)
        commands = run(World(), orchestrator)
        tip = next(command.tip for command in commands if command.state == "to_point")
        assert abs(tip[0] - SHEET[0]) <= cfg.point_spread[0] and abs(tip[1] - SHEET[1]) <= cfg.point_spread[1]
        assert cfg.point_heights[0] <= tip[2] - SHEET[2] <= cfg.point_heights[1]
        points.add(tip)
    assert len(points) == 5


def test_brush_resting_against_the_jar_wall_is_stowed_then_released_by_script():
    # policy A leaves the tip at the bottom against the wall, 2.5 cm off the axis, and never opens the gripper
    orchestrator = Orchestrator(demo_plan(), seed=3)
    commands = run(World(miss={"stow": 0.025}), orchestrator)
    assert orchestrator.status == "done"
    outcomes = {transition.state: transition.outcome for transition in orchestrator.log}
    assert outcomes["stow"] == "strict" and outcomes["release"] == "strict"
    release = [command for command in commands if command.state == "release"]
    assert {command.policy for command in release} == {"script"} and release[0].maneuver is None


def test_stow_outside_the_jar_fails():
    orchestrator = Orchestrator(demo_plan(), seed=3)
    run(World(miss={"stow": 0.05}), orchestrator)
    assert orchestrator.status == "aborted"
    assert [t.outcome for t in orchestrator.log if t.state == "stow"] == ["failed", "failed"]
