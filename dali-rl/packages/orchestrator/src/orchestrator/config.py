"""Configuration of the orchestrator: geometry of its targets and switch criterion of each state."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from orchestrator.guard import GuardCfg

# carry and stow tolerances [m], paint tolerances in canvas error, home tolerances [rad]
CARRY_GUARD = GuardCfg(strict=0.015, soft=0.03, hold=10, stall=20, progress=0.002, budget=160)

GUARDS: dict[str, GuardCfg] = {
    "grasp": GuardCfg(strict=0.015, soft=0.04, hold=10, stall=20, progress=0.002, budget=160),
    "to_paint": CARRY_GUARD,
    "dip": GuardCfg(strict=None, soft=0.004, stall=3, progress=0.001, budget=160),
    "lift": CARRY_GUARD,
    "to_sheet": CARRY_GUARD,
    "paint": GuardCfg(strict=None, soft=math.inf, stall=80, progress=0.005, budget=600),
    "raise": CARRY_GUARD,
    "to_jar": CARRY_GUARD,
    "stow": GuardCfg(strict=0.0, soft=0.01, hold=10, stall=20, progress=0.002, budget=160),
    "release": GuardCfg(strict=0.0, soft=0.0, hold=3, stall=20, progress=0.0, budget=20),
    "to_point": CARRY_GUARD,
    "home": GuardCfg(strict=0.05, soft=0.1, hold=5, stall=10, progress=0.005, budget=120),
}


@dataclass(frozen=True)
class OrchestratorCfg:
    """Targets and switch criteria of the orchestrator; positions in the base frame [m]."""

    drawing_width: float = 0.25
    """Longest side of the drawing on the sheet."""
    brush_length: float = 0.22
    """Distance from the top of the brush to its tip."""
    paint_height: float = 0.04
    """Tip height above the paint surface, before and after the dip."""
    dip_depth: float = 0.0035
    """Tip depth below the paint surface aimed at by the dip."""
    dip_depths: tuple[float, float] = (0.001, 0.006)
    """Tip depths below the paint surface that count as in the paint."""
    paint_radius: float = 0.012
    """Horizontal distance from the paint center that counts as in the paint."""
    sheet_height: float = 0.04
    """Tip height above the sheet where policy B takes over."""
    work_block: int = 32
    """Side of the square of the canvas whose lacking paint places the brush before policy B [pixel]."""
    work_stride: int = 8
    """Step between two such squares [pixel]."""
    raised_height: float = 0.02
    """Least tip height above the sheet for policy B to hand over."""
    raise_height: float = 0.05
    """Tip height above the sheet aimed at when lifting the brush after policy B."""
    jar_height: float = 0.04
    """Tip height above the jar opening before stowing."""
    stow_height: float = 0.003
    """Tip height above the jar bottom aimed at by the stow."""
    jar_inner_radius: float = 0.03
    """Horizontal distance from the jar axis within which the tip is in the jar."""
    stow_floor_height: float = 0.01
    """Tip height above the jar bottom under which a tip in the jar is at its bottom, the brush stowed."""
    point_spread: tuple[float, float] = (0.05, 0.08)
    """Largest offset along x and y from the sheet center of the point drawn by ``to_point``."""
    point_heights: tuple[float, float] = (0.04, 0.10)
    """Tip heights above the sheet between which ``to_point`` draws its point."""
    home_step: float = 0.04
    """Largest move of a joint target per control step in ``home`` [rad]."""
    lost_gap: float = 0.04
    """Mean gap of top and tip to the standard grasp beyond which the brush is lost."""
    lost_steps: int = 3
    """Consecutive steps the brush must look lost for a recovery to start."""
    recoveries: int = 3
    """Recoveries of a lost brush per mission."""
    retries: int = 1
    """Times a failed policy A state is played again before the mission aborts."""
    guards: dict[str, GuardCfg] = field(default_factory=lambda: dict(GUARDS))
    """Switch criterion of each state."""
