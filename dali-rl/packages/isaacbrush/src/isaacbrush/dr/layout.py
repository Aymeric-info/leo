"""The privileged vector of domain randomization: ENV ‖ STATE, per environment, enabled groups only.

RMA's extrinsics encoder (``dali.rma``, mu), the critic of the RMA tasks and the dynamics of policy B read
`DomainRandomizer.params()`, shape (N, P): the ENV columns (the world around the arm) followed by the STATE columns
(the arm and its brush), in the order below, **keeping only the columns of the profile's enabled groups**. A disabled
group has no column at all, not even a zero one: P depends on the profile (`Layout.of`), a policy is tied to the
groups it was trained with, and enabling another group means retraining.

A group is a profile node with an ``enabled`` key (``env.camera``, ``state.servo``, ...). A column is present when any
of the groups it lists is on. A column holds ``(value - offset) / scale``, the value in the unit given, offset and
scale set so that the reference profile's draws fall within about [-1, 1].

ENV

    camera_bias     3   extrinsic error added to every point seen, base frame          env.camera        m, 0 / 0.005
    camera_latency  1   capture-to-observation delay                                   env.camera        s, 0.075 / 0.045

STATE

    brush_mass      1   brush mass / nominal                                           state.brush       1 / 0.5
    brush_friction  3   friction of the tuft, ferrule and handle shapes                state.brush,
                                                                                       state.tuft        0.6 / 0.3
    jaw_friction    2   mean friction of the shapes of the fixed, then moving jaw      state.contact     0.75 / 0.25
    stiffness       6   PD stiffness / nominal, arm joints then gripper                state.actuators   1 / 0.2
    damping         6   PD damping / nominal                                           state.actuators   1 / 0.2
    joint_friction  6   joint static friction / nominal (1 where the nominal is zero)  state.actuators   1 / 0.2
    viscous_friction 6  joint viscous friction / nominal (1 where the nominal is zero) state.actuators   1 / 0.2
    armature        6   armature / nominal (1 where the nominal is zero)               state.actuators   1 / 0.2
    servo_latency   1   delay of a new position target                                 state.servo       s, 0.0125 / 0.0125
    calibration     5   encoder zero offset of each arm joint, read = true + offset    state.servo       rad, 0 / 0.02

The randomizer's modules return their columns in these units under these names, only for their enabled groups;
`Layout.assemble` centres and scales them, in order.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True)
class Column:
    name: str
    width: int
    offset: float
    scale: float
    groups: tuple[str, ...]  # present when any of these groups is on


ENV_COLUMNS: tuple[Column, ...] = (
    Column("camera_bias", 3, 0.0, 0.005, ("env.camera",)),
    Column("camera_latency", 1, 0.075, 0.045, ("env.camera",)),
)

STATE_COLUMNS: tuple[Column, ...] = (
    Column("brush_mass", 1, 1.0, 0.5, ("state.brush",)),
    Column("brush_friction", 3, 0.6, 0.3, ("state.brush", "state.tuft")),
    Column("jaw_friction", 2, 0.75, 0.25, ("state.contact",)),
    Column("stiffness", 6, 1.0, 0.2, ("state.actuators",)),
    Column("damping", 6, 1.0, 0.2, ("state.actuators",)),
    Column("joint_friction", 6, 1.0, 0.2, ("state.actuators",)),
    Column("viscous_friction", 6, 1.0, 0.2, ("state.actuators",)),
    Column("armature", 6, 1.0, 0.2, ("state.actuators",)),
    Column("servo_latency", 1, 0.0125, 0.0125, ("state.servo",)),
    Column("calibration", 5, 0.0, 0.02, ("state.servo",)),
)


def groups(profile: dict) -> dict[str, bool]:
    """Every group of a profile (a node with an ``enabled`` key), by dotted path: whether it is on, i.e. its own
    ``enabled`` and its parents'."""
    out: dict[str, bool] = {}

    def walk(node: Any, path: str, parent_on: bool) -> None:
        if not isinstance(node, dict):
            return
        on = parent_on
        if "enabled" in node and path:
            on = parent_on and bool(node["enabled"])
            out[path] = on
        for key, value in node.items():
            walk(value, f"{path}.{key}" if path else key, on)

    walk(profile, "", True)
    return out


@dataclass(frozen=True)
class Layout:
    """The columns of a profile's enabled groups, ENV then STATE."""

    env: tuple[Column, ...]
    state: tuple[Column, ...]

    @classmethod
    def of(cls, profile: dict | None) -> Layout:
        """The layout of a merged profile (`Section.data`); empty without one."""
        if profile is None:
            return cls((), ())
        on = groups(profile)
        missing = {g for c in ENV_COLUMNS + STATE_COLUMNS for g in c.groups} - set(on)
        if missing:
            raise KeyError(f"domain-randomization layout: groups not in the profile: {sorted(missing)}")

        def keep(columns: tuple[Column, ...]) -> tuple[Column, ...]:
            return tuple(c for c in columns if any(on[g] for g in c.groups))

        return cls(keep(ENV_COLUMNS), keep(STATE_COLUMNS))

    @property
    def dim(self) -> int:
        return sum(c.width for c in self.env + self.state)

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(c.name for c in self.env + self.state)

    def offsets(self) -> dict[str, slice]:
        """Each column's slice within the vector."""
        out, at = {}, 0
        for c in self.env + self.state:
            out[c.name] = slice(at, at + c.width)
            at += c.width
        return out

    def indices(self, names: tuple[str, ...] | list[str]) -> list[int]:
        """Positions within the vector of the named columns that the layout holds, in layout order; a named column of
        a disabled group has none."""
        offsets = self.offsets()
        unknown = set(names) - {c.name for c in ENV_COLUMNS + STATE_COLUMNS}
        if unknown:
            raise KeyError(f"domain-randomization columns that do not exist: {sorted(unknown)}")
        return [i for name, where in offsets.items() if name in names for i in range(where.start, where.stop)]

    def assemble(self, values: dict[str, torch.Tensor], num: int, device) -> torch.Tensor:
        """``(num, dim)``: each named value ``(num, width)`` centred and scaled, in layout order. Every column of the
        layout must be given, and nothing else."""
        columns = self.env + self.state
        known = {c.name for c in columns}
        if set(values) != known:
            raise KeyError(
                f"domain-randomization columns: missing {sorted(known - set(values))}, "
                f"not in the layout {sorted(set(values) - known)}"
            )
        parts = []
        for c in columns:
            value = values[c.name]
            if tuple(value.shape) != (num, c.width):
                raise ValueError(f"column {c.name}: expected {(num, c.width)}, got {tuple(value.shape)}")
            parts.append((value - c.offset) / c.scale)
        if not parts:
            return torch.zeros(num, 0, device=device)
        return torch.cat(parts, dim=-1)
