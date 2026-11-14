"""Configuration of rigid props assembled from several primitive shapes (brush, palette with paint, hollow jar)."""

from collections.abc import Callable
from dataclasses import MISSING

import isaaclab.sim as sim_utils
from isaaclab.utils import configclass


@configclass
class CompoundPartCfg:
    """One primitive shape of a compound prop, posed in the prop root frame."""

    shape: sim_utils.SpawnerCfg = MISSING
    """Shape spawner, without rigid body or mass properties."""

    pos: tuple[float, float, float] = (0.0, 0.0, 0.0)
    """Position in the prop root frame [m]."""

    rot: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0)
    """Orientation in the prop root frame [xyzw]."""


@configclass
class CompoundCfg(sim_utils.RigidObjectSpawnerCfg):
    """Rigid prop made of named parts sharing one rigid body."""

    func: Callable | str = "{DIR}.compound:spawn_compound"

    parts: dict[str, CompoundPartCfg] = MISSING
    """Parts by prim name."""
