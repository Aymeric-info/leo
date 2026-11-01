"""Spawner of rigid props assembled from several primitive shapes."""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab.sim import schemas
from isaaclab.sim.spawners.utils import apply_schema_props
from isaaclab.sim.utils import clone, create_prim, get_current_stage

if TYPE_CHECKING:
    from pxr import Usd

    from .compound_cfg import CompoundCfg


@clone
def spawn_compound(
    prim_path: str,
    cfg: CompoundCfg,
    translation: tuple[float, float, float] | None = None,
    orientation: tuple[float, float, float, float] | None = None,
    **kwargs,
) -> Usd.Prim:
    """Spawn the parts under one Xform that carries the rigid body and mass properties."""
    stage = get_current_stage()
    prim = create_prim(prim_path, prim_type="Xform", translation=translation, orientation=orientation, stage=stage)
    for name, part in cfg.parts.items():
        part.shape.func(f"{prim_path}/{name}", part.shape, translation=part.pos, orientation=part.rot)
    if cfg.mass_props is not None:
        apply_schema_props(
            cfg.mass_props, prim_path, schemas.apply_mass_properties, schemas.define_mass_properties, stage
        )
    if cfg.rigid_props is not None:
        apply_schema_props(
            cfg.rigid_props,
            prim_path,
            schemas.apply_rigid_body_properties,
            schemas.define_rigid_body_properties,
            stage,
        )
    return prim
