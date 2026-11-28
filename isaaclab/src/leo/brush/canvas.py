"""Simulated canvas of the brush world: the paint a brush tip lays on a square window of the sheet.

The canvas holds one coverage value in [0, 1] per pixel of the window. During a control step the tip goes from one
position to the next; the paint fills the capsule swept between the two, whose radius at each end grows with the
depth of the tip under the sheet surface. Paint only adds up, its opacity fades when the brush load runs low, and
the load decreases with the area laid. The part of the capsule falling outside the window is summed in a scalar.

Everything is plain PyTorch, batched over environments and differentiable with respect to the tip positions, the
depths and the load; nothing here needs the simulator.

Window frame: origin at the window center on the sheet surface, axes of the arm base frame, z up. The canvas tensor
has shape ``(N, size, size)``; its rows run along x and its columns along y.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import torch

WINDOW_PIXELS = 96
"""Pixels along each side of the window."""

PIXEL_SIZE = 0.001
"""Side of a pixel [m]."""

RADIUS_MAX = 0.0035
"""Radius of the paint laid by a fully pressed tip, the tuft radius [m]."""

DEPTH_SAT = 0.006
"""Depth of the tip under the sheet surface at which the laid radius stops growing [m]."""

LOAD_AREA = 15e-4
"""Area a full brush load covers [m^2]."""


@dataclass
class CanvasCfg:
    """Window and paint deposit settings shared by every environment."""

    size: int = WINDOW_PIXELS
    """Pixels along each side of the window."""

    pixel: float = PIXEL_SIZE
    """Side of a pixel [m]."""

    depth_sat: float = DEPTH_SAT
    """Depth at which the laid radius reaches its maximum [m]."""

    contact_blur: float = 1e-4
    """Depth scale over which the radius ramp is rounded at the sheet surface and at saturation [m]."""

    edge: float = 0.5
    """Width of the soft edge of a stroke [pixel]."""

    dry_load: float = 0.2
    """Load under which the paint laid fades."""

    patch: int = 32
    """Side of the square of pixels, centered on the swept segment, on which a deposit is computed."""

    @property
    def extent(self) -> float:
        """Side of the window [m]."""
        return self.size * self.pixel


class Deposit(NamedTuple):
    """Outcome of one swept segment."""

    canvas: torch.Tensor
    """Coverage after the deposit, shape (N, size, size)."""

    load: torch.Tensor
    """Brush load after the deposit, shape (N,)."""

    outside: torch.Tensor
    """Paint laid outside the window since the start, shape (N,) [pixel]."""

    index: torch.Tensor
    """Flat canvas index of each pixel of the patch, shape (N, patch^2)."""

    inside: torch.Tensor
    """Whether each pixel of the patch is in the window, shape (N, patch^2)."""

    before: torch.Tensor
    """Coverage of the patch before the deposit, 0 outside the window, shape (N, patch^2)."""

    after: torch.Tensor
    """Coverage of the patch after the deposit, shape (N, patch^2)."""


def smooth_ramp(x: torch.Tensor, sharpness: float) -> torch.Tensor:
    """0 below 0, the identity up to 1, 1 above, with both corners rounded over a width of ``1 / sharpness``."""
    softplus = torch.nn.functional.softplus
    return (softplus(sharpness * x) - softplus(sharpness * (x - 1.0))) / sharpness


def tip_radius(depth: torch.Tensor, radius_max: torch.Tensor, cfg: CanvasCfg) -> torch.Tensor:
    """Radius of the paint laid by a tip at a depth under the sheet surface, same shape as ``depth`` [m]."""
    return radius_max * smooth_ramp(depth / cfg.depth_sat, cfg.depth_sat / cfg.contact_blur)


def paint_opacity(load: torch.Tensor, cfg: CanvasCfg) -> torch.Tensor:
    """Opacity of the paint laid by a brush carrying ``load``, same shape."""
    return (load / cfg.dry_load).clamp(0.0, 1.0)


def pixel_centers(cfg: CanvasCfg, device: torch.device | str | None = None) -> torch.Tensor:
    """Coordinate of the pixel centers along a side of the window, shape (size,) [m]."""
    return (torch.arange(cfg.size, device=device) + 0.5 - cfg.size / 2) * cfg.pixel


def sweep_coverage(
    points: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    radius_start: torch.Tensor,
    radius_end: torch.Tensor,
    cfg: CanvasCfg,
) -> torch.Tensor:
    """Coverage of points by the capsule swept from ``start`` to ``end``, shape (N, P).

    The capsule radius goes linearly from ``radius_start`` to ``radius_end``. A capsule thinner than the stroke
    edge covers a pixel only in part, down to nothing for a tip that does not touch the sheet.

    Args:
        points: Points of the sheet plane, shape (N, P, 2) [m].
        start: Tip position at the start of the step, shape (N, 2) [m].
        end: Tip position at the end of the step, shape (N, 2) [m].
        radius_start: Laid radius at the start, shape (N,) [m].
        radius_end: Laid radius at the end, shape (N,) [m].
        cfg: Canvas settings.
    """
    segment = (end - start)[:, None, :]
    offset = points - start[:, None, :]
    # position of the nearest point of the segment, from 0 at its start to 1 at its end
    along = ((offset * segment).sum(dim=-1) / (segment.square().sum(dim=-1) + 1e-12)).clamp(0.0, 1.0)
    distance = ((offset - along[..., None] * segment).square().sum(dim=-1) + 1e-12).sqrt()
    radius = radius_start[:, None] + along * (radius_end - radius_start)[:, None]
    edge = cfg.edge * cfg.pixel
    return torch.sigmoid((radius - distance) / edge) * torch.tanh(radius / edge)


def patch_pixels(center: torch.Tensor, cfg: CanvasCfg) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pixels of the patch centered on a point of the sheet plane.

    Args:
        center: Patch center, shape (N, 2) [m].
        cfg: Canvas settings.

    Returns:
        Flat canvas index of each pixel (clamped into the window), shape (N, patch^2); whether the pixel is in the
        window, shape (N, patch^2); position of the pixel centers, shape (N, patch^2, 2) [m].
    """
    size, patch = cfg.size, cfg.patch
    num = center.shape[0]
    corner = torch.round(center.detach() / cfg.pixel + (size - patch) / 2).long()
    steps = torch.arange(patch, device=center.device)
    rows = (corner[:, :1] + steps)[:, :, None].expand(num, patch, patch)
    cols = (corner[:, 1:] + steps)[:, None, :].expand(num, patch, patch)
    inside = (rows >= 0) & (rows < size) & (cols >= 0) & (cols < size)
    index = rows.clamp(0, size - 1) * size + cols.clamp(0, size - 1)
    points = (torch.stack((rows, cols), dim=-1).to(center.dtype) + 0.5 - size / 2) * cfg.pixel
    return index.flatten(1), inside.flatten(1), points.flatten(1, 2)


def deposit(
    canvas: torch.Tensor,
    load: torch.Tensor,
    outside: torch.Tensor,
    start: torch.Tensor,
    end: torch.Tensor,
    radius_max: torch.Tensor,
    load_area: torch.Tensor,
    cfg: CanvasCfg,
) -> Deposit:
    """Lay the paint of one control step: the capsule swept by the tip from ``start`` to ``end``.

    Args:
        canvas: Coverage before the step, shape (N, size, size).
        load: Brush load before the step, shape (N,).
        outside: Paint laid outside the window so far, shape (N,) [pixel].
        start: Tip position before the step in the window frame, shape (N, 3) [m].
        end: Tip position after the step in the window frame, shape (N, 3) [m].
        radius_max: Laid radius of a fully pressed tip, shape (N,) [m].
        load_area: Area a full load covers, shape (N,) [m^2].
        cfg: Canvas settings.
    """
    index, inside, points = patch_pixels((start[:, :2] + end[:, :2]) / 2, cfg)
    # depth under the sheet surface is the opposite of the height
    radius_start = tip_radius(-start[:, 2], radius_max, cfg)
    radius_end = tip_radius(-end[:, 2], radius_max, cfg)
    cover = sweep_coverage(points, start[:, :2], end[:, :2], radius_start, radius_end, cfg)
    cover = cover * paint_opacity(load, cfg)[:, None]

    flat = canvas.flatten(1)
    before = flat.gather(1, index) * inside
    added = (1.0 - before) * cover
    new_canvas = flat.scatter_add(1, index, added * inside).view_as(canvas)
    new_outside = outside + (added * ~inside).sum(dim=1)
    new_load = (load - added.sum(dim=1) * cfg.pixel**2 / load_area).clamp(min=0.0)
    return Deposit(new_canvas, new_load, new_outside, index, inside, before, before + added)
