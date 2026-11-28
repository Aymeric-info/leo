"""Draw of the strokes of the reference paintings, and the tip path that paints them, without the simulator.

A painting is one to three strokes of one centerline shape: straight segment, arc of circle, quadratic or cubic
Bezier curve, or full circle. Each stroke has a depth profile along its centerline (constant, tapered or bulged) and
a tip speed. The tip path strings the strokes together: travel above the sheet to the start of a stroke, plunge to
its depth, follow its centerline, lift, and at the end rise to a rest height. Positions are in the window frame:
origin at the window center on the sheet surface, z up, so a tip under the surface has a negative height.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from ..mdp.paint_cfg import MAX_STROKES, SHAPES

if TYPE_CHECKING:
    from ..mdp.paint_cfg import StrokeCfg


def polyline_measures(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Length [m] and smallest radius of curvature [m] of polylines of shape (..., P, 2), each of shape (...)."""
    segments = points[..., 1:, :] - points[..., :-1, :]
    lengths = torch.linalg.norm(segments, dim=-1)
    heading = torch.atan2(segments[..., 1], segments[..., 0])
    turn = (heading[..., 1:] - heading[..., :-1] + math.pi) % (2 * math.pi) - math.pi
    curvature = turn.abs() / ((lengths[..., 1:] + lengths[..., :-1]) / 2).clamp(min=1e-9)
    return lengths.sum(dim=-1), 1.0 / curvature.amax(dim=-1).clamp(min=1e-9)


def centerline_candidates(shape: torch.Tensor, cfg: StrokeCfg, half: float, count: int) -> torch.Tensor:
    """Candidate centerlines of the given shapes, as polylines of shape (N, count, samples, 2).

    Args:
        shape: Index in ``SHAPES`` of the centerline of each environment, shape (N,).
        cfg: Stroke settings.
        half: Half side of the square the centerlines are drawn in [m].
        count: Candidates per environment.
    """
    num, device = shape.shape[0], shape.device
    along = torch.linspace(0.0, 1.0, cfg.samples, device=device)[None, None, :, None]

    def uniform(low: float, high: float, *size: int) -> torch.Tensor:
        return low + (high - low) * torch.rand(num, count, *size, device=device)

    origin = uniform(-half, half, 1, 2)
    heading = uniform(-math.pi, math.pi, 1)
    forward = torch.stack((heading.cos(), heading.sin()), dim=-1)
    side = torch.stack((-heading.sin(), heading.cos()), dim=-1)
    length = uniform(*cfg.length, 1, 1)

    segment = origin + along * length * forward

    # arc of constant curvature, turning left or right, of at most three quarters of a turn
    radius = cfg.min_curvature_radius * (0.08 / cfg.min_curvature_radius) ** uniform(0.0, 1.0, 1)
    radius = torch.maximum(radius, length[..., 0] / (1.5 * math.pi))
    curvature = torch.where(torch.rand(num, count, 1, device=device) < 0.5, -1.0, 1.0) / radius
    angle = heading + curvature * length[..., 0] * along[..., 0]
    arc = origin + torch.stack((angle.sin() - heading.sin(), heading.cos() - angle.cos()), dim=-1) / curvature[..., None]

    # Bezier curves on a chord, their inner control points pushed sideways
    def control(position: float, push: float) -> torch.Tensor:
        return origin + length * (position * forward + uniform(-push, push, 1, 1) * side)

    start, end = origin, origin + length * forward
    middle = control(0.5, 0.6)
    quadratic = (1 - along) ** 2 * start + 2 * (1 - along) * along * middle + along**2 * end
    first, second = control(1 / 3, 0.5), control(2 / 3, 0.5)
    cubic = (
        (1 - along) ** 3 * start
        + 3 * (1 - along) ** 2 * along * first
        + 3 * (1 - along) * along**2 * second
        + along**3 * end
    )

    # full circle around the origin, starting at the heading angle, turning left or right
    turn = heading + torch.where(torch.rand(num, count, 1, device=device) < 0.5, -1.0, 1.0) * 2 * math.pi * along[..., 0]
    circle = origin + uniform(*cfg.circle_radius, 1, 1) * torch.stack((turn.cos(), turn.sin()), dim=-1)

    shapes = torch.stack((segment, arc, quadratic, cubic, circle), dim=0)
    return shapes[shape, torch.arange(num, device=device)]


def sample_centerlines(shape: torch.Tensor, cfg: StrokeCfg, half: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Draw one centerline per environment that stays in the square, with a length and a curvature within bounds;
    a circle takes its length from its radius.

    An environment whose candidates all miss the bounds gets a straight segment through the window center.

    Returns:
        Polylines of shape (N, samples, 2) [m] and whether a candidate of the asked shape was kept, shape (N,).
    """
    num, device = shape.shape[0], shape.device
    candidates = centerline_candidates(shape, cfg, half, cfg.candidates)
    length, radius = polyline_measures(candidates)
    circle = (shape == SHAPES.index("circle"))[:, None]
    valid = (candidates.abs().amax(dim=(-1, -2)) <= half) & (radius >= cfg.min_curvature_radius)
    valid &= circle | ((length >= cfg.length[0]) & (length <= cfg.length[1]))
    choice = valid.float().argmax(dim=1)
    kept = valid.any(dim=1)
    points = candidates[torch.arange(num, device=device), choice]

    heading = -math.pi + 2 * math.pi * torch.rand(num, 1, device=device)
    reach = cfg.length[0] * (torch.linspace(0.0, 1.0, cfg.samples, device=device)[None, :] - 0.5)
    fallback = torch.stack((reach * heading.cos(), reach * heading.sin()), dim=-1)
    return torch.where(kept[:, None, None], points, fallback), kept


def depth_profiles(num: int, cfg: StrokeCfg, device: torch.device | str) -> torch.Tensor:
    """Depth of the tip aimed at along a stroke, shape (N, samples) [m]: constant, tapered toward one end, or bulged
    in the middle."""
    along = torch.linspace(0.0, 1.0, cfg.samples, device=device)[None, :]
    high = cfg.depth[0] + (cfg.depth[1] - cfg.depth[0]) * torch.rand(num, 1, device=device)
    low = cfg.depth[0] + (high - cfg.depth[0]) * torch.rand(num, 1, device=device)
    flipped = torch.where(torch.rand(num, 1, device=device) < 0.5, along, 1.0 - along)
    profiles = {
        "constant": high.expand(num, cfg.samples),
        "tapered": high + (low - high) * flipped,
        "bulged": low + (high - low) * torch.sin(math.pi * along) ** 2,
    }
    stacked = torch.stack([profiles[name] for name in cfg.profiles], dim=0)
    return stacked[torch.randint(0, len(cfg.profiles), (num,), device=device), torch.arange(num, device=device)]


def sample_paintings(num: int, cfg: StrokeCfg, extent: float, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    """Draw the strokes of ``num`` paintings in a window of side ``extent``.

    Returns:
        ``count`` (N,): strokes of each painting; ``shape`` (N,): index in ``SHAPES`` of their centerline;
        ``points`` (N, MAX_STROKES, samples, 2): centerlines [m]; ``depth`` (N, MAX_STROKES, samples): depth aimed at
        along them [m]; ``speed`` (N, MAX_STROKES): tip speed along them [m/s]; ``lift`` (N, MAX_STROKES): tip height
        before and after them [m]. Strokes past ``count`` are drawn but not painted.
    """
    half = extent / 2 - cfg.margin
    count = 1 + torch.multinomial(torch.tensor(cfg.strokes, device=device), num, replacement=True)
    allowed = torch.tensor([SHAPES.index(name) for name in cfg.shapes], device=device)
    shape = allowed[torch.randint(0, len(allowed), (num,), device=device)]
    points, kept = zip(*(sample_centerlines(shape, cfg, half) for _ in range(MAX_STROKES)))
    # a painting with a stroke that fell back to a segment is a painting of segments
    kept = torch.stack(kept, dim=1) | (torch.arange(MAX_STROKES, device=device)[None, :] >= count[:, None])
    shape = torch.where(kept.all(dim=1), shape, SHAPES.index("segment"))

    def uniform(bounds: tuple[float, float]) -> torch.Tensor:
        return bounds[0] + (bounds[1] - bounds[0]) * torch.rand(num, MAX_STROKES, device=device)

    return {
        "count": count,
        "shape": shape,
        "points": torch.stack(points, dim=1),
        "depth": torch.stack([depth_profiles(num, cfg, device) for _ in range(MAX_STROKES)], dim=1),
        "speed": uniform(cfg.speed),
        "lift": uniform(cfg.lift),
    }


def tip_path(
    start: torch.Tensor, paintings: dict[str, torch.Tensor], cfg: StrokeCfg, dt: float, steps: int, duration: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Tip positions, one per control step, that paint the strokes of each painting and end at rest above the sheet.

    The stroke speeds are raised, up to the fastest allowed, when the path would last longer than ``duration``.

    Args:
        start: Tip position at the first control step, in the window frame, shape (N, 3) [m].
        paintings: Strokes drawn by :func:`sample_paintings`.
        cfg: Stroke settings.
        dt: Control step [s].
        steps: Control steps of the path.
        duration: Time the path should fit in [s].

    Returns:
        Tip positions of shape (N, steps + 1, 3) [m], and the control step at which each path reaches its rest
        position, shape (N,).
    """
    num, device = start.shape[0], start.device
    points, depth, lift = paintings["points"], paintings["depth"], paintings["lift"]
    painted = torch.arange(MAX_STROKES, device=device)[None, :] < paintings["count"][:, None]
    segments = torch.linalg.norm(points[:, :, 1:] - points[:, :, :-1], dim=-1)

    def above(xy: torch.Tensor, height: torch.Tensor) -> torch.Tensor:
        return torch.cat((xy, height[:, None]), dim=-1)

    # knots of the path and time spent to reach each from the previous one, strokes excepted
    knots, spans, stroke_spans = [start], [torch.zeros(num, device=device)], []
    position = start
    for index in range(MAX_STROKES):
        active = painted[:, index]
        entry = above(points[:, index, 0], lift[:, index])
        leave = above(points[:, index, -1], lift[:, index])
        travel = (torch.linalg.norm(entry - position, dim=-1) / cfg.air_speed).clamp(min=2 * dt)
        knots.append(torch.where(active[:, None], entry, position))
        spans.append(torch.where(active, travel, 0.0))
        for sample in range(cfg.samples):
            on_sheet = torch.cat((points[:, index, sample], -depth[:, index, sample, None]), dim=-1)
            knots.append(torch.where(active[:, None], on_sheet, position))
            if sample == 0:
                spans.append(torch.where(active, cfg.plunge_time, 0.0))
            else:
                spans.append(torch.zeros(num, device=device))
                stroke_spans.append((len(spans) - 1, index, sample - 1))
        knots.append(torch.where(active[:, None], leave, position))
        spans.append(torch.where(active, cfg.plunge_time, 0.0))
        position = torch.where(active[:, None], leave, position)
    rest = above(position[:, :2], torch.full((num,), cfg.rest_height, device=device))
    knots.append(rest)
    spans.append((torch.linalg.norm(rest - position, dim=-1) / cfg.air_speed).clamp(min=2 * dt))

    # stroke speeds raised so that the path fits in the duration, again on the strokes still under the fastest speed
    fixed = torch.stack(spans, dim=1).sum(dim=1)
    speed = paintings["speed"]
    for _ in range(MAX_STROKES):
        stroking = (segments.sum(dim=-1) / speed * painted).sum(dim=1)
        factor = (stroking / (duration - fixed).clamp(min=dt)).clamp(min=1.0)
        speed = (speed * factor[:, None]).clamp(max=cfg.speed[1])
    for slot, index, segment in stroke_spans:
        spans[slot] = torch.where(painted[:, index], segments[:, index, segment] / speed[:, index], 0.0)

    times = torch.stack(spans, dim=1).cumsum(dim=1)
    knots = torch.stack(knots, dim=1)
    instants = dt * torch.arange(steps + 1, device=device, dtype=times.dtype)[None, :].expand(num, -1).contiguous()
    after = torch.searchsorted(times, instants, right=True).clamp(1, times.shape[1] - 1)
    before = after - 1
    rows = torch.arange(num, device=device)[:, None]
    span = (times[rows, after] - times[rows, before]).clamp(min=1e-9)
    weight = ((instants - times[rows, before]) / span).clamp(0.0, 1.0)[..., None]
    path = knots[rows, before] + weight * (knots[rows, after] - knots[rows, before])
    return path, torch.ceil(times[:, -1] / dt).long().clamp(max=steps)
