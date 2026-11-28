"""Checks, without the simulator, the paint deposit of the canvas: stroke width, load, window edge and gradients."""

import pytest
import torch

from leo.brush import canvas, scene

CFG = canvas.CanvasCfg()


def blank(num: int = 1, dtype: torch.dtype = torch.float32):
    """Empty canvas, full load, nothing outside, nominal brush."""
    return (
        torch.zeros(num, CFG.size, CFG.size, dtype=dtype),
        torch.ones(num, dtype=dtype),
        torch.zeros(num, dtype=dtype),
        torch.full((num,), canvas.RADIUS_MAX, dtype=dtype),
        torch.full((num,), canvas.LOAD_AREA, dtype=dtype),
    )


def stroke(start, end, state=None, dtype=torch.float32):
    """Deposit of one segment given by two (x, y, z) points in millimeters."""
    grid, load, outside, radius_max, load_area = state or blank(dtype=dtype)
    start = torch.tensor([start], dtype=dtype) * 1e-3
    end = torch.tensor([end], dtype=dtype) * 1e-3
    return canvas.deposit(grid, load, outside, start, end, radius_max, load_area, CFG)


def test_window_and_brush_match_the_scene():
    assert CFG.extent == pytest.approx(0.096)
    assert canvas.RADIUS_MAX == scene.TUFT_SIZE[0]
    assert CFG.extent < min(scene.SHEET_SIZE[:2])


def test_radius_grows_with_depth_up_to_the_tuft_radius():
    depth = torch.tensor([-0.005, -0.001, 0.0, 0.001, 0.003, 0.006, 0.012])
    radius = canvas.tip_radius(depth, torch.tensor(canvas.RADIUS_MAX), CFG)
    assert torch.all(radius[1:] >= radius[:-1])
    assert radius[0] < 1e-9 and radius[1] < 1e-6
    assert radius[4] == pytest.approx(canvas.RADIUS_MAX / 2, rel=1e-3)
    assert radius[6] == pytest.approx(canvas.RADIUS_MAX, rel=1e-3)


def test_stroke_width_follows_the_depth():
    for depth, width in ((6.0, 7.0), (3.0, 3.5), (1.0, 7.0 / 6.0)):
        result = stroke((-8.0, 0.0, -depth), (8.0, 0.0, -depth))
        # paint across the stroke at its middle, in pixels of 1 mm
        across = result.canvas[0, CFG.size // 2].sum().item()
        assert across == pytest.approx(width, abs=0.35)


def test_segment_is_filled_between_its_ends():
    result = stroke((-10.0, -10.0, -1.0), (10.0, 10.0, -1.0))
    diagonal = result.canvas[0].diagonal()[CFG.size // 2 - 8 : CFG.size // 2 + 8]
    assert diagonal.min() > 0.6


def test_tip_above_the_sheet_lays_nothing():
    result = stroke((-10.0, 0.0, 1.0), (10.0, 0.0, 1.0))
    assert result.canvas.sum() < 1e-3
    assert result.load.item() == pytest.approx(1.0, abs=1e-6)


def test_deposit_only_adds_and_stops_at_full_coverage():
    first = stroke((-10.0, 0.0, -6.0), (10.0, 0.0, -6.0))
    state = (first.canvas, first.load, first.outside, *blank()[3:])
    second = stroke((-10.0, 0.0, -6.0), (10.0, 0.0, -6.0), state)
    assert torch.all(second.canvas >= first.canvas - 1e-7)
    assert second.canvas.max() <= 1.0 + 1e-6
    # painting over the stroke again only thickens its soft edge
    assert first.load.item() - second.load.item() < 0.25 * (1.0 - first.load.item())


def test_load_decreases_with_the_area_laid():
    result = stroke((-7.5, 0.0, -6.0), (7.5, 0.0, -6.0))
    area = result.canvas.sum().item() * CFG.pixel**2
    assert area == pytest.approx(15e-3 * 7e-3 + torch.pi * 3.5e-3**2, rel=0.02)
    assert 1.0 - result.load.item() == pytest.approx(area / canvas.LOAD_AREA, rel=1e-4)


def test_dry_brush_fades():
    grid, _, outside, radius_max, load_area = blank()
    dry = stroke((-10.0, 0.0, -6.0), (10.0, 0.0, -6.0), (grid, torch.tensor([0.1]), outside, radius_max, load_area))
    assert dry.canvas.max().item() == pytest.approx(0.5, abs=0.02)
    empty = stroke((-10.0, 0.0, -6.0), (10.0, 0.0, -6.0), (grid, torch.zeros(1), outside, radius_max, load_area))
    assert empty.canvas.sum() == 0.0


def test_paint_outside_the_window_is_counted():
    inside = stroke((0.0, -10.0, -6.0), (0.0, 10.0, -6.0))
    crossing = stroke((0.0, 38.0, -6.0), (0.0, 58.0, -6.0))
    away = stroke((0.0, 80.0, -6.0), (0.0, 100.0, -6.0))
    total = inside.canvas.sum().item()
    assert inside.outside.item() < 1e-3
    assert 0.2 * total < crossing.outside.item() < 0.8 * total
    assert crossing.canvas.sum().item() + crossing.outside.item() == pytest.approx(total, rel=1e-3)
    assert away.canvas.sum() == 0.0 and away.outside.item() == pytest.approx(total, rel=1e-3)


def test_patch_values_match_the_canvas():
    result = stroke((5.0, -12.0, -4.0), (-7.0, 9.0, -2.0))
    flat = result.canvas.flatten(1)
    assert torch.allclose(flat.gather(1, result.index)[result.inside], result.after[result.inside], atol=1e-6)
    assert result.before.sum() == 0.0


def test_gradients_match_finite_differences():
    dtype = torch.float64
    torch.manual_seed(0)
    grid, _, outside, radius_max, load_area = blank(dtype=dtype)
    grid = 0.3 * torch.rand_like(grid)
    weights = torch.rand(1, CFG.size, CFG.size, dtype=dtype)
    # tip from 2 mm deep to 4 mm deep, dry enough for the load to matter
    inputs = torch.tensor([-0.004, 0.003, -0.002, 0.006, -0.002, -0.004, 0.15], dtype=dtype)

    def score(values: torch.Tensor) -> torch.Tensor:
        result = canvas.deposit(
            grid, values[6:7], outside, values[None, 0:3], values[None, 3:6], radius_max, load_area, CFG
        )
        return (weights * result.canvas).sum() + 100.0 * result.load.sum() + 0.01 * result.outside.sum()

    inputs.requires_grad_(True)
    (gradient,) = torch.autograd.grad(score(inputs), inputs)
    step = 1e-7
    for index in range(len(inputs)):
        delta = torch.zeros_like(inputs)
        delta[index] = step
        numeric = (score(inputs.detach() + delta) - score(inputs.detach() - delta)) / (2 * step)
        assert gradient[index].item() == pytest.approx(numeric.item(), rel=1e-4, abs=1e-6)
    assert torch.all(gradient.abs() > 0)
