"""Canvases of the planner as coverage on the sheet canvas of policy B, and back to images.

A planner canvas is an image, dark where paint is wanted. Every canvas of a mission is placed the same way: the
drawing (the bounding box of the paint of the last canvas) is scaled so that its longest side spans
``drawing_width``, centered on the sheet canvas, and turned half a turn so that it reads upright from behind the arm:
image top toward +x (away from the arm), image left toward +y. Canvas rows run along x and columns along y.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image


def load_canvases(paths: Sequence[str | Path], size: int, pixel: float, drawing_width: float) -> np.ndarray:
    """Coverage in [0, 1] of each planner canvas on a square sheet canvas, shape (K, size, size).

    Args:
        paths: Images of the canvases, in mission order, all of the same size.
        size: Pixels along each side of the sheet canvas.
        pixel: Side of a canvas pixel [m].
        drawing_width: Longest side of the drawing on the sheet [m].
    """
    coverage = [1.0 - np.asarray(Image.open(path).convert("L"), dtype=np.float32) / 255.0 for path in paths]
    rows, cols = np.nonzero(coverage[-1] > 0.5)
    if len(rows) == 0:
        raise ValueError(f"No paint on the last canvas {paths[-1]}.")
    top, bottom, left, right = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    # canvas pixels per image pixel
    scale = drawing_width / max(bottom - top, right - left) / pixel
    height, width = coverage[0].shape
    shape = (max(round(width * scale), 1), max(round(height * scale), 1))
    # drawing center in the scaled image, and where it lands on the canvas
    center = np.array(((top + bottom) / 2 * scale, (left + right) / 2 * scale))
    corner = np.round(size / 2 - center).astype(int)
    canvases = np.zeros((len(coverage), size, size), dtype=np.float32)
    for index, image in enumerate(coverage):
        scaled = np.asarray(Image.fromarray(image, mode="F").resize(shape, Image.Resampling.BOX))
        # overlap of the scaled image and the canvas, in canvas and image pixels
        low = np.maximum(corner, 0)
        high = np.minimum(corner + scaled.shape, size)
        canvases[index, low[0] : high[0], low[1] : high[1]] = scaled[
            low[0] - corner[0] : high[0] - corner[0], low[1] - corner[1] : high[1] - corner[1]
        ]
    return np.clip(np.rot90(canvases, 2, axes=(1, 2)), 0.0, 1.0).copy()


def canvas_image(canvas: np.ndarray, target: np.ndarray | None = None) -> Image.Image:
    """Image of a sheet canvas as the drawing reads, black paint on white; the target, when given, shows in red under
    the paint."""
    paint = np.rot90(np.clip(canvas, 0.0, 1.0), 2)
    wanted = np.zeros_like(paint) if target is None else np.rot90(np.clip(target, 0.0, 1.0), 2)
    white = 1.0 - paint
    rgb = np.stack((white, white * (1.0 - 0.6 * wanted), white * (1.0 - 0.6 * wanted)), axis=-1)
    return Image.fromarray((255 * rgb).astype(np.uint8), mode="RGB")
