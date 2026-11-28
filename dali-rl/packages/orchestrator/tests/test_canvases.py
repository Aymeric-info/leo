"""Checks the placement of planner canvases on the sheet canvas and their rendering back to images."""

import numpy as np
from PIL import Image

from orchestrator.canvases import canvas_image, load_canvases


def save(path, image: np.ndarray):
    Image.fromarray(image.astype(np.uint8), mode="L").save(path)


def drawing(tmp_path):
    """Two canvases of a 200 x 100 image: a bar, then the bar and a dot in the top left corner of the drawing."""
    first = np.full((100, 200), 255)
    first[40:60, 20:180] = 0
    second = first.copy()
    second[10:20, 20:30] = 0
    save(tmp_path / "step1.png", first)
    save(tmp_path / "step2.png", second)
    return [tmp_path / "step1.png", tmp_path / "step2.png"]


def test_drawing_scaled_and_centered(tmp_path):
    canvases = load_canvases(drawing(tmp_path), size=96, pixel=0.001, drawing_width=0.08)
    assert canvases.shape == (2, 96, 96)
    # longest side of the drawing: 160 image pixels over 80 canvas pixels
    rows, cols = np.nonzero(canvases[-1] > 0.5)
    assert cols.max() - cols.min() + 1 == 80
    assert abs((rows.min() + rows.max()) / 2 - 47.5) <= 1 and abs((cols.min() + cols.max()) / 2 - 47.5) <= 1
    # paint area kept: the bar is 160 x 20 image pixels, a quarter in canvas pixels
    assert abs(canvases[0].sum() - 160 * 20 / 4) < 1


def test_image_top_left_goes_away_from_the_arm_and_to_its_left(tmp_path):
    canvases = load_canvases(drawing(tmp_path), size=96, pixel=0.001, drawing_width=0.08)
    dot = canvases[1] - canvases[0]
    rows, cols = np.nonzero(dot > 0.5)
    assert rows.mean() > 48 and cols.mean() > 48


def test_image_reads_like_the_planner_canvas(tmp_path):
    canvases = load_canvases(drawing(tmp_path), size=96, pixel=0.001, drawing_width=0.08)
    image = np.asarray(canvas_image(canvases[1]).convert("L"))
    rows, cols = np.nonzero(image < 128)
    dot = (rows < image.shape[0] // 2) & (cols < image.shape[1] // 2)
    assert dot.any() and (rows[dot].max() < rows[~dot].min())
