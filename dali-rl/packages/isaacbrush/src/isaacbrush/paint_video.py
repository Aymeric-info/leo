"""Video of a policy of the paint tasks: the episodes of the first environment filmed by the visualizer from views
placed relative to the window, next to the target and canvas images with the live measures of the painting.

The paint is drawn on the sheet by the debug markers of the paint command, which must be enabled. The policy is
received as an argument; nothing here loads a checkpoint.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from .mdp.paint import PaintCommand


@dataclass(frozen=True)
class View:
    """Camera of one video pane: eye and look-at point relative to the window center, world axes [m]."""

    eye: tuple[float, float, float]
    look: tuple[float, float, float]


WIDE = View((0.42, -0.48, 0.36), (-0.10, 0.0, 0.07))
"""The arm and the sheet."""

CLOSE = View((0.09, -0.13, 0.11), (0.0, 0.0, 0.0))
"""The brush tip on the window."""

SHEET = View((0.30, -0.06, 0.40), (-0.02, 0.0, 0.0))
"""The whole sheet seen from its far side, above."""


@dataclass(frozen=True)
class EpisodeVideo:
    """A filmed episode: file, library row of its painting, final measures, control step it ended at early."""

    path: Path
    row: int
    measures: dict[str, float]
    ended: int | None


class PaintFilm:
    """Frames of the first environment of a paint task: the views stacked on the left, the paint images on the right."""

    def __init__(self, env, views: Sequence[View] = (WIDE, CLOSE), pane: tuple[int, int] = (720, 450), settle: int = 2):
        self.env = env
        self.base = env.unwrapped
        self.command: PaintCommand = self.base.command_manager.get_term("paint")
        self.viz = self.base.sim.visualizers[0]
        self.views = views
        self.pane = pane
        self.settle = settle
        # renders still owed to the warm-up of the renderer before the first frame
        self.warmup = 30

    def capture(self, view: View) -> np.ndarray:
        """One visualizer frame from a view, resized to the pane."""
        from PIL import Image

        window = self.command.from_base(self.command.state["window"])[0]
        eye = (window + torch.tensor(view.eye, device=self.base.device)).tolist()
        look = (window + torch.tensor(view.look, device=self.base.device)).tolist()
        self.viz.set_camera_view(eye, look)
        # renders until the frame shows the new camera and the current markers
        for _ in range(self.settle + self.warmup):
            self.base.sim.render()
            frame = self.viz.render_rgb_array()
        self.warmup = 0
        return np.asarray(Image.fromarray(np.ascontiguousarray(frame[..., :3])).resize(self.pane, Image.BILINEAR))

    def panel(self, lines: Sequence[str]) -> np.ndarray:
        """Target and canvas of the first environment (cyan target, magenta paint, blue both) with lines of text."""
        from PIL import Image, ImageDraw, ImageFont

        side = self.pane[1] * len(self.views)
        state = self.command.state
        target = state["target"][0].flip(0).flip(1).cpu().numpy()
        canvas = state["canvas"][0].flip(0).flip(1).cpu().numpy()
        rgb = np.stack((1 - target, 1 - canvas, np.ones_like(target)), axis=-1).clip(0, 1)
        image = Image.fromarray((rgb * 255).astype(np.uint8)).resize((side, side), Image.NEAREST)
        draw = ImageDraw.Draw(image)
        font = ImageFont.load_default(size=side // 28)
        for k, text in enumerate(lines):
            draw.text((side // 45, side // 45 + k * side // 22), text, fill=(0, 0, 0), font=font)
        return np.asarray(image)

    def frame(self, lines: Sequence[str]) -> np.ndarray:
        """The views stacked, next to the panel."""
        views = np.concatenate([self.capture(view) for view in self.views], axis=0)
        return np.concatenate((views, self.panel(lines)), axis=1)


def record_episode(film: PaintFilm, policy: Callable, path: Path, fps: int | None = None) -> EpisodeVideo:
    """Reset the environments and film one episode of the first one, played by the policy, into an mp4 file.

    Args:
        film: Frames of the environment, an RSL-RL wrapped paint task.
        policy: Maps the observations to the actions.
        path: Video file written.
        fps: Frames per second, the control rate by default (real time).

    Returns:
        The filmed episode; ``ended`` is the control step a termination stopped it at, ``None`` at the time limit.
    """
    import imageio.v2 as imageio

    env, base, command = film.env, film.base, film.command
    base.reset()
    obs = env.get_observations()
    library = base.event_manager.get_term_cfg(command.cfg.library_term).func
    row = int(library.rows[0])
    steps = int(base.max_episode_length)
    rate = round(1.0 / base.step_dt)
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(path, fps=fps or rate, codec="libx264", quality=8, macro_block_size=1)
    ended = None
    try:
        for step in range(steps + 1):
            measures = {name: float(value[0]) for name, value in command.model.metrics(command.state).items()}
            lines = [
                f"painting {row}   t = {step / rate:4.1f} s",
                f"fidelity {measures['fidelity']:.2f}   excess {measures['excess']:.2f}",
                f"load {float(command.state['load'][0]):.2f}",
                "cyan: target   magenta: paint   blue: both",
            ]
            writer.append_data(film.frame(lines))
            if step == steps:
                break
            obs, _, dones, _ = env.step(policy(obs))
            if bool(dones[0]):
                ended = step + 1
                break
    finally:
        writer.close()
    return EpisodeVideo(path, row, measures, ended)
