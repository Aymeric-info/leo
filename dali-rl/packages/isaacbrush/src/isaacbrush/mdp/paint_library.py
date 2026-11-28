"""Reset term of the paint task: episodes start from recorded instants of the reference paintings of a library.

A library is a ``.pt`` file written by the scripted painter (``isaacbrush.banks.painter``). For each reference
execution it holds the final painting (the target), the control step at which each pixel got its paint, the
mechanical state, load and paint laid outside the window at every control step, and the full simulation state at a few
start instants: the beginning of the execution, then instants drawn along it. An episode restored at an instant has
the target of its execution, and for canvas the pixels of the target painted up to that instant.

Paintings are grouped in families: number of strokes x centerline shape x start type. Each reset draws a family, then
a painting of that family, then a start instant of that type. The family probabilities mix fixed shares, a softmax
favoring the families whose episodes end with a low fidelity, and the probabilities used before.

A part of the library is held out: training never draws it, evaluation only draws it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import EventTermCfg, ManagerTermBase

from isaaclab_tasks.core.lift.mdp.utils import set_reset_state

from .paint_cfg import MAX_STROKES, SHAPES, STARTS
from .reset_banks import bank_assets

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .paint import PaintCommand

ROOT_STATE_DIM = 13
"""Root pose and velocity of an asset in a simulation state."""


def family_names() -> list[str]:
    """Names ``<strokes>_<shape>/<start>`` of the families, in the order of their index."""
    return [
        f"{strokes}_{shape}/{start}" for start in STARTS for strokes in range(1, MAX_STROKES + 1) for shape in SHAPES
    ]


def family_index(strokes: torch.Tensor, shape: torch.Tensor, start: torch.Tensor) -> torch.Tensor:
    """Family of paintings of ``strokes`` strokes (from 1) of a shape, started at a start type, same shape."""
    return (start * MAX_STROKES + strokes - 1) * len(SHAPES) + shape


class FamilySampler:
    """Probabilities of the families: fixed shares, focus on the families of low score, and memory.

    The score of a family is a running mean of the scores of its finished episodes. Once ``window`` episodes have
    finished since the last update, the probabilities become ``uniform * shares + focus * softmax(-score /
    temperature) + memory * previous probabilities``, the softmax taken over the families that have paintings.
    """

    def __init__(
        self,
        shares: torch.Tensor,
        uniform: float = 0.5,
        focus: float = 0.4,
        memory: float = 0.1,
        temperature: float = 0.1,
        momentum: float = 0.9,
        window: int = 1024,
    ):
        self.shares = shares / shares.sum()
        self.mix = (uniform, focus, memory)
        self.temperature = temperature
        self.momentum = momentum
        self.window = window
        self.probs = self.shares.clone()
        # running mean score of each family, and whether it has one
        self.scores = torch.zeros_like(shares)
        self.scored = torch.zeros_like(shares, dtype=torch.bool)
        # episodes finished since the last update of the probabilities
        self.pending = 0

    def update(self, families: torch.Tensor, scores: torch.Tensor):
        """Credit finished episodes, given by their family and score, to their families."""
        for family in families.unique().tolist():
            mean = scores[families == family].mean().item()
            previous = self.scores[family].item() if self.scored[family] else mean
            self.scores[family] = self.momentum * previous + (1.0 - self.momentum) * mean
            self.scored[family] = True
        self.pending += len(families)
        if self.pending < self.window:
            return
        self.pending = 0
        present = self.shares > 0
        # a family not scored yet counts as the worst scored one
        worst = self.scores[self.scored].min() if self.scored.any() else 0.0
        scores = torch.where(self.scored, self.scores, torch.as_tensor(worst, dtype=self.scores.dtype))
        logits = torch.where(present, -scores / self.temperature, torch.as_tensor(-torch.inf, dtype=scores.dtype))
        uniform, focus, memory = self.mix
        self.probs = uniform * self.shares + focus * torch.softmax(logits, dim=0) + memory * self.probs
        self.probs = self.probs / self.probs.sum()


def load_library(path: Path, assets: list[str]) -> dict:
    """Content of a library file, checked against the scene assets."""
    if not path.is_file():
        raise FileNotFoundError(f"Paint library '{path}' not found: record it with scripts/record_paint_library.py.")
    data = torch.load(path, map_location="cpu")
    if data["assets"] != assets:
        raise ValueError(f"Paint library '{path}' holds assets {data['assets']}, the scene has {assets}.")
    return data


class LibraryReset(ManagerTermBase):
    """Restore each resetting environment to a start instant of a reference painting of the library.

    Before drawing, the fidelity reached by the episode each environment just finished is credited to its family.
    The running fidelity of each family is logged as ``Metrics/family/<strokes>_<shape>/<start>/fidelity`` and its
    probability as ``Library/<strokes>_<shape>/<start>/prob``.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._assets = bank_assets(env)
        self.data = load_library(Path(cfg.params["path"]), self._assets)
        self.names = family_names()
        holdout = self.data["holdout"]
        # rows of the paintings of each family without its start type, for training and for evaluation
        kind = (self.data["strokes"] - 1) * len(SHAPES) + self.data["shape"]
        kinds = MAX_STROKES * len(SHAPES)
        self._rows = {
            split: [(mask & (kind == index)).nonzero().flatten() for index in range(kinds)]
            for split, mask in (("train", ~holdout), ("holdout", holdout))
        }
        shares = torch.tensor(cfg.params.get("start_shares", (0.4, 0.6)))
        counts = torch.tensor([len(rows) > 0 for rows in self._rows["train"]], dtype=torch.float)
        self.sampler = FamilySampler(
            (shares[:, None] * counts[None, :] / counts.sum().clamp(min=1)).flatten(), **cfg.params.get("sampling", {})
        )
        # split and start type every episode is drawn from when set, bypassing the family probabilities
        self._forced: tuple[str, str] | None = None
        # painting, start slot, family and sheet height change of each environment; -1 before its first restore
        self.rows = torch.full((env.num_envs,), -1, dtype=torch.long)
        self.slots = torch.zeros(env.num_envs, dtype=torch.long)
        self.families = torch.zeros(env.num_envs, dtype=torch.long)
        self.shift = torch.zeros(env.num_envs, device=env.device)
        # position of the sheet height in a simulation state
        robot = env.scene.articulations["robot"]
        offset = ROOT_STATE_DIM + 2 * robot.num_joints
        self._sheet_z = offset + ROOT_STATE_DIM * list(env.scene.rigid_objects).index("sheet") + 2

    def force(self, split: str | None, start: str = "begin"):
        """Start every episode from a split (``train`` or ``holdout``) and a start type, or from the usual draws
        with ``None``."""
        self._forced = None if split is None else (split, start)

    def reset(self, env_ids: torch.Tensor | None = None):
        log = self._env.extras.setdefault("log", {})
        for index, name in enumerate(self.names):
            if self.sampler.scored[index]:
                log[f"Metrics/family/{name}/fidelity"] = self.sampler.scores[index].item()
                log[f"Library/{name}/prob"] = self.sampler.probs[index].item()

    def start(self, env_ids: torch.Tensor) -> dict[str, torch.Tensor]:
        """Paint state of the starts last restored in some environments: mechanical state, window, target, canvas
        painted so far, load and paint laid outside the window."""
        data, device = self.data, self._env.device
        rows = self.rows[env_ids.cpu()]
        steps = data["start_step"][rows, self.slots[env_ids.cpu()]]
        target = data["target"][rows].to(device).float() / 255.0
        painted = data["stamp"][rows].to(device) <= steps.to(device)[:, None, None]
        window = data["window"][rows].to(device).clone()
        window[:, 2] += self.shift[env_ids]
        return {
            "rigid": data["rigid"][rows, steps].to(device),
            "window": window,
            "target": target,
            "canvas": target * painted,
            "load": data["load"][rows, steps].to(device),
            "outside": data["outside"][rows, steps].to(device),
        }

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        path: str,
        command_name: str = "paint",
        start_shares: tuple[float, float] = (0.4, 0.6),
        sampling: dict | None = None,
        sheet_shift: float = 0.0,
    ):
        env_ids = env.scene._ALL_INDICES[env_ids]
        ids = env_ids.cpu()
        command: PaintCommand = env.command_manager.get_term(command_name)
        # environments restored for the first time have no finished episode
        finished = self.rows[ids] >= 0
        if self._forced is None and finished.any():
            self.sampler.update(self.families[ids][finished], command.metrics["fidelity"][env_ids].cpu()[finished])

        data = self.data
        if self._forced is None:
            families = torch.multinomial(self.sampler.probs, len(ids), replacement=True)
            split = "train"
        else:
            split, start = self._forced
            present = torch.tensor([len(rows) > 0 for rows in self._rows[split]], dtype=torch.float)
            kinds = torch.multinomial(present, len(ids), replacement=True)
            families = STARTS.index(start) * len(present) + kinds
        kinds = len(self._rows[split])
        rows = torch.empty(len(ids), dtype=torch.long)
        for kind in (families % kinds).unique().tolist():
            drawn = families % kinds == kind
            pool = self._rows[split][kind]
            rows[drawn] = pool[torch.randint(0, len(pool), (int(drawn.sum()),))]
        # slot 0 is the beginning of the execution, the next ones are instants along it
        slots = torch.randint(1, data["start_step"].shape[1], (len(ids),))
        slots = torch.where(families // kinds == STARTS.index("begin"), 0, slots)

        states = data["start_state"][rows, slots].to(env.device)
        shift = torch.empty(len(ids), device=env.device).uniform_(-sheet_shift, sheet_shift)
        states[:, self._sheet_z] += shift
        set_reset_state(env, states, env_ids, self._assets, is_relative=True)
        self.rows[ids], self.slots[ids], self.families[ids] = rows, slots, families
        self.shift[env_ids] = shift
