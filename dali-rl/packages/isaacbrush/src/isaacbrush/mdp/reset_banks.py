"""Reset term restoring starts drawn from the banks of recorded states of one or several maneuvers.

Adapted from the ``MultiResetManager`` of UW Lab's OmniReset task
(https://github.com/UW-Lab/UWLab, BSD-3-Clause, Copyright (c) 2024-2026 The UW Lab Project Developers).

A bank is a ``.pt`` file holding ``{"assets": [...], "state": Tensor[num_states, state_dim]}``, the states laid out
by :func:`isaaclab_tasks.core.lift.mdp.utils.get_reset_state` relative to the environment origins; the banks of a
maneuver are the files of its folder. Each reset draws, per environment, a maneuver, then one of its banks, then a
state of that bank uniformly. The maneuvers are drawn with equal probabilities, or by DRATS (see
:class:`.drats.DratsSampler`) from the returns of their episodes. The banks of a maneuver are drawn with equal
probabilities, or, with a curriculum (see :class:`.curriculum.BankCurriculum`), by the level that maneuver has reached
over its banks ordered from the nearest to the farthest from the goal.

A bank is named ``<maneuver>/<bank>``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import EventTermCfg, ManagerTermBase

from isaaclab_tasks.core.lift.mdp.utils import set_reset_state

from .curriculum import BankCurriculum, maneuver_settings
from .drats import DratsSampler
from .maneuver_cfg import MANEUVERS

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .maneuver import ManeuverCommand


def bank_assets(env: ManagerBasedRLEnv) -> list[str]:
    """Scene assets saved in a bank state, in the order of the state layout."""
    return list(env.scene.articulations) + list(env.scene.rigid_objects)


def bank_keys(maneuvers: dict[str, list[str]]) -> list[str]:
    """Names ``<maneuver>/<bank>`` of the banks of the maneuvers, in their order."""
    return [f"{maneuver}/{bank}" for maneuver, banks in maneuvers.items() for bank in banks]


def load_bank(path: Path, assets: list[str], device: str) -> torch.Tensor:
    """States of a bank file, checked against the scene assets."""
    if not path.is_file():
        raise FileNotFoundError(f"Reset bank '{path}' not found: record it with scripts/record_reset_banks.py.")
    data = torch.load(path, map_location=device)
    if data["assets"] != assets:
        raise ValueError(f"Reset bank '{path}' holds assets {data['assets']}, the scene has {assets}.")
    return data["state"]


class MultiResetManager(ManagerTermBase):
    """Restore each resetting environment to a state drawn from the banks of one of the task's maneuvers.

    Before drawing, the outcome of the episode each environment just finished (the sticky success flag of the
    maneuver command) is credited to the bank it was drawn from, and its return to its maneuver. The success rate of
    each bank over its last episodes is logged as ``Metrics/bank/<maneuver>/<bank>/success_rate``; a curriculum logs
    ``Curriculum/<maneuver>/level`` (in banks) and ``Curriculum/<maneuver>/success`` (rate of the last window); DRATS
    logs ``DRATS/<maneuver>/{prob, gap, return}``.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        bank_dir = Path(cfg.params["bank_dir"])
        maneuvers: dict[str, list[str]] = dict(cfg.params["maneuvers"])
        unknown = set(maneuvers) - set(MANEUVERS)
        if unknown:
            raise ValueError(f"Unknown maneuvers {sorted(unknown)}, expected some of {MANEUVERS}.")
        self.maneuver_names = list(maneuvers)
        self.bank_names = bank_keys(maneuvers)
        curriculum = cfg.params.get("curriculum")
        self.curricula = [
            BankCurriculum(len(banks), **maneuver_settings(curriculum, name)) if curriculum else None
            for name, banks in maneuvers.items()
        ]
        drats = cfg.params.get("drats")
        self.drats = DratsSampler(self.maneuver_names, **drats) if drats else None
        # bank played by every environment when set, bypassing the draws
        self._forced: int | None = None
        self._assets = bank_assets(env)
        self._states = [load_bank(bank_dir / f"{name}.pt", self._assets, env.device) for name in self.bank_names]

        # index among the task's maneuvers of each bank's maneuver
        self._bank_maneuver = torch.tensor(
            [index for index, banks in enumerate(maneuvers.values()) for _ in banks], device=env.device
        )
        # index in MANEUVERS of each bank's maneuver
        self._bank_one_hot_index = torch.tensor(
            [MANEUVERS.index(name) for name, banks in maneuvers.items() for _ in banks], device=env.device
        )
        # bank each environment is playing, -1 before its first restore
        self.bank_ids = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        # outcomes of the last episodes of each bank, as a ring buffer
        history = cfg.params.get("history", 100)
        self._outcomes = torch.zeros(len(self.bank_names), history, device=env.device)
        self._pointer = [0] * len(self.bank_names)
        self._count = [0] * len(self.bank_names)

    def maneuver_ids(self, env_ids: torch.Tensor | slice = slice(None)) -> torch.Tensor:
        """Index in :data:`MANEUVERS` of the maneuver each environment plays, -1 before its first restore."""
        ids = self.bank_ids[env_ids]
        return torch.where(ids >= 0, self._bank_one_hot_index[ids.clamp(min=0)], -1)

    def reset(self, env_ids: torch.Tensor | None = None):
        log = self._env.extras.setdefault("log", {})
        for index, name in enumerate(self.bank_names):
            if self._count[index] > 0:
                rate = self._outcomes[index, : self._count[index]].mean().item()
                log[f"Metrics/bank/{name}/success_rate"] = rate
        for name, curriculum in zip(self.maneuver_names, self.curricula):
            if curriculum is not None:
                log[f"Curriculum/{name}/level"] = curriculum.level
                log[f"Curriculum/{name}/success"] = curriculum.rate
        if self.drats is not None:
            for index, name in enumerate(self.maneuver_names):
                log[f"DRATS/{name}/prob"] = self.drats.probs[index].item()
                log[f"DRATS/{name}/gap"] = self.drats.gaps[index].item()
                log[f"DRATS/{name}/return"] = self.drats.returns[index].item()

    def force_bank(self, name: str | None):
        """Start every episode from the bank ``name`` (``<maneuver>/<bank>``), or from the usual draws with ``None``."""
        self._forced = None if name is None else self.bank_names.index(name)

    def maneuver_probs(self) -> torch.Tensor:
        """Probability of each maneuver of the task for the next resets, shape (num_maneuvers,)."""
        if self.drats is not None:
            return self.drats.probs.float().to(self.device)
        return torch.full((len(self.maneuver_names),), 1.0 / len(self.maneuver_names), device=self.device)

    def probs(self) -> torch.Tensor:
        """Probability of each bank for the next resets, shape (num_banks,)."""
        if self._forced is not None:
            return torch.nn.functional.one_hot(torch.tensor(self._forced), len(self.bank_names)).float().to(self.device)
        maneuver_probs = self.maneuver_probs()
        probs = torch.empty(len(self.bank_names), device=self.device)
        for index, curriculum in enumerate(self.curricula):
            banks = (self._bank_maneuver == index).nonzero().flatten()
            within = curriculum.probs(self.device) if curriculum is not None else torch.full(
                (len(banks),), 1.0 / len(banks), device=self.device
            )
            probs[banks] = maneuver_probs[index] * within
        return probs

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        bank_dir: str,
        maneuvers: dict[str, list[str]],
        command_name: str = "maneuver",
        history: int = 100,
        curriculum: dict | None = None,
        drats: dict | None = None,
    ):
        env_ids = env.scene._ALL_INDICES[env_ids]
        command: ManeuverCommand = env.command_manager.get_term(command_name)
        played, succeeded = self.bank_ids[env_ids], command.succeeded[env_ids]
        self._credit(played, succeeded)
        # environments restored for the first time have no finished episode
        finished = played >= 0
        if self._forced is None:
            maneuver = self._bank_maneuver[played[finished]]
            for index, curriculum in enumerate(self.curricula):
                if curriculum is not None:
                    curriculum.update(succeeded[finished][maneuver == index])
            if self.drats is not None:
                # the reward manager still holds the sums of the episodes that just ended
                returns = env.reward_manager._episode_sum_buf[env_ids[finished]].sum(dim=1)
                self.drats.update(maneuver, returns)

        draws = torch.multinomial(self.probs(), len(env_ids), replacement=True)
        for index, states in enumerate(self._states):
            ids = env_ids[draws == index]
            if len(ids) == 0:
                continue
            rows = torch.randint(0, states.shape[0], (len(ids),), device=env.device)
            set_reset_state(env, states[rows], ids, self._assets, is_relative=True)
        self.bank_ids[env_ids] = draws

    def _credit(self, played: torch.Tensor, succeeded: torch.Tensor):
        """Append the episode outcomes to the history of the bank each episode was drawn from."""
        size = self._outcomes.shape[1]
        for index in range(len(self.bank_names)):
            outcomes = succeeded[played == index].float()[-size:]
            count = len(outcomes)
            if count == 0:
                continue
            slots = (self._pointer[index] + torch.arange(count, device=outcomes.device)) % size
            self._outcomes[index, slots] = outcomes
            self._pointer[index] = (self._pointer[index] + count) % size
            self._count[index] = min(self._count[index] + count, size)
