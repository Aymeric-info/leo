"""Reset term restoring starts drawn from several banks of recorded states, with a success rate per bank.

Adapted from the ``MultiResetManager`` of UW Lab's OmniReset task
(https://github.com/UW-Lab/UWLab, BSD-3-Clause, Copyright (c) 2024-2026 The UW Lab Project Developers).

A bank is a ``.pt`` file holding ``{"assets": [...], "state": Tensor[num_states, state_dim]}``, the states laid out
by :func:`isaaclab_tasks.core.lift.mdp.utils.get_reset_state` relative to the environment origins. Each reset draws
a bank per environment with the configured probabilities, then a state of that bank uniformly.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import EventTermCfg, ManagerTermBase

from isaaclab_tasks.core.lift.mdp.utils import set_reset_state

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .maneuver import ManeuverCommand


def bank_assets(env: ManagerBasedRLEnv) -> list[str]:
    """Scene assets saved in a bank state, in the order of the state layout."""
    return list(env.scene.articulations) + list(env.scene.rigid_objects)


def load_bank(path: Path, assets: list[str], device: str) -> torch.Tensor:
    """States of a bank file, checked against the scene assets."""
    if not path.is_file():
        raise FileNotFoundError(f"Reset bank '{path}' not found: record it with scripts/record_reset_banks.py.")
    data = torch.load(path, map_location=device)
    if data["assets"] != assets:
        raise ValueError(f"Reset bank '{path}' holds assets {data['assets']}, the scene has {assets}.")
    return data["state"]


class MultiResetManager(ManagerTermBase):
    """Restore each resetting environment to a state drawn from one of several banks.

    Before drawing, the outcome of the episode each environment just finished (the sticky success flag of the
    maneuver command) is credited to the bank it was drawn from. The success rate of each bank over its last
    episodes is logged as ``Metrics/bank/<name>/success_rate``.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        bank_dir = Path(cfg.params["bank_dir"])
        self.bank_names: list[str] = list(cfg.params["banks"])
        probs = cfg.params.get("probs") or [1.0] * len(self.bank_names)
        if len(probs) != len(self.bank_names):
            raise ValueError("MultiResetManager needs one probability per bank.")
        self._assets = bank_assets(env)
        self._states = [load_bank(bank_dir / f"{name}.pt", self._assets, env.device) for name in self.bank_names]
        self._probs = torch.tensor(probs, dtype=torch.float, device=env.device)
        self._probs /= self._probs.sum()

        # bank each environment is playing, -1 before its first restore
        self.bank_ids = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        # outcomes of the last episodes of each bank, as a ring buffer
        history = cfg.params.get("history", 100)
        self._outcomes = torch.zeros(len(self.bank_names), history, device=env.device)
        self._pointer = [0] * len(self.bank_names)
        self._count = [0] * len(self.bank_names)

    def reset(self, env_ids: torch.Tensor | None = None):
        log = self._env.extras.setdefault("log", {})
        for index, name in enumerate(self.bank_names):
            if self._count[index] > 0:
                rate = self._outcomes[index, : self._count[index]].mean().item()
                log[f"Metrics/bank/{name}/success_rate"] = rate

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor,
        bank_dir: str,
        banks: list[str],
        probs: list[float] | None = None,
        command_name: str = "maneuver",
        history: int = 100,
    ):
        env_ids = env.scene._ALL_INDICES[env_ids]
        command: ManeuverCommand = env.command_manager.get_term(command_name)
        self._credit(self.bank_ids[env_ids], command.succeeded[env_ids])

        draws = torch.multinomial(self._probs, len(env_ids), replacement=True)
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
