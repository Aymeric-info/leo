"""The domain-randomization profile: load, override, read strictly.

`load(dr)` reads the ``dr`` field of a task's environment configuration: ``profile`` (a file name under
``packages/isaacbrush/cfg/dr/``, without ``.yaml``, or a path to a yaml; default ``reference``) and every other key,
which overrides the profile's key at the same path. An override must name a key the profile has, so a typo fails at
load instead of leaving the world nominal. ``None`` gives ``None``: no randomizer.

`Section` is a node of the merged profile. Its readers (`flag`, `number`, `pair`, `sub`) mark the keys they read;
`done()` raises on any key no reader took, so every number in the profile has exactly one reader in the code. The
modules read every key of their sections whether the group is enabled or not.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import yaml

PROFILE_DIR = Path(__file__).resolve().parents[3] / "cfg" / "dr"
DEFAULT_PROFILE = "reference"


def _override(base: dict, patch: dict, path: str) -> dict:
    out = dict(base)
    for key, value in patch.items():
        where = f"{path}.{key}"
        if key not in base:
            raise KeyError(f"dr override {where}: the profile has no such key")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise TypeError(f"dr override {where}: the profile holds a group here")
            out[key] = _override(base[key], value, where)
        else:
            out[key] = value
    return out


def profile_path(profile: str) -> Path:
    path = Path(profile)
    if path.suffix in (".yaml", ".yml"):
        return path
    return PROFILE_DIR / f"{profile}.yaml"


def merged(dr: dict | None) -> dict | None:
    """The profile of ``dr`` with its overrides, as plain containers, or ``None``."""
    if dr is None:
        return None
    raw = copy.deepcopy(dict(dr))
    path = profile_path(str(raw.pop("profile", DEFAULT_PROFILE)))
    if not path.is_file():
        available = sorted(p.stem for p in PROFILE_DIR.glob("*.yaml"))
        raise FileNotFoundError(f"dr.profile: no {path} (profiles: {available})")
    base = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return _override(base, raw, "dr")


def load(dr: dict | None) -> Section | None:
    """The merged profile of ``dr``, or ``None`` without one."""
    data = merged(dr)
    return None if data is None else Section(data, "dr")


class Section:
    """A node of the profile; every key read once, `done()` checks none is left."""

    def __init__(self, data: dict, path: str) -> None:
        if not isinstance(data, dict):
            raise TypeError(f"{path}: expected a group, got {data!r}")
        self.data = data
        self.path = path
        self._read: set[str] = set()

    def _take(self, key: str) -> Any:
        if key not in self.data:
            raise KeyError(f"{self.path}.{key}: missing from the domain-randomization profile")
        self._read.add(key)
        return self.data[key]

    def sub(self, key: str) -> Section:
        return Section(self._take(key), f"{self.path}.{key}")

    def flag(self, key: str = "enabled") -> bool:
        value = self._take(key)
        if not isinstance(value, bool):
            raise TypeError(f"{self.path}.{key}: expected true/false, got {value!r}")
        return value

    def number(self, key: str, *, low: float = -math.inf) -> float:
        value = float(self._take(key))
        if value < low:
            raise ValueError(f"{self.path}.{key}: {value} is below {low}")
        return value

    def pair(self, key: str, *, low: float = -math.inf) -> tuple[float, float]:
        """A ``[lo, hi]`` range with ``low <= lo <= hi``."""
        value = self._take(key)
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"{self.path}.{key}: expected [lo, hi], got {value!r}")
        lo, hi = float(value[0]), float(value[1])
        if not low <= lo <= hi:
            raise ValueError(f"{self.path}.{key}: expected {low} <= lo <= hi, got [{lo}, {hi}]")
        return lo, hi

    def done(self) -> None:
        left = sorted(set(self.data) - self._read)
        if left:
            raise KeyError(f"{self.path}: keys no module reads: {left}")
