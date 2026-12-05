"""Every kept model of `docs/runs/` loads strictly into the runner today's code builds for its task.

A kept model is a folder `docs/runs/politic_<a|b>/DD-MM-YYYY_<Model>/` holding its `model_<n>.pt`, the `run.json`
and `params/` of its RSL-RL log directory (the task is read from `run.json`), `NOTE.md` and `report.pdf`.
Each folder is checked by `tools/reload_model.py` in its own process (Isaac Sim, one headless environment): minutes
per model, nothing launched while `docs/runs/` holds none.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

DALI = Path(__file__).resolve().parents[1]
RUNS = DALI / "docs" / "runs"
KEPT = sorted(p for p in RUNS.glob("politic_*/*") if p.is_dir())


def test_kept_folders_are_complete():
    for folder in KEPT:
        names = {p.name for p in folder.iterdir()}
        assert {"run.json", "params", "NOTE.md"} <= names, f"{folder.name}: missing {set(names)}"
        assert list(folder.glob("model_*.pt")), f"{folder.name}: no model_<n>.pt"


@pytest.mark.parametrize("folder", KEPT, ids=[p.name for p in KEPT])
def test_kept_model_reloads(folder: Path):
    task = json.loads((folder / "run.json").read_text(encoding="utf-8"))["task"]
    checkpoints = [str(p) for p in sorted(folder.glob("model_*.pt"))]
    out = subprocess.run(
        [sys.executable, str(DALI / "tools" / "reload_model.py"), "--task", task, *checkpoints],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "OMNI_KIT_ACCEPT_EULA": "yes"},
    )
    lines = [line for line in out.stdout.splitlines() if line.startswith("[reload]")]
    assert out.returncode == 0 and len(lines) == len(checkpoints), out.stdout[-3000:] + out.stderr[-2000:]
