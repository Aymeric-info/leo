#!/usr/bin/env python3
"""The tree's checks in one go: pytest of `isaaclab/`, of each package of `dali-rl/packages/`, then the
cross-package tests of `dali-rl/tests/`, each in its own folder with the Isaac Lab venv python, and ruff
when it is installed in that venv.

    check.py                     everything
    check.py lint                ruff only (skipped when ruff is missing)
    check.py tests [pytest args] the pytest suites only, the arguments passed to each
    check.py <suite> [args]      one suite: isaaclab, isaacbrush, dali, orchestrator, cross

Every step runs even when an earlier one fails; a summary closes; the exit status is non-zero on a failure.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
PY = Path(r"C:\il_test\env_isaaclab\Scripts\python.exe")
SUITES = {
    "isaaclab": (ROOT / "isaaclab", []),
    "isaacbrush": (ROOT / "dali-rl" / "packages" / "isaacbrush", []),
    "dali": (ROOT / "dali-rl" / "packages" / "dali", []),
    "orchestrator": (ROOT / "dali-rl" / "packages" / "orchestrator", []),
    "cross": (ROOT / "dali-rl", ["tests"]),
}
LINT_PATHS = ["dali-rl/packages", "dali-rl/scripts", "dali-rl/tools", "dali-rl/tests", "isaaclab"]


def step(name: str, cmd: list[str], cwd: Path) -> tuple[str, bool]:
    print(f"-- {name}  ({cwd.relative_to(ROOT).as_posix() or '.'})", flush=True)
    start = time.time()
    code = subprocess.run(cmd, cwd=cwd).returncode
    # pytest exits 5 when it collects nothing
    ok = code == 0 or (code == 5 and "pytest" in cmd)
    return f"{'ok  ' if ok else 'FAIL'}  {name}  ({time.time() - start:.0f} s, exit {code})", ok


def has_ruff() -> bool:
    return subprocess.run([str(PY), "-m", "ruff", "--version"], capture_output=True).returncode == 0


def main() -> None:
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    extra = sys.argv[2:]
    summary, ok = [], True
    if what in ("all", "lint"):
        if has_ruff():
            line, good = step("ruff check", [str(PY), "-m", "ruff", "check", *LINT_PATHS], ROOT)
            summary.append(line)
            ok &= good
        else:
            summary.append("skip  ruff (not installed in the venv)")
    suites = SUITES if what in ("all", "tests") else {what: SUITES[what]} if what in SUITES else {}
    if what not in ("all", "lint", "tests") and not suites:
        raise SystemExit(f"unknown step {what!r}: all, lint, tests or one of {', '.join(SUITES)}")
    for name, (cwd, args) in suites.items():
        line, good = step(f"pytest {name}", [str(PY), "-m", "pytest", "-q", *args, *extra], cwd)
        summary.append(line)
        ok &= good
    print("-- summary")
    print("\n".join(summary))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
