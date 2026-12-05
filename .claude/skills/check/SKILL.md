---
name: check
description: Runs the leo checks - pytest of isaaclab/, of each dali-rl package (isaacbrush, dali, orchestrator) and the cross-package tests of dali-rl/tests, in the Isaac Lab venv, plus ruff when it is installed - and reports what fails. Use after any code change before saying it is done, before a commit, or when the user says "lance les tests", "vérifie", "c'est propre ?".
---

# Check the tree

```powershell
$py = "C:\il_test\env_isaaclab\Scripts\python.exe"
& $py .claude\skills\check\scripts\check.py                  # everything
& $py .claude\skills\check\scripts\check.py tests -k drats   # the pytest suites, args passed through
& $py .claude\skills\check\scripts\check.py isaacbrush       # one suite: isaaclab, isaacbrush, dali, orchestrator, cross
& $py .claude\skills\check\scripts\check.py lint             # ruff, skipped when the venv has none
```

- Each suite runs from its own folder, as `CLAUDE.md` says; a package's tests run without the
  rest of the repo.
- The packages are installed in editable mode in the venv. If every suite fails at import
  (`No module named …`), the editable installs point to another checkout: `& $py -m pip list
  --editable` shows where; reinstalling is the install line of `CLAUDE.md`, done on the user's
  go since it changes the shared venv.
- Every step runs even when an earlier one fails; a summary closes.

## Reporting

Say plainly what passed and what failed, with the failing test names and the first error lines.
A failure that predates the change (compare with the last known run, or `git stash` only if the
user agrees) is reported as pre-existing, not silently ignored. Never call a change done while a
step it touches fails.
