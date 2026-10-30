# Leo — agent context

Read first, in this order: `README.md` (the project and its three bricks), `dali-rl/ARCHITECTURE.md`
(where code goes), `dali-rl/CONTRACTS.md` (the frozen interfaces — what a change must respect),
`isaaclab/README.md` (the simulation repo layout and target versions).

## What this repo is

A robot arm that paints a caricature from a photo, learning the brush gesture by reinforcement
learning in Isaac Lab. Three bricks: photo → stylised painting model (`rembrandt-vision`), visual
planner choosing the next stroke, low-level RL policy turning a target stroke into motor commands
(angle, speed, brush pressure). Folders:

- `dali-rl/` — RL training repo: `packages/isaacbrush` (environment side), `packages/dali`
  (learning side), plus `scripts/`, `tools/`, `tests/`, `notebooks/`, `docs/`, `outputs/`.
- `isaaclab/` — Isaac Lab extensions for the arm: `leo_assets` (robot definition) and `leo_tasks`
  (gym-registered tasks, `direct` workflow, one folder per task with its `agents/` configs).
- `rembrandt-vision/` — photo → caricature model.

Everything is still a skeleton: empty files are placeholders, not omissions. One mechanism per
idea; what is not used is deleted, not kept "just in case".

## Conventions

- French in chat and prose docs (README, ARCHITECTURE, CONTRACTS, `docs/`), English in code,
  identifiers and commits. Conventional commits, no Claude trailer.
- Every code file opens with a docstring saying what it is for; inline comments explain the
  code's logic, never a numeric choice or a run's history. Numbers and rationale go to `docs/`.
- No explanatory comments about runs or design choices in code. Comments exist only to make
  reading easy — say what a variable or block *is* (e.g. `# brush tip height`,
  `# progress toward target stroke`), never why a number or approach was picked, and never
  reference a specific run or fix.
- No new observation, action, reward term, termination, config key or checkpoint/log field
  without its line in `dali-rl/CONTRACTS.md`. A contract change is a versioned, major change.
- `dali` never imports `isaacbrush` (nor the reverse); they meet only through the environment
  contract. `scripts/` → `dali` and `isaacbrush` → Isaac Lab / PyTorch, never the other way.
- `scripts/` are thin entry points (parse args, load config, call packages): no business logic.
  `notebooks/` are throwaway: anything that becomes stable moves into `packages/`.
- Config lives in `cfg/` (or the Isaac Lab config classes), not hard-coded in sources.
- A package's tests run without the rest of the repo; cross-package and contract tests go in
  `dali-rl/tests/`. Each Isaac Lab extension keeps its `docs/CHANGELOG.rst` and `config/extension.toml`
  version in sync with its changes.
- Runs: one run = one dated, named subfolder of `dali-rl/outputs/` holding the resolved config,
  checkpoints and logs; `outputs/` is never versioned. An ablation or test run is named as such
  (`<date>_exp_<name>`). A diagnostic script written for one experiment lives in that run's
  directory, never in `tools/` or `scripts/`.
- `tools/` is not read by humans: no essay docstrings, no cross-references to other files or
  docs, no run history — a one-line "what it is" per function is enough.
- Update `dali-rl/ARCHITECTURE.md` whenever a structuring module is added. Delete a folder's
  `.gitkeep` once it holds a real file.
- Open point: the split between `dali-rl/packages/isaacbrush` and `isaaclab/source/leo_tasks`
  (both touch the Isaac Lab environment) is not decided — ask before putting environment code in
  either.

## Running

- Host: Windows 11 (PowerShell), RTX 5070 12 GB. Target stack: Isaac Lab 3.0.0, Isaac Sim 6.2,
  Python 3.12, PyTorch 2.11 / CUDA 13.0. 12 GB VRAM is below the documented minimum, so keep
  parallel-env counts and rendering settings conservative until tested.
- No install, train, play or test command is fixed yet. When one is, record it here and in
  `dali-rl/README.md`; do not invent commands in the meantime.
