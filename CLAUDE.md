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
- `isaaclab/` — Isaac Lab 3 external project (layout of `isaaclab --new`): package `leo`, tasks
  under `src/leo/tasks/<family>/config/<robot>/` (manager-based workflow, `agents/` configs),
  discovered by the `isaaclab` CLI through the `isaaclab.tasks` entry point. Tasks build on the
  maintained Isaac Lab tasks (`isaaclab_tasks.core.*`) and override only what differs.
- `rembrandt-vision/` — photo → caricature model.

Outside `isaaclab/`, everything is still a skeleton: empty files are placeholders, not omissions.
One mechanism per idea; what is not used is deleted, not kept "just in case".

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
  `dali-rl/tests/`.
- Runs: one run = one dated, named subfolder of `dali-rl/outputs/` holding the resolved config,
  checkpoints and logs; `outputs/` is never versioned. An ablation or test run is named as such
  (`<date>_exp_<name>`). A diagnostic script written for one experiment lives in that run's
  directory, never in `tools/` or `scripts/`.
- `tools/` is not read by humans: no essay docstrings, no cross-references to other files or
  docs, no run history — a one-line "what it is" per function is enough.
- Update `dali-rl/ARCHITECTURE.md` whenever a structuring module is added. Delete a folder's
  `.gitkeep` once it holds a real file.
- Isaac Lab environment code (scene, task, MDP terms) lives in `isaaclab/`.
  `dali-rl/packages/isaacbrush` has no role yet — ask before putting code there.
- Isaac Lab 3 differs from older docs and examples: before using an Isaac Lab API, read the
  current source or the skills in `C:\il_test\IsaacLab\skills\` (e.g. `create-environments`,
  `plan-manipulation-tasks`, `train-rl-agents`).

## Running

- Host: Windows 11 (PowerShell), RTX 5070 12 GB. Stack: Isaac Lab 3.x source checkout in
  `C:\il_test\IsaacLab`, venv `C:\il_test\env_isaaclab` (Python 3.12, Isaac Sim 6.2 pip,
  PyTorch 2.11 / CUDA 13.0). Default physics backend: Newton / MuJoCo-Warp. 12 GB VRAM is below
  the documented minimum, so keep parallel-env counts and rendering settings conservative.
- `$py = "C:\il_test\env_isaaclab\Scripts\python.exe"`; `$il = "C:\il_test\env_isaaclab\Scripts\isaaclab.exe"`.
  - Install `leo` (once): `& $py -m pip install --no-deps -e isaaclab`.
  - Tests: from `isaaclab/`, `& $py -m pytest`.
  - Train: set `$env:OMNI_KIT_ACCEPT_EULA = "yes"`, `cd` into the run folder
    `dali-rl/outputs/<date>_<name>` (logs land in `./logs/rsl_rl/<experiment>/`), then
    `& $il train --rl_library rsl_rl --task Leo-Brush-Franka --num_envs <n> --max_iterations <n> --run_name <name>`.
  - Play: `& $il play --rl_library rsl_rl --task Leo-Brush-Franka --num_envs 16 --checkpoint <path>\model_<n>.pt --viz kit`.
- Isaac Sim's first launch and every environment build take minutes (shader and Warp kernel
  compilation, reset-bank prefill); run long commands in the background.
