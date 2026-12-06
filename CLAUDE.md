# Leo — agent context

Read first, in this order: `README.md` (the project and its three bricks), `dali-rl/docs/ARCHITECTURE.md`
(where code goes), `dali-rl/docs/CONTRACTS.md` (the frozen interfaces — what a change must respect),
`isaaclab/README.md` (the simulation repo layout and target versions).

## What this repo is

A robot arm that paints a caricature from a photo, learning the brush gesture by reinforcement
learning in Isaac Lab. Three bricks: photo → stylised painting model (`rembrandt-vision`), visual
planner choosing the next stroke, low-level RL policy turning a target stroke into motor commands
(angle, speed, brush pressure). Folders:

- `dali-rl/` — RL training repo: `packages/isaacbrush` (task side: task registration and
  configs under `src/isaacbrush/tasks/<robot>/`, MDP terms in `mdp/`, reset banks in `banks/`,
  domain randomization common to A and B in `dr/` with its profiles in `cfg/dr/`;
  manager-based workflow, discovered by the `isaaclab` CLI through the `isaaclab.tasks` entry
  point), `packages/dali` (learning side: agent configs, RMA common to A and B in `rma.py`), `packages/orchestrator` (non-learned state machine switching
  between policies A and B, pure Python), plus `scripts/`, `tools/`, `tests/`,
  `notebooks/`, `docs/`, `outputs/`. Tasks build on the maintained Isaac Lab tasks
  (`isaaclab_tasks.core.*`) and override only what differs.
- `isaaclab/` — Isaac Lab 3 external project, package `leo`: the simulated world only (scenes,
  props, physics settings, e.g. `leo.brush.scene`). No tasks, no MDP terms, no algorithms.
- `rembrandt-vision/` — photo → caricature model.

Empty files and `.gitkeep` folders are placeholders, not omissions.
One mechanism per idea; what is not used is deleted, not kept "just in case".

## Conventions

- French in chat and prose docs (README, ARCHITECTURE, CONTRACTS, `docs/`), English in code,
  identifiers and commits. Conventional commits, no Claude trailer.
- Every code file opens with a docstring saying what it is for; inline comments explain the
  code's logic, never a numeric choice or a run's history. Numbers and rationale go to `docs/RL/`.
- No explanatory comments about runs or design choices in code. Comments exist only to make
  reading easy — say what a variable or block *is* (e.g. `# brush tip height`,
  `# progress toward target stroke`), never why a number or approach was picked, and never
  reference a specific run or fix.
- No new observation, action, reward term, termination, config key or checkpoint/log field
  without its line in `dali-rl/docs/CONTRACTS.md`. A contract change is a versioned, major change.
- `dali` never imports `isaacbrush` (nor the reverse); they meet only through the environment
  contract (a task registration names its agent config by string, `dali.<module>:<Class>`).
  `scripts/` → `dali` and `isaacbrush` → `leo` → Isaac Lab / PyTorch, never the other way.
- `scripts/` are thin entry points (parse args, load config, call packages): no business logic.
  `notebooks/` are throwaway: anything that becomes stable moves into `packages/`.
- Config lives in `cfg/` (or the Isaac Lab config classes), not hard-coded in sources.
- A package's tests run without the rest of the repo; cross-package and contract tests go in
  `dali-rl/tests/`.
- Runs: one run = one dated, named subfolder of `dali-rl/outputs/politic_<a|b>/` holding the resolved
  config, checkpoints and logs; `outputs/` is never versioned. Experiment, ablation and test runs go in
  `outputs/politic_<a|b>/exp/<MM-DD-YYYY-hh-mm>-<name>` (what `notebooks/launch.ipynb` creates, with its
  readable `metrics.log`); orchestrator missions, which play A and B together, go in
  `outputs/orchestrator/exp/<MM-DD-YYYY-hh-mm>-<name>`. A wave of arms is one dated campaign folder
  holding its `CARD.md` and one run subfolder per arm. A diagnostic script written for one experiment lives in that run's
  directory, never in `tools/` or `scripts/`.
- No markdown without the user's consent: propose in chat and wait; a digest, a plan or a summary
  goes in chat. A hook asks the user before any `.md` write outside `dali-rl/outputs/`.
- `dali-rl/docs/` holds `ARCHITECTURE.md`, `CONTRACTS.md`, `RL/` (the current design of `WORLD`,
  `POLICY_A`, `POLICY_B`, `ORCHESTRATOR`, `SIM2REAL`, never history), `runs/` and `media/`, nothing else. Lessons
  from failures go to `.claude/skills/run-diagnosis/references/failure-modes.md`.
- Kept models: a finished model moves by hand, on the user's approval, into
  `dali-rl/docs/runs/politic_<a|b>/DD-MM-YYYY_<Model>/`: its `model_<n>.pt` with the `run.json` and
  `params/` of its run, `NOTE.md` (what it adds and removes against the previous one), `report.pdf`
  (architecture and results). Media worth keeping go to `dali-rl/docs/media/`, same rule.
  `dali-rl/tests/test_kept_models.py` reloads every kept model into today's code (minutes per model):
  before reshaping an observation, an action, a network or a reward term, make sure it still passes;
  if it cannot, ask.
- `tools/` is not read by humans: no essay docstrings, no cross-references to other files or
  docs, no run history — a one-line "what it is" per function is enough.
- Update `dali-rl/docs/ARCHITECTURE.md` whenever a structuring module is added. Delete a folder's
  `.gitkeep` once it holds a real file.
- The simulated world (scene, props, physics) lives in `isaaclab/`; everything that defines a
  mission (task configs, MDP terms, commands, resets, banks) lives in `dali-rl/packages/isaacbrush`,
  and everything about learning (agent configs, algorithms) in `dali-rl/packages/dali`.
- Isaac Lab 3 differs from older docs and examples: before using an Isaac Lab API, read the
  current source or the skills in `C:\il_test\IsaacLab\skills\` (e.g. `create-environments`,
  `plan-manipulation-tasks`, `train-rl-agents`).

## Running

- Host: Windows 11 (PowerShell), RTX 5070 12 GB. Stack: Isaac Lab 3.x source checkout in
  `C:\il_test\IsaacLab`, venv `C:\il_test\env_isaaclab` (Python 3.12, Isaac Sim 6.2 pip,
  PyTorch 2.11 / CUDA 13.0). Default physics backend: Newton / MuJoCo-Warp. 12 GB VRAM is below
  the documented minimum, so keep parallel-env counts and rendering settings conservative.
- `$py = "C:\il_test\env_isaaclab\Scripts\python.exe"`; `$il = "C:\il_test\env_isaaclab\Scripts\isaaclab.exe"`.
  - Install (once): `& $py -m pip install --no-deps -e isaaclab -e dali-rl\packages\isaacbrush -e dali-rl\packages\dali -e dali-rl\packages\orchestrator`.
  - Tests: `& $py -m pytest` from `isaaclab/` and from each package of `dali-rl/packages/`, then
    `& $py -m pytest tests` from `dali-rl/`; all of it at once: `& $py .claude\skills\check\scripts\check.py`.
  - Train: set `$env:OMNI_KIT_ACCEPT_EULA = "yes"`, `cd` into the run folder
    `dali-rl/outputs/politic_<a|b>/exp/<MM-DD-YYYY-hh-mm>-<name>` (logs land in `./logs/rsl_rl/<experiment>/`), then
    `& $py ..\..\..\..\scripts\train.py --task Leo-Brush-Carry-SO101 --num_envs <n> --max_iterations <n> --run_name <name>`
    (same arguments as `isaaclab train --rl_library rsl_rl`, plus the early stop of `dali.early_stop`).
  - Play: `& $il play --rl_library rsl_rl --task Leo-Brush-Carry-SO101 --num_envs 16 --checkpoint <path>\model_<n>.pt --viz kit`.
- Isaac Sim's first launch and every environment build take minutes (shader and Warp kernel
  compilation, reset-bank prefill); run long commands in the background.

## Pipeline

Cheapest evidence first: read → CPU (the simulator-free modules, tests, a probe) → smoke → short
run → full run. Never pay for a step the previous one could have answered. Skills and agents live
in `.claude/`.

| Situation | Do | Before going on |
|---|---|---|
| Question on code or design | `dali-rl/docs/RL/`, `CONTRACTS.md`, then `Explore` | — |
| Design question the docs and `failure-modes.md` don't answer, a new mechanism, or two failed attempts at the same problem | `paper-scout` | digest in chat |
| Code change | multi-file: plan in chat first; then implement; MDP term, reward, observation, bank, world model or evaluation touched → `silent-failure-hunter` | `check` ran, failures reported |
| Suspected bug | a command that goes red on it, then fix against it | the loop turns green |
| Idea to test on GPU | `run-planner` writes the card (`experiment-design`, seeds from `seeds_needed.py`) | > 2 GPU-h: `devil-advocate`; then the user's go |
| Launch | `launch-run`: smoke first if code changed since the control, then the card's commands | the launched config matches the card |
| Run in progress | `watch-run` (Monitor on `train.log`) | stop only on the card's kill rule |
| Run ended or anomaly | `run-analyst` (`run-diagnosis`, `summarize_run.py`) → verdict against the card's Decision | the user decides: keep, relaunch, drop |
| Campaign closed | `retrospective` | — |

Never: a GPU run beyond a smoke without a card and the user's go; two changes in one arm; an edit
to evaluation, success definitions, banks or budgets to make a result pass; a third fix after two
failed ones without going back to diagnosis. Before any verdict on a run, read
`.claude/skills/run-diagnosis/references/failure-modes.md`.
