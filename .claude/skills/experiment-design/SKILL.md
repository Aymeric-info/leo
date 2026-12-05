---
name: experiment-design
description: Turns a question about training (a fix, a reward change, a new recipe, an ablation wave, a curriculum or bank change) into a written experiment card for dali-rl policy A or B - hypothesis, control, arms, exact train.py commands, budget on the RTX 5070, success and kill criteria, probes, decision rule. Use before any training launch longer than a smoke, when the user says "prépare une run / une vague / une ablation", or when a diagnosis ends with "relaunch with…".
---

# Experiment design

A run costs hours of the one GPU. The card makes the bet explicit before it is placed, so that
the result decides something whichever way it falls.

## Rules

- **Reproduce before ablating.** If a past run or recipe already worked, rebuild it as it was
  first and measure it; ablate only to explain a reproduced gain. Never a chain of one-factor
  waves moving hyper-parameters one at a time.
- **Structure before tuning.** When two objectives fight (carry precision against dip, fidelity
  against excess, success against dropped brushes), look for a structural cause (an observation
  the actor lacks, a bank the curriculum never reaches, a term summed where it should be gated)
  before sweeping weights.
- **One mechanism per arm**, named after it. An arm that changes two things answers nothing.
- **A control in the same wave**, same code, same seed set, same budget. A control from another
  day's code is a reference, not a control.
- **Seeds**: one seed explores, two decide a direction, a claim needs ≥ 2 seeds agreeing. Size
  them before launch: `& $py .claude\skills\experiment-design\scripts\seeds_needed.py --p
  <control success> --delta <expected effect> --from-values <past seeds' successes>` gives the
  power per seed count and the smallest detectable effect; a card whose effect is below it says
  so, or adds seeds, or tests something bigger.
- **Judge on the deterministic evaluation** (`scripts/evaluate_policy.py`, per bank for A, on the
  mission for the chain; fidelity, success and excess for B), not on training stats, and on
  stability (no collapse after the peak) as well as the peak.
- **Know the known failures**: read `.claude/skills/run-diagnosis/references/failure-modes.md`
  and say which entry the hypothesis addresses or rules out.
- **Contracts first**: an arm that adds an observation, action, reward term, termination or
  config key needs its line in `dali-rl/docs/CONTRACTS.md`; the card lists it as a prerequisite.

## Settle the design with the user first

Map the card's open decisions as a tree (question → hypothesis → arms → budget → decision rule;
each hangs off the ones before) and ask them in rounds. A round is every decision whose
prerequisites are settled, numbered, each with your recommended answer, worded so that "oui"
accepts it:

```
❓ **Q1** - **<titre>** : <la question, les options>
➡️ <ta recommandation>
```

Facts are yours to find (a subagent reads the code, the runs, `failure-modes.md`); only decisions
go to the user. Recompute the frontier after each answer; write the card when it is empty.

## Inputs to read

- The task config in `dali-rl/packages/isaacbrush/src/isaacbrush/tasks/so101/`, its MDP terms in
  `mdp/`, the agent config in `dali-rl/packages/dali/src/dali/`, the task's doc in `dali-rl/docs/RL/`.
- The control's `metrics.log`, `params/{env,agent}.yaml`, its evaluations; `summarize_run.py` on it.

## The card

A campaign is one dated folder, `dali-rl/outputs/politic_<a|b>/exp/<MM-DD-YYYY-hh-mm>-<campaign>/`,
holding `CARD.md` and one subfolder per arm (each a run folder: `run.ps1`, `train.log`,
`status.txt`, `logs/`). A single run with no arms keeps `CARD.md` in its own folder.

```markdown
# <campaign> — <date>
Question      what we want to know, one sentence
Hypothesis    <mechanism> causes <symptom>, because <evidence> (failure-modes ref)
Prediction    if true: <metric> on <bank/task> goes <a → b> by <iteration>; if false: <…>
Control       <recipe/run>, same code (commit <hash>, dirty?)
Arms          | arm | the one change | warm start | seeds | command |
Budget        iterations per arm, s/it from a comparable run, wall time, VRAM, total GPU hours
Power         seeds per arm, smallest detectable effect (seeds_needed.py) vs Prediction
Success       criterion checked at <iteration> on the deterministic evaluation: …
Kill          stop an arm when … (NaN, success < entry − 0.1 after half the budget, …)
Probes        what to measure at the end, and the question each answers
Decision      outcome A → …; outcome B → …; nothing moves → …
```

Commands, from the arm's folder (absolute script path):
`& $py C:\Users\Aymeric\Desktop\Robot_arm\leo\dali-rl\scripts\train.py --task <task> --num_envs <n>
--seed <s> --run_name <campaign>-<arm> [--max_iterations <n>] [--checkpoint <warm start>]
[env.<key>=<v>] [agent.<key>=<v>]`.

## Review before launch

For a run of more than ~2 GPU hours, have the `devil-advocate` agent read the card: it looks for
confounds, a missing control, an unfalsifiable prediction. Then show the card to the user and
launch only on their go. Launching is the `launch-run` skill.
