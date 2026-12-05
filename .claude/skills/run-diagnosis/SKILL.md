---
name: run-diagnosis
description: Studies a finished or running dali-rl training of policy A or B (dali-rl/outputs/politic_<a|b>/exp/<run>) and says what happened and why, with evidence from the TensorBoard events, metrics.log, the deterministic evaluations, train.log and probes. Use when the user asks to analyse, study, compare or explain a run, a bank, a collapse, a success or fidelity drop, dropped brushes, a stuck curriculum, or "pourquoi la run…".
---

# Run diagnosis

Goal: a verdict a human can act on (continue, stop, fix, relaunch), backed by numbers from the
run's own files, never by memory of older runs.

## 1. Summarise from disk

```powershell
& "C:\il_test\env_isaaclab\Scripts\python.exe" .claude\skills\run-diagnosis\scripts\summarize_run.py <run|campaign folder> `
    [--ref <control run>] [--points 8] [--keys "Loss/*_advantage_std,DRATS/*/gap"]
```

It prints the launch (`metrics.log` header or `run.ps1`, `status.txt`), per log directory the key
curves (policy A: success per bank, curriculum levels, DRATS probabilities, std; policy B:
fidelity, success, excess, world-model errors, imagination objective), the reward-term shift
(which `Episode_Reward/*` term the policy gained or lost), the terminations, the deterministic
evaluations (`eval_model_<n>.json`) and hints; with `--ref`, key metrics side by side and the diff
of the saved `params/{agent,env}.yaml`. A hint is a pattern to check, not a conclusion.
`train.log` (tail it) holds the console; a campaign folder prints each arm.

## 2. Place the run

- What was it compared against? The card's control, the warm start (`--checkpoint` in the
  command), or the user's reference: use `--ref`. A run with no reference gets no "better/worse".
- Which code did it run? `git log -1 --format='%h %ad' --date=iso` against the log directory's
  date; `logs/rsl_rl/<exp>/<run>/git/` holds the Isaac Lab diff. A checkpoint older than a fix in
  `references/failure-modes.md` section A carries the bug.
- Is the comparison fair? Same task, same banks or paint families, same budget, same seed count,
  deterministic evaluation vs deterministic evaluation (training success is the stochastic
  policy's, on the curriculum's current bank mix).

## 3. Read the failure

Work through, in order, and stop at the first that explains the numbers:

1. **Terminations**: which `Episode_Termination/*` share rises (brush dropped, brush lost,
   abnormal robot), when in training, and whether success follows.
2. **Simulator and physics** (section A): physically odd motion (brush bouncing, jaw slipping,
   tip through the sheet) → probe the scene before touching rewards.
3. **Reward economics** (section B): a term improving while success falls; a manoeuvre's return
   rising on a bank it does not solve.
4. **Curriculum, banks and sampling** (section C): a level that never moves, a DRATS probability
   stuck, a bank never drawn, a paint family left behind.
5. **Optimisation** (section D): std collapsing or growing, entropy, advantage std per group, value
   loss; for B the world-model errors, actor gradient norm, critic loss.
6. **Measurement** (section E): did `model_best.pt` pick another quantity than the one reported?
   did a metric change between the runs compared?

## 4. Probe when the files are not enough

Write probe scripts in `<run>/probes/` (never in the source tree), write tracebacks to a file
(Isaac Sim may exit before printing). Pictures first: `scripts/play.py` or `isaaclab play` with
`--viz kit` on a few environments, `scripts/record_paint_video.py` for B, `evaluate_policy.py
--banks <bank>` on the bank in question. One probe answers one question; state it before running.

A suspected bug gets a loop before a hypothesis: one command, already run once, that goes red on
this bug and green without it (a CPU test on a simulator-free module, a probe on one bank, a
two-config diff). Make it fast and seeded, then bisect, ablate or fix against it. No loop: say so
and what would build one; do not theorise past it.

## 5. Report

```
Verdict      one sentence: what happened, how sure (mesuré / probable / hypothèse)
Preuves      3–6 numbers with their file (bank or metric, iteration)
Cause        the mechanism, linked to a failure-modes entry if it is a known one
Écarté       the alternatives ruled out, and by what
Suite        the cheapest action that decides: a probe, a fix, a relaunch (not a wave)
```

In French in chat. If the cause is new, propose an entry for `references/failure-modes.md`
(mechanism, signature, status) — that file is what the next diagnosis reads; write it with the
user's agreement.
