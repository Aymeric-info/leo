---
name: watch-run
description: Follows a running dali-rl training and reacts to what matters - progress, early stop, the end of the run, tracebacks, CUDA errors, NaNs, collapses - using a Monitor on train.log (event stream) or /loop (periodic summary). Use after a launch, when the user says "surveille", "préviens-moi", "suis la run", or before leaving a run overnight.
---

# Watch a run

## Event stream: Monitor on train.log

`train.log` holds the full RSL-RL console (tens of thousands of lines): filter it to the lines a
human would act on, success and failure alike (silence must not look like progress). In Bash:

```bash
tail -n 0 -F <arm>/train.log | grep --line-buffered -E \
  'Learning iteration [0-9]*00/|\[paint\] iteration [0-9]*000:|Early stop|Traceback|Error|error:|NaN|nan|out of memory|CUDA|Killed'
```

Description: "<arm> train.log: progress, early stop, errors". `timeout_ms` at the maximum,
re-armed on expiry while the run lives. Add a liveness check: a second Bash `run_in_background`
that exits when `<arm>/status.txt` appears (`until [ -f <arm>/status.txt ]; do sleep 60; done`).

## What to do with an event

- Progress line: every few hundred iterations, `summarize_run.py <arm> --points 4` and compare
  with the card's prediction; one line to the user only when it crosses a criterion (success or
  kill) or departs from the control by more than the noise.
- `Early stop at iteration …`: report it in one line, with the rates it prints.
- Traceback / out of memory / CUDA error / NaN: read the last 60 lines of `train.log`, report, and
  stop the dependent arms if they would run the same bug.
- Run finished (`status.txt` written): run the `run-diagnosis` skill (or the `run-analyst` agent)
  and give the verdict.

Send a PushNotification only for what changes the user's next action: a crash, a kill criterion
met, a run finished with its verdict.

## Periodic: /loop

For a long run or a night wave, `/loop 30m` with a prompt that summarises every live arm
(`summarize_run.py <arm> --points 4`) and applies the card's kill criteria; it ends when the
wave's last `status.txt` is written.

## Never

- Never poll `train.log` in a foreground sleep loop.
- Never kill a run the user launched without their go, unless the card's kill criterion says so
  and the user delegated it.
