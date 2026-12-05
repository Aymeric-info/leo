---
name: launch-run
description: Launches a dali-rl training run (policy A or B) safely and records it - pre-flight checks (code state, GPU and VRAM, other trainings, banks or paint library, warm start), run.ps1 started detached from the session, the config check against the control right after start, the card update and the watch. Use whenever a train.py launch (one run or the arms of a wave) is about to start, after the experiment card is agreed.
---

# Launch a run

Input: an agreed experiment card (`experiment-design`) or an explicit command from the user.
Never launch a run longer than a smoke without one of the two. `$py` is
`C:\il_test\env_isaaclab\Scripts\python.exe`; paths below are from the repo root.

## 1. Pre-flight (PowerShell)

```powershell
git rev-parse --short HEAD; git status --short | Select-Object -First 20       # code state
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader
Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match 'train\.py|evaluate_policy' } | Select-Object ProcessId, CommandLine
```

- **Dirty tree**: the run trains the working tree. Save `git diff > <campaign>\code.diff` and
  write the commit + "dirty" in the card.
- **GPU**: 12 GB. One training at a time unless free VRAM was measured for the arm's
  `--num_envs`; a second arm waits (queue it in the campaign's `wave.ps1`).
- **Starts**: policy A reads its reset banks in `dali-rl\outputs\politic_a\reset_banks\`, policy
  B its paint library in `dali-rl\outputs\politic_b\paint_library\`; both exist.
- **Warm start**: the file exists, postdates every fix it must carry (failure-modes section A),
  and was trained on today's observation layout.
- **Editable installs** point at this checkout (`& $py -m pip list --editable`).

## 2. Launch, detached

The run must survive the session. In the arm's folder
(`dali-rl\outputs\politic_<a|b>\exp\<MM-DD-YYYY-hh-mm>-<campaign>\<arm>\`, or the run folder for a
single run), write `run.ps1`:

```powershell
$env:OMNI_KIT_ACCEPT_EULA = "yes"; $env:PYTHONUNBUFFERED = "1"
Set-Location $PSScriptRoot
$py = "C:\il_test\env_isaaclab\Scripts\python.exe"; $dali = "C:\Users\Aymeric\Desktop\Robot_arm\leo\dali-rl"
& $py "$dali\scripts\train.py" --task <task> --num_envs <n> --seed <s> --run_name <campaign>-<arm> [args…] *> train.log
$code = $LASTEXITCODE
"TRAIN exit $code" | Out-File status.txt -Encoding utf8
& $py "$dali\tools\run_log.py" $PSScriptRoot <A|B> "exit $code" *> $null
```

then start it hidden, outside the session:

```powershell
Start-Process powershell -WindowStyle Hidden -ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-File',"<arm folder>\run.ps1"
```

A wave writes `<campaign>\wave.ps1`, which runs the arms' `run.ps1` one after the other (or when
VRAM frees), and launches that instead. An evaluation after training follows the same pattern
(`eval_<n>\`, `scripts\evaluate_policy.py --task <task> --checkpoint <model_<n>.pt>`,
`status_eval.txt`).

## 3. Check what started (first minutes)

- `train.log` shows the environment build, then `Learning iteration 0/<n>` (policy A) or
  `[paint] iteration` lines (policy B); the log directory appears under `logs\rsl_rl\<exp>\`.
- Diff the composed config against the control's: `summarize_run.py <arm> --ref <control>` ends
  with the diff of `params\agent.yaml` and `params\env.yaml`. The only differences must be the
  arm's change (plus run name, seed and paths). An unexpected difference: stop the arm
  (`Stop-Process -Id <pid>` on its python) and say so.

## 4. Record and watch

- Append to the card: arm folder, start time, commit, PID.
- Arm the watch: the `watch-run` skill.
- Tell the user in one line: what runs, where, when it should end, what you will check.
