#!/usr/bin/env python3
"""SessionStart hook: the code state of leo, the GPU and the trainings running on it, and the latest
runs of dali-rl with their last status line. Plain text on stdout becomes session context.

Stdlib only, a few seconds at most; a missing tool skips its line, a failure prints nothing.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
EXP_ROOTS = ("politic_a", "politic_b", "orchestrator")
RECENT_S = 3 * 86400
LIVE_S = 10 * 60
RUN_FILES = ("train.log", "metrics.log", "status.txt")
PROGRESS = re.compile(r"Learning iteration (\d+)/(\d+)|\[paint\] iteration (\d+)|Early stop at iteration \d+")


def run(cmd: list[str], timeout: float) -> str:
    try:
        out = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=timeout, errors="replace")
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def code_lines() -> list[str]:
    branch = run(["git", "rev-parse", "--abbrev-ref", "HEAD"], 3) or "?"
    head = run(["git", "log", "-1", "--format=%h %ad %s", "--date=short"], 3) or "?"
    dirty = [line for line in run(["git", "status", "--short"], 5).splitlines() if line.strip()]
    lines = [f"- leo: {branch} @ {head}"]
    if dirty:
        shown = ", ".join(" ".join(d.split()) for d in dirty[:12])
        lines.append(f"- uncommitted ({len(dirty)}): {shown}{', …' if len(dirty) > 12 else ''}")
    else:
        lines.append("- working tree clean")
    return lines


def gpu_lines() -> list[str]:
    q = "--query-gpu=name,utilization.gpu,memory.used,memory.total"
    gpu = run(["nvidia-smi", q, "--format=csv,noheader,nounits"], 4)
    if not gpu:
        return []
    name, util, used, total = (x.strip() for x in gpu.splitlines()[0].split(","))
    lines = [f"- GPU {name.removeprefix('NVIDIA ')}: util {util} %, VRAM {used}/{total} MiB"]
    ps = (
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
        "Where-Object { $_.CommandLine -match 'train\\.py|evaluate_policy|paint_mission|play\\.py|record_' } | "
        "ForEach-Object { \"$($_.ProcessId) $($_.CommandLine)\" }"
    )
    jobs = [j for j in run(["powershell", "-NoProfile", "-Command", ps], 8).splitlines() if j.strip()]
    lines.append(f"- Isaac jobs: {len(jobs)}")
    lines += ["    " + " ".join(j.split())[:160] for j in jobs[:6]]
    return lines


def last_status(folder: Path) -> str:
    """The run's last meaningful line: status.txt, the metrics.log status, else its progress in train.log."""
    status = folder / "status.txt"
    if status.exists():
        text = status.read_text(encoding="utf-8-sig", errors="replace").strip().splitlines()
        if text:
            return " | ".join(text)[:150]
    metrics = folder / "metrics.log"
    if metrics.exists():
        for line in metrics.read_text(encoding="utf-8", errors="replace").splitlines():
            if line.startswith("status:"):
                return line[:150]
    log = folder / "train.log"
    if log.exists():
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 65536))
            tail = f.read().decode("utf-8", "replace")
        if "Traceback" in tail:
            return "Traceback in train.log"
        found = list(PROGRESS.finditer(tail))
        if found:
            return found[-1].group(0)
    return "…"


def run_lines() -> list[str]:
    now = time.time()
    folders = []
    for root in EXP_ROOTS:
        exp = REPO / "dali-rl" / "outputs" / root / "exp"
        if not exp.is_dir():
            continue
        for folder in [*exp.glob("*"), *exp.glob("*/*")]:
            stamps = [(folder / f).stat().st_mtime for f in RUN_FILES if (folder / f).exists()]
            if stamps and now - max(stamps) < RECENT_S:
                folders.append((max(stamps), folder))
    if not folders:
        return []
    lines = ["- latest runs (age of last write; < 10 min = live):"]
    for stamp, folder in sorted(folders, reverse=True)[:5]:
        age = int((now - stamp) / 60)
        rel = folder.relative_to(REPO / "dali-rl").as_posix()
        lines.append(f"    {rel} ({age} min{', live' if now - stamp < LIVE_S else ''}): {last_status(folder)}")
    return lines


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    lines = [f"## Session context (auto, {datetime.now():%Y-%m-%d %H:%M})"]
    for part in (code_lines, gpu_lines, run_lines):
        try:
            lines += part()
        except Exception:  # one missing piece never hides the others
            continue
    lines.append("Details: the run-diagnosis skill; re-read the files before any decision on a run.")
    print("\n".join(lines))


if __name__ == "__main__":
    try:
        main()
    except Exception:  # the hook never blocks a session
        pass
