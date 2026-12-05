#!/usr/bin/env python3
"""Summary of one dali-rl training run from its own files, for a diagnosis without reading logs by hand.

    python summarize_run.py <run folder | campaign folder> [--ref <run folder>] [--points 8] [--keys TAG,...]

A run folder is `outputs/politic_<a|b>/exp/<MM-DD-YYYY-hh-mm>-<name>` (or one arm of a campaign); a campaign
folder holding several arms prints each. Prints the launch (metrics.log header or run.ps1, status), each RSL-RL
log directory's key curves, the reward-term shift (first vs last quarter), the terminations, the evaluations
(eval_model_<n>.json) and hints; with `--ref`, the key metrics side by side and the diff of the saved configs.
A hint is a pattern to check, never a conclusion. Run with the Isaac Lab venv python (tensorboard).
"""

from __future__ import annotations

import argparse
import difflib
import json
import math
import sys
from pathlib import Path

DALI = Path(__file__).resolve().parents[4] / "dali-rl"
sys.path.insert(0, str(DALI))

from tools.run_log import KEYS, expand, log_dirs, read_scalars  # noqa: E402

EXTRA = {
    "A": ["Policy/mean_std", "Loss/value*", "Loss/entropy", "Curriculum/*/level", "DRATS/*/prob"],
    "B": ["Imagination/objective", "Imagination/actor_grad_norm", "Loss/world_model", "Loss/critic"],
}


def policy_of(data: dict) -> str:
    return "B" if any(t.startswith("Imagination/") for t in data) else "A"


def series_points(series: dict[int, float], points: int) -> str:
    steps = sorted(series)
    if not steps:
        return "-"
    idx = sorted({round(k * (len(steps) - 1) / max(points - 1, 1)) for k in range(points)})
    return "  ".join(f"{steps[i] + 1}:{series[steps[i]]:.3g}" for i in idx)


def quarter_means(series: dict[int, float]) -> tuple[float, float]:
    steps = sorted(series)
    q = max(len(steps) // 4, 1)
    first = [series[s] for s in steps[:q]]
    last = [series[s] for s in steps[-q:]]
    return sum(first) / len(first), sum(last) / len(last)


def tags_for(patterns: list[str], data: dict) -> list[tuple[str, str]]:
    out = []
    for p in patterns:
        out += [(t, t) for t, _ in expand(p, list(data))]
    return out


def header(folder: Path) -> list[str]:
    lines = [f"# {folder.as_posix()}"]
    metrics = folder / "metrics.log"
    if metrics.exists():
        for line in metrics.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                break
            lines.append(f"  {line}")
    elif (folder / "run.ps1").exists():
        cmd = [x for x in (folder / "run.ps1").read_text(encoding="utf-8-sig").splitlines() if "train.py" in x]
        lines += [f"  command: {c.strip()[:220]}" for c in cmd]
    for name in ("status.txt", "status_eval.txt"):
        f = folder / name
        if f.exists():
            text = " | ".join(f.read_text(encoding="utf-8-sig", errors="replace").split("\n")).strip(" |")
            lines.append(f"  {name}: {text[:200]}")
    if (folder / "CARD.md").exists() or (folder.parent / "CARD.md").exists():
        lines.append("  card: CARD.md present, read its Prediction and Decision")
    return lines


def curves(log_dir: Path, data: dict, policy: str, points: int, keys: list[str]) -> list[str]:
    lines = [f"## {log_dir.name} (policy {policy}, {len(next(iter(data.values()), {}))} logged iterations)"]
    patterns = [k.tag for k in KEYS[policy]] + EXTRA[policy] + keys
    hints = []
    lower = {t for k in KEYS[policy] if not k.higher for t, _ in expand(k.tag, list(data))}
    for tag, _ in tags_for(patterns, data):
        s = data[tag]
        best_step = (min if tag in lower else max)(s, key=s.get)
        last = s[max(s)]
        lines.append(f"  {tag}\n      {series_points(s, points)}")
        lines.append(f"      best {s[best_step]:.4g} (iter {best_step + 1})   last {last:.4g}")
        if any(not math.isfinite(v) for v in s.values()):
            hints.append(f"non-finite value in {tag}")
        if "success" in tag or "fidelity" in tag:
            if s[best_step] - last > 0.1:
                hints.append(f"{tag}: last {last:.3f} is {s[best_step] - last:.3f} below its peak (collapse after peak?)")
    terms = expand("Episode_Reward/*", list(data))
    if terms:
        lines.append("  reward-term shift (mean of first vs last quarter of iterations)")
        rows = []
        for tag, name in terms:
            a, b = quarter_means(data[tag])
            rows.append((b - a, name, a, b))
        for d, name, a, b in sorted(rows, key=lambda r: -abs(r[0])):
            lines.append(f"      {name:<24} {a:9.4f} -> {b:9.4f}  ({d:+.4f})")
    ends = expand("Episode_Termination/*", list(data))
    if ends:
        lines.append("  terminations (share of episodes: first quarter -> last quarter)")
        for tag, name in ends:
            a, b = quarter_means(data[tag])
            lines.append(f"      {name:<24} {a:7.3f} -> {b:7.3f}")
            if name != "time_out" and b > a + 0.05:
                hints.append(f"termination {name} rises {a:.3f} -> {b:.3f}")
    std = data.get("Policy/mean_std")
    if std:
        a, b = quarter_means(std)
        if b > a * 1.2:
            hints.append(f"policy std grows {a:.3f} -> {b:.3f}")
    models = sorted(log_dir.glob("model_*.pt"), key=lambda p: p.stat().st_mtime)
    if models:
        lines.append(f"  checkpoints: {len(models)}, last {models[-1].name}" + (
            ", model_best.pt present" if (log_dir / "model_best.pt").exists() else ""))
    if hints:
        lines.append("  hints (to check, not conclusions)")
        lines += [f"      - {h}" for h in hints]
    return lines


def evals(folder: Path) -> list[str]:
    files = sorted(folder.rglob("eval_*model_*.json"), key=lambda p: p.stat().st_mtime)
    if not files:
        return []
    lines = ["## evaluations (deterministic, evaluate_policy.py)"]
    for f in files:
        try:
            out = json.loads(f.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        lines.append(f"  {f.relative_to(folder).as_posix()}: {'PASS' if out.get('passed') else 'FAIL'}")
        for name, bank in (out.get("banks") or {}).items():
            lines.append(
                f"      {name:<36} success {bank.get('success_rate', float('nan')):.3f} "
                f"[{bank.get('success_low', float('nan')):.3f}, {bank.get('success_high', float('nan')):.3f}]  "
                f"n={bank.get('episodes', '?')}  dropped {bank.get('dropped_rate', 0):.3f}  "
                f"abnormal {bank.get('abnormal_rate', 0):.3f}{'' if bank.get('passed', True) else '  FAIL'}"
            )
        for step in out.get("steps") or []:
            if isinstance(step, dict):
                lines.append(f"      step {step.get('step', '?'):<32} completed {step.get('completed_rate', float('nan')):.3f}")
    return lines


def run_folders(folder: Path) -> list[Path]:
    if log_dirs(folder) or (folder / "train.log").exists():
        return [folder]
    return sorted(p for p in folder.iterdir() if p.is_dir() and (log_dirs(p) or (p / "train.log").exists()))


def last_values(folder: Path) -> dict[str, float]:
    dirs = log_dirs(folder)
    if not dirs:
        return {}
    data = read_scalars(max(dirs))
    keys = [k.tag for k in KEYS[policy_of(data)]]
    return {t: data[t][max(data[t])] for t, _ in tags_for(keys, data)}


def compare(run: Path, ref: Path) -> list[str]:
    lines = [f"## against {ref.as_posix()} (last logged values)"]
    a, b = last_values(run), last_values(ref)
    for tag in sorted(set(a) | set(b)):
        va, vb = a.get(tag), b.get(tag)
        fa = "-" if va is None else f"{va:.4f}"
        fb = "-" if vb is None else f"{vb:.4f}"
        delta = "" if va is None or vb is None else f"  ({va - vb:+.4f})"
        lines.append(f"  {tag:<56} {fa:>9}  ref {fb:>9}{delta}")
    for name in ("agent.yaml", "env.yaml"):
        pa = sorted(run.rglob(f"params/{name}"))
        pb = sorted(ref.rglob(f"params/{name}"))
        if pa and pb:
            diff = list(
                difflib.unified_diff(
                    pb[-1].read_text(encoding="utf-8").splitlines(),
                    pa[-1].read_text(encoding="utf-8").splitlines(),
                    f"ref/{name}",
                    f"run/{name}",
                    n=1,
                    lineterm="",
                )
            )
            lines.append(f"  config diff {name}: {'identical' if not diff else f'{len(diff)} lines'}")
            lines += [f"    {d}" for d in diff[:80]]
    return lines


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", type=Path)
    ap.add_argument("--ref", type=Path, default=None)
    ap.add_argument("--points", type=int, default=8)
    ap.add_argument("--keys", default="", help="extra scalar tags, comma-separated, * allowed")
    a = ap.parse_args()
    keys = [k for k in a.keys.split(",") if k]
    folders = run_folders(a.folder)
    if not folders:
        raise SystemExit(f"no run under {a.folder}")
    out = []
    for folder in folders:
        out += header(folder)
        for log_dir in sorted(log_dirs(folder)):
            data = read_scalars(log_dir)
            if data:
                out += curves(log_dir, data, policy_of(data), a.points, keys)
        out += evals(folder)
        if a.ref is not None:
            out += compare(folder, a.ref)
        out.append("")
    print("\n".join(out))


if __name__ == "__main__":
    main()
