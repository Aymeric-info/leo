"""Readable metrics log of a training run, rendered from the TensorBoard events of its RSL-RL log directory.

    python tools/run_log.py <run folder> <A|B> [status]    (re)write the metrics.log of a run folder
"""

from __future__ import annotations

import fnmatch
import sys
from dataclasses import dataclass
from pathlib import Path

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


@dataclass(frozen=True)
class Column:
    """Table column: header, scalar tag (``*`` matches any text, one column per match), number format."""

    header: str
    tag: str
    fmt: str = ".3f"


@dataclass(frozen=True)
class Key:
    """Metric of the summary: label, scalar tag (``*`` as in :class:`Column`), whether higher is better."""

    label: str
    tag: str
    higher: bool = True


COLUMNS = {
    "A": [
        Column("reward", "Train/mean_reward", ".2f"),
        Column("ep_len", "Train/mean_episode_length", ".0f"),
        Column("{}", "Metrics/bank/*/success_rate", ".2f"),
        Column("v_loss", "Loss/value", ".4f"),
        Column("entropy", "Loss/entropy", ".3f"),
        Column("std", "Policy/mean_std", ".3f"),
        Column("fps", "Perf/total_fps", ".0f"),
    ],
    "B": [
        Column("reward", "Train/mean_reward", ".3f"),
        Column("fidelity", "Metrics/paint/fidelity", ".3f"),
        Column("success", "Metrics/paint/success", ".3f"),
        Column("excess", "Metrics/paint/excess", ".3f"),
        Column("lost", "Episode_Termination/brush_lost", ".3f"),
        Column("objective", "Imagination/objective", ".4f"),
        Column("wm_loss", "Loss/world_model", ".4f"),
        Column("critic", "Loss/critic", ".4f"),
        Column("tip8c_mm", "WorldModel/tip_error_8_contact_mm", ".2f"),
        Column("overlap", "WorldModel/canvas_overlap_16", ".2f"),
        Column("s/it", "Perf/iteration_time", ".2f"),
    ],
}

KEYS = {
    "A": [
        Key("mean_reward", "Train/mean_reward"),
        Key("success {}", "Metrics/bank/*/success_rate"),
    ],
    "B": [
        Key("mean_reward", "Train/mean_reward"),
        Key("fidelity", "Metrics/paint/fidelity"),
        Key("success", "Metrics/paint/success"),
        Key("excess", "Metrics/paint/excess", higher=False),
        Key("brush_lost", "Episode_Termination/brush_lost", higher=False),
        Key("tip error 8 steps, contact [mm]", "WorldModel/tip_error_8_contact_mm", higher=False),
        Key("canvas overlap 16 steps", "WorldModel/canvas_overlap_16"),
    ],
}

FAMILIES = "Metrics/family/*/fidelity"
TERMINATIONS = "Episode_Termination/*"
HEADER_EVERY = 30


def log_dirs(run_folder: Path) -> set[Path]:
    """Every RSL-RL log directory (one per launch) under a run folder."""
    return {p.parent for p in (run_folder / "logs" / "rsl_rl").glob("*/*/events.out.tfevents.*")}


def read_scalars(log_dir: Path) -> dict[str, dict[int, float]]:
    """Every scalar of a log directory, by tag then step."""
    events = EventAccumulator(str(log_dir), size_guidance={"scalars": 0})
    events.Reload()
    return {t: {e.step: e.value for e in events.Scalars(t)} for t in events.Tags()["scalars"]}


def expand(pattern: str, tags: list[str]) -> list[tuple[str, str]]:
    """(tag, text matched by ``*``) of every tag matching a pattern, sorted."""
    if "*" not in pattern:
        return [(pattern, "")] if pattern in tags else []
    head, tail = pattern.split("*", 1)
    return [(t, t[len(head) : len(t) - len(tail)]) for t in sorted(tags) if fnmatch.fnmatchcase(t, pattern)]


class RunLog:
    """``metrics.log`` of one launch, re-rendered from the events of the log directory it creates."""

    def __init__(self, path: Path, run_folder: Path, policy: str, info: dict[str, str], every: int = 10):
        self.path = path
        self.run_folder = run_folder
        self.policy = policy
        self.info = info
        self.every = every
        self.before = log_dirs(run_folder)
        self.events: EventAccumulator | None = None
        self.log_dir: Path | None = None
        # steps already returned by refresh
        self.shown: set[int] = set()
        self.rows_shown = 0

    def scalars(self) -> dict[str, dict[int, float]]:
        """Every scalar of the launch so far, by tag then step."""
        if self.events is None:
            new = log_dirs(self.run_folder) - self.before
            if not new:
                return {}
            self.log_dir = max(new)
            self.events = EventAccumulator(str(self.log_dir), size_guidance={"scalars": 0})
        self.events.Reload()
        return {t: {e.step: e.value for e in self.events.Scalars(t)} for t in self.events.Tags()["scalars"]}

    def refresh(self, status: str | None = None) -> list[str]:
        """Rewrite the file; the table lines not returned yet, and the summary once ``status`` is given."""
        data = self.scalars()
        columns = self._columns(data)
        steps = self._steps(data, columns, final=status is not None)
        header = self._table_header(columns)
        table, new = [], []
        for k, step in enumerate(steps):
            if k % HEADER_EVERY == 0:
                table += header
            line = self._row(step, data, columns)
            table.append(line)
            if step not in self.shown:
                if self.rows_shown % HEADER_EVERY == 0:
                    new += header
                new.append(line)
                self.shown.add(step)
                self.rows_shown += 1
        summary = self._summary(data, status) if status is not None else ["", "(en cours)"]
        lines = self._intro() + [""] + (table or ["(aucune itération écrite)"]) + summary
        self.path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return new + (summary if status is not None else [])

    def _intro(self) -> list[str]:
        """Launch settings, one per line."""
        width = max(len(k) for k in self.info) + 1
        lines = [f"{k + ':':<{width}} {v}" for k, v in self.info.items()]
        if self.log_dir is not None:
            lines.append(f"{'logs:':<{width}} {self.log_dir.relative_to(self.run_folder)}")
        return lines

    def _columns(self, data: dict) -> list[tuple[str, str, str]]:
        """(header, tag, format) of every column present in the events."""
        out = []
        for column in COLUMNS[self.policy]:
            for tag, match in expand(column.tag, list(data)):
                out.append((column.header.format(match), tag, column.fmt))
        return out

    def _steps(self, data: dict, columns: list, final: bool) -> list[int]:
        """Logged steps at least ``every`` apart, and the last one once the run is over."""
        logged = sorted({s for _, tag, _ in columns for s in data[tag]})
        kept, last = [], None
        for step in logged:
            if last is None or step >= last + self.every:
                kept.append(step)
                last = step
        if final and logged and logged[-1] != kept[-1]:
            kept.append(logged[-1])
        return kept

    @staticmethod
    def _width(header: str) -> int:
        return max(len(header), 8)

    def _table_header(self, columns: list) -> list[str]:
        """Column titles and their underline."""
        titles = f"{'iter':>6} " + " ".join(f"{h:>{self._width(h)}}" for h, _, _ in columns)
        return [titles, "-" * len(titles)]

    def _row(self, step: int, data: dict, columns: list) -> str:
        """One table line; a dot where a value was not logged at that step."""
        cells = []
        for header, tag, fmt in columns:
            value = data[tag].get(step)
            cells.append(f"{'·' if value is None else format(value, fmt):>{self._width(header)}}")
        return f"{step + 1:>6} " + " ".join(cells)

    def _summary(self, data: dict, status: str) -> list[str]:
        """Status, best and last value of the key metrics, terminations, per-family fidelity, checkpoints."""
        lines = ["", f"status: {status}", "", "best and last values"]
        rows = []
        for key in KEYS[self.policy]:
            for tag, match in expand(key.tag, list(data)):
                series = data[tag]
                best = (max if key.higher else min)(series, key=series.get)
                last = max(series)
                rows.append((key.label.format(match), series[best], best + 1, series[last]))
        width = max((len(r[0]) for r in rows), default=0)
        lines += [f"  {n:<{width}}  best {b:9.4f} (iter {i})   last {v:9.4f}" for n, b, i, v in rows]
        terms = expand(TERMINATIONS, list(data))
        if terms:
            lines += ["", "terminations (share of episodes, last iteration)"]
            lines += [f"  {m:<20} {data[t][max(data[t])]:.3f}" for t, m in terms]
        families = expand(FAMILIES, list(data))
        if families:
            lines += ["", "fidelity per family (last value, worst first)"]
            last = sorted(((data[t][max(data[t])], m) for t, m in families))
            lines += [f"  {m:<24} {v:7.3f}" for v, m in last]
        if self.log_dir is not None:
            numbered = [p for p in self.log_dir.glob("model_*.pt") if p.stem.split("_")[1].isdigit()]
            models = [p for p in (self.log_dir / "model_best.pt",) if p.exists()]
            models += sorted(numbered, key=lambda p: int(p.stem.split("_")[1]))[-1:]
            lines += ["", "checkpoints"] + [f"  {p.relative_to(self.run_folder)}" for p in models]
        return lines


def main() -> None:
    """Rewrite the metrics.log of a run folder from its latest log directory."""
    run_folder, policy = Path(sys.argv[1]), sys.argv[2].upper()
    status = sys.argv[3] if len(sys.argv) > 3 else None
    log = RunLog(run_folder / "metrics.log", run_folder, policy, {"run": run_folder.name})
    log.before = set()
    log.refresh(status)
    print(log.path)


if __name__ == "__main__":
    main()
