"""MLflow store, server and TensorBoard -> MLflow copy of an RSL-RL run."""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import mlflow
import yaml
from mlflow.entities import Metric
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / "outputs" / "mlflow"
PORT = 5000


def tracking_uri() -> str:
    """SQLite backend inside outputs/mlflow."""
    return f"sqlite:///{(STORE / 'mlflow.db').as_posix()}"


def server_up() -> bool:
    """Whether something already listens on the MLflow port."""
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", PORT)) == 0


def start_server() -> str:
    """Start the MLflow UI detached (no-op if already up); return its URL."""
    STORE.mkdir(parents=True, exist_ok=True)
    if not server_up():
        cmd = [
            sys.executable, "-m", "mlflow", "server",
            "--backend-store-uri", tracking_uri(),
            "--default-artifact-root", (STORE / "artifacts").as_uri(),
            "--host", "127.0.0.1", "--port", str(PORT),
        ]  # fmt: skip
        flags = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
        with open(STORE / "server.log", "ab") as log:
            try:  # leave the kernel's job object so the server outlives it
                subprocess.Popen(
                    cmd, cwd=STORE, creationflags=flags | subprocess.CREATE_BREAKAWAY_FROM_JOB,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                )  # fmt: skip
            except OSError:
                subprocess.Popen(cmd, cwd=STORE, creationflags=flags, stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        for _ in range(60):
            if server_up():
                break
            time.sleep(1)
    return f"http://127.0.0.1:{PORT}"


def find_log_dirs(run_folder: Path) -> set[Path]:
    """Every RSL-RL log directory (one per training launch) under a run folder."""
    return {p.parent for p in (run_folder / "logs" / "rsl_rl").glob("*/*/events.out.tfevents.*")}


def _flatten(d: dict, prefix: str = "") -> dict:
    """Nested dict -> {'a.b.c': value}."""
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(_flatten(v, f"{key}."))
        else:
            out[key] = v
    return out


class RunSync:
    """One MLflow run fed from the TensorBoard events of one log directory."""

    def __init__(self, log_dir: Path, task: str, run_name: str, tags: dict[str, str]):
        mlflow.set_tracking_uri(tracking_uri())
        self.log_dir = log_dir
        self.client = mlflow.MlflowClient()
        exp = self.client.get_experiment_by_name(task)
        exp_id = exp.experiment_id if exp else self.client.create_experiment(task)
        self.run_id = self.client.create_run(exp_id, run_name=run_name, tags=tags).info.run_id
        self.last_step: dict[str, int] = {}
        self._log_params()

    def _log_params(self) -> None:
        """Agent config of the run as MLflow params."""
        agent = self.log_dir / "params" / "agent.yaml"
        if not agent.exists():
            return
        cfg = yaml.load(agent.read_text(encoding="utf-8"), Loader=yaml.UnsafeLoader)
        for k, v in _flatten(cfg).items():
            self.client.log_param(self.run_id, k[:250], str(v)[:500])

    def push(self) -> None:
        """Copy the scalars written since the previous call."""
        acc = EventAccumulator(str(self.log_dir), size_guidance={"scalars": 0})
        acc.Reload()
        batch = []
        for tag in acc.Tags()["scalars"]:
            last = self.last_step.get(tag, -1)
            for e in acc.Scalars(tag):
                if e.step > last:
                    batch.append(Metric(tag, e.value, int(e.wall_time * 1000), e.step))
                    last = e.step
            self.last_step[tag] = last
        for i in range(0, len(batch), 1000):
            self.client.log_batch(self.run_id, metrics=batch[i : i + 1000])

    def finish(self, status: str) -> None:
        """Last copy, then close the run (FINISHED or FAILED)."""
        self.push()
        self.client.set_terminated(self.run_id, status=status)
