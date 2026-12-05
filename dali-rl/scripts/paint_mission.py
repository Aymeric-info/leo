"""Play the paint mission: the orchestrator paints the planner's canvases with policy A and policy B.

    python scripts/paint_mission.py --num_envs 4
    python scripts/paint_mission.py --canvases ../data/visage_steps --paint <run>/model_<n>.pt --out <folder>
    python scripts/paint_mission.py --num_envs 1 --video
    python scripts/paint_mission.py --demo --num_envs 1 --video

Policy A is the single ``model_*.pt`` of ``outputs/politic_a/multi/`` for every maneuver, unless ``--grasp``,
``--carry`` or ``--stow`` name another checkpoint (an expert of ``outputs/politic_a/solo/``, say).

With ``--demo``, the demo of policy A instead of the painting: from a hand anywhere, grasp the brush in its jar, dip
it, carry it above a random point of the sheet, stow it and park the arm, without policy B.

Writes to ``--out`` (the current folder by default) ``mission.json`` (per environment: status, transitions, canvas
measures after each painting) and, per environment, the canvas after each painting over its target
(``env<i>_canvas<k>.png``); with ``--video``, the first environment filmed by the Isaac Sim renderer
(``mission.mp4``, at ``--speed`` times real time).
"""

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import gymnasium as gym

from isaaclab.app import add_launcher_args, launch_simulation

ROOT = Path(__file__).resolve().parents[1]
TASK = "Leo-Paint-Mission-SO101"

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--canvases", default=str(ROOT.parent / "data" / "visage_steps"), help="Folder of step*.png.")
for name in ("grasp", "carry", "stow"):
    parser.add_argument(
        f"--{name}", default=None, help=f"Checkpoint playing {name}, the model of outputs/politic_a/multi/ by default."
    )
parser.add_argument(
    "--paint", default=str(ROOT / "outputs" / "politic_b" / "solo" / "paint" / "model_best.pt"), help="Policy B."
)
parser.add_argument("--num_envs", type=int, default=4, help="Environments, one mission each.")
parser.add_argument("--max_steps", type=int, default=6000, help="Control steps before the missions are stopped.")
parser.add_argument("--seed", type=int, default=0, help="Seed of the environment.")
parser.add_argument("--out", default=".", help="Folder of the results.")
parser.add_argument("--video", action="store_true", help="Film the first environment into mission.mp4 (RTX renderer).")
parser.add_argument("--speed", type=float, default=2.0, help="Video speed relative to real time.")
parser.add_argument("--demo", action="store_true", help="Play the demo of policy A instead of the painting.")
add_launcher_args(parser)
args = parser.parse_args()
# the frame capture of the visualizer needs the camera rendering extensions
if args.video:
    args.enable_cameras = True
sys.argv = sys.argv[:1]

import torch

import isaacbrush.tasks  # noqa: F401
from dali.early_stop import create_runner
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import resolve_task_config
from orchestrator.canvases import canvas_image, load_canvases
from orchestrator.config import OrchestratorCfg
from orchestrator.machine import demo_plan
from orchestrator.sim import SimMission

AGENT_TASKS = {"grasp": "Leo-Brush-Grasp-SO101", "carry": "Leo-Brush-Carry-SO101", "stow": "Leo-Brush-Stow-SO101"}
AGENT_TASKS["paint"] = "Leo-Paint-SO101"


def multi_checkpoint() -> Path:
    """The single model_<iteration>.pt of outputs/politic_a/multi/, the policy A of every maneuver."""
    found = sorted((ROOT / "outputs" / "politic_a" / "multi").glob("model_*.pt"))
    if len(found) != 1:
        raise SystemExit(f"Expected one model_*.pt in outputs/politic_a/multi/, found {len(found)}.")
    return found[0].resolve()


def load_policy(env, name: str, checkpoint: str):
    """Deterministic policy of a checkpoint, built with the runner of the task it was trained on."""
    agent_cfg = resolve_task_config(AGENT_TASKS[name], "rsl_rl_cfg_entry_point")[1]
    agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
    agent_cfg.device = env.unwrapped.device
    runner = create_runner(env, agent_cfg)
    runner.load(checkpoint, **({"load_cfg": {"optimizer": False}} if name == "paint" else {}))
    return runner.get_inference_policy(device=env.unwrapped.device)


env_cfg, _ = resolve_task_config(TASK, None)
env_cfg.scene.num_envs = args.num_envs
env_cfg.seed = args.seed
args.device = env_cfg.sim.device
canvas_cfg = env_cfg.commands.paint.model.canvas
cfg = OrchestratorCfg()
if args.demo:
    # the demo starts from a hand anywhere, away from the jar
    env_cfg.events.reset_from_banks.params["maneuvers"] = {"grasp": ["jar_hand_anywhere"]}
    canvases = torch.zeros(0, canvas_cfg.size, canvas_cfg.size)
else:
    paths = sorted(Path(args.canvases).glob("step*.png"), key=lambda path: int(path.stem[4:]))
    canvases = torch.from_numpy(load_canvases(paths, canvas_cfg.size, canvas_cfg.pixel, cfg.drawing_width))
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
if args.video:
    from isaaclab_visualizers.kit import KitVisualizerCfg

    env_cfg.commands.paint.debug_vis = True
    env_cfg.commands.maneuver.debug_vis = True
    env_cfg.sim.visualizer_cfgs = [KitVisualizerCfg(headless=False, window_width=1280, window_height=800)]

with launch_simulation(env_cfg, args):
    env = RslRlVecEnvWrapper(gym.make(TASK, cfg=env_cfg))
    checkpoints = {name: getattr(args, name) or str(multi_checkpoint()) for name in ("grasp", "carry", "stow")}
    if not args.demo:
        checkpoints["paint"] = args.paint
    policies = {name: load_policy(env, name, path) for name, path in checkpoints.items()}
    mission = SimMission(env, policies, canvases, cfg, states=demo_plan() if args.demo else None, seed=args.seed)
    if not args.video:
        results = mission.run(args.max_steps)
    else:
        import imageio.v2 as imageio

        from isaacbrush.paint_video import SHEET, WIDE, PaintFilm

        film = PaintFilm(env, views=(WIDE, SHEET))
        rate = 1.0 / env.unwrapped.step_dt
        writer = imageio.get_writer(
            out / "mission.mp4", fps=round(args.speed * rate), codec="libx264", quality=8, macro_block_size=1
        )

        def film_step(step, commands):
            """One frame of the first environment: its state, policy and painting."""
            command = commands[0]
            if command is None:
                return
            paint = env.unwrapped.command_manager.get_term("paint")
            measures = paint.model.metrics(paint.state)
            canvas = "" if command.canvas is None else f"   canvas {command.canvas + 1}"
            player = "scripted" if command.policy == "script" else f"policy {command.policy.upper()}"
            lines = [f"t = {step / rate:5.1f} s   x{args.speed:g}", f"{command.state}{canvas}   {player}"]
            if not args.demo:
                lines += [
                    f"fidelity {float(measures['fidelity'][0]):.2f}   load {float(paint.state['load'][0]):.2f}",
                    "cyan: target   magenta: paint   blue: both",
                ]
            writer.append_data(film.frame(lines))

        try:
            results = mission.run(args.max_steps, on_step=film_step)
        finally:
            writer.close()

    # results of every environment, while the application is still open
    report = []
    for index, result in enumerate(results):
        entry = asdict(result)
        entry["paintings"] = [{k: v for k, v in asdict(p).items() if k != "image"} for p in result.paintings]
        report.append(entry)
        print(f"[mission] env {index}: {result.status} in {result.steps} steps")
        for transition in result.transitions:
            canvas = "" if transition.canvas is None else f"({transition.canvas})"
            print(f"    {transition.state + canvas:>12}  {transition.outcome:>8}  {transition.steps:4d} steps  "
                  f"error {transition.error:.4f}")
        for painting in result.paintings:
            print(f"    canvas {painting.canvas}: fidelity {painting.fidelity:.3f}  lack {painting.lack:.3f}  "
                  f"excess {painting.excess:.3f}  load left {painting.load:.2f}")
            image = canvas_image(painting.image.numpy(), canvases[painting.canvas].numpy())
            image.save(out / f"env{index}_canvas{painting.canvas}.png")
    report = {"task": TASK, "checkpoints": checkpoints, "envs": report}
    (out / "mission.json").write_text(json.dumps(report, indent=2))
    env.close()
