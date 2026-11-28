"""Film a checkpoint of a paint task with the Isaac Sim (RTX) renderer, one mp4 per episode, deterministic policy.

    python scripts/record_paint_video.py --checkpoint <run>/model_<n>.pt
    python scripts/record_paint_video.py --task Leo-Paint-SO101 --checkpoint <run>/model_<n>.pt --episodes 5 --split train

Each episode starts from a painting of the library (``--split``, ``--start``) and runs to the time limit; the videos go
to ``<checkpoint folder>/videos/`` unless ``--out`` is given.
"""

import argparse
import sys
from pathlib import Path

import gymnasium as gym

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", default="Leo-Paint-Straight-SO101", help="Paint task of the checkpoint.")
parser.add_argument("--checkpoint", required=True, help="Path of the model_<iteration>.pt to film.")
parser.add_argument("--episodes", type=int, default=3, help="Episodes filmed, one video each.")
parser.add_argument("--split", default="holdout", choices=("train", "holdout"), help="Paintings the episodes start from.")
parser.add_argument("--start", default="begin", choices=("begin", "anywhere"), help="Start type of the episodes.")
parser.add_argument("--seed", type=int, default=7, help="Seed of the environment.")
parser.add_argument("--out", default=None, help="Folder of the videos, <checkpoint folder>/videos by default.")
parser.add_argument("--width", type=int, default=1280, help="Width of the rendered frames [pixel].")
parser.add_argument("--height", type=int, default=800, help="Height of the rendered frames [pixel].")
add_launcher_args(parser)
args = parser.parse_args()
# the frame capture of the visualizer needs the camera rendering extensions
args.enable_cameras = True
sys.argv = sys.argv[:1]

import isaacbrush.tasks  # noqa: F401
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from isaaclab_tasks.utils import resolve_task_config
from isaaclab_visualizers.kit import KitVisualizerCfg

from dali.early_stop import create_runner
from isaacbrush.paint_video import PaintFilm, record_episode

checkpoint = Path(args.checkpoint).resolve()
out = Path(args.out) if args.out else checkpoint.parent / "videos"

env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point", play_mode=True)
env_cfg.scene.num_envs = 1
env_cfg.seed = args.seed
# the episode runs to its last step, filmed before the reset
env_cfg.terminations.time_out = None
env_cfg.sim.visualizer_cfgs = [
    KitVisualizerCfg(headless=False, window_width=args.width, window_height=args.height)
]
args.device = env_cfg.sim.device
agent_cfg.device = env_cfg.sim.device

with launch_simulation(env_cfg, args):
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    runner = create_runner(env, agent_cfg)
    runner.load(str(checkpoint), load_cfg={"optimizer": False})
    policy = runner.get_inference_policy(device=env.unwrapped.device)
    library = env.unwrapped.event_manager.get_term_cfg(env_cfg.commands.paint.library_term).func
    library.force(args.split, args.start)

    film = PaintFilm(env)
    for episode in range(args.episodes):
        name = f"{checkpoint.stem}_{args.split}_{args.start}_{episode}.mp4"
        video = record_episode(film, policy, out / name)
        measures = video.measures
        print(
            f"[video] {video.path}: painting {video.row}, fidelity {measures['fidelity']:.3f}, "
            f"excess {measures['excess']:.3f}, success {measures['success']:.0f}"
            + ("" if video.ended is None else f", ended at step {video.ended}")
        )
    env.close()
