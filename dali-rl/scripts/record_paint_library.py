"""Record a library of reference paintings of the paint task with the scripted painter.

    python scripts/record_paint_library.py --num_envs 256 --num_paintings 4000
    python scripts/record_paint_library.py --preset straight --num_envs 256 --num_paintings 2000
"""

import argparse
import sys

import gymnasium as gym

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", default="Leo-Paint-SO101", help="Paint task whose library is recorded.")
parser.add_argument("--preset", default="default", help="Draw of the strokes, a key of STROKE_PRESETS.")
parser.add_argument("--num_envs", type=int, default=256, help="Executions per recording round.")
parser.add_argument("--num_paintings", type=int, default=4000, help="Reference paintings kept in the library.")
parser.add_argument("--name", default=None, help="Library name, the name of its file; the preset by default.")
parser.add_argument("--holdout", type=float, default=0.1, help="Share of the paintings held out for evaluation.")
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = sys.argv[:1]

import isaacbrush.tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config
from isaacbrush.banks.painter import LibraryRecorder
from isaacbrush.tasks.so101.maneuver_env_cfg import BANK_LAYOUT, BANK_SETTINGS
from isaacbrush.tasks.so101.paint_env_cfg import LIBRARY_DIR, STROKE_PRESETS

env_cfg, _ = resolve_task_config(args.task, "")
env_cfg.scene.num_envs = args.num_envs
env_cfg.events.reset_from_library = None
# an execution is kept on the recorder's own checks, the environment never ends it
env_cfg.terminations.time_out = None
env_cfg.terminations.brush_lost = None
env_cfg.terminations.abnormal_robot = None
env_cfg.rewards.brush_lost = None
env_cfg.seed = None
args.device = env_cfg.sim.device

with launch_simulation(env_cfg, args):
    env = gym.make(args.task, cfg=env_cfg).unwrapped
    recorder = LibraryRecorder(env, BANK_SETTINGS, BANK_LAYOUT, STROKE_PRESETS[args.preset])
    recorder.record(args.num_paintings, LIBRARY_DIR / f"{args.name or args.preset}.pt", args.holdout)
    env.close()
