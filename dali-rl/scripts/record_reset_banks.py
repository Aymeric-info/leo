"""Record the reset banks of a brush task, or replay recorded banks to check them by eye.

    python scripts/record_reset_banks.py --task Leo-Brush-Carry-SO101 --num_envs 512 --num_states 4000
    python scripts/record_reset_banks.py --task Leo-Brush-SO101 --banks grasp/jar_hand_anywhere stow/held_above_jar
    python scripts/record_reset_banks.py --task Leo-Brush-Carry-SO101 --num_envs 16 --show --viz kit
"""

import argparse
import sys
from pathlib import Path

import gymnasium as gym

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", required=True, help="Brush task whose banks are recorded.")
parser.add_argument("--num_envs", type=int, default=512, help="Candidates per recording round.")
parser.add_argument("--num_states", type=int, default=4000, help="States per bank.")
parser.add_argument("--banks", nargs="*", default=None, help="Banks to record (<maneuver>/<bank>), all by default.")
parser.add_argument("--show", action="store_true", help="Replay the recorded banks instead of recording them.")
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = sys.argv[:1]

import isaacbrush.tasks  # noqa: F401
from isaaclab_tasks.utils import resolve_task_config
from isaacbrush.banks.recorder import BankRecorder, show_banks
from isaacbrush.mdp.reset_banks import bank_keys
from isaacbrush.tasks.so101.maneuver_env_cfg import BANK_LAYOUT, BANK_SETTINGS

env_cfg, _ = resolve_task_config(args.task, "")
env_cfg.scene.num_envs = args.num_envs
bank_dir = Path(env_cfg.events.reset_from_banks.params["bank_dir"])
banks = args.banks or bank_keys(env_cfg.maneuvers)
env_cfg.events.reset_from_banks = None
# a candidate is kept on the recorder's own checks, not on the rules of the maneuver
env_cfg.terminations.brush_dropped = None
env_cfg.rewards.dropped = None
env_cfg.seed = None
args.device = env_cfg.sim.device

with launch_simulation(env_cfg, args):
    env = gym.make(args.task, cfg=env_cfg).unwrapped
    if args.show:
        show_banks(env, bank_dir, banks)
    else:
        recorder = BankRecorder(env, BANK_SETTINGS, BANK_LAYOUT)
        for bank in banks:
            recorder.record(Path(bank).name, args.num_states, bank_dir / f"{bank}.pt")
    env.close()
