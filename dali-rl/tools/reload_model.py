"""Load checkpoints strictly into the runner today's code builds for their task, on one headless environment.

    python tools/reload_model.py --task Leo-Brush-SO101 <model_<n>.pt> [<model_<n>.pt> ...]

Prints one line per checkpoint and exits non-zero when any fails to load.
"""

import argparse
import sys
import traceback

import gymnasium as gym

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", required=True)
parser.add_argument("checkpoints", nargs="+")
add_launcher_args(parser)
args = parser.parse_args()
args.headless = True
sys.argv = sys.argv[:1]

import isaacbrush.tasks  # noqa: F401
from dali.early_stop import create_runner
from isaaclab_rl.entrypoints.common import close_env
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import resolve_task_config

env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs = 1
args.device = env_cfg.sim.device
agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())

failed = 0
with launch_simulation(env_cfg, args):
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    for path in args.checkpoints:
        try:
            create_runner(env, agent_cfg).load(path, strict=True)
            print(f"[reload] ok    {path}")
        except Exception:  # every checkpoint is tried and reported
            failed += 1
            print(f"[reload] FAIL  {path}\n{traceback.format_exc()}")
    close_env(env)
sys.exit(1 if failed else 0)
