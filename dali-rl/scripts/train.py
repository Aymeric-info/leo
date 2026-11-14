"""Train a brush task with the Isaac Lab RSL-RL training entry point and the dali runner, which stops on success.

Same arguments as ``isaaclab train --rl_library rsl_rl``, run from the run folder, for example:

    python ../../scripts/train.py --task Leo-Brush-Carry-SO101 --num_envs 1024 --run_name carry
"""

import sys

import isaacbrush.tasks  # noqa: F401
from dali.early_stop import create_runner
from isaaclab_rl.entrypoints.backends import train_rsl_rl

train_rsl_rl.create_rsl_rl_runner = create_runner
train_rsl_rl.run(sys.argv[1:])
