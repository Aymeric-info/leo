"""Play a trained brush policy with the Isaac Lab RSL-RL playback entry point and the dali runners.

Same arguments as ``isaaclab play --rl_library rsl_rl``, for example:

    python scripts/play.py --task Leo-Paint-SO101 --num_envs 16 --checkpoint <run>/model_<n>.pt --viz kit
"""

import sys

import isaacbrush.tasks  # noqa: F401
from dali.early_stop import create_runner
from isaaclab_rl.entrypoints.backends import play_rsl_rl

play_rsl_rl.create_rsl_rl_runner = create_runner
play_rsl_rl.run(sys.argv[1:])
