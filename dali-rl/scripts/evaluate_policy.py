"""Evaluate a checkpoint of a brush task on every reset bank of its maneuvers, deterministic policy.

    python scripts/evaluate_policy.py --task Leo-Brush-Stow-SO101 --checkpoint <run>/model_<n>.pt --episodes 1024
    python scripts/evaluate_policy.py --task Leo-Brush-Mission-SO101 --solo outputs/politic_a/solo
    python scripts/evaluate_policy.py --task Leo-Brush-Mission-SO101

Prints one line per bank, and per mission step for a mission task, and writes the results next to the checkpoint as
``eval_<checkpoint name>.json``, or ``eval_mission_<checkpoint name>.json`` for a mission task. Without
``--checkpoint`` nor ``--solo``, the checkpoint is the single ``model_*.pt`` of ``outputs/politic_a/multi/``. With ``--solo``, each
maneuver is played by the expert checkpoint of ``<solo>/<maneuver>/``, the network switched whenever the maneuver
changes, and the results go to ``<solo>/eval_solo.json``, or ``<solo>/eval_mission_solo.json``.
"""

import argparse
import json
import sys
from pathlib import Path

import gymnasium as gym

from isaaclab.app import add_launcher_args, launch_simulation

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("--task", required=True, help="Brush task of the checkpoint.")
policy_source = parser.add_mutually_exclusive_group()
policy_source.add_argument(
    "--checkpoint", help="Path of the model_<iteration>.pt to evaluate, the one of outputs/politic_a/multi/ by default."
)
policy_source.add_argument("--solo", help="Folder of one <maneuver>/model_<iteration>.pt expert per maneuver.")
parser.add_argument("--num_envs", type=int, default=512, help="Environments, one episode each per round.")
parser.add_argument("--episodes", type=int, default=1024, help="Episodes per bank, rounded up to whole rounds.")
parser.add_argument("--banks", nargs="*", default=None, help="Banks to play (<maneuver>/<bank>), all by default.")
parser.add_argument("--pass_rate", type=float, default=None, help="Success rate each bank must exceed.")
parser.add_argument(
    "--success_scale", type=float, default=1.0, help="Factor on the distances bounding success."
)
parser.add_argument("--seed", type=int, default=None, help="Seed of the environment, the agent's by default.")
add_launcher_args(parser)
args = parser.parse_args()
sys.argv = sys.argv[:1]

import isaacbrush.tasks  # noqa: F401
from isaaclab_rl.entrypoints.common import close_env
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper, check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg
from isaaclab_tasks.utils import resolve_task_config
from isaacbrush.evaluation import MISSION_PASS_RATE, PASS_RATE, MissionResult, evaluate, report, switch_policies


MULTI = Path(__file__).resolve().parents[1] / "outputs" / "politic_a" / "multi"
"""Folder of the checkpoint of the unified policy."""


def single_checkpoint(folder: Path) -> Path:
    """The single model_<iteration>.pt of a folder."""
    found = sorted(folder.glob("model_*.pt"))
    if len(found) != 1:
        raise SystemExit(f"Expected one model_*.pt in {folder}, found {len(found)}.")
    return found[0].resolve()


def load_policy(env, agent_cfg, checkpoint: Path):
    """Deterministic policy of a checkpoint, on the environment."""
    runner = create_rsl_rl_runner(env, agent_cfg)
    runner.load(str(checkpoint))
    return runner.get_inference_policy(device=env.unwrapped.device)


env_cfg, agent_cfg = resolve_task_config(args.task, "rsl_rl_cfg_entry_point")
env_cfg.scene.num_envs = args.num_envs
env_cfg.seed = agent_cfg.seed if args.seed is None else args.seed
args.device = env_cfg.sim.device
# success bounds of the maneuver command, scaled by --success_scale
success = env_cfg.commands.maneuver
success.success_radius = {
    name: tuple(args.success_scale * radius for radius in radii) for name, radii in success.success_radius.items()
}
success.grasp_tolerance *= args.success_scale
success.free_hand_tip_radius *= args.success_scale
success.stow_floor_height *= args.success_scale
agent_cfg = handle_deprecated_rsl_rl_cfg(agent_cfg, check_rsl_rl_version())
mission = env_cfg.commands.maneuver.mission is not None
pass_rate = args.pass_rate if args.pass_rate is not None else MISSION_PASS_RATE if mission else PASS_RATE
if args.solo is None:
    checkpoint = Path(args.checkpoint).resolve() if args.checkpoint else single_checkpoint(MULTI)
    checkpoints = {None: checkpoint}
    agent_cfgs = {None: agent_cfg}
else:
    # expert of each maneuver: checkpoint and runner configuration of its single-maneuver task
    maneuvers = env_cfg.commands.maneuver.maneuvers
    checkpoints = {name: single_checkpoint(Path(args.solo) / name) for name in maneuvers}
    agent_cfgs = {
        name: handle_deprecated_rsl_rl_cfg(
            resolve_task_config(f"Leo-Brush-{name.capitalize()}-SO101", "rsl_rl_cfg_entry_point")[1],
            check_rsl_rl_version(),
        )
        for name in maneuvers
    }

with launch_simulation(env_cfg, args):
    env = RslRlVecEnvWrapper(gym.make(args.task, cfg=env_cfg), clip_actions=agent_cfg.clip_actions)
    policies = {name: load_policy(env, agent_cfgs[name], path) for name, path in checkpoints.items()}
    policy = policies[None] if args.solo is None else switch_policies(env, policies)
    results = evaluate(env, policy, args.episodes, args.banks, pass_rate)
    close_env(env)

for result in results:
    print(
        f"{result.bank:>28}  success {result.success_rate:6.1%} [{result.success_low:6.1%}, {result.success_high:6.1%}]"
        f"  final {result.final_success_rate:6.1%}  hold {result.hold_rate:6.1%}  distance {result.distance:6.3f} m"
        f"  abnormal {result.abnormal_rate:6.1%}  dropped {result.dropped_rate:6.1%}"
        f"  return {result.episode_return:6.2f} / {result.max_return:6.2f}"
        f"  {'PASS' if result.passed else 'FAIL'}  ({result.episodes} episodes)"
    )
    if isinstance(result, MissionResult):
        for step in result.steps:
            time = "" if step.time is None else f"  in {step.time:5.1f} s"
            print(f"{step.step:>36}  ({step.maneuver:>5})  completed {step.completed_rate:6.1%}{time}")
output = report(results)
print("PASS" if output["passed"] else "FAIL", f"(each bank above {pass_rate:.0%})")
if args.solo is None:
    checkpoint = checkpoints[None]
    folder, stem, source = checkpoint.parent, checkpoint.stem, str(checkpoint)
else:
    folder, stem, source = Path(args.solo).resolve(), "solo", {name: str(path) for name, path in checkpoints.items()}
output.update(
    task=args.task, checkpoint=source, seed=env_cfg.seed, pass_rate=pass_rate, success_scale=args.success_scale
)
name = f"eval_mission_{stem}.json" if mission else f"eval_{stem}.json"
(folder / name).write_text(json.dumps(output, indent=2))
