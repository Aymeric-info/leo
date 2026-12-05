"""Evaluation of a policy of the brush tasks: success rate of full episodes started from each reset bank of each
maneuver of the task.

Each bank is played alone, one episode per environment and per round, with the policy taken deterministically.
The outcome of an episode is read from the maneuver command: the sticky success flag, whether the success condition
still held when the episode ended, the final distance to the target, the held flag and whether the episode ended on
an abnormal robot state or on a dropped brush. The return of each episode is summed from the reward manager, in
total and per reward term, beside its upper bound. A mission task also reports, for each of its steps, the share of the
episodes that completed it and the time it took.

The policy is either one network for every maneuver, or one network per maneuver switched at each change of
maneuver (:func:`switch_policies`).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

import torch

from .mdp.maneuver_cfg import MANEUVERS

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

    from .mdp.maneuver import ManeuverCommand
    from .mdp.reset_banks import MultiResetManager

PASS_RATE = 0.9
"""Success rate a bank must exceed for the maneuver to pass."""

MISSION_PASS_RATE = 0.8
"""Share of full missions a starting bank must exceed for the mission to pass."""

OUTCOMES = ("success", "final_success", "hold", "distance", "abnormal", "dropped")
"""Per-episode outcomes, in the order :func:`summarize` takes them."""

ONCE_TERMS = {"release": "stow"}
"""Reward terms paid at most once per episode, and the maneuver that pays each."""

RADIUS_TERMS = {"target_precision": ("grasp", "carry")}
"""Reward terms paid only by the maneuvers whose success is a distance, and those maneuvers."""


@dataclass
class BankResult:
    """Outcome of the episodes played from one bank."""

    bank: str
    episodes: int
    success_rate: float
    success_low: float
    success_high: float
    final_success_rate: float
    hold_rate: float
    distance: float
    abnormal_rate: float
    dropped_rate: float
    passed: bool
    episode_return: float = 0.0
    max_return: float = 0.0
    return_terms: dict[str, float] = field(default_factory=dict)


@dataclass
class StepResult:
    """Outcome of one mission step over the episodes of a bank."""

    step: str
    maneuver: str
    completed_rate: float
    time: float | None


@dataclass
class MissionResult(BankResult):
    """Outcome of the missions started from one bank: that of their last step, then of each step."""

    steps: list[StepResult] = field(default_factory=list)


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval of a proportion, 95 % by default."""
    if total == 0:
        return 0.0, 1.0
    rate = successes / total
    denominator = 1 + z**2 / total
    center = (rate + z**2 / (2 * total)) / denominator
    half = z * math.sqrt(rate * (1 - rate) / total + z**2 / (4 * total**2)) / denominator
    return max(0.0, center - half), min(1.0, center + half)


def max_return(env: ManagerBasedRLEnv, maneuvers: Sequence[str]) -> float:
    """Upper bound of the return of an episode playing ``maneuvers``: every per-step reward term of positive weight at
    its largest value, 1, over the whole episode, the terms of :data:`RADIUS_TERMS` only when one of their maneuvers
    is played, and each term of :data:`ONCE_TERMS` paid once by its maneuver."""
    manager = env.reward_manager
    total = 0.0
    for name in manager.active_terms:
        weight = manager.get_term_cfg(name).weight
        if weight <= 0.0:
            continue
        if name in ONCE_TERMS:
            total += weight * env.step_dt if ONCE_TERMS[name] in maneuvers else 0.0
        elif name in RADIUS_TERMS:
            paid = any(maneuver in RADIUS_TERMS[name] for maneuver in maneuvers)
            total += weight * env.max_episode_length_s if paid else 0.0
        else:
            total += weight * env.max_episode_length_s
    return total


def summarize(
    bank: str,
    success: torch.Tensor,
    final_success: torch.Tensor,
    hold: torch.Tensor,
    distance: torch.Tensor,
    abnormal: torch.Tensor,
    dropped: torch.Tensor,
    pass_rate: float = PASS_RATE,
    returns: Mapping[str, torch.Tensor] | None = None,
    return_bound: float = 0.0,
) -> BankResult:
    """Result of a bank from the per-episode outcomes, each of shape (episodes,).

    Args:
        returns: Return of each episode per reward term, each of shape (episodes,).
        return_bound: Upper bound of the return of an episode, see :func:`max_return`.
    """
    terms = {name: value.mean().item() for name, value in (returns or {}).items()}
    total = len(success)
    low, high = wilson_interval(int(success.sum()), total)
    rate = success.float().mean().item()
    return BankResult(
        bank=bank,
        episodes=total,
        success_rate=rate,
        success_low=low,
        success_high=high,
        final_success_rate=final_success.float().mean().item(),
        hold_rate=hold.float().mean().item(),
        distance=distance.mean().item(),
        abnormal_rate=abnormal.float().mean().item(),
        dropped_rate=dropped.float().mean().item(),
        passed=rate > pass_rate,
        episode_return=sum(terms.values()),
        max_return=return_bound,
        return_terms=terms,
    )


def summarize_mission(
    bank: str,
    steps: Sequence[tuple[str, str]],
    outcomes: dict[str, torch.Tensor],
    step_dt: float,
    pass_rate: float = MISSION_PASS_RATE,
    returns: Mapping[str, torch.Tensor] | None = None,
    return_bound: float = 0.0,
) -> MissionResult:
    """Result of the missions started from a bank.

    Args:
        bank: Name of the starting bank.
        steps: Name and maneuver of each mission step.
        outcomes: Per-episode outcomes of :data:`OUTCOMES`, each of shape (episodes,), and ``completed_at``, the
            control step of the episode each mission step was completed at, -1 when it was not, shape
            (episodes, steps).
        step_dt: Duration of a control step [s].
        pass_rate: Success rate the bank must exceed.
        returns: Return of each episode per reward term, each of shape (episodes,).
        return_bound: Upper bound of the return of an episode, see :func:`max_return`.
    """
    result = summarize(bank, *(outcomes[name] for name in OUTCOMES), pass_rate, returns, return_bound)
    completed_at = outcomes["completed_at"]
    # control step each mission step started at: the end of the previous one
    started_at = torch.cat((torch.zeros_like(completed_at[:, :1]), completed_at[:, :-1]), dim=1)
    results = []
    for index, (name, maneuver) in enumerate(steps):
        done = completed_at[:, index] >= 0
        duration = (completed_at[done, index] - started_at[done, index]).float() * step_dt
        results.append(
            StepResult(
                step=name,
                maneuver=maneuver,
                completed_rate=done.float().mean().item(),
                time=duration.mean().item() if done.any() else None,
            )
        )
    return MissionResult(**asdict(result), steps=results)


def _ended_by(env: ManagerBasedRLEnv, term: str) -> torch.Tensor:
    """Whether the termination ``term`` fired at the last step, shape (N,); never when the task has no such term."""
    terminations = env.termination_manager
    if term not in terminations.active_terms:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    return terminations.get_term(term)


@torch.inference_mode()
def play_episodes(env, policy: Callable, bank: str, rounds: int) -> dict[str, torch.Tensor]:
    """Play ``rounds`` episodes in every environment, all drawn from ``bank``, and return their outcomes.

    Args:
        env: Vectorized environment wrapper of a maneuver task (``reset``, ``step``, ``get_observations``).
        policy: Maps the observations to the actions.
        bank: Name of the reset bank to start from, ``<maneuver>/<bank>``.
        rounds: Number of episodes per environment.

    Returns:
        Per-episode outcomes of :data:`OUTCOMES`, each of shape (episodes,); ``returns``, the return of each episode
        per reward term in the order of the reward manager, shape (episodes, terms); with a mission, also
        ``completed_at``, the control step of the episode each mission step was completed at, -1 when it was not,
        shape (episodes, steps).
    """
    base: ManagerBasedRLEnv = env.unwrapped
    command: ManeuverCommand = base.command_manager.get_term("maneuver")
    banks: MultiResetManager = base.event_manager.get_term_cfg(command.cfg.bank_term).func
    banks.force_bank(bank)
    steps = len(command.cfg.mission or [])

    num, device = base.num_envs, base.device
    terms = len(base.reward_manager.active_terms)
    names = OUTCOMES + ("returns",) + (("completed_at",) if steps else ())
    outcomes = {name: [] for name in names}
    for _ in range(rounds):
        env.reset()
        obs = env.get_observations()
        finished = torch.zeros(num, dtype=torch.bool, device=device)
        episode = {
            "success": torch.zeros(num, dtype=torch.bool, device=device),
            "final_success": torch.zeros(num, dtype=torch.bool, device=device),
            "hold": torch.zeros(num, dtype=torch.bool, device=device),
            "distance": torch.zeros(num, device=device),
            "abnormal": torch.zeros(num, dtype=torch.bool, device=device),
            "dropped": torch.zeros(num, dtype=torch.bool, device=device),
            "returns": torch.zeros(num, terms, device=device),
        }
        if steps:
            episode["completed_at"] = torch.full((num, steps), -1, dtype=torch.long, device=device)
        while not finished.all():
            # state before the step: the step resets the environments that end
            before = {
                "success": command.succeeded.clone(),
                "final_success": command.settled(),
                "hold": command.metrics["hold"] > 0.5,
                "distance": command.metrics["distance"].clone(),
            }
            if steps:
                # mission steps completed so far, the last one once the mission has succeeded
                completed = command.mission_step + command.succeeded.long()
                newly = (completed[:, None] > torch.arange(steps, device=device)) & (episode["completed_at"] < 0)
                newly &= ~finished[:, None]
                episode["completed_at"][newly] = base.episode_length_buf[:, None].expand(num, steps)[newly]
            obs, _, dones, _ = env.step(policy(obs))
            # weighted reward of each term at this step, kept through the resets of the step
            episode["returns"][~finished] += base.reward_manager._step_reward[~finished] * base.step_dt
            ended = dones.bool() & ~finished
            before["abnormal"] = _ended_by(base, "abnormal_robot")
            before["dropped"] = _ended_by(base, "brush_dropped")
            for name, value in before.items():
                episode[name][ended] = value[ended]
            finished |= ended
        for name, value in episode.items():
            outcomes[name].append(value)
    return {name: torch.cat(values) for name, values in outcomes.items()}


def play_bank(env, policy: Callable, bank: str, rounds: int, pass_rate: float | None = None) -> BankResult:
    """Play ``rounds`` episodes in every environment, all drawn from ``bank``, and summarize them.

    Args:
        env: Vectorized environment wrapper of a maneuver task.
        policy: Maps the observations to the actions.
        bank: Name of the reset bank to start from, ``<maneuver>/<bank>``.
        rounds: Number of episodes per environment.
        pass_rate: Success rate the bank must exceed; :data:`PASS_RATE`, or :data:`MISSION_PASS_RATE` for a
            mission, when ``None``.
    """
    base: ManagerBasedRLEnv = env.unwrapped
    command_cfg = base.command_manager.get_term("maneuver").cfg
    mission = command_cfg.mission
    outcomes = play_episodes(env, policy, bank, rounds)
    returns = dict(zip(base.reward_manager.active_terms, outcomes["returns"].unbind(dim=1)))
    if mission is None:
        rate = PASS_RATE if pass_rate is None else pass_rate
        bound = max_return(base, [bank.split("/")[0]])
        return summarize(bank, *(outcomes[name] for name in OUTCOMES), rate, returns, bound)
    rate = MISSION_PASS_RATE if pass_rate is None else pass_rate
    steps = [(step.name, step.maneuver) for step in mission]
    bound = max_return(base, [step.maneuver for step in mission])
    return summarize_mission(bank, steps, outcomes, base.step_dt, rate, returns, bound)


def evaluate(
    env, policy: Callable, episodes: int, banks: Sequence[str] | None = None, pass_rate: float | None = None
) -> list[BankResult]:
    """Evaluate a policy on every bank of its task, or on the given ones.

    Args:
        env: Vectorized environment wrapper of a maneuver task.
        policy: Maps the observations to the actions.
        episodes: Episodes per bank, rounded up to a whole number of rounds of one episode per environment.
        banks: Banks to play (``<maneuver>/<bank>``), all banks of every maneuver of the task by default.
        pass_rate: Success rate each bank must exceed, see :func:`play_bank`.
    """
    base: ManagerBasedRLEnv = env.unwrapped
    rounds = math.ceil(episodes / base.num_envs)
    command: ManeuverCommand = base.command_manager.get_term("maneuver")
    manager: MultiResetManager = base.event_manager.get_term_cfg(command.cfg.bank_term).func
    names = list(banks or manager.bank_names)
    return [play_bank(env, policy, name, rounds, pass_rate) for name in names]


def switch_policies(env, policies: Mapping[str, Callable]) -> Callable:
    """Policy that acts, in each environment, with the policy of the maneuver it plays at that step.

    Args:
        env: Vectorized environment wrapper of a maneuver task.
        policies: Policy of each maneuver the task plays, by maneuver name.
    """
    command: ManeuverCommand = env.unwrapped.command_manager.get_term("maneuver")
    missing = set(command.cfg.maneuvers) - set(policies)
    if missing:
        raise ValueError(f"No policy for the maneuvers {sorted(missing)}.")
    names = list(policies)
    # position in ``names`` of each maneuver of MANEUVERS, -1 when it has no policy
    lookup = torch.tensor([names.index(name) if name in names else -1 for name in MANEUVERS], device=command.device)
    envs = torch.arange(command.num_envs, device=command.device)

    def policy(obs):
        actions = torch.stack([policies[name](obs) for name in names])
        return actions[lookup[command.maneuver_ids], envs]

    return policy


def report(results: Sequence[BankResult]) -> dict:
    """Results of all banks as a dictionary: per bank, and whether the maneuver or the mission passes."""
    return {"passed": all(result.passed for result in results), "banks": {r.bank: asdict(r) for r in results}}
