"""How many seeds an arm needs to tell its effect from seed noise, by simulation.

A seed's success is drawn as Beta(mean p, sd `--sd-seed`) (seed-to-seed spread of a trained
policy), then measured on `--episodes` eval episodes (binomial). Arm and control run
independent seeds. Each simulated wave is decided by a one-sided Welch t-test at `--alpha`.

    python seeds_needed.py --p 0.60 --delta 0.08 --sd-seed 0.05
    python seeds_needed.py --p 0.60 --delta 0.08 --from-values 0.61,0.66,0.58,0.63

Prints, per seed count: the power (effect found when it is real), the false-positive rate
(effect found when there is none), and how often the naive "arm mean above control mean"
gets the sign wrong; then the smallest effect detectable at 80 % power. `--from-values`
estimates `--sd-seed` from the final successes of past seeds of one same config (the
binomial part of their spread removed). numpy only.
"""

from __future__ import annotations

import argparse

import numpy as np


def beta_draw(rng, mean: float, sd: float, size) -> np.ndarray:
    mean = float(np.clip(mean, 1e-3, 1 - 1e-3))
    if sd <= 0:
        return np.full(size, mean)
    k = mean * (1 - mean) / sd**2 - 1
    if k <= 0:
        raise SystemExit(f"--sd-seed {sd} too wide for a mean of {mean}")
    return rng.beta(mean * k, (1 - mean) * k, size)


def measured(rng, mean: float, sd: float, episodes: int, size) -> np.ndarray:
    return rng.binomial(episodes, beta_draw(rng, mean, sd, size)) / episodes


def t_critical(rng, df: int, alpha: float) -> float:
    return float(np.quantile(rng.standard_t(df, 400_000), 1 - alpha))


def decide(arm: np.ndarray, ctrl: np.ndarray, crit: float) -> np.ndarray:
    n = arm.shape[1]
    se = np.sqrt(arm.var(axis=1, ddof=1) / n + ctrl.var(axis=1, ddof=1) / n)
    return (arm.mean(axis=1) - ctrl.mean(axis=1)) > crit * np.maximum(se, 1e-9)


def rates(rng, p: float, delta: float, sd: float, episodes: int, n: int, sims: int, alpha: float):
    crit = t_critical(rng, 2 * n - 2, alpha)
    ctrl = measured(rng, p, sd, episodes, (sims, n))
    arm = measured(rng, p + delta, sd, episodes, (sims, n))
    null = measured(rng, p, sd, episodes, (sims, n))
    power = decide(arm, ctrl, crit).mean()
    false_pos = decide(null, ctrl, crit).mean()
    wrong_sign = (arm.mean(axis=1) <= ctrl.mean(axis=1)).mean()
    return power, false_pos, wrong_sign


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--p", type=float, required=True, help="control's eval success")
    ap.add_argument("--delta", type=float, required=True, help="the effect the arm should show")
    ap.add_argument("--sd-seed", type=float, default=None, help="seed-to-seed sd of success")
    ap.add_argument("--from-values", default=None, help="past seeds' successes, comma-separated")
    ap.add_argument("--episodes", type=int, default=1024, help="eval episodes per seed (evaluate_policy.py: per bank)")
    ap.add_argument("--seeds", default="2,3,4,5,6,8")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--sims", type=int, default=20_000)
    ap.add_argument("--rng", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.rng)

    sd = a.sd_seed
    if a.from_values:
        v = np.array([float(x) for x in a.from_values.split(",")])
        if len(v) < 2:
            raise SystemExit("--from-values needs at least two seeds")
        binom = v.mean() * (1 - v.mean()) / a.episodes
        sd = float(np.sqrt(max(v.var(ddof=1) - binom, 0.0)))
        print(f"sd-seed from {len(v)} seeds: {sd:.3f} (raw sd {v.std(ddof=1):.3f})")
    if sd is None:
        raise SystemExit("give --sd-seed or --from-values (an A/A wave measures it)")

    seeds = [int(s) for s in a.seeds.split(",")]
    print(f"p={a.p:.2f} delta={a.delta:+.3f} sd-seed={sd:.3f} episodes={a.episodes} alpha={a.alpha}")
    print("seeds  power  false+  naive-wrong-sign")
    for n in seeds:
        power, fp, ws = rates(rng, a.p, a.delta, sd, a.episodes, n, a.sims, a.alpha)
        print(f"{n:>5}  {power:5.2f}  {fp:6.3f}  {ws:16.3f}")
    print("smallest effect at 80 % power:")
    for n in seeds:
        lo, hi = 0.0, 1.0 - a.p
        for _ in range(14):
            mid = (lo + hi) / 2
            if rates(rng, a.p, mid, sd, a.episodes, n, a.sims // 4, a.alpha)[0] >= 0.8:
                hi = mid
            else:
                lo = mid
        print(f"{n:>5}  {hi:+.3f}")


if __name__ == "__main__":
    main()
