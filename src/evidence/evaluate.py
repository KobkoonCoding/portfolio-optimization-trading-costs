"""Scores and tests for monthly strategy returns.

The utility of an unscaled portfolio return x is E[x - x^2 / 2]. Holding a times the portfolio gives at best
D = E[x]^2 / (2 E[x^2]), reached at a = E[x] / E[x^2]. So utility = D - (loss from holding the wrong amount):
D depends on the direction of the weights only, the loss on their scale only.
"""
from __future__ import annotations

import numpy as np

BLOCK = 6.0
MONTHS_A_YEAR = 12


def sharpe(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x.mean(axis=axis) / x.std(axis=axis, ddof=1) * np.sqrt(MONTHS_A_YEAR)


def utility(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return (x - x**2 / 2).mean(axis=axis)


def direction(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return x.mean(axis=axis) ** 2 * np.sign(x.mean(axis=axis)) / (2 * (x**2).mean(axis=axis))


def scale_loss(x: np.ndarray, axis: int = -1) -> np.ndarray:
    return direction(x, axis) - utility(x, axis)


def resample(months: int, draws: int, seed: int, block: float = BLOCK) -> np.ndarray:
    """Row numbers of a stationary block bootstrap (Politis and Romano 1994), draws x months."""
    rng = np.random.default_rng(seed)
    start = rng.integers(months, size=(draws, months))
    fresh = rng.random((draws, months)) < 1 / block
    fresh[:, 0] = True
    where = np.maximum.accumulate(np.where(fresh, np.arange(months), 0), axis=1)
    return (np.take_along_axis(start, where, axis=1) + np.arange(months) - where) % months


def compare(x: np.ndarray, y: np.ndarray, statistic=sharpe, draws: int = 4999, seed: int = 0) -> dict[str, float]:
    """statistic(x) - statistic(y), same months. p_greater tests "not larger" with the centered bootstrap."""
    gap = float(statistic(x) - statistic(y))
    rows = resample(len(x), draws, seed)
    boot = statistic(x[rows]) - statistic(y[rows])
    low, high = np.quantile(boot, [0.025, 0.975])
    return {"gap": gap, "se": float(boot.std(ddof=1)), "low": float(low), "high": float(high),
            "p_greater": float((1 + (boot - gap >= gap).sum()) / (draws + 1)),
            "p_two_sided": float((1 + (np.abs(boot - gap) >= abs(gap)).sum()) / (draws + 1))}


def holm(p: dict[str, float]) -> dict[str, float]:
    out, worst = {}, 0.0
    for rank, (name, value) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        worst = max(worst, min(1.0, (len(p) - rank) * value))
        out[name] = worst
    return out


def deflated_sharpe(x: np.ndarray, trials: np.ndarray) -> float:
    """Bailey and Lopez de Prado (2014): probability that the Sharpe ratio beats the best of N lucky trials.

    `trials` holds the monthly Sharpe ratios of every strategy tried, this one included.
    """
    from scipy.stats import kurtosis, norm, skew

    sr, n = x.mean() / x.std(ddof=1), len(trials)
    euler = 0.5772156649015329
    lucky = trials.std(ddof=1) * ((1 - euler) * norm.ppf(1 - 1 / n) + euler * norm.ppf(1 - 1 / (n * np.e)))
    spread = np.sqrt(1 - skew(x) * sr + (kurtosis(x, fisher=False) - 1) / 4 * sr**2)
    return float(norm.cdf((sr - lucky) * np.sqrt(len(x) - 1) / spread))


def shapley(value: dict[frozenset, float], players: tuple[str, ...]) -> dict[str, float]:
    """Exact Shapley values from the value of every subset."""
    from itertools import combinations
    from math import factorial

    n, out = len(players), {}
    for p in players:
        others = [q for q in players if q != p]
        out[p] = sum(factorial(r) * factorial(n - r - 1) / factorial(n) * (value[frozenset(s) | {p}] - value[frozenset(s)])
                     for r in range(n) for s in combinations(others, r))
    return out


def own_record(raw: np.ndarray, window: int | None = None, first: int = 60, cap: float = 2.0) -> np.ndarray:
    """How much of the portfolio to hold each year, from its own past held returns: mean(x) / mean(x^2), in [0, cap].

    One number for each month, constant inside a year. Before `first` months exist it is 1.
    """
    scale = np.ones(len(raw))
    for start in range(first, len(raw), 12):
        past = raw[max(0, start - window) if window else 0 : start]
        scale[start : start + 12] = np.clip(past.mean() / np.mean(past**2), 0.0, cap)
    return scale
