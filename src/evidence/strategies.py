"""Every investor in the study. Each gets the same knowledge at the end of a year and sets weights for the next.

A decision has `weights` (in units of a predictor scaled to volatility one, months x predictors when they
change inside the year) and, when the investor forecasts, `premium` (monthly Sharpe ratio, next 12 months).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .costaware import solve, trades
from .costs import market
from .investor import Knowledge, shrunk_correlation
from .learned import fourier_ridge, trees
from .model import BOTH, DRIFT, PAR, PUBLICATION, Averages, Prices, learn

RIDGES = tuple(np.geomspace(0.01, 100, 25))
FOLDS = 3


@dataclass(frozen=True)
class Decision:
    weights: np.ndarray
    premium: np.ndarray | None = None
    prices: Prices | None = None
    ridge: float | None = None
    variance: np.ndarray | None = None


@dataclass
class Memory:
    """What an investor carries from one year to the next: starting points for learning."""

    prices: dict[str, Prices] = field(default_factory=dict)
    notes: dict[str, dict] = field(default_factory=dict)


def _means_and_cov(scaled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.nanmean(scaled, axis=0), shrunk_correlation(scaled)


def ridge_by_cross_validation(scaled: np.ndarray, ridges=RIDGES) -> float:
    """The rule of Kozak, Nagel and Santosh (2020): contiguous folds, cross-sectional out-of-sample R^2."""
    blocks = np.array_split(np.arange(len(scaled)), FOLDS)
    score = np.zeros(len(ridges))
    for test in blocks:
        train = np.setdiff1d(np.arange(len(scaled)), test)
        ok = (np.isfinite(scaled[test]).sum(0) >= 24) & (np.isfinite(scaled[train]).sum(0) >= 60)
        if ok.sum() < 3:
            continue
        mean, cov = _means_and_cov(scaled[train][:, ok])
        mean_test, cov_test = _means_and_cov(scaled[test][:, ok])
        for i, g in enumerate(ridges):
            miss = mean_test - cov_test @ np.linalg.solve(cov + g * np.eye(ok.sum()), mean)
            score[i] += 1 - miss @ miss / (mean_test @ mean_test)
    return float(ridges[int(np.argmax(score))])


def ridge_weights(k: Knowledge, ridge: float, window: int | None = None) -> np.ndarray:
    mean = k.past_mean if window is None else np.nan_to_num(np.nanmean(k.scaled[-window:], axis=0))
    return np.linalg.solve(k.corr + ridge * np.eye(len(mean)), mean)


def _kns(window: int | None):
    def decide(k: Knowledge, memory: Memory) -> Decision:
        used = k.scaled if window is None else k.scaled[-window:]
        first = int(np.argmax(np.isfinite(used).sum(axis=1) >= min(10, used.shape[1])))
        ridge = ridge_by_cross_validation(used[first:])
        return Decision(ridge_weights(k, ridge, window), ridge=ridge)
    return decide


def equal(k: Knowledge, memory: Memory) -> Decision:
    return Decision(np.full(len(k.names), 1.0 / len(k.names)))


def past_mean(k: Knowledge, memory: Memory) -> Decision:
    return Decision(k.past_mean)


def _evidence(name: str, free: tuple[str, ...], fixed: Prices = Prices()):
    def decide(k: Knowledge, memory: Memory) -> Decision:
        p = learn(k.averages, free, memory.prices.get(name, fixed), fixed)
        memory.prices[name] = p
        f = k.averages.forecast(p)
        return Decision(f.weights, f.premium, p, variance=f.variance)
    return decide


def live_only(k: Knowledge, memory: Memory) -> Decision:
    data = Averages(k.scaled, np.zeros_like(k.pre), k.live, k.corr)
    p = learn(data, PAR, memory.prices.get("live only"))
    memory.prices["live only"] = p
    f = data.forecast(p)
    return Decision(f.weights, f.premium, p, variance=f.variance)


def momentum(k: Knowledge, memory: Memory) -> Decision:
    """Time-series factor momentum (Ehsani and Linnainmaa 2022), formed once a year like all the others."""
    return Decision(np.sign(np.nan_to_num(np.nanmean(k.scaled[-12:], axis=0))) / len(k.names))


def _learned(model):
    def decide(k: Knowledge, memory: Memory) -> Decision:
        premium = model(k)
        nu = memory.prices["par"].nu
        return Decision(np.linalg.solve(k.corr + nu * np.eye(len(premium)), premium), premium)
    return decide


STRATEGIES = {
    "equal": equal,
    "past mean": past_mean,
    "KNS": _kns(None),
    "KNS 20y": _kns(240),
    "KNS 10y": _kns(120),
    "momentum": momentum,
    "par": _evidence("par", PAR),
    "priced": _evidence("priced", PUBLICATION),
    "half": _evidence("half", PAR, Prices(b=0.5)),
    "live only": live_only,
    "drift": _evidence("drift", DRIFT),
    "both": _evidence("both", BOTH),
    "trees": _learned(trees),
    "Fourier ridge": _learned(fourier_ridge),
}
COST_AWARE = {"KNS, cost-aware": "KNS", "par, cost-aware": "par", "priced, cost-aware": "priced"}


def cost_aware(k: Knowledge, base: dict[str, Decision], universe: str, year_end: int, case: str = "main") -> dict[str, Decision]:
    """The same three investors, with the netted costs of the last two years inside the decision."""
    wanted = {name: base[b] for name, b in COST_AWARE.items() if b in base}
    if not wanted:
        return {}
    rows, half = trades(market(universe), k.names, k.vol, year_end * 100 + 12, case)
    out, eye = {}, np.eye(len(k.names))
    for name, d in wanted.items():
        ridge, premium = (d.ridge, k.past_mean) if d.prices is None else (d.prices.nu, d.premium)
        out[name] = Decision(solve(k.corr + ridge * eye, premium, rows, half).weights)
    return out


FORECASTERS = ("par", "priced", "half", "live only", "drift", "both", "trees", "Fourier ridge")
