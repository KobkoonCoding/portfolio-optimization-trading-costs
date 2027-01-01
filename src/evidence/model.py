"""The price of evidence: one Gaussian model for the premia of all published predictors.

Units: returns over their own standard deviation, so a premium is a monthly Sharpe ratio.
C is the correlation of returns, K = C C / mean(diag(C C)) the prior of Kozak, Nagel and Santosh (2020).

    premium of i in month s = b^live c^new m_i + live u_i + new v_i + drift_i(s)
    live = 1 after publication, new = 1 from the calendar break on (only when a break is given)
    `extra` multiplies the first term where both hold: a publication effect that exists only after the break
    m ~ N(0, kappa^2 K),  u ~ N(0, tau^2 K),  v ~ N(0, tau_new^2 K),
    Cov(drift_i(s), drift_j(t)) = sigma^2 K_ij 2^(-|s-t|/half_life)
    noise of month s ~ N(0, C + nu I)             nu = error in C, which would otherwise look like decay

The data are averages of each predictor over windows: backtest or live, before or after the break, and the
last 12 months apart. Every covariance between averages is exact, shared calendar months included. The target is the mean
premium over the next 12 months. Weights are (C + nu I)^-1 E[target]: the investor's risk is the noise the
model itself believes in.

b = 1, tau = 0, sigma = 0 is "par": a backtest month is worth a live month (KNS on all data).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.linalg import cho_factor, cho_solve

RECENT = 12
HORIZON = 12


@dataclass(frozen=True)
class Prices:
    kappa: float = 0.24
    nu: float = 0.1
    b: float = 1.0
    tau: float = 0.0
    sigma: float = 0.0
    half_life: float = 12.0
    c: float = 1.0
    tau_new: float = 0.0
    extra: float = 1.0


GRID = {
    "kappa": (0.015, 0.03, 0.06, 0.12, 0.24, 0.48, 0.96, 1.92),
    "nu": (0.0, 0.03, 0.06, 0.1, 0.2, 0.4, 0.8, 1.6),
    "b": (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25, 1.5),
    "tau": (0.0, 0.02, 0.04, 0.08, 0.12, 0.2, 0.3),
    "sigma": (0.0, 0.03, 0.06, 0.1, 0.15, 0.25, 0.4),
    "half_life": (6.0, 12.0, 24.0, 48.0, 120.0, 240.0),
}
GRID["c"], GRID["tau_new"], GRID["extra"] = GRID["b"], GRID["tau"], GRID["b"]
PAR = ("kappa", "nu")
PUBLICATION = (*PAR, "b", "tau")
DRIFT = (*PAR, "sigma", "half_life")
BOTH = (*PUBLICATION, "sigma", "half_life")
CALENDAR = (*PAR, "c", "tau_new")
PUBLICATION_AND_CALENDAR = (*CALENDAR, "b", "tau")


def total(p: Prices) -> Prices:
    """Backtest months from before the break against live months from after it, whatever caused the change."""
    return replace(p, b=p.b * p.c * p.extra, extra=1.0, tau=float(np.hypot(p.tau, p.tau_new)), c=1.0, tau_new=0.0)


def worth(p: Prices, months: float = 480.0) -> float:
    """Live months that one backtest month is worth, for a predictor with K_ii = 1.

    Var(premium) before any data is S = b^2 kappa^2 + tau^2. A backtest of T months leaves
    V = tau^2 + b^2 kappa^2 r / (kappa^2 + r), with r = (1 + nu) / T. M live months leave the same V when
    M = (1 + nu) (1 / V - 1 / S). The worth is M / T. It is 1 at par and 1 / b^2 when decay is equal for all.
    """
    r = (1 + p.nu) / months
    prior = p.b**2 * p.kappa**2 + p.tau**2
    if p.b == 0 or p.kappa == 0:
        return 0.0
    left = p.tau**2 + p.b**2 * p.kappa**2 * r / (p.kappa**2 + r)
    return (1 + p.nu) * (1 / left - 1 / prior) / months


@dataclass(frozen=True)
class Forecast:
    prices: Prices
    log_likelihood: float
    premium: np.ndarray
    weights: np.ndarray
    variance: np.ndarray


class Averages:
    """The averages of every predictor and the covariances of their windows.

    `new_from` is the row of the calendar break. With `split_recent=False` the last 12 months are not kept apart,
    which loses nothing when there is no drift.
    """

    def __init__(self, scaled: np.ndarray, pre: np.ndarray, live: np.ndarray, corr: np.ndarray,
                 new_from: int | None = None, split_recent: bool = True):
        months, self.size = scaled.shape
        row = np.arange(months)[:, None]
        recent = (row >= months - RECENT) & split_recent
        new = row >= (months if new_from is None else new_from)
        filled = np.where(np.isfinite(scaled), scaled, 0.0)
        windows = [(kind & (recent == r) & (new == n), (status, n))
                   for r in (False, True) for n in (False, True) for kind, status in ((pre, False), (live, True))]
        owner, mask, value, labels = [], [], [], []
        for window, status in windows:
            count = window.sum(axis=0)
            ok = np.flatnonzero(count)
            share = window[:, ok] / count[ok]
            owner.append(ok)
            mask.append(share)
            value.append((filled[:, ok] * share).sum(axis=0))
            labels.append(np.tile(np.array(status, float), (len(ok), 1)))
        self.owner, self.value = np.concatenate(owner), np.concatenate(value)
        self.is_live, self.is_new = np.concatenate(labels).T
        self.now_new = float(new_from is not None)
        self.mask = np.concatenate(mask, axis=1)
        self.corr = corr
        square = corr @ corr
        self.scale = np.mean(np.diag(square))
        self.kernel = square / self.scale
        pick = np.ix_(self.owner, self.owner)
        self.kernel_pairs = self.kernel[pick]
        self.overlap = self.mask.T @ self.mask
        self.noise = corr[pick] * self.overlap
        self.same = (self.owner[:, None] == self.owner[None]) * self.overlap
        self._time: dict[float, tuple[np.ndarray, np.ndarray, float]] = {}

    def _drift(self, half_life: float) -> tuple[np.ndarray, np.ndarray, float]:
        if half_life not in self._time:
            months = len(self.mask)
            t = np.arange(months + HORIZON)
            decay = 0.5 ** (np.abs(t[:, None] - t[None]) / half_life)
            self._time[half_life] = (self.mask.T @ decay[:months, :months] @ self.mask,
                                     self.mask.T @ decay[:months, months:].mean(axis=1), float(decay[months:, months:].mean()))
        return self._time[half_life]

    def _solve(self, p: Prices):
        live, new = self.is_live, self.is_new
        keep = np.where(live == 1, p.b, 1.0) * np.where(new == 1, p.c, 1.0) * np.where(live * new == 1, p.extra, 1.0)
        now, later, own = self._drift(p.half_life) if p.sigma else (0.0, 0.0, 0.0)
        shape = (p.kappa**2 * np.outer(keep, keep) + p.tau**2 * np.outer(live, live)
                 + p.tau_new**2 * np.outer(new, new) + p.sigma**2 * now)
        total = self.kernel_pairs * shape + self.noise + p.nu * self.same
        chol = cho_factor(total + 1e-9 * np.eye(len(total)), lower=True, check_finite=False)
        alpha = cho_solve(chol, self.value, check_finite=False)
        ahead = p.b * (p.c * p.extra if self.now_new else 1.0)
        target = p.kappa**2 * ahead * keep + p.tau**2 * live + self.now_new * p.tau_new**2 * new + p.sigma**2 * later
        before = (p.kappa * ahead) ** 2 + p.tau**2 + self.now_new * p.tau_new**2 + p.sigma**2 * own
        return chol, alpha, target, before

    def log_likelihood(self, p: Prices) -> float:
        chol, alpha, _, _ = self._solve(p)
        return float(-0.5 * self.value @ alpha - np.log(np.diag(chol[0])).sum() - 0.5 * len(self.value) * np.log(2 * np.pi))

    def forecast(self, p: Prices) -> Forecast:
        chol, alpha, target, before = self._solve(p)
        pull = np.bincount(self.owner, alpha * target, self.size)
        premium = self.kernel @ pull
        shared = self.kernel[:, self.owner] * target
        variance = before * np.diag(self.kernel) - np.einsum("ij,ji->i", shared, cho_solve(chol, shared.T, check_finite=False))
        weights = np.linalg.solve(self.corr + p.nu * np.eye(self.size), premium)
        return Forecast(p, self.log_likelihood(p), premium, weights, variance)


def learn(data: Averages, free: tuple[str, ...], start: Prices | None = None, fixed: Prices = Prices()) -> Prices:
    """Maximum likelihood on the grid by coordinate steps, from `start` and from `fixed`, which also holds the
    values of the parameters that are not free."""
    known: dict[Prices, float] = {}

    def score(p: Prices) -> float:
        if p not in known:
            known[p] = data.log_likelihood(p)
        return known[p]

    def climb(best: Prices) -> Prices:
        while True:
            before = best
            for name in free:
                values = GRID[name]
                here = values.index(asdict(best)[name])
                near = [replace(best, **{name: values[j]}) for j in range(max(here - 2, 0), min(here + 3, len(values)))]
                top = max(near, key=score)
                if score(top) > score(best) + 1e-9:
                    best = top
            if best == before:
                return best

    hints = ({"sigma": 0.1, "half_life": 48.0}, {"b": 0.5, "tau": 0.04}, {"c": 0.5, "tau_new": 0.04})
    starts = [fixed] + ([start] if start else []) + [replace(fixed, **{k: v for k, v in h.items() if k in free}) for h in hints]
    return max((climb(s) for s in dict.fromkeys(starts)), key=score)
