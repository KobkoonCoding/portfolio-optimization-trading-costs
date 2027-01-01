"""The portfolio of an investor who pays: exact netted trading costs inside the decision.

    minimize  f(w) = w'Rw / 2 - m'w + sum_k h_k |a_k'w|

R = C + nu I and the premium forecast m come from the evidence model. One row k is one stock in one of the last
24 months: a_k is the change of its weight in every predictor (per unit of volatility), h_k half its spread,
averaged over the months. Trades of different predictors in the same stock cancel inside a_k'w. f is convex.

The solver is majorize-minimize: |z| <= (z^2 / s + s) / 2 with s = sqrt(z_old^2 + e^2), so every step is one linear
system and the smoothed objective never rises. y_k = h_k z_k / s_k satisfies |y_k| <= h_k, so it is feasible for
the dual problem  max -(m - A'y)' R^-1 (m - A'y) / 2,  and f(w) minus the dual value bounds the error of w.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .costs import SPECIAL, TYPICAL, Market, has_legs, leg_weights

LOOK_BACK = 24
TOLERANCE = 1e-3
MAX_STEPS = 200


@dataclass(frozen=True)
class Solution:
    weights: np.ndarray
    objective: float
    gap: float
    steps: int


def trades(m: Market, names: list[str], vol: np.ndarray, last_month: int, case: str = "main") -> tuple[np.ndarray, np.ndarray]:
    """Rows a_k and half spreads h_k from the LOOK_BACK formation months that end at `last_month` (yyyymm)."""
    place = {n: j for j, n in enumerate(m.names)}
    inside = [i for i, n in enumerate(names) if n in place]
    legs = [place[names[i]] for i in inside]
    end = int(np.searchsorted(m.months, last_month, side="right"))
    size = int(m.stock.max()) + 1
    before, blocks, halves, filled = None, [], [], np.zeros(len(names))
    for t in range(max(end - LOOK_BACK - 1, 0), end):
        a, b = m.starts[t], m.starts[t + 1]
        block = np.asarray(m.legs[legs, a:b], dtype=np.float32)
        after = np.zeros((size, len(names)))
        after[np.ix_(m.stock[a:b], inside)] = leg_weights(block).T / vol[inside]
        filled[inside] += [has_legs(row) for row in block]
        spread = m.paid(t, case)
        half = np.full(size, np.median(spread) / 2)
        half[m.stock[a:b]] = spread / 2
        if before is not None:
            change = after - before
            moved = np.any(change != 0, axis=1)
            blocks.append(change[moved])
            halves.append(half[moved])
        before = after
    typical = np.mean([m.paid(t, case).mean() for t in range(max(end - LOOK_BACK, 0), end)])
    missing = 1 - filled / max(filled.max(), 1)
    fixed = missing * np.array([2 * SPECIAL.get(n, TYPICAL) for n in names]) * typical / vol
    special = fixed > 0
    rows = np.vstack([*blocks, np.eye(len(names))[special]])
    return rows, np.concatenate([np.concatenate(halves) / len(blocks), fixed[special]])


def solve(risk: np.ndarray, premium: np.ndarray, rows: np.ndarray, half: np.ndarray, start: np.ndarray | None = None) -> Solution:
    w = np.linalg.solve(risk, premium) if start is None else start
    factor = np.linalg.inv(risk)
    scale = 0.5 * premium @ factor @ premium
    softness = max(TOLERANCE * scale / (4 * half.sum()), 1e-15)
    z, best = rows @ w, None
    for step in range(1, MAX_STEPS + 1):
        s = np.sqrt(z**2 + softness**2)
        weighted = rows * (half / s)[:, None]
        w = np.linalg.solve(risk + rows.T @ weighted, premium)
        z = rows @ w
        objective = 0.5 * w @ risk @ w - premium @ w + half @ np.abs(z)
        rest = premium - rows.T @ (half * z / np.sqrt(z**2 + softness**2))
        gap = objective + 0.5 * rest @ factor @ rest
        if best is None or gap < best.gap:
            best = Solution(w, float(objective), float(gap), step)
        if gap <= TOLERANCE * scale:
            break
    return best
