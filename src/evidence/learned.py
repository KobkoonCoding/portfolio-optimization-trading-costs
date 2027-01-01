"""Flexible forecasters pooled over predictors: boosted trees and a ridge on random Fourier features.

One row is a predictor at the end of a month. The label is its mean scaled return over the next 12 months.
A label is used only if all its months lie in the past, and the validation years are cut off from the
training rows by the same 12 months, so overlapping labels cannot leak. Rows are taken every third month:
labels of neighboring months are almost the same number.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np

from .investor import Knowledge

WINDOWS = (1, 3, 6, 12, 36, 60, 120)
HORIZON = 12
VALIDATION_MONTHS = 60
FIRST_ROW = 240
STEP = 3
FOURIER = 2000
BANDWIDTHS = (0.25, 0.5, 1.0)
RIDGES = tuple(10.0 ** np.arange(0, 7))
TREES = ({"num_leaves": 4, "learning_rate": 0.05}, {"num_leaves": 8, "learning_rate": 0.05}, {"num_leaves": 16, "learning_rate": 0.05})


def _running(filled: np.ndarray, seen: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    zero = np.zeros((1, filled.shape[1]))
    return np.vstack([zero, filled.cumsum(axis=0)]), np.vstack([zero, seen.cumsum(axis=0)])


def features(k: Knowledge) -> tuple[np.ndarray, np.ndarray]:
    """(months x predictors x features, months x predictors labels). Row t uses months up to and including t."""
    seen = np.isfinite(k.scaled)
    filled = np.where(seen, k.scaled, 0.0)
    total, count = _running(filled, seen)
    square, _ = _running(filled**2, seen)
    months = len(filled)
    now = np.arange(1, months + 1)
    columns = []
    for w in WINDOWS:
        before = np.maximum(now - w, 0)
        columns.append((total[now] - total[before]) / np.maximum(count[now] - count[before], 1) * np.sqrt(w))
    past = total[now] / np.maximum(count[now], 1)
    columns.append(past)
    recent = np.maximum(now - 12, 0)
    columns.append(np.sqrt((square[now] - square[recent]) / np.maximum(count[now] - count[recent], 1)))
    live_sum = np.where(k.live, filled, 0.0).cumsum(axis=0)
    live_months = k.live.cumsum(axis=0)
    columns += [live_sum / np.maximum(live_months, 1), np.log1p(live_months), np.log1p(count[now]), (live_months > 0).astype(float)]
    breadth = np.maximum(seen.sum(axis=1, keepdims=True), 1)
    columns.append(np.repeat(columns[3].sum(axis=1, keepdims=True) / breadth, filled.shape[1], axis=1))
    label = np.full_like(filled, np.nan)
    full = count[HORIZON:] - count[:-HORIZON] == HORIZON
    label[: months - HORIZON] = np.where(full, (total[HORIZON:] - total[:-HORIZON]) / HORIZON, np.nan)[1:]
    x = np.stack(columns, axis=2)
    x[~seen] = np.nan
    return x, label


def _split(k: Knowledge):
    x, y = features(k)
    months = len(y)
    row = np.repeat(np.arange(months)[:, None], y.shape[1], axis=1)
    first = max(months - 720, FIRST_ROW)
    good = np.isfinite(y) & np.isfinite(x[:, :, 0]) & (row >= first) & ((months - 1 - row) % STEP == 0)
    last_label = months - HORIZON - 1
    valid = good & (row > last_label - VALIDATION_MONTHS)
    train = good & (row <= last_label - VALIDATION_MONTHS - HORIZON)
    now = np.nan_to_num(x[-1])
    return x, y, train, valid, good, now


def trees(k: Knowledge) -> np.ndarray:
    x, y, train, valid, good, now = _split(k)
    base = {"objective": "l2", "min_data_in_leaf": 200, "bagging_fraction": 0.7, "bagging_freq": 1, "feature_fraction": 0.7,
            "verbosity": -1, "seed": 0, "deterministic": True, "force_row_wise": True, "num_threads": 4}
    best = (np.inf, None, 0)
    for extra in TREES:
        fit = lgb.train(base | extra, lgb.Dataset(x[train], y[train]), 300, valid_sets=[lgb.Dataset(x[valid], y[valid])],
                        callbacks=[lgb.early_stopping(30, verbose=False)])
        score = fit.best_score["valid_0"]["l2"]
        if score < best[0]:
            best = (score, extra, max(fit.best_iteration, 1))
    return lgb.train(base | best[1], lgb.Dataset(x[good], y[good]), best[2]).predict(now)


def fourier_ridge(k: Knowledge) -> np.ndarray:
    """2,000 random cosines and sines of the standardized features, more than there are independent label years."""
    x, y, train, valid, good, now = _split(k)
    centre, spread = np.nanmean(x[train], axis=0), np.nanstd(x[train], axis=0) + 1e-9
    draw = np.random.default_rng(0).normal(size=(x.shape[2], FOURIER // 2))

    def lift(z: np.ndarray, width: float) -> np.ndarray:
        angle = np.clip((z - centre) / spread, -4, 4) @ draw * width
        return np.hstack([np.cos(angle), np.sin(angle)]).astype(np.float32) / np.sqrt(FOURIER / 2)

    def solve(rows: np.ndarray, width: float, ridges) -> list[np.ndarray]:
        z = lift(np.nan_to_num(x[rows]), width)
        gram, cross = (z.T @ z).astype(float), z.T.astype(float) @ y[rows]
        values, vectors = np.linalg.eigh(gram)
        return [vectors @ ((vectors.T @ cross) / (np.maximum(values, 0) + r)) for r in ridges]

    best = (np.inf, None, None)
    for width in BANDWIDTHS:
        z = lift(np.nan_to_num(x[valid]), width)
        for ridge, beta in zip(RIDGES, solve(train, width, RIDGES)):
            score = np.mean((y[valid] - z @ beta) ** 2)
            if score < best[0]:
                best = (score, width, ridge)
    return lift(now, best[1]) @ solve(good, best[1], [best[2]])[0]
