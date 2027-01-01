"""Exploratory checks of claim 1. Writes results/robustness.json.

1. cells     average returns of published and unpublished predictors before and after 2006, no model at all
2. free      a publication effect that may differ before and after 2006
3. profile   the break year chosen by the data instead of 2006
4. panel     monthly returns on predictor and month effects, with separate steps at the end of the authors' sample
             and at publication, because one calendar step hides the first
5. interval  likelihood interval for b, with the months between sample end and publication counted in each way
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from publication import BREAK, CALENDAR, CONSTRUCTIONS, PUBLICATION_AND_CALENDAR, ROOT, masks, task_panel  # noqa: E402

from evidence.investor import shrunk_correlation  # noqa: E402
from evidence.model import Averages, Prices, learn  # noqa: E402

FREE = ("kappa", "nu", "b", "c", "extra", "tau", "tau_new")
CLOSED = {"publication explains nothing": {"b": 1.0, "extra": 1.0}, "calendar explains nothing": {"c": 1.0},
          "publication works only after 2006, calendar nothing": {"b": 1.0, "c": 1.0}}
YEARS = range(1994, 2014)
DRAWS = 2000


def cells(panel) -> dict:
    """Mean monthly return in basis points, average over predictors. Errors: whole years drawn with replacement."""
    pre, live = masks(panel)
    returns, year = panel.returns.to_numpy(), panel.returns.index.year.to_numpy()
    late = panel.meta["published"].to_numpy() >= 2008
    early = panel.meta["published"].to_numpy() <= 2005
    long = panel.meta["end"].to_numpy() >= 2008
    inside = pre & (year[:, None] <= panel.meta["end"].to_numpy()[None])
    windows = {"published by 2005: before publication": (early, pre & (year < 2006)[:, None]),
               "published by 2005: after publication, to 2005": (early, live & (year < 2006)[:, None]),
               "published by 2005: 2006 on": (early, live & (year >= 2006)[:, None]),
               "published 2008 or later: to 2005": (late, pre & (year < 2006)[:, None]),
               "published 2008 or later: 2006 to publication": (late, pre & (year >= 2006)[:, None]),
               "published 2008 or later: after publication": (late, live),
               "sample ends 2008 or later: to 2005": (long, inside & (year < 2006)[:, None]),
               "sample ends 2008 or later: 2006 on, inside the authors' own sample": (long, inside & (year >= 2006)[:, None])}

    def table(rows: np.ndarray) -> np.ndarray:
        out = []
        for who, when in windows.values():
            use = np.where(when[rows][:, who], returns[rows][:, who], np.nan)
            enough = np.isfinite(use).sum(axis=0) >= 12
            out.append(1e4 * np.nanmean(np.nanmean(use[:, enough], axis=0)))
        return np.array(out)

    value = table(np.arange(len(year)))
    years, rng = np.unique(year), np.random.default_rng(0)
    where = {y: np.flatnonzero(year == y) for y in years}
    boot = np.array([table(np.concatenate([where[y] for y in rng.choice(years, len(years))])) for _ in range(DRAWS)])
    out = {name: {"bp": float(v), "low": float(lo), "high": float(hi)} for name, v, lo, hi in
           zip(windows, value, *np.nanquantile(boot, [0.025, 0.975], axis=0))}
    for label, top, bottom in (("published by 2005: share left after publication, to 2005", 1, 0), ("published by 2005: share left from 2006", 2, 0),
                               ("published 2008 or later: share left from 2006, still unpublished", 4, 3), ("published 2008 or later: share left after publication", 5, 3),
                               ("sample ends 2008 or later: share left from 2006, inside the sample", 7, 6)):
        ratio = boot[:, top] / boot[:, bottom]
        out[label] = {"predictors": int(list(windows.values())[top][0].sum()), "share": float(value[top] / value[bottom]), "low": float(np.nanquantile(ratio, 0.025)), "high": float(np.nanquantile(ratio, 0.975))}
    return out


def two_way(y: np.ndarray, x: np.ndarray, who: np.ndarray, when: np.ndarray | None) -> np.ndarray:
    """Coefficients of y on x after taking out predictor means and, if given, month means (alternating projections)."""
    z = np.column_stack([y, x]).astype(float)
    for _ in range(500):
        before = z.copy()
        for group in (who, when) if when is not None else (who,):
            count = np.bincount(group)
            z -= np.column_stack([np.bincount(group, c) / np.maximum(count, 1) for c in z.T])[group]
        if np.abs(z - before).max() < 1e-9:
            break
    return z


def panel_steps(panel, first: int, last: int, months: bool, dummy: bool = False) -> dict:
    """Steps in basis points a month after the sample end (until publication) and after publication, against the
    in-sample months. Errors are clustered by calendar year."""
    pre, live = masks(panel)
    year = panel.returns.index.year.to_numpy()
    gap = pre & (year[:, None] > panel.meta["end"].to_numpy()[None])
    row, who = np.nonzero((pre | live) & ((year >= first) & (year <= last))[:, None])
    steps = [gap[row, who], live[row, who]] + ([year[row] >= 2006] if dummy else [])
    z = two_way(1e4 * panel.returns.to_numpy()[row, who], np.column_stack(steps), who, row if months else None)
    y, x = z[:, 0], z[:, 1:]
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ y
    score = x * (y - x @ beta)[:, None]
    _, cluster = np.unique(year[row], return_inverse=True)
    total = np.column_stack([np.bincount(cluster, c) for c in score.T])
    n = len(total)
    se = np.sqrt(np.diag(bread @ (total.T @ total) @ bread) * n / (n - 1))
    names = ["after sample end", "after publication"] + (["from 2006"] if dummy else [])
    inside = pre & ~gap
    return {name: {"bp": float(b), "se": float(s)} for name, b, s in zip(names, beta, se)} | {
        "in-sample mean": float(1e4 * np.nanmean(np.where(inside, panel.returns.to_numpy(), np.nan))), "predictor_months": len(y)}


def b_interval(panel, gap: str) -> dict:
    """Values of b whose log-likelihood is within 1.92 of the best, equal decay, everything else learned again."""
    pre, live = masks(panel, gap)
    raw = np.where(pre | live, panel.returns.to_numpy(), np.nan)
    scaled = raw / np.nanstd(raw, axis=0, ddof=1)
    data = Averages(scaled, pre, live, shrunk_correlation(scaled), panel.returns.index.get_loc(BREAK), split_recent=False)
    grid = np.round(np.arange(0.5, 1.51, 0.05), 2)
    value = np.array([data.log_likelihood(learn(data, ("kappa", "nu", "c"), None, Prices(b=float(b)))) for b in grid])
    inside = grid[value >= value.max() - 1.92]
    return {"b": float(grid[value.argmax()]), "low": float(inside.min()), "high": float(inside.max()), "lr_at_one": float(2 * (value.max() - value[grid == 1.0][0]))}


def build(panel, first_new: pd.Period) -> Averages:
    pre, live = masks(panel)
    scaled = (panel.returns / panel.returns.std()).to_numpy()
    return Averages(scaled, pre, live, shrunk_correlation(scaled), panel.returns.index.get_loc(first_new), split_recent=False)


def main() -> None:
    np.seterr(all="ignore")
    out = {}
    for name in CONSTRUCTIONS:
        panel, _ = task_panel(name, False)
        data = build(panel, BREAK)
        best = learn(data, FREE)
        top = data.log_likelihood(best)
        closed = {}
        for label, fixed in CLOSED.items():
            free = tuple(f for f in FREE if f not in fixed and not (label.startswith("publication explains") and f == "tau")
                         and not (label.startswith("calendar explains nothing") and f == "tau_new"))
            closed[label] = 2 * (top - data.log_likelihood(learn(data, free, None, Prices(**fixed))))
        profile = {}
        for year in YEARS:
            d = build(panel, pd.Period(f"{year}-01", "M"))
            full, without = learn(d, PUBLICATION_AND_CALENDAR), learn(d, CALENDAR)
            profile[year] = {"log_likelihood": d.log_likelihood(full), "b": full.b, "c": full.c, "lr_publication": 2 * (d.log_likelihood(full) - d.log_likelihood(without))}
            # windows change with the break year, so likelihoods are compared with the model without any change, on the same windows
            profile[year]["gain_over_par"] = 2 * (d.log_likelihood(without) - d.log_likelihood(learn(d, ("kappa", "nu"))))
        out[name] = {"cells": cells(panel), "free": vars(best), "cost_of_closing": closed, "profile": profile,
                     "panel": {"predictor effects": panel_steps(panel, 1950, 2025, False), "predictor effects and a 2006 step": panel_steps(panel, 1950, 2025, False, True),
                               "predictor and month effects": panel_steps(panel, 1950, 2025, True), "predictor and month effects, to 2005": panel_steps(panel, 1950, 2005, True),
                               "predictor and month effects, from 2006": panel_steps(panel, 2006, 2025, True)},
                     "interval": {gap: b_interval(panel, gap) for gap in ("backtest", "live", "dropped")}}
        (ROOT / "results" / "robustness.json").write_text(json.dumps(out, indent=1, default=float))
        print(name, "done", flush=True)


if __name__ == "__main__":
    main()
