"""Did unpublished predictors fall after 2006 because they move with published ones? Exploratory.

For every predictor published in 2008 or later: how much of its variance to 2005 is explained by the first principal
components of the predictors published by 2005, against the change of its mean return (in standard deviations) from the
years to 2005 to the months from 2006 until its publication. Writes results/spillover.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from publication import CONSTRUCTIONS, ROOT, masks, task_panel  # noqa: E402

COMPONENTS = 5
DRAWS = 2000


def slope(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.polyfit(x, y, 1)[0])


def one(name: str) -> dict:
    panel, _ = task_panel(name, False)
    pre, _ = masks(panel)
    year, published = panel.returns.index.year.to_numpy(), panel.meta["published"].to_numpy()
    scaled = (panel.returns / panel.returns.std()).to_numpy()
    window = (year >= 1986) & (year <= 2005)
    early = scaled[:, published <= 2005]
    early = early[:, np.isfinite(early[window]).all(axis=0)]
    base = early[window] - early[window].mean(axis=0)
    score = np.linalg.svd(base, full_matrices=False)[0][:, :COMPONENTS]
    shared, change, both = [], [], np.isfinite(scaled) & pre
    for i in np.flatnonzero(published >= 2008):
        before, after = both[:, i] & (year < 2006), both[:, i] & (year >= 2006)
        y = scaled[window, i]
        ok = np.isfinite(y)
        if after.sum() < 24 or ok.sum() < 120:
            continue
        x = np.column_stack([np.ones(ok.sum()), score[ok]])
        rest = y[ok] - x @ np.linalg.lstsq(x, y[ok], rcond=None)[0]
        shared.append(1 - rest.var() / y[ok].var())
        change.append(scaled[after, i].mean() - scaled[before, i].mean())
    shared, change = np.array(shared), np.array(change)
    rng = np.random.default_rng(0)
    boot = [slope(shared[r], change[r]) for r in (rng.integers(len(shared), size=len(shared)) for _ in range(DRAWS))]
    half = shared <= np.median(shared)
    return {"predictors": len(shared), "median_shared_variance": float(np.median(shared)), "slope": slope(shared, change),
            "low": float(np.quantile(boot, 0.025)), "high": float(np.quantile(boot, 0.975)), "correlation": float(np.corrcoef(shared, change)[0, 1]),
            "change_least_related_half": float(change[half].mean()), "change_most_related_half": float(change[~half].mean()),
            "se_least_related_half": float(change[half].std(ddof=1) / np.sqrt(half.sum())), "se_most_related_half": float(change[~half].std(ddof=1) / np.sqrt((~half).sum()))}


if __name__ == "__main__":
    out = {c: one(c) for c in CONSTRUCTIONS}
    (ROOT / "results" / "spillover.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
