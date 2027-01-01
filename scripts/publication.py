"""Claim 1: what publication does to the premium, with the calendar cut in the model. Writes results/publication.json.

  python scripts/publication.py --draws 200    parametric bootstrap for the intervals (slow part)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evidence.data import CONSTRUCTIONS, Panel, evidence_masks, load  # noqa: E402
from evidence.investor import shrunk_correlation  # noqa: E402
from evidence.model import CALENDAR, PAR, PUBLICATION, PUBLICATION_AND_CALENDAR, Averages, learn, total, worth  # noqa: E402
from evidence.worlds import World, simulate  # noqa: E402

BREAK = pd.Period("2006-01", "M")
CUT_OFF = 9.0
START = "1950-01"


def usable(panel: Panel, pre: np.ndarray, live: np.ndarray) -> np.ndarray:
    return (pre.sum(axis=0) >= 60) & ((pre | live).sum(axis=0) >= 96)


def estimate(panel: Panel, pre: np.ndarray, live: np.ndarray) -> tuple[dict, object, np.ndarray]:
    keep = usable(panel, pre, live)
    pre, live = pre[:, keep], live[:, keep]
    raw = np.where(pre | live, panel.returns.to_numpy()[:, keep], np.nan)
    scaled = raw / np.nanstd(raw, axis=0, ddof=1)
    corr = shrunk_correlation(scaled)
    data = Averages(scaled, pre, live, corr, panel.returns.index.get_loc(BREAK), split_recent=False)
    p = learn(data, PUBLICATION_AND_CALENDAR)
    top = data.log_likelihood(p)
    lr = {n: 2 * (top - data.log_likelihood(learn(data, f))) for n, f in
          {"publication": CALENDAR, "calendar": PUBLICATION, "both": PAR, "unequal": (*PAR, "b", "c")}.items()}
    out = {"predictors": int(keep.sum()), "live_months": int(live.sum()), "backtest_months": int(pre.sum())}
    out |= {k: float(getattr(p, k)) for k in ("b", "tau", "c", "tau_new", "kappa", "nu")}
    out |= {f"lr_{k}": float(v) for k, v in lr.items()} | {"worth": worth(total(p)), "worth_publication": worth(p)}
    return out, p, keep


def masks(panel: Panel, gap: str = "backtest") -> tuple[np.ndarray, np.ndarray]:
    """`gap` = where the months between the end of the original sample and publication belong."""
    pre, live = evidence_masks(panel)
    between = pre & (panel.returns.index.year.to_numpy()[:, None] > panel.meta["end"].to_numpy()[None])
    if gap == "live":
        return pre & ~between, live | between
    if gap == "dropped":
        return pre & ~between, live
    return pre, live


def fake(panel: Panel, years: int) -> tuple[np.ndarray, np.ndarray]:
    """Pretend publication came `years` earlier and forget everything after the real one."""
    pre, _ = evidence_masks(panel)
    early = panel.returns.index.year.to_numpy()[:, None] <= panel.meta["published"].to_numpy()[None] - years
    return pre & early, pre & ~early


def one_draw(task) -> dict:
    name, fitted, seed = task
    panel, keep = task_panel(name)
    vol = panel.returns.std()
    corr = shrunk_correlation((panel.returns / vol).to_numpy())
    world = World("fitted", b=fitted["b"], tau=fitted["tau"], c=fitted["c"], tau_new=fitted["tau_new"], kappa=fitted["kappa"])
    made = simulate(panel, corr, vol.to_numpy(), world, seed)
    return estimate(made, *evidence_masks(made))[0] | {"seed": seed}


def task_panel(name: str) -> tuple[Panel, np.ndarray]:
    panel = load(name, test_years=True)
    panel = Panel(panel.returns.loc[START:], panel.meta)
    keep = usable(panel, *evidence_masks(panel))
    return Panel(panel.returns.iloc[:, np.flatnonzero(keep)], panel.meta.iloc[np.flatnonzero(keep)]), keep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--draws", type=int, default=0)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    args = parser.parse_args()
    path = ROOT / "results" / "publication.json"
    path.parent.mkdir(exist_ok=True)
    out = json.loads(path.read_text()) if path.exists() else {}
    np.seterr(all="ignore")
    for name in CONSTRUCTIONS:
        panel, _ = task_panel(name)
        rows = {"published": estimate(panel, *masks(panel))[0]}
        for gap in ("live", "dropped"):
            rows[f"gap {gap}"] = estimate(panel, *masks(panel, gap))[0]
        for years in (5, 10):
            rows[f"fake {years} years early"] = estimate(panel, *fake(panel, years))[0]
        out[name] = out.get(name, {}) | rows
        path.write_text(json.dumps(out, indent=1))
        print(name, json.dumps(rows["published"]), flush=True)
    if args.draws:
        fitted = out["me20"]["published"]
        with ProcessPoolExecutor(args.workers) as pool:
            draws = pd.DataFrame(pool.map(one_draw, [("me20", fitted, s) for s in range(args.draws)]))
        draws.to_csv(ROOT / "results" / "publication_draws.csv", index=False, float_format="%.6g")
        out["me20"]["interval"] = {k: [float(draws[k].quantile(q)) for q in (0.025, 0.5, 0.975)] for k in
                                   ("b", "c", "tau", "tau_new", "worth", "worth_publication", "lr_publication", "lr_calendar", "lr_unequal")}
        path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
