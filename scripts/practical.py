"""What the costs in this study leave out: how much is held short, and which yearly fee on it would eat the profit.
Also: the cost-aware investors when they decide with the same dearer spreads that they are then charged.

Exploratory: belongs to no claim. Writes results/practical.json and results/positions_me20.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evidence.backtest import walk  # noqa: E402
from evidence.costs import leg_weights, market, monthly_costs  # noqa: E402
from evidence.data import load, signal_doc  # noqa: E402
from evidence.evaluate import sharpe  # noqa: E402

NAMES = ("equal", "KNS", "par", "priced")


def exposure(universe: str, weights: dict[int, pd.DataFrame]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Dollars held short and dollars traded in a month, after opposite positions in one stock have canceled."""
    m = market(universe)
    place, short, traded, index = {n: j for j, n in enumerate(m.names)}, [], [], []
    columns = next(iter(weights.values())).columns
    before = np.zeros((int(m.stock.max()) + 1, len(columns)))
    for t, yyyymm in enumerate(m.months):
        held = pd.Period(f"{yyyymm // 100}-{yyyymm % 100:02d}", "M") + 1
        if held.year not in weights:
            continue
        w = weights[held.year]
        inside = [n for n in w.index if n in place]
        a, b = m.starts[t], m.starts[t + 1]
        after = np.zeros_like(before)
        after[m.stock[a:b]] = leg_weights(np.asarray(m.legs[[place[n] for n in inside], a:b], np.float32)).T @ w.loc[inside].to_numpy()
        short.append(np.maximum(-after, 0).sum(axis=0))
        traded.append(np.abs(after - before).sum(axis=0))
        index.append(held)
        before = after
    index = pd.PeriodIndex(index, freq="M")
    return pd.DataFrame(short, index, columns), pd.DataFrame(traded, index, columns)


def main() -> None:
    np.seterr(all="ignore")
    run = walk(load("me20", test_years=True), 2006, 2025, NAMES, universe="me20")
    long = pd.concat(run.positions, names=["year", "signal"])
    long.to_csv(ROOT / "results" / "positions_me20.csv", float_format="%.6g")
    net = run.flat - monthly_costs("me20", run.positions, "main").loc[run.flat.index]
    short, traded = exposure("me20", run.positions)
    doc = signal_doc()["cat"]
    out = {}
    for name in run.flat.columns:
        w = long[name].abs()
        share = (w / w.groupby(level="year").transform("sum")).groupby(level="signal").sum() / len(run.positions)
        by = share.groupby(doc.reindex(share.index)).sum().sort_values(ascending=False)
        out[name] = {"net_sharpe": float(sharpe(net[name].to_numpy())), "short_per_unit_net_return": float(short[name].mean() / (12 * net[name].mean())),
                     "fee_that_kills_it_percent_a_year": float(100 * 12 * net[name].mean() / short[name].mean()),
                     "turnover_of_capital_a_year": float(12 * traded[name].mean() / (2 * short[name].mean())),
                     "net_return_percent_a_year_per_dollar_short": float(100 * 12 * net[name].mean() / short[name].mean()),
                     "sharpe_with_fee_1_percent": float(sharpe((net[name] - 0.01 / 12 * short[name]).to_numpy())),
                     "sharpe_with_fee_3_percent": float(sharpe((net[name] - 0.03 / 12 * short[name]).to_numpy())),
                     "largest_groups": {k: float(v) for k, v in by.head(6).items()}, "largest_predictors": {k: float(v) for k, v in share.sort_values(ascending=False).head(8).items()}}
    out["believes what it pays"] = {}
    for case in ("middle", "raw"):
        again = walk(load("me20", test_years=True), 2006, 2025, ("KNS", "par", "priced"), universe="me20", cost_case=case)
        paid = again.flat - monthly_costs("me20", again.positions, case).loc[again.flat.index]
        out["believes what it pays"][case] = {n: float(sharpe(paid[n].to_numpy())) for n in paid if "cost-aware" in n}
    (ROOT / "results" / "practical.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
