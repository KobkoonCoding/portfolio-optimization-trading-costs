"""Give the learned models the same cost-aware form as KNS, par and priced. Exploratory: belongs to no claim.

Uses the forecasts stored by `run_study.py learned` and the same solver, spreads and 24 months of trades.
Writes results/learned_aware.json and results/learned_aware_me20_net.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evidence.costaware import solve, trades  # noqa: E402
from evidence.costs import BIAS, market, monthly_costs  # noqa: E402
from evidence.data import load  # noqa: E402
from evidence.evaluate import compare, resample, sharpe  # noqa: E402
from evidence.investor import look  # noqa: E402

MODELS = ("trees", "Fourier ridge")


def interval(x: np.ndarray) -> dict[str, float]:
    low, high = np.quantile(sharpe(x[resample(len(x), 9999, 0)]), [0.025, 0.975])
    return {"net_low": float(low), "net_high": float(high)}


def main() -> None:
    np.seterr(all="ignore")
    panel = load("me20", test_years=True)
    said = pd.read_csv(ROOT / "results" / "learned_me20_forecasts.csv").set_index(["year", "model", "signal"]).premium
    nu = pd.read_csv(ROOT / "results" / "learned_me20_prices.csv").set_index("year").nu
    flat, positions = [], {}
    for year in range(2006, 2026):
        k = look(panel, year - 1)
        rows, half = trades(market("me20"), k.names, k.vol, (year - 1) * 100 + 12)
        later = panel.returns.loc[f"{year}-01":f"{year}-12", k.names].to_numpy() / k.vol
        held, dollars = {}, {}
        for model in MODELS:
            w = solve(k.corr + nu[year] * np.eye(len(k.names)), said[year, model].reindex(k.names).to_numpy(), rows, half).weights
            w = w / np.sqrt(w @ k.corr @ w)
            held[f"{model}, cost-aware"], dollars[f"{model}, cost-aware"] = np.nansum(later * w, axis=1), w / k.vol
        flat.append(pd.DataFrame(held, panel.returns.loc[f"{year}-01":f"{year}-12"].index))
        positions[year] = pd.DataFrame(dollars, index=k.names)
    flat = pd.concat(flat)
    net = {case: flat - monthly_costs("me20", positions, case).loc[flat.index] for case in BIAS}
    ours = pd.read_csv(ROOT / "results" / "study_me20_flat.csv", index_col="month") - pd.read_csv(ROOT / "results" / "study_me20_cost_main.csv", index_col="month")
    ours = ours.loc["2006-01":]
    out = {n: {"sharpe_gross": float(sharpe(flat[n].to_numpy())), **{f"sharpe_net_{c}": float(sharpe(f[n].to_numpy())) for c, f in net.items()},
               **interval(net["main"][n].to_numpy()), "priced over it": compare(ours["priced, cost-aware"].to_numpy(), net["main"][n].to_numpy()),
               "par over it": compare(ours["par, cost-aware"].to_numpy(), net["main"][n].to_numpy())} for n in flat}
    net["main"].to_csv(ROOT / "results" / "learned_aware_me20_net.csv", float_format="%.8g")
    (ROOT / "results" / "learned_aware.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
