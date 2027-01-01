"""Every investor again with another cost case, used in the decision and charged in the bill. Writes results/<case>_<construction>.json.

  python scripts/flat_costs.py run flat10 me20   10 basis points for every dollar traded
  python scripts/flat_costs.py run edge me20     the EDGE spreads, once scripts/build_costs.py edge has read their file
  python scripts/flat_costs.py check             average spread paid in each case, against published averages
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evidence.backtest import walk  # noqa: E402
from evidence.costs import monthly_costs, one_by_one  # noqa: E402
from evidence.data import load  # noqa: E402
from evidence.evaluate import compare, deflated_sharpe, resample, sharpe  # noqa: E402

RESULTS = ROOT / "results"
UNIVERSE = {"op": "all", "vwforce": "me20", "me20": "me20"}
DRAWS = 9999
PUBLISHED = {"1986 to 2005": 206, "after 2005": 68}


def check() -> None:
    out = {}
    for universe in ("all", "me20"):
        for label, span in (("1986 to 2005", (198601, 200512)), ("after 2005", (200601, 202012))):
            for case in ("raw", "main", "edge"):
                t = one_by_one(universe, case, *span)
                out[f"{universe}, {label}, {case}"] = {"spread_paid_bp": float(1e4 * (t.cost / (2 * t.turnover)).mean()), "cost_bp": float(1e4 * t.cost.mean())}
    out["published, all stocks"] = PUBLISHED
    (RESULTS / "spreads_paid.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def run(case: str, construction: str) -> None:
    np.seterr(all="ignore")
    made = walk(load(construction, test_years=True), 2006, 2025, ("equal", "KNS", "par", "priced"), universe=UNIVERSE[construction], cost_case=case)
    net = made.flat - monthly_costs(UNIVERSE[construction], made.positions, case).loc[made.flat.index]
    net.to_csv(RESULTS / f"{case}_{construction}_net.csv", float_format="%.8g")
    get = lambda n: net[n].to_numpy()
    trials = np.array([sharpe(get(n)) for n in net]) / np.sqrt(12)
    out = {"net": {}, "gaps": {}}
    for n in net:
        low, high = np.quantile(sharpe(get(n)[resample(len(net), DRAWS, 0)]), [0.025, 0.975])
        blocks = {f"{y}_{y + 4}": float(sharpe(net.loc[f"{y}":f"{y + 4}", n].to_numpy())) for y in range(2006, 2025, 5)}
        out["net"][n] = {"gross": float(sharpe(made.flat[n].to_numpy())), "sharpe": float(sharpe(get(n))), "low": float(low), "high": float(high),
                         "deflated": deflated_sharpe(get(n), trials), **blocks}
    for label, a, b in (("cost-aware par over cost-blind par", "par, cost-aware", "par"), ("cost-aware priced over cost-aware par", "priced, cost-aware", "par, cost-aware"),
                        ("cost-aware priced over cost-aware KNS", "priced, cost-aware", "KNS, cost-aware"), ("cost-aware priced over equal weights", "priced, cost-aware", "equal"),
                        ("cost-aware par over equal weights", "par, cost-aware", "equal")):
        out["gaps"][label] = compare(get(a), get(b), sharpe, DRAWS)
    (RESULTS / f"{case}_{construction}.json").write_text(json.dumps(out, indent=1))
    print(construction, json.dumps(out, indent=1), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["check"]:
        check()
    else:
        for name in sys.argv[3:] or ("me20", "vwforce", "op"):
            run(sys.argv[2], name)
