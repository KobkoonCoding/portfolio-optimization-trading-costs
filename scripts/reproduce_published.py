"""Reproduce published numbers with this code Writes results/reproduction.json.

  python scripts/reproduce_published.py               all months
  python scripts/reproduce_published.py development   through 2005 only
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evidence.costs import one_by_one  # noqa: E402
from evidence.data import RAW  # noqa: E402


THIN = 20


def screened(last: str) -> pd.DataFrame:
    """Monthly returns under the rules of Chen and Welch: drop a predictor if more than 5% of its months in
    1986-2005 have fewer than 20 stocks in a leg; a thin month earns zero."""
    frame = pd.read_parquet(RAW / "vintages" / "2025.10" / "op_ports.parquet", columns=["signalname", "port", "date", "ret", "Nlong", "Nshort"])
    frame = frame[frame["port"].astype(str) == "LS"].dropna(subset=["ret"])
    frame["date"] = pd.to_datetime(frame["date"])
    frame = frame[frame["date"] <= last]
    thin = (frame["Nlong"] < THIN) | (frame["Nshort"] < THIN)
    early = frame["date"].between("1986-01-01", "2005-12-31")
    share = thin[early].groupby(frame["signalname"][early]).mean()
    keep = frame["signalname"].isin(share.index[share <= 0.05])
    return frame.assign(ret=frame["ret"].where(~thin, 0.0))[keep]


def main() -> None:
    early_only = sys.argv[1:] == ["development"]
    np.seterr(all="ignore")
    data = screened("2005-12-31" if early_only else "2024-12-31")
    early = data["date"] <= "2005-12-31"
    median = lambda d: float(100 * d.groupby("signalname")["ret"].mean().median())
    rows = [{"source": "Chen and Welch (2026): predictors that pass their screen", "published": 204, "ours": data["signalname"].nunique()},
            {"source": "Chen and Welch (2026): median return through 2005, all stocks, basis points a month", "published": 48, "ours": median(data[early])}]
    for span, spread, turnover, cost, when in (((198601, 200512), 206, 39, 74, "in sample; ours 1986-2005"), ((200601, 202012), 68, 41, 24, "after 2005")):
        t = one_by_one("all", "main", *span)
        name = f"Chen and Velikov (2023), Table 2, Panel A, {when}: "
        rows += [{"source": name + "average spread paid, basis points", "published": spread, "ours": float(1e4 * (t.cost / (2 * t.turnover)).mean())},
                 {"source": name + "turnover of both legs, percent a month", "published": turnover, "ours": float(200 * t.turnover.mean())},
                 {"source": name + "cost, basis points a month", "published": cost, "ours": float(1e4 * t.cost.mean())}]
    if not early_only:
        rows.append({"source": "Chen and Welch (2026): median return after 2005, all stocks, basis points a month", "published": 19, "ours": median(data[~early])})
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"reproduction{'_to_2005' if early_only else ''}.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{r['published']:>6} published {r['ours']:>8.1f} ours   {r['source']}")


if __name__ == "__main__":
    main()
