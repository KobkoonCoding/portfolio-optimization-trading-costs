"""Write examples/one_decision.npz: what an investor knew at the end of 2024 about twelve well-known signals.

  python scripts/example_case.py        needs the raw data (python reproduce.py download legs)

Premium, risk and trades are the ones of the study (primary construction, model `priced`), cut to twelve of its signals.
Stocks have no name and no date, and no price is stored. Source of signals and spreads: Open Source Asset Pricing, CC BY 4.0.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evidence.costaware import trades  # noqa: E402
from evidence.costs import market  # noqa: E402
from evidence.data import load  # noqa: E402
from evidence.investor import look  # noqa: E402

UNIVERSE, YEAR_END = "me20", 2024
SIGNALS = {
    "Mom12m": "winners of the last year", "High52": "near the high of the year", "MomSeasonShort": "rose this month last year",
    "AnnouncementReturn": "jumped on earnings news", "EarningsSurprise": "earnings above trend", "BM": "cheap against book value",
    "AssetGrowth": "slow growth of assets", "GP": "high gross profit", "Accruals": "earnings backed by cash", "ShareIss1Y": "few new shares",
    "AnalystRevision": "forecasts were raised", "IdioVol3F": "calm price",
}


def main() -> None:
    known = look(load(UNIVERSE, test_years=True), YEAR_END)
    missing = set(SIGNALS) - set(known.names)
    if missing:
        raise SystemExit(f"not tradable at the end of {YEAR_END}: {missing}")
    inside = [known.names.index(s) for s in SIGNALS]
    said = pd.read_csv(ROOT / "results" / f"study_{UNIVERSE}_forecasts.csv").query("model == 'priced' and year == @YEAR_END + 1").set_index("signal").premium
    nu = pd.read_csv(ROOT / "results" / f"study_{UNIVERSE}_prices.csv").query("model == 'priced' and year == @YEAR_END + 1").nu.item()
    corr = known.corr[np.ix_(inside, inside)]
    rows, half = trades(market(UNIVERSE), list(SIGNALS), known.vol[inside], YEAR_END * 100 + 12)
    used = np.any(rows != 0, axis=1)
    target = ROOT / "examples" / "one_decision.npz"
    np.savez_compressed(target, signals=list(SIGNALS.values()), premium=said[list(SIGNALS)].to_numpy(), correlation=corr, risk=corr + nu * np.eye(len(inside)),
                        trades=rows[used].astype(np.float32), half_spread=half[used].astype(np.float32))
    print(f"{target.name}: {used.sum()} trades, {len(SIGNALS)} signals, {target.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
