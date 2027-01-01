"""The numbers and paths of the front page, computed from results/. Writes results/page.json. Draws nothing.

One unit runs through the page: percent a year at the same risk. A Sharpe ratio of 0.79 is an average gain of 7.9% a
year when the gains go up and down by 10% a year. The dollar paths multiply each portfolio by one constant, so that its
monthly results before costs vary by 10% a year from 2006 to 2025. A constant changes no Sharpe ratio.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from evidence.data import fama_french  # noqa: E402

RESULTS = ROOT / "results"
RISK = 0.10
FIRST, LAST, MONTHS = "2006-01", "2025-12", 240
USUAL, USUAL_AWARE, OURS = "KNS", "KNS, cost-aware", "priced, cost-aware"
ON_THE_PAGE = ("priced", "KNS", "Fourier ridge", "trees")  # methods with and without planning in the table of the front page


def dollars(before_costs: pd.Series, costs: pd.Series, share: float = 1.0, risk: float = RISK) -> pd.Series:
    """Growth of one dollar with gains reinvested, when `share` of the costs is charged, at `risk` a year before costs."""
    size = risk / (before_costs.std(ddof=1) * np.sqrt(12))
    return (1 + size * (before_costs - share * costs)).cumprod()


def monthly() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns before costs, and costs, of every portfolio in the test months."""
    gross, cost = (pd.read_csv(RESULTS / f"study_me20_{kind}.csv", index_col=0).loc[FIRST:LAST] for kind in ("flat", "cost_main"))
    if len(gross) != MONTHS or not gross.index.equals(cost.index):
        raise ValueError("the stored months do not match")
    return gross, cost


def paths() -> dict[str, pd.Series]:
    gross, cost = monthly()
    ends = {"usual": USUAL, "usual_aware": USUAL_AWARE, "ours": OURS, "equal": "equal"}
    return {"paper": dollars(gross[USUAL], cost[USUAL], 0.0)} | {key: dollars(gross[name], cost[name]) for key, name in ends.items()}


def slide(shares: np.ndarray) -> np.ndarray:
    """The standard method again and again, each row charging a larger share of the trading costs. Starts at one dollar."""
    gross, cost = monthly()
    return np.array([[1.0, *dollars(gross[USUAL], cost[USUAL], s)] for s in shares])


def market() -> dict:
    """The US stock market above the interest on cash. Kept in results/, because the raw file is not in the repository."""
    kept = RESULTS / "market.json"
    try:
        excess = fama_french()["Mkt-RF"]
    except FileNotFoundError:
        return json.loads(kept.read_text())
    excess = excess[excess.index.astype(str).str[:7].isin(monthly()[0].index)]
    if len(excess) != MONTHS:
        raise ValueError(f"expected {MONTHS} months of the market, found {len(excess)}")
    beta = pd.read_csv(RESULTS / "table_study_me20.csv", index_col=0).loc[OURS, "market_beta_at_10_percent_volatility"]
    out = {"sharpe": float(excess.mean() / excess.std(ddof=1) * np.sqrt(12)), "months": len(excess), "beta_of_ours": float(beta)}
    kept.write_text(json.dumps(out, indent=1), encoding="utf8", newline="\n")
    return out


def count_tests() -> int:
    said = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", str(ROOT / "tests")], cwd=ROOT, capture_output=True, text=True, check=True)
    return int(re.search(r"(\d+) tests? collected", said.stdout).group(1))


def evidence() -> dict:
    """Counts for the block 'The evidence', each from a stored file."""
    signals = pd.read_csv(RESULTS / "positions_me20.csv").groupby("year").size()
    table = pd.read_csv(RESULTS / "table_study_me20.csv", index_col=0)
    learned = json.loads((RESULTS / "learned_aware.json").read_text())
    worlds = pd.concat([pd.read_csv(RESULTS / "power_worth.csv")])
    quiet = worlds[worlds.world.isin(["none", "calendar", "drift"])]
    copies = {row["source"]: row for row in json.loads((RESULTS / "reproduction.json").read_text())}
    welch = copies["Chen and Welch (2026): median return through 2005, all stocks, basis points a month"]
    return {"signals_2006": int(signals[2006]), "signals_most": int(signals.max()), "portfolios": len(table) + len(learned), "months": MONTHS,
            "other_markets": len(json.loads((RESULTS / "second_market.json").read_text())) - 1,
            "reproduced": welch["ours"] / 100, "published": welch["published"] / 100,
            "copied_signals": copies["Chen and Welch (2026): predictors that pass their screen"]["ours"],
            "quiet_worlds": len(quiet), "false_alarms": int((quiet.lr_publication > 9).sum()), "tests": count_tests()}


def page_numbers() -> dict:
    table = pd.read_csv(RESULTS / "table_study_me20.csv", index_col=0)
    learned = json.loads((RESULTS / "learned_aware.json").read_text())
    claims = json.loads((RESULTS / "claims.json").read_text())
    cells = json.loads((RESULTS / "robustness.json").read_text())["me20"]["cells"]
    practical = json.loads((RESULTS / "practical.json").read_text())[OURS]
    known = market()
    percent = 100 * RISK

    def row(net: float, low: float, high: float) -> dict[str, float]:
        return {"net": percent * net, "low": percent * low, "high": percent * high}

    def lead(name: str) -> dict[str, float]:
        gap = claims["me20"][f"cost-aware priced over {name}, net Sharpe (main)"]
        return {k: percent * gap[k] for k in ("gap", "low", "high")}

    gains = {name: row(r.sharpe_net_main, r.net_low, r.net_high) for name, r in table.iterrows()}
    gains |= {name: row(r["sharpe_net_main"], r["net_low"], r["net_high"]) for name, r in learned.items()}
    ledger = claims["ledger"]
    added = [gains[f"{name}, cost-aware"]["net"] - gains[name]["net"] for name in ON_THE_PAGE]
    return {"dollars": {k: float(v.iloc[-1]) for k, v in paths().items()}, "gain": gains, "market": percent * known["sharpe"], "move_with_market": 10 * known["beta_of_ours"],
            "planning": {"tried": len(added), "gained": int(sum(a > 0 for a in added)), "least": min(added), "most": max(added)},
            "short_per_dollar": gains[OURS]["net"] / practical["net_return_percent_a_year_per_dollar_short"],
            "dear": {"ours": percent * float(table.loc[OURS, "sharpe_net_raw"])}, "middle": {"ours": percent * float(table.loc[OURS, "sharpe_net_middle"])},
            "lead_over_equal": lead("equal weights"), "lead_over_usual_aware": lead("cost-aware KNS"),
            "usual_test": percent * ledger["usual"], "realistic_test": percent * ledger["honest"],
            "parts": {k: percent * v for k, v in ledger["shapley"].items()}, "evidence": evidence(),
            "month": {k: {s: v[s] / 100 for s in ("bp", "low", "high")} for k, v in cells.items() if "bp" in v}}


def main() -> dict:
    n = page_numbers()
    (RESULTS / "page.json").write_text(json.dumps(n, indent=1), encoding="utf8", newline="\n")
    return n


if __name__ == "__main__":
    print(json.dumps(main()["evidence"], indent=1))
