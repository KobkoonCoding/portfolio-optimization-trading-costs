"""Run every investor on the held-out years and store returns, costs, forecasts and prices in results/.

  python scripts/run_study.py dev        development years only
  python scripts/run_study.py study      walk-forward 1986-2025, all constructions
  python scripts/run_study.py learned    boosted trees and random Fourier features (slow, one construction at a time)
  python scripts/run_study.py bill       trading costs of the learned investors, from their stored positions
  python scripts/run_study.py ledger     the 16 protocols of claim 3
  python scripts/run_study.py replay     archived releases, portfolio years 2021-2025
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evidence.backtest import Run, walk  # noqa: E402
from evidence.costs import BIAS, monthly_costs  # noqa: E402
from evidence.data import CONSTRUCTIONS, LATEST, Panel, load  # noqa: E402
from evidence.evaluate import own_record  # noqa: E402
from evidence.investor import look  # noqa: E402
from evidence.strategies import RIDGES, STRATEGIES, Decision, ridge_weights  # noqa: E402

RESULTS = ROOT / "results"
FIRST, LAST = 1986, 2025
FIRST_TEST_YEAR = 2006
RECORDS = (60, 120, 240, None)
LEARNED = ("trees", "Fourier ridge")
PLAIN = tuple(n for n in STRATEGIES if n not in LEARNED)
UNIVERSE = {"op": "all", "vwforce": "me20", "me20": "me20"}
RELEASE_FOR_YEAR = {2021: "2021.03", 2022: "2022.03", 2023: "2023.08", 2024: "2024.10", 2025: "2025.10"}


def store(run: Run, tag: str) -> None:
    RESULTS.mkdir(exist_ok=True)
    for name in ("raw", "flat"):
        frame = getattr(run, name)
        frame.to_csv(RESULTS / f"{tag}_{name}.csv", float_format="%.8g")
    for name in ("forecasts", "prices"):
        frame = getattr(run, name)
        if len(frame):
            frame.to_csv(RESULTS / f"{tag}_{name}.csv", index=False, float_format="%.6g")


def store_raw_costs(run: Run, universe: str, tag: str) -> None:
    """Costs of the unscaled portfolios, and of par and priced rescaled by their own record, every trade charged."""
    names = [n for n in ("KNS", "par", "priced", "half", "live only") if n in run.raw]
    scale = {f"{n}, own record {w or 'all'}": (n, own_record(run.raw[n].to_numpy(), w)) for n in ("par", "priced") for w in RECORDS}
    years = run.raw.index.year.to_numpy()
    positions = {}
    for year, w in run.positions.items():
        first = int(np.argmax(years == year))
        raw = {n: w[n] * run.risk.loc[year, n] for n in names}
        positions[year] = pd.DataFrame(raw | {label: raw[n] * a[first] for label, (n, a) in scale.items()})
    returns = pd.DataFrame({n: run.raw[n] for n in names} | {label: run.raw[n] * a for label, (n, a) in scale.items()})
    returns.to_csv(RESULTS / f"{tag}_utility_gross.csv", float_format="%.8g")
    (returns - monthly_costs(universe, positions, "main")).to_csv(RESULTS / f"{tag}_utility_net.csv", float_format="%.8g")


def store_costs(positions: dict[int, pd.DataFrame], universe: str, tag: str) -> None:
    for case in BIAS:
        monthly_costs(universe, positions, case).to_csv(RESULTS / f"{tag}_cost_{case}.csv", float_format="%.8g")


def study(names, tag: str, last: int, test_years: bool, constructions=CONSTRUCTIONS) -> None:
    for c in constructions:
        run = walk(load(c, test_years=test_years), FIRST, last, names, universe=UNIVERSE[c])
        store(run, f"{tag}_{c}")
        store_costs(run.positions, UNIVERSE[c], f"{tag}_{c}")
        store_raw_costs(run, UNIVERSE[c], f"{tag}_{c}")
        print(tag, c, "done", flush=True)


def learned(construction: str) -> None:
    run = walk(load(construction, test_years=True), FIRST, LAST, ("par", *LEARNED))
    store(run, f"learned_{construction}")
    long = pd.concat({y: w for y, w in run.positions.items()}, names=["year", "signal"])
    long.to_csv(RESULTS / f"learned_{construction}_positions.csv", float_format="%.8g")
    print("learned", construction, "done", flush=True)


def bill(construction: str) -> None:
    long = pd.read_csv(RESULTS / f"learned_{construction}_positions.csv", index_col=["year", "signal"])
    store_costs({y: w.droplevel("year") for y, w in long.groupby(level="year")}, UNIVERSE[construction], f"learned_{construction}")
    print("bill", construction, "done", flush=True)


def ledger() -> None:
    """Predictors known (from the start or when published) x stocks (all or no small ones), every ridge kept.

    Tuning before or after the fact, and costs, are applied in scripts/claims.py from these files.
    """
    fixed = {f"ridge {g:.4g}": (lambda k, m, g=g: Decision(ridge_weights(k, g))) for g in RIDGES}
    for c in ("op", "me20"):
        for hindsight in (False, True):
            run = walk(load(c, test_years=True), FIRST_TEST_YEAR, LAST, ("KNS", "equal"), hindsight, extra=fixed)
            tag = f"ledger_{c}_{'all' if hindsight else 'published'}"
            store(run, tag)
            monthly_costs(UNIVERSE[c], run.positions, "main").to_csv(RESULTS / f"{tag}_cost_main.csv", float_format="%.8g")
            print(tag, "done", flush=True)


def replay(only: str = "", constructions=CONSTRUCTIONS) -> None:
    """Decide with the first release that contains the year before the portfolio year; earn the latest returns.

    Names and publication years come from the latest documentation. Three or four predictors that later releases
    renamed or dropped are left out of the archived side. The third run, `same`, decides with the latest release
    on exactly the predictors of the archived one, so its gap to `archived` comes from revised data alone.
    The fourth, `next`, decides like `archived` but is paid by the next release, whose definitions are closest.
    """
    for c in constructions:
        latest = load(c, test_years=True)
        archived = {y: load(c, v, test_years=True) for y, v in RELEASE_FOR_YEAR.items()}
        names = ("equal", "KNS", "par", "priced")
        common = {y: [s for s in p.returns.columns if s in latest.returns.columns] for y, p in archived.items()}
        see = lambda year_end: look(Panel(archived[year_end + 1].returns[common[year_end + 1]],
                                          archived[year_end + 1].meta.loc[common[year_end + 1]]), year_end)
        same = lambda year_end: look(Panel(latest.returns[common[year_end + 1]], latest.meta.loc[common[year_end + 1]]), year_end)
        years = sorted(RELEASE_FOR_YEAR)
        after = {y: archived[y + 1] if y + 1 in archived else latest for y in years}
        paid = Panel(pd.concat([after[y].returns.loc[f"{y}-01":f"{y}-12"] for y in years]), latest.meta)
        for tag, panel, knowledge in (("archived", latest, see), (LATEST, latest, None), ("same", latest, same), ("next", paid, see)):
            if only in ("", tag):
                store(walk(panel, 2021, 2025, names, knowledge=knowledge), f"replay_{c}_{tag}")
        print("replay", c, "done", flush=True)


def main() -> None:
    what = sys.argv[1]
    np.seterr(all="ignore")
    if what == "dev":
        study(PLAIN, "dev", 2005, test_years=False)
    elif what == "study":
        study(PLAIN, "study", LAST, test_years=True)
    elif what in ("learned", "bill"):
        for construction in sys.argv[2:] or ("me20", "op"):
            {"learned": learned, "bill": bill}[what](construction)
    elif what == "ledger":
        ledger()
    elif what == "replay":
        replay(*sys.argv[2:3], *([sys.argv[3:]] if sys.argv[3:] else []))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
