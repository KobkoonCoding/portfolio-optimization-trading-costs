"""Exploratory: data revisions, turnover of weights, and the switch to decimal prices. Writes results/followups.json.

revisions  Does a revision of the past come with a revision of the future in the same direction? For every predictor and
           every archived release: x = change of its mean past return between that release and the newest one, z = change of
           its return in the following year between the next release and the newest one. The months of x and z never overlap.
           If z rises with x, portfolios chosen on the newest file are paid by corrections that nobody had at the time.
           Also: how the par investor's weights react to x.
turnover   How far do weights move when only the file changes, against how far they move when a year passes? Same
           predictors, same investor, same decision date. Distance = half the sum of |change| over the sum of |weight|.
decimals   Predictor effects with two steps in the calendar, April 2001 (decimal prices) and January 2006.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from publication import CONSTRUCTIONS, ROOT, masks, task_panel  # noqa: E402
from robustness import two_way  # noqa: E402
from run_study import RELEASE_FOR_YEAR  # noqa: E402

from evidence.data import Panel, load  # noqa: E402
from evidence.investor import look  # noqa: E402
from evidence.strategies import STRATEGIES, Memory  # noqa: E402

DRAWS = 4999


def revisions(name: str) -> dict:
    newest = load(name, test_years=True)
    archived = {y: load(name, v, test_years=True) for y, v in RELEASE_FOR_YEAR.items()}
    parts = []
    for year in sorted(archived):
        if year + 1 not in archived:
            continue
        old, after = archived[year].returns, archived[year + 1].returns
        names = [n for n in old.columns if n in after.columns and n in newest.returns.columns and (newest.meta.loc[n, "published"] < year)]
        now = newest.returns[names]
        vol = now.loc[:f"{year - 1}-12"].std()
        past = ((now - old[names]) / vol).loc["1964-01":f"{year - 1}-12"].mean()
        future = ((now - after[names]) / vol).loc[f"{year}-01":f"{year}-12"].mean()
        weight = {}
        for tag, returns in (("old", old[names]), ("new", now)):
            k = look(Panel(returns, newest.meta.loc[names]), year - 1)
            w = STRATEGIES["par"](k, Memory()).weights
            weight[tag] = pd.Series(w / np.sqrt(w @ k.corr @ w), k.names)
        parts.append(pd.DataFrame({"year": year, "past": past, "future": future, "weight_change": weight["new"] - weight["old"], "weight": weight["old"]}))
    d = pd.concat(parts).rename_axis("signal").reset_index().dropna().reset_index(drop=True)
    rank = d.groupby("year")[["past", "future", "weight_change"]].rank()
    rng, signals = np.random.default_rng(0), d["signal"].unique()
    where = {s: np.flatnonzero(d["signal"] == s) for s in signals}

    def numbers(rows: np.ndarray) -> list[float]:
        q, r = d.iloc[rows], rank.iloc[rows]
        return [np.polyfit(q["past"], q["future"], 1)[0], np.corrcoef(r["past"], r["future"])[0, 1], np.corrcoef(r["past"], r["weight_change"])[0, 1],
                12 * 100 * (q["weight_change"] * q["future"]).sum() / q["year"].nunique()]

    value = numbers(np.arange(len(d)))
    boot = np.array([numbers(np.concatenate([where[s] for s in rng.choice(signals, len(signals))])) for _ in range(999)])
    keys = ("slope", "rank_correlation_past_future", "rank_correlation_past_weight", "gain_from_new_weights_on_revisions")
    moved = d["past"].abs() > 0.005
    return {"observations": len(d), "predictors": len(signals), "share_revised": float(moved.mean()),
            **{k: {"value": float(v), "low": float(lo), "high": float(hi)} for k, v, lo, hi in zip(keys, value, *np.quantile(boot, [0.025, 0.975], axis=0))}}


LOW_R2 = 0.95


def turnover(name: str) -> dict:
    """Mean over the decisions for 2021 to 2025, same investor, predictors and decision date.

    one_release  the release of that time against the next one: one year of corrections
    all_releases the release of that time against the newest one: up to five years of corrections
    year         the newest release, this decision against the one a year before: one year of news
    """
    newest = load(name, test_years=True)
    years = sorted(RELEASE_FOR_YEAR)
    archived = {y: load(name, RELEASE_FOR_YEAR[y], test_years=True).returns for y in years}
    rules = ("equal", "KNS", "par", "priced")
    moved = {rule: {"one_release": [], "all_releases": [], "year": []} for rule in rules}
    drivers = []

    def weights(returns: pd.DataFrame, year_end: int, only=rules) -> dict[str, pd.Series]:
        k, memory = look(Panel(returns, newest.meta.loc[returns.columns]), year_end), Memory()
        out = {}
        for rule in only:
            w = STRATEGIES[rule](k, memory).weights
            out[rule] = pd.Series(w / np.sqrt(w @ k.corr @ w), k.names)
        return out

    def distance(a: pd.Series, b: pd.Series) -> float:
        both = a.index.intersection(b.index)
        return float((a[both] - b[both]).abs().sum() / (a[both].abs().sum() + b[both].abs().sum()))

    for year in years:
        old, after = archived[year], archived.get(year + 1, newest.returns)
        names = [n for n in old.columns if n in newest.returns.columns and n in after.columns]
        now, then = weights(newest.returns[names], year - 1), weights(old[names], year - 1)
        following = weights(after[names], year - 1) if year + 1 in archived else now
        before = weights(newest.returns[names], year - 2)
        for rule in rules:
            moved[rule]["one_release"].append(distance(following[rule], then[rule]))
            moved[rule]["all_releases"].append(distance(now[rule], then[rule]))
            moved[rule]["year"].append(distance(now[rule], before[rule]))
        change = (following["par"] - then["par"]).abs().dropna()
        history = slice(None, f"{year - 1}-12")
        r2 = pd.Series({n: old[n].loc[history].corr(after[n].loc[history]) ** 2 for n in change.index})
        revised = r2 < LOW_R2
        bad = list(r2.index[revised])
        only_bad, only_rest = old[names].copy(), after[names].copy()
        only_bad[bad], only_rest[bad] = after[bad], old[bad].reindex(only_rest.index)
        swapped = {label: distance(weights(frame, year - 1, ("par",))["par"], then["par"]) for label, frame in (("only_badly_revised", only_bad), ("only_the_rest", only_rest))}
        drivers.append({"year": year, "revised_predictors": int(revised.sum()), "share_of_predictors": float(revised.mean()),
                        "share_of_movement": float(change[revised].sum() / change.sum()), **swapped, "largest": change.sort_values(ascending=False).head(5).index.tolist()})
    out = {rule: {k: float(np.mean(v)) for k, v in m.items()} | {f"each_{k}": v for k, v in m.items()} for rule, m in moved.items()}
    out["drivers"] = {"by_year": drivers, "share_of_predictors": float(np.mean([d["share_of_predictors"] for d in drivers])),
                      **{k: float(np.mean([d[k] for d in drivers])) for k in ("share_of_movement", "only_badly_revised", "only_the_rest")}}
    return out


def decimals(name: str) -> dict:
    panel, _ = task_panel(name, False)
    pre, live = masks(panel)
    months = panel.returns.index
    row, who = np.nonzero(pre | live)
    steps = np.column_stack([(months >= pd.Period("2001-04", "M"))[row], (months >= pd.Period("2006-01", "M"))[row]])
    z = two_way(1e4 * panel.returns.to_numpy()[row, who], steps, who, None)
    y, x = z[:, 0], z[:, 1:]
    bread = np.linalg.inv(x.T @ x)
    beta = bread @ x.T @ y
    score = x * (y - x @ beta)[:, None]
    _, cluster = np.unique(months.year.to_numpy()[row], return_inverse=True)
    total = np.column_stack([np.bincount(cluster, c) for c in score.T])
    se = np.sqrt(np.diag(bread @ (total.T @ total) @ bread) * len(total) / (len(total) - 1))
    level = 1e4 * np.nanmean(panel.returns.loc[:"2001-03"].mean())
    return {"mean to March 2001": float(level), **{k: {"bp": float(b), "se": float(s)} for k, b, s in zip(("from April 2001", "more from 2006"), beta, se)}}


def main() -> None:
    np.seterr(all="ignore")
    path = ROOT / "results" / "followups.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for name in sys.argv[1:] or CONSTRUCTIONS:
        out[name] = {"revisions": revisions(name), "turnover": turnover(name), "decimals": decimals(name)}
        path.write_text(json.dumps(out, indent=1))
        print(name, json.dumps(out[name], indent=1), flush=True)


if __name__ == "__main__":
    main()
