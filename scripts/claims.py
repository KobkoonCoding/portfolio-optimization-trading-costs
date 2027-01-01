"""Turn the stored runs into the numbers of the claims. Writes results/claims.json and the tables beside it.

  python scripts/claims.py          held-out years 2006-2025
  python scripts/claims.py dev      development years, for checking the pipeline
"""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evidence.costs import BIAS  # noqa: E402
from evidence.data import CONSTRUCTIONS, LATEST, fama_french  # noqa: E402
from evidence.evaluate import compare, deflated_sharpe, direction, holm, resample, scale_loss, shapley, sharpe, utility  # noqa: E402

RESULTS = ROOT / "results"
DRAWS = 9999
RECORD = "own record 240"
SWITCHES = ("unpublished predictors", "original construction with small stocks", "tuning afterwards", "no costs")


def table(name: str) -> pd.DataFrame:
    frame = pd.read_csv(RESULTS / f"{name}.csv", index_col="month")
    frame.index = pd.PeriodIndex(frame.index, freq="M")
    return frame


def zero(x: np.ndarray) -> float:
    """One-sided p-value for a mean above zero."""
    return compare(x, np.zeros_like(x), lambda z, axis=-1: z.mean(axis=axis), DRAWS)["p_greater"]


class Study:
    """Raw and flat returns of all investors in one construction, with costs, learned models included."""

    def __init__(self, tag: str, construction: str):
        raw, flat = table(f"{tag}_{construction}_raw"), table(f"{tag}_{construction}_flat")
        cost = {c: table(f"{tag}_{construction}_cost_{c}") for c in BIAS}
        if tag == "study" and (RESULTS / f"learned_{construction}_raw.csv").exists():
            extra = ["trees", "Fourier ridge"]
            raw = raw.join(table(f"learned_{construction}_raw")[extra])
            flat = flat.join(table(f"learned_{construction}_flat")[extra])
            cost = {c: f.join(table(f"learned_{construction}_cost_{c}")[extra]) for c, f in cost.items()}
        self.flat, self.cost = flat, {c: f.loc[flat.index] for c, f in cost.items()}
        self.net = {c: flat - f for c, f in self.cost.items()}
        self.raw, self.net_raw = table(f"{tag}_{construction}_utility_gross"), table(f"{tag}_{construction}_utility_net")


def benchmark(s: Study, window: slice) -> pd.DataFrame | None:
    """Factors of the French library, or None when they are not downloaded: then the two columns are left out."""
    try:
        return fama_french().loc[window]
    except FileNotFoundError:
        print("French factors not found: alpha and beta are left out. scripts/download.py gets them.")
        return None


def against(market: pd.DataFrame, x: np.ndarray) -> dict[str, float]:
    design = np.column_stack([np.ones(len(market)), market[["Mkt-RF", "SMB", "HML", "RMW", "CMA", "MOM"]].to_numpy()])
    beta = np.linalg.lstsq(design, x, rcond=None)[0]
    return {"alpha_sharpe_net": sharpe(x - design[:, 1:] @ beta[1:]),
            "market_beta_at_10_percent_volatility": float(beta[1] * 0.10 / np.sqrt(12) / x.std(ddof=1))}


def strategies(s: Study, first: str, last: str) -> pd.DataFrame:
    window = slice(first, last)
    market = benchmark(s, window)
    rows = {}
    for name in s.flat.columns:
        x, gross = s.net["main"].loc[window, name].to_numpy(), s.flat.loc[window, name].to_numpy()
        cost = s.cost["main"].loc[window, name].to_numpy()
        boot = sharpe(x[resample(len(x), DRAWS, 0)])
        rows[name] = {"sharpe_gross": sharpe(gross), **{f"sharpe_net_{c}": sharpe(s.net[c].loc[window, name].to_numpy()) for c in s.net},
                      "net_low": float(np.quantile(boot, 0.025)), "net_high": float(np.quantile(boot, 0.975)),
                      "break_even": gross.mean() / cost.mean(), "p_net_above_zero": zero(x), "share_months_up_net": float((x > 0).mean())} | (
                          {} if market is None else against(market, x)) | {
                          f"net_{y}_{y + 4}": sharpe(s.net["main"].loc[f"{y}":f"{y + 4}", name].to_numpy()) for y in range(int(first), int(last), 5)}
    out = pd.DataFrame(rows).T
    monthly = out["sharpe_net_main"].to_numpy() / np.sqrt(12)
    out["deflated_sharpe"] = [deflated_sharpe(s.net["main"].loc[window, n].to_numpy(), monthly) for n in out.index]
    return out


def utilities(s: Study, first: str, last: str) -> pd.DataFrame:
    rows = {}
    for name in s.raw.columns:
        x, y = s.raw.loc[first:last, name].to_numpy(), s.net_raw.loc[first:last, name].to_numpy()
        rows[name] = {"utility": utility(x), "direction": direction(x), "scale_loss": scale_loss(x), "best_scale": x.mean() / np.mean(x**2),
                      "utility_net": utility(y), "scale_loss_net": scale_loss(y)}
    return pd.DataFrame(rows).T


def decision(s: Study, first: str, last: str) -> dict:
    flat, raw = s.flat.loc[first:last], s.raw.loc[first:last]
    get = lambda frame, name: frame[name].to_numpy()
    own = f"par, {RECORD}"
    net = {case: frame.loc[first:last] for case, frame in s.net.items()}
    paid = {f"{label} ({case})": compare(get(frame, a), get(frame, b), sharpe, DRAWS) for case, frame in net.items() for label, a, b in (
        ("cost-aware par over cost-blind par, net Sharpe", "par, cost-aware", "par"),
        ("cost-aware priced over cost-aware par, net Sharpe", "priced, cost-aware", "par, cost-aware"),
        ("cost-aware priced over cost-aware KNS, net Sharpe", "priced, cost-aware", "KNS, cost-aware"),
        ("cost-aware priced over equal weights, net Sharpe", "priced, cost-aware", "equal"),
        ("cost-aware par over equal weights, net Sharpe", "par, cost-aware", "equal"))}
    return {
        "priced over par, Sharpe": compare(get(flat, "priced"), get(flat, "par"), sharpe, DRAWS),
        "priced over KNS, Sharpe": compare(get(flat, "priced"), get(flat, "KNS"), sharpe, DRAWS),
        "priced over par, utility": compare(get(raw, "priced"), get(raw, "par"), utility, DRAWS),
        "par own record over par, utility": compare(get(raw, own), get(raw, "par"), utility, DRAWS),
        "par own record over priced, utility": compare(get(raw, own), get(raw, "priced"), utility, DRAWS),
    } | paid


def ledger() -> dict:
    """Sharpe ratio of the KNS ridge in 16 protocols, and the share of the usual one that nobody could have earned."""
    series = {}
    for all_known, small in product((False, True), (False, True)):
        tag = f"ledger_{'op' if small else 'me20'}_{'all' if all_known else 'published'}"
        flat, cost = table(f"{tag}_flat"), table(f"{tag}_cost_main")
        for afterwards, free in product((False, True), (False, True)):
            net = flat if free else flat - cost
            ridges = [c for c in net.columns if c.startswith("ridge")]
            pick = max(ridges, key=lambda c: sharpe(net[c].to_numpy())) if afterwards else "KNS"
            on = frozenset(n for n, v in zip(SWITCHES, (all_known, small, afterwards, free)) if v)
            series[on] = net[ridges].to_numpy() if afterwards else net[[pick]].to_numpy()
    best = lambda m: float(np.max(sharpe(m, axis=0)))
    value = {on: best(m) for on, m in series.items()}
    full, none = frozenset(SWITCHES), frozenset()
    share = 1 - value[none] / value[full]
    rows = resample(len(series[none]), 1999, 1)
    boot = np.array([1 - best(series[none][r]) / best(series[full][r]) for r in rows])
    hindsight = frozenset(("unpublished predictors", "tuning afterwards"))
    return {"cells": {" + ".join(n for n in SWITCHES if n in on) or "honest": v for on, v in value.items()},
            "usual": value[full], "honest": value[none], "share_gone": share, "share_interval": np.quantile(boot, [0.025, 0.975]).tolist(),
            "p_share_at_most_half": float((1 + (boot <= 0.5).sum()) / 2000), "shapley": shapley(value, SWITCHES),
            "hindsight_only": value[hindsight] - value[none],
            "shapley_of_hindsight": sum(v for k, v in shapley(value, SWITCHES).items() if k in hindsight),
            "shapley_of_frictions": sum(v for k, v in shapley(value, SWITCHES).items() if k not in hindsight)}


def replay() -> dict:
    out = {}
    for c in CONSTRUCTIONS:
        old, new, every = table(f"replay_{c}_archived_flat"), table(f"replay_{c}_same_flat"), table(f"replay_{c}_{LATEST}_flat")
        near = table(f"replay_{c}_next_flat")
        out[c] = {n: {"archived": sharpe(old[n].to_numpy()), "latest": sharpe(new[n].to_numpy()), "latest, all its predictors": sharpe(every[n].to_numpy()), "paid by next": sharpe(near[n].to_numpy()),
                      **{f"next_gap_{k}": v for k, v in compare(new[n].to_numpy(), near[n].to_numpy(), sharpe, 1999).items()},
                      "correlation": float(np.corrcoef(old[n], new[n])[0, 1]),
                      **{f"gap_{k}": v for k, v in compare(new[n].to_numpy(), old[n].to_numpy(), sharpe, 1999).items()}} for n in old.columns}
    return out


def direction_forecasts(tag: str, construction: str, first: int, last: int) -> pd.DataFrame:
    """Probability that a predictor's mean return over the next year is positive, against the base rate known then.

    outcome ~ N(premium, variance of the forecast + 1/months), so P(up) = Phi(premium / its standard deviation). The base rate is the share of positive
    predictor-years among all earlier portfolio years. Errors are clustered by year.
    """
    from scipy.stats import norm

    frames = [pd.read_csv(RESULTS / f"{tag}_{construction}_forecasts.csv")]
    if tag == "study" and (RESULTS / f"learned_{construction}_forecasts.csv").exists():
        extra = pd.read_csv(RESULTS / f"learned_{construction}_forecasts.csv")
        frames.append(extra[extra.model != "par"])
    f = pd.concat(frames)
    f = f[f.months >= 12].assign(up=lambda d: (d.outcome > 0).astype(float))
    f["p"] = np.clip(norm.cdf(f.premium / np.sqrt(f.variance + 1 / f.months)), 0.01, 0.99)
    one = f[f.model == "par"].groupby("year").up.agg(["sum", "count"]).cumsum().shift(1)
    f["base"] = f.year.map((one["sum"] + 1) / (one["count"] + 2))
    f = f[(f.year >= first) & (f.year <= last)]
    loss = lambda p, up: -(up * np.log(p) + (1 - up) * np.log(1 - p))
    f = f.assign(gain=loss(f.base, f.up) - loss(f.p, f.up), log_loss=loss(f.p, f.up), brier=(f.p - f.up) ** 2, brier_base=(f.base - f.up) ** 2)
    rows = {}
    for model, g in f.groupby("model"):
        yearly = g.groupby("year").gain.mean()
        rows[model] = {"log_loss": g.log_loss.mean(), "log_loss_base": loss(g.base, g.up).mean(), "brier": g.brier.mean(), "brier_base": g.brier_base.mean(), "gain_over_base": g.gain.mean(),
                       "t_by_year": yearly.mean() / yearly.std(ddof=1) * np.sqrt(len(yearly)), "hit_rate": ((g.p > 0.5) == (g.up == 1)).mean(),
                       "mean_p": g.p.mean(), "share_up": g.up.mean(), "predictor_years": len(g)}
    f[["year", "model", "signal", "p", "up"]].to_csv(RESULTS / f"direction_{tag}_{construction}.csv", index=False, float_format="%.5g")
    return pd.DataFrame(rows).T


def main() -> None:
    dev = sys.argv[1:] == ["dev"]
    tag, first, last = ("dev", 1986, 2005) if dev else ("study", 2006, 2025)
    out: dict = {"months": f"{first}-01 to {last}-12", "record": RECORD}
    for c in CONSTRUCTIONS:
        s = Study(tag, c)
        strategies(s, str(first), str(last)).to_csv(RESULTS / f"table_{tag}_{c}.csv", float_format="%.6g")
        utilities(s, str(first), str(last)).to_csv(RESULTS / f"utility_{tag}_{c}.csv", float_format="%.6g")
        direction_forecasts(tag, c, first, last).to_csv(RESULTS / f"direction_table_{tag}_{c}.csv", float_format="%.6g")
        out[c] = decision(s, str(first), str(last))
        learned = pd.read_csv(RESULTS / f"{tag}_{c}_prices.csv").query("model == 'priced'").set_index("year").b
        out[c]["retention believed in January"] = {int(y): float(b) for y, b in learned.items()}
    if not dev:
        out["ledger"], out["replay"] = ledger(), replay()
        lead = pd.read_csv(RESULTS / f"table_{tag}_me20.csv", index_col=0).loc["priced, cost-aware"]
        me20 = out["me20"]
        p = {"2a direction": me20["priced over par, Sharpe"]["p_greater"],
             "2b own record": max(me20[f"par own record over {n}, utility"]["p_greater"] for n in ("par", "priced")),
             "4 survival": float(lead["p_net_above_zero"]),
             "5a cost-aware": me20["cost-aware par over cost-blind par, net Sharpe (main)"]["p_greater"],
             "5b priced with costs": me20["cost-aware priced over cost-aware par, net Sharpe (main)"]["p_greater"]}
        out["p"], out["p_holm"] = p, holm(p)
        out["claim_4"] = {k: float(lead[k]) for k in ("sharpe_net_main", "sharpe_net_middle", "sharpe_net_raw", "p_net_above_zero", "deflated_sharpe")}
    (RESULTS / f"claims{'_dev' if dev else ''}.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: out[k] for k in ("p", "p_holm") if k in out}, indent=1))


if __name__ == "__main__":
    main()
