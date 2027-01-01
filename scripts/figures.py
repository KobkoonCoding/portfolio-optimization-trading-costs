"""Draw every figure from the files in results/."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RESULTS, FIGURES = ROOT / "results", ROOT / "docs" / "figures"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, SOFT, GRID, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NAMES = {"me20": "without small stocks", "vwforce": "value weighted", "op": "as in the original papers"}

INVESTORS = {"equal": "equal weights", "past mean": "weights = past means", "KNS 20y": "KNS, last 20 years", "KNS 10y": "KNS, last 10 years",
             "momentum": "factor momentum", "half": "backtest at half value", "drift": "drifting premia", "both": "publication and drift",
             "trees": "boosted trees", "Fourier ridge": "random Fourier features"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "text.color": INK, "axes.labelcolor": SOFT, "xtick.color": SOFT,
                     "ytick.color": INK, "axes.edgecolor": BASE, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.grid": False, "savefig.dpi": 200,
                     "legend.frameon": False, "legend.fontsize": 9})


def save(fig: plt.Figure, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def gross_and_net() -> None:
    t = pd.read_csv(RESULTS / "table_study_me20.csv", index_col=0)
    extra = json.loads((RESULTS / "learned_aware.json").read_text())
    t = pd.concat([t[["sharpe_gross", "sharpe_net_main"]], pd.DataFrame(extra).T[["sharpe_gross", "sharpe_net_main"]].astype(float)])
    t = t.rename(index=lambda n: ", ".join(INVESTORS.get(part, part) for part in n.split(", "))).sort_values("sharpe_net_main")
    fig, ax = plt.subplots(figsize=(7.4, 5.6))
    y = np.arange(len(t))
    ax.axvline(0, color=BASE, lw=1)
    ax.hlines(y, t.sharpe_net_main, t.sharpe_gross, color=GRID, lw=3, zorder=1)
    ax.scatter(t.sharpe_gross, y, s=46, color=BLUE, zorder=3, edgecolor="white", lw=1.2, label="before costs")
    ax.scatter(t.sharpe_net_main, y, s=46, color=ORANGE, zorder=3, edgecolor="white", lw=1.2, label="after costs")
    ax.set_yticks(y, t.index)
    for label in ax.get_yticklabels():
        label.set_fontweight("bold" if "cost-aware" in label.get_text() else "normal")
    ax.set_xlabel("Sharpe ratio a year, 2006 to 2025")
    ax.xaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    ax.legend(loc="lower right")
    ax.set_title("What each investor earned, before and after costs")
    save(fig, "gross_and_net")


def ledger() -> None:
    out = json.loads((RESULTS / "claims.json").read_text())["ledger"]
    order = sorted(out["shapley"].items(), key=lambda kv: -kv[1])
    fig, ax = plt.subplots(figsize=(7.4, 3.3))
    top, labels, y = out["usual"], ["usual protocol"], 0
    ax.barh(0, top, color=BLUE, height=0.62)
    ax.text(top + 0.03, 0, f"{top:.2f}", va="center", color=INK)
    level = top
    for y, (name, v) in enumerate(order, 1):
        ax.barh(y, v, left=level - v, color=ORANGE, height=0.62)
        ax.text(max(level, level - v) + 0.03, y, f"−{v:.2f}" if v >= 0 else f"+{-v:.2f}", va="center", color=INK)
        level -= v
        labels.append("without " + {"no costs": "free trading"}.get(name, name))
    ax.barh(y + 1, level, color=BLUE, height=0.62)
    ax.text(max(level, 0) + 0.03, y + 1, f"{level:.2f}", va="center", color=INK)
    ax.set_yticks(range(y + 2), [*labels, "real-time protocol"])
    ax.invert_yaxis()
    ax.axvline(0, color=BASE, lw=1)
    ax.tick_params(length=0)
    ax.set_xlabel("Sharpe ratio a year of the KNS ridge, 2006 to 2025 (Shapley values of four switches)")
    ax.set_title("How much of the usual result was open to anyone")
    save(fig, "ledger")


def publication() -> None:
    """Left: average premium by group and period, no model. Right: steps with predictor and month effects."""
    out = json.loads((RESULTS / "robustness.json").read_text())["me20"]
    cell = out["cells"]
    groups = [("published by 2005", BLUE, ["published by 2005: before publication", "published by 2005: after publication, to 2005", "published by 2005: 2006 on"],
               ["before\npublication", "published,\nto 2005", "published,\nfrom 2006"]),
              ("published 2008 or later", ORANGE, ["published 2008 or later: to 2005", "published 2008 or later: 2006 to publication", "published 2008 or later: after publication"],
               ["not yet\npublished,\nto 2005", "not yet\npublished,\nfrom 2006", "after\npublication"])]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.0), gridspec_kw={"width_ratios": [1.65, 1], "wspace": 0.32})
    x0, ticks, labels = 0, [], []
    for name, hue, keys, words in groups:
        x = np.arange(3) + x0
        v = [cell[k]["bp"] for k in keys]
        left.vlines(x, [cell[k]["low"] for k in keys], [cell[k]["high"] for k in keys], color=hue, lw=2)
        left.scatter(x, v, s=60, color=hue, zorder=3, edgecolor="white", lw=1.4, label=name)
        for a, b in zip(x, v):
            left.text(a + 0.12, b, f"{b:.0f}", va="center", color=INK)
        ticks += list(x)
        labels += words
        x0 += 3.6
    left.set_xticks(ticks, labels, fontsize=8)
    left.axhline(0, color=BASE, lw=1)
    left.set_ylabel("average premium, basis points a month")
    left.yaxis.grid(True, color=GRID, lw=0.7)
    left.legend(loc="upper right")
    left.set_title("Both groups fell in the mid-2000s, published or not", pad=12)
    rows = [("to 2005", "predictor and month effects, to 2005"), ("from 2006", "predictor and month effects, from 2006")]
    y, names = 0, []
    for label, key in rows:
        for step in ("after sample end", "after publication"):
            r = out["panel"][key][step]
            right.hlines(-y, r["bp"] - 1.96 * r["se"], r["bp"] + 1.96 * r["se"], color=AQUA, lw=2)
            right.scatter(r["bp"], -y, s=52, color=AQUA, zorder=3, edgecolor="white", lw=1.2)
            names.append(f"{step}\n{label}")
            y += 1
    right.axvline(0, color=BASE, lw=1)
    right.set_yticks([-k for k in range(4)], names, fontsize=8)
    right.set_xlabel("change against months inside the authors' sample")
    right.xaxis.grid(True, color=GRID, lw=0.7)
    right.set_title("Same months compared", pad=12)
    for ax in (left, right):
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
    save(fig, "publication")


def break_year() -> None:
    out = json.loads((RESULTS / "robustness.json").read_text())
    fig, ax = plt.subplots(figsize=(7.4, 3.0))
    for name, hue in zip(NAMES, (BLUE, ORANGE, AQUA)):
        p = out[name]["profile"]
        ax.plot([int(y) for y in p], [v["gain_over_par"] for v in p.values()], color=hue, lw=2, label=NAMES[name])
    ax.axvline(2006, color=BASE, lw=1, ls=(0, (3, 3)))
    ax.set_xticks(range(1994, 2014, 3))
    ax.set_ylim(0)
    ax.set_xlabel("first January of the lower premia")
    ax.set_ylabel("likelihood gain over no change")
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.tick_params(length=0)
    ax.legend(loc="upper left")
    ax.set_title("When did premia fall?")
    save(fig, "break_year")


def learning() -> None:
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    for name, hue in zip(NAMES, (BLUE, ORANGE, AQUA)):
        p = pd.read_csv(RESULTS / f"study_{name}_prices.csv")
        p = p[p.model == "priced"].set_index("year").b
        ax.step(p.index, p, where="post", color=hue, lw=2, label=NAMES[name])
    ax.axhline(1, color=BASE, lw=1)
    ax.axvline(2006, color=BASE, lw=1, ls=(0, (3, 3)))
    ax.text(2006.3, 1.42, "held-out years", color=SOFT, fontsize=8.5)
    ax.set_ylim(0, 1.55)
    ax.set_ylabel("retention b believed that January")
    ax.tick_params(length=0, axis="y")
    ax.yaxis.grid(True, color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.legend(loc="lower left", ncols=3)
    ax.set_title("What an investor could have learned, year by year")
    save(fig, "learning")


def calibration() -> None:
    f = pd.read_csv(RESULTS / "direction_study_me20.csv")
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.plot([0, 1], [0, 1], color=BASE, lw=1)
    for model, hue in (("par", BLUE), ("priced", ORANGE)):
        g = f[f.model == model]
        bins = pd.qcut(g.p, 8, duplicates="drop")
        m = g.groupby(bins, observed=True)[["p", "up"]].mean()
        ax.plot(m.p, m.up, color=hue, lw=2, marker="o", ms=6, mec="white", mew=1, label=model)
    ax.set_xlabel("probability given in January")
    ax.set_ylabel("share of predictors that then earned a positive year")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.tick_params(length=0)
    ax.legend(loc="upper left")
    ax.set_title("Forecasts of direction, 2006 to 2025")
    save(fig, "calibration")


if __name__ == "__main__":
    for draw in (gross_and_net, ledger, publication, break_year, learning, calibration):
        draw()
        print(draw.__name__)
