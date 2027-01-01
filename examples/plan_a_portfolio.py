"""Choose a portfolio of twelve signals, once ignoring trading costs and once planning for them.

The input is real: what an investor knew at the end of 2024 about twelve published signals for US stocks, and
which trades those signals had asked for in the 24 months before. The full study does this every year for up to 206 signals.
Runs in seconds, without a download. Research, not investment advice.
"""
from pathlib import Path

import numpy as np

from evidence.costaware import solve

# 1. Load the case: expected gains m, risk R, one row of `trades` for every stock and month, and half of its bid-ask spread.
case = np.load(Path("examples" if Path("examples").is_dir() else ".") / "one_decision.npz")
m, R, trades, half_spread = (case[k].astype(float) for k in ("premium", "risk", "trades", "half_spread"))
print(f"{len(m)} signals, {len(trades):,} possible trades")

# 2. The usual way: the best gain for its risk. Nothing here knows that trading costs money.
usual = np.linalg.solve(R, m)

# 3. Our way: the same aim, minus half the spread for every dollar traded. Opposite orders in one stock cancel first.
found = solve(R, m, trades, half_spread)
planned = found.weights
print(f"solved in {found.steps} steps; at most {found.gap / abs(found.objective):.1%} from the best possible value")

# 4. Compare both at the same risk: ups and downs of 10% a year. These are expectations in December 2024, not results.
def at_equal_risk(w):
    size = 0.10 / np.sqrt(12 * w @ case["correlation"] @ w)
    gain, bill = 1200 * size * m @ w, 1200 * size * half_spread @ abs(trades @ w)
    return 100 * size * w * np.sqrt(12), gain, bill

bars = {}
print(f"\n{'% a year':16}{'gain':>5}{'costs':>7}{'left':>6}")
for name, w in (("ignores costs", usual), ("plans for costs", planned)):
    bars[name], gain, bill = at_equal_risk(w)
    print(f"{name:16}{gain:5.1f}{bill:7.1f}{gain - bill:6.1f}")

# 5. Draw how much each signal is used. Signals that need much trading shrink.
import matplotlib.pyplot as plt

order = np.argsort(bars["plans for costs"])
fig, ax = plt.subplots(figsize=(8, 10), layout="constrained")
for shift, (name, color) in zip((0.2, -0.2), (("ignores costs", "#C8440A"), ("plans for costs", "#0B4F9E"))):
    ax.barh(np.arange(len(m)) + shift, bars[name][order], 0.38, color=color, label=name)
ax.set_yticks(np.arange(len(m)), case["signals"][order], fontsize=19)
ax.set_xlabel("how much each signal is used\n(its yearly swings, percent)", fontsize=19)
ax.tick_params(axis="x", labelsize=19)
ax.axvline(0, color="#111111", lw=1.5)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.legend(fontsize=19, frameon=False, loc="lower center", bbox_to_anchor=(0.3, 1.0), ncols=2)
picture = Path(__file__).with_name("planned_portfolio.png")
fig.savefig(picture, dpi=100)
print("drew", picture.name)
