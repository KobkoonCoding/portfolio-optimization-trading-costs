"""The results table of the front page, computed again from the stored monthly returns and costs. Seconds, no download."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ROWS = {"This work": ("priced", "priced, cost-aware"), "Standard method": ("KNS", "KNS, cost-aware"), "Random features": ("Fourier ridge", "Fourier ridge, cost-aware"),
        "Decision trees": ("trees", "trees, cost-aware"), "Equal split": ("equal", None)}


def monthly_after_costs() -> pd.DataFrame:
    parts = []
    for run in ("study", "learned"):
        flat, cost = (pd.read_csv(RESULTS / f"{run}_me20_{kind}.csv", index_col=0) for kind in ("flat", "cost_main"))
        parts.append((flat - cost).loc["2006-01":"2025-12"])
    parts.append(pd.read_csv(RESULTS / "learned_aware_me20_net.csv", index_col=0).loc["2006-01":"2025-12"])
    wide = pd.concat(parts, axis=1)
    return wide.loc[:, ~wide.columns.duplicated()]


def gain(monthly: pd.Series) -> float:
    """Percent a year at a risk of 10% a year."""
    return 10 * monthly.mean() / monthly.std(ddof=1) * 12**0.5


def main() -> None:
    net, stored = monthly_after_costs(), json.loads((RESULTS / "page.json").read_text())["gain"]
    print(f"Gain in percent a year after trading costs, {len(net)} months, all at the same risk\n\n{'':18}{'ignores costs':>14}{'plans for costs':>17}")
    for name, keys in ROWS.items():
        values = [gain(net[key]) if key else None for key in keys]
        print(f"{name:18}" + "".join(f"{'' if v is None else format(v, '.1f').replace('-0.0', '0.0'):>{wide}}" for v, wide in zip(values, (14, 17))))
        for key, value in zip(keys, values):
            if key and abs(value - stored[key]["net"]) > 0.02:
                sys.exit(f"{key}: {value:.3f} here, {stored[key]['net']:.3f} on the page")
    print("\nThe same numbers as on the page.")


if __name__ == "__main__":
    main()
