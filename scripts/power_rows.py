"""Prepare data/cache/power_rows.npz: the real trades and spreads used by `power.py costs`. Contains no returns."""
import power

if __name__ == "__main__":
    panel = power.make(0, 0, 100, pick=0)
    print(sorted(power.cost_rows(list(panel.returns.columns))))
