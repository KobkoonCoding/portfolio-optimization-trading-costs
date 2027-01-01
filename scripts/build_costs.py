"""Rebuild the legs of every predictor from the firm-level signals (data/cache, about 1 GB).

  python scripts/build_costs.py me20 all    the legs
  python scripts/build_costs.py edge        the public EDGE spreads for the same stock-months
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from evidence.costs import build, build_edge, market, one_by_one  # noqa: E402

if __name__ == "__main__":
    if sys.argv[1:] == ["edge"]:
        for universe in ("me20", "all"):
            build_edge(universe)
        raise SystemExit
    for universe in sys.argv[1:] or ("me20", "all"):
        build(universe)
        m = market(universe)
        print(universe, m.legs.shape, "stocks a month", round(len(m.stock) / len(m.months)), flush=True)
        for span in ((198601, 200512), (200601, 202511)):
            t = one_by_one(universe, "main", *span)
            print(span, "average turnover of a leg", round(t.turnover.mean(), 3), "cost bp a month", round(1e4 * t.cost.mean(), 1),
                  "spread paid bp", round(1e4 * (t.cost / (2 * t.turnover)).mean(), 1), flush=True)
