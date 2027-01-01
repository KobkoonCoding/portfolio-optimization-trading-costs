"""Walk forward: learn in December, hold for a year, keep returns, weights and forecasts of every investor."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import Panel
from .investor import Knowledge, look
from .strategies import FORECASTERS, STRATEGIES, Memory, cost_aware


@dataclass(frozen=True)
class Run:
    """raw: returns of the portfolio as decided. flat: the same directions at a forecast volatility of one.
    positions[year]: dollars in each predictor, predictors x strategies, for `flat`. risk[year] turns flat into raw. forecasts: one row for each
    predictor and year."""

    raw: pd.DataFrame
    flat: pd.DataFrame
    positions: dict[int, pd.DataFrame]
    risk: pd.DataFrame
    forecasts: pd.DataFrame
    prices: pd.DataFrame


def walk(panel: Panel, first: int, last: int, names=tuple(STRATEGIES), hindsight: bool = False,
         knowledge: Callable[[int], Knowledge] | None = None, extra: dict | None = None,
         universe: str | None = None, cost_case: str = "main") -> Run:
    """Portfolio years `first` to `last`. `knowledge(year_end)` replaces what the investor sees (used by the replay).
    With a `universe` the cost-aware investors join; `cost_case` is the spread correction they believe in."""
    see = knowledge or (lambda year_end: look(panel, year_end, hindsight))
    rules = {n: STRATEGIES[n] for n in names} | (extra or {})
    memory, raw, flat, positions, risks, forecasts, prices = Memory(), [], [], {}, {}, [], []
    for year in range(first, last + 1):
        k = see(year - 1)
        later = panel.returns.loc[f"{year}-01":f"{year}-12"].reindex(columns=k.names)
        scaled = later.to_numpy() / k.vol
        held, held_flat, dollars, risks[year] = {}, {}, {}, {}
        decisions = {name: rule(k, memory) for name, rule in rules.items()}
        if universe:
            decisions |= cost_aware(k, decisions, universe, year - 1, cost_case)
        for name, d in decisions.items():
            risk = np.sqrt(d.weights @ k.corr @ d.weights)
            risks[year][name] = risk
            held[name] = np.nansum(scaled * d.weights, axis=1)
            held_flat[name] = held[name] / risk if risk > 0 else held[name]
            dollars[name] = d.weights / k.vol / (risk if risk > 0 else 1.0)
            if d.premium is not None:
                months = np.isfinite(scaled).sum(axis=0)
                forecasts.append(pd.DataFrame({
                    "year": year, "model": name, "signal": k.names, "premium": d.premium, "months": months,
                    "variance": 0.0 if d.variance is None else d.variance,
                    "outcome": np.where(months > 0, np.nansum(scaled, axis=0) / np.maximum(months, 1), np.nan)}))
            if d.prices is not None:
                prices.append({"year": year, "model": name} | vars(d.prices))
        raw.append(pd.DataFrame(held, later.index))
        flat.append(pd.DataFrame(held_flat, later.index))
        positions[year] = pd.DataFrame(dollars, index=k.names)
    empty = pd.DataFrame({"year": []})
    return Run(pd.concat(raw), pd.concat(flat), positions, pd.DataFrame(risks).T, pd.concat(forecasts, ignore_index=True) if forecasts else empty,
               pd.DataFrame(prices) if prices else empty)


__all__ = ["FORECASTERS", "Run", "walk"]
