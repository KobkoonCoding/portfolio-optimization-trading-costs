"""Synthetic panels with a known truth, shaped like the development panel.

The panel keeps the real calendar, missing months and publication years. Correlations come from the
development years, premia from the KNS prior, noise is Student t. Five worlds:
  none         premia never change
  publication  after publication the premium is b m + u
  calendar     from 2006 on every premium is c m + v, published or not
  both         the two together
  drift        premia follow the drift of the model
Extra worlds: weak publication effects, and
premia that are 1.6 times as large inside the authors' own sample (selection), alone and with a calendar cut.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .data import Panel


@dataclass(frozen=True)
class World:
    name: str
    b: float = 1.0
    tau: float = 0.0
    c: float = 1.0
    tau_new: float = 0.0
    cut_year: int = 2006
    sigma: float = 0.0
    half_life: float = 48.0
    kappa: float = 0.24
    tail: float = 5.0
    in_sample: float = 1.0


EXTRA_WORLDS = (
    World("weak 0.9", b=0.9),
    World("weak 0.8", b=0.8),
    World("sample end", in_sample=1.6),
    World("sample end and calendar", in_sample=1.6, c=0.4),
)
WORLDS = (
    World("none"),
    World("publication", b=0.5, tau=0.04),
    World("calendar", c=0.4, tau_new=0.04),
    World("both", b=0.7, tau=0.04, c=0.5, tau_new=0.04),
    World("drift", sigma=0.12, half_life=60.0),
)


def simulate(shape: Panel, corr: np.ndarray, vol: np.ndarray, world: World, seed: int, last_year: int = 2025) -> Panel:
    """`shape` supplies the calendar and the metadata; months after its end reuse its last pattern of coverage."""
    rng = np.random.default_rng(seed)
    months = pd.period_range(shape.returns.index[0], f"{last_year}-12", freq="M", name="month")
    size = len(vol)
    square = corr @ corr
    root = np.linalg.cholesky(square / np.mean(np.diag(square)) + 1e-9 * np.eye(size))
    m, u, v = (scale * root @ rng.normal(size=size) for scale in (world.kappa, world.tau, world.tau_new))
    years = months.year.to_numpy()[:, None]
    live, new = years > shape.meta["published"].to_numpy()[None], years >= world.cut_year
    inside = years <= shape.meta["end"].to_numpy()[None]
    premium = world.b**live * world.c**new * world.in_sample**inside * m + live * u + new * v
    if world.sigma:
        keep = 0.5 ** (1 / world.half_life)
        state = root @ rng.normal(size=size)
        path = np.empty((len(months), size))
        for t in range(len(months)):
            path[t] = state
            state = keep * state + np.sqrt(1 - keep**2) * root @ rng.normal(size=size)
        premium = premium + world.sigma * path
    noise = rng.normal(size=(len(months), size)) @ np.linalg.cholesky(corr).T
    noise *= np.sqrt((world.tail - 2) / rng.chisquare(world.tail, size=(len(months), 1)))
    seen = np.ones((len(months), size), bool)
    overlap = len(shape.returns)
    seen[:overlap] = shape.returns.notna().to_numpy()[: len(months)]
    values = np.where(seen, (premium + noise) * vol, np.nan)
    return Panel(pd.DataFrame(values, months, shape.returns.columns), shape.meta)
