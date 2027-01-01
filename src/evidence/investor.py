"""What an investor knows at the end of a year: the published predictors and their returns so far."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
import pandas as pd
from sklearn.covariance import ledoit_wolf_shrinkage

from .data import Panel, evidence_masks
from .model import Averages

MIN_MONTHS = 60
MIN_SHARED = 24
SMALLEST_EIGENVALUE = 0.02


@dataclass(frozen=True)
class Knowledge:
    """`names` can be traded now. `scaled` is returns over `vol`, months x predictors, NaN where missing."""

    names: list[str]
    vol: np.ndarray
    scaled: np.ndarray
    pre: np.ndarray
    live: np.ndarray
    corr: np.ndarray

    @cached_property
    def averages(self) -> Averages:
        return Averages(self.scaled, self.pre, self.live, self.corr)

    @cached_property
    def past_mean(self) -> np.ndarray:
        return np.nanmean(self.scaled, axis=0)


def shrunk_correlation(scaled: np.ndarray) -> np.ndarray:
    """Pairwise correlations, shrunk to the identity with the Ledoit-Wolf weight, then made positive definite."""
    seen = np.isfinite(scaled)
    centered = np.where(seen, scaled - np.nanmean(scaled, axis=0), 0.0)
    count = seen.T.astype(float) @ seen
    power = np.square(centered).T @ seen
    pair = (centered.T @ centered) / np.sqrt(np.maximum(power * power.T, 1e-12))
    pair[count < MIN_SHARED] = 0.0
    weight = ledoit_wolf_shrinkage(centered[seen.any(axis=1)], assume_centered=True)
    np.fill_diagonal(pair, 1.0)
    values, vectors = np.linalg.eigh((1 - weight) * pair + weight * np.eye(len(pair)))
    fixed = (vectors * np.maximum(values, SMALLEST_EIGENVALUE)) @ vectors.T
    scale = np.sqrt(np.diag(fixed))
    return fixed / np.outer(scale, scale)


def look(panel: Panel, year_end: int, hindsight: bool = False) -> Knowledge:
    """Everything known at the end of December `year_end`.

    `hindsight=True` is the usual protocol: predictors enter before anybody had published them, and every
    past month counts as the same kind of evidence.
    """
    past = panel.upto(pd.Period(f"{year_end}-12", "M"))
    pre, live = evidence_masks(past)
    known = np.ones(len(past.meta), bool) if hindsight else (past.meta["published"] <= year_end).to_numpy()
    trading = past.returns.iloc[-12:].notna().sum().to_numpy() >= 6
    keep = known & trading & ((pre | live).sum(axis=0) >= MIN_MONTHS)
    scaled = past.returns.to_numpy()[:, keep]
    vol = np.nanstd(scaled, axis=0, ddof=1)
    scaled = scaled / vol
    pre, live = pre[:, keep], live[:, keep]
    if hindsight:
        pre, live = pre | live, np.zeros_like(live)
    return Knowledge(list(past.returns.columns[keep]), vol, scaled, pre, live, shrunk_correlation(scaled))
