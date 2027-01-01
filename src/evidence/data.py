"""Monthly long-short returns of published predictors. The test years, 2006 on, are returned only on request.

Returns are decimals per month. A predictor counts as published from January of the year after its
publication year, because the data give the year only.
"""
from __future__ import annotations

import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
DEV_END = pd.Period("2005-12", "M")
CONSTRUCTIONS = ("op", "vwforce", "me20")
LATEST = "2026.10"
(ROOT / "results").mkdir(exist_ok=True)


@dataclass(frozen=True)
class Panel:
    """`returns` is months x predictors; `meta` has columns published, start, end (years), cat."""

    returns: pd.DataFrame
    meta: pd.DataFrame

    def upto(self, month: pd.Period) -> "Panel":
        return Panel(self.returns.loc[:month], self.meta)


def _folder(vintage: str) -> Path:
    return RAW if vintage == LATEST else RAW / "vintages" / vintage


@lru_cache
def signal_doc() -> pd.DataFrame:
    doc = pd.read_csv(RAW / "SignalDoc.csv")
    doc = doc.rename(columns={"Acronym": "signal", "Year": "published", "SampleStartYear": "start",
                              "SampleEndYear": "end", "Cat.Economic": "cat", "Cat.Signal": "kind"})
    return doc.set_index("signal")[["kind", "published", "start", "end", "cat", "T-Stat"]]


def _wide(frame: pd.DataFrame) -> pd.DataFrame:
    if "signalname" in frame:
        if "port" in frame:
            frame = frame[frame["port"].astype(str) == "LS"]
        frame = frame.pivot(index="date", columns="signalname", values="ret")
    elif "date" in frame:
        frame = frame.set_index("date")
    frame.index = pd.PeriodIndex(pd.to_datetime(frame.index), freq="M", name="month")
    frame.columns.name = None
    return frame.sort_index().astype(float) / 100.0


@lru_cache
def _all_months(name: str, vintage: str) -> pd.DataFrame:
    file = "op_wide.parquet" if name == "op" else f"{name}.parquet"
    path = _folder(vintage) / file
    columns = None if name == "op" else ["signalname", "port", "date", "ret"]
    try:
        frame = pd.read_parquet(path, columns=columns)
    except Exception:
        frame = pd.read_parquet(path)
    return _wide(frame)


def load(name: str, vintage: str = LATEST, test_years: bool = False) -> Panel:
    """Returns up to DEV_END, or up to the last month with `test_years=True`."""
    if name not in CONSTRUCTIONS:
        raise ValueError(f"unknown construction {name!r}")
    doc = signal_doc()
    doc = doc[doc["kind"] == "Predictor"].drop(columns="kind")
    returns = _all_months(name, vintage)
    keep = [c for c in returns.columns if c in doc.index]
    returns = returns[keep].loc[: None if test_years else DEV_END]
    return Panel(returns, doc.loc[keep])


@lru_cache
def fama_french() -> pd.DataFrame:
    parts = []
    for name in ("F-F_Research_Data_5_Factors_2x3", "F-F_Momentum_Factor", "F-F_Research_Data_Factors"):
        with zipfile.ZipFile(RAW / f"{name}_CSV.zip") as archive:
            text = archive.read(archive.namelist()[0]).decode("latin-1").splitlines()
        head = next(i for i, line in enumerate(text) if line.startswith(","))
        rows = []
        for line in text[head + 1:]:
            cells = [c.strip() for c in line.split(",")]
            if len(cells[0]) != 6 or not cells[0].isdigit():
                break
            rows.append(cells)
        names = [c.strip() for c in text[head].split(",")][1:]
        part = pd.DataFrame([r[1:] for r in rows], columns=names, dtype=float)
        part.index = pd.PeriodIndex([f"{r[0][:4]}-{r[0][4:]}" for r in rows], freq="M", name="month")
        parts.append(part.where(part > -99) / 100.0)
    long = parts[2][["Mkt-RF", "RF"]]
    return long.join(parts[0][["SMB", "HML", "RMW", "CMA"]]).join(parts[1].iloc[:, 0].rename("MOM"))


def evidence_masks(panel: Panel) -> tuple[np.ndarray, np.ndarray]:
    """Boolean months x predictors: (before publication, after publication), only where a return exists."""
    year = panel.returns.index.year.to_numpy()[:, None]
    published = panel.meta["published"].to_numpy()[None, :]
    seen = panel.returns.notna().to_numpy()
    return seen & (year <= published), seen & (year > published)
