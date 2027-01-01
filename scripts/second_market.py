"""The test of claim 1 on Global Factor Data: United States again, Japan, Asia and Oceania, Thailand.

  python scripts/second_market.py download
  python scripts/second_market.py            writes results/second_market.json
"""
from __future__ import annotations

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))

import robustness  # noqa: E402
from publication import ROOT, estimate, usable  # noqa: E402

from evidence.data import Panel, evidence_masks  # noqa: E402

FOLDER = ROOT / "data" / "raw" / "jkp"
BASE = "https://data.jkpfactors.com/public/%5B{}%5D_%5Ball_factors%5D_%5Bmonthly%5D_%5Bvw_cap%5D.zip"
DETAILS = "https://raw.githubusercontent.com/bkelly-lab/ReplicationCrisis/master/GlobalFactors/Factor%20Details.xlsx"
REGION = ("aus", "chn", "hkg", "idn", "ind", "kor", "mys", "nzl", "phl", "sgp", "tha", "twn")
MIN_STOCKS = 10
MIN_MARKETS = 3


def download() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    todo = {f"{c}.zip": BASE.format(c) for c in ("usa", "jpn", *REGION)} | {"details.xlsx": DETAILS}
    for name, url in todo.items():
        if not (FOLDER / name).exists():
            reply = requests.get(url, timeout=120)
            reply.raise_for_status()
            (FOLDER / name).write_bytes(reply.content)
            print(name, len(reply.content))


def details() -> pd.DataFrame:
    frame = pd.read_excel(FOLDER / "details.xlsx")
    frame = frame[frame["abr_jkp"].notna() & frame["cite"].notna()]
    year = frame["cite"].astype(str).str.extract(r"((?:19|20)\d{2})")[0]
    span = frame["in-sample period"].astype(str).str.extract(r"(\d{4})\D+(\d{4})")
    meta = pd.DataFrame({"published": pd.to_numeric(year).to_numpy(), "start": pd.to_numeric(span[0]).to_numpy(), "end": pd.to_numeric(span[1]).to_numpy()},
                        index=frame["abr_jkp"].astype(str).str.strip())
    meta = meta[~meta.index.duplicated()].dropna(subset=["published"])
    meta["end"] = meta["end"].fillna(meta["published"])
    return meta


def market(code: str) -> pd.DataFrame:
    with zipfile.ZipFile(FOLDER / f"{code}.zip") as archive:
        frame = pd.read_csv(archive.open(archive.namelist()[0]), usecols=["name", "date", "ret", "n_stocks_min"])
    frame = frame[frame["n_stocks_min"] >= MIN_STOCKS]
    wide = frame.pivot(index="date", columns="name", values="ret")
    wide.index = pd.PeriodIndex(pd.to_datetime(wide.index), freq="M", name="month")
    return wide.reindex(pd.period_range(wide.index[0], wide.index[-1], freq="M", name="month"))


def region() -> pd.DataFrame:
    parts = [market(c) for c in REGION]
    parts = [p / p.std() for p in parts]
    months = pd.period_range(min(p.index[0] for p in parts), max(p.index[-1] for p in parts), freq="M", name="month")
    names = sorted(set().union(*(p.columns for p in parts)))
    cube = np.stack([p.reindex(index=months, columns=names).to_numpy() for p in parts])
    count = np.isfinite(cube).sum(axis=0)
    mean = np.where(count >= MIN_MARKETS, np.nansum(cube, axis=0) / np.maximum(count, 1), np.nan)
    return pd.DataFrame(mean * 0.03, months, names)


def panel(returns: pd.DataFrame, meta: pd.DataFrame) -> Panel:
    keep = [c for c in returns.columns if c in meta.index]
    made = Panel(returns[keep], meta.loc[keep])
    ok = usable(made, *evidence_masks(made))
    return Panel(made.returns.iloc[:, np.flatnonzero(ok)], made.meta.iloc[np.flatnonzero(ok)])


def main() -> None:
    np.seterr(all="ignore")
    if sys.argv[1:] == ["download"]:
        return download()
    meta, out = details(), {}
    print(len(meta), "factors with a publication year", int(meta.published.min()), int(meta.published.max()))
    for name, returns in (("United States", market("usa").loc["1950-01":]), ("Japan", market("jpn")), ("Asia and Oceania without Japan", region()), ("Thailand", market("tha"))):
        p = panel(returns, meta)
        fit = estimate(p, *evidence_masks(p))[0]
        out[name] = {"first_month": str(p.returns.index[0]), "fit": fit, "cells": robustness.cells(p)}
        (ROOT / "results" / "second_market.json").write_text(json.dumps(out, indent=1, default=float))
        print(name, {k: round(v, 3) for k, v in fit.items()}, flush=True)
        for k, v in out[name]["cells"].items():
            print("   ", k, {a: round(b, 2) for a, b in v.items()}, flush=True)


if __name__ == "__main__":
    main()
