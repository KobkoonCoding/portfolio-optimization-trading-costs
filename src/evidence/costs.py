"""Trading costs of a combination of predictors, netted stock by stock, from public signals only.

For every month and predictor the stocks in the long and the short leg are rebuilt from the firm-level
signals: quantile, holding period and start month as in the original paper (SignalDoc), equal weights in a
leg. The stock weights of all predictors are added up first, so opposite trades cancel. The cost of a month
is the sum over stocks of |change in weight| times half the spread.

Spreads are the Corwin-Schultz estimates in the same data. Chen and Velikov (2023, JFQA) show that such
low-frequency spreads are 25 to 50 basis points too high after decimalization. The main case subtracts 50
from 2003 on, because this brings the average spread paid closest to their intraday figure of 68 (Table 2,
after 2005); `middle` subtracts 37.5 and `raw` nothing. No spread goes below 5 basis points.

Price, Size and STreversal are not public. They get the typical turnover of a leg in SPECIAL, without netting.
The case `edge` uses the public estimates of Ardia, Guidotti and Kroencke (2024, JFE) instead, without any
correction. `flat10` charges 10 basis points for every dollar traded, in every stock and year.
A predictor whose legs cannot be rebuilt in some month never trades for free: it pays TYPICAL turnover.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from .data import RAW, ROOT

CACHE = ROOT / "data" / "cache"
FIRST = 198501
BIAS = {"main": 0.0050, "middle": 0.00375, "raw": 0.0}
BIAS_FROM = 200301
FLOOR = 0.0005
SPECIAL = {"Price": 0.08, "Size": 0.05, "STreversal": 0.90}
DEFAULT_QUANTILE = 0.2
TYPICAL = 0.2


def month_number(yyyymm):
    return (yyyymm // 100) * 12 + yyyymm % 100 - 1


def leg_rows(values: np.ndarray, month: np.ndarray, starts: np.ndarray, quantile: float) -> np.ndarray:
    """+1 for the long leg, -1 for the short leg, inside every month. Higher values are the long side.

    When both quantiles fall on the same value (yes/no signals), the legs are the highest and the lowest value.
    """
    legs = np.zeros(len(values), np.int8)
    for a, b in zip(starts[:-1], starts[1:]):
        x = values[a:b]
        ok = np.isfinite(x)
        if ok.sum() < 20:
            continue
        low, high = np.quantile(x[ok], [quantile, 1 - quantile])
        if low >= high:
            low, high = x[ok].min(), x[ok].max()
        if low < high:
            legs[a:b] = (ok & (x >= high)).astype(np.int8) - (ok & (x <= low)).astype(np.int8)
    return legs


def hold(legs: np.ndarray, stock: np.ndarray, month: np.ndarray, period: int, start_month: int, stocks: int) -> np.ndarray:
    """Keep the legs of the last formation month until the next one."""
    if period <= 1:
        return legs
    first = month.min()
    table = np.zeros((month.max() - first + 1, stocks), np.int8)
    table[month - first, stock] = legs
    formed = month - (month - (start_month - 1)) % period
    return table[np.maximum(formed, first) - first, stock]


def universe_sizes() -> pd.Series:
    """Number of common stocks above the 20th NYSE size percentile: the stocks sorted on Size in the me20 file.

    Size itself is not public, so the universe is this many stocks with the highest dollar volume.
    """
    frame = pd.read_parquet(RAW / "me20.parquet", columns=["signalname", "port", "date", "Nlong"])
    frame = frame[(frame["port"].astype(str) != "LS") & (frame["signalname"] == "Size")]
    count = frame.groupby("date")["Nlong"].sum()
    count.index = pd.to_datetime(count.index).strftime("%Y%m").astype(int)
    return count


def stock_months(universe: str) -> tuple[pq.ParquetFile, np.ndarray, pd.DataFrame]:
    """The signal file, the numbers of its rows that belong to the universe, and those rows, by month and stock."""
    source = pq.ParquetFile(RAW / "signals.parquet")
    base = source.read(columns=["permno", "yyyymm", "BidAskSpread", "DolVol"]).to_pandas()
    keep = (base["yyyymm"] >= FIRST).to_numpy().copy()
    if universe == "me20":
        volume = -base["DolVol"].where(keep)
        rank = volume.groupby(base["yyyymm"]).rank(ascending=False)
        keep &= (rank <= base["yyyymm"].map(universe_sizes())).to_numpy()
    rows = np.flatnonzero(keep)
    base = base.iloc[rows]
    order = np.lexsort((base["permno"].to_numpy(), base["yyyymm"].to_numpy()))
    return source, rows[order], base.iloc[order]


def edge_spreads(base: pd.DataFrame) -> np.ndarray:
    """EDGE spread of every stock-month in `base`, its own, else its latest within 12 months, else the
    median of its dollar-volume tenth; after the file ends, its median over the last 12 months. The columns of the public file are
    found by content, and anything unexpected stops the program."""
    path = next((RAW / "edge").glob("*.csv"))
    head = pd.read_csv(path, nrows=1000)
    lower = {c.lower(): c for c in head.columns}
    permno, date, value = lower["permno"], lower.get("yyyymm") or lower.get("month") or lower["date"], lower["edge"]
    file = pd.read_csv(path, usecols=[permno, date, value])
    text = file[date].astype(str).str.replace("-", "").str[:6].astype(int)
    file = pd.DataFrame({"permno": file[permno].astype(int), "t": month_number(text.to_numpy()), "edge": pd.to_numeric(file[value], errors="coerce")})
    file = file[(file["edge"] > 0) & (file["edge"] < 1)].drop_duplicates(["permno", "t"]).sort_values("t")
    want = pd.DataFrame({"permno": base["permno"].astype(int).to_numpy(), "t": month_number(base["yyyymm"].to_numpy().astype(np.int64)),
                         "volume": -base["DolVol"].to_numpy(), "row": np.arange(len(base))}).sort_values("t")
    last = int(file["t"].max())
    final = file[file["t"] > last - 12].groupby("permno")["edge"].median()
    got = pd.merge_asof(want, file, on="t", by="permno", tolerance=12)
    got["edge"] = got["edge"].where(got["t"] <= last, got["permno"].map(final))
    got["tenth"] = got.groupby("t")["volume"].rank(pct=True).fillna(0).mul(10).clip(upper=9.999).astype(int)
    typical = got[got["t"] <= last].groupby(["t", "tenth"])["edge"].median()
    recent = got[(got["t"] > last - 12) & (got["t"] <= last)].groupby("tenth")["edge"].median()
    fill = pd.Series(typical.reindex(pd.MultiIndex.from_frame(got[["t", "tenth"]])).to_numpy(), got.index).fillna(got["tenth"].map(recent))
    print(f"EDGE file ends {last // 12}-{last % 12 + 1:02d}; share of stock-months filled from their volume tenth: {got['edge'].isna().mean():.3f}")
    out = np.empty(len(base), np.float32)
    out[got["row"].to_numpy()] = got["edge"].fillna(fill).to_numpy()
    if not np.isfinite(out).all():
        raise ValueError("some stock-months have no EDGE spread")
    return out


def build_edge(universe: str) -> None:
    np.save(CACHE / f"edge_{universe}.npy", edge_spreads(stock_months(universe)[2]))


def build(universe: str) -> None:
    """Write the leg table of one universe ('all' or 'me20') to data/cache."""
    CACHE.mkdir(parents=True, exist_ok=True)
    source, rows, base = stock_months(universe)
    month = month_number(base["yyyymm"].to_numpy().astype(np.int64))
    _, stock = np.unique(base["permno"].to_numpy(), return_inverse=True)
    starts = np.append(np.flatnonzero(np.diff(month, prepend=-1)), len(month))
    spread = base["BidAskSpread"].abs().groupby(base["yyyymm"]).transform(lambda x: x.fillna(x.median())).to_numpy()

    doc = pd.read_csv(RAW / "SignalDoc.csv").set_index("Acronym")
    names = [n for n in source.schema_arrow.names if n in doc.index and doc.loc[n, "Cat.Signal"] == "Predictor"]
    legs = np.lib.format.open_memmap(CACHE / f"legs_{universe}.npy", mode="w+", dtype=np.int8, shape=(len(names), len(rows)))
    for j, name in enumerate(names):
        x = source.read(columns=[name]).column(0).to_numpy(zero_copy_only=False).astype(np.float32)[rows]
        info = doc.loc[name]
        q = info["LS Quantile"] if 0 < info["LS Quantile"] < 0.5 else DEFAULT_QUANTILE
        period = int(info["Portfolio Period"]) if info["Portfolio Period"] > 0 else 1
        start = int(info["Start Month"]) if info["Start Month"] > 0 else 6
        legs[j] = hold(leg_rows(x, month, starts, q), stock, month, period, start, stock.max() + 1)
    legs.flush()
    np.savez(CACHE / f"rows_{universe}.npz", stock=stock.astype(np.int32), starts=starts, spread=spread.astype(np.float32),
             months=base["yyyymm"].to_numpy()[starts[:-1]])
    (CACHE / f"names_{universe}.json").write_text(json.dumps(names))


@dataclass(frozen=True)
class Market:
    names: list[str]
    legs: np.ndarray
    stock: np.ndarray
    starts: np.ndarray
    spread: np.ndarray
    months: np.ndarray
    edge: np.ndarray | None = None

    def paid(self, t: int, case: str) -> np.ndarray:
        """Spread of every stock in month number t."""
        a, b = self.starts[t], self.starts[t + 1]
        if case.startswith("flat"):
            return np.full(b - a, 2e-4 * float(case[4:]))
        if case == "edge":
            if self.edge is None:
                raise FileNotFoundError("no EDGE spreads: run scripts/build_costs.py edge")
            return np.maximum(self.edge[a:b], FLOOR)
        return true_spread(self.spread[a:b], int(self.months[t]), case)


@lru_cache
def market(universe: str) -> Market:
    if not (CACHE / f"names_{universe}.json").exists():
        build(universe)
    z = np.load(CACHE / f"rows_{universe}.npz")
    return Market(json.loads((CACHE / f"names_{universe}.json").read_text()), np.load(CACHE / f"legs_{universe}.npy", mmap_mode="r"),
                  z["stock"], z["starts"], z["spread"], z["months"],
                  np.load(CACHE / f"edge_{universe}.npy") if (CACHE / f"edge_{universe}.npy").exists() else None)


def leg_weights(block: np.ndarray) -> np.ndarray:
    """Equal weights in each leg: +1 in total for the long one, -1 for the short one. Predictors x stocks."""
    long, short = block > 0, block < 0
    return long / np.maximum(long.sum(axis=1, keepdims=True), 1) - short / np.maximum(short.sum(axis=1, keepdims=True), 1)


def has_legs(row: np.ndarray) -> bool:
    return bool((row > 0).any() and (row < 0).any())


def true_spread(spread: np.ndarray, yyyymm: int, case: str) -> np.ndarray:
    return np.maximum(spread - (BIAS[case] if yyyymm >= BIAS_FROM else 0.0), FLOOR)


def monthly_costs(universe: str, weights: dict[int, pd.DataFrame], case: str = "main") -> pd.DataFrame:
    """Cost per month of each strategy. `weights[year]` is predictors x strategies in dollars, held in that year.

    The position for a month is set at the end of the month before, so the cost falls in the month it is held.
    """
    m = market(universe)
    size = int(m.stock.max()) + 1
    years = sorted(weights)
    columns = weights[years[0]].columns
    before, rows, index = np.zeros((size, len(columns))), [], []
    place = {n: j for j, n in enumerate(m.names)}
    for t, yyyymm in enumerate(m.months):
        held = pd.Period(f"{yyyymm // 100}-{yyyymm % 100:02d}", "M") + 1
        if held.year not in weights:
            continue
        w = weights[held.year]
        a, b = m.starts[t], m.starts[t + 1]
        spread = m.paid(t, case)
        inside = [n for n in w.index if n in place]
        block = np.asarray(m.legs[[place[n] for n in inside], a:b], dtype=np.float32)
        share = leg_weights(block)
        after = np.zeros_like(before)
        after[m.stock[a:b]] = share.T @ w.loc[inside].to_numpy()
        half = np.full(size, np.median(spread) / 2)
        half[m.stock[a:b]] = spread / 2
        cost = half @ np.abs(after - before)
        empty = [n for n, row in zip(inside, block) if not has_legs(row)] + [n for n in w.index if n not in place]
        for name in empty:
            cost = cost + np.abs(w.loc[name].to_numpy()) * 2 * SPECIAL.get(name, TYPICAL) * np.mean(spread)
        rows.append(cost)
        index.append(held)
        before = after
    return pd.DataFrame(rows, pd.PeriodIndex(index, freq="M", name="month"), columns)


def one_by_one(universe: str, case: str, first: int, last: int) -> pd.DataFrame:
    """Turnover of a leg and spread paid for every predictor on its own, averaged over the months."""
    m = market(universe)
    size, before, turn, paid, n = int(m.stock.max()) + 1, None, 0.0, 0.0, 0
    for t, yyyymm in enumerate(m.months):
        if not first <= yyyymm <= last:
            continue
        a, b = m.starts[t], m.starts[t + 1]
        block = np.asarray(m.legs[:, a:b], dtype=np.float32)
        after = np.zeros((size, len(m.names)), np.float32)
        after[m.stock[a:b]] = leg_weights(block).T
        if before is not None:
            half = np.full(size, 0.0)
            half[m.stock[a:b]] = m.paid(t, case)
            change = np.abs(after - before)
            turn, paid, n = turn + change.sum(0) / 4, paid + half @ change / 2, n + 1
        before = after
    return pd.DataFrame({"turnover": turn / n, "cost": paid / n}, index=m.names)
