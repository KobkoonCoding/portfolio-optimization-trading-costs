"""Error rates and power of the tests on synthetic worlds.

  python scripts/power.py worth --seeds 60      claim 1: size and power of the test on the worth
  python scripts/power.py invest --seeds 60     claims 2 and 4, and the choice of the priced model
  python scripts/power.py scale --seeds 60      claim 2: rescaling by the own live record, and its window
  python scripts/power.py costs --seeds 30      claim 5: does the haircut pay once trading costs money?

Worlds have the calendar, gaps, publication years and correlations of the development panel. Results go to
results/power_worth.csv, power_invest.csv, power_scale.csv and power_costs.csv.
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from evidence.data import Panel, evidence_masks, load  # noqa: E402
from evidence.evaluate import compare, direction, own_record, scale_loss, sharpe, utility  # noqa: E402
from evidence.investor import look, shrunk_correlation  # noqa: E402
from evidence.model import BOTH, CALENDAR, DRIFT, PAR, PUBLICATION, PUBLICATION_AND_CALENDAR, Averages, Prices, learn, total, worth  # noqa: E402
from evidence.worlds import EXTRA_WORLDS, WORLDS, simulate  # noqa: E402

FIVE = [w.name for w in WORLDS]
WORLDS = (*WORLDS, *EXTRA_WORLDS)
MODELS = {"par": PAR, "publication": PUBLICATION, "drift": DRIFT, "both": BOTH}
START = "1950-01"


def make(world_id: int, seed: int, size: int | None, pick: int | None = None) -> Panel:
    dev = load("me20")
    enough = np.flatnonzero((dev.returns.loc["1964":].notna().sum() >= 120).to_numpy())
    if size:
        enough = np.sort(np.random.default_rng(10_000 + (seed if pick is None else pick)).choice(enough, size, replace=False))
    dev = Panel(dev.returns.loc[START:].iloc[:, enough], dev.meta.iloc[enough])
    vol = dev.returns.std()
    corr = shrunk_correlation((dev.returns / vol).to_numpy())
    return simulate(dev, corr, vol.to_numpy(), WORLDS[world_id], seed)


def worth_task(task: tuple[int, int]) -> list[dict]:
    world_id, seed = task
    panel = make(world_id, seed, None)
    pre, live = evidence_masks(panel)
    scaled = (panel.returns / panel.returns.std()).to_numpy()
    data = Averages(scaled, pre, live, shrunk_correlation(scaled), panel.returns.index.get_loc(pd.Period("2006-01", "M")), False)
    free = learn(data, PUBLICATION_AND_CALENDAR)
    top, w = data.log_likelihood(free), WORLDS[world_id]
    truth = Prices(kappa=w.kappa, nu=0.0, b=w.b, tau=w.tau, c=w.c, tau_new=w.tau_new)
    without = {"publication": CALENDAR, "calendar": PUBLICATION, "unequal": (*PAR, "b", "c")}
    return [{"world": w.name, "seed": seed, "true_worth": worth(total(truth)), "worth": worth(total(free)), "b": free.b, "tau": free.tau,
             "c": free.c, "tau_new": free.tau_new, "kappa": free.kappa, "nu": free.nu}
            | {f"lr_{name}": 2 * (top - data.log_likelihood(learn(data, names))) for name, names in without.items()}]


def invest_task(task: tuple[int, int]) -> list[dict]:
    world_id, seed = task
    panel = make(world_id, seed, 100)
    state, made = {}, {m: ([], []) for m in MODELS}
    for year in range(1995, 2025, 2):
        k = look(panel, year)
        later = panel.returns.loc[f"{year + 1}-01":f"{min(year + 2, 2025)}-12", k.names].to_numpy() / k.vol
        for m, free in MODELS.items():
            state[m] = learn(k.averages, free, state.get(m))
            w = k.averages.forecast(state[m]).weights
            made[m][0].append(np.nansum(later * w, axis=1))
            made[m][1].append(np.full(len(later), np.sqrt(w @ k.corr @ w)))
    raw = {m: np.concatenate(r) for m, (r, _) in made.items()}
    flat = {m: raw[m] / np.concatenate(s) for m, (_, s) in made.items()}
    held = slice(120, None)
    size = [1.0 if t < 60 else np.clip(raw["par"][:t].mean() / np.mean(raw["par"][:t] ** 2), 0, 2) for t in range(len(raw["par"]))]
    raw["par, own record"], flat["par, own record"] = raw["par"] * np.repeat(size[::12], 12)[: len(size)], flat["par"]
    rows = []
    for m in raw:
        x, y = raw[m][held], flat[m][held]
        test = compare(y, flat["par"][held], sharpe, draws=499, seed=seed)
        zero = compare(y, np.zeros_like(y), lambda z, axis=-1: z.mean(axis=axis), draws=499, seed=seed)
        rows.append({"world": WORLDS[world_id].name, "seed": seed, "model": m, "utility": utility(x), "direction": direction(x),
                     "scale_loss": scale_loss(x), "sharpe": sharpe(y), "gap": test["gap"], "p_gap": test["p_greater"],
                     "p_zero": zero["p_greater"]})
    return rows


def scale_task(task: tuple[int, int]) -> list[dict]:
    """Par and priced, each held as decided and rescaled by its own record over several windows."""
    world_id, seed = task
    panel = make(world_id, seed, 100)
    state, raw = {}, {m: [] for m in ("par", "publication")}
    for year in range(1985, 2025, 2):
        k = look(panel, year)
        later = panel.returns.loc[f"{year + 1}-01":f"{min(year + 2, 2025)}-12", k.names].to_numpy() / k.vol
        for m in raw:
            state[m] = learn(k.averages, MODELS[m], state.get(m))
            raw[m].append(np.nansum(later * k.averages.forecast(state[m]).weights, axis=1))
    held, series = slice(240, None), {}
    for m, parts in raw.items():
        x = np.concatenate(parts)
        series[m] = x[held]
        for window in (60, 120, 240, None):
            series[f"{m}, own record {window or 'all'}"] = (x * own_record(x, window))[held]
    rows = []
    for name, x in series.items():
        test = {f"p_utility_over_{b}": compare(x, series[b], utility, draws=299, seed=seed)["p_greater"] for b in ("par", "publication")}
        rows.append({"world": WORLDS[world_id].name, "seed": seed, "model": name, "utility": utility(x), "direction": direction(x),
                     "scale_loss": scale_loss(x)} | test)
    return rows


def cost_rows(names: list[str]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Real trades and half spreads of the predictors, 24 months up to each decision. They contain no returns."""
    from evidence.costaware import trades
    from evidence.costs import market

    path = ROOT / "data" / "cache" / "power_rows.npz"
    if not path.exists():
        made = {}
        for year in range(1995, 2026, 2):
            rows, half = trades(market("me20"), names, np.ones(len(names)), year * 100 + 12)
            made[f"rows{year}"], made[f"half{year}"] = rows.astype(np.float32), half
        np.savez(path, **made)
    z = np.load(path)
    return {year: (z[f"rows{year}"], z[f"half{year}"]) for year in range(1995, 2026, 2)}


_ROWS: dict = {}
THIN = 3  # the decision sees every third stock at three times the cost; the bill is paid on all of them


def costs_task(task: tuple[int, int]) -> list[dict]:
    """Cost-aware par and priced investors in worlds with the real trading costs. Same 100 predictors in every world."""
    from evidence.costaware import solve

    world_id, seed = task
    panel = make(world_id, seed, 100, pick=0)
    if not _ROWS:
        _ROWS.update(cost_rows(list(panel.returns.columns)))
    place = {n: i for i, n in enumerate(panel.returns.columns)}
    state, net = {}, {m: [] for m in ("par", "publication", "par, blind")}
    for year in range(1995, 2025, 2):
        k = look(panel, year)
        later = panel.returns.loc[f"{year + 1}-01":f"{min(year + 2, 2025)}-12", k.names].to_numpy() / k.vol
        columns = [place[n] for n in k.names]
        rows, half = _ROWS[year]
        rows = rows[:, columns] / k.vol
        moved = np.flatnonzero(np.any(rows != 0, axis=1))[::THIN]
        ahead, ahead_half = _ROWS[year + 2]
        start = None
        for m in ("par", "publication"):
            state[m] = learn(k.averages, MODELS[m], state.get(m))
            f = k.averages.forecast(state[m])
            chosen = {m: solve(k.corr + state[m].nu * np.eye(len(k.names)), f.premium, rows[moved].astype(float), THIN * half[moved], start).weights}
            start = chosen[m]
            if m == "par":
                chosen["par, blind"] = f.weights
            for label, w in chosen.items():
                risk = np.sqrt(w @ k.corr @ w)
                w = w / risk if risk > 0 else w
                net[label].append(np.nansum(later * w, axis=1) - ahead_half @ np.abs(ahead[:, columns] @ (w / k.vol)))
    x = {m: np.concatenate(v)[120:] for m, v in net.items()}
    gap = compare(x["publication"], x["par"], sharpe, draws=499, seed=seed)
    blind = compare(x["par"], x["par, blind"], sharpe, draws=499, seed=seed)
    zero = compare(x["publication"], np.zeros(len(x["par"])), lambda z, axis=-1: z.mean(axis=axis), draws=499, seed=seed)
    return [{"world": WORLDS[world_id].name, "seed": seed, "par": sharpe(x["par"]), "priced": sharpe(x["publication"]), "par_blind": sharpe(x["par, blind"]),
             "gap": gap["gap"], "p_gap": gap["p_greater"], "p_aware_over_blind": blind["p_greater"], "p_zero": zero["p_greater"]}]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("worth", "invest", "scale", "costs"))
    parser.add_argument("--seeds", type=int, default=60)
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    parser.add_argument("--worlds", nargs="+", default=FIVE)
    parser.add_argument("--tag", default="")
    args = parser.parse_args()
    task = {"worth": worth_task, "invest": invest_task, "scale": scale_task, "costs": costs_task}[args.what]
    tasks = [(w, s) for s in range(args.seeds) for w in range(len(WORLDS)) if WORLDS[w].name in args.worlds]
    out = ROOT / "results" / f"power_{args.what}{args.tag}.csv"
    out.parent.mkdir(exist_ok=True)
    rows: list[dict] = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, part in enumerate(pool.map(task, tasks), 1):
            rows += part
            if i % 10 == 0 or i == len(tasks):
                pd.DataFrame(rows).to_csv(out, index=False, float_format="%.6g")
                print(i, "of", len(tasks), flush=True)


if __name__ == "__main__":
    main()
