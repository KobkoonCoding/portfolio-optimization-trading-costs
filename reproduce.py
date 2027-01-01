"""Rebuild the numbers, pictures and texts.

  python reproduce.py table         seconds: the results table of the front page from the stored monthly returns
  python reproduce.py quick         minutes: the tests, then every table, chart and text from the stored runs
  python reproduce.py download legs the raw data (about 2 GB) and the trades of every signal
  python reproduce.py study         one step again from the raw data; the names of all steps are below
  python reproduce.py full          everything from nothing, about 4 hours on 4 cores
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = {
    "download": ["scripts/download.py", "--signals"],
    "data-size": ["scripts/data_size.py"],
    "tests": ["-m", "pytest", "-q"],
    "legs": ["scripts/build_costs.py", "me20", "all"],
    "reproduce": ["scripts/reproduce_published.py"],
    "power-worth": ["scripts/power.py", "worth", "--seeds", "40"],
    "power-invest": ["scripts/power.py", "invest", "--seeds", "40"],
    "power-scale": ["scripts/power.py", "scale", "--seeds", "40"],
    "power-worth-extra": ["scripts/power.py", "worth", "--seeds", "40", "--worlds", "weak 0.9", "weak 0.8", "sample end", "sample end and calendar", "--tag", "_extra"],
    "power-rows": ["scripts/power_rows.py"],
    "power-costs": ["scripts/power.py", "costs", "--seeds", "20", "--worlds", "none", "publication", "calendar", "both", "--tag", "_rebuilt"],
    "dev": ["scripts/run_study.py", "dev"],
    "study": ["scripts/run_study.py", "study"],
    "learned": ["scripts/run_study.py", "learned", "me20", "op"],
    "bill": ["scripts/run_study.py", "bill", "me20", "op"],
    "ledger": ["scripts/run_study.py", "ledger"],
    "replay": ["scripts/run_study.py", "replay"],
    "publication": ["scripts/publication.py", "--draws", "200"],
    "robustness": ["scripts/robustness.py"],
    **{f"flat{c}": ["scripts/flat_costs.py", "run", f"flat{c}", "me20"] for c in (10, 20, 30, 40)},
    "spillover": ["scripts/spillover.py"],
    "followups": ["scripts/followups.py"],
    "second-market-data": ["scripts/second_market.py", "download"],
    "second-market": ["scripts/second_market.py"],
    "practical": ["scripts/practical.py"],
    "learned-aware": ["scripts/learned_aware.py"],
    "claims-dev": ["scripts/claims.py", "dev"],
    "claims": ["scripts/claims.py"],
    "results-table": ["scripts/results_table.py"],
    "figures": ["scripts/figures.py"],
    "front-page": ["docs/draw/front_page.py"],
    "documents": ["scripts/write_docs.py"],
}
SHORT = {"quick": ("tests", "claims", "figures", "front-page", "documents"), "table": ("results-table",), "full": tuple(STEPS)}


def main() -> None:
    wanted = [step for word in sys.argv[1:] for step in SHORT.get(word, (word,))]
    unknown = [step for step in wanted if step not in STEPS]
    if unknown or not wanted:
        raise SystemExit(f"{__doc__}\nSteps: {', '.join(STEPS)}" + (f"\n\nUnknown: {', '.join(unknown)}" if unknown else ""))
    for step in wanted:
        begin = time.time()
        print(f"== {step}", flush=True)
        subprocess.run([sys.executable, *STEPS[step]], cwd=ROOT, check=True)
        print(f"== {step} done in {(time.time() - begin) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
