"""Fill README.md and the pages in docs/ from the templates in docs/templates/ and the numbers in results/.

A template writes [[key]] or [[key:.2f]]. An unknown key stops the program. All keys go to results/numbers.json.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS, DOCS = ROOT / "results", ROOT / "docs" / "templates"
TARGETS = {"README.md": "README.md", "docs/DETAILS.md": "docs/DETAILS.md", "docs/STUDY.md": "docs/STUDY.md", "docs/REPORT.md": "docs/REPORT.md", "GUIDE_TH.md": "GUIDE_TH.md"}


def flatten(value, prefix: str) -> dict[str, object]:
    if isinstance(value, dict):
        return {k: v for name, inner in value.items() for k, v in flatten(inner, f"{prefix}/{name}").items()}
    if isinstance(value, list):
        return {k: v for i, inner in enumerate(value) for k, v in flatten(inner, f"{prefix}/{i}").items()}
    return {prefix: value}


def numbers() -> dict[str, object]:
    out: dict[str, object] = {}
    for path in sorted(RESULTS.glob("*.json")):
        if path.name != "numbers.json":
            out |= flatten(json.loads(path.read_text()), path.stem)
    for path in sorted([*RESULTS.glob("table_*.csv"), *RESULTS.glob("utility_*.csv"), *RESULTS.glob("direction_table_*.csv")]):
        out |= flatten(pd.read_csv(path, index_col=0).to_dict("index"), path.stem)
    for path in sorted(RESULTS.glob("power_*.csv")):
        out |= flatten(power(path), path.stem)
    return out


def power(path: Path) -> dict:
    frame = pd.read_csv(path)
    if path.stem.startswith("power_worth"):
        by = frame.groupby("world")
        return {w: {"rejected": int((g.lr_publication > 9).sum()), "worlds": len(g), "worth_low": g.worth.quantile(0.05), "worth_high": g.worth.quantile(0.95),
                    "worth_true": g.true_worth.iloc[0]} for w, g in by}
    if path.stem == "power_costs":
        return {w: {"aware_gain": (g.par - g.par_blind).mean(), "priced_gain": g.gap.mean(), "power_5a": (g.p_aware_over_blind <= 0.05).mean(),
                    "power_5b": (g.p_gap <= 0.05).mean(), "power_4": (g.p_zero <= 0.05).mean()} for w, g in frame.groupby("world")}
    return {}


def fill(text: str, known: dict[str, object]) -> str:
    def one(match: re.Match) -> str:
        key, spec = re.fullmatch(r"(.+?)(?::(\.\d+[f%]))?", match.group(1)).groups()
        if key not in known:
            raise SystemExit(f"no number for [[{key}]]")
        return format(known[key], spec).replace("-", "\u2212") if spec else str(known[key])
    return re.sub(r"\[\[([^\]]+)\]\]", one, text)


def main() -> None:
    known = numbers()
    (RESULTS / "numbers.json").write_text(json.dumps(known, indent=0, default=float))
    for source, target in TARGETS.items():
        if (DOCS / source).exists():
            (ROOT / target).write_text(fill((DOCS / source).read_text(encoding="utf8"), known), encoding="utf8", newline="\n")
            print(target)


if __name__ == "__main__":
    main()
