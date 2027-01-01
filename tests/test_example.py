"""The real case of the example, and the card: its lines of code and its numbers."""
import html
import re
from pathlib import Path

import numpy as np
import pytest

from evidence.costaware import solve

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def case() -> dict[str, np.ndarray]:
    with np.load(ROOT / "examples" / "one_decision.npz") as stored:
        return {k: stored[k].astype(float) for k in ("premium", "risk", "trades", "half_spread")}


def value(w: np.ndarray, case: dict[str, np.ndarray]) -> float:
    """What our way makes large."""
    return case["premium"] @ w - w @ case["risk"] @ w / 2 - case["half_spread"] @ abs(case["trades"] @ w)


def test_planning_beats_ignoring_the_costs(case):
    usual = np.linalg.solve(case["risk"], case["premium"])
    planned = solve(case["risk"], case["premium"], case["trades"], case["half_spread"]).weights
    assert value(planned, case) > value(usual, case)
    assert abs(case["trades"] @ planned) @ case["half_spread"] < abs(case["trades"] @ usual) @ case["half_spread"]


def test_no_nearby_portfolio_is_better_than_the_stated_gap(case):
    found = solve(case["risk"], case["premium"], case["trades"], case["half_spread"])
    rng = np.random.default_rng(0)
    best = max(value(found.weights + rng.normal(0, size, len(found.weights)), case) for size in (1e-4, 1e-3, 1e-2) for _ in range(20))
    assert best <= value(found.weights, case) + found.gap


def test_the_code_on_the_card_gives_the_answer_of_the_solver(case):
    card = (ROOT / "docs" / "draw" / "card.html").read_text(encoding="utf-8")
    lines = html.unescape(re.sub(r"<[^>]+>", "", re.search(r"<pre>(.*?)</pre>", card, re.S)[1]))
    names = {"solve": np.linalg.solve, "sqrt": np.sqrt, "R": case["risk"], "m": case["premium"], "A": case["trades"], "h": case["half_spread"], "tiny": 1e-12}
    exec(lines, names)
    found = solve(case["risk"], case["premium"], case["trades"], case["half_spread"])
    assert value(names["w"], case) == pytest.approx(-found.objective, abs=2 * found.gap)


def test_every_result_on_the_card_is_read_from_the_results():
    """Typed by hand are only the number of the project, the one dollar, the test years, the level of risk and of the ranges, and the year of a source."""
    card = (ROOT / "docs" / "draw" / "card.html").read_text(encoding="utf-8")
    words = re.sub(r"<pre>.*?</pre>|<tex>.*?</tex>|\[\[.*?\]\]|<[^>]+>", " ", card, flags=re.S)
    assert set(re.findall(r"\d[\d.]*", html.unescape(words))) == {"02", "1", "20", "95", "10", "2006", "2025", "2020"}
