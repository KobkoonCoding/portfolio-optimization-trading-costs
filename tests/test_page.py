import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "draw"))
import main_picture  # noqa: E402
import page_numbers as page  # noqa: E402
import plate  # noqa: E402


@pytest.fixture
def returns() -> pd.Series:
    return pd.Series(np.random.default_rng(0).normal(0.3, 1.0, 240))


def test_charging_no_share_of_the_costs_is_free_trading(returns):
    assert np.allclose(page.dollars(returns, returns.abs(), share=0.0), page.dollars(returns, 0 * returns))


def test_the_size_of_a_portfolio_does_not_change_the_picture(returns):
    cost = returns.abs() / 10
    assert np.allclose(page.dollars(returns, cost), page.dollars(7 * returns, 7 * cost))


def test_gains_vary_by_the_stated_risk(returns):
    path = page.dollars(returns, 0 * returns)
    monthly = path / path.shift(fill_value=1.0) - 1
    assert monthly.std(ddof=1) * np.sqrt(12) == pytest.approx(page.RISK)


def test_the_slide_ends_at_the_two_portfolios_it_connects():
    free, charged = page.slide(np.array([0.0, 1.0]))[:, -1]
    ends = page.paths()
    assert (free, charged) == pytest.approx((ends["paper"].iloc[-1], ends["usual"].iloc[-1]))


def test_stored_page_agrees_with_the_result_tables():
    stored = json.loads((page.RESULTS / "page.json").read_text())
    table = pd.read_csv(page.RESULTS / "table_study_me20.csv", index_col=0)
    assert stored["gain"][page.OURS]["net"] == pytest.approx(10 * table.loc[page.OURS, "sharpe_net_main"])
    assert sum(stored["parts"].values()) == pytest.approx(stored["usual_test"] - stored["realistic_test"])
    assert stored["gain"][page.USUAL]["net"] == pytest.approx(stored["realistic_test"], abs=0.02)


@pytest.mark.parametrize("words", [{"size": plate.SMALLEST - 1}, {"color": "#777777"}, {"color": plate.CONTRAST}])
def test_charts_refuse_words_that_are_hard_to_read(words):
    with pytest.raises(ValueError):
        plate.write(plate.plate("A title"), 0, 0, "words", **words)


def test_the_moving_picture_is_short_and_begins_and_ends_with_the_whole_result():
    moments = main_picture.story()
    assert 6000 <= sum(wait for _, wait in moments) <= 14000
    assert moments[0][0] == moments[-1][0] == main_picture.WHOLE
