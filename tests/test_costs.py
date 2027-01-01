import numpy as np
import pandas as pd
import pytest

from evidence import costs
from evidence.costs import Market, hold, leg_rows, monthly_costs, true_spread


def test_legs_take_the_top_and_bottom_fifth_and_skip_missing_values():
    x = np.append(np.arange(100.0), np.nan)
    legs = leg_rows(x, np.zeros(101, int), np.array([0, 101]), 0.2)
    assert (legs[80:100] == 1).all() and (legs[:20] == -1).all() and legs[20:80].sum() == 0 and legs[100] == 0


def test_annual_portfolio_keeps_the_june_legs_until_next_june():
    month = np.repeat(np.arange(24000, 24024), 1)
    stock = np.zeros(24, int)
    legs = np.arange(24).astype(np.int8)
    held = hold(legs, stock, month, period=12, start_month=6, stocks=1)
    june = [i for i, m in enumerate(month) if m % 12 == 5]
    assert held[june[0]] == legs[june[0]] and (held[june[0]: june[0] + 12] == legs[june[0]]).all()
    assert held[june[1]] == legs[june[1]]


@pytest.fixture
def two_mirror_predictors(monkeypatch):
    """Four stocks. B is always the opposite of A, and both swap their legs every month."""
    a = np.array([[1, -1, 0, 0], [0, 0, 1, -1], [1, -1, 0, 0]], np.int8)
    legs = np.stack([a.ravel(), -a.ravel()])
    m = Market(["A", "B"], legs, np.tile(np.arange(4), 3).astype(np.int32), np.array([0, 4, 8, 12]),
               np.full(12, 0.0100), np.array([199912, 200001, 200002]))
    monkeypatch.setattr(costs, "market", lambda universe: m)


def test_opposite_trades_cancel_and_single_trades_pay_half_the_spread(two_mirror_predictors):
    w = {2000: pd.DataFrame({"only A": [1.0, 0.0], "A and B": [1.0, 1.0]}, index=["A", "B"])}
    paid = monthly_costs("toy", w)
    assert paid["A and B"].abs().max() == pytest.approx(0)
    # first month: buy 1, sell 1. Afterwards: close two positions and open two. Half the spread is 0.5%.
    np.testing.assert_allclose(paid["only A"], [0.01, 0.02, 0.02])


def test_spread_correction_applies_after_decimalization_only():
    s = np.array([0.0060, 0.0020])
    np.testing.assert_allclose(true_spread(s, 199912, "main"), s)
    np.testing.assert_allclose(true_spread(s, 201001, "main"), [0.0010, 0.0005])
    np.testing.assert_allclose(true_spread(s, 201001, "raw"), s)


def test_a_yes_no_signal_gets_both_legs():
    x = np.zeros(200)
    x[:7] = 1
    legs = leg_rows(x, np.zeros(200, int), np.array([0, 200]), 0.2)
    assert (legs[:7] == 1).all() and (legs[7:] == -1).all()


def test_the_decision_sees_half_the_spread_and_cancels_opposite_trades(two_mirror_predictors):
    """Each month A closes two positions of one dollar and opens two: four dollars traded at half of a 1% spread."""
    from evidence.costaware import trades
    rows, half = trades(costs.market("toy"), ["A", "B"], np.ones(2), 200002)
    assert half @ np.abs(rows @ [1.0, 0.0]) == pytest.approx(4 * 0.01 / 2)
    assert half @ np.abs(rows @ [1.0, 1.0]) == pytest.approx(0)


def test_a_predictor_without_legs_never_trades_for_free(monkeypatch):
    m = Market(["A"], np.zeros((1, 8), np.int8), np.tile(np.arange(4), 2).astype(np.int32), np.array([0, 4, 8]), np.full(8, 0.01), np.array([199912, 200001]))
    monkeypatch.setattr(costs, "market", lambda universe: m)
    paid = monthly_costs("toy", {2000: pd.DataFrame({"s": [1.0, 1.0]}, index=["A", "Price"])})
    np.testing.assert_allclose(paid["s"], 2 * (0.2 + 0.08) * 0.01)

    from evidence.costaware import trades
    rows, half = trades(m, ["A", "Price"], np.array([0.02, 0.04]), 200001)
    np.testing.assert_allclose(half @ np.abs(rows @ np.ones(2)), 2 * 0.2 * 0.01 / 0.02 + 2 * 0.08 * 0.01 / 0.04)


def test_edge_spreads_fill_gaps_from_the_past_and_from_similar_stocks(monkeypatch, tmp_path):
    """Own estimate, else the own latest within 12 months, else the volume tenth; after the file ends the own median."""
    (tmp_path / "edge").mkdir()
    rows = [(1, "2020-01-31", 0.010), (2, "2020-01-31", 0.030), (1, "2020-02-29", 0.012), (3, "2019-12-31", 0.020), (9, "2018-01-31", 0.5)]
    pd.DataFrame(rows, columns=["PERMNO", "DATE", "EDGE"]).to_csv(tmp_path / "edge" / "crsp.csv", index=False)
    monkeypatch.setattr(costs, "RAW", tmp_path)
    base = pd.DataFrame([(1, 202001, -5.0), (2, 202001, -5.0), (3, 202001, -5.0), (9, 202001, -5.0), (1, 202002, -5.0), (2, 202002, -5.0), (1, 202006, -5.0), (3, 202006, -5.0)],
                        columns=["permno", "yyyymm", "DolVol"])
    got = costs.edge_spreads(base)
    np.testing.assert_allclose(got[[0, 1, 2]], [0.010, 0.030, 0.020], rtol=1e-6)
    np.testing.assert_allclose(got[3], np.median([0.010, 0.030, 0.020]), rtol=1e-6)
    np.testing.assert_allclose(got[[4, 5]], [0.012, 0.030], rtol=1e-6)
    np.testing.assert_allclose(got[[6, 7]], [np.median([0.010, 0.012]), 0.020], rtol=1e-6)


def test_edge_case_pays_the_file_as_it_is():
    m = Market(["A"], np.zeros((1, 2), np.int8), np.arange(2, dtype=np.int32), np.array([0, 2]), np.full(2, 0.01), np.array([201001]), np.array([0.0002, 0.004]))
    np.testing.assert_allclose(m.paid(0, "edge"), [0.0005, 0.004])
    np.testing.assert_allclose(m.paid(0, "main"), [0.005, 0.005])
    np.testing.assert_allclose(m.paid(0, "flat10") / 2, [0.0010, 0.0010])
