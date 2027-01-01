"""Information sets: nothing after the decision, nothing before publication, test years only on request."""
import numpy as np
import pandas as pd
import pytest

from evidence import data
from evidence.backtest import walk
from evidence.data import DEV_END, Panel, evidence_masks
from evidence.investor import look


def make_panel(first: str) -> Panel:
    rng = np.random.default_rng(0)
    months = pd.period_range(first, "1999-12", freq="M", name="month")
    returns = pd.DataFrame(rng.normal(0.004, 0.03, (len(months), 6)), months, list("ABCDEF"))
    meta = pd.DataFrame({"published": [1980, 1985, 1988, 1990, 1992, 1997], "start": 1970, "end": 1979}, index=list("ABCDEF"))
    return Panel(returns, meta)


@pytest.fixture
def panel():
    return make_panel("1970-01")


def test_a_predictor_is_unknown_until_the_january_after_its_publication_year(panel):
    assert look(panel, 1989).names == ["A", "B", "C"]
    assert look(panel, 1990).names == ["A", "B", "C", "D"]
    assert look(panel, 1989, hindsight=True).names == list("ABCDEF")


def test_every_month_is_backtest_or_live_never_both(panel):
    pre, live = evidence_masks(panel)
    assert not (pre & live).any() and (pre | live).all()
    assert live[:, 0].sum() == 12 * 19


def test_changing_the_future_does_not_change_any_earlier_decision(panel):
    names = ("equal", "KNS", "KNS 10y", "momentum", "par", "priced", "live only", "drift")
    before = walk(panel, 1990, 1996, names)
    changed = panel.returns.copy()
    changed.loc["1994-01":] = np.random.default_rng(1).normal(0, 0.1, changed.loc["1994-01":].shape)
    after = walk(Panel(changed, panel.meta), 1990, 1996, names)
    for year in range(1990, 1995):
        pd.testing.assert_frame_equal(before.positions[year], after.positions[year])
    assert not before.positions[1996].equals(after.positions[1996])


def test_learned_models_do_not_see_the_future_either():
    from evidence import learned

    k = look(make_panel("1950-01"), 1996)
    x, y = learned.features(k)
    assert np.isnan(y[-12:]).all()
    t = 200
    np.testing.assert_allclose(y[t], k.scaled[t + 1 : t + 13].mean(axis=0))
    np.testing.assert_allclose(x[t, :, 3], k.scaled[t - 11 : t + 1].mean(axis=0) * np.sqrt(12))
    _, _, train, valid, good, _ = learned._split(k)
    last_train, first_valid = np.flatnonzero(train.any(1)).max(), np.flatnonzero(valid.any(1)).min()
    assert last_train + 12 < first_valid + 1 and np.flatnonzero(good.any(1)).max() + 12 <= len(y) - 1


def test_the_test_years_are_returned_only_on_request(monkeypatch):
    months = pd.period_range("2004-01", "2007-12", freq="M", name="month")
    monkeypatch.setattr(data, "_all_months", lambda name, vintage: pd.DataFrame({"Accruals": 0.01}, months))
    monkeypatch.setattr(data, "signal_doc", lambda: pd.DataFrame({"kind": "Predictor", "published": 1996, "start": 1962, "end": 1991, "cat": "x"}, index=["Accruals"]))
    assert data.load("op").returns.index[-1] == DEV_END
    assert data.load("op", test_years=True).returns.index[-1] == months[-1]
