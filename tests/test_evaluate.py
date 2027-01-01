import numpy as np
import pytest

from evidence.evaluate import compare, direction, holm, resample, scale_loss, sharpe, utility


def test_sharpe_ratio_is_per_year_of_twelve_months():
    """1% a month with a sample deviation of 2% is 0.5 a month and sqrt(3) a year."""
    x = np.tile([0.01 - 0.02, 0.01 + 0.02], 60)
    x = 0.01 + (x - 0.01) * 0.02 / x.std(ddof=1)
    assert sharpe(x) == pytest.approx(3**0.5)
    assert sharpe(np.stack([x, 2 * x])) == pytest.approx([3**0.5] * 2)


def test_split_of_utility_is_exact_and_each_part_sees_only_its_side():
    x = np.random.default_rng(1).normal(0.1, 0.9, 400)
    assert utility(x) == pytest.approx(direction(x) - scale_loss(x))
    assert direction(3 * x) == pytest.approx(direction(x))
    best = x.mean() / np.mean(x**2)
    assert scale_loss(best * x) == pytest.approx(0, abs=1e-12)
    assert scale_loss(2 * x) > 0


def test_blocks_keep_neighbors_together():
    rows = resample(200, 300, seed=2)
    assert np.mean(np.diff(rows, axis=1) % 200 == 1) == pytest.approx(1 - 1 / 6, abs=0.02)


def test_equal_strategies_are_rejected_at_about_the_stated_rate():
    rng, reject = np.random.default_rng(3), 0
    for s in range(300):
        both = rng.normal(size=240)
        x, y = 0.05 + both + rng.normal(size=240), 0.05 + both + rng.normal(size=240)
        reject += compare(x, y, sharpe, draws=299, seed=s)["p_greater"] <= 0.05
    assert 0.02 <= reject / 300 <= 0.09


def test_holm():
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_shapley_adds_up_and_ignores_a_dummy():
    from itertools import chain, combinations

    from evidence.evaluate import shapley

    players = ("a", "b", "dummy")
    subsets = chain.from_iterable(combinations(players, r) for r in range(4))
    value = {frozenset(s): 2.0 * ("a" in s) + 1.0 * ("b" in s) + 3.0 * ({"a", "b"} <= set(s)) for s in subsets}
    assert shapley(value, players) == pytest.approx({"a": 3.5, "b": 2.5, "dummy": 0.0})


def test_deflated_sharpe_matches_the_published_example():
    """Bailey and Lopez de Prado (2014): SR 2.5 a year, 1250 days, 100 trials with variance 1/2, skew -3, kurtosis 10: 0.9004."""
    from scipy.stats import norm

    sr, months, n, euler = 2.5 / np.sqrt(250), 1250, 100, 0.5772156649015329
    lucky = np.sqrt(0.5 / 250) * ((1 - euler) * norm.ppf(1 - 1 / n) + euler * norm.ppf(1 - 1 / (n * np.e)))
    value = norm.cdf((sr - lucky) * np.sqrt(months - 1) / np.sqrt(1 + 3 * sr + (10 - 1) / 4 * sr**2))
    assert value == pytest.approx(0.9004, abs=1e-3)

    from evidence.evaluate import deflated_sharpe
    x = np.random.default_rng(0).normal(0.1, 1, 5000)
    trials = np.array([0.02, 0.05, 0.1])
    lucky3 = trials.std(ddof=1) * ((1 - euler) * norm.ppf(2 / 3) + euler * norm.ppf(1 - 1 / (3 * np.e)))
    s = x.mean() / x.std(ddof=1)
    assert deflated_sharpe(x, trials) == pytest.approx(norm.cdf((s - lucky3) * np.sqrt(4999) / np.sqrt(1 + s**2 / 2)), abs=0.01)
