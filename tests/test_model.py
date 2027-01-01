"""The model against a slow, independent build of the same Gaussian, month by month."""
import numpy as np
import pytest

from evidence.model import HORIZON, PUBLICATION, Averages, Prices, learn, worth

MONTHS, SIZE, BREAK = 90, 5, 60
CASES = [Prices(), Prices(b=0.5, tau=0.05), Prices(b=0.4, tau=0.03, sigma=0.1, half_life=24.0, nu=0.2),
         Prices(b=0.7, tau=0.04, c=0.3, tau_new=0.06, sigma=0.05, half_life=48.0), Prices(b=0.8, c=0.6, extra=0.5, tau=0.02)]


@pytest.fixture(scope="module")
def toy():
    rng = np.random.default_rng(4)
    load = rng.normal(size=(SIZE, 2)) * 0.6
    corr = load @ load.T + np.eye(SIZE)
    corr /= np.sqrt(np.outer(np.diag(corr), np.diag(corr)))
    scaled = rng.normal(0.1, 1.0, (MONTHS, SIZE))
    scaled[:20, 1] = np.nan
    seen = np.isfinite(scaled)
    live = seen & (np.arange(MONTHS)[:, None] >= np.array([30, 50, 70, 84, 200]))
    return scaled, seen & ~live, live, corr


def full_covariance(p, live, corr, new_from):
    """Covariance of every (month, predictor) return and of the next year's mean premium, entry by entry."""
    square = corr @ corr
    kernel = square / np.mean(np.diag(square))
    total = MONTHS + HORIZON
    is_live = np.vstack([live, np.ones((HORIZON, SIZE), bool)]).astype(float)
    is_new = np.repeat((np.arange(total) >= (new_from or 10**9)).astype(float)[:, None], SIZE, 1)
    premium = np.empty((total, SIZE, total, SIZE))
    for s in range(total):
        for t in range(total):
            for i in range(SIZE):
                for j in range(SIZE):
                    si, tj = (s, i), (t, j)
                    premium[s, i, t, j] = kernel[i, j] * (
                        p.kappa**2 * p.b ** (is_live[si] + is_live[tj]) * p.c ** (is_new[si] + is_new[tj]) * p.extra ** (is_live[si] * is_new[si] + is_live[tj] * is_new[tj])
                        + p.tau**2 * is_live[si] * is_live[tj] + p.tau_new**2 * is_new[si] * is_new[tj]
                        + p.sigma**2 * 0.5 ** (abs(s - t) / p.half_life))
    return premium


@pytest.mark.parametrize("p", CASES)
@pytest.mark.parametrize("new_from", [None, BREAK])
def test_forecast_and_likelihood_equal_brute_force(toy, p, new_from):
    scaled, pre, live, corr = toy
    data = Averages(scaled, pre, live, corr, new_from)
    premium = full_covariance(p, live, corr, new_from)
    past = premium[:MONTHS, :, :MONTHS, :].copy()
    for s in range(MONTHS):
        past[s, :, s, :] += corr + p.nu * np.eye(SIZE)
    pick = np.zeros((len(data.value), MONTHS, SIZE))
    for k, i in enumerate(data.owner):
        pick[k, :, i] = data.mask[:, k]
    flat = pick.reshape(len(pick), -1)
    cov = flat @ past.reshape(MONTHS * SIZE, -1) @ flat.T
    ahead = premium[MONTHS:, :, :MONTHS, :].mean(axis=0).reshape(SIZE, -1) @ flat.T
    solved = np.linalg.solve(cov, data.value)
    got = data.forecast(p)
    np.testing.assert_allclose(got.premium, ahead @ solved, atol=1e-8)
    np.testing.assert_allclose((corr + p.nu * np.eye(SIZE)) @ got.weights, got.premium, atol=1e-8)
    prior = premium[MONTHS:, :, MONTHS:, :].mean(axis=(0, 2))
    np.testing.assert_allclose(got.variance, np.diag(prior - ahead @ np.linalg.solve(cov, ahead.T)), atol=1e-8)
    log_likelihood = -0.5 * (data.value @ solved + np.linalg.slogdet(2 * np.pi * cov)[1])
    assert got.log_likelihood == pytest.approx(log_likelihood, abs=1e-5)


def test_par_is_the_ridge_of_kozak_nagel_santosh():
    """On a balanced panel with b = 1 and no decay the weights are (C + g I)^-1 of the past mean."""
    rng = np.random.default_rng(5)
    scaled = rng.normal(0.1, 1, (240, 6)) + rng.normal(size=(240, 1)) * 0.5
    corr = np.corrcoef(scaled.T)
    seen = np.ones_like(scaled, bool)
    data = Averages(scaled, seen, ~seen, corr, split_recent=False)
    kappa = 0.2
    ridge = data.scale / (240 * kappa**2)
    expected = np.linalg.solve(corr + ridge * np.eye(6), scaled.mean(axis=0))
    np.testing.assert_allclose(data.forecast(Prices(kappa=kappa, nu=0.0)).weights, expected, rtol=1e-6)


@pytest.mark.parametrize("b,tau,expected", [(1, 0, 480), (0.5, 0, 1920), (1, 0.02, 383), (1, 0.04, 230), (1, 0.08, 74), (0.5, 0.04, 294)])
def test_worth_at_six_known_points(b, tau, expected):
    assert 480 * worth(Prices(kappa=0.12, nu=0.0, b=b, tau=tau)) == pytest.approx(expected, abs=1)


def test_worth_equals_posterior_variances():
    """M live months must leave exactly the variance that T backtest months leave."""
    p, months = Prices(kappa=0.15, nu=0.1, b=0.6, tau=0.05), 360
    live_months = months * worth(p, months)
    prior, r = p.b**2 * p.kappa**2 + p.tau**2, 1 + p.nu
    after_live = prior - prior**2 / (prior + r / live_months)
    gain = p.b * p.kappa**2
    after_backtest = prior - gain**2 / (p.kappa**2 + r / months)
    assert after_live == pytest.approx(after_backtest)


def test_learning_never_moves_a_parameter_that_is_not_free():
    rng = np.random.default_rng(7)
    live = np.arange(300)[:, None] >= rng.integers(100, 200, 20)
    data = Averages(rng.normal(0.1, 1, (300, 20)), ~live, live, np.eye(20), new_from=150, split_recent=False)
    for free, fixed in ((("kappa", "nu", "c"), Prices(b=0.6)), (("kappa", "nu", "b", "c"), Prices(tau=0.0)), (("kappa",), Prices(b=0.5, tau=0.08))):
        p = learn(data, free, None, fixed)
        for name in ("kappa", "nu", "b", "tau", "c", "tau_new", "sigma", "extra"):
            assert name in free or getattr(p, name) == getattr(fixed, name)


def test_learning_finds_a_strong_decay():
    rng = np.random.default_rng(6)
    size, months = 80, 480
    live = np.arange(months)[:, None] >= rng.integers(200, 300, size)
    m = rng.normal(0, 0.25, size)
    scaled = m * np.where(live, 0.3, 1.0) + rng.normal(size=(months, size))
    p = learn(Averages(scaled, ~live, live, np.eye(size), split_recent=False), PUBLICATION)
    assert 0.125 <= p.b <= 0.5 and p.tau <= 0.04
