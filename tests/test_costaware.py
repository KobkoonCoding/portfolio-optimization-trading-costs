import numpy as np
import pytest
from scipy.optimize import minimize

from evidence.costaware import solve


@pytest.fixture
def problem():
    rng = np.random.default_rng(0)
    root = rng.normal(size=(6, 6))
    return root @ root.T / 6 + np.eye(6), rng.normal(0, 0.3, 6), rng.normal(size=(40, 6)), np.full(40, 0.004)


def objective(w, risk, premium, rows, half):
    return 0.5 * w @ risk @ w - premium @ w + half @ np.abs(rows @ w)


def test_solution_is_as_good_as_a_general_solver_and_inside_its_certificate(problem):
    s = solve(*problem)
    other = min((minimize(objective, s.weights + d, args=problem, method="Nelder-Mead",
                          options={"maxiter": 40000, "maxfev": 40000, "xatol": 1e-10, "fatol": 1e-13}).fun for d in (0.0, 0.05)))
    assert objective(s.weights, *problem) == pytest.approx(s.objective)
    assert s.objective - other <= s.gap + 1e-10
    assert 0 <= s.gap < 1e-2 * abs(s.objective)


def test_one_predictor_is_soft_thresholding():
    """min r w^2/2 - m w + h|w| has the solution sign(m) max(|m| - h, 0) / r.

    f is strongly convex with constant r, so a certified gap g puts w within sqrt(2 g / r) of it.
    """
    for m, h in ((0.3, 0.1), (-0.3, 0.1), (0.05, 0.1)):
        s = solve(np.array([[2.0]]), np.array([m]), np.array([[1.0]]), np.array([h]))
        assert abs(s.weights[0] - np.sign(m) * max(abs(m) - h, 0) / 2) <= np.sqrt(2 * s.gap / 2) + 1e-12
        assert s.gap < 1e-3 * m**2


def test_free_trading_gives_the_usual_weights(problem):
    risk, premium, rows, half = problem
    np.testing.assert_allclose(solve(risk, premium, rows, half * 1e-12).weights, np.linalg.solve(risk, premium), rtol=1e-6)
