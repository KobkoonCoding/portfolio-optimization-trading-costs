# The mathematics, with proofs

Notation: C is the correlation matrix of the N predictors (positive definite), K = CC/s with s = mean(diag(CC)), nu >= 0, and R = C + nu I the noise of one month in the model. All returns are in units of their own standard deviation.

## 1. Par is the ridge of Kozak, Nagel and Santosh

**Proposition 1.** Let every predictor have all T months, b = 1, tau = sigma = 0 and nu = 0. Then the weights C⁻¹E[m | data] equal (C + gI)⁻¹ x̄, where x̄ is the vector of past means and g = s/(T kappa²).

*Proof.* m ~ N(0, kappa²K), and x̄ = m + e with e ~ N(0, C/T), wherever the split between backtest and live months falls, because the model gives both the same premium. (x̄ is sufficient for m in the monthly data and is a function of the window averages, so conditioning on the averages is the same as conditioning on x̄.) So E[m | x̄] = kappa²K(kappa²K + C/T)⁻¹ x̄. Put a = kappa²/s. Then kappa²K = aCC, and aCC(aCC + C/T)⁻¹ = aCC[C(aC + I/T)]⁻¹ = aCC(aC + I/T)⁻¹C⁻¹. All factors are functions of C and commute, so this equals aC(aC + I/T)⁻¹ = C(C + I/(aT))⁻¹. Multiply by C⁻¹ from the left. ∎

`tests/test_model.py::test_par_is_the_ridge_of_kozak_nagel_santosh` checks it numerically.

## 2. The worth of a backtest month

One predictor with K_ii = 1. m ~ N(0, kappa²), theta = bm + u with u ~ N(0, tau²) independent of m. A backtest of T months gives p = m + e, Var(e) = r = (1 + nu)/T. M live months give L = theta + e', Var(e') = (1 + nu)/M.

**Proposition 2.** Let S = b²kappa² + tau² > 0 and V = tau² + b²kappa² r/(kappa² + r). The two kinds of evidence leave the same posterior variance of theta exactly when M = (1 + nu)(1/V - 1/S). The worth of one backtest month is W = M/T. If tau = 0 and b ≠ 0, then W = 1/b².

*Proof.* Given p, Var(m | p) = kappa² r/(kappa² + r) and u is independent of p, so Var(theta | p) = b² Var(m | p) + tau² = V. Given L, the precision of theta is 1/S + M/(1 + nu). Setting 1/V equal to it gives M. With tau = 0: 1/V - 1/S = (1/b²)[(kappa² + r)/(kappa² r) - 1/kappa²] = 1/(b² r) = T/(b²(1 + nu)), so M = T/b². ∎

**Corollary.** With b fixed, W falls strictly as tau grows, and TW stays below (1 + nu)/tau² for every T. *Proof.* Write A = b²kappa² r/(kappa² + r) and B = b²kappa² > A. Then 1/V - 1/S = 1/(tau² + A) - 1/(tau² + B) = (B - A)/((tau² + A)(tau² + B)), which falls in tau². It is also below 1/(tau² + A) < 1/tau². ∎ So with unequal decay no backtest, however long, is worth more than (1 + nu)/tau² live months.

## 3. A common haircut does not change what to hold

**Proposition 3.** Let tau = sigma = 0 and let b > 0 be known. (a) If there are no live months yet, the weights are b times the par weights computed from the same data. (b) In general the premium forecast is b E[m | p, L]. The haircut then changes the direction of the weights only through the relative weight of the two kinds of evidence, not through the forecast itself.

*Proof.* theta = bm, so E[theta | data] = b E[m | data], and the weights are linear in the forecast. In (a) the data are p only, whose law does not depend on b, so E[m | p] is the par forecast. In (b) b enters E[m | p, L] only through L = bm + e. ∎

A common factor b matters for how much to hold, not for what to hold.

## 4. Utility splits into direction and scale

**Proposition 4.** For a return x with E[x²] > 0 let U(a) = E[ax - (ax)²/2]. Then U(1) = D - (1/2)E[x²](1 - a*)² with a* = E[x]/E[x²] and D = U(a*) = E[x]²/(2E[x²]). D does not change when x is multiplied by a positive constant, and D = q²/(2(1 + q²)), where q is the Sharpe ratio per period (population variance).

*Proof.* U is a quadratic with U'(a) = E[x] - aE[x²], so its maximum is at a* and U(a) = U(a*) - (1/2)E[x²](a - a*)². Put a = 1. For the last part divide E[x]² and E[x²] = Var(x) + E[x]² by Var(x). ∎

So a rule can gain in the first part only with a better Sharpe ratio, and in the second only with a better position size.

## 5. The portfolio that knows what trading costs

The cost-aware investor minimizes f(w) = w'Rw/2 - m'w + sum_k h_k |a_k'w|, where a_k'w is the trade in one stock in one month, summed over all predictors, and h_k > 0 is half its spread.

**Proposition 5.** (a) f has one minimizer w*. (b) For every y with |y_k| <= h_k, the number d(y) = -(m - A'y)'R⁻¹(m - A'y)/2 is a lower bound of f, so f(w) - d(y) bounds f(w) - f(w*). (c) |w - w*|² <= 2(f(w) - d(y))/lambda, where lambda is the smallest eigenvalue of R. (d) Let F(w) = w'Rw/2 - m'w + sum_k h_k sqrt((a_k'w)² + e²). The step w⁺ = (R + A' diag(h_k/s_k) A)⁻¹m with s_k = sqrt((a_k'w)² + e²) never increases F, and at the point it converges to, y_k = h_k a_k'w/s_k gives a gap of at most e sum_k h_k.

*Proof.* (a) f is a positive definite quadratic plus a convex function. (b) h_k|z| >= y_k z for |y_k| <= h_k, so f(w) >= w'Rw/2 - (m - A'y)'w, and the right side is smallest at w = R⁻¹(m - A'y), with value d(y). (c) f is strongly convex with constant lambda and 0 is a subgradient at w*, so f(w) - f(w*) >= lambda|w - w*|²/2. (d) The square root is concave: sqrt(z² + e²) <= (z² + e²)/(2s) + s/2 with equality at z = a_k'w. Replacing each term by this bound gives a quadratic that touches F at w and lies above it elsewhere; w⁺ is its minimizer, hence F(w⁺) <= F(w). At a fixed point Rw + A'y = m, so w = R⁻¹(m - A'y) and d(y) = -w'Rw/2. Then f(w) - d(y) = w'Rw - m'w + sum h_k|z_k| = sum h_k|z_k| - y'z, and h|z| - hz²/s = h|z|(s - |z|)/s <= h(s - |z|) <= he. ∎

The code stops when the gap is below 0.1% of the value the portfolio would have without costs, and reports the gap (`src/evidence/costaware.py`).

## 6. A common haircut acts through costs

**Proposition 6.** Let the forecast be b m with 0 < b <= 1. The portfolio that minimizes w'Rw/2 - b m'w + sum_k h_k|a_k'w| is b times the portfolio that minimizes v'Rv/2 - m'v + sum_k (h_k/b)|a_k'v|.

*Proof.* Put w = bv. The first objective becomes b²[v'Rv/2 - m'v + sum_k (h_k/b)|a_k'v|]. ∎

So with free trading the haircut changes only the size of the portfolio (Proposition 3), and with costs it changes what to hold in the same way as making every trade 1/b times dearer. Premia fall after publication; spreads do not fall because of it. So the price of the evidence can matter to an investor who pays for trades.

## 7. Estimation

The estimates of b, tau, c and nu are maximum likelihood on a grid, in a Gaussian model with one covariance shape. Their error rates are measured on synthetic worlds with fat-tailed noise ([protocol](PROTOCOL.md#error-rates-and-power)), and hold for worlds of that kind.
