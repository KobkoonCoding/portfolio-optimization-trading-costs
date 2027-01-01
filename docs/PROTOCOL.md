# Protocol: question, data, methods and claims

All results, including one line for each of the seven claims, are in [DETAILS.md](DETAILS.md#the-seven-claims). Proofs are in [THEORY.md](THEORY.md), sources in [SOURCES.md](SOURCES.md).

## Question

An investor who combines published return predictors holds two kinds of evidence: months from before publication (the backtest) and months from after it (live). Standard shrinkage estimators count both the same. How much of a backtest premium survives publication once the general fall of all premia is separated out? Could an investor have learned this in time, and did it pay? How much of the performance of combined predictors was open to an investor who pays for every trade?

Two quantities are kept apart. Let `b` be the share of the premium that survives, and `tau` the unequal part of the decay across predictors.

- The *haircut* is 1 - b.
- The *worth* W is the number of live months that leaves an investor as certain about a predictor's premium as one backtest month does. With prior size kappa, monthly noise 1 + nu and a backtest of T months: S = b²kappa² + tau², r = (1 + nu)/T, V = tau² + b²kappa² r/(kappa² + r), **W = (1 + nu)(1/V - 1/S)/T**.

W = 1 when nothing changes. W = 1/b² > 1 when all predictors lose the same share: a known haircut makes a backtest month worth more. Only unequal decay lowers W.

## Relation to earlier work

- McLean and Pontiff (2016), Meng and Chen (2026) and Chen and Welch (2026) measure average decay looking back. We estimate decay jointly across predictors with correlated noise, and measure the error rate of the test.
- Jensen, Kelly and Pedersen (2023) pool evidence from before and after publication in a hierarchical Bayesian model with one alpha for all months. Our model lets the premium change at publication and in the calendar, and asks what that does to a portfolio decided in real time.
- Gonçalves, Loudis and Ogden (2026) study one anomaly at a time in real time, and Marrow and Nagel follow return-based anomalies as they appear. Lassance and Martín-Utrera (2024) add anomalies after publication.
- Kozak, Nagel and Santosh (2020, "KNS") shrink all months alike. Barendse and Cheng (2026) give inference for learned signals within one protocol.
- Esakia and Goltz (2026) remove hindsight, small stocks and costs in sequence. Zhang et al. (2026) switch one leak at a time, and Gao (2026) uses a factorial of look-ahead channels. Our 16 protocols add the interactions with tuning after the fact and with netted stock-level costs.

## Method

One Gaussian model describes the premia of all predictors. It has the KNS covariance, the parameters `b` and `tau`, a calendar cut `c` from January 2006 with its own unequal part, and `nu`, the error in the correlation matrix.

- The *par* investor sets b = 1 and tau = 0. This is exactly the KNS ridge, with its strength learned by likelihood.
- The *priced* investor learns b and tau again every December from the data available then. Both use the same risk matrix.
- The calendar cut is used only to look back (claim 1), because no investor knew the date.
- KNS, par and priced also exist in a *cost-aware* form. They minimize w'Rw/2 - m'w plus the netted trading cost of the last 24 months, a convex problem solved with a certified gap (THEORY.md, Proposition 5). Costs inside the objective follow DeMiguel, Martín-Utrera, Nogales and Uppal (2020).

With free trading a common haircut changes only the size of the portfolio (Proposition 3). With costs it changes what to hold, exactly as if every trade were 1/b times dearer (Proposition 6).

The priced model was chosen on synthetic worlds and development years by mean utility: publication alone (b, tau). Adding a drift lowered utility in all three development panels.

## Data

- **US predictors.** Open Source Asset Pricing, release 2026.10 (212 predictors, monthly to December 2025) and the archived releases 2021.03 to 2025.10.
- **Three constructions.** `me20`, stocks above the 20th NYSE size percentile (**primary**); `vwforce`, value weighted; `op`, as in the original papers.
- **Benchmarks.** Kenneth R. French Data Library.
- **Second data set.** Global Factor Data of Jensen, Kelly and Pedersen (2023), monthly, capped value weights, for four panels: the United States; Japan; Asia and Oceania without Japan, where each factor is the average of its volatility-scaled returns over Australia, China, Hong Kong, India, Indonesia, Korea, Malaysia, New Zealand, the Philippines, Singapore, Taiwan and Thailand in months with at least three markets; and Thailand alone.

A predictor is tradable from January after its publication year. Months between the end of the original sample and publication count as backtest, because the investor had not yet read the paper. Results are repeated with these months counted as live and with them left out.

## Splits

- **Development:** portfolio years 1986 to 2005, and synthetic worlds with known truth.
- **Test:** portfolio years 2006 to 2025, 240 months. The model and the claims were set on the development years and the synthetic worlds. The stock spreads and the number of stocks after 2005 were used to check the cost code; they contain no returns. That average premia fell after 2005 was known from the literature.

The second data set is analyzed with the same model, grid, break in January 2006 and cut-off as claim 1. Publication means the year of the original US paper, and at least 60 months before publication are required. It came after the US test years and belongs to none of the seven claims.

## Trading costs

The legs of 209 predictors are rebuilt every month from the public firm-level signals: quantile, holding period and start month of the original paper, equal weights inside a leg. For `me20` the same number of stocks as in the published file is used, highest dollar volume first. Stock weights are added over all predictors, so opposite trades cancel, and yearly reweighting is included.

Cost = sum of |change in stock weight| × half the spread. Spread = Corwin-Schultz estimate in the same data, minus 50 basis points from 2003 on, at least 5. Chen and Velikov (2023) measure an upward bias of 25 to 50 basis points against intraday data; 50 brings the average spread paid after 2005 (76) closest to theirs (68). Corrections of 37.5 and 0 are reported too. Before costs, the returns are those of the published files.

Check against Chen and Velikov, Table 2, Panel A: cost 78 against their 74 basis points a month in sample, and 29 against 24 after 2005 (`scripts/reproduce_published.py`). Price, Size and STreversal are not public and get a typical turnover without netting. Price impact, short-selling fees and price drift inside a month are outside the model.

## Claims (test years, `me20`)

1. *Publication.* With data to 2025 and the calendar cut in the model, twice the log-likelihood gain of (b, tau) exceeds 9, and b < 1. At placebo publication dates 5 and 10 years earlier, inside the backtest period, it does not.
2. *Decision.* Utility of the unscaled portfolio return x is x - x²/2 a month. It splits exactly into a direction part E[x]²/(2E[x²]) and a loss from the wrong position size (THEORY.md, Proposition 4).
   (a) Direction: the priced portfolio has a higher Sharpe ratio than the par portfolio.
   (b) Size: an investor who keeps par weights and rescales them each January by the portfolio's own live record of the last 20 years (mean(x)/mean(x²), between 0 and 2) has higher utility than par and than priced.
3. *Real time.* More than half of the Sharpe ratio of the KNS ridge under the usual protocol is gone under the real-time protocol. Four switches, all 16 combinations, Shapley values: predictors not yet published, small stocks, ridge picked after the fact, no costs. The first and third are hindsight, the other two frictions.
4. *Survival.* After main-case costs the cost-aware priced portfolio has a Sharpe ratio above zero at 5%, and a deflated Sharpe ratio above 0.95 counting all strategies.
5. *Costs in the decision.* After main-case costs: (a) the cost-aware par portfolio has a higher Sharpe ratio than the cost-blind par portfolio; (b) the cost-aware priced portfolio has a higher Sharpe ratio than the cost-aware par portfolio.

Tests are one-sided at 5% with a stationary block bootstrap (mean block 6 months). Claims 2a, 2b, 4, 5a and 5b are corrected together with Holm. Claim 1 is judged by its cut-off, which is stricter than 5%.

Reported without a claim: the worth W with its interval; the split of the fall between publication and calendar; the replay with archived releases; the probability of a positive next year for each predictor, scored by log loss and Brier score against the base rate known then.

## Error rates and power

Measured on synthetic worlds of 5 kinds, 200 for claims 1 and 2 (`results/power_*.csv`).

- **Claim 1, cut-off 9.** False alarm in 0 of 120 worlds without a publication effect, 40 of which have a calendar cut to 0.4. Power 40 of 40 at b = 0.5, and 34 of 40 at b = 0.7 together with a calendar cut to 0.5.
- **Worth W.** At a true value of 0.86 the estimates run from 0.2 to 2.6 (5% to 95%), so it carries no claim.
- **Claim 2a.** Power is at most 15% in every kind of world, false alarms 0 of 80. Proposition 3 gives the reason: a common haircut does not change what to hold.
- **Claim 2b.** Against par, power 78% to 90%. Against priced, 75% to 78% without decay or with a calendar cut, 35% with both, 8% when publication is the only cause.
- **Claims 4 and 5,** in 80 worlds with the real trades and spreads (`results/power_costs_rebuilt.csv`). Claim 4: power 70% when premia are cut by the calendar, 90% or more otherwise, if premia are as large as in the development years. Claim 5a: 90% to 100%. Claim 5b: the average gain is 0.03 in Sharpe ratio when publication matters, and power is at most 15%.

The worlds come from the same model family as the estimator: Gaussian premia, KNS covariance, fat-tailed noise.

## Comparison methods

All use the same information: equal weights; weights proportional to past means; KNS with its own cross-validation, also on 10- and 20-year windows; live months only; a fixed 50% haircut; factor momentum; the model with a drift instead of or besides publication; boosted trees and a ridge on 2,000 random Fourier features, pooled over predictors with purged labels. Trees and Fourier ridges became widely available to investors only during the sample (Tiberga 2026), so their results before about 2014 contain hindsight about methods.

## Findings on the development years

- Before 2006 the live premium was as large as the backtest premium (54 against 53 basis points a month, `op`).
- Without `nu`, error in the correlation matrix looks like decay, and placebo publication dates give the same estimate as the real ones. This is why `nu` is in the model.
- Knowing which predictors would be published raises the 1986 to 2005 Sharpe ratio of the ridge from 2.2 to 3.7 (`me20`).
- After costs, the optimized investors that ignore costs had a negative Sharpe ratio in 1986 to 2005 (KNS -0.54, par -0.43, priced -0.46), and the cost-aware ones a positive one (0.39, 0.46, 0.45). Claims 4 and 5 are therefore about cost-aware investors.
