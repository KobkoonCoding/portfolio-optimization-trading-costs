# Details: results, claims, and how to run everything

The short version with pictures is the [front page](../README.md). The question, data, methods and claims are in the [protocol](PROTOCOL.md).

Academic journals have published more than 200 ways to predict stock returns. This repository asks what an investor could have earned from all of them together, using only what was known at each date and paying to trade. The model and the seven claims were set on the years to 2005 and on synthetic data. The years 2006 to 2025 are the test, and [one table](#the-seven-claims) reports all seven claims. Set before the test were the seven claims and the quantities that the protocol names under [claims](PROTOCOL.md#claims-test-years-me20). All other analyses on this page, the second data set included, belong to no claim and are exploratory: they were added after the test years had been loaded, or were not fixed before.

This is research, not investment advice.

## Answers

All numbers below are for the held-out months January 2006 to December 2025, with stocks under the 20th NYSE size percentile excluded, unless the text says otherwise. Sharpe ratios are per year. They are for portfolios scaled every January to the same expected risk (the `flat` files in `results/`, to be combined with the `cost` files). The `raw` files hold the unscaled portfolios and are used only for the utilities in claim 2b.

**From Sharpe ratios to the front page.** The front page gives gains in percent a year at a risk of 10% a year, which is ten times the Sharpe ratio. Its dollar amounts multiply each portfolio by one constant, so that the monthly returns before costs have a standard deviation of 10% a year over 2006 to 2025, and reinvest the gains. The constant uses the whole period. It changes no Sharpe ratio; its size was not known in 2006. The portfolio called "this work" is *priced, cost-aware*, the one of claim 4. Its counterpart *par, cost-aware*, which counts months before and after publication alike, earned slightly more (claim 5b). For comparison, the dollar becomes 3.15 with the cost-aware KNS ridge and 1.89 with equal weights (`docs/draw/page_numbers.py`, `results/page.json`). As a yardstick, the US market factor of the French library had a Sharpe ratio of 0.65 above cash in the same months. It belongs to no claim.

**1. The fall of the premia is not tied to publication.** Premia fell to about 0.38 of their size from 2006 on, for published and unpublished predictors alike. With that fall in the model, publication itself leaves a share of 1.00 (95% interval 0.88 to 1.12, parametric bootstrap of the full model, in which decay may differ between predictors). Claim 1, a separate effect of publication, is therefore not supported.

![Average premium by group and period, and the same months compared](figures/publication.png)

Predictors published in 2008 or later earned 50 basis points a month up to 2005 and 19 from 2006 while nobody had published them yet. After publication they earned 22. Comparing predictors within the same month adds one more fact. Up to 2005 there is a drop of −22 basis points (standard error 6) at the end of the authors' own sample, and no further step at publication (−19). A drop at the sample end is what selection of good samples produces. Early circulation of the paper could produce it too.

If the unpublished predictors had fallen because they move with published ones, those most related to published predictors should have fallen most. The data do not show this. The mean return of the least related half changed by −0.12 monthly standard deviations, that of the most related half by −0.08 (`scripts/spillover.py`, exploratory).

The three constructions give different estimates of the effect of publication. This table comes from a simpler model with the same decay for all predictors and a finer grid, so its first row differs a little from the number above. The likelihood ratios are those of the full model.

| Construction | Share left after publication | 95% likelihood interval | Likelihood ratio, cut-off 9 |
|---|---|---|---|
| Without small stocks (primary) | 1.05 | 0.90 to 1.20 | 0.0 |
| Value weighted | 0.70 | 0.55 to 0.95 | 3.7 |
| As in the original papers, small stocks included | 1.15 | 1.05 to 1.30 | 8.2 |

None reaches the cut-off, and one interval lies below 1 while another lies above it. The calendar fall appears in all three. This is strong evidence for the calendar and none for a separate effect of publication, whose size these data do not pin down.

In real time the two are hard to tell apart. The priced investor has publication as the only explanation. Until 2011 this investor kept the retention at 0.88 or more, then lowered it to 0.75 in 2012 and 0.62 in 2019 ([figure](figures/learning.png)).

This agrees with [Dadoo and Gao (2026)](https://doi.org/10.13021/jssr2026.5634) and [Meng and Chen (2026)](https://arxiv.org/abs/2605.23905). [Choy, Lewis and Tan (2023)](https://doi.org/10.1016/j.jfineco.2023.04.005) also find that publication does not explain why momentum, investment and profitability faded. [Brogaard, Nguyen, Putniņš and Zhang (2023)](https://www.aeaweb.org/conference/2024/program/paper/SNQSBFkB) find a small publication effect, 11% of the decay, and give 61% to the switch to decimal prices in 2001. These data do not separate that date from 2006. With one step in April 2001 and one in January 2006, the average premium changes by −3 basis points (standard error 23) at the first and −24 (23) at the second. McLean and Pontiff (2016) attribute more to publication. New here are a joint test with measured error rates and the consequences for a portfolio.

**2. In the main case, only investors who weigh trading costs when they decide have a net Sharpe ratio whose interval lies above zero.** The table shows the same three estimators, blind to costs and aware of them. The three net columns use three corrections for the known upward bias of public spread estimates.

| Investor | Before costs | Net, main case (50 bp) | 95% interval of the main case | Net, 37.5 bp | Net, uncorrected spreads |
|---|---|---|---|---|---|
| Equal weights | 0.77 | 0.37 | −0.19 to 0.88 | 0.27 | −0.10 |
| KNS ridge | 1.32 | 0.10 | −0.50 to 0.72 | −0.18 | −1.22 |
| Par | 1.77 | 0.27 | −0.30 to 0.84 | −0.08 | −1.38 |
| Priced | 1.63 | 0.19 | −0.36 to 0.76 | −0.15 | −1.41 |
| Boosted trees | 0.67 | −0.06 | −0.46 to 0.43 | −0.23 | −0.86 |
| Ridge on 2,000 random Fourier features | 0.76 | −0.00 | −0.41 to 0.38 | −0.19 | −0.87 |
| Boosted trees, cost-aware (exploratory) | 0.69 | 0.19 | −0.19 to 0.66 | 0.07 | −0.37 |
| Fourier ridge, cost-aware (exploratory) | 0.66 | 0.24 | −0.14 to 0.62 | 0.13 | −0.26 |
| **KNS, cost-aware** | 1.28 | 0.61 | 0.08 to 1.18 | 0.46 | −0.13 |
| **Par, cost-aware** | 1.59 | 0.83 | 0.35 to 1.33 | 0.65 | −0.02 |
| **Priced, cost-aware** | 1.48 | 0.79 | 0.29 to 1.30 | 0.63 | 0.02 |

*KNS* is the ridge of Kozak, Nagel and Santosh (2020) with its own cross-validation. *Par* is the same estimator with its strength learned by likelihood. *Priced* also learns every December how much a month from before publication is worth.

Against equal weights, the simplest rival, the cost-aware priced investor gains 0.42 (95% interval −0.03 to 0.93) and the cost-aware par investor 0.46 (0.08 to 0.91). Net Sharpe ratios by five-year block, main case:

| Investor | 2006 to 2010 | 2011 to 2015 | 2016 to 2020 | 2021 to 2025 |
|---|---|---|---|---|
| Equal weights | −0.14 | 1.31 | −0.58 | 0.86 |
| KNS, cost-aware | 0.11 | 1.71 | −0.58 | 1.20 |
| Par, cost-aware | 0.36 | 1.61 | 0.18 | 1.23 |
| Priced, cost-aware | 0.29 | 1.65 | 0.20 | 1.21 |

[The same comparison as a figure](figures/gross_and_net.png) covers all investors.

Learning the strength by likelihood instead of cross-validation adds 0.17 to the cost-aware KNS ridge (p = 0.11). The gain from costs in the decision is significant; this one is not.

The shrinkage estimators earn more than the flexible models, also with costs in the decision. The gap of the cost-aware priced investor is 0.60 over trees and 0.55 over random features. The input here is about 200 correlated portfolios, not single stocks, so the comparison does not extend to such models on stock-level data.

**How high may costs be?** The result depends on the spread correction, so we also ran all investors without any spread estimate (exploratory). Every dollar traded costs the same, in the decision and in the bill. The main case above corresponds to about 20 basis points.

| Net Sharpe ratio (95% interval) | 10 bp per dollar traded | 20 bp | 30 bp | 40 bp |
|---|---|---|---|---|
| Equal weights | 0.56 (0.04 to 1.05) | 0.36 (−0.19 to 0.85) | 0.15 (−0.43 to 0.66) | −0.06 (−0.66 to 0.47) |
| KNS ridge | 0.70 (0.23 to 1.21) | 0.09 (−0.42 to 0.60) | −0.53 (−1.11 to 0.03) | −1.14 (−1.81 to −0.52) |
| KNS, cost-aware | 0.90 (0.43 to 1.41) | 0.66 (0.17 to 1.17) | 0.47 (−0.03 to 0.97) | 0.33 (−0.18 to 0.83) |
| Par, cost-aware | 1.26 (0.84 to 1.71) | 0.90 (0.46 to 1.33) | 0.66 (0.22 to 1.09) | 0.48 (0.04 to 0.91) |
| Priced, cost-aware | 1.17 (0.74 to 1.64) | 0.84 (0.40 to 1.29) | 0.61 (0.17 to 1.06) | 0.43 (−0.01 to 0.87) |
| Gain of par, cost-aware, over equal weights | 0.70 (0.31 to 1.16) | 0.54 (0.15 to 0.99) | 0.52 (0.13 to 0.97) | 0.54 (0.16 to 1.01) |

The interval of the cost-aware portfolios reaches zero near 40 basis points. For comparison, Chen and Velikov (2023, Table 2) measure the spread paid after 2005 from intraday data. The original portfolios, small stocks included, pay 68 basis points, and value-weighted portfolios designed to trade cheaply pay 15. A trade pays half the spread, so that is 34 and 7.5 basis points per dollar. The universe here leaves out small stocks and should cost less than 34. These figures are averages over predictors traded one at a time, without price impact. The public spread estimates of Ardia, Guidotti and Kroencke (2024) can be used in the same way: download their file to `data/raw/edge/`, then run `scripts/build_costs.py edge` and `scripts/flat_costs.py run edge me20`. They are not part of the results here.

With the uncorrected spreads the net Sharpe ratio of the cost-aware investors lies between −0.13 and 0.02 in the main table, where every investor still decides with the corrected ones. An investor who also decides with the uncorrected spreads trades less and gets 0.40 (par) or 0.34 (priced); this row is exploratory. The other two constructions give 1.50 (original papers, small stocks included) and 0.50 (value weighted) for the cost-aware priced investor. The costs leave out the fee for borrowing stocks to sell short. A yearly fee of 3.8% on everything held short would take the whole profit of the cost-aware priced investor. At 1% its Sharpe ratio is 0.58.

**3. Of a usual Sharpe ratio of 2.99, 0.10 is left in real time. Hindsight explains 0.48 of the difference, frictions 2.41.** The usual protocol lets the ridge use predictors before anyone had published them, includes small stocks, picks the tuning afterwards, and trades for free. Its Sharpe ratio is 2.99. The real-time protocol gives 0.10.

[A figure](figures/ledger.png) splits the difference into its four sources with Shapley values. Free trading is worth 1.60, the original constructions with small stocks 0.81, tuning afterwards 0.34, and unpublished predictors 0.14. Only the last two are hindsight. The first two are frictions that the usual protocol leaves out.

**4. A year ahead, the direction of a single predictor is close to unpredictable.** 56% of predictor-years were positive. The best calibrated model improves the log loss over the base rate by 0.010 (the priced model by 0.004).

**5. A second data set and other markets agree on publication, and differ on the calendar.** The factors are those of Jensen, Kelly and Pedersen (2023), analyzed with the model and cut-off of claim 1 ([protocol](PROTOCOL.md#splits)).

| Market | Predictors | Share left after publication | Share left from 2006 | Evidence for publication (cut-off 9) | Evidence for the calendar |
|---|---|---|---|---|---|
| United States, second data set | 142 | 0.88 | 0.38 | 1.1 | 50.5 |
| Japan | 118 | 0.88 | 0.62 | 0.2 | 3.6 |
| Asia and Oceania without Japan | 113 | 1.00 | 0.62 | 2.3 | 9.8 |
| Thailand | 92 | 0.50 | 0.12 | 4.0 | 12.0 |

The plain averages in this US set separate the two explanations less sharply than the model. Predictors published in 2008 or later earned 29 basis points up to 2005, 22 from 2006 while unpublished, and 9 after publication. Thailand alone has too few stocks for a conclusion.

**6. One new release of the same history moves optimized weights as much as a year of news.** The library keeps its old releases. For each decision from 2021 to 2025 we gave the same investor, on the same date and with the same predictors, the release of that time and then the next one. The yardstick is how far the weights move from one year's decision to the next. A distance of 100% means that nothing is left of the old portfolio.

| Investor | The next release | The newest release, up to five later | A year of news |
|---|---|---|---|
| Equal weights, without small stocks | 0.6% | 0.8% | 0.2% |
| KNS ridge, without small stocks | 5.3% | 7.1% | 5.4% |
| Par, without small stocks | 11.8% | 15.6% | 12.1% |
| Par, value weighted | 8.9% | 13.0% | 8.1% |
| Par, as in the original papers | 10.3% | 13.9% | 11.1% |

The five decisions vary. For par without small stocks:

| Decision for | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|
| The next release | 18% | 14% | 6% | 9% | 12% |
| A year of news | 21% | 7% | 6% | 18% | 8% |

Large and small corrections both matter. On average 9% of the predictors have a visibly changed return series (R² under 95% between the two releases). Updating only those moves par by 6.3%. Updating only the others, whose series look the same, moves it by 8.2%. Akey, Robertson and Simutin (2026) show that revisions of the Fama-French factors change alphas. We know of no study of what they do to optimized weights. A backtest on one file cannot see it. Anyone who reports an optimized portfolio on a revised library can rerun it on the last few releases and print the spread.

The next table shows whether the corrections also raise measured performance. The investor decides each year with the first release that contains the year before. The predictors are the same in all columns, and returns are before costs.

| Investor | Decides on the archived release, paid by the next one | Decides on the archived release, paid by the newest | Decides on the newest, paid by the newest | 95% interval, last column minus the one before |
|---|---|---|---|---|
| Equal weights, without small stocks | 1.14 | 1.19 | 1.20 | −0.04 to 0.06 |
| Par, without small stocks | 1.65 | 1.63 | 1.79 | −0.08 to 0.38 |
| Equal weights, value weighted | 0.61 | 0.66 | 0.70 | −0.04 to 0.10 |
| Par, value weighted | 0.47 | 0.75 | 1.17 | 0.14 to 0.78 |
| Par, as in the original papers | 2.79 | 2.81 | 3.08 | 0.03 to 0.55 |

Revisions hardly change equal weights. The optimized portfolio looks better with the newest release in all three constructions, and in two of them the interval leaves out zero. Five years are too few for a formal claim.

A sharper test on 762 pairs of predictor and release does not explain the gap. The optimized weights follow the revisions: the rank correlation with the change in a predictor's past mean is 0.27 (95% interval 0.15 to 0.38). But a revision of the past says nothing about the revision of the following year (0.02, −0.06 to 0.11). Chance or better forecasts from corrected data remain possible reasons. Every other number on this page uses the newest release, and the table above shows the size of the difference for 2021 to 2025.

## The seven claims

| Claim | Result | Verdict |
|---|---|---|
| 1. Publication lowers premia, beyond the calendar | likelihood ratio 0.0, cut-off 9 | not supported |
| 2a. Pricing the evidence gives a better direction | Sharpe gap −0.14, p = 0.97 | not supported |
| 2b. Rescaling by the own live record beats par and priced | gaps in utility 0.245 and 0.236, p = 0.026, after Holm 0.079 | better than par; not significant against both after the correction |
| 3. More than half of the usual Sharpe ratio is gone | 97% gone, 95% interval 78% to 118% | **supported** |
| 4. The cost-aware priced portfolio survives | p = 0.0009, after Holm 0.0036; deflated Sharpe ratio 0.89, needed 0.95 | above zero; the second condition is not met |
| 5a. Cost-aware beats cost-blind | gap 0.56, after Holm 0.0005 | **supported** |
| 5b. With costs, pricing the evidence helps | gap −0.04, p = 0.75 | not supported |

The cut-off in claim 1 is stricter than a 5% test. It gave no false positive in 120 synthetic worlds without a publication effect. It found a halving in 40 of 40 worlds, a retention of 0.8 in 29 of 40, and one of 0.9 in 13 of 40. The test therefore detects large effects of publication, not small ones. The worlds come from the same model family as the estimator, and the error rates hold for that family.

The data do not determine how many live months one backtest month is worth. The estimate for the primary construction runs from 0.2 to 7.1. It depends on how unequal the decay is across predictors.

Claim 2b is not evidence of decay. In worlds where premia never change, rescaling helps just as often. Par holds too much because its weights treat estimated premia and correlations as known.

## How the cost-aware portfolio works

It minimizes `w'Rw/2 - m'w + sum_k h_k |a_k'w|`. The last term is the trading cost itself: `a_k'w` is the trade in one stock in one month after all predictors' orders have canceled, and `h_k` is half its spread. The problem is convex. The solver stops when a dual bound certifies the answer to within 0.1% of the portfolio's value before costs. [THEORY.md](THEORY.md) has six propositions with proofs. Putting costs into the objective follows DeMiguel, Martín-Utrera, Nogales and Uppal (2020). [Grandjean (GitHub, December 2026)](https://github.com/MathisGrandjean/factor-zoo-strategy) built a similar portfolio: 145 published anomalies of another library, KNS shrinkage, and netted costs inside the optimizer at a flat 10 basis points. The net Sharpe ratio there rises from 0.41 to 0.80 when the optimizer sees the costs. Our result agrees with it, with stock-level spreads, and adds the certificate, the learned strength and the separate test years.

The costs use public data only. For the average predictor they give 78 basis points a month in 1986 to 2005 and 29 after 2005. Chen and Velikov (2023), who use intraday data, report 74 and 24.

## Run it

You need Python 3.12 or newer, 16 GB of memory, and 5 GB of disk.

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt -e .   # Linux and macOS: .venv/bin/python
.venv/Scripts/python reproduce.py quick
```

Run these commands in the main folder of the repository. The last line runs the tests and rebuilds every table, figure and number in the text from the stored monthly returns in `results/`. It takes one to three minutes and needs no download. Without the French factors it leaves out two columns of the tables, which no text uses. To regenerate everything from the raw data, run:

```bash
.venv/Scripts/python reproduce.py full                       # downloads 2 GB more, about 4 hours on 4 cores
```

The loader returns the test years only when they are asked for (`load(name, test_years=True)`).

## Scope and conditions

- **Cost estimates.** The gain of this work is 7.9% a year at 10% risk with the main spread correction, 6.3% with the smaller one (37.5 basis points) and 0.2% with uncorrected spreads.
- **Costs outside the model.** Price impact, fees for borrowing stocks, taxes, and price drift inside a month. The portfolio holds about 2 dollars short for each dollar invested at 10% risk; a borrowing fee of 3.8% a year on them equals the whole gain.
- **Comparisons.** At the same risk, the lead of this work is 1.7 points a year over the standard method that also plans for costs (95% range −0.9 to 4.5) and 4.2 points over equal weights (−0.3 to 9.3). Both ranges include zero. The US stock market gained 6.5%. Most of the gain over the standard method that ignores costs comes from planning for them.
- **The fall of premia after 2005** is measured here; its cause is not.
- **Order of the analysis.** The cost code was corrected in three places after the test years had been loaded, and before any result after costs had been computed for them: yes/no signals now have both legs, a signal whose legs cannot be rebuilt pays a typical turnover, and the trades of rescaled portfolios are charged.
- Legs are equal weighted, also where the published portfolio is value weighted.
- Size is not public. The universe without small stocks is approximated by dollar volume when costs are computed. The returns come from the published files.
- Publication is known by year only, and working papers circulate earlier.
- The library was selected by its authors after 2018, so all results are conditional on that selection.
- The break in 2006 is taken from earlier papers. The data prefer a start between about 2003 and 2009 (figure [break_year](figures/break_year.png)).

## Data, credit, and license

Returns, publication years and firm-level signals come from [Open Source Asset Pricing](https://huggingface.co/datasets/OpenSourceAP/CrossSection), Chen and Zimmermann (2022), *Critical Finance Review* 11(2), 207 to 264, license CC BY 4.0. This repository holds no raw data. It stores results derived from them in `results/`: returns, weights, costs and forecasts of portfolios and signals, and statistics of these. For the example it also stores single-stock trades with half their spreads, without stock names (`examples/one_decision.npz`). Benchmark factors come from the Kenneth R. French Data Library. The second data set is [Global Factor Data](https://jkpfactors.com), Jensen, Kelly and Pedersen (2023), license CC BY-NC 4.0. The results derived from it are `results/second_market.json` and the entries that begin with `second_market` in `results/numbers.json`. They are under CC BY-NC 4.0, not MIT: no commercial use. All sources are in [SOURCES.md](SOURCES.md). The [MIT license](../LICENSE) covers the code, not the data or the results derived from them.
