# Details: results, claims, and how to run everything

The short version with pictures is the [front page](../README.md). The question, data, methods and claims are in the [protocol](PROTOCOL.md).

Academic journals have published more than 200 ways to predict stock returns. This repository asks what an investor could have earned from all of them together, using only what was known at each date and paying to trade. The model and the seven claims were set on the years to 2005 and on synthetic data. The years 2006 to 2025 are the test, and [one table](#the-seven-claims) reports all seven claims. Set before the test were the seven claims and the quantities that the protocol names under [claims](PROTOCOL.md#claims-test-years-me20). All other analyses on this page, the second data set included, belong to no claim and are exploratory: they were added after the test years had been loaded, or were not fixed before.

This is research, not investment advice.

## Answers

All numbers below are for the held-out months January 2006 to December 2025, with stocks under the 20th NYSE size percentile excluded, unless the text says otherwise. Sharpe ratios are per year. They are for portfolios scaled every January to the same expected risk (the `flat` files in `results/`, to be combined with the `cost` files). The `raw` files hold the unscaled portfolios and are used only for the utilities in claim 2b.

**From Sharpe ratios to the front page.** The front page gives gains in percent a year at a risk of 10% a year, which is ten times the Sharpe ratio. Its dollar amounts multiply each portfolio by one constant, so that the monthly returns before costs have a standard deviation of 10% a year over 2006 to 2025, and reinvest the gains. The constant uses the whole period. It changes no Sharpe ratio; its size was not known in 2006. The portfolio called "this work" is *priced, cost-aware*, the one of claim 4. Its counterpart *par, cost-aware*, which counts months before and after publication alike, earned slightly more (claim 5b). For comparison, the dollar becomes [[page/dollars/usual_aware:.2f]] with the cost-aware KNS ridge and [[page/dollars/equal:.2f]] with equal weights (`docs/draw/page_numbers.py`, `results/page.json`). As a yardstick, the US market factor of the French library had a Sharpe ratio of [[market/sharpe:.2f]] above cash in the same months. It belongs to no claim.

**1. The fall of the premia is not tied to publication.** Premia fell to about [[publication/me20/published/c:.2f]] of their size from 2006 on, for published and unpublished predictors alike. With that fall in the model, publication itself leaves a share of [[publication/me20/published/b:.2f]] (95% interval [[publication/me20/interval/b/0:.2f]] to [[publication/me20/interval/b/2:.2f]], parametric bootstrap of the full model, in which decay may differ between predictors). Claim 1, a separate effect of publication, is therefore not supported.

![Average premium by group and period, and the same months compared](figures/publication.png)

Predictors published in 2008 or later earned [[robustness/me20/cells/published 2008 or later: to 2005/bp:.0f]] basis points a month up to 2005 and [[robustness/me20/cells/published 2008 or later: 2006 to publication/bp:.0f]] from 2006 while nobody had published them yet. After publication they earned [[robustness/me20/cells/published 2008 or later: after publication/bp:.0f]]. Comparing predictors within the same month adds one more fact. Up to 2005 there is a drop of [[robustness/me20/panel/predictor and month effects, to 2005/after sample end/bp:.0f]] basis points (standard error [[robustness/me20/panel/predictor and month effects, to 2005/after sample end/se:.0f]]) at the end of the authors' own sample, and no further step at publication ([[robustness/me20/panel/predictor and month effects, to 2005/after publication/bp:.0f]]). A drop at the sample end is what selection of good samples produces. Early circulation of the paper could produce it too.

If the unpublished predictors had fallen because they move with published ones, those most related to published predictors should have fallen most. The data do not show this. The mean return of the least related half changed by [[spillover/me20/change_least_related_half:.2f]] monthly standard deviations, that of the most related half by [[spillover/me20/change_most_related_half:.2f]] (`scripts/spillover.py`, exploratory).

The three constructions give different estimates of the effect of publication. This table comes from a simpler model with the same decay for all predictors and a finer grid, so its first row differs a little from the number above. The likelihood ratios are those of the full model.

| Construction | Share left after publication | 95% likelihood interval | Likelihood ratio, cut-off 9 |
|---|---|---|---|
| Without small stocks (primary) | [[robustness/me20/interval/backtest/b:.2f]] | [[robustness/me20/interval/backtest/low:.2f]] to [[robustness/me20/interval/backtest/high:.2f]] | [[publication/me20/published/lr_publication:.1f]] |
| Value weighted | [[robustness/vwforce/interval/backtest/b:.2f]] | [[robustness/vwforce/interval/backtest/low:.2f]] to [[robustness/vwforce/interval/backtest/high:.2f]] | [[publication/vwforce/published/lr_publication:.1f]] |
| As in the original papers, small stocks included | [[robustness/op/interval/backtest/b:.2f]] | [[robustness/op/interval/backtest/low:.2f]] to [[robustness/op/interval/backtest/high:.2f]] | [[publication/op/published/lr_publication:.1f]] |

None reaches the cut-off, and one interval lies below 1 while another lies above it. The calendar fall appears in all three. This is strong evidence for the calendar and none for a separate effect of publication, whose size these data do not pin down.

In real time the two are hard to tell apart. The priced investor has publication as the only explanation. Until 2011 this investor kept the retention at [[claims/me20/retention believed in January/2008:.2f]] or more, then lowered it to [[claims/me20/retention believed in January/2012:.2f]] in 2012 and [[claims/me20/retention believed in January/2019:.2f]] in 2019 ([figure](figures/learning.png)).

This agrees with [Dadoo and Gao (2026)](https://doi.org/10.13021/jssr2026.5634) and [Meng and Chen (2026)](https://arxiv.org/abs/2605.23905). [Choy, Lewis and Tan (2023)](https://doi.org/10.1016/j.jfineco.2023.04.005) also find that publication does not explain why momentum, investment and profitability faded. [Brogaard, Nguyen, Putniņš and Zhang (2023)](https://www.aeaweb.org/conference/2024/program/paper/SNQSBFkB) find a small publication effect, 11% of the decay, and give 61% to the switch to decimal prices in 2001. These data do not separate that date from 2006. With one step in April 2001 and one in January 2006, the average premium changes by [[followups/me20/decimals/from April 2001/bp:.0f]] basis points (standard error [[followups/me20/decimals/from April 2001/se:.0f]]) at the first and [[followups/me20/decimals/more from 2006/bp:.0f]] ([[followups/me20/decimals/more from 2006/se:.0f]]) at the second. McLean and Pontiff (2016) attribute more to publication. New here are a joint test with measured error rates and the consequences for a portfolio.

**2. In the main case, only investors who weigh trading costs when they decide have a net Sharpe ratio whose interval lies above zero.** The table shows the same three estimators, blind to costs and aware of them. The three net columns use three corrections for the known upward bias of public spread estimates.

| Investor | Before costs | Net, main case (50 bp) | 95% interval of the main case | Net, 37.5 bp | Net, uncorrected spreads |
|---|---|---|---|---|---|
| Equal weights | [[table_study_me20/equal/sharpe_gross:.2f]] | [[table_study_me20/equal/sharpe_net_main:.2f]] | [[table_study_me20/equal/net_low:.2f]] to [[table_study_me20/equal/net_high:.2f]] | [[table_study_me20/equal/sharpe_net_middle:.2f]] | [[table_study_me20/equal/sharpe_net_raw:.2f]] |
| KNS ridge | [[table_study_me20/KNS/sharpe_gross:.2f]] | [[table_study_me20/KNS/sharpe_net_main:.2f]] | [[table_study_me20/KNS/net_low:.2f]] to [[table_study_me20/KNS/net_high:.2f]] | [[table_study_me20/KNS/sharpe_net_middle:.2f]] | [[table_study_me20/KNS/sharpe_net_raw:.2f]] |
| Par | [[table_study_me20/par/sharpe_gross:.2f]] | [[table_study_me20/par/sharpe_net_main:.2f]] | [[table_study_me20/par/net_low:.2f]] to [[table_study_me20/par/net_high:.2f]] | [[table_study_me20/par/sharpe_net_middle:.2f]] | [[table_study_me20/par/sharpe_net_raw:.2f]] |
| Priced | [[table_study_me20/priced/sharpe_gross:.2f]] | [[table_study_me20/priced/sharpe_net_main:.2f]] | [[table_study_me20/priced/net_low:.2f]] to [[table_study_me20/priced/net_high:.2f]] | [[table_study_me20/priced/sharpe_net_middle:.2f]] | [[table_study_me20/priced/sharpe_net_raw:.2f]] |
| Boosted trees | [[table_study_me20/trees/sharpe_gross:.2f]] | [[table_study_me20/trees/sharpe_net_main:.2f]] | [[table_study_me20/trees/net_low:.2f]] to [[table_study_me20/trees/net_high:.2f]] | [[table_study_me20/trees/sharpe_net_middle:.2f]] | [[table_study_me20/trees/sharpe_net_raw:.2f]] |
| Ridge on 2,000 random Fourier features | [[table_study_me20/Fourier ridge/sharpe_gross:.2f]] | [[table_study_me20/Fourier ridge/sharpe_net_main:.2f]] | [[table_study_me20/Fourier ridge/net_low:.2f]] to [[table_study_me20/Fourier ridge/net_high:.2f]] | [[table_study_me20/Fourier ridge/sharpe_net_middle:.2f]] | [[table_study_me20/Fourier ridge/sharpe_net_raw:.2f]] |
| Boosted trees, cost-aware (exploratory) | [[learned_aware/trees, cost-aware/sharpe_gross:.2f]] | [[learned_aware/trees, cost-aware/sharpe_net_main:.2f]] | [[learned_aware/trees, cost-aware/net_low:.2f]] to [[learned_aware/trees, cost-aware/net_high:.2f]] | [[learned_aware/trees, cost-aware/sharpe_net_middle:.2f]] | [[learned_aware/trees, cost-aware/sharpe_net_raw:.2f]] |
| Fourier ridge, cost-aware (exploratory) | [[learned_aware/Fourier ridge, cost-aware/sharpe_gross:.2f]] | [[learned_aware/Fourier ridge, cost-aware/sharpe_net_main:.2f]] | [[learned_aware/Fourier ridge, cost-aware/net_low:.2f]] to [[learned_aware/Fourier ridge, cost-aware/net_high:.2f]] | [[learned_aware/Fourier ridge, cost-aware/sharpe_net_middle:.2f]] | [[learned_aware/Fourier ridge, cost-aware/sharpe_net_raw:.2f]] |
| **KNS, cost-aware** | [[table_study_me20/KNS, cost-aware/sharpe_gross:.2f]] | [[table_study_me20/KNS, cost-aware/sharpe_net_main:.2f]] | [[table_study_me20/KNS, cost-aware/net_low:.2f]] to [[table_study_me20/KNS, cost-aware/net_high:.2f]] | [[table_study_me20/KNS, cost-aware/sharpe_net_middle:.2f]] | [[table_study_me20/KNS, cost-aware/sharpe_net_raw:.2f]] |
| **Par, cost-aware** | [[table_study_me20/par, cost-aware/sharpe_gross:.2f]] | [[table_study_me20/par, cost-aware/sharpe_net_main:.2f]] | [[table_study_me20/par, cost-aware/net_low:.2f]] to [[table_study_me20/par, cost-aware/net_high:.2f]] | [[table_study_me20/par, cost-aware/sharpe_net_middle:.2f]] | [[table_study_me20/par, cost-aware/sharpe_net_raw:.2f]] |
| **Priced, cost-aware** | [[table_study_me20/priced, cost-aware/sharpe_gross:.2f]] | [[table_study_me20/priced, cost-aware/sharpe_net_main:.2f]] | [[table_study_me20/priced, cost-aware/net_low:.2f]] to [[table_study_me20/priced, cost-aware/net_high:.2f]] | [[table_study_me20/priced, cost-aware/sharpe_net_middle:.2f]] | [[table_study_me20/priced, cost-aware/sharpe_net_raw:.2f]] |

*KNS* is the ridge of Kozak, Nagel and Santosh (2020) with its own cross-validation. *Par* is the same estimator with its strength learned by likelihood. *Priced* also learns every December how much a month from before publication is worth.

Against equal weights, the simplest rival, the cost-aware priced investor gains [[claims/me20/cost-aware priced over equal weights, net Sharpe (main)/gap:.2f]] (95% interval [[claims/me20/cost-aware priced over equal weights, net Sharpe (main)/low:.2f]] to [[claims/me20/cost-aware priced over equal weights, net Sharpe (main)/high:.2f]]) and the cost-aware par investor [[claims/me20/cost-aware par over equal weights, net Sharpe (main)/gap:.2f]] ([[claims/me20/cost-aware par over equal weights, net Sharpe (main)/low:.2f]] to [[claims/me20/cost-aware par over equal weights, net Sharpe (main)/high:.2f]]). Net Sharpe ratios by five-year block, main case:

| Investor | 2006 to 2010 | 2011 to 2015 | 2016 to 2020 | 2021 to 2025 |
|---|---|---|---|---|
| Equal weights | [[table_study_me20/equal/net_2006_2010:.2f]] | [[table_study_me20/equal/net_2011_2015:.2f]] | [[table_study_me20/equal/net_2016_2020:.2f]] | [[table_study_me20/equal/net_2021_2025:.2f]] |
| KNS, cost-aware | [[table_study_me20/KNS, cost-aware/net_2006_2010:.2f]] | [[table_study_me20/KNS, cost-aware/net_2011_2015:.2f]] | [[table_study_me20/KNS, cost-aware/net_2016_2020:.2f]] | [[table_study_me20/KNS, cost-aware/net_2021_2025:.2f]] |
| Par, cost-aware | [[table_study_me20/par, cost-aware/net_2006_2010:.2f]] | [[table_study_me20/par, cost-aware/net_2011_2015:.2f]] | [[table_study_me20/par, cost-aware/net_2016_2020:.2f]] | [[table_study_me20/par, cost-aware/net_2021_2025:.2f]] |
| Priced, cost-aware | [[table_study_me20/priced, cost-aware/net_2006_2010:.2f]] | [[table_study_me20/priced, cost-aware/net_2011_2015:.2f]] | [[table_study_me20/priced, cost-aware/net_2016_2020:.2f]] | [[table_study_me20/priced, cost-aware/net_2021_2025:.2f]] |

[The same comparison as a figure](figures/gross_and_net.png) covers all investors.

Learning the strength by likelihood instead of cross-validation adds [[claims/me20/cost-aware priced over cost-aware KNS, net Sharpe (main)/gap:.2f]] to the cost-aware KNS ridge (p = [[claims/me20/cost-aware priced over cost-aware KNS, net Sharpe (main)/p_greater:.2f]]). The gain from costs in the decision is significant; this one is not.

The shrinkage estimators earn more than the flexible models, also with costs in the decision. The gap of the cost-aware priced investor is [[learned_aware/trees, cost-aware/priced over it/gap:.2f]] over trees and [[learned_aware/Fourier ridge, cost-aware/priced over it/gap:.2f]] over random features. The input here is about 200 correlated portfolios, not single stocks, so the comparison does not extend to such models on stock-level data.

**How high may costs be?** The result depends on the spread correction, so we also ran all investors without any spread estimate (exploratory). Every dollar traded costs the same, in the decision and in the bill. The main case above corresponds to about 20 basis points.

| Net Sharpe ratio (95% interval) | 10 bp per dollar traded | 20 bp | 30 bp | 40 bp |
|---|---|---|---|---|
| Equal weights | [[flat10_me20/net/equal/sharpe:.2f]] ([[flat10_me20/net/equal/low:.2f]] to [[flat10_me20/net/equal/high:.2f]]) | [[flat20_me20/net/equal/sharpe:.2f]] ([[flat20_me20/net/equal/low:.2f]] to [[flat20_me20/net/equal/high:.2f]]) | [[flat30_me20/net/equal/sharpe:.2f]] ([[flat30_me20/net/equal/low:.2f]] to [[flat30_me20/net/equal/high:.2f]]) | [[flat40_me20/net/equal/sharpe:.2f]] ([[flat40_me20/net/equal/low:.2f]] to [[flat40_me20/net/equal/high:.2f]]) |
| KNS ridge | [[flat10_me20/net/KNS/sharpe:.2f]] ([[flat10_me20/net/KNS/low:.2f]] to [[flat10_me20/net/KNS/high:.2f]]) | [[flat20_me20/net/KNS/sharpe:.2f]] ([[flat20_me20/net/KNS/low:.2f]] to [[flat20_me20/net/KNS/high:.2f]]) | [[flat30_me20/net/KNS/sharpe:.2f]] ([[flat30_me20/net/KNS/low:.2f]] to [[flat30_me20/net/KNS/high:.2f]]) | [[flat40_me20/net/KNS/sharpe:.2f]] ([[flat40_me20/net/KNS/low:.2f]] to [[flat40_me20/net/KNS/high:.2f]]) |
| KNS, cost-aware | [[flat10_me20/net/KNS, cost-aware/sharpe:.2f]] ([[flat10_me20/net/KNS, cost-aware/low:.2f]] to [[flat10_me20/net/KNS, cost-aware/high:.2f]]) | [[flat20_me20/net/KNS, cost-aware/sharpe:.2f]] ([[flat20_me20/net/KNS, cost-aware/low:.2f]] to [[flat20_me20/net/KNS, cost-aware/high:.2f]]) | [[flat30_me20/net/KNS, cost-aware/sharpe:.2f]] ([[flat30_me20/net/KNS, cost-aware/low:.2f]] to [[flat30_me20/net/KNS, cost-aware/high:.2f]]) | [[flat40_me20/net/KNS, cost-aware/sharpe:.2f]] ([[flat40_me20/net/KNS, cost-aware/low:.2f]] to [[flat40_me20/net/KNS, cost-aware/high:.2f]]) |
| Par, cost-aware | [[flat10_me20/net/par, cost-aware/sharpe:.2f]] ([[flat10_me20/net/par, cost-aware/low:.2f]] to [[flat10_me20/net/par, cost-aware/high:.2f]]) | [[flat20_me20/net/par, cost-aware/sharpe:.2f]] ([[flat20_me20/net/par, cost-aware/low:.2f]] to [[flat20_me20/net/par, cost-aware/high:.2f]]) | [[flat30_me20/net/par, cost-aware/sharpe:.2f]] ([[flat30_me20/net/par, cost-aware/low:.2f]] to [[flat30_me20/net/par, cost-aware/high:.2f]]) | [[flat40_me20/net/par, cost-aware/sharpe:.2f]] ([[flat40_me20/net/par, cost-aware/low:.2f]] to [[flat40_me20/net/par, cost-aware/high:.2f]]) |
| Priced, cost-aware | [[flat10_me20/net/priced, cost-aware/sharpe:.2f]] ([[flat10_me20/net/priced, cost-aware/low:.2f]] to [[flat10_me20/net/priced, cost-aware/high:.2f]]) | [[flat20_me20/net/priced, cost-aware/sharpe:.2f]] ([[flat20_me20/net/priced, cost-aware/low:.2f]] to [[flat20_me20/net/priced, cost-aware/high:.2f]]) | [[flat30_me20/net/priced, cost-aware/sharpe:.2f]] ([[flat30_me20/net/priced, cost-aware/low:.2f]] to [[flat30_me20/net/priced, cost-aware/high:.2f]]) | [[flat40_me20/net/priced, cost-aware/sharpe:.2f]] ([[flat40_me20/net/priced, cost-aware/low:.2f]] to [[flat40_me20/net/priced, cost-aware/high:.2f]]) |
| Gain of par, cost-aware, over equal weights | [[flat10_me20/gaps/cost-aware par over equal weights/gap:.2f]] ([[flat10_me20/gaps/cost-aware par over equal weights/low:.2f]] to [[flat10_me20/gaps/cost-aware par over equal weights/high:.2f]]) | [[flat20_me20/gaps/cost-aware par over equal weights/gap:.2f]] ([[flat20_me20/gaps/cost-aware par over equal weights/low:.2f]] to [[flat20_me20/gaps/cost-aware par over equal weights/high:.2f]]) | [[flat30_me20/gaps/cost-aware par over equal weights/gap:.2f]] ([[flat30_me20/gaps/cost-aware par over equal weights/low:.2f]] to [[flat30_me20/gaps/cost-aware par over equal weights/high:.2f]]) | [[flat40_me20/gaps/cost-aware par over equal weights/gap:.2f]] ([[flat40_me20/gaps/cost-aware par over equal weights/low:.2f]] to [[flat40_me20/gaps/cost-aware par over equal weights/high:.2f]]) |

The interval of the cost-aware portfolios reaches zero near 40 basis points. For comparison, Chen and Velikov (2023, Table 2) measure the spread paid after 2005 from intraday data. The original portfolios, small stocks included, pay 68 basis points, and value-weighted portfolios designed to trade cheaply pay 15. A trade pays half the spread, so that is 34 and 7.5 basis points per dollar. The universe here leaves out small stocks and should cost less than 34. These figures are averages over predictors traded one at a time, without price impact. The public spread estimates of Ardia, Guidotti and Kroencke (2024) can be used in the same way: download their file to `data/raw/edge/`, then run `scripts/build_costs.py edge` and `scripts/flat_costs.py run edge me20`. They are not part of the results here.

With the uncorrected spreads the net Sharpe ratio of the cost-aware investors lies between [[table_study_me20/KNS, cost-aware/sharpe_net_raw:.2f]] and [[table_study_me20/priced, cost-aware/sharpe_net_raw:.2f]] in the main table, where every investor still decides with the corrected ones. An investor who also decides with the uncorrected spreads trades less and gets [[practical/believes what it pays/raw/par, cost-aware:.2f]] (par) or [[practical/believes what it pays/raw/priced, cost-aware:.2f]] (priced); this row is exploratory. The other two constructions give [[table_study_op/priced, cost-aware/sharpe_net_main:.2f]] (original papers, small stocks included) and [[table_study_vwforce/priced, cost-aware/sharpe_net_main:.2f]] (value weighted) for the cost-aware priced investor. The costs leave out the fee for borrowing stocks to sell short. A yearly fee of [[practical/priced, cost-aware/fee_that_kills_it_percent_a_year:.1f]]% on everything held short would take the whole profit of the cost-aware priced investor. At 1% its Sharpe ratio is [[practical/priced, cost-aware/sharpe_with_fee_1_percent:.2f]].

**3. Of a usual Sharpe ratio of [[claims/ledger/usual:.2f]], [[claims/ledger/honest:.2f]] is left in real time. Hindsight explains [[claims/ledger/shapley_of_hindsight:.2f]] of the difference, frictions [[claims/ledger/shapley_of_frictions:.2f]].** The usual protocol lets the ridge use predictors before anyone had published them, includes small stocks, picks the tuning afterwards, and trades for free. Its Sharpe ratio is [[claims/ledger/usual:.2f]]. The real-time protocol gives [[claims/ledger/honest:.2f]].

[A figure](figures/ledger.png) splits the difference into its four sources with Shapley values. Free trading is worth [[claims/ledger/shapley/no costs:.2f]], the original constructions with small stocks [[claims/ledger/shapley/original construction with small stocks:.2f]], tuning afterwards [[claims/ledger/shapley/tuning afterwards:.2f]], and unpublished predictors [[claims/ledger/shapley/unpublished predictors:.2f]]. Only the last two are hindsight. The first two are frictions that the usual protocol leaves out.

**4. A year ahead, the direction of a single predictor is close to unpredictable.** [[direction_table_study_me20/par/share_up:.0%]] of predictor-years were positive. The best calibrated model improves the log loss over the base rate by [[direction_table_study_me20/half/gain_over_base:.3f]] (the priced model by [[direction_table_study_me20/priced/gain_over_base:.3f]]).

**5. A second data set and other markets agree on publication, and differ on the calendar.** The factors are those of Jensen, Kelly and Pedersen (2023), analyzed with the model and cut-off of claim 1 ([protocol](PROTOCOL.md#splits)).

| Market | Predictors | Share left after publication | Share left from 2006 | Evidence for publication (cut-off 9) | Evidence for the calendar |
|---|---|---|---|---|---|
| United States, second data set | [[second_market/United States/fit/predictors]] | [[second_market/United States/fit/b:.2f]] | [[second_market/United States/fit/c:.2f]] | [[second_market/United States/fit/lr_publication:.1f]] | [[second_market/United States/fit/lr_calendar:.1f]] |
| Japan | [[second_market/Japan/fit/predictors]] | [[second_market/Japan/fit/b:.2f]] | [[second_market/Japan/fit/c:.2f]] | [[second_market/Japan/fit/lr_publication:.1f]] | [[second_market/Japan/fit/lr_calendar:.1f]] |
| Asia and Oceania without Japan | [[second_market/Asia and Oceania without Japan/fit/predictors]] | [[second_market/Asia and Oceania without Japan/fit/b:.2f]] | [[second_market/Asia and Oceania without Japan/fit/c:.2f]] | [[second_market/Asia and Oceania without Japan/fit/lr_publication:.1f]] | [[second_market/Asia and Oceania without Japan/fit/lr_calendar:.1f]] |
| Thailand | [[second_market/Thailand/fit/predictors]] | [[second_market/Thailand/fit/b:.2f]] | [[second_market/Thailand/fit/c:.2f]] | [[second_market/Thailand/fit/lr_publication:.1f]] | [[second_market/Thailand/fit/lr_calendar:.1f]] |

The plain averages in this US set separate the two explanations less sharply than the model. Predictors published in 2008 or later earned [[second_market/United States/cells/published 2008 or later: to 2005/bp:.0f]] basis points up to 2005, [[second_market/United States/cells/published 2008 or later: 2006 to publication/bp:.0f]] from 2006 while unpublished, and [[second_market/United States/cells/published 2008 or later: after publication/bp:.0f]] after publication. Thailand alone has too few stocks for a conclusion.

**6. One new release of the same history moves optimized weights as much as a year of news.** The library keeps its old releases. For each decision from 2021 to 2025 we gave the same investor, on the same date and with the same predictors, the release of that time and then the next one. The yardstick is how far the weights move from one year's decision to the next. A distance of 100% means that nothing is left of the old portfolio.

| Investor | The next release | The newest release, up to five later | A year of news |
|---|---|---|---|
| Equal weights, without small stocks | [[followups/me20/turnover/equal/one_release:.1%]] | [[followups/me20/turnover/equal/all_releases:.1%]] | [[followups/me20/turnover/equal/year:.1%]] |
| KNS ridge, without small stocks | [[followups/me20/turnover/KNS/one_release:.1%]] | [[followups/me20/turnover/KNS/all_releases:.1%]] | [[followups/me20/turnover/KNS/year:.1%]] |
| Par, without small stocks | [[followups/me20/turnover/par/one_release:.1%]] | [[followups/me20/turnover/par/all_releases:.1%]] | [[followups/me20/turnover/par/year:.1%]] |
| Par, value weighted | [[followups/vwforce/turnover/par/one_release:.1%]] | [[followups/vwforce/turnover/par/all_releases:.1%]] | [[followups/vwforce/turnover/par/year:.1%]] |
| Par, as in the original papers | [[followups/op/turnover/par/one_release:.1%]] | [[followups/op/turnover/par/all_releases:.1%]] | [[followups/op/turnover/par/year:.1%]] |

The five decisions vary. For par without small stocks:

| Decision for | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|
| The next release | [[followups/me20/turnover/par/each_one_release/0:.0%]] | [[followups/me20/turnover/par/each_one_release/1:.0%]] | [[followups/me20/turnover/par/each_one_release/2:.0%]] | [[followups/me20/turnover/par/each_one_release/3:.0%]] | [[followups/me20/turnover/par/each_one_release/4:.0%]] |
| A year of news | [[followups/me20/turnover/par/each_year/0:.0%]] | [[followups/me20/turnover/par/each_year/1:.0%]] | [[followups/me20/turnover/par/each_year/2:.0%]] | [[followups/me20/turnover/par/each_year/3:.0%]] | [[followups/me20/turnover/par/each_year/4:.0%]] |

Large and small corrections both matter. On average [[followups/me20/turnover/drivers/share_of_predictors:.0%]] of the predictors have a visibly changed return series (R² under 95% between the two releases). Updating only those moves par by [[followups/me20/turnover/drivers/only_badly_revised:.1%]]. Updating only the others, whose series look the same, moves it by [[followups/me20/turnover/drivers/only_the_rest:.1%]]. Akey, Robertson and Simutin (2026) show that revisions of the Fama-French factors change alphas. We know of no study of what they do to optimized weights. A backtest on one file cannot see it. Anyone who reports an optimized portfolio on a revised library can rerun it on the last few releases and print the spread.

The next table shows whether the corrections also raise measured performance. The investor decides each year with the first release that contains the year before. The predictors are the same in all columns, and returns are before costs.

| Investor | Decides on the archived release, paid by the next one | Decides on the archived release, paid by the newest | Decides on the newest, paid by the newest | 95% interval, last column minus the one before |
|---|---|---|---|---|
| Equal weights, without small stocks | [[claims/replay/me20/equal/paid by next:.2f]] | [[claims/replay/me20/equal/archived:.2f]] | [[claims/replay/me20/equal/latest:.2f]] | [[claims/replay/me20/equal/gap_low:.2f]] to [[claims/replay/me20/equal/gap_high:.2f]] |
| Par, without small stocks | [[claims/replay/me20/par/paid by next:.2f]] | [[claims/replay/me20/par/archived:.2f]] | [[claims/replay/me20/par/latest:.2f]] | [[claims/replay/me20/par/gap_low:.2f]] to [[claims/replay/me20/par/gap_high:.2f]] |
| Equal weights, value weighted | [[claims/replay/vwforce/equal/paid by next:.2f]] | [[claims/replay/vwforce/equal/archived:.2f]] | [[claims/replay/vwforce/equal/latest:.2f]] | [[claims/replay/vwforce/equal/gap_low:.2f]] to [[claims/replay/vwforce/equal/gap_high:.2f]] |
| Par, value weighted | [[claims/replay/vwforce/par/paid by next:.2f]] | [[claims/replay/vwforce/par/archived:.2f]] | [[claims/replay/vwforce/par/latest:.2f]] | [[claims/replay/vwforce/par/gap_low:.2f]] to [[claims/replay/vwforce/par/gap_high:.2f]] |
| Par, as in the original papers | [[claims/replay/op/par/paid by next:.2f]] | [[claims/replay/op/par/archived:.2f]] | [[claims/replay/op/par/latest:.2f]] | [[claims/replay/op/par/gap_low:.2f]] to [[claims/replay/op/par/gap_high:.2f]] |

Revisions hardly change equal weights. The optimized portfolio looks better with the newest release in all three constructions, and in two of them the interval leaves out zero. Five years are too few for a formal claim.

A sharper test on [[followups/me20/revisions/observations]] pairs of predictor and release does not explain the gap. The optimized weights follow the revisions: the rank correlation with the change in a predictor's past mean is [[followups/me20/revisions/rank_correlation_past_weight/value:.2f]] (95% interval [[followups/me20/revisions/rank_correlation_past_weight/low:.2f]] to [[followups/me20/revisions/rank_correlation_past_weight/high:.2f]]). But a revision of the past says nothing about the revision of the following year ([[followups/me20/revisions/rank_correlation_past_future/value:.2f]], [[followups/me20/revisions/rank_correlation_past_future/low:.2f]] to [[followups/me20/revisions/rank_correlation_past_future/high:.2f]]). Chance or better forecasts from corrected data remain possible reasons. Every other number on this page uses the newest release, and the table above shows the size of the difference for 2021 to 2025.

## The seven claims

| Claim | Result | Verdict |
|---|---|---|
| 1. Publication lowers premia, beyond the calendar | likelihood ratio [[publication/me20/published/lr_publication:.1f]], cut-off 9 | not supported |
| 2a. Pricing the evidence gives a better direction | Sharpe gap [[claims/me20/priced over par, Sharpe/gap:.2f]], p = [[claims/p/2a direction:.2f]] | not supported |
| 2b. Rescaling by the own live record beats par and priced | gaps in utility [[claims/me20/par own record over par, utility/gap:.3f]] and [[claims/me20/par own record over priced, utility/gap:.3f]], p = [[claims/p/2b own record:.3f]], after Holm [[claims/p_holm/2b own record:.3f]] | better than par; not significant against both after the correction |
| 3. More than half of the usual Sharpe ratio is gone | [[claims/ledger/share_gone:.0%]] gone, 95% interval [[claims/ledger/share_interval/0:.0%]] to [[claims/ledger/share_interval/1:.0%]] | **supported** |
| 4. The cost-aware priced portfolio survives | p = [[claims/p/4 survival:.4f]], after Holm [[claims/p_holm/4 survival:.4f]]; deflated Sharpe ratio [[claims/claim_4/deflated_sharpe:.2f]], needed 0.95 | above zero; the second condition is not met |
| 5a. Cost-aware beats cost-blind | gap [[claims/me20/cost-aware par over cost-blind par, net Sharpe (main)/gap:.2f]], after Holm [[claims/p_holm/5a cost-aware:.4f]] | **supported** |
| 5b. With costs, pricing the evidence helps | gap [[claims/me20/cost-aware priced over cost-aware par, net Sharpe (main)/gap:.2f]], p = [[claims/p/5b priced with costs:.2f]] | not supported |

The cut-off in claim 1 is stricter than a 5% test. It gave no false positive in 120 synthetic worlds without a publication effect. It found a halving in [[power_worth/publication/rejected]] of [[power_worth/publication/worlds]] worlds, a retention of 0.8 in [[power_worth_extra/weak 0.8/rejected]] of [[power_worth_extra/weak 0.8/worlds]], and one of 0.9 in [[power_worth_extra/weak 0.9/rejected]] of [[power_worth_extra/weak 0.9/worlds]]. The test therefore detects large effects of publication, not small ones. The worlds come from the same model family as the estimator, and the error rates hold for that family.

The data do not determine how many live months one backtest month is worth. The estimate for the primary construction runs from [[publication/me20/interval/worth/0:.1f]] to [[publication/me20/interval/worth/2:.1f]]. It depends on how unequal the decay is across predictors.

Claim 2b is not evidence of decay. In worlds where premia never change, rescaling helps just as often. Par holds too much because its weights treat estimated premia and correlations as known.

## How the cost-aware portfolio works

It minimizes `w'Rw/2 - m'w + sum_k h_k |a_k'w|`. The last term is the trading cost itself: `a_k'w` is the trade in one stock in one month after all predictors' orders have canceled, and `h_k` is half its spread. The problem is convex. The solver stops when a dual bound certifies the answer to within 0.1% of the portfolio's value before costs. [THEORY.md](THEORY.md) has six propositions with proofs. Putting costs into the objective follows DeMiguel, Martín-Utrera, Nogales and Uppal (2020). [Grandjean (GitHub, December 2026)](https://github.com/MathisGrandjean/factor-zoo-strategy) built a similar portfolio: 145 published anomalies of another library, KNS shrinkage, and netted costs inside the optimizer at a flat 10 basis points. The net Sharpe ratio there rises from 0.41 to 0.80 when the optimizer sees the costs. Our result agrees with it, with stock-level spreads, and adds the certificate, the learned strength and the separate test years.

The costs use public data only. For the average predictor they give [[reproduction/4/ours:.0f]] basis points a month in 1986 to 2005 and [[reproduction/7/ours:.0f]] after 2005. Chen and Velikov (2023), who use intraday data, report [[reproduction/4/published]] and [[reproduction/7/published]].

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

- **Cost estimates.** The gain of this work is [[page/gain/priced, cost-aware/net:.1f]]% a year at 10% risk with the main spread correction, [[page/middle/ours:.1f]]% with the smaller one (37.5 basis points) and [[page/dear/ours:.1f]]% with uncorrected spreads.
- **Costs outside the model.** Price impact, fees for borrowing stocks, taxes, and price drift inside a month. The portfolio holds about [[page/short_per_dollar:.0f]] dollars short for each dollar invested at 10% risk; a borrowing fee of [[practical/priced, cost-aware/fee_that_kills_it_percent_a_year:.1f]]% a year on them equals the whole gain.
- **Comparisons.** At the same risk, the lead of this work is [[page/lead_over_usual_aware/gap:.1f]] points a year over the standard method that also plans for costs (95% range [[page/lead_over_usual_aware/low:.1f]] to [[page/lead_over_usual_aware/high:.1f]]) and [[page/lead_over_equal/gap:.1f]] points over equal weights ([[page/lead_over_equal/low:.1f]] to [[page/lead_over_equal/high:.1f]]). Both ranges include zero. The US stock market gained [[page/market:.1f]]%. Most of the gain over the standard method that ignores costs comes from planning for them.
- **The fall of premia after 2005** is measured here; its cause is not.
- **Order of the analysis.** The cost code was corrected in three places after the test years had been loaded, and before any result after costs had been computed for them: yes/no signals now have both legs, a signal whose legs cannot be rebuilt pays a typical turnover, and the trades of rescaled portfolios are charged.
- Legs are equal weighted, also where the published portfolio is value weighted.
- Size is not public. The universe without small stocks is approximated by dollar volume when costs are computed. The returns come from the published files.
- Publication is known by year only, and working papers circulate earlier.
- The library was selected by its authors after 2018, so all results are conditional on that selection.
- The break in 2006 is taken from earlier papers. The data prefer a start between about 2003 and 2009 (figure [break_year](figures/break_year.png)).

## Data, credit, and license

Returns, publication years and firm-level signals come from [Open Source Asset Pricing](https://huggingface.co/datasets/OpenSourceAP/CrossSection), Chen and Zimmermann (2022), *Critical Finance Review* 11(2), 207 to 264, license CC BY 4.0. This repository holds no raw data. It stores results derived from them in `results/`: returns, weights, costs and forecasts of portfolios and signals, and statistics of these. For the example it also stores single-stock trades with half their spreads, without stock names (`examples/one_decision.npz`). Benchmark factors come from the Kenneth R. French Data Library. The second data set is [Global Factor Data](https://jkpfactors.com), Jensen, Kelly and Pedersen (2023), license CC BY-NC 4.0. The results derived from it are `results/second_market.json` and the entries that begin with `second_market` in `results/numbers.json`. They are under CC BY-NC 4.0, not MIT: no commercial use. All sources are in [SOURCES.md](SOURCES.md). The [MIT license](../LICENSE) covers the code, not the data or the results derived from them.
