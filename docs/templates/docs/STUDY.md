# The study in short

The [front page](../README.md) has the main picture, the equations and an example. This page has the evidence and the charts. [Details](DETAILS.md) has everything else.

## Who needs this

In a 2019 survey of 178 large investors, [58% used "smart beta" strategies](https://www.lseg.com/en/media-centre/press-releases/ftse-russell/2019/global-smart-beta-adoption-reaches-record-high-58-percent), funds that follow signals of this kind. They can use such a test before they invest. Regulators look at the same problem from the other side. In 2023 the US regulator [charged nine advisers](https://www.sec.gov/news/press-release/2023-173) for advertising hypothetical results without the required safeguards.

## The evidence

- **Size.** Up to [[page/evidence/signals_most]] signals and [[page/evidence/months]] test months for US stocks, with [[page/evidence/portfolios]] ways to build the portfolio ([table](../results/table_study_me20.csv), [two more](../results/learned_aware.json)). The five main ones are in the first chart. The question whether publication makes signals fade is also examined in Japan, in Asia and Oceania, and in Thailand. In none of them does the effect reach the cut-off of the test ([results](../results/second_market.json)).
- **Named rivals.** The method of [Kozak, Nagel and Santosh (2020)](https://doi.org/10.1016/j.jfineco.2019.06.008), called "standard method" or "KNS" here, boosted decision trees ([Ke et al. 2017](https://github.com/microsoft/LightGBM)), random features (Rahimi and Recht 2007), and an equal split.
- **A published number reproduced.** [Chen and Welch (2026)](https://arxiv.org/abs/2607.06502) report a typical gain of [[page/evidence/published:.2f]]% a month for [[page/evidence/copied_signals]] signals. Our data gave [[page/evidence/reproduced:.2f]]% ([comparison](../results/reproduction.json)).
- **Claims.** The [protocol](PROTOCOL.md) states seven claims about the test years, and [one table](DETAILS.md#the-seven-claims) reports all of them.
- **Error rate.** In [[page/evidence/quiet_worlds]] simulated markets where publication changes nothing, our test for its effect gave [[page/evidence/false_alarms]] false positives ([runs](../results/power_worth.csv)).
- **Proofs and reruns.** Six mathematical statements are [proved](THEORY.md). [One program](../reproduce.py) rebuilds every number, and [[page/evidence/tests]] [automatic tests](../tests) guard the code.


## The four rules

![Four small pictures. One: signals enter only after publication, [[page/evidence/signals_2006]] in 2006 and up to [[page/evidence/signals_most]] later. Two: a buy order of 100 and a sell order of 80 become one order of 20. Three: a trade is made when its gain is larger than its cost. Four: data up to 2005 are for building, 2006 to 2025 only for the test.](images/how.png)

1. **Wait until published.** A signal enters only after its paper appeared: [[page/evidence/signals_2006]] in 2006, up to [[page/evidence/signals_most]] later.
2. **Cancel opposite orders.** One signal says buy 100 shares, another says sell 80. The portfolio buys 20 and pays for 20, not for 180.
3. **Skip costly trades.** A trade must bring more than it costs. In fact, all trades are weighed together. This and rule 2 are what "plans for costs" means in the pictures.
4. **Separate the test years.** The model was built on the data to 2005. The years 2006 to 2025 are the test.

The portfolio buys stocks that the signals favor and bets against stocks they warn about.


**What is new here.** A model that learns from the data how much of a past gain to believe, and whether gains from before publication deserve less belief. Costs for every single stock. For every portfolio, a proven bound on the distance from the optimum.

## Three charts

![Bar chart of the yearly gain after costs, ignoring costs against planning for costs. This work: [[page/gain/priced/net:.1f]] against [[page/gain/priced, cost-aware/net:.1f]] percent. Standard method: [[page/gain/KNS/net:.1f]] against [[page/gain/KNS, cost-aware/net:.1f]]. Random features: 0.0 against [[page/gain/Fourier ridge, cost-aware/net:.1f]]. Decision trees: [[page/gain/trees/net:.1f]] against [[page/gain/trees, cost-aware/net:.1f]]. An equal split, which does not plan: [[page/gain/equal/net:.1f]]. The US stock market at the same risk: [[page/market:.1f]].](images/result_costs.png)

*How to read it: longer bars are better. Every bar has paid the trading costs. The orange ones ignored them when they chose their trades, the blue ones planned for them. The orange bar of the standard method is the [[page/dollars/usual:.2f]] dollars of the picture on the front page. All results are at the same risk, ups and downs of 10% a year. The black line under a bar is the range that 20 years of data cannot rule out (95%). Planning for costs helped all four methods that tried it, so most of the gain over the standard method comes from the planning. Technical names: the standard method is a ridge regression by Kozak, Nagel and Santosh (KNS), the random features are Fourier features, and the trees are boosted.*

![Step chart for the standard method. The usual test shows [[page/usual_test:.1f]] percent a year. Paying for trading takes away [[page/parts/no costs:.1f]] points, leaving out the tiniest stocks [[page/parts/original construction with small stocks:.1f]], choosing settings in advance [[page/parts/tuning afterwards:.1f]], waiting for publication [[page/parts/unpublished predictors:.1f]]. The realistic test leaves [[page/realistic_test:.1f]] percent.](images/result_realistic.png)

*How to read it: start at the top. Each orange bar is what one demand of real life takes away. "No hindsight" means that the settings are chosen in advance. The [[page/dollars/paper:.2f]] dollars in the picture on the front page ignore only one of them, paying for trading. That is why they stand for less than [[page/usual_test:.0f]]% a year.*

![Bar chart of the average gain of one signal in percent a month. Signals already published by 2005: [[page/month/published by 2005: before publication/bp:.2f]] before publication, [[page/month/published by 2005: 2006 on/bp:.2f]] from 2006. Signals not published until 2008 or later: [[page/month/published 2008 or later: to 2005/bp:.2f]] up to 2005, [[page/month/published 2008 or later: 2006 to publication/bp:.2f]] from 2006 while still unpublished.](images/result_fading.png)

*How to read it: "before" means before publication. The signals on the right were published in 2008 or later, and their orange bar stops at publication. Black lines are 95% ranges, and costs are not yet paid. A common explanation is that signals fade once they are published, because everybody starts to use them. The signals on the right faded before they were published, so publication alone does not explain the fall.*


These are the real monthly results of the study, sized to the same risk: ups and downs of about 10% in a typical year. The US stock market swings more than that. Sized the same way, it gained [[page/market:.1f]]% a year above interest on cash, and our portfolio [[page/gain/priced, cost-aware/net:.1f]]%. The two are different bets: when the market moved by 10%, our portfolio moved with it by about [[page/move_with_market:.0f]]%. All amounts leave out interest on cash.

## Scope

All numbers are for US stocks from 2006 to 2025 and depend on estimated trading costs. Price impact and fees for borrowing stocks are outside the model. [Scope and conditions](DETAILS.md#scope-and-conditions) gives the results for other cost estimates, the ranges of all comparisons and the size of the missing costs.
