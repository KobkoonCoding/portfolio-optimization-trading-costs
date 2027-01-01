# Trade only what pays: after trading costs

Portfolio optimization in Python: a method that decides how much money follows each stock signal, tested on 20 years of real data.

**What it is good for:** checking a stock strategy before money goes in, and making only the trades that are worth their cost. Large investors face this when they follow published signals: simple rules that say which stocks should do well, such as "last year's winners keep rising" ([who needs this](docs/STUDY.md#who-needs-this)).

Tested with up to [[page/evidence/signals_most]] signals on real data of US stocks. Research, not investment advice.

![One dollar from 2006 to 2025. On paper, a standard method turns it into [[page/dollars/paper:.2f]] dollars. After trading costs, [[page/dollars/usual:.2f]] are left. Two blue lines plan for the costs: the standard method ends at [[page/dollars/usual_aware:.2f]] dollars, this work at [[page/dollars/ours:.2f]]. The lead of this work over the standard method is [[page/lead_over_usual_aware/gap:.1f]] points a year, 95% range [[page/lead_over_usual_aware/low:.1f]] to [[page/lead_over_usual_aware/high:.1f]].](docs/images/main.gif)

*White and orange are the same portfolio, before and after it pays for its trades; the shaded part is the cost. The blue ones plan for their costs and have paid them too. The lead is that of this work over the blue standard method.*

By Kobkoon Janngam, mathematician and machine learning researcher, [kobkoon.optimizecoe.com](https://kobkoon.optimizecoe.com)

## Three results

- **$[[page/dollars/usual:.2f]] → $[[page/dollars/ours:.2f]].** One dollar in a 20-year test, after estimated trading costs: with a standard method that ignores them, and with this work. The standard method reaches $[[page/dollars/usual_aware:.2f]] when it plans for the costs as well; the lead of this work over that is [[page/lead_over_usual_aware/gap:.1f]] points a year (95% range [[page/lead_over_usual_aware/low:.1f]] to [[page/lead_over_usual_aware/high:.1f]]).
- **[[page/planning/gained]] of [[page/planning/tried]] methods gained** when costs became part of the decision, by [[page/planning/least:.1f]] to [[page/planning/most:.1f]] points a year.
- **Up to [[page/evidence/signals_most]] signals** in one portfolio, with the cost of every trade worked out stock by stock.

## What this project contains

- **Real data.** [[data_size/millions:.1f]] million monthly records of US stocks, turned into [every trade the signals ask for, and its cost](src/evidence/costs.py).
- **A solver with a guarantee.** [The solver](src/evidence/costaware.py) plans for every single stock and reports how far its answer can be from the best one. [Six propositions with proofs](docs/THEORY.md).
- **A model that learns how much to believe.** [The model](src/evidence/model.py) decides from the data how much of a past gain to expect again.
- **A link to published results.** The data and code repeat [the typical gain of a signal](docs/STUDY.md#the-evidence) in Chen and Welch (2026): [[page/evidence/reproduced:.2f]]% a month.

## Try it

With Python 3.12 and a new environment:

```
git clone https://github.com/KobkoonCoding/portfolio-optimization-trading-costs
cd portfolio-optimization-trading-costs
pip install -r requirements.txt -e .
python examples/plan_a_portfolio.py
```

This takes seconds after the installation. It makes one real decision of the study in small: twelve signals, as known at the end of 2024.

```
% a year         gain  costs  left
ignores costs    12.5    7.6   4.9
plans for costs  10.2    2.5   7.7
```

<p align="center"><img src="examples/planned_portfolio.png" width="480" alt="Bars for twelve signals. Signals that change quickly, such as raised forecasts, almost vanish once costs are planned for. Slow ones, such as high gross profit, grow."></p>

*Signals that change every month shrink, slow ones grow. All numbers here are expectations before the year began, not results.*

[Use it with your own signals](examples/README.md) · [the same example as a notebook](examples/plan_a_portfolio.ipynb)

## How does it work?

<p align="center"><img src="docs/images/card.png" width="600" alt="The project on one card: one dollar becomes [[page/dollars/usual:.2f]], [[page/dollars/usual_aware:.2f]] or [[page/dollars/ours:.2f]] dollars, the third equation explained below, and its five lines of code."></p>

**What the investor keeps** is the gain of the signals minus the cost of trading:

```math
\underbrace{w^\top r}_{\text{gain of the signals}} \; - \; \underbrace{\sum_k h_k \, |a_k^\top w|}_{\text{cost of trading}}
```

Here $w$ is how much money follows each signal, and $r$ is what each signal gains. For stock $k$, $`a_k^\top w`$ is what must be bought or sold. If one signal says buy 100 and another says sell 80, only 20 are traded. $`h_k`$ is the cost per dollar traded: half the gap between the buying and the selling price.

**The usual way** looks for a high gain at low risk. It chooses the $w$ that makes this large:

```math
\underbrace{m^\top w}_{\text{expected gain}} \; - \; \underbrace{\tfrac{1}{2} \, w^\top R \, w}_{\text{risk}}
```

$m$ is the gain expected from each signal, learned from the past. $R$ says how the signals move together: bets that rise and fall together count as more risk (with a margin for what the past cannot tell). The cost of trading does not appear, so the method trades too much.

**Our way** puts the cost inside the decision, an idea from [earlier work](https://doi.org/10.1093/rfs/hhz085):

```math
\underbrace{m^\top w}_{\text{expected gain}} \; - \; \underbrace{\tfrac{1}{2} \, w^\top R \, w}_{\text{risk}} \; - \; \underbrace{\sum_k h_k \, |a_k^\top w|}_{\text{cost of trading}}
```

The last term makes the difference: a trade now has to earn more than it costs. Trades of the past 24 months stand in for the coming ones. Both blue lines use this term. They differ in how they learn $m$: ours [lets the data decide](docs/THEORY.md) how much of a past gain to believe.

## Results

Gain in percent a year after trading costs, 2006 to 2025, above interest on cash. Every portfolio is made larger or smaller until its ups and downs are 10% a year, so all carry the same risk.

| Method | Ignores costs | Plans for costs | 95% range when planning | Step |
|---|---|---|---|---|
| **This work** | [[page/gain/priced/net:.1f]] | **[[page/gain/priced, cost-aware/net:.1f]]** | [[page/gain/priced, cost-aware/low:.1f]] to [[page/gain/priced, cost-aware/high:.1f]] | `study` |
| Standard method (Kozak, Nagel, Santosh) | [[page/gain/KNS/net:.1f]] | [[page/gain/KNS, cost-aware/net:.1f]] | [[page/gain/KNS, cost-aware/low:.1f]] to [[page/gain/KNS, cost-aware/high:.1f]] | `study` |
| Random features (a network with random inner weights) | 0.0 | [[page/gain/Fourier ridge, cost-aware/net:.1f]] | [[page/gain/Fourier ridge, cost-aware/low:.1f]] to [[page/gain/Fourier ridge, cost-aware/high:.1f]] | `learned-aware` |
| Decision trees | [[page/gain/trees/net:.1f]] | [[page/gain/trees, cost-aware/net:.1f]] | [[page/gain/trees, cost-aware/low:.1f]] to [[page/gain/trees, cost-aware/high:.1f]] | `learned-aware` |
| Same amount on every signal | [[page/gain/equal/net:.1f]] | | | `study` |

Planning for costs raised the gain of every method, by [[page/planning/least:.1f]] to [[page/planning/most:.1f]] points a year. At the same risk, the US stock market gained [[page/market:.1f]]%. The lead of this work is [[page/lead_over_usual_aware/gap:.1f]] points over the standard method that plans for costs (95% range [[page/lead_over_usual_aware/low:.1f]] to [[page/lead_over_usual_aware/high:.1f]]) and [[page/lead_over_equal/gap:.1f]] points over the same amount on every signal ([[page/lead_over_equal/low:.1f]] to [[page/lead_over_equal/high:.1f]]).

`python reproduce.py table` computes this table again from stored monthly returns in seconds. `python reproduce.py full` starts from nothing, downloads about 2 GB and takes about four hours; the last column names the step inside it. [The study in short, with charts](docs/STUDY.md) · [all results and conditions](docs/DETAILS.md)

## Scope

The study covers US stocks without the smallest ones, from 2006 to 2025, and charges half the bid-ask spread for every trade. Spreads are public estimates, corrected for their known upward bias; the gain of this work runs from [[page/dear/ours:.1f]]% a year with uncorrected spreads to [[page/gain/priced, cost-aware/net:.1f]]% with the main correction. Price impact and fees for borrowing stocks are outside the model. [Scope and conditions](docs/DETAILS.md#scope-and-conditions)

## Built on

Trading costs inside the decision follow [DeMiguel and others (2020)](https://doi.org/10.1093/rfs/hhz085); [Grandjean (2026)](https://github.com/MathisGrandjean/factor-zoo-strategy) builds a similar portfolio. The standard method is by [Kozak, Nagel and Santosh (2020)](https://doi.org/10.1016/j.jfineco.2019.06.008). Ours are the way to learn $m$, the bound on the error of the solver, and the test. Data: [Open Source Asset Pricing](https://huggingface.co/datasets/OpenSourceAP/CrossSection) by Chen and Zimmermann (CC BY 4.0). [All sources](docs/SOURCES.md)

```bibtex
@software{janngam2026tradingcosts,
  author = {Janngam, Kobkoon},
  title  = {Trade only what pays: after trading costs},
  year   = {2026},
  url    = {https://github.com/KobkoonCoding/portfolio-optimization-trading-costs}
}
```

License: [MIT](LICENSE) for the code. Results and example data follow [the licenses of their sources](docs/DETAILS.md#data-credit-and-license).
