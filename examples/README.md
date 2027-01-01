# Examples

`plan_a_portfolio.py` makes one real decision of the study in small. It chooses how much money follows each of twelve published signals, once ignoring trading costs and once planning for them. `plan_a_portfolio.ipynb` is the same with its output saved, so you can read it without running anything.

`one_decision.npz` holds what an investor knew at the end of 2024: expected gains, risk, and which trades the signals had asked for in the 24 months before, with half the bid-ask spread of each. Stocks have no names in it, and there are no prices. It was cut from the study by [example_case.py](../scripts/example_case.py). The signals and spreads come from [Open Source Asset Pricing](https://huggingface.co/datasets/OpenSourceAP/CrossSection) (Chen and Zimmermann, CC BY 4.0).

## With your own signals

```python
from evidence.costaware import solve

found = solve(risk, premium, trades, half_spread)
found.weights     # how much follows each signal
found.gap         # at most this far from the best possible value
```

| You supply | Form |
|---|---|
| `premium` | expected gain of each signal per period |
| `risk` | how the signals move together: a covariance matrix, with something added to its diagonal for safety |
| `trades` | one row per stock and month, one column per signal: the change of the stock's weight that one unit of the signal asks for |
| `half_spread` | for each row, half the gap between buying and selling price as a share of the price, divided by the number of months |

Use the same period for `premium`, `risk` and costs, for example one month. In the study each signal is first divided by its own volatility, so `premium` is a monthly Sharpe ratio and `risk` a correlation matrix plus a constant.

## Scope

- Costs are proportional to the size of a trade. Price impact of large orders and fees for borrowing stocks are outside the model.
- The weights are chosen once per period, and past trades stand in for the coming ones.
- `found.gap` bounds the distance from the best value for the given `premium` and `risk`.
