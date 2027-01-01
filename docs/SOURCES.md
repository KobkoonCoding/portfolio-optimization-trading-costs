# Sources

## Data
| Source | What it gives | License |
|---|---|---|
| [Open Source Asset Pricing, releases 2021.03 to 2026.10](https://huggingface.co/datasets/OpenSourceAP/CrossSection) (Chen and Zimmermann 2022, *Critical Finance Review* 11(2), 207-264) | 212 predictors: monthly long-short returns in several constructions, publication years, firm-level signals, archived releases | CC BY 4.0 |
| [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | market, size, value, profitability, investment, momentum, bill rate | free download, not redistributed here |
| [Global Factor Data](https://jkpfactors.com) (Jensen, Kelly and Pedersen 2023) | factors of the US, Japan, Asia and Oceania, and Thailand for the [second data set](PROTOCOL.md#data) | CC BY-NC 4.0; raw data not redistributed, derived results in `results/second_market.json` |

## Closest work
| Paper | Used for |
|---|---|
| Kozak, Nagel, Santosh (2020), "Shrinking the cross-section", *JFE* 135(2) | prior, ridge and its cross-validation; the par investor |
| McLean, Pontiff (2016), "Does academic research destroy stock return predictability?", *Journal of Finance* 71(1) | returns 26% lower out of sample and 58% lower after publication; the difference, about 32%, is attributed to publication |
| Jensen, Kelly, Pedersen (2023), "Is there a replication crisis in finance?", *Journal of Finance* 78(5) | [hierarchical Bayesian pooling of evidence before and after publication](https://research-api.cbs.dk/ws/portalfiles/portal/95651880/theis_ingerslev_jensen_et_al_is_there_a_replication_crisis_in_finance_publishersversion.pdf) |
| [Chen, Welch (2026), "What useful alphas?"](https://arxiv.org/abs/2607.06502) | drop after 2005; numbers for the reproduction |
| [Meng, Chen (2026), "Published return predictors from machine learning to large language models"](https://arxiv.org/abs/2605.23905) | retention by publication vintage |
| [Gonçalves, Loudis, Ogden (2026), "Real time investor alphas and the survival of the anomaly zoo"](https://portal.northernfinanceassociation.org/viewp.php?n=2240218512) | one anomaly in real time earns about zero |
| [Esakia, Goltz (2026), "What drives the performance of machine learning factor strategies?"](https://wp.lancs.ac.uk/fofi2026/files/2026/03/FoFI-2026-012-Mikheil-Esakia.pdf) | sequential removal of hindsight, small stocks, costs |
| [Dadoo, Gao (2026), "Do anomalies die when they are published?"](https://doi.org/10.13021/jssr2026.5634), *Journal of Student-Scientists' Research* 8 | same library to 2024: stacked comparison with not-yet-published predictors, -0.37 without and -0.05 with cohort-by-year effects. Closest to claim 1; published as an abstract. |
| Choy, Lewis, Tan (2023), "Can the changes in fundamentals explain the attenuation of anomalies?", [*JFE* 149(2)](https://doi.org/10.1016/j.jfineco.2023.04.005) | momentum, investment and profitability faded with changes in fundamentals; publication does not explain it |
| Brogaard, Nguyen, Putniņš, Zhang (December 2023), ["What drives anomaly decay?"](https://www.aeaweb.org/conference/2024/program/paper/SNQSBFkB) | decay comes mainly with liquidity: decimalization 61%, other market changes 28%, publication 11% (0.14% a month, significant). |
| [Chen, Lopez-Lira, Zimmermann (2025), "Does peer-reviewed research help predict stock returns?"](https://arxiv.org/abs/2212.10317) | appendix IA.6: publication and calendar breaks "hard to separate" predictor by predictor |
| [Zhang et al. (2026), "When alpha disappears"](https://arxiv.org/abs/2605.23959) | one-switch leakage benchmark |
| [Barendse, Cheng (2026), "Sharpe ratio inference after machine learning"](https://arxiv.org/abs/2611.29747) | inference with learned signals |
| [Scheuch, Voigt (2026), "The construction premium"](https://arxiv.org/abs/2612.01559) | alpha depends on construction choices |
| [Chen, Velikov (2023), "Zeroing in on the expected returns of anomalies", *JFQA*](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/945133D5A3ECEEAF466AEE91551FD225/S0022109022000874a.pdf/zeroing-in-on-the-expected-returns-of-anomalies.pdf) | bias of low-frequency spreads (25 to 50 basis points), turnover and cost averages for checking the cost code |
| DeMiguel, Martín-Utrera, Nogales, Uppal (2020), "A transaction-cost perspective on the multitude of firm characteristics", [*RFS* 33(5)](https://doi.org/10.1093/rfs/hhz085) | trades of different characteristics cancel, and their cost is part of the objective |
| [Grandjean (December 2026), "Factor-zoo allocation with transaction costs"](https://github.com/MathisGrandjean/factor-zoo-strategy) (GitHub, no license stated, no code used) | a similar cost-aware portfolio: 145 published anomalies, KNS shrinkage, netted costs in the optimizer; net Sharpe 0.41 to 0.80 |
| Akey, Robertson, Simutin (2026), ["Noisy factors? The retroactive impact of methodological changes on the Fama-French factors"](https://academic.oup.com/rof/article/30/5/1437/8443460), *Review of Finance* 30(5) | related to result 6 in [DETAILS.md](DETAILS.md): returns and alphas depend on when the factor file was downloaded |
| Baldi-Lanfranchi (2024), ["Transaction-cost-aware factors"](http://wp.lancs.ac.uk/fofi2024/files/2024/04/FoFI-2024-163-Federico-Baldi-Lanfranchi.pdf) | single factors built for net returns |
| Ardia, Guidotti, Kroencke (2024), ["Efficient estimation of bid-ask spreads"](https://doi.org/10.1016/j.jfineco.2024.103916), *JFE* 161; [monthly estimates for CRSP stocks](https://doi.org/10.7910/DVN/YAY4H6), CC BY 4.0 | public spread estimates with a smaller error; an optional cost case of the code |
| Lassance, Martín-Utrera (2024), "Has the factor zoo paid off?", [SSRN 4760599](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=4760599) | anomalies added after publication |
| Gao (2026), "Underpowered by construction: why backtests cannot detect Sharpe differences of 0.1", [SSRN 7486559](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7486559) | factorial of look-ahead channels |
| Marrow, Nagel (working paper), "Real-time discovery and tracking of return-based anomalies" | anomalies found and followed in real time |
| Tiberga (2026), "The anachronistic testing-date bias of machine learning strategies", [AFA 2027 poster](https://afajof.org/management/viewp.php?n=265916) | methods that did not exist yet |

## Methods
| Source | Used for |
|---|---|
| Bailey, López de Prado (2014), "The deflated Sharpe ratio", *Journal of Portfolio Management* 40(5) | correction for the number of strategies |
| Politis, Romano (1994), "The stationary bootstrap", *JASA* 89 | tests and intervals |
| Ledoit, Wolf (2004), "A well-conditioned estimator for large-dimensional covariance matrices" | shrinkage weight of the correlation matrix |
| Corwin, Schultz (2012), "A simple way to estimate bid-ask spreads from daily high and low prices" | the spreads inside the public signals |
| Ehsani, Linnainmaa (2022), "Factor momentum and the momentum factor", *Journal of Finance* 77(3) | momentum baseline |
| Rahimi, Recht (2007), "Random features for large-scale kernel machines" | the "complex" baseline |
| Ke et al. (2017), LightGBM ([MIT license](https://github.com/microsoft/LightGBM)) | boosted trees |
| [SEC press release 2023-173](https://www.sec.gov/news/press-release/2023-173), 11 September 2023 | nine advisers charged over hypothetical performance; who needs such tests |
| [FTSE Russell press release](https://www.lseg.com/en/media-centre/press-releases/ftse-russell/2019/global-smart-beta-adoption-reaches-record-high-58-percent), 10 June 2019 | 58% of 178 asset owners use smart beta; who needs such tests |

## Software
numpy, scipy, pandas, pyarrow, scikit-learn, matplotlib, LightGBM, pytest: exact versions in `requirements.lock`. No code was copied from another repository.
