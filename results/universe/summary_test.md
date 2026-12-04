| Strategy | Seeds | Cum. return | Ann. return | Ann. vol | Sharpe | Max DD | Avg turnover |
|---|---|---|---|---|---|---|---|
| Equal weight | 1 | 74.8% | 11.9% | 16.5% | 0.68 | -28.2% | 0.9% |
| Uniform incl. cash | 1 | 68.3% | 11.0% | 15.2% | 0.69 | -26.2% | 0.8% |
| MVO (monthly) | 1 | 27.7% | 5.0% | 16.8% | 0.29 | -27.8% | 5.0% |
| SPY buy & hold | 1 | 94.4% | 14.3% | 21.1% | 0.63 | -33.7% | 0.0% |
| ppo_log_multi | 3 | 66.6% ± 1.0% | 10.8% ± 0.1% | 15.3% ± 0.1% | 0.67 ± 0.01 | -26.6% ± 0.2% | 2.0% ± 0.8% |
| ppo_log_stocks | 3 | 90.2% ± 2.1% | 13.8% ± 0.3% | 17.6% ± 0.0% | 0.73 ± 0.01 | -30.1% ± 0.1% | 1.6% ± 0.9% |

| Agent | Sharpe vs uniform-incl-cash (t-test p) | Sharpe vs EW (t-test p) | Ann. log-return diff vs EW | 95% block-bootstrap CI | bootstrap P(diff<=0) |
|---|---|---|---|---|---|
| ppo_log_multi | 0.103 | 0.213 | -0.96% | [-1.95%, 0.07%] | 0.969 |
| ppo_log_stocks | 0.034 | 0.026 | 1.68% | [-0.87%, 4.19%] | 0.095 |
