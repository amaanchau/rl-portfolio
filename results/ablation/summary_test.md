| Strategy | Seeds | Cum. return | Ann. return | Ann. vol | Sharpe | Max DD | Avg turnover |
|---|---|---|---|---|---|---|---|
| Equal weight | 1 | 106.4% | 15.6% | 19.8% | 0.73 | -33.3% | 0.9% |
| Uniform incl. cash | 1 | 92.3% | 14.0% | 17.6% | 0.75 | -30.0% | 0.8% |
| MVO (monthly) | 1 | 51.3% | 8.7% | 24.8% | 0.33 | -35.4% | 4.9% |
| SPY buy & hold | 1 | 94.4% | 14.3% | 21.1% | 0.63 | -33.7% | 0.0% |
| ppo_log_g099 | 5 | 90.8% ± 1.5% | 13.8% ± 0.2% | 17.6% ± 0.0% | 0.74 ± 0.01 | -30.2% ± 0.3% | 1.3% ± 0.6% |
| ppo_log_noma | 5 | 89.9% ± 2.3% | 13.7% ± 0.3% | 17.6% ± 0.0% | 0.73 ± 0.01 | -29.8% ± 0.2% | 1.7% ± 1.0% |

| Agent | Sharpe vs uniform-incl-cash (t-test p) | Sharpe vs EW (t-test p) | Ann. log-return diff vs EW | 95% block-bootstrap CI | bootstrap P(diff<=0) |
|---|---|---|---|---|---|
| ppo_log_g099 | 0.118 | 0.716 | -1.57% | [-3.18%, 0.22%] | 0.961 |
| ppo_log_noma | 0.096 | 0.758 | -1.66% | [-3.37%, 0.30%] | 0.957 |
