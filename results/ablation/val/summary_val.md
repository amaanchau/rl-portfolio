| Strategy | Seeds | Cum. return | Ann. return | Ann. vol | Sharpe | Max DD | Avg turnover |
|---|---|---|---|---|---|---|---|
| Equal weight | 1 | 36.7% | 17.0% | 14.4% | 1.09 | -16.5% | 0.7% |
| Uniform incl. cash | 1 | 32.3% | 15.1% | 12.8% | 1.10 | -14.8% | 0.6% |
| MVO (monthly) | 1 | 49.4% | 22.3% | 17.3% | 1.16 | -13.9% | 3.9% |
| SPY buy & hold | 1 | 24.2% | 11.5% | 15.0% | 0.73 | -19.3% | 0.0% |
| ppo_log_g099 | 5 | 32.6% ± 0.7% | 15.2% ± 0.3% | 12.8% ± 0.0% | 1.11 ± 0.02 | -14.7% ± 0.2% | 1.2% ± 0.7% |
| ppo_log_noma | 5 | 32.2% ± 0.3% | 15.0% ± 0.1% | 12.8% ± 0.1% | 1.10 ± 0.01 | -14.8% ± 0.3% | 1.6% ± 1.0% |

| Agent | Sharpe vs uniform-incl-cash (t-test p) | Sharpe vs EW (t-test p) | Ann. log-return diff vs EW | 95% block-bootstrap CI | bootstrap P(diff<=0) |
|---|---|---|---|---|---|
| ppo_log_g099 | 0.384 | 0.161 | -1.52% | [-3.17%, 0.75%] | 0.899 |
| ppo_log_noma | 0.974 | 0.237 | -1.66% | [-3.39%, 0.69%] | 0.908 |
