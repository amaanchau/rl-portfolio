# RL Agent for Stock Portfolio Management

CSCE 642 (Deep Reinforcement Learning) course project by Amaan Chaudhry and Can Ercan.

Each trading day an agent chooses portfolio weights over cash and 8 US large-cap stocks
(AAPL, MSFT, JPM, JNJ, XOM, PG, KO, HD). A 0.1% proportional fee is charged on turnover.
We train PPO and SAC (Stable-Baselines3) on 2010–2017, select checkpoints and hyperparameters
on 2018–2019, and test the frozen agents on 2020–2024. We compare them against equal weight
(a uniform constant-rebalanced portfolio), SPY buy-and-hold, and rolling mean-variance optimisation.

## Setup

Python 3.10+ (developed on 3.12, macOS / Apple M4, CPU only).

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python data.py          # downloads prices from Yahoo Finance into data/prices.csv
```

`data/prices.csv` is committed, so the results can be reproduced even if Yahoo's data changes.

## Reproduce

```bash
bash tune.sh                                  # hyperparameter search (validation set only)
.venv/bin/python tune_summary.py runs_tune    # table of validation Sharpe per config
bash run_all.sh                               # 5 seeds x {PPO, SAC, PPO+DSR}, then evaluate
bash ablate.sh                                # PPO without the moving-average feature, and with gamma = 0.99
bash universe.sh                              # 8 stocks vs 12 assets, then fee sweep and regime breakdown
bash walk_forward.sh                          # retrain PPO before each test year, then compare
```

A single run:

```bash
.venv/bin/python train.py --algo ppo --reward log --seed 0 --steps 300000
.venv/bin/python evaluate.py --runs runs --split test --out results
```

`evaluate.py` writes `results/summary_test.md` (mean ± std over seeds, a t-test and a
block-bootstrap CI against equal weight), `results/equity_test.png`,
`results/weights_*.png` and `results/val_curves.png`.

## Results (test period 2020–2024, 0.1% fee, mean ± std over 5 seeds)

| Strategy | Cum. return | Sharpe | Max drawdown | Avg daily turnover |
|---|---|---|---|---|
| Equal weight (daily rebalanced) | 106.4% | 0.73 | -33.3% | 0.9% |
| Uniform incl. cash (1/9 each) | 92.3% | 0.75 | -30.0% | 0.8% |
| SPY buy & hold | 94.4% | 0.63 | -33.7% | 0.0% |
| MVO (60-day, monthly) | 51.3% | 0.33 | -35.4% | 4.9% |
| PPO, log-return reward | 90.8% ± 1.8% | 0.74 ± 0.01 | -30.1% ± 0.1% | 1.4% ± 0.7% |
| PPO, differential Sharpe reward | 90.3% ± 2.2% | 0.73 ± 0.01 | -30.2% ± 0.2% | 1.9% ± 1.3% |
| SAC, log-return reward | 78.0% ± 10.7% | 0.65 ± 0.09 | -29.3% ± 2.2% | 8.1% ± 7.9% |

None of the agents beats equal weight. The validation-selected policies stay close to the
uniform softmax output (about 1/9 in each stock and in cash). Validation Sharpe falls as
training continues (`results/val_curves.png`), which is overfitting to the 2010–2017 history.
Full tables with significance tests are in `results/summary_test.md`. Validation and
training-period tables are in `results/val/` and `results/train/`, and last-checkpoint (rather
than best-validation) results are in `results/final_ckpt/`. The tuning log is in
`results/tuning_summary.txt` (13 configurations × 2 seeds, selected on validation Sharpe only).

Ablations of the final PPO configuration (`ablate.sh`, same five seeds, results in `results/ablation/`):

| Variant | Val. Sharpe | Test cum. return | Test Sharpe | p vs. final |
|---|---|---|---|---|
| Final (compact state, moving average, gamma = 0.9) | 1.10 ± 0.02 | 90.8% ± 1.8% | 0.74 ± 0.01 | – |
| No moving-average feature | 1.10 ± 0.01 | 89.9% ± 2.3% | 0.73 ± 0.01 | 0.59 |
| gamma = 0.99 | 1.11 ± 0.03 | 90.8% ± 1.5% | 0.74 ± 0.01 | 0.91 |

Neither change makes a difference.

Trained models (best-validation and final checkpoints) are in `runs/` and `runs_ablation/`.

## Why the agents lose: fees, regimes and a wider asset universe

`universe.sh` retrains the final PPO config (3 seeds, 100k steps) on the original 8 stocks and on
a 12-asset universe that adds long-term Treasuries (TLT), gold (GLD), developed ex-US stocks (EFA)
and US REITs (VNQ), then runs the two analyses below. Results are in `results/universe/`,
`results/fees/` and `results/regimes/`.

**Fees are not the reason.** `fee_sweep.py` reruns every strategy on the test years at fees from
0% to 0.5% (agents frozen, trained at 0.1%). Annualised return (Sharpe):

| Strategy | 0% | 0.1% | 0.5% |
|---|---|---|---|
| Equal weight | 15.9% (0.75) | 15.6% (0.73) | 14.5% (0.68) |
| Uniform incl. cash | 14.2% (0.76) | 14.0% (0.75) | 13.0% (0.70) |
| PPO, 8 stocks | 14.2% (0.76) | 13.8% (0.73) | 11.9% (0.64) |
| Equal weight, 12 assets | 12.1% (0.69) | 11.9% (0.68) | 10.8% (0.62) |
| PPO, 12 assets | 11.4% (0.70) | 10.8% (0.67) | 8.5% (0.53) |

Even with free trading PPO trails equal weight. With cheap trading it matches the
uniform-including-cash portfolio, and since it trades about twice as much (1.6% vs. 0.8% a day),
higher fees push it further behind. The agent's average cash weight is about 11% (8 stocks) and
7.6% (12 assets), i.e. 1/9 and 1/13, before the COVID crash, during it and through 2022. It does
not time the market; the gap to equal weight is the cash it always holds.

**Regimes.** `regimes.py` cuts the test years at the COVID crash (2020-02-20 to 2020-03-23), the
recovery, 2021, 2022 and 2023-24. Cumulative return in each regime:

| Strategy | COVID crash | Recovery | 2021 | 2022 | 2023-24 |
|---|---|---|---|---|---|
| Equal weight | -33.2% | 65.5% | 34.8% | -1.5% | 35.4% |
| PPO, 8 stocks | -29.9% | 56.9% | 29.9% | -1.6% | 31.0% |
| Equal weight, 12 assets | -28.1% | 53.9% | 26.1% | -7.3% | 30.0% |
| PPO, 12 assets | -26.5% | 49.5% | 23.3% | -6.7% | 27.2% |
| MVO, 12 assets | -7.3% | 28.9% | 13.6% | 0.8% | -10.5% |

The agents lose less in the crash only because of their fixed cash slice, and give it back in every
rally. More assets lower risk (12-asset PPO has the smallest drawdown of the learned agents) but not
return: bonds and gold lagged in 2020-24, and in 2022 stocks and bonds fell together. With 12 assets
PPO again lands on the uniform portfolio (66.6% test return vs. 68.3% for uniform incl. cash), so a
wider universe on its own does not get it past the equal-weight solution.

**Walk-forward retraining.** Validation Sharpe falls as training continues, so maybe one fixed
2010-2017 training window is the problem. `walk_forward.py` trains a fresh PPO agent before each
test year Y on Y-10..Y-2, picks its checkpoint on Y-2..Y-1 and trades Y only (same config, 3 seeds,
100k steps). The yearly tracks are stitched into 2020-2024, and every comparison strategy is also
restarted from cash each year so the restarts cost them all the same. Results in `results/walk_forward/`:

| Strategy | 2020 | 2021 | 2022 | 2023 | 2024 | Cum. return | Sharpe | Avg cash |
|---|---|---|---|---|---|---|---|---|
| Equal weight | 14.8% | 36.5% | -2.4% | 16.1% | 16.9% | 107.6% | 0.74 | 0.0% |
| Uniform incl. cash | 13.7% | 32.0% | -2.0% | 14.2% | 15.0% | 93.3% | 0.75 | 11.1% |
| PPO, trained once | 13.6% | 31.4% | -2.4% | 14.0% | 15.2% | 91.2% ± 2.1% | 0.74 | 11.1% |
| PPO, walk-forward | 13.6% | 31.2% | -3.0% | 14.0% | 14.8% | 89.2% ± 2.1% | 0.73 | 11.0% |

Retraining on the most recent years does not help: every yearly agent again holds about 1/9 in cash
and tracks the uniform portfolio. The 2020 agents use the same windows as the main experiment and
reproduce its validation Sharpe exactly, which checks the setup. So the gap is not stale training
data; daily returns give PPO too weak a signal to learn anything better than a uniform split.

## Files

| File | Purpose |
|---|---|
| `data.py` | Download and cache adjusted close prices; define train/val/test splits |
| `env.py` | Gymnasium portfolio environment (state, softmax action, drift, fees, log or DSR reward) |
| `baselines.py` | Equal weight, SPY buy-and-hold, rolling max-Sharpe MVO |
| `metrics.py` | Metrics (return, Sharpe, max drawdown, turnover), policy rollout, env factory |
| `train.py` | PPO / SAC training with best-validation-Sharpe checkpointing |
| `evaluate.py` | Test-period evaluation, statistics and figures |
| `tune.sh`, `tune_summary.py` | Hyperparameter search on the validation years |
| `run_all.sh` | Final experiments |
| `ablate.sh` | Moving-average and discount-factor ablations |
| `universe.sh` | 8-stock vs 12-asset experiment, then the fee and regime analyses |
| `fee_sweep.py` | Test-period results at fees from 0% to 0.5% |
| `regimes.py` | Test-period results by market regime, and agent weights through the COVID crash |
| `walk_forward.py` | Retrain PPO before each test year on the most recent data, then stitch and compare |

## Attribution

- **Stable-Baselines3** (Raffin et al., 2021) provides the PPO and SAC implementations; we use it as a library, unmodified.
- **yfinance** provides the price data.
- **FinRL** (Liu et al., 2020) was used as a design reference for loading Yahoo data and for the portfolio environment. No FinRL code is copied.
- The environment design follows Jiang et al. (2017) (softmax weights with cash, log-return reward) and Liang et al. (2018) (weight drift, fee on turnover against drifted weights, price-noise augmentation). The differential Sharpe ratio follows Moody & Saffell (2001). The PPO settings and the MVO baseline follow Sood et al. (2023).
- No code was copied from FinRL or any other repository. The environment, baselines, training, tuning, ablation and evaluation scripts were written for this project.
