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

## Attribution

- **Stable-Baselines3** (Raffin et al., 2021) provides the PPO and SAC implementations; we use it as a library, unmodified.
- **yfinance** provides the price data.
- **FinRL** (Liu et al., 2020) was used as a design reference for loading Yahoo data and for the portfolio environment. No FinRL code is copied.
- The environment design follows Jiang et al. (2017) (softmax weights with cash, log-return reward) and Liang et al. (2018) (weight drift, fee on turnover against drifted weights, price-noise augmentation). The differential Sharpe ratio follows Moody & Saffell (2001). The PPO settings and the MVO baseline follow Sood et al. (2023).
- No code was copied from FinRL or any other repository. The environment, baselines, training, tuning, ablation and evaluation scripts were written for this project.
