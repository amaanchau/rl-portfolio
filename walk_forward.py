"""Walk-forward retraining: retrain PPO before every test year on the most recent data.

The main experiment trains once on 2010-2017 and then trades 2020-2024 with a frozen
policy, and validation Sharpe falls as training continues (overfitting to that one
window). Here each test year Y gets its own agent, trained on Y-10..Y-2 and
checkpointed on validation Sharpe over Y-2..Y-1, then traded on Y only. The yearly
results are stitched into one 2020-2024 track.

Every strategy it is compared with (equal weight, uniform incl. cash, and the PPO
trained once) is also restarted at the start of each year from cash, so the yearly
restart and its buy-in fee cost all of them the same.

Our own code. Rolling (walk-forward) retraining follows the evaluation protocol used
for trading agents in Yang et al. (2020) and Sood et al. (2023).

Usage:
  python walk_forward.py train --year 2021 --seed 100      # one agent
  python walk_forward.py evaluate                          # stitch and compare
"""
import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

import data
from baselines import equal_weight, run_policy
from data import TICKERS, load_prices
from env import PortfolioEnv
from metrics import WARMUP, make_env, metrics, rollout_model
from train import DEFAULTS, ValCallback, build_model

YEARS = [2020, 2021, 2022, 2023, 2024]
CFG = dict(DEFAULTS, action_temp=1.0, features="compact")
HP = dict(lr=0.0001)
OUT = "runs_wf"


def add_splits(year):
    """Register the train/val/test windows for one test year with data.split."""
    data.SPLITS[f"wf{year}_train"] = (f"{year - 10}-01-01", f"{year - 2}-01-01")
    data.SPLITS[f"wf{year}_val"] = (f"{year - 2}-01-01", f"{year}-01-01")
    data.SPLITS[f"wf{year}_test"] = (f"{year}-01-01", f"{year + 1}-01-01")


def train(year, seed, steps, eval_freq):
    torch.set_num_threads(1)
    add_splits(year)
    prices = load_prices()
    run_dir = os.path.join(OUT, f"ppo_log_wf{year}_s{seed}")
    os.makedirs(run_dir, exist_ok=True)

    train_env = make_vec_env(lambda: Monitor(make_env(prices, f"wf{year}_train", CFG, train=True)),
                             n_envs=4, seed=seed)
    val_env = make_env(prices, f"wf{year}_val", CFG)
    model = build_model("ppo", train_env, seed, HP)
    log = []
    cb = ValCallback(val_env, eval_freq, os.path.join(run_dir, "best_model"), log)
    t0 = time.time()
    model.learn(total_timesteps=steps, callback=cb)

    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(dict(year=year, seed=seed, steps=steps, cfg=CFG, hp=HP,
                       minutes=(time.time() - t0) / 60, best_val_sharpe=cb.best), f, indent=2)
    with open(os.path.join(run_dir, "val_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(f"done wf{year} s{seed}: best val sharpe {cb.best:.3f} in {(time.time() - t0) / 60:.1f} min")


def yearly(prices, year, fn):
    """Run fn(year_prices) -> (log_rets, turnovers, weights, dates) on one test year from cash."""
    return fn(data.split(prices, f"wf{year}_test", lookback=WARMUP))


def stitch(parts):
    lr, to, w, dates = zip(*parts)
    return np.concatenate(lr), np.concatenate(to), np.concatenate(w), sum(map(list, dates), [])


def evaluate(seeds, once_runs, out):
    os.makedirs(out, exist_ok=True)
    prices = load_prices()
    for y in YEARS:
        add_splits(y)

    tracks = {
        "Equal weight": [stitch([yearly(prices, y, lambda d: run_policy(
            PortfolioEnv(d[TICKERS], warmup=WARMUP), equal_weight)) for y in YEARS])],
        "Uniform incl. cash": [stitch([yearly(prices, y, lambda d: run_policy(
            PortfolioEnv(d[TICKERS], warmup=WARMUP), lambda e: np.ones(e.N + 1) / (e.N + 1))) for y in YEARS])],
        "PPO, trained once": [],
        "PPO, walk-forward": [],
    }
    for s in seeds:
        parts = []
        for y in YEARS:
            model = PPO.load(os.path.join(OUT, f"ppo_log_wf{y}_s{s}", "best_model"), device="cpu")
            parts.append(rollout_model(model, make_env(prices, f"wf{y}_test", CFG)))
        tracks["PPO, walk-forward"].append(stitch(parts))
    # the same seeds trained once on 2010-2017 (runs_universe, 8 stocks), restarted each year
    for s in seeds:
        model = PPO.load(os.path.join(once_runs, f"ppo_log_stocks_s{s}", "best_model"), device="cpu")
        tracks["PPO, trained once"].append(stitch([
            rollout_model(model, make_env(prices, f"wf{y}_test", CFG)) for y in YEARS]))

    idx = pd.DatetimeIndex(tracks["Equal weight"][0][3])
    years = idx.year.values
    rows = []
    for name, runs in tracks.items():
        per_seed = []
        for lr, to, w, _ in runs:
            m = metrics(lr, to)
            m.update({str(y): float(np.exp(lr[years == y].sum()) - 1) for y in YEARS})
            m["cash"] = float(w[:, 0].mean())
            per_seed.append(m)
        M = pd.DataFrame(per_seed)
        row = dict(strategy=name, n=len(runs), **M.mean().to_dict())
        row["cum_return_std"] = M["cum_return"].std(ddof=1) if len(runs) > 1 else 0.0
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out, "summary_walk_forward.csv"), index=False)

    lines = ["Test years 2020-2024, every strategy restarted from cash each year, 0.1% fee", "",
             "| Strategy | Seeds | " + " | ".join(map(str, YEARS)) + " | Cum. return | Sharpe | Max DD | Avg cash |",
             "|---|---|" + "---|" * (len(YEARS) + 4)]
    for _, r in df.iterrows():
        std = f" ± {100 * r['cum_return_std']:.1f}%" if r["n"] > 1 else ""
        yrs = " | ".join(f"{100 * r[str(y)]:.1f}%" for y in YEARS)
        lines.append(f"| {r['strategy']} | {r['n']} | {yrs} | {100 * r['cum_return']:.1f}%{std} | "
                     f"{r['sharpe']:.2f} | {100 * r['max_drawdown']:.1f}% | {100 * r['cash']:.1f}% |")
    val = []
    for y in YEARS:
        sh = []
        for s in seeds:
            with open(os.path.join(OUT, f"ppo_log_wf{y}_s{s}", "config.json")) as f:
                sh.append(json.load(f)["best_val_sharpe"])
        val.append(f"{y}: {np.mean(sh):.2f}")
    lines += ["", "Best validation Sharpe of the walk-forward agents by test year: " + ", ".join(val)]
    md = "\n".join(lines)
    with open(os.path.join(out, "summary_walk_forward.md"), "w") as f:
        f.write(md + "\n")
    print(md)

    fig, ax = plt.subplots(figsize=(9, 4.5))
    styles = {"Equal weight": ("#555555", "-"), "Uniform incl. cash": ("#8c564b", "-."),
              "PPO, trained once": ("#d62728", "-"), "PPO, walk-forward": ("#1f77b4", "-")}
    for name, runs in tracks.items():
        W = np.array([np.exp(np.cumsum(r[0])) for r in runs])
        color, ls = styles[name]
        ax.plot(idx, W.mean(0), ls, color=color, lw=1.6, label=name if len(runs) == 1 else f"{name} (mean of {len(runs)} seeds)")
        if len(runs) > 1:
            ax.fill_between(idx, W.mean(0) - W.std(0), W.mean(0) + W.std(0), color=color, alpha=0.2)
    for y in YEARS[1:]:
        ax.axvline(pd.Timestamp(f"{y}-01-01"), color="#999999", lw=0.6, ls=":")
    ax.set_ylabel("Portfolio value (start = 1)")
    ax.set_title("Walk-forward retraining, 2020-2024 (dotted: yearly retrain and restart, 0.1% fee)")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "equity_walk_forward.png"), dpi=200)
    print("figure written to", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["train", "evaluate"])
    ap.add_argument("--year", type=int)
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--steps", type=int, default=100_000)
    ap.add_argument("--eval_freq", type=int, default=5000)
    ap.add_argument("--seeds", default="100,101,102")
    ap.add_argument("--once_runs", default="runs_universe")
    ap.add_argument("--out", default="results/walk_forward")
    args = ap.parse_args()
    if args.mode == "train":
        train(args.year, args.seed, args.steps, args.eval_freq)
    else:
        evaluate([int(s) for s in args.seeds.split(",")], args.once_runs, args.out)


if __name__ == "__main__":
    main()
