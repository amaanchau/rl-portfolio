"""Evaluate frozen agents and baselines on the test years (2020-2024).

For every run directory matching runs/<algo>_<reward>[_tag]_s<seed>, loads the
best-validation checkpoint, rolls it out deterministically on the test split, and
aggregates metrics across seeds (mean +/- std). Also runs the baselines, a
Welch t-test on seed-level Sharpe ratios against equal weight, and a moving-block
bootstrap CI on the mean daily log-return difference (agent seed-average minus
equal weight). Writes results/summary.csv, results/summary.md and figures.

Usage: python evaluate.py --runs runs --split test
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from stable_baselines3 import PPO, SAC

from baselines import MVO, equal_weight, run_policy
from data import UNIVERSES, load_prices
from env import PortfolioEnv
from metrics import WARMUP, make_env, metrics, rollout_model
from data import split as split_prices

ALGOS = {"ppo": PPO, "sac": SAC}
METRIC_COLS = ["cum_return", "ann_return", "ann_vol", "sharpe", "max_drawdown", "avg_turnover"]


def block_bootstrap_ci(x, block=21, n=5000, seed=0):
    """Moving-block bootstrap 95% CI for the mean of a daily series (keeps autocorrelation)."""
    rng = np.random.default_rng(seed)
    T = len(x)
    nb = int(np.ceil(T / block))
    means = np.empty(n)
    for i in range(n):
        starts = rng.integers(0, T - block + 1, nb)
        idx = (starts[:, None] + np.arange(block)).ravel()[:T]
        means[i] = x[idx].mean()
    return np.percentile(means, [2.5, 97.5]), float((means <= 0).mean())


def run_baselines(prices, split_name, fee, universe="stocks"):
    d = split_prices(prices, split_name, lookback=WARMUP)
    out = {}
    env = PortfolioEnv(d[UNIVERSES[universe]], fee=fee, warmup=WARMUP)
    out["Equal weight"] = run_policy(env, equal_weight)
    # Diagnostic: uniform over cash + N stocks, i.e. the softmax of a zero action
    out["Uniform incl. cash"] = run_policy(env, lambda e: np.ones(e.N + 1) / (e.N + 1))
    out["MVO (monthly)"] = run_policy(env, MVO(lookback=60, rebalance=21))
    spy = PortfolioEnv(d[["SPY"]], fee=fee, warmup=WARMUP)
    out["SPY buy & hold"] = run_policy(spy, lambda e: np.array([0.0, 1.0]))
    return out



def run_all_baselines(prices, split_name, fee):
    """The stock-universe baselines plus equal weight and MVO over the multi-asset
    universe. `prices` must hold the multi-asset columns."""
    out = run_baselines(prices, split_name, fee, "stocks")
    multi = run_baselines(prices, split_name, fee, "multi")
    out["Equal weight (12 assets)"] = multi["Equal weight"]
    out["MVO (12 assets)"] = multi["MVO (monthly)"]
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--split", default="test")
    ap.add_argument("--checkpoint", default="best_model", choices=["best_model", "final_model"])
    ap.add_argument("--out", default="results")
    ap.add_argument("--universe", default="stocks", choices=list(UNIVERSES))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    prices = load_prices(universe=args.universe)

    # ---- agents
    groups = defaultdict(list)
    for d in sorted(glob.glob(os.path.join(args.runs, "*_s*"))):
        cfg_path = os.path.join(d, "config.json")
        if not os.path.exists(cfg_path):
            continue
        with open(cfg_path) as f:
            c = json.load(f)
        group = re.sub(r"_s\d+$", "", os.path.basename(d))
        model = ALGOS[c["args"]["algo"]].load(os.path.join(d, args.checkpoint), device="cpu")
        env = make_env(prices, args.split, c["cfg"])
        lr, to, w, dates = rollout_model(model, env)
        groups[group].append(dict(seed=c["args"]["seed"], lr=lr, to=to, w=w, dates=dates,
                                  m=metrics(lr, to), val_sharpe=c["best_val_sharpe"]))
        fee = c["cfg"]["fee"]

    base = run_baselines(prices, args.split, fee if groups else 0.001, args.universe)
    dates = base["Equal weight"][3]
    ew_lr = base["Equal weight"][0]

    # ---- table
    rows = []
    for name, (lr, to, _, _) in base.items():
        rows.append(dict(strategy=name, n=1, **{k: v for k, v in metrics(lr, to).items()}))
    per_seed = []
    for g, runs in groups.items():
        M = pd.DataFrame([r["m"] for r in runs])
        row = dict(strategy=g, n=len(runs))
        for k in METRIC_COLS:
            row[k] = M[k].mean()
            row[k + "_std"] = M[k].std(ddof=1) if len(runs) > 1 else 0.0
        # significance vs equal weight
        ew_sh = metrics(ew_lr)["sharpe"]
        if len(runs) > 1:
            t = stats.ttest_1samp(M["sharpe"], ew_sh)
            row["sharpe_vs_EW_p"] = t.pvalue
        avg_lr = np.mean([r["lr"] for r in runs], axis=0)
        ci, p_boot = block_bootstrap_ci(avg_lr - ew_lr)
        row["dlogret_vs_EW_ann"] = (avg_lr - ew_lr).mean() * 252
        row["dlogret_CI_lo"], row["dlogret_CI_hi"] = ci * 252
        row["dlogret_p_boot"] = p_boot
        u_lr = base["Uniform incl. cash"][0]
        if len(runs) > 1:
            row["sharpe_vs_U_p"] = stats.ttest_1samp(M["sharpe"], metrics(u_lr)["sharpe"]).pvalue
        rows.append(row)
        for r in runs:
            per_seed.append(dict(group=g, seed=r["seed"], val_sharpe=r["val_sharpe"], **r["m"]))

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, f"summary_{args.split}.csv"), index=False)
    pd.DataFrame(per_seed).to_csv(os.path.join(args.out, f"per_seed_{args.split}.csv"), index=False)

    def fmt(r, k, pct=True):
        v = r[k]
        s = r.get(k + "_std", np.nan)
        f = (lambda x: f"{100 * x:.1f}%") if pct else (lambda x: f"{x:.2f}")
        return f(v) + (f" ± {f(s)}" if isinstance(s, float) and not np.isnan(s) and r["n"] > 1 else "")

    lines = ["| Strategy | Seeds | Cum. return | Ann. return | Ann. vol | Sharpe | Max DD | Avg turnover |",
             "|---|---|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        lines.append(f"| {r['strategy']} | {r['n']} | {fmt(r, 'cum_return')} | {fmt(r, 'ann_return')} | "
                     f"{fmt(r, 'ann_vol')} | {fmt(r, 'sharpe', False)} | {fmt(r, 'max_drawdown')} | "
                     f"{fmt(r, 'avg_turnover')} |")
    sig = [l for l in df.to_dict("records") if "dlogret_vs_EW_ann" in l and not pd.isna(l.get("dlogret_vs_EW_ann"))]
    if sig:
        lines += ["", "| Agent | Sharpe vs uniform-incl-cash (t-test p) | Sharpe vs EW (t-test p) | Ann. log-return diff vs EW | 95% block-bootstrap CI | bootstrap P(diff<=0) |",
                  "|---|---|---|---|---|---|"]
        for r in sig:
            lines.append(f"| {r['strategy']} | {r.get('sharpe_vs_U_p', float('nan')):.3f} | "
                         f"{r.get('sharpe_vs_EW_p', float('nan')):.3f} | "
                         f"{100 * r['dlogret_vs_EW_ann']:.2f}% | [{100 * r['dlogret_CI_lo']:.2f}%, "
                         f"{100 * r['dlogret_CI_hi']:.2f}%] | {r['dlogret_p_boot']:.3f} |")
    md = "\n".join(lines)
    with open(os.path.join(args.out, f"summary_{args.split}.md"), "w") as f:
        f.write(md + "\n")
    print(md)

    # ---- figures
    idx = pd.DatetimeIndex(dates)
    fig, ax = plt.subplots(figsize=(9, 4.5))
    colors = {"Equal weight": "#555555", "SPY buy & hold": "#999999", "MVO (monthly)": "#bbbbbb",
              "Uniform incl. cash": "#8c564b"}
    styles = {"Equal weight": "-", "SPY buy & hold": "--", "MVO (monthly)": ":",
              "Uniform incl. cash": "-."}
    for name, (lr, *_rest) in base.items():
        ax.plot(idx, np.exp(np.cumsum(lr)), styles[name], color=colors[name], lw=1.4, label=name)
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    for i, (g, runs) in enumerate(sorted(groups.items())):
        W = np.array([np.exp(np.cumsum(r["lr"])) for r in runs])
        mu, sd = W.mean(0), W.std(0)
        ax.plot(idx, mu, color=palette[i % 5], lw=1.8, label=f"{g} (mean of {len(runs)} seeds)")
        ax.fill_between(idx, mu - sd, mu + sd, color=palette[i % 5], alpha=0.2)
    ax.set_ylabel("Portfolio value (start = 1)")
    ax.set_title(f"{args.split} period: {idx[0].date()} to {idx[-1].date()} (0.1% fee)")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"equity_{args.split}.png"), dpi=200)

    # average allocation over time for each agent group (seed mean, 21-day smoothing)
    for g, runs in groups.items():
        Wt = np.mean([r["w"] for r in runs], axis=0)
        tickers = next(t for t in UNIVERSES.values() if len(t) + 1 == Wt.shape[1])
        Wt = pd.DataFrame(Wt, index=idx, columns=["CASH"] + tickers).rolling(21, min_periods=1).mean()
        fig, ax = plt.subplots(figsize=(9, 3.5))
        ax.stackplot(idx, Wt.values.T, labels=Wt.columns)
        ax.set_ylim(0, 1)
        ax.set_title(f"{g}: average target weights (seed mean, 21-day smoothing)")
        ax.legend(fontsize=7, ncol=len(tickers) + 1, loc="upper center", bbox_to_anchor=(0.5, -0.08), frameon=False)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, f"weights_{g}_{args.split}.png"), dpi=200)
        plt.close("all")

    # validation learning curves
    fig, ax = plt.subplots(figsize=(7, 3.5))
    for i, g in enumerate(sorted(groups)):
        curves = []
        for d in sorted(glob.glob(os.path.join(args.runs, g + "_s*"))):
            with open(os.path.join(d, "val_log.json")) as f:
                log = json.load(f)
            curves.append(([l["timesteps"] for l in log], [l["sharpe"] for l in log]))
        L = min(len(c[0]) for c in curves)
        x = np.array(curves[0][0][:L])
        Y = np.array([c[1][:L] for c in curves])
        ax.plot(x, Y.mean(0), color=palette[i % 5], label=g)
        ax.fill_between(x, Y.mean(0) - Y.std(0), Y.mean(0) + Y.std(0), color=palette[i % 5], alpha=0.2)
    ax.axhline(metrics(run_baselines(prices, "val", 0.001, args.universe)["Equal weight"][0])["sharpe"],
               color="#555555", ls="--", lw=1, label="Equal weight (val)")
    ax.set_xlabel("Training timesteps")
    ax.set_ylabel("Validation Sharpe (2018-19)")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "val_curves.png"), dpi=200)
    print("figures written to", args.out)


if __name__ == "__main__":
    main()
