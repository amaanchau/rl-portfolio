"""Break the test years into market regimes and look at the agents in each.

The full 2020-2024 numbers hide very different markets: the COVID crash, the
recovery, the 2021 rally, the 2022 bear market and the 2023-2024 rebound. Every
strategy is rolled out once over the whole test period (so nothing restarts at a
regime boundary) and its daily log returns are then cut by date. Also plots the
crash up close with the agents' cash weight, to see whether they de-risked.
Writes results/regimes/summary_regimes.{csv,md}, regimes_test.png and crash_test.png.

Our own code. Regime dates follow the S&P 500 peak (2020-02-19) and trough
(2020-03-23) of the COVID crash and calendar years after that.

Usage: python regimes.py --runs runs_universe
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import load_prices
from evaluate import run_all_baselines
from metrics import metrics, rollout_runs

REGIMES = [
    ("Pre-crash", "2020-01-01", "2020-02-19"),
    ("COVID crash", "2020-02-20", "2020-03-23"),
    ("Recovery", "2020-03-24", "2020-12-31"),
    ("2021 rally", "2021-01-01", "2021-12-31"),
    ("2022 bear", "2022-01-01", "2022-12-31"),
    ("2023-24", "2023-01-01", "2024-12-31"),
]
CRASH = ("2020-02-01", "2020-06-30")


def regime_metrics(lr, to, idx):
    out = {}
    for name, start, end in REGIMES:
        mask = (idx >= start) & (idx <= end)
        out[name] = metrics(lr[mask], to[mask] if to is not None else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_universe")
    ap.add_argument("--out", default="results/regimes")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    prices = load_prices(universe="multi")

    base = run_all_baselines(prices, "test", 0.001)
    groups = rollout_runs(prices, args.runs, "test")
    idx = pd.DatetimeIndex(base["Equal weight"][3])

    rows = []
    for name, (lr, to, _, _) in base.items():
        for reg, m in regime_metrics(lr, to, idx).items():
            rows.append(dict(strategy=name, regime=reg, n=1, **m))
    for g, runs in groups.items():
        per_seed = [regime_metrics(r["lr"], r["to"], idx) for r in runs]
        for reg, _, _ in REGIMES:
            M = pd.DataFrame([p[reg] for p in per_seed])
            rows.append(dict(strategy=g, regime=reg, n=len(runs), **M.mean().to_dict()))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, "summary_regimes.csv"), index=False)

    strategies = list(dict.fromkeys(df["strategy"]))
    names = [r[0] for r in REGIMES]
    lines = ["Cumulative return (max drawdown) in each test-period regime, 0.1% fee", "",
             "| Strategy | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
    for s in strategies:
        d = df[df["strategy"] == s].set_index("regime")
        cells = " | ".join(f"{100 * d.loc[n, 'cum_return']:.1f}% ({100 * d.loc[n, 'max_drawdown']:.1f}%)"
                           for n in names)
        lines.append(f"| {s} | {cells} |")
    md = "\n".join(lines)
    with open(os.path.join(args.out, "summary_regimes.md"), "w") as f:
        f.write(md + "\n")
    print(md)

    # cumulative return per regime, grouped bars
    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.8 / len(strategies)
    x = np.arange(len(names))
    for i, s in enumerate(strategies):
        d = df[df["strategy"] == s].set_index("regime").loc[names]
        ax.bar(x + i * width - 0.4 + width / 2, 100 * d["cum_return"], width, label=s)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Cumulative return in regime (%)")
    ax.set_title("Test period by market regime (0.1% fee, agents averaged over seeds)")
    ax.legend(fontsize=8, frameon=False, ncol=2)
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "regimes_test.png"), dpi=200)

    # the crash up close: value and the agents' cash weight
    crash = (idx >= CRASH[0]) & (idx <= CRASH[1])
    fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True,
                             gridspec_kw={"height_ratios": [2, 1]})
    for name in ["Equal weight", "SPY buy & hold"]:
        lr = base[name][0][crash]
        axes[0].plot(idx[crash], np.exp(np.cumsum(lr)), color="#555555",
                     ls="-" if name == "Equal weight" else "--", lw=1.4, label=name)
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e"]
    for i, (g, runs) in enumerate(sorted(groups.items())):
        lr = np.mean([r["lr"][crash] for r in runs], axis=0)
        axes[0].plot(idx[crash], np.exp(np.cumsum(lr)), color=palette[i % 5], lw=1.8, label=g)
        cash = np.mean([r["w"][crash, 0] for r in runs], axis=0)
        axes[1].plot(idx[crash], 100 * cash, color=palette[i % 5], lw=1.5, label=g)
    for ax in axes:
        ax.axvspan(pd.Timestamp(REGIMES[1][1]), pd.Timestamp(REGIMES[1][2]), color="red", alpha=0.08)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Value (1 Feb 2020 = 1)")
    axes[0].set_title("COVID crash (shaded): portfolio value and agent cash weight")
    axes[0].legend(fontsize=8, frameon=False)
    axes[1].set_ylabel("Cash weight (%)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, "crash_test.png"), dpi=200)
    print("figures written to", args.out)


if __name__ == "__main__":
    main()
