"""Transaction-cost sensitivity: how much do fees explain the gap to equal weight?

Rolls out the baselines and the frozen agents (trained at 0.1%) on the test years
at a range of proportional fees, from free trading up to 0.5%. The agents are not
retrained, so this measures how their learned turnover holds up under cheaper or
more expensive trading, not what they would learn at each fee. Writes
results/fees/summary_fees.{csv,md} and results/fees/fees_test.png.

Our own code.

Usage: python fee_sweep.py --runs runs_universe --split test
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

FEES = [0.0, 0.0005, 0.001, 0.0025, 0.005]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs_universe")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/fees")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    prices = load_prices(universe="multi")

    rows = []
    for fee in FEES:
        for name, (lr, to, _, _) in run_all_baselines(prices, args.split, fee).items():
            rows.append(dict(fee=fee, strategy=name, n=1, **metrics(lr, to)))
        for g, runs in rollout_runs(prices, args.runs, args.split, fee=fee).items():
            M = pd.DataFrame([metrics(r["lr"], r["to"]) for r in runs])
            row = dict(fee=fee, strategy=g, n=len(runs), **M.mean().to_dict())
            row["sharpe_std"] = M["sharpe"].std(ddof=1) if len(runs) > 1 else 0.0
            rows.append(row)
        print(f"fee {100 * fee:.2f}% done")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out, f"summary_fees_{args.split}.csv"), index=False)

    # one row per strategy, one column per fee
    strategies = list(dict.fromkeys(df["strategy"]))
    head = " | ".join(f"{100 * f:.2f}%" for f in FEES)
    lines = [f"Annualised return (Sharpe) on the {args.split} years by proportional fee", "",
             f"| Strategy | {head} | Avg turnover |", "|---|" + "---|" * (len(FEES) + 1)]
    for s in strategies:
        d = df[df["strategy"] == s].set_index("fee")
        cells = " | ".join(f"{100 * d.loc[f, 'ann_return']:.1f}% ({d.loc[f, 'sharpe']:.2f})" for f in FEES)
        lines.append(f"| {s} | {cells} | {100 * d['avg_turnover'].mean():.1f}% |")
    md = "\n".join(lines)
    with open(os.path.join(args.out, f"summary_fees_{args.split}.md"), "w") as f:
        f.write(md + "\n")
    print(md)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for s in strategies:
        d = df[df["strategy"] == s].sort_values("fee")
        x = 100 * d["fee"].values
        axes[0].plot(x, 100 * d["ann_return"].values, marker="o", lw=1.5, label=s)
        axes[1].plot(x, d["sharpe"].values, marker="o", lw=1.5, label=s)
    axes[0].set_ylabel("Annualised return (%)")
    axes[1].set_ylabel("Sharpe ratio")
    for ax in axes:
        ax.set_xlabel("Proportional fee per trade (%)")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8, frameon=False)
    fig.suptitle(f"Fee sensitivity, {args.split} period (agents trained at 0.1%)")
    fig.tight_layout()
    fig.savefig(os.path.join(args.out, f"fees_{args.split}.png"), dpi=200)
    print("figure written to", args.out)


if __name__ == "__main__":
    main()
