"""Summarise a tuning directory: best validation Sharpe per config (mean over seeds)
and the turnover at the selected checkpoint. Usage: python tune_summary.py runs_tune"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "runs_tune"
g = defaultdict(list)
for d in sorted(glob.glob(os.path.join(root, "*_s*"))):
    p = os.path.join(d, "config.json")
    if not os.path.exists(p):
        continue
    c = json.load(open(p))
    log = json.load(open(os.path.join(d, "val_log.json")))
    best = max(log, key=lambda m: m["sharpe"])
    g[re.sub(r"_s\d+$", "", os.path.basename(d))].append(
        (best["sharpe"], best["avg_turnover"], best["timesteps"], log[-1]["sharpe"], c["minutes"]))
print(f"{'config':28s} n  bestValSharpe  turnover@best  step@best  finalValSharpe  min")
for k, v in sorted(g.items(), key=lambda kv: -np.mean([x[0] for x in kv[1]])):
    a = np.array(v)
    print(f"{k:28s} {len(v)}  {a[:,0].mean():.3f}±{a[:,0].std():.3f}   {a[:,1].mean():.3f}"
          f"          {int(a[:,2].mean()):7d}    {a[:,3].mean():.3f}         {a[:,4].mean():.1f}")
