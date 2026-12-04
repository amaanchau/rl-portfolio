"""Performance metrics and policy rollouts. Our own code; metric definitions follow
the evaluation used by Yang et al. (2020) and Sood et al. (2023)."""
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
from stable_baselines3 import PPO, SAC

from data import UNIVERSES, split
from env import PortfolioEnv

WARMUP = 60          # rows kept before each split so every strategy starts on the split's first day
ALGOS = {"ppo": PPO, "sac": SAC}


def make_env(prices, split_name, cfg, train=False, seed=None):
    d = split(prices, split_name, lookback=WARMUP)
    return PortfolioEnv(
        d[UNIVERSES[cfg.get("universe", "stocks")]], lookback=cfg["lookback"],
        fee=cfg.get("train_fee", cfg["fee"]) if train else cfg["fee"], reward=cfg["reward"],
        reward_scale=cfg.get("reward_scale"), use_ma=cfg.get("use_ma", True),
        action_temp=cfg.get("action_temp", 5.0),
        episode_len=cfg["episode_len"] if train else None,
        random_start=train, warmup=WARMUP, seed=seed,
        obs_noise=cfg.get("obs_noise", 0.0) if train else 0.0,
        features=cfg.get("features", "window"))


def metrics(log_rets, turnovers=None):
    lr = np.asarray(log_rets)
    wealth = np.exp(np.cumsum(lr))
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    out = {
        "cum_return": float(wealth[-1] - 1),
        "ann_return": float(np.exp(lr.mean() * 252) - 1),
        "ann_vol": float(lr.std() * np.sqrt(252)),
        "sharpe": float(lr.mean() / (lr.std() + 1e-12) * np.sqrt(252)),
        "max_drawdown": float((wealth / peak - 1).min()),
    }
    if turnovers is not None:
        out["avg_turnover"] = float(np.mean(turnovers[1:]))   # skip initial buy-in
    return out


def rollout_runs(prices, runs_dir, split_name, checkpoint="best_model", fee=None):
    """Load every run in runs_dir/<group>_s<seed> and roll it out on a split.
    fee overrides the fee the agent was trained with (test-time fee sensitivity).
    Returns {group: [dict(seed, lr, to, w, dates), ...]}."""
    groups = defaultdict(list)
    for d in sorted(glob.glob(os.path.join(runs_dir, "*_s*"))):
        cfg_path, model_path = os.path.join(d, "config.json"), os.path.join(d, checkpoint + ".zip")
        if not (os.path.exists(cfg_path) and os.path.exists(model_path)):
            continue
        with open(cfg_path) as f:
            c = json.load(f)
        cfg = dict(c["cfg"], fee=c["cfg"]["fee"] if fee is None else fee)
        model = ALGOS[c["args"]["algo"]].load(model_path, device="cpu")
        lr, to, w, dates = rollout_model(model, make_env(prices, split_name, cfg))
        group = re.sub(r"_s\d+$", "", os.path.basename(d))
        groups[group].append(dict(seed=c["args"]["seed"], lr=lr, to=to, w=w, dates=dates))
    return dict(groups)


def rollout_model(model, env, deterministic=True):
    obs, _ = env.reset()
    log_rets, turns, weights, dates = [], [], [], []
    done = False
    while not done:
        action, _ = model.predict(obs, deterministic=deterministic)
        obs, _, term, trunc, info = env.step(action)
        done = term or trunc
        log_rets.append(info["log_return"]); turns.append(info["turnover"])
        weights.append(info["weights"]); dates.append(info["date"])
    return np.array(log_rets), np.array(turns), np.array(weights), dates
