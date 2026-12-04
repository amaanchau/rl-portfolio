"""Train PPO or SAC (Stable-Baselines3; Raffin et al., 2021) on the portfolio env.

The model is periodically evaluated (deterministically) on the validation years
2018-2019 and the checkpoint with the best validation Sharpe ratio is kept, as in
Sood et al. (2023). The test years are never touched here.

Usage:
  python train.py --algo ppo --seed 0 --reward log --steps 300000
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.monitor import Monitor

from data import load_prices
from metrics import make_env, metrics, rollout_model

DEFAULTS = dict(lookback=30, fee=0.001, reward="log", reward_scale=None, use_ma=True,
                action_temp=5.0, episode_len=252)


class ValCallback(BaseCallback):
    def __init__(self, val_env, eval_freq, save_path, log):
        super().__init__()
        self.val_env, self.eval_freq, self.save_path, self.log = val_env, eval_freq, save_path, log
        self.best = -np.inf
        self.last_eval = 0

    def _on_step(self):
        if self.num_timesteps - self.last_eval >= self.eval_freq:
            self.last_eval = self.num_timesteps
            lr, to, _, _ = rollout_model(self.model, self.val_env)
            m = metrics(lr, to)
            m["timesteps"] = self.num_timesteps
            self.log.append(m)
            if m["sharpe"] > self.best:
                self.best = m["sharpe"]
                self.model.save(self.save_path)
            if self.verbose:
                print(f"[{self.num_timesteps:7d}] val sharpe {m['sharpe']:.3f} "
                      f"cum {m['cum_return']:.3f} turn {m['avg_turnover']:.4f}", flush=True)
        return True


def build_model(algo, env, seed, hp):
    if algo == "ppo":
        return PPO("MlpPolicy", env, seed=seed, verbose=0, device="cpu",
                   learning_rate=hp.get("lr", 3e-4), n_steps=hp.get("n_steps", 1024),
                   batch_size=hp.get("batch_size", 256), n_epochs=hp.get("n_epochs", 10),
                   gamma=hp.get("gamma", 0.9), gae_lambda=hp.get("gae_lambda", 0.9),
                   clip_range=hp.get("clip_range", 0.25), ent_coef=hp.get("ent_coef", 0.0),
                   policy_kwargs=dict(net_arch=hp.get("net_arch", [64, 64]),
                                      log_std_init=hp.get("log_std_init", -1.0)))
    if algo == "sac":
        return SAC("MlpPolicy", env, seed=seed, verbose=0, device="cpu",
                   learning_rate=hp.get("lr", 3e-4), buffer_size=hp.get("buffer_size", 200_000),
                   batch_size=hp.get("batch_size", 256), gamma=hp.get("gamma", 0.9),
                   tau=hp.get("tau", 0.005), learning_starts=hp.get("learning_starts", 5000),
                   ent_coef=hp.get("ent_coef", "auto"),
                   policy_kwargs=dict(net_arch=hp.get("net_arch", [64, 64])))
    raise ValueError(algo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "sac"], required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--reward", choices=["log", "dsr"], default="log")
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--eval_freq", type=int, default=10_000)
    ap.add_argument("--fee", type=float, default=0.001)
    ap.add_argument("--no_ma", action="store_true")
    ap.add_argument("--hp", type=str, default="",
                    help="hyperparameter overrides as key=value,key=value (e.g. action_temp=2,train_fee=0.005)")
    ap.add_argument("--tag", type=str, default="")
    ap.add_argument("--out", type=str, default="runs")
    args = ap.parse_args()

    torch.set_num_threads(1)
    hp = {}
    for kv in filter(None, args.hp.split(",")):
        k, v = kv.split("=", 1)
        try:
            hp[k] = json.loads(v)
        except json.JSONDecodeError:
            hp[k] = v
    cfg = dict(DEFAULTS, reward=args.reward, fee=args.fee, use_ma=not args.no_ma)
    for k in ("episode_len", "action_temp", "reward_scale", "lookback", "train_fee", "obs_noise", "features",
              "universe"):
        if k in hp:
            cfg[k] = hp.pop(k)

    name = f"{args.algo}_{args.reward}{('_' + args.tag) if args.tag else ''}_s{args.seed}"
    run_dir = os.path.join(args.out, name)
    os.makedirs(run_dir, exist_ok=True)

    prices = load_prices(universe=cfg.get("universe", "stocks"))
    n_envs = 4 if args.algo == "ppo" else 1
    train_env = make_vec_env(lambda: Monitor(make_env(prices, "train", cfg, train=True)),
                             n_envs=n_envs, seed=args.seed)
    val_env = make_env(prices, "val", cfg)

    model = build_model(args.algo, train_env, args.seed, hp)
    log = []
    cb = ValCallback(val_env, args.eval_freq, os.path.join(run_dir, "best_model"), log)
    cb.verbose = 1
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=cb)
    model.save(os.path.join(run_dir, "final_model"))

    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(dict(args=vars(args), cfg=cfg, hp=hp, minutes=(time.time() - t0) / 60,
                       best_val_sharpe=cb.best), f, indent=2)
    with open(os.path.join(run_dir, "val_log.json"), "w") as f:
        json.dump(log, f, indent=2)
    print(f"done {name}: best val sharpe {cb.best:.3f} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
