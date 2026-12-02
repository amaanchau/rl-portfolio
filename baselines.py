"""Non-learning baselines, run through the same environment (same fees, same
start-in-cash convention) so every strategy is charged identically.

  * equal_weight : uniform constant-rebalanced portfolio over the stocks (Cover, 1991)
  * spy          : buy-and-hold SPY (one fee to enter); computed directly from prices
  * mvo          : rolling long-only max-Sharpe mean-variance portfolio (Markowitz, 1952)
                   with a 60-day lookback and Ledoit-Wolf covariance shrinkage, following
                   the baseline of Sood et al. (2023). Rebalanced every `rebalance` days.
Our own code.
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.covariance import LedoitWolf


def run_policy(env, weight_fn):
    """Roll out a weight function w = f(env) over one full episode of `env`.
    weight_fn returns target weights over [cash, stocks]."""
    env.reset()
    log_rets, turnovers, weights, dates = [], [], [], []
    done = False
    while not done:
        _, _, term, trunc, info = env.step_weights(weight_fn(env))
        done = term or trunc
        log_rets.append(info["log_return"]); turnovers.append(info["turnover"])
        weights.append(info["weights"]); dates.append(info["date"])
    return np.array(log_rets), np.array(turnovers), np.array(weights), dates


def equal_weight(env):
    w = np.ones(env.N + 1) / env.N
    w[0] = 0.0
    return w


def hold_current(env):
    """No-trade policy: keep drifted weights (used for SPY-like buy-and-hold)."""
    return env.w.copy()


class MVO:
    def __init__(self, lookback=60, rebalance=1):
        self.lookback, self.rebalance = lookback, rebalance
        self.last_w, self.k = None, 0

    def __call__(self, env):
        if self.last_w is not None and self.k % self.rebalance != 0:
            self.k += 1
            return env.w.copy()
        self.k += 1
        R = env.R[env.t - self.lookback + 1:env.t + 1]          # (lookback, N) log returns
        mu = R.mean(0)
        cov = LedoitWolf().fit(R).covariance_
        n = env.N

        def neg_sharpe(x):
            return -(x @ mu) / np.sqrt(x @ cov @ x + 1e-12)

        x0 = np.ones(n) / n if self.last_w is None else np.maximum(self.last_w[1:], 1e-6)
        x0 = x0 / x0.sum()
        res = minimize(neg_sharpe, x0, method="SLSQP", bounds=[(0, 1)] * n,
                       constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}])
        x = np.clip(res.x if res.success else x0, 0, None)
        x = x / x.sum()
        w = np.concatenate([[0.0], x])
        self.last_w = w
        return w
