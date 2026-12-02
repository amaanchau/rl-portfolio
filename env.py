"""Portfolio allocation environment (Gymnasium).

Our own code. Design choices and their sources:
  * Action = weights over [cash, stock_1..stock_N] that sum to 1, produced by a
    softmax over the agent's continuous output (Jiang et al., 2017; Sood et al., 2023).
  * Weights drift with prices between decisions, w' = (y * a) / (y . a), and the
    proportional fee is charged on turnover measured against the drifted weights
    (Liang et al., 2018).
  * Reward = log growth of portfolio value after fees (Jiang et al., 2017), or
    optionally the differential Sharpe ratio (Moody & Saffell, 2001), in which case
    its running moments A, B are appended to the state to keep it Markov.

Time convention: at decision index t the agent sees prices up to and including
day t, picks target weights, pays the fee, and the portfolio is then marked to
market at day t+1. Reward is the log of V_{t+1} / V_t.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

RET_SCALE = 0.02   # typical daily return magnitude, used to normalise features
MA_SCALE = 0.05


def softmax(x):
    z = x - x.max()
    e = np.exp(z)
    return e / e.sum()


class PortfolioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, prices, lookback=30, fee=0.001, reward="log",
                 reward_scale=None, episode_len=None, random_start=False,
                 use_ma=True, action_temp=5.0, dsr_eta=1 / 252, warmup=None,
                 obs_noise=0.0, features="window", seed=None):
        """
        prices: DataFrame (T x N) of adjusted close prices for the risky assets,
                including warm-up rows before the first decision day.
        warmup: index of the first decision day (default = lookback). Pass the
                number of warm-up rows so RL and baselines start on the same day.
        episode_len: number of decisions per episode (None = run to the end).
        random_start: sample the episode start uniformly (training only).
        action_temp: logits = action_temp * action, action in [-1, 1].
        obs_noise: std of Gaussian noise added to the normalised return features
                (training-time augmentation, cf. Liang et al., 2018).
        features: "window"  = last `lookback` daily log returns per asset (Jiang et al.);
                  "compact" = per asset mean log return over 5/20/60 days and 20-day
                              volatility (cf. the multi-horizon, volatility-scaled
                              features of Zhang et al., 2020). Needs 60 warm-up rows.
        """
        super().__init__()
        self.tickers = list(prices.columns)
        self.dates = prices.index
        self.P = prices.values.astype(np.float64)
        self.T, self.N = self.P.shape
        self.L = lookback
        self.fee = fee
        self.reward_type = reward
        if reward_scale is None:
            reward_scale = 100.0 if reward == "log" else 1.0
        self.reward_scale = reward_scale
        self.episode_len = episode_len
        self.random_start = random_start
        self.use_ma = use_ma
        self.temp = action_temp
        self.eta = dsr_eta
        self.obs_noise = obs_noise
        self.features = features

        # Precompute features
        logp = np.log(self.P)
        self.R = np.zeros_like(self.P)
        self.R[1:] = logp[1:] - logp[:-1]                     # log return into day t
        self.Y = np.ones((self.T, self.N + 1))                 # price relatives incl. cash
        self.Y[1:, 1:] = self.P[1:] / self.P[:-1]
        ma = np.full_like(self.P, np.nan)
        csum = np.cumsum(self.P, axis=0)
        ma[lookback - 1:] = (csum[lookback - 1:] - np.vstack(
            [np.zeros((1, self.N)), csum[:-lookback]])) / lookback
        self.MA = np.nan_to_num(self.P / ma - 1.0)

        self.first_t = warmup if warmup is not None else lookback
        assert self.first_t >= lookback
        self.last_t = self.T - 2           # last decision index (needs t+1)

        n_feat = self.N * self.L if features == "window" else self.N * 4
        if features == "compact":
            assert self.first_t >= 60
        obs_dim = n_feat + (self.N if use_ma else 0) + (self.N + 1)
        if reward == "dsr":
            obs_dim += 2
        self.observation_space = spaces.Box(-np.inf, np.inf, (obs_dim,), np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (self.N + 1,), np.float32)
        self.reset(seed=seed)

    # ------------------------------------------------------------------ helpers
    def _obs(self):
        t = self.t
        if self.features == "window":
            win = self.R[t - self.L + 1:t + 1] / RET_SCALE     # (L, N)
            if self.obs_noise > 0:
                win = win + self.np_random.normal(0.0, self.obs_noise, win.shape)
            parts = [np.clip(win.T.ravel(), -5, 5)]
        else:
            R60 = self.R[t - 59:t + 1]
            f = np.concatenate([R60[-5:].mean(0) / RET_SCALE * np.sqrt(5),
                                R60[-20:].mean(0) / RET_SCALE * np.sqrt(20),
                                R60.mean(0) / RET_SCALE * np.sqrt(60),
                                R60[-20:].std(0) / RET_SCALE - 0.75])
            if self.obs_noise > 0:
                f = f + self.np_random.normal(0.0, self.obs_noise, f.shape)
            parts = [np.clip(f, -5, 5)]
        if self.use_ma:
            parts.append(np.clip(self.MA[t] / MA_SCALE, -5, 5))
        parts.append(self.w)
        if self.reward_type == "dsr":
            parts.append([self.A / RET_SCALE * 10,
                          np.sqrt(max(self.B, 0.0)) / RET_SCALE])
        return np.concatenate(parts).astype(np.float32)

    def weights_from_action(self, action):
        return softmax(self.temp * np.asarray(action, dtype=np.float64))

    # ------------------------------------------------------------------ gym API
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.random_start and self.episode_len:
            hi = self.last_t - self.episode_len + 1
            self.t = int(self.np_random.integers(self.first_t, max(hi, self.first_t) + 1))
        else:
            self.t = self.first_t
        self.t_end = self.last_t if not self.episode_len else min(
            self.t + self.episode_len - 1, self.last_t)
        self.w = np.zeros(self.N + 1)
        self.w[0] = 1.0                      # start fully in cash
        self.value = 1.0
        self.A, self.B = 0.0, 1e-4           # DSR moments (B ~ (1% daily vol)^2)
        return self._obs(), {}

    def step(self, action):
        return self.step_weights(self.weights_from_action(action))

    def step_weights(self, a):
        """Rebalance to target weights `a` (over [cash, stocks]) and advance a day."""
        a = np.asarray(a, dtype=np.float64)
        turnover = np.abs(a[1:] - self.w[1:]).sum()
        cost = self.fee * turnover
        y = self.Y[self.t + 1]
        growth = (1.0 - cost) * float(a @ y)
        log_ret = np.log(growth)
        self.value *= growth
        self.w = (a * y) / float(a @ y)      # drift to next day's weights

        if self.reward_type == "log":
            reward = self.reward_scale * log_ret
        elif self.reward_type == "dsr":
            r = log_ret
            dA, dB = r - self.A, r * r - self.B
            denom = (self.B - self.A ** 2) ** 1.5
            D = (self.B * dA - 0.5 * self.A * dB) / denom if denom > 1e-12 else 0.0
            self.A += self.eta * dA
            self.B += self.eta * dB
            reward = self.reward_scale * float(np.clip(D, -10, 10))
        else:
            raise ValueError(self.reward_type)

        self.t += 1
        truncated = self.t > self.t_end
        info = {"log_return": log_ret, "turnover": turnover, "cost": cost,
                "value": self.value, "weights": a, "date": self.dates[self.t]}
        obs = self._obs()                    # t <= T-1, so the window is valid
        return obs, float(reward), False, truncated, info
