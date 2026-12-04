"""Download and cache daily adjusted close prices from Yahoo Finance.

Our own code. The data source (yfinance) and the idea of caching a cleaned
price panel follow FinRL's YahooDownloader (Liu et al., 2020;
https://github.com/AI4Finance-Foundation/FinRL), but no FinRL code is copied.
"""
import os

import numpy as np
import pandas as pd

TICKERS = ["AAPL", "MSFT", "JPM", "JNJ", "XOM", "PG", "KO", "HD"]
BENCHMARK = "SPY"
# "multi" adds long-term Treasuries, gold, developed ex-US stocks and US REITs, which
# move differently from large-cap US stocks, so allocation has more to gain
UNIVERSES = {"stocks": TICKERS, "multi": TICKERS + ["TLT", "GLD", "EFA", "VNQ"]}
START, END = "2009-01-01", "2025-01-01"

# Chronological splits (inclusive start, exclusive end)
SPLITS = {
    "train": ("2010-01-01", "2018-01-01"),
    "val": ("2018-01-01", "2020-01-01"),
    "test": ("2020-01-01", "2025-01-01"),
    "trainval": ("2010-01-01", "2020-01-01"),
}

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CACHE = os.path.join(DATA_DIR, "prices.csv")


def load_prices(refresh=False, universe="stocks"):
    """Return a DataFrame of adjusted close prices, columns = UNIVERSES[universe] + [SPY]."""
    tickers = UNIVERSES[universe]
    cache = CACHE if universe == "stocks" else os.path.join(DATA_DIR, f"prices_{universe}.csv")
    if os.path.exists(cache) and not refresh:
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    import yfinance as yf

    raw = yf.download(tickers + [BENCHMARK], start=START, end=END,
                      auto_adjust=True, progress=False)
    prices = raw["Close"][tickers + [BENCHMARK]].dropna(how="any")
    os.makedirs(DATA_DIR, exist_ok=True)
    prices.to_csv(cache)
    return prices


def split(prices, name, lookback=0):
    """Slice a split, keeping `lookback` extra rows before the start so the
    first decision of the split already has a full feature window."""
    start, end = SPLITS[name]
    idx = prices.index
    i0 = max(int(idx.searchsorted(pd.Timestamp(start))) - lookback, 0)
    i1 = int(idx.searchsorted(pd.Timestamp(end)))
    return prices.iloc[i0:i1]


if __name__ == "__main__":
    p = load_prices(refresh=True)
    print(p.shape, p.index[0].date(), p.index[-1].date())
    for k in SPLITS:
        s = split(p, k)
        print(f"{k:9s} {len(s):5d} days  {s.index[0].date()} -> {s.index[-1].date()}")
    r = np.log(p / p.shift(1)).dropna()
    print("annualized mean log return (test):")
    print((split(r, "test").mean() * 252).round(3).to_string())
