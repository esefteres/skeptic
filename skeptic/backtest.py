"""Backtest engine for Skeptic.

Pure Python and pandas, no AI. Agents choose strategies and parameters;
this file does all the math.

Usage from the command line (reads from data.py's cache):
    python -m skeptic.backtest ^NSEI ma_crossover fast=50 slow=200
    python -m skeptic.backtest RELIANCE.NS rsi_reversion period=14 low=30 high=70 --cost-bps 20

Timing convention (important):
    A signal is computed from day t's close, and the position is held from
    day t to day t+1, i.e. we assume you trade at the same close the signal was
    computed on (a "market-on-close" order). `position = signal.shift(1)` makes
    sure day t+1's return is earned with day t's decision, never day t+1's.
    The skeptic's "delay one day" attack tests the stricter case.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

TRADING_DAYS = 252


# ---------------------------------------------------------------- strategies
# Each strategy takes a Series of closes and returns a "signal" Series:
#   1 = be in the market, 0 = be in cash, NaN = not enough history yet (warm-up).

def buy_and_hold(close: pd.Series) -> pd.Series:
    return pd.Series(1.0, index=close.index)


def ma_crossover(close: pd.Series, fast: int = 50, slow: int = 200) -> pd.Series:
    """Trend following: in the market while the fast average is above the slow one."""
    fast_ma = close.rolling(fast).mean()
    slow_ma = close.rolling(slow).mean()
    signal = (fast_ma > slow_ma).astype(float)
    return signal.where(slow_ma.notna())          # NaN until 'slow' days of history exist


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Relative Strength Index (Wilder's version), between 0 and 100."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss
    out = 100 - 100 / (1 + rs)
    return out.where(avg_loss != 0, 100.0).where(avg_gain.notna())


def rsi_reversion(close: pd.Series, period: int = 14, low: float = 30,
                  high: float = 70) -> pd.Series:
    """Mean reversion: buy when RSI drops below `low`, sell when it rises above `high`."""
    r = rsi(close, period)
    signal = pd.Series(np.nan, index=close.index)
    signal[r < low] = 1.0
    signal[r > high] = 0.0
    signal = signal.ffill()                        # hold the last decision in between
    signal[r.notna() & signal.isna()] = 0.0        # start in cash once RSI exists
    return signal


@dataclass(frozen=True)
class StrategyDef:
    func: Callable[..., pd.Series]
    params: dict[str, tuple[type, float, float, float]]   # name -> (type, default, min, max)
    description: str


STRATEGIES: dict[str, StrategyDef] = {
    "buy_and_hold": StrategyDef(buy_and_hold, {}, "Always invested. The benchmark."),
    "ma_crossover": StrategyDef(
        ma_crossover,
        {"fast": (int, 50, 2, 250), "slow": (int, 200, 5, 400)},
        "Trend following: invested while the fast moving average is above the slow one."),
    "rsi_reversion": StrategyDef(
        rsi_reversion,
        {"period": (int, 14, 2, 100), "low": (float, 30, 1, 50), "high": (float, 70, 50, 99)},
        "Mean reversion: buy when RSI is below `low`, sell when it is above `high`."),
}


def validate_params(strategy: str, params: dict) -> dict:
    """Fill defaults, convert types, enforce ranges. Raises ValueError with a clear message
    (the parser agent will feed this message back to the LLM to fix its output)."""
    if strategy not in STRATEGIES:
        raise ValueError(f"unknown strategy '{strategy}'; choose from {list(STRATEGIES)}")
    spec = STRATEGIES[strategy].params
    unknown = set(params) - set(spec)
    if unknown:
        raise ValueError(f"unknown parameter(s) {sorted(unknown)} for {strategy}; "
                         f"allowed: {list(spec)}")
    clean = {}
    for name, (typ, default, lo, hi) in spec.items():
        value = typ(params.get(name, default))
        if not lo <= value <= hi:
            raise ValueError(f"{name}={value} out of range [{lo}, {hi}]")
        clean[name] = value
    if strategy == "ma_crossover" and clean["fast"] >= clean["slow"]:
        raise ValueError(f"fast ({clean['fast']}) must be smaller than slow ({clean['slow']})")
    if strategy == "rsi_reversion" and clean["low"] >= clean["high"]:
        raise ValueError(f"low ({clean['low']}) must be smaller than high ({clean['high']})")
    return clean


# ---------------------------------------------------------------- metrics

def compute_metrics(returns: pd.Series, position: pd.Series | None = None,
                    risk_free: float = 0.0) -> dict:
    r = returns.dropna()
    n = len(r)
    if n < 2:
        raise ValueError("need at least 2 days of returns")
    total = (1 + r).prod() - 1
    vol = r.std() * np.sqrt(TRADING_DAYS)
    equity = (1 + r).cumprod()
    drawdown = equity / equity.cummax().clip(lower=1.0) - 1   # start value counts as a peak
    out = {
        "days": n,
        "total_return": total,
        "cagr": (1 + total) ** (TRADING_DAYS / n) - 1,
        "ann_vol": vol,
        "sharpe": (r.mean() * TRADING_DAYS - risk_free) / vol if vol > 0 else np.nan,
        "max_drawdown": drawdown.min(),
    }
    if position is not None:
        turnover = position.diff().fillna(position.iloc[0]).abs()
        out["trades"] = int((turnover > 0).sum())
        out["exposure"] = position.mean()                  # share of days invested
    return out


# ---------------------------------------------------------------- engine

@dataclass
class BacktestResult:
    strategy: str
    params: dict
    cost_bps: float
    returns: pd.Series            # daily strategy returns after costs
    equity: pd.Series             # value of 1 unit invested
    position: pd.Series           # 0/1 held each day
    metrics: dict
    benchmark: dict               # buy-and-hold metrics over the same days
    benchmark_returns: pd.Series = None   # buy-and-hold daily returns over the same days
    warnings: list[str] = field(default_factory=list)

    @property
    def excess_sharpe(self) -> float:
        """How much better (or worse) than buy-and-hold, in Sharpe terms."""
        return self.metrics["sharpe"] - self.benchmark["sharpe"]


def run_backtest(close: pd.Series, strategy: str, params: dict | None = None,
                 cost_bps: float = 10, risk_free: float = 0.0,
                 delay: int = 0) -> BacktestResult:
    """Simulate a long-only strategy on one price series.

    cost_bps: cost per trade in basis points (10 bps = 0.10% each time you buy or sell).
    delay:    extra days between a signal and acting on it. shift(1) stops the engine from
              adding lookahead, but it can't fix a strategy that peeks at the future itself.
              A genuine strategy barely changes with delay=1; one that cheats collapses.
    """
    params = validate_params(strategy, params or {})
    close = close.dropna().sort_index()
    signal = STRATEGIES[strategy].func(close, **params)

    first = signal.first_valid_index()
    if first is None:
        raise ValueError(f"not enough data: {len(close)} days is too short for "
                         f"{strategy} {params}")
    close, signal = close.loc[first:], signal.loc[first:].fillna(0.0)

    daily = close.pct_change().fillna(0.0)
    position = signal.shift(1 + delay).fillna(0.0)          # yesterday's decision, today's return
    turnover = position.diff().fillna(position.iloc[0]).abs()
    strat = position * daily - turnover * cost_bps / 10_000

    # Benchmark: buy on the same first day, pay one entry cost, hold.
    bench_pos = pd.Series(1.0, index=close.index).shift(1).fillna(0.0)
    bench_turn = bench_pos.diff().fillna(bench_pos.iloc[0]).abs()
    bench = bench_pos * daily - bench_turn * cost_bps / 10_000

    result = BacktestResult(
        strategy=strategy, params=params, cost_bps=cost_bps,
        returns=strat, equity=(1 + strat).cumprod(), position=position,
        metrics=compute_metrics(strat, position, risk_free),
        benchmark=compute_metrics(bench, bench_pos, risk_free),
        benchmark_returns=bench,
    )
    trades = result.metrics["trades"]
    if strategy != "buy_and_hold" and trades < 30:
        result.warnings.append(f"only {trades} trades: too few to trust the result")
    if len(close) < 2 * TRADING_DAYS:
        result.warnings.append(f"only {len(close)} trading days tested (under 2 years)")
    return result


# ---------------------------------------------------------------- CLI

def _fmt(m: dict) -> str:
    s = (f"total {m['total_return']:+8.1%}   CAGR {m['cagr']:+6.1%}   vol {m['ann_vol']:5.1%}   "
         f"Sharpe {m['sharpe']:5.2f}   max DD {m['max_drawdown']:6.1%}")
    if "trades" in m:
        s += f"   trades {m['trades']:4d}   invested {m['exposure']:4.0%}"
    return s


def main() -> None:
    from skeptic.data import get_prices, to_wide

    p = argparse.ArgumentParser(description="Backtest one strategy on one symbol.")
    p.add_argument("symbol")
    p.add_argument("strategy", choices=list(STRATEGIES))
    p.add_argument("params", nargs="*", help="key=value, e.g. fast=50 slow=200")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--cost-bps", type=float, default=10)
    args = p.parse_args()

    params = dict(kv.split("=", 1) for kv in args.params)
    data = get_prices([args.symbol], args.start, args.end)
    if data.failed:
        raise SystemExit(f"data error: {data.failed}")
    close = to_wide(data.prices)[args.symbol.upper()]

    try:
        r = run_backtest(close, args.strategy, params, cost_bps=args.cost_bps)
    except ValueError as e:
        raise SystemExit(f"error: {e}")
    print(f"{args.symbol}  {r.strategy} {r.params}  cost {r.cost_bps} bps  "
          f"{r.returns.index[0]:%Y-%m-%d} to {r.returns.index[-1]:%Y-%m-%d}")
    print(f"  strategy:     {_fmt(r.metrics)}")
    print(f"  buy & hold:   {_fmt(r.benchmark)}")
    for w in r.warnings:
        print("  WARNING:", w)


if __name__ == "__main__":
    main()
