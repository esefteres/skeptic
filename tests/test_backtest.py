"""Tests for backtest.py, on small made-up price series with known answers.

Run with:  python -m pytest tests/test_backtest.py -v
"""
import numpy as np
import pandas as pd
import pytest

from skeptic import backtest as bt


def prices(values):
    idx = pd.bdate_range("2020-01-01", periods=len(values))
    return pd.Series(values, index=idx, dtype=float)


# ------------------------------------------------------------ the shift(1) rule

def test_no_lookahead_decision_applies_to_next_day(monkeypatch):
    """A signal on day 2 must only earn day 3's return, never day 2's."""
    close = prices([100, 100, 110, 121, 121])        # +10% on day 2, +10% on day 3

    def signal_on_day_2(c):
        s = pd.Series(0.0, index=c.index)
        s.iloc[2] = 1.0
        return s

    fake = bt.StrategyDef(signal_on_day_2, {}, "test")
    monkeypatch.setitem(bt.STRATEGIES, "test", fake)
    r = bt.run_backtest(close, "test", cost_bps=0)

    assert r.returns.iloc[2] == 0.0                     # decided at day 2's close: no day-2 gain
    assert r.returns.iloc[3] == pytest.approx(0.10)     # earns day 3's move
    assert r.position.tolist() == [0, 0, 0, 1, 0]


def test_delay_exposes_a_strategy_that_peeks_at_the_future(monkeypatch):
    """shift(1) can't stop lookahead written INTO a strategy. Delaying it one day exposes it."""
    rng = np.random.default_rng(0)
    close = prices(100 * np.cumprod(1 + rng.normal(0, 0.01, 500)))

    def cheat(c):
        return (c.pct_change().shift(-1) > 0).astype(float)   # 1 if TOMORROW goes up

    monkeypatch.setitem(bt.STRATEGIES, "cheat", bt.StrategyDef(cheat, {}, "cheat"))
    normal = bt.run_backtest(close, "cheat", cost_bps=0)
    delayed = bt.run_backtest(close, "cheat", cost_bps=0, delay=1)

    assert normal.metrics["sharpe"] > 5        # impossibly good: a red flag by itself
    assert delayed.metrics["sharpe"] < 2       # collapses once it can't see the future


def test_delay_barely_changes_a_genuine_strategy():
    rng = np.random.default_rng(1)
    close = prices(100 * np.cumprod(1 + rng.normal(0.0004, 0.01, 1500)))
    normal = bt.run_backtest(close, "ma_crossover", {"fast": 20, "slow": 100}, cost_bps=0)
    delayed = bt.run_backtest(close, "ma_crossover", {"fast": 20, "slow": 100},
                              cost_bps=0, delay=1)
    assert abs(normal.metrics["sharpe"] - delayed.metrics["sharpe"]) < 0.3


# ------------------------------------------------------------ costs

def test_buy_and_hold_pays_one_entry_cost():
    close = prices([100, 110, 121])
    r = bt.run_backtest(close, "buy_and_hold", cost_bps=50)       # 0.5% per trade
    # day 0: nothing; day 1: enter (pay 0.5%) and earn +10%; day 2: +10%
    assert r.returns.tolist() == pytest.approx([0.0, 0.10 - 0.005, 0.10])
    assert r.metrics["trades"] == 1


def test_costs_scale_with_trades(monkeypatch):
    close = prices([100] * 11)                        # flat prices: only costs matter

    def flip(c):
        return pd.Series([i % 2 for i in range(len(c))], index=c.index, dtype=float)

    monkeypatch.setitem(bt.STRATEGIES, "flip", bt.StrategyDef(flip, {}, "flip"))
    r = bt.run_backtest(close, "flip", cost_bps=10)
    trades = r.metrics["trades"]
    assert trades == 9
    assert r.returns.sum() == pytest.approx(-trades * 0.001)


# ------------------------------------------------------------ strategies

def test_ma_crossover_follows_the_trend():
    up = list(np.linspace(100, 200, 60))
    down = list(np.linspace(200, 100, 60))
    r = bt.run_backtest(prices(up + down), "ma_crossover", {"fast": 5, "slow": 20}, cost_bps=0)
    pos = r.position
    assert pos.iloc[10:35].eq(1).all()                # invested during the rise
    assert pos.iloc[-10:].eq(0).all()                 # out by the end of the fall


def test_rsi_bounds_and_extremes():
    assert bt.rsi(prices(range(1, 60))).dropna().eq(100).all()    # only up days -> 100
    values = bt.rsi(prices(100 + np.sin(np.arange(200) / 5) * 10)).dropna()
    assert values.between(0, 100).all()


def test_warm_up_days_are_excluded():
    close = prices(np.linspace(100, 150, 300))
    r = bt.run_backtest(close, "ma_crossover", {"fast": 10, "slow": 200}, cost_bps=0)
    assert len(r.returns) == 300 - 199                # starts once the 200-day average exists


# ------------------------------------------------------------ metrics

def test_drawdown_known_answer():
    returns = pd.Series([0.0, 0.20, -0.25, 0.2222222, 0.1818182])   # 100,120,90,110,130
    m = bt.compute_metrics(returns)
    assert m["max_drawdown"] == pytest.approx(-0.25)
    assert m["total_return"] == pytest.approx(0.30, abs=1e-6)


def test_drawdown_counts_loss_from_the_start():
    m = bt.compute_metrics(pd.Series([-0.10, 0.0, 0.0]))
    assert m["max_drawdown"] == pytest.approx(-0.10)


# ------------------------------------------------------------ validation

@pytest.mark.parametrize("strategy, params, message", [
    ("nope", {}, "unknown strategy"),
    ("ma_crossover", {"fast": 200, "slow": 50}, "must be smaller"),
    ("ma_crossover", {"window": 5}, "unknown parameter"),
    ("rsi_reversion", {"low": 0}, "out of range"),
])
def test_bad_params_give_clear_errors(strategy, params, message):
    with pytest.raises(ValueError, match=message):
        bt.validate_params(strategy, params)


def test_too_little_data_is_an_error():
    with pytest.raises(ValueError, match="not enough data"):
        bt.run_backtest(prices(np.linspace(100, 110, 50)), "ma_crossover")
