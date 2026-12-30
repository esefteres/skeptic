"""The skeptic's toolkit: deterministic tests that try to break a backtest result.

The claim being attacked is always: "this strategy beats buy-and-hold on a
risk-adjusted basis" (higher Sharpe ratio). Each attack returns passed=True
(claim survived), False (claim broke) or None (couldn't run, e.g. not enough data).
The skeptic agent decides WHICH attacks to run; it never computes the numbers.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

from skeptic import backtest as bt
from skeptic.schemas import StrategySpec


@dataclass
class AttackContext:
    spec: StrategySpec
    close: pd.Series                                   # main symbol's closes
    baseline: bt.BacktestResult
    load_universe: Callable[[], dict[str, pd.Series]]  # other stocks, loaded only if needed


@dataclass
class AttackResult:
    name: str
    passed: bool | None
    detail: str
    numbers: dict = field(default_factory=dict)

    def __post_init__(self):                          # numpy types -> plain Python (for JSON)
        if self.passed is not None:
            self.passed = bool(self.passed)
        self.numbers = {k: (float(v) if isinstance(v, (int, float, np.number)) else v)
                        for k, v in self.numbers.items()}


@dataclass(frozen=True)
class Attack:
    func: Callable[[AttackContext], AttackResult]
    description: str


def _run(ctx: AttackContext, close: pd.Series | None = None, **overrides) -> bt.BacktestResult:
    kw = {"params": ctx.spec.params, "cost_bps": ctx.spec.cost_bps} | overrides
    return bt.run_backtest(ctx.close if close is None else close, ctx.spec.strategy, **kw)


# ---------------------------------------------------------------- attacks

def delay_one_day(ctx: AttackContext) -> AttackResult:
    base = ctx.baseline.metrics["sharpe"]
    late = _run(ctx, delay=1).metrics["sharpe"]
    drop = base - late
    return AttackResult(
        "delay_one_day", passed=drop <= 0.3,
        detail=(f"Acting one day late moved Sharpe from {base:.2f} to {late:.2f}. "
                + ("Stable, so no sign of lookahead." if drop <= 0.3 else
                   "A collapse like this usually means the strategy sees the future.")),
        numbers={"sharpe": base, "sharpe_delayed": late})


def double_costs(ctx: AttackContext) -> AttackResult:
    r = _run(ctx, cost_bps=ctx.spec.cost_bps * 2)
    return AttackResult(
        "double_costs", passed=r.excess_sharpe >= 0,
        detail=(f"At {ctx.spec.cost_bps * 2:g} bps per trade, Sharpe {r.metrics['sharpe']:.2f} "
                f"vs buy-and-hold {r.benchmark['sharpe']:.2f}."),
        numbers={"excess_sharpe": r.excess_sharpe, "trades": r.metrics["trades"]})


def time_split(ctx: AttackContext) -> AttackResult:
    b = ctx.baseline
    mid = len(b.returns) // 2
    halves = []
    for part in (slice(None, mid), slice(mid, None)):
        s = bt.compute_metrics(b.returns.iloc[part])["sharpe"]
        k = bt.compute_metrics(b.benchmark_returns.iloc[part])["sharpe"]
        halves.append((b.returns.index[part][0], b.returns.index[part][-1], s - k))
    wins = sum(ex >= 0 for *_, ex in halves)
    text = "; ".join(f"{a:%Y}-{z:%Y}: excess Sharpe {ex:+.2f}" for a, z, ex in halves)
    verdict = {2: "Works in both halves.", 1: "Only works in one half of history.",
               0: "Doesn't beat buy-and-hold in either half."}[wins]
    return AttackResult("time_split", passed=wins == 2, detail=f"{text}. {verdict}",
                        numbers={"first_half": halves[0][2], "second_half": halves[1][2]})


def parameter_sensitivity(ctx: AttackContext) -> AttackResult:
    variants = []
    for name, value in ctx.spec.params.items():
        for factor in (0.8, 1.2):
            new = dict(ctx.spec.params)
            new[name] = type(value)(round(value * factor)) if isinstance(value, int) \
                else value * factor
            try:
                variants.append((new, bt.validate_params(ctx.spec.strategy, new)))
            except ValueError:
                pass                                     # nudge went out of range; skip
    if not variants:
        return AttackResult("parameter_sensitivity", None, "No parameters to nudge.")
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda v: _run(ctx, params=v[1]).excess_sharpe, variants))
    share = float(np.mean([ex >= 0 for ex in results]))
    return AttackResult(
        "parameter_sensitivity", passed=share >= 0.75,
        detail=(f"Beat buy-and-hold in {share:.0%} of {len(results)} nearby settings "
                f"(±20% on each parameter). Excess Sharpe ranged {min(results):+.2f} to "
                f"{max(results):+.2f}."),
        numbers={"share_beating": share, "min": min(results), "max": max(results)})


def other_stocks(ctx: AttackContext) -> AttackResult:
    universe = {s: c for s, c in ctx.load_universe().items() if s != ctx.spec.symbol}

    def one(item):
        try:
            return item[0], _run(ctx, close=item[1]).excess_sharpe
        except ValueError:
            return item[0], None                         # too little data for this stock

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = {s: ex for s, ex in pool.map(one, universe.items()) if ex is not None}
    if len(results) < 5:
        return AttackResult("other_stocks", None,
                            f"Only {len(results)} other stocks had usable data; need 5.")
    share = float(np.mean([ex >= 0 for ex in results.values()]))
    best = max(results, key=results.get)
    worst = min(results, key=results.get)
    return AttackResult(
        "other_stocks", passed=share >= 0.6,
        detail=(f"Beat buy-and-hold on {share:.0%} of {len(results)} other large NSE stocks "
                f"(best {best}, worst {worst})."),
        numbers={"share_beating": share, "tested": len(results)})


def random_entries(ctx: AttackContext, n: int = 500, seed: int = 0) -> AttackResult:
    """Compare with the same in/out pattern shifted to random start dates."""
    b = ctx.baseline
    pos = b.position.to_numpy()
    if pos.min() == pos.max():
        return AttackResult("random_entries", None, "Always in (or out of) the market; "
                            "there is no timing to compare.")
    daily = ctx.close.loc[b.returns.index].pct_change().fillna(0.0).to_numpy()
    n_days = len(pos)
    offsets = np.random.default_rng(seed).integers(1, n_days, size=n)
    idx = (np.arange(n_days)[None, :] - offsets[:, None]) % n_days
    rand = pos[idx] * daily                                    # n random timings, before costs

    def sharpe(r):
        sd = r.std(axis=-1)
        return np.where(sd > 0, r.mean(axis=-1) / np.where(sd > 0, sd, 1) * np.sqrt(252), 0)

    actual = float(sharpe(pos * daily))
    p = float((sharpe(rand) >= actual).mean())
    return AttackResult(
        "random_entries", passed=p <= 0.10,
        detail=(f"{p:.0%} of {n} random timings with the same pattern did at least as well "
                f"(Sharpe {actual:.2f} before costs). "
                + ("The timing looks meaningful." if p <= 0.10 else
                   "Random timing does about as well, so the signal may add little.")),
        numbers={"p_value": p, "sharpe_gross": actual})


ATTACKS: dict[str, Attack] = {
    "delay_one_day": Attack(delay_one_day, "Act one day later. Catches strategies that "
                                           "accidentally use future information."),
    "double_costs": Attack(double_costs, "Double the trading costs. Catches strategies whose "
                                         "edge is eaten by fees."),
    "time_split": Attack(time_split, "Check each half of history separately. Catches results "
                                     "that come from one lucky period."),
    "parameter_sensitivity": Attack(parameter_sensitivity, "Nudge each parameter ±20%. Catches "
                                    "settings that were cherry-picked."),
    "other_stocks": Attack(other_stocks, "Run on other large NSE stocks. Catches results that "
                                         "only work on one stock."),
    "random_entries": Attack(random_entries, "Compare with randomly shifted timing. Catches "
                                             "signals no better than chance."),
}


def run_attack(name: str, ctx: AttackContext) -> AttackResult:
    """Run one attack; an error becomes a result, never a crash."""
    try:
        return ATTACKS[name].func(ctx)
    except Exception as e:                                       # noqa: BLE001
        return AttackResult(name, None, f"Could not run: {type(e).__name__}: {e}")
