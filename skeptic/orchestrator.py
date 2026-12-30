"""Runs one request through the whole pipeline as a small state machine:

    PARSE -> FETCH -> BACKTEST -> SKEPTIC -> VERDICT -> DONE
      |         |         |
      v         v         v
   CLARIFY   FAILED    FAILED

Every state is timed and logged to the trace store.

Usage (from the repository folder):
    python -m skeptic.orchestrator "Buy Reliance when the 50-day average crosses above the 200-day"
"""
from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

import pandas as pd

from skeptic import backtest as bt
from skeptic import data
from skeptic.agents import (AgentError, ParserAgent, SkepticAgent, VerdictWriter, baseline_summary,
                    score_and_label)
from skeptic.attacks import AttackContext, AttackResult
from skeptic.config import NSE_UNIVERSE, TRACE_DB
from skeptic.llm import LLM, get_llm
from skeptic.schemas import Clarification, StrategySpec, VerdictText
from skeptic.tracing import TraceStore

log = logging.getLogger("orchestrator")


class State(str, Enum):
    PARSE = "parse"
    FETCH = "fetch"
    BACKTEST = "backtest"
    SKEPTIC = "skeptic"
    VERDICT = "verdict"
    DONE = "done"
    CLARIFY = "needs_clarification"
    FAILED = "failed"


TERMINAL = {State.DONE, State.CLARIFY, State.FAILED}


@dataclass
class RunResult:
    run_id: str
    status: State
    request: str
    spec: StrategySpec | None = None
    question: str | None = None
    error: str | None = None
    close: pd.Series | None = None
    baseline: bt.BacktestResult | None = None
    attacks: dict[str, AttackResult] = field(default_factory=dict)
    rounds: list[dict] = field(default_factory=list)
    score: int | None = None
    label: str | None = None
    verdict: VerdictText | None = None
    warnings: list[str] = field(default_factory=list)


class Orchestrator:
    def __init__(self, llm: LLM | None = None, store: TraceStore | None = None,
                 cache_dir: Path | str = data.CACHE_DIR, universe: list[str] = NSE_UNIVERSE,
                 max_attacks: int = 6):
        self.llm = llm or get_llm()
        self.store = store or TraceStore(TRACE_DB)
        self.cache_dir, self.universe = cache_dir, universe
        self.parser = ParserAgent(self.llm)
        self.skeptic = SkepticAgent(self.llm, max_attacks=max_attacks)
        self.writer = VerdictWriter(self.llm)

    def run(self, request: str) -> RunResult:
        if hasattr(self.llm, "reset"):
            self.llm.reset()                                  # retry the real model each run
        r = RunResult(run_id=self.store.start_run(request, self.llm.name),
                      status=State.PARSE, request=request)
        handlers = {State.PARSE: self._parse, State.FETCH: self._fetch,
                    State.BACKTEST: self._backtest, State.SKEPTIC: self._skeptic,
                    State.VERDICT: self._verdict}
        for _ in range(10):                                   # hard stop on step count
            if r.status in TERMINAL:
                break
            state = r.status
            try:
                with self.store.step(r.run_id, state.value) as detail:
                    r.status = handlers[state](r, detail)
            except Exception as e:                            # anything unexpected
                r.status, r.error = State.FAILED, f"{state.value} step failed: {e}"
        if getattr(self.llm, "degraded", False):
            r.warnings.append(f"LLM unreachable ({self.llm.last_error}); this run used the "
                              "rule-based fallback, so the agents' decisions were not made "
                              "by the real model")
        self.store.finish_run(r.run_id, r.status.value, {"llm": self.llm.name,
            "spec": r.spec.model_dump() if r.spec else None, "score": r.score,
            "label": r.label, "error": r.error, "question": r.question})
        return r

    # ---------------------------------------------------------- states

    def _parse(self, r: RunResult, d: dict) -> State:
        try:
            out, calls = self.parser.parse(r.request)
        except AgentError as e:
            r.error = f"Couldn't understand the request: {e}"
            d.update(_status="error", error=str(e))
            return State.FAILED
        d.update(attempts=calls.attempts, rejected=calls.errors)
        if isinstance(out, Clarification):
            r.question = out.question
            d["question"] = out.question
            return State.CLARIFY
        r.spec = out
        d["spec"] = out.model_dump()
        return State.FETCH

    def _fetch(self, r: RunResult, d: dict) -> State:
        s = r.spec
        res = data.get_prices([s.symbol], s.start, s.end, cache_dir=self.cache_dir)
        d.update(rows=len(res.prices), failed=res.failed, warnings=res.warnings)
        r.warnings += res.warnings
        if res.failed or res.prices.empty:
            r.error = f"No price data for {s.symbol}: {res.failed.get(s.symbol, 'empty')}"
            d["_status"] = "error"
            return State.FAILED
        r.close = data.to_wide(res.prices)[s.symbol]
        return State.BACKTEST

    def _backtest(self, r: RunResult, d: dict) -> State:
        s = r.spec
        try:
            r.baseline = bt.run_backtest(r.close, s.strategy, s.params, cost_bps=s.cost_bps)
        except ValueError as e:
            r.error = str(e)
            d["_status"] = "error"
            return State.FAILED
        r.warnings += r.baseline.warnings
        d.update(baseline_summary(r.baseline))
        return State.SKEPTIC

    def _skeptic(self, r: RunResult, d: dict) -> State:
        cache: dict = {}

        def load_universe() -> dict[str, pd.Series]:
            if "u" not in cache:
                res = data.get_prices(self.universe, r.spec.start, r.spec.end,
                                      cache_dir=self.cache_dir)
                wide = data.to_wide(res.prices) if not res.prices.empty else pd.DataFrame()
                cache["u"] = {c: wide[c].dropna() for c in wide.columns}
                r.warnings += [f"other_stocks: {s} failed to load" for s in res.failed]
            return cache["u"]

        ctx = AttackContext(r.spec, r.close, r.baseline, load_universe)
        report = self.skeptic.investigate(
            ctx, on_round=lambda rd: self.store.log(r.run_id, "skeptic_round", "ok", rd,
                                                    rd.get("duration_ms", 0)))
        r.attacks, r.rounds = report.results, report.rounds
        d.update(rounds=len(report.rounds), attacks_run=list(report.results),
                 used_fallback=report.used_fallback)
        return State.VERDICT

    def _verdict(self, r: RunResult, d: dict) -> State:
        r.score, r.label = score_and_label(r.baseline, r.attacks)
        r.verdict, fallback = self.writer.write(r.spec, r.baseline, r.attacks, r.score, r.label)
        d.update(score=r.score, label=r.label, used_fallback=fallback)
        return State.DONE


# ---------------------------------------------------------------- CLI

def main() -> None:
    p = argparse.ArgumentParser(description="Test a trading idea and attack the result.")
    p.add_argument("request")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="show every LLM call, retry and download as it happens")
    args = p.parse_args()
    logging.basicConfig(level=logging.WARNING, format="  %(levelname)s %(name)s: %(message)s")
    for name in ("data", "agents"):
        logging.getLogger(name).setLevel(logging.INFO)
    if args.verbose:
        logging.getLogger("openai").setLevel(logging.INFO)          # shows HTTP retries
        logging.getLogger("anthropic").setLevel(logging.INFO)

    orch = Orchestrator(store=TraceStore(TRACE_DB, echo=True))
    print(f"Using {orch.llm.name}. Progress:", flush=True)
    r = orch.run(args.request)
    print(f"\nRun {r.run_id}  [{orch.llm.name}]  status: {r.status.value}")
    if r.status == State.CLARIFY:
        print("Question:", r.question)
    elif r.status == State.FAILED:
        print("Error:", r.error)
    else:
        b = r.baseline
        print(f"Spec: {r.spec.symbol} {r.spec.strategy} {r.spec.params} "
              f"cost {r.spec.cost_bps:g} bps from {r.spec.start}")
        print(f"Baseline: Sharpe {b.metrics['sharpe']:.2f} vs buy-and-hold "
              f"{b.benchmark['sharpe']:.2f}, {b.metrics['trades']} trades, "
              f"max DD {b.metrics['max_drawdown']:.1%}")
        for rd in r.rounds:
            print(f"\nRound {rd['round']}: {rd['action']} {rd['attacks']}"
                  f"{'  (fallback)' if rd['fallback'] else ''}\n  why: {rd['reason']}")
            for n in rd["attacks"]:
                a = r.attacks[n]
                mark = {True: "PASS", False: "FAIL", None: "SKIP"}[a.passed]
                print(f"  [{mark}] {n}: {a.detail}")
        print(f"\nRobustness score: {r.score}/100  ->  {r.label}")
        print(r.verdict.summary)
        print("\nNot investment advice: a historical test, not a prediction.")
    for w in dict.fromkeys(r.warnings):
        print("WARNING:", w)
    print("\nTrace:")
    for s in orch.store.steps(r.run_id):
        print(f"  {s['seq']:2d} {s['state']:<14} {s['status']:<6} {s['duration_ms']:>6} ms")


if __name__ == "__main__":
    main()
