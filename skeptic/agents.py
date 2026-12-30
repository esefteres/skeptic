"""The three LLM agents. Each one:
  1. builds a prompt,
  2. asks the LLM for JSON,
  3. validates it against a schema (and the backtest's own rules),
  4. on failure, sends the error back and retries (up to `max_attempts`),
  5. falls back to safe, deterministic behaviour if the LLM keeps failing.
"""
from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from dataclasses import dataclass, field
from typing import Callable, TypeVar

from pydantic import ValidationError

from skeptic import backtest as bt
from skeptic.attacks import ATTACKS, AttackContext, AttackResult, run_attack
from skeptic.config import NAME_TO_TICKER
from skeptic.llm import LLM, extract_json
from skeptic.schemas import (Clarification, SkepticPlan, StrategySpec, VerdictText,
                     parse_result_adapter)

log = logging.getLogger("agents")
T = TypeVar("T")


class AgentError(Exception):
    """The LLM never produced a valid answer."""


@dataclass
class CallLog:
    attempts: int = 0
    errors: list[str] = field(default_factory=list)


def call_with_retries(llm: LLM, task: str, system: str, user: str, context: dict,
                      validate: Callable[[dict], T], max_attempts: int = 3) -> tuple[T, CallLog]:
    """Ask, validate, and on failure retry with the error message added to the prompt."""
    calls = CallLog()
    prompt = user
    provider_failures = 0
    for _ in range(max_attempts):
        calls.attempts += 1
        log.info("%s: asking %s (attempt %d)", task, llm.name, calls.attempts)
        try:
            raw = llm.complete(task, system, prompt, context)
            return validate(extract_json(raw)), calls
        except (ValueError, ValidationError, json.JSONDecodeError) as e:
            if isinstance(e, ValidationError):
                msg = "; ".join(f"{'.'.join(map(str, x['loc'])) or 'input'}: {x['msg']}"
                                for x in e.errors())
            else:
                msg = (str(e).splitlines() or [type(e).__name__])[0]
            calls.errors.append(msg)
            prompt = (f"{user}\n\nYour previous answer was rejected: {msg}\n"
                      "Fix it and reply with only the corrected JSON object.")
        except Exception as e:                       # provider outage, timeout, bad key, etc.
            calls.errors.append(f"{type(e).__name__}: {e}")
            log.warning("%s: %s failed: %s: %s", task, llm.name, type(e).__name__, e)
            provider_failures += 1
            if provider_failures >= 2:               # the SDK already retried; don't pile on
                break
    raise AgentError(f"{task}: no valid answer after {calls.attempts} attempt(s): {calls.errors}")


# ---------------------------------------------------------------- parser agent

PARSER_SYSTEM = """You turn a trading idea written in plain English into a testable spec.
Reply with ONLY a JSON object, in one of these two forms:

{"kind": "spec", "symbol": "<Yahoo ticker>", "strategy": "<name>", "params": {...},
 "start": "YYYY-MM-DD" (optional), "cost_bps": <number> (optional)}

{"kind": "clarify", "question": "<one short question>"}

Rules:
- Use only these strategies and parameters (name: parameters with default, min, max):
<<STRATEGIES>>
- NSE stocks use the .NS suffix (RELIANCE.NS); NIFTY 50 is ^NSEI. Known names: <<NAMES>>
- If the stock or the rule is unclear, or the idea can't be expressed with these
  strategies, use "clarify". Never guess a stock the user didn't mention.
- Never give investment advice."""


def _strategy_catalogue() -> str:
    lines = []
    for name, s in bt.STRATEGIES.items():
        ps = ", ".join(f"{p} ({d}, {lo}-{hi})" for p, (_, d, lo, hi) in s.params.items())
        lines.append(f"  {name}: {ps or 'no parameters'} - {s.description}")
    return "\n".join(lines)


class ParserAgent:
    def __init__(self, llm: LLM, max_attempts: int = 3):
        self.llm, self.max_attempts = llm, max_attempts

    def parse(self, request: str) -> tuple[StrategySpec | Clarification, CallLog]:
        if not request or not request.strip():
            return Clarification(question="What trading idea would you like me to test?"), CallLog()
        system = (PARSER_SYSTEM.replace("<<STRATEGIES>>", _strategy_catalogue())
                  .replace("<<NAMES>>", ", ".join(sorted(NAME_TO_TICKER))))
        return call_with_retries(
            self.llm, "parse", system, f"Trading idea: {request.strip()}",
            {"request": request.strip()}, parse_result_adapter.validate_python,
            self.max_attempts)


# ---------------------------------------------------------------- skeptic agent

SKEPTIC_SYSTEM = """You are a skeptical quant reviewer. A backtest claims a strategy beats
buy-and-hold. Your job is to try to break that claim using the attacks available.
Choose which attacks to run next (1 to 3 at a time, run in parallel), based on the results
so far, or stop when you have enough evidence. Stop early if a result makes further tests
pointless (for example, signs the strategy uses future information).

Available attacks:
<<ATTACKS>>

Reply with ONLY a JSON object:
{"action": "run" or "stop", "attacks": ["<name>", ...], "reason": "<one or two sentences>"}"""


@dataclass
class SkepticReport:
    results: dict[str, AttackResult]
    rounds: list[dict]                       # what was planned each round and why
    used_fallback: bool = False


def baseline_summary(r: bt.BacktestResult) -> dict:
    return {"sharpe": round(r.metrics["sharpe"], 3),
            "benchmark_sharpe": round(r.benchmark["sharpe"], 3),
            "excess_sharpe": round(r.excess_sharpe, 3),
            "beats_benchmark": bool(r.excess_sharpe >= 0),
            "cagr": round(r.metrics["cagr"], 4),
            "benchmark_cagr": round(r.benchmark["cagr"], 4),
            "max_drawdown": round(r.metrics["max_drawdown"], 3),
            "benchmark_max_drawdown": round(r.benchmark["max_drawdown"], 3),
            "ann_vol": round(r.metrics["ann_vol"], 3),
            "trades": r.metrics["trades"], "exposure": round(r.metrics["exposure"], 3),
            "days": r.metrics["days"], "warnings": r.warnings}


class SkepticAgent:
    def __init__(self, llm: LLM, max_rounds: int = 4, max_attacks: int = 6,
                 attack_timeout: float = 60, max_attempts: int = 2):
        self.llm = llm
        self.max_rounds, self.max_attacks = max_rounds, max_attacks
        self.attack_timeout, self.max_attempts = attack_timeout, max_attempts

    def _plan(self, ctx: AttackContext, results: dict, remaining: list[str]) -> tuple[SkepticPlan, bool]:
        done = {n: {"passed": r.passed, "detail": r.detail} for n, r in results.items()}
        context = {"baseline": baseline_summary(ctx.baseline), "results": done,
                   "remaining": remaining}
        user = (f"Strategy: {ctx.spec.strategy} {ctx.spec.params} on {ctx.spec.symbol}\n"
                f"Baseline: {json.dumps(context['baseline'])}\n"
                f"Attack results so far: {json.dumps(done) if done else 'none yet'}\n"
                f"Attacks not yet run: {remaining}")
        system = SKEPTIC_SYSTEM.replace(
            "<<ATTACKS>>", "\n".join(f"- {n}: {a.description}" for n, a in ATTACKS.items()))

        def validate(d: dict) -> SkepticPlan:
            plan = SkepticPlan.model_validate(d)
            unknown = [a for a in plan.attacks if a not in remaining]
            if unknown:
                raise ValueError(f"attacks {unknown} are unknown or already run; "
                                 f"choose from {remaining}")
            if plan.action == "run" and not plan.attacks:
                raise ValueError("action is 'run' but no attacks were listed")
            return plan

        try:
            plan, _ = call_with_retries(self.llm, "plan", system, user, context, validate,
                                        self.max_attempts)
            return plan, False
        except AgentError as e:
            log.warning("skeptic planner failed, using fallback: %s", e)
            return SkepticPlan(action="run", attacks=remaining[:3],
                               reason="Planner unavailable; running the next attacks in a "
                                      "fixed order."), True

    def investigate(self, ctx: AttackContext,
                    on_round: Callable[[dict], None] | None = None) -> SkepticReport:
        results: dict[str, AttackResult] = {}
        rounds, fallback = [], False
        for i in range(self.max_rounds):
            t0 = time.perf_counter()                  # round time includes the LLM planning call
            remaining = [a for a in ATTACKS if a not in results]
            budget = self.max_attacks - len(results)
            if not remaining or budget <= 0:
                break
            plan, used_fallback = self._plan(ctx, results, remaining)
            fallback |= used_fallback
            to_run = plan.attacks[:budget] if plan.action == "run" else []
            round_log = {"round": i + 1, "action": plan.action, "attacks": to_run,
                         "reason": plan.reason, "fallback": used_fallback}
            if to_run:
                with ThreadPoolExecutor(max_workers=len(to_run)) as pool:
                    futures = {n: pool.submit(run_attack, n, ctx) for n in to_run}
                    for n, fut in futures.items():
                        try:
                            results[n] = fut.result(timeout=self.attack_timeout)
                        except FutureTimeout:
                            results[n] = AttackResult(n, None, "Timed out.")
                round_log["results"] = {n: results[n].passed for n in to_run}
            round_log["duration_ms"] = int((time.perf_counter() - t0) * 1000)
            rounds.append(round_log)
            if on_round:
                on_round(round_log)
            if not to_run:
                break
        return SkepticReport(results, rounds, fallback)


# ---------------------------------------------------------------- verdict

def score_and_label(baseline: bt.BacktestResult, results: dict[str, AttackResult]) -> tuple[int, str]:
    """Deterministic: the LLM never decides the score."""
    decided = [r for r in results.values() if r.passed is not None]
    score = round(100 * sum(r.passed for r in decided) / len(decided)) if decided else 0
    if baseline.excess_sharpe < 0:
        return score, "no edge: it does not beat buy-and-hold"
    delay = results.get("delay_one_day")
    if delay is not None and delay.passed is False:
        return score, "suspicious: the result likely depends on future information"
    if score >= 80 and len(decided) >= 4:
        return score, "survived the attacks: no sign it is just luck"
    if score >= 50:
        return score, "fragile: works only under some conditions"
    return score, "likely luck: it broke under most attacks"


VERDICT_SYSTEM = """You are a quantitative reviewer writing the verdict on a backtest that was
stress-tested by a set of attacks. Write for a reader who knows quant terminology.

- Be technical and precise: Sharpe ratio, excess Sharpe vs buy-and-hold, CAGR, max drawdown,
  annualised volatility, trade count, exposure, p-value, lookahead bias, overfitting,
  out-of-sample stability, transaction-cost sensitivity.
- Cite the specific numbers given (Sharpe, excess Sharpe, CAGR, drawdown, trades,
  p-values). Use only numbers provided; never invent or recompute any.
- State the robustness score and label exactly as given, and explain which failed attacks
  drive it and what each failure implies statistically.
- Note sample-size limits (e.g. few trades) where relevant.
- No buy/sell recommendations, no predictions, no hype.

Reply with ONLY:
{"summary": "<3-5 technical sentences>",
 "key_findings": ["<one finding per attack that matters, with its number>", ...]}"""

BANNED = ("you should buy", "you should sell", "guaranteed", "can't lose", "cannot lose",
          "risk-free profit", "sure thing")


class VerdictWriter:
    def __init__(self, llm: LLM, max_attempts: int = 2):
        self.llm, self.max_attempts = llm, max_attempts

    def write(self, spec: StrategySpec, baseline: bt.BacktestResult,
              results: dict[str, AttackResult], score: int, label: str) -> tuple[VerdictText, bool]:
        context = {"symbol": spec.symbol, "strategy": spec.strategy,
                   "baseline": baseline_summary(baseline), "score": score, "label": label,
                   "results": {n: {"passed": r.passed, "detail": r.detail}
                               for n, r in results.items()}}
        user = json.dumps(context, indent=1)

        def validate(d: dict) -> VerdictText:
            v = VerdictText.model_validate(d)
            text = (v.summary + " " + " ".join(v.key_findings)).lower()
            if bad := [b for b in BANNED if b in text]:
                raise ValueError(f"contains forbidden advice wording: {bad}")
            return v

        try:
            v, _ = call_with_retries(self.llm, "verdict", VERDICT_SYSTEM, user, context,
                                     validate, self.max_attempts)
            return v, False
        except AgentError:
            failed = [n for n, r in results.items() if r.passed is False]
            return VerdictText(
                summary=(f"{spec.strategy} on {spec.symbol}: robustness score {score}/100 "
                         f"({label}). Sharpe {baseline.metrics['sharpe']:.2f} vs "
                         f"{baseline.benchmark['sharpe']:.2f} for buy-and-hold."),
                key_findings=[f"Failed {n}: {results[n].detail}" for n in failed][:6]), True
