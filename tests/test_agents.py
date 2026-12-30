"""Tests for the agents, attacks and orchestrator. No internet and no API key needed:
prices are simulated and the LLM is the mock (or a scripted fake).

Run with:  python -m pytest tests/test_agents.py -v
"""
import json

import numpy as np
import pandas as pd
import pytest

from skeptic import backtest as bt
from skeptic import data
from skeptic.agents import AgentError, ParserAgent, SkepticAgent, VerdictWriter, call_with_retries
from skeptic.attacks import AttackContext, run_attack
from skeptic.llm import MockLLM, extract_json
from skeptic.orchestrator import Orchestrator, State
from skeptic.schemas import Clarification, StrategySpec
from skeptic.tracing import TraceStore


# ------------------------------------------------------------ helpers

def fake_prices(symbol, start, end):
    """A different random walk for each symbol, shaped like a yfinance frame."""
    if symbol.startswith("NOPE"):
        return pd.DataFrame()
    idx = pd.bdate_range("2015-01-01", "2024-12-31", tz="Asia/Kolkata", name="Date")
    rng = np.random.default_rng(sum(map(ord, symbol)))
    c = 1000 * np.cumprod(1 + rng.normal(0.0004, 0.012, len(idx)))
    c = pd.Series(c, index=idx)
    return pd.DataFrame({"Open": c, "High": c * 1.01, "Low": c * 0.99, "Close": c,
                         "Volume": 1_000_000}, index=idx)


@pytest.fixture
def fake_market(monkeypatch):
    monkeypatch.setattr(data, "_fetch_raw", fake_prices)


class ScriptedLLM:
    """Returns pre-written replies in order, and records the prompts it was sent."""
    name = "scripted"

    def __init__(self, replies):
        self.replies, self.prompts = list(replies), []

    def complete(self, task, system, user, context):
        self.prompts.append(user)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def make_ctx(close, strategy="ma_crossover", params=None, universe=None):
    spec = StrategySpec(symbol="TEST.NS", strategy=strategy, params=params or {})
    base = bt.run_backtest(close, spec.strategy, spec.params, cost_bps=spec.cost_bps)
    return AttackContext(spec, close, base, lambda: universe or {})


# ------------------------------------------------------------ JSON handling

def test_extract_json_handles_fences_and_chatter():
    assert extract_json('Sure!\n```json\n{"a": 1}\n```\nHope that helps') == {"a": 1}
    with pytest.raises(ValueError):
        extract_json("no json here")


# ------------------------------------------------------------ parser

def test_parser_reads_a_moving_average_idea():
    spec, calls = ParserAgent(MockLLM()).parse(
        "Buy Reliance when the 50-day average crosses above the 200-day, since 2016")
    assert isinstance(spec, StrategySpec)
    assert (spec.symbol, spec.strategy) == ("RELIANCE.NS", "ma_crossover")
    assert spec.params == {"fast": 50, "slow": 200}
    assert spec.start == "2016-01-01"
    assert calls.attempts == 1


def test_parser_reads_an_rsi_idea():
    spec, _ = ParserAgent(MockLLM()).parse("RSI on TCS: buy below 25, sell above 75")
    assert spec.strategy == "rsi_reversion"
    assert spec.params["low"] == 25 and spec.params["high"] == 75


def test_parser_asks_when_the_idea_is_vague():
    out, _ = ParserAgent(MockLLM()).parse("buy cheap stocks that will go up")
    assert isinstance(out, Clarification)


def test_parser_retries_after_bad_json_then_succeeds():
    llm = ScriptedLLM(["I think it's a moving average strategy!",
                       '{"kind":"spec","symbol":"TCS","strategy":"ma_crossover",'
                       '"params":{"fast":20,"slow":100}}'])
    spec, calls = ParserAgent(llm).parse("anything")
    assert spec.symbol == "TCS.NS" and calls.attempts == 2


def test_parser_feeds_validation_errors_back_to_the_llm():
    bad = '{"kind":"spec","symbol":"TCS.NS","strategy":"ma_crossover","params":{"fast":200,"slow":50}}'
    good = bad.replace('"fast":200,"slow":50', '"fast":50,"slow":200')
    llm = ScriptedLLM([bad, good])
    spec, calls = ParserAgent(llm).parse("anything")
    assert spec.params == {"fast": 50, "slow": 200}
    assert "must be smaller" in llm.prompts[1]               # the error was sent back


def test_parser_gives_up_after_max_attempts():
    llm = ScriptedLLM(["nope"] * 3)
    with pytest.raises(AgentError):
        ParserAgent(llm, max_attempts=3).parse("anything")


def test_provider_outage_is_retried():
    good = '{"kind":"clarify","question":"Which stock do you mean?"}'
    llm = ScriptedLLM([TimeoutError("provider timed out"), good])
    out, calls = ParserAgent(llm).parse("anything")
    assert isinstance(out, Clarification) and calls.attempts == 2


# ------------------------------------------------------------ attacks

def test_delay_attack_catches_a_strategy_that_sees_the_future(monkeypatch):
    def cheat(c, k: int = 1):
        return (c.pct_change().shift(-1) > 0).astype(float)

    monkeypatch.setitem(bt.STRATEGIES, "cheat",
                        bt.StrategyDef(cheat, {"k": (int, 1, 1, 5)}, "cheat"))
    close = fake_prices("X", None, None)["Close"].tz_localize(None)
    result = run_attack("delay_one_day", make_ctx(close, "cheat"))
    assert result.passed is False


def test_every_attack_runs_on_realistic_data():
    close = fake_prices("A", None, None)["Close"].tz_localize(None)
    universe = {s: fake_prices(s, None, None)["Close"].tz_localize(None)
                for s in ["B", "C", "D", "E", "F", "G"]}
    ctx = make_ctx(close, "ma_crossover", {"fast": 20, "slow": 100}, universe)
    from skeptic.attacks import ATTACKS
    for name in ATTACKS:
        r = run_attack(name, ctx)
        assert r.passed in (True, False), f"{name}: {r.detail}"


def test_broken_attack_becomes_a_result_not_a_crash(monkeypatch):
    from skeptic import attacks

    def boom(ctx):
        raise RuntimeError("bug")
    monkeypatch.setitem(attacks.ATTACKS, "boom", attacks.Attack(boom, "broken"))
    close = fake_prices("A", None, None)["Close"].tz_localize(None)
    r = run_attack("boom", make_ctx(close))
    assert r.passed is None and "bug" in r.detail


# ------------------------------------------------------------ skeptic

def test_skeptic_respects_its_attack_budget():
    close = fake_prices("A", None, None)["Close"].tz_localize(None)
    report = SkepticAgent(MockLLM(), max_attacks=2).investigate(make_ctx(close))
    assert len(report.results) == 2


def test_skeptic_falls_back_when_the_planner_talks_nonsense():
    close = fake_prices("A", None, None)["Close"].tz_localize(None)
    llm = ScriptedLLM(["garbage"] * 20)
    report = SkepticAgent(llm, max_attacks=3).investigate(make_ctx(close))
    assert report.used_fallback and len(report.results) == 3


def test_skeptic_rejects_attacks_that_dont_exist():
    close = fake_prices("A", None, None)["Close"].tz_localize(None)
    llm = ScriptedLLM([
        '{"action":"run","attacks":["hack_the_exchange"],"reason":"why not"}',
        '{"action":"run","attacks":["double_costs"],"reason":"check fees"}',
        '{"action":"stop","attacks":[],"reason":"enough evidence"}'])
    report = SkepticAgent(llm).investigate(make_ctx(close))
    assert list(report.results) == ["double_costs"]
    assert "unknown" in llm.prompts[1]


# ------------------------------------------------------------ verdict

def test_verdict_writer_blocks_investment_advice():
    close = fake_prices("A", None, None)["Close"].tz_localize(None)
    ctx = make_ctx(close)
    advice = json.dumps({"summary": "Great strategy, you should buy Reliance right now today.",
                         "key_findings": []})
    v, fallback = VerdictWriter(ScriptedLLM([advice, advice])).write(
        ctx.spec, ctx.baseline, {}, 0, "no edge")
    assert fallback and "you should buy" not in v.summary.lower()


# ------------------------------------------------------------ orchestrator

def test_end_to_end_run_with_trace(fake_market, tmp_path):
    store = TraceStore(str(tmp_path / "runs.db"))
    orch = Orchestrator(MockLLM(), store, cache_dir=tmp_path / "cache",
                        universe=["TCS.NS", "INFY.NS", "ITC.NS", "SBIN.NS", "LT.NS", "MARUTI.NS"])
    r = orch.run("Buy Reliance when the 50-day average crosses above the 200-day")

    assert r.status == State.DONE, r.error
    assert 0 <= r.score <= 100 and r.label and r.verdict.summary
    assert r.attacks                                         # the skeptic did something
    states = [s["state"] for s in store.steps(r.run_id)]
    for expected in ["parse", "fetch", "backtest", "skeptic", "verdict"]:
        assert expected in states
    assert store.recent_runs()[0]["status"] == "done"


def test_end_to_end_unknown_ticker_fails_cleanly(fake_market, tmp_path):
    orch = Orchestrator(MockLLM(), TraceStore(), cache_dir=tmp_path)
    r = orch.run("Buy NOPEXYZ.NS when the 20-day average crosses above the 100-day")
    assert r.status == State.FAILED and "No price data" in r.error


def test_end_to_end_vague_request_asks_a_question(fake_market, tmp_path):
    orch = Orchestrator(MockLLM(), TraceStore(), cache_dir=tmp_path)
    r = orch.run("make me rich")
    assert r.status == State.CLARIFY and r.question


# ------------------------------------------------------------ provider selection

@pytest.mark.parametrize("env, expected", [
    ({}, "mock"),
    ({"GEMINI_API_KEY": "x"}, "gemini:gemini-3.8-flash"),
    ({"ANTHROPIC_API_KEY": "x"}, "anthropic:claude-haiku-5-5"),
    ({"LLM_PROVIDER": "gemini"}, "mock"),                       # asked for, but no key
    ({"GEMINI_API_KEY": "x", "LLM_MODEL": "gemini-3.6-flash"}, "gemini:gemini-3.6-flash"),
    ({"GROQ_API_KEY": "x"}, "groq:openai/gpt-oss-120b"),
    ({"GROQ_API_KEY": "x", "GEMINI_API_KEY": "x", "LLM_PROVIDER": "groq"},
     "groq:openai/gpt-oss-120b"),                               # explicit choice wins
])
def test_provider_is_chosen_from_environment(monkeypatch, env, expected):
    from skeptic import llm
    for var in ("LLM_PROVIDER", "LLM_MODEL", "GEMINI_API_KEY", "ANTHROPIC_API_KEY",
                "GROQ_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    assert llm.get_llm().name == expected


def test_repeated_provider_failures_stop_quickly():
    """Retries multiply: after two provider errors, give up instead of trying again."""
    llm = ScriptedLLM([TimeoutError("slow"), TimeoutError("slow"), "never reached"])
    with pytest.raises(AgentError):
        ParserAgent(llm, max_attempts=3).parse("anything")
    assert len(llm.prompts) == 2


# ------------------------------------------------------------ fallback

def test_fallback_switches_once_and_stays_switched():
    from skeptic.llm import FallbackLLM
    primary = ScriptedLLM([TimeoutError("unreachable")])
    llm = FallbackLLM(primary, MockLLM())
    spec, _ = ParserAgent(llm).parse("Buy TCS when the 20-day average crosses above the 100-day")
    assert spec.symbol == "TCS.NS" and llm.degraded
    ParserAgent(llm).parse("RSI on TCS: buy below 30, sell above 70")
    assert len(primary.prompts) == 1                 # didn't wait on the dead provider again
    llm.reset()
    assert not llm.degraded


def test_fallback_run_is_labelled(fake_market, tmp_path):
    from skeptic.llm import FallbackLLM
    llm = FallbackLLM(ScriptedLLM([TimeoutError("unreachable")]), MockLLM())
    orch = Orchestrator(llm, TraceStore(), cache_dir=tmp_path,
                        universe=["TCS.NS", "INFY.NS", "ITC.NS", "SBIN.NS", "LT.NS"])
    r = orch.run("Buy Reliance when the 50-day average crosses above the 200-day")
    assert r.status == State.DONE
    assert any("fallback" in w for w in r.warnings)


def test_skeptic_rounds_are_timed_including_planning():
    import time as _t

    class SlowMock(MockLLM):
        def complete(self, *a, **k):
            _t.sleep(0.05)
            return super().complete(*a, **k)

    close = fake_prices("A", None, None)["Close"].tz_localize(None)
    report = SkepticAgent(SlowMock(), max_attacks=3).investigate(make_ctx(close))
    assert report.rounds[0]["duration_ms"] >= 50
