"""One small interface for every LLM provider, plus a mock that needs no API key.

Pick the provider with environment variables:
    LLM_PROVIDER=mock        (default when no key is set)
    LLM_PROVIDER=anthropic   needs ANTHROPIC_API_KEY; model via LLM_MODEL
    LLM_PROVIDER=gemini      needs GEMINI_API_KEY;    model via LLM_MODEL
    LLM_PROVIDER=groq        needs GROQ_API_KEY;      model via LLM_MODEL
If LLM_PROVIDER isn't set, whichever key is set decides (mock if none).
If the real model can't be reached, the run continues with the mock and says so
(set LLM_FALLBACK=0 to fail instead).

Every agent call goes through `complete(task, system, user, context)`:
    task     which job this is: "parse", "plan" or "verdict"
    system   the instructions
    user     the prompt text a real model reads
    context  the same information as plain data; only the mock uses it
It returns raw text. The agents extract JSON and validate it themselves.
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Protocol

from skeptic.config import NAME_TO_TICKER

log = logging.getLogger("llm")


class LLM(Protocol):
    name: str

    def complete(self, task: str, system: str, user: str, context: dict) -> str: ...


def extract_json(text: str) -> dict:
    """Pull the JSON object out of a model reply (handles ```json fences and chatter)."""
    text = re.sub(r"```(?:json)?", "", text)
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in the reply")
    return json.loads(text[start:end + 1])


# ---------------------------------------------------------------- real provider

class AnthropicLLM:
    def __init__(self, model: str | None = None, timeout: float = 30, max_retries: int = 2):
        import anthropic                                     # only needed for this provider
        # (retries kept small on purpose: the agents retry too, and retries multiply)
        self.model = model or os.getenv("LLM_MODEL", "claude-haiku-5-5")
        self.name = f"anthropic:{self.model}"
        # The SDK retries rate limits (429) and server errors with backoff by itself.
        self.client = anthropic.Anthropic(timeout=timeout, max_retries=max_retries)

    def complete(self, task: str, system: str, user: str, context: dict) -> str:
        msg = self.client.messages.create(
            model=self.model, max_tokens=1024, temperature=0,
            system=system, messages=[{"role": "user", "content": user}],
        )
        return "".join(b.text for b in msg.content if b.type == "text")


class OpenAICompatibleLLM:
    """Any provider with an OpenAI-style chat API (Gemini, Groq, ...).

    Each provider only differs in its URL, key variable and default model.
    """

    def __init__(self, provider: str, base_url: str, key_env: str, default_model: str,
                 timeout: float = 20, max_retries: int = 1):
        from openai import OpenAI                            # only needed for these providers
        self.model = os.getenv("LLM_MODEL", default_model)
        self.reasoning = os.getenv("LLM_REASONING", "low")  # keep thinking short and fast
        self.name = f"{provider}:{self.model}"
        # The SDK retries rate limits (429) and server errors with backoff by itself.
        # Kept small on purpose: the agents retry too, and retries multiply.
        self.client = OpenAI(api_key=os.environ[key_env], base_url=base_url,
                             timeout=timeout, max_retries=max_retries)

    def complete(self, task: str, system: str, user: str, context: dict) -> str:
        kwargs = {"reasoning_effort": self.reasoning} if self.reasoning not in ("", "none") else {}
        resp = self.client.chat.completions.create(
            model=self.model, temperature=0, max_tokens=2000, **kwargs,
            messages=[{"role": "system", "content": system},
                      {"role": "user", "content": user}],
        )
        return resp.choices[0].message.content or ""


def GeminiLLM() -> OpenAICompatibleLLM:
    """Google Gemini (key from Google AI Studio)."""
    return OpenAICompatibleLLM("gemini", "https://generativelanguage.googleapis.com/v1beta/openai/",
                               "GEMINI_API_KEY", "gemini-3.8-flash")


def GroqLLM() -> OpenAICompatibleLLM:
    """Groq (key from console.groq.com/keys). Free plan has small daily limits."""
    return OpenAICompatibleLLM("groq", "https://api.groq.com/openai/v1",
                               "GROQ_API_KEY", "openai/gpt-oss-120b")


# ---------------------------------------------------------------- mock provider

class MockLLM:
    """Stands in for a real model during development and tests.

    It follows simple rules instead of reasoning, but it returns the same JSON a real
    model must return, through the same validation, so the whole pipeline is exercised.
    """
    name = "mock"

    def complete(self, task: str, system: str, user: str, context: dict) -> str:
        handler = {"parse": self._parse, "plan": self._plan, "verdict": self._verdict}[task]
        return json.dumps(handler(context))

    # -- parse: English -> strategy spec
    def _parse(self, ctx: dict) -> dict:
        text = ctx["request"]
        t = text.lower()

        symbol = None
        for name in sorted(NAME_TO_TICKER, key=len, reverse=True):
            if re.search(rf"(?<![a-z]){re.escape(name)}(?![a-z])", t):
                symbol = NAME_TO_TICKER[name]
                break
        if symbol is None:
            m = re.search(r"\b([A-Z]{2,15}\.NS)\b", text)
            symbol = m.group(1) if m else None

        nums = [int(n) for n in re.findall(r"(\d+)\s*-?\s*(?:day|d\b|dma)", t)]
        if "rsi" in t:
            strategy, params = "rsi_reversion", {}
            if m := re.search(r"(?:below|under)\s*(\d+)", t):
                params["low"] = int(m.group(1))
            if m := re.search(r"(?:above|over)\s*(\d+)", t):
                params["high"] = int(m.group(1))
            if nums:
                params["period"] = nums[0]
        elif re.search(r"average|crossover|cross(?:es)?\s+(?:above|over)|\bs?ma\b|\bdma\b", t):
            strategy, params = "ma_crossover", {}
            if len(nums) >= 2:
                params["fast"], params["slow"] = sorted(nums)[:2]
        elif "buy and hold" in t or "hold" in t:
            strategy, params = "buy_and_hold", {}
        else:
            strategy, params = None, {}

        missing = [w for w, v in (("which stock or index", symbol),
                                  ("which rule to trade on", strategy)) if v is None]
        if missing:
            return {"kind": "clarify",
                    "question": f"I couldn't tell {' or '.join(missing)}. For example: "
                                "'Buy Reliance when the 50-day average crosses above the 200-day'."}

        spec = {"kind": "spec", "symbol": symbol, "strategy": strategy, "params": params}
        if m := re.search(r"(?:since|from)\s+((?:19|20)\d{2})", t):
            spec["start"] = f"{m.group(1)}-01-01"
        if m := re.search(r"(\d+(?:\.\d+)?)\s*bps", t):
            spec["cost_bps"] = float(m.group(1))
        return spec

    # -- plan: choose the next attacks
    def _plan(self, ctx: dict) -> dict:
        done, remaining = ctx["results"], ctx["remaining"]
        if done.get("delay_one_day", {}).get("passed") is False:
            return {"action": "stop", "attacks": [],
                    "reason": "Delaying the signal one day destroyed the result, which suggests "
                              "it uses information from the future. Further tests are pointless."}
        if not ctx["baseline"]["beats_benchmark"] and len(done) >= 3:
            return {"action": "stop", "attacks": [],
                    "reason": "It doesn't beat buy-and-hold even before attacks, and the first "
                              "checks confirm that. No need to go further."}
        for wave in (["delay_one_day", "double_costs", "time_split"],
                     ["parameter_sensitivity", "other_stocks"],
                     ["random_entries"]):
            todo = [a for a in wave if a in remaining]
            if todo:
                return {"action": "run", "attacks": todo,
                        "reason": "Start with the cheap checks that most often expose bad "
                                  "backtests." if wave[0] == "delay_one_day" else
                                  "Basic checks done; now test whether the result generalises."}
        return {"action": "stop", "attacks": [], "reason": "All attacks have been run."}

    # -- verdict: technical write-up from the numbers it is given
    def _verdict(self, ctx: dict) -> dict:
        res, b = ctx["results"], ctx["baseline"]
        decided = [n for n, r in res.items() if r["passed"] is not None]
        failed = [n for n in decided if res[n]["passed"] is False]
        verdict = (f"{ctx['strategy']} on {ctx['symbol']}: Sharpe {b['sharpe']:.2f} vs "
                   f"{b['benchmark_sharpe']:.2f} buy-and-hold (excess {b['excess_sharpe']:+.2f}), "
                   f"CAGR {b['cagr']:.1%} vs {b['benchmark_cagr']:.1%}, max drawdown "
                   f"{b['max_drawdown']:.1%} vs {b['benchmark_max_drawdown']:.1%}, over "
                   f"{b['trades']} trades at {b['exposure']:.0%} exposure. "
                   f"Robustness score {ctx['score']}/100 ({ctx['label']}): the result survived "
                   f"{len(decided) - len(failed)} of {len(decided)} attacks.")
        if failed:
            verdict += " Failed: " + ", ".join(n.replace("_", " ") for n in failed) + "."
        if b["trades"] < 30:
            verdict += (f" With only {b['trades']} trades, the sample is too small for the "
                        "Sharpe estimate to be statistically reliable.")
        findings = [f"{n.replace('_', ' ')}: {'FAIL' if res[n]['passed'] is False else 'PASS'}"
                    f": {res[n]['detail']}" for n in failed + [x for x in decided if x not in failed]]
        return {"summary": verdict[:900], "key_findings": findings[:6]}


class FallbackLLM:
    """Use the real model; if it can't be reached, switch to the backup for the rest of
    the run (a simple circuit breaker), instead of waiting on every call or failing.

    Validation problems (bad JSON, wrong fields) are NOT a reason to switch: those are
    handled by the agents' own retry loop. Only provider errors (timeouts, outages,
    rate limits that outlast the SDK's retries, bad keys) trip the breaker.
    """

    def __init__(self, primary: LLM, backup: LLM):
        self.primary, self.backup = primary, backup
        self.degraded = False
        self.last_error: str | None = None

    @property
    def name(self) -> str:
        return f"{self.backup.name} (fallback: {self.primary.name} unreachable)" \
            if self.degraded else self.primary.name

    def reset(self) -> None:
        """Give the real model another chance (called at the start of each run)."""
        self.degraded, self.last_error = False, None

    def complete(self, task: str, system: str, user: str, context: dict) -> str:
        if not self.degraded:
            try:
                return self.primary.complete(task, system, user, context)
            except Exception as e:                                  # noqa: BLE001
                self.degraded = True
                self.last_error = f"{type(e).__name__}: {e}"
                log.warning("%s unreachable (%s); switching to %s for this run",
                            self.primary.name, self.last_error, self.backup.name)
        return self.backup.complete(task, system, user, context)


PROVIDERS = {"anthropic": ("ANTHROPIC_API_KEY", AnthropicLLM),
             "gemini": ("GEMINI_API_KEY", GeminiLLM),
             "groq": ("GROQ_API_KEY", GroqLLM)}


def get_llm() -> LLM:
    """LLM_PROVIDER picks one explicitly; otherwise the first provider with a key set wins."""
    provider = os.getenv("LLM_PROVIDER")
    if provider is None:
        provider = next((p for p, (key, _) in PROVIDERS.items() if os.getenv(key)), "mock")
    if provider == "mock":
        return MockLLM()
    if provider not in PROVIDERS:
        log.warning("unknown LLM_PROVIDER '%s'; using mock", provider)
        return MockLLM()
    key, cls = PROVIDERS[provider]
    if not os.getenv(key):
        log.warning("LLM_PROVIDER=%s but %s is not set; using mock", provider, key)
        return MockLLM()
    if os.getenv("LLM_FALLBACK", "1") == "0":                     # strict: no fallback
        return cls()
    return FallbackLLM(cls(), MockLLM())
