# Skeptic

**An adversarial AI agent that tests a trading idea, then tries to prove it wrong.**

Describe a strategy in plain English. Skeptic turns it into a validated spec, backtests it on
about ten years of NSE data, and then a skeptic agent plans and runs attacks against the result,
round by round, until it has enough evidence. You get a robustness score, a technical verdict
and a full trace of every decision.

- **Live app:** _add your Streamlit URL here_
- **Demo video:** _add your video link here_

> Not investment advice. Skeptic tests ideas on past data; it does not predict or recommend trades.

## Why

Trading ideas spread as screenshots of great returns. Most were tested on one stock, one lucky
period and no fees, and would not survive basic scrutiny. Skeptic automates that scrutiny: it
treats a backtest as a claim ("this beats buy-and-hold") and actively tries to falsify it.

## Example

> *I want to ride trends on Reliance: get in when the short-term trend beats the long-term one,
> using roughly two months versus most of a year*

- The parser agent reads "roughly two months versus most of a year" as a **60/250-day
  moving-average crossover** and validates it against the engine's rules.
- The backtest gives Sharpe 0.55 against 0.73 for buy-and-hold, from only 10 trades.
- The skeptic sees few trades and underperformance, so it tries a time split, parameter nudges and
  doubled costs first. All break. It then runs the rest: the rule works on only 2 of 14 other
  stocks, and random timing does as well 83% of the time.
- **Robustness score 17/100: no edge.**

## Architecture

```mermaid
flowchart LR
    U([Trading idea<br/>in plain English]) --> P[Parser agent<br/>English to spec]
    P -->|validated spec| D[(Price data<br/>cached)]
    D --> B[Backtest engine<br/>pandas, no AI]
    B -->|baseline| S[Skeptic agent<br/>plans each round]
    S -->|chosen attacks| A[Attack toolkit<br/>6 attacks, parallel]
    A -->|results| S
    S -->|evidence| R[Robustness score<br/>computed in code]
    R --> V[Verdict agent<br/>technical write-up]
    V --> O([Score, verdict,<br/>charts, trace])

    classDef agent fill:#e8f0fd,stroke:#257de0,color:#0b3a75
    classDef code fill:#f3f3f3,stroke:#888,color:#222
    class P,S,V agent
    class D,B,A,R code
```

Blue boxes are LLM agents (they decide); grey boxes are deterministic code (it computes). Every
step is timed and saved to a SQLite trace.

**The core rule: agents decide, code computes.** The LLM agents choose what to do and explain it.
Every number (returns, Sharpe, drawdowns, attack results, the score) comes from plain Python.

The pipeline is a small state machine in `skeptic/orchestrator.py`:

```
PARSE → FETCH → BACKTEST → SKEPTIC → VERDICT → DONE
  ↓        ↓        ↓
CLARIFY  FAILED   FAILED
```

### The agents

| Agent | Input | Output (validated schema) | Guardrails |
| --- | --- | --- | --- |
| Parser | The user's request | `StrategySpec` or `Clarification` | Only known strategies and parameter ranges; asks rather than guessing a stock |
| Skeptic | Baseline result + attack results so far | `SkepticPlan`: which attacks next, or stop, and why | Only existing, not-yet-run attacks; budget of rounds and attacks; fixed-order fallback |
| Verdict | All numbers and attack results | `VerdictText` | Uses only given numbers; rejects buy/sell advice wording; template fallback |

### The attacks

The claim under attack is always: *the strategy beats buy-and-hold on a risk-adjusted basis*.

| Attack | What it does | What it catches |
| --- | --- | --- |
| Delay one day | Acts on each signal a day later | Lookahead bias (using future prices) |
| Double costs | Doubles the trading costs | Edges eaten by fees |
| Time split | Scores each half of history separately | Results from one lucky period |
| Parameter sensitivity | Nudges each parameter ±20% | Cherry-picked settings (overfitting) |
| Other stocks | Runs the rule on 15 large NSE stocks | Results specific to one company |
| Random entries | Compares with 500 randomly shifted timings | Signals no better than chance (p-value) |

## Reliability and error handling

| Failure | What happens |
| --- | --- |
| LLM returns invalid JSON or breaks a rule | The exact validation error goes back to the model, up to 3 attempts |
| LLM provider times out or is down | Fails fast (no retry pile-up), then the run continues on a rule-based fallback and is labelled as degraded |
| Skeptic planner keeps failing | Attacks run in a fixed order instead |
| An attack crashes | Recorded as "could not run"; the run continues |
| Vague request | The parser asks a clarifying question |
| Unknown ticker | Clean "no price data" error |
| Yahoo download fails | Older cached data is used, with a warning |
| Cloud server blocked by Yahoo | Offline mode serves the committed data snapshot |
| Verdict contains advice ("you should buy") | Rejected and replaced with a factual template |

Other safeguards: the backtest shifts every signal by one day (no lookahead from the engine), warns
when there are fewer than 30 trades or under two years of data, and the robustness score is never
produced by the LLM.

## Project structure

```
skeptic/                      repository root
├── app.py                    Streamlit web app (entry point for deployment)
├── requirements.txt          Python dependencies
├── pyproject.toml            Project metadata and pytest settings
├── README.md                 This file
├── .gitignore                Keeps keys, caches and run history out of git
├── .streamlit/
│   └── secrets.toml.example  Template for API keys (local or Streamlit Cloud)
├── data_cache/               Price snapshot (Parquet + JSON metadata), committed on purpose
├── skeptic/                  The Python package
│   ├── __init__.py           Package overview
│   ├── config.py             Paths, benchmark, stock universe, name → ticker map
│   ├── data.py               Download, validate and cache prices; offline and stale-cache modes
│   ├── backtest.py           Strategies, parameter rules, metrics and the backtest engine
│   ├── schemas.py            Pydantic schemas every LLM answer must match
│   ├── llm.py                LLM providers (Anthropic, Gemini, Groq), mock, and fallback breaker
│   ├── agents.py             Parser, skeptic and verdict agents; retry loop; scoring
│   ├── attacks.py            The six deterministic attacks
│   ├── tracing.py            SQLite store of runs and timed steps; live step listeners
│   ├── orchestrator.py       State machine running a request end to end; command line
│   └── glossary.py           Plain-language terms for the beginner's guide and tooltips
├── tests/
│   ├── test_data.py          Data layer: format, cache, retries, validation, offline mode
│   ├── test_data_live.py     Real Yahoo downloads (skipped unless RUN_LIVE=1)
│   ├── test_backtest.py      Engine: no lookahead, costs, strategies, metrics, validation
│   └── test_agents.py        Agents, attacks, fallback, provider choice, end-to-end runs
└── scripts/
    ├── check_llm.py          Diagnoses the LLM connection step by step
    └── metrics.py            Return, Sharpe and drawdown for one index or stock (CSV or cache)
```

`skeptic_runs.db` (the run history) is created automatically on first run and is not committed.

## Setup

Requires Python 3.10 or newer. Run every command from the repository folder.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Choosing the LLM

| Environment variable | Purpose |
| --- | --- |
| `LLM_PROVIDER` | `groq`, `gemini`, `anthropic` or `mock`. If unset, the first provider with a key is used, else the mock |
| `GROQ_API_KEY` / `GEMINI_API_KEY` / `ANTHROPIC_API_KEY` | API key for that provider |
| `LLM_MODEL` | Override the default model (Groq: `openai/gpt-oss-120b`) |
| `LLM_FALLBACK` | `0` makes a run fail instead of falling back to the mock |
| `SKEPTIC_OFFLINE` | `1` never downloads prices; uses `data_cache/` only |

The mock needs no key and follows simple rules: good for development and tests, not for real
analysis. Check a provider with `python scripts/check_llm.py`.

## Usage

```bash
# Build or refresh the price snapshot
python -m skeptic.data ^NSEI RELIANCE.NS TCS.NS HDFCBANK.NS INFY.NS ICICIBANK.NS HINDUNILVR.NS ITC.NS SBIN.NS BHARTIARTL.NS KOTAKBANK.NS LT.NS AXISBANK.NS ASIANPAINT.NS MARUTI.NS SUNPHARMA.NS --start 2015-01-01

# Web app
streamlit run app.py

# Full pipeline from the command line (-v shows every LLM call and retry)
python -m skeptic.orchestrator "Buy Reliance when the 50-day average crosses above the 200-day"

# Backtest only, no agents
python -m skeptic.backtest ^NSEI ma_crossover fast=50 slow=200

# Index metrics
python scripts/metrics.py --symbol ^NSEI --start 2015-01-01
```

## Tests

```bash
python -m pytest              # fast, offline: simulated prices and a mock LLM
RUN_LIVE=1 python -m pytest   # also runs real Yahoo downloads
```

The suite includes a strategy that secretly reads tomorrow's price, to prove the delay attack
catches lookahead, plus scripted LLMs that return garbage, time out, or give advice, to prove each
fallback works.

## Deployment (Streamlit Community Cloud)

1. Build the price snapshot (above) and commit `data_cache/`.
2. Push the repository to GitHub.
3. On share.streamlit.io, create an app from the repo with main file `app.py`.
4. In the app's Secrets, add:
   ```toml
   GROQ_API_KEY = "gsk_..."
   LLM_PROVIDER = "groq"
   SKEPTIC_OFFLINE = "1"
   ```

## Limitations

- Long-only, daily bars, trades at the close, fixed costs, no taxes or slippage model.
- Three strategy families: moving-average crossover, RSI mean reversion, buy-and-hold.
- Prices from Yahoo Finance (unofficial). Using today's large NSE stocks for the "other stocks"
  attack introduces some survivorship bias.
- The free Groq tier limits how many runs fit in a day.

## Roadmap

- More strategy families, with the parser mapping new ideas onto them.
- Cross-market attack: the same rule on other exchanges (the market config is already separate).
- Pluggable data providers with a fallback chain.
- Walk-forward testing and a multiple-testing correction across attacks.
