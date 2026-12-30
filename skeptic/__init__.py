"""Skeptic: test a trading idea, then let an adversarial agent try to prove it wrong.

Modules, in pipeline order:
    config        settings: paths, benchmark, stock universe, name -> ticker map
    data          download, validate and cache daily prices (Yahoo Finance)
    schemas       structured outputs every LLM answer must match
    llm           one interface for every LLM provider, plus a mock and a fallback
    agents        parser, skeptic and verdict agents (validate, retry, fall back)
    backtest      strategies and the backtest engine (plain pandas, no AI)
    attacks       the skeptic's six deterministic attacks
    tracing       SQLite log of every run and step
    orchestrator  the state machine that runs a request end to end
    glossary      plain-language explanations shown in the app
"""
