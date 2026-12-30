"""Structured outputs the agents must produce. Anything that doesn't fit is rejected
and sent back to the LLM with the error, so it can fix its answer."""
from __future__ import annotations

import re
from typing import Annotated, Any, Literal, Union

import pandas as pd
from pydantic import BaseModel, Field, TypeAdapter, field_validator, model_validator

from skeptic import backtest
from skeptic.config import DEFAULT_COST_BPS, DEFAULT_START

TICKER_RE = re.compile(r"^\^?[A-Z0-9&\-]{1,20}(\.[A-Z]{1,3})?$")


class StrategySpec(BaseModel):
    """A fully specified, testable trading idea."""
    kind: Literal["spec"] = "spec"
    symbol: str
    strategy: str
    params: dict[str, Any] = Field(default_factory=dict)
    start: str = DEFAULT_START
    end: str | None = None
    cost_bps: float = Field(DEFAULT_COST_BPS, ge=0, le=200)

    @field_validator("symbol")
    @classmethod
    def _symbol(cls, v: str) -> str:
        v = v.strip().upper()
        if not v.startswith("^") and "." not in v:
            v += ".NS"                                   # plain NSE symbol
        if not TICKER_RE.match(v):
            raise ValueError(f"'{v}' doesn't look like a ticker (e.g. RELIANCE.NS, ^NSEI)")
        return v

    @field_validator("start", "end")
    @classmethod
    def _date(cls, v: str | None) -> str | None:
        if v is None:
            return v
        try:
            return pd.Timestamp(v).strftime("%Y-%m-%d")
        except Exception:
            raise ValueError(f"'{v}' is not a date (use YYYY-MM-DD)")

    @model_validator(mode="after")
    def _params(self) -> "StrategySpec":
        self.params = backtest.validate_params(self.strategy, self.params)  # raises ValueError
        return self


class Clarification(BaseModel):
    """The request is too vague to test; ask the user one question."""
    kind: Literal["clarify"] = "clarify"
    question: str = Field(min_length=5, max_length=300)


ParseResult = Annotated[Union[StrategySpec, Clarification], Field(discriminator="kind")]
parse_result_adapter = TypeAdapter(ParseResult)


class SkepticPlan(BaseModel):
    """The skeptic's next move: run some attacks, or stop."""
    action: Literal["run", "stop"]
    attacks: list[str] = Field(default_factory=list, max_length=4)
    reason: str = Field(min_length=3, max_length=400)


class VerdictText(BaseModel):
    """Plain-language write-up. Numbers and the score come from code, not from here."""
    summary: str = Field(min_length=20, max_length=900)
    key_findings: list[str] = Field(default_factory=list, max_length=6)
