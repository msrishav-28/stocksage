import os
import re
from datetime import UTC, date, datetime
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


def capabilities():
    providers = ["synthetic", "yfinance"]
    if os.getenv("APCA_API_KEY_ID") and os.getenv("APCA_API_SECRET_KEY"):
        providers.append("alpaca")
    for provider in ("tiingo", "polygon"):
        if os.environ.get(provider.upper() + "_API_KEY"):
            providers.append(provider)
    return {
        "providers": providers,
        "context": True,
        "llm": bool(os.environ.get("LLM_API_KEY") and os.environ.get("LLM_MODEL")),
        "filings": bool(os.environ.get("SEC_EDGAR_USER_AGENT")),
    }


class Login(BaseModel):
    model_config = ConfigDict(extra="forbid")
    username: str = Field(pattern=r"^[a-zA-Z0-9_.-]{1,48}$")
    password: str = Field(min_length=1, max_length=256)


class Analysis(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    query: str = Field(min_length=1, max_length=500)
    symbols: list[str] = Field(default_factory=list, max_length=5)
    start: str | None = None
    end: str | None = None
    provider: str = "synthetic"
    cost_bps: float = Field(default=10, ge=0, le=100, allow_inf_nan=False)
    align_calendar: bool = False
    use_llm: bool = False
    filings: bool = False
    context: bool = False

    @model_validator(mode="after")
    def validate_request(self) -> Self:
        caps = capabilities()
        if (
            self.provider not in caps["providers"]
            or (self.use_llm and not caps["llm"])
            or (self.filings and not caps["filings"])
        ):
            raise ValueError("Unavailable service")
        if self.provider == "synthetic":
            if (
                self.symbols
                or self.start is not None
                or self.end is not None
                or self.filings
                or self.use_llm
                or self.context
            ):
                raise ValueError("Fixed offline example")
            return self
        if (
            not self.symbols
            or len(set(self.symbols)) != len(self.symbols)
            or ((self.filings or self.context) and len(self.symbols) != 1)
        ):
            raise ValueError("Invalid ticker count")
        for symbol in self.symbols:
            if not re.fullmatch(r"[A-Z0-9][A-Z0-9.^-]{0,14}", symbol):
                raise ValueError("Invalid symbol")
        start, end = date.fromisoformat(self.start or ""), date.fromisoformat(self.end or "")
        if (
            start.isoformat() != self.start
            or end.isoformat() != self.end
            or not date(1900, 1, 1) <= start < end <= datetime.now(UTC).date()
            or (end - start).days > 7305
        ):
            raise ValueError("Invalid date range")
        return self
