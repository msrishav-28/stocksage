from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


Symbol = Annotated[str, Field(pattern=r"^[A-Z0-9][A-Z0-9.^-]{0,14}$")]


class Plan(Schema):
    symbols: list[Symbol] = Field(min_length=1, max_length=20)
    start: str
    end: str
    cost_bps: float = Field(ge=0, le=100)


class Confirm(Schema):
    proceed: bool


class Claim(Schema):
    claim_text: str
    source_artifact: Literal[
        "metrics.json", "diagnostics.json", "forecast.json", "edgar_snapshot.json"
    ]
    json_path: str
    claimed_value: float | int | str


class Citation(Schema):
    accession_number: str
    section: str
    excerpt_sha256: str
    summary: str


class Report(Schema):
    query: str
    tickers: list[str]
    asof_date: str
    executive_finding: str
    numeric_claims: list[Claim]
    filing_citations: list[Citation]
    limitations: list[str]
    abstentions: list[str]
