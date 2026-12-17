"""Constrain public prose to evidence-derived sentences. Never render model free text."""

import json
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from stocksage.data import digest
from stocksage.edgar import ACCESSION

from .schemas import Citation, Claim, Report

ADVICE = re.compile(
    r"\b(?:buy|sell|hold|guaranteed|price\s+target)\b|confidence\s*:?\s*\d+(?:\.\d+)?\s*%|\d+(?:\.\d+)?\s*%\s*confidence",
    re.IGNORECASE,
)


def read(root: Path, name: str) -> dict:
    return json.loads((root / name).read_text(encoding="utf-8"))


def evidence(root: Path, query: str, cost: float) -> Report:
    meta = read(root, "run.json")
    for name, sha in meta["artifacts_sha256"].items():
        if digest((root / name).read_bytes()) != sha:
            raise ValueError("HASH_MISMATCH")
    models = read(root, "metrics.json")["models"]
    best = min(models, key=lambda m: models[m]["overall"]["mae"])
    zero = models["zero"]["overall"]["mae"]
    tied = any(name != "zero" and value["overall"]["mae"] == zero for name, value in models.items())
    outcome = (
        f"Zero lost to {best}"
        if models[best]["overall"]["mae"] < zero
        else ("Zero tied for best" if tied else "Zero won")
    )
    finding = (
        outcome + " on average absolute error. Trading costs affect simulated returns separately."
    )
    claims = []
    key = str(int(cost)) if int(cost) == cost else str(cost)
    selector = f'["{key}"]' if "." in key else f".{key}"
    for model, results in models.items():
        for label, path, value in [
            ("mean absolute error", "overall.mae", results["overall"]["mae"]),
            (
                f"net compounded return at {key} bps per side",
                f"long_cash{selector}.net_compound_return",
                results["long_cash"][key]["net_compound_return"],
            ),
        ]:
            claims.append(
                Claim(
                    claim_text=f"{model} {label}",
                    source_artifact="metrics.json",
                    json_path=f"models.{model}.{path}",
                    claimed_value=value,
                )
            )
    asof = read(root, "forecast.json")["asof_session_close"]
    citations: list[Citation] = []
    abstentions = []
    if (root / "edgar_snapshot.json").exists():
        snap = read(root, "edgar_snapshot.json")
        if [snap["ticker"]] != meta["symbols"]:
            raise ValueError("FILING_MISMATCH")
        cutoff = datetime.fromisoformat(snap["asof_utc"])
        if cutoff.tzinfo is None or cutoff.astimezone(UTC).date().isoformat() > asof:
            raise ValueError("FUTURE_CUTOFF")
        if snap["status"] == "ok":
            for filing in snap["filings"]:
                accepted = datetime.fromisoformat(filing["accepted_datetime_utc"])
                if accepted.tzinfo is None or accepted > cutoff:
                    raise ValueError("FUTURE_FILING")
                accession = filing["accession_number"]
                if not re.fullmatch(ACCESSION, accession):
                    raise ValueError("FILING_MISMATCH")
                content = (root / "filings" / f"{accession}.txt").read_bytes()
                if digest(content) != filing["content_sha256"]:
                    raise ValueError("HASH_MISMATCH")
                text = content.decode()
                for span in filing["snippets"]:
                    start, end = span["char_start"], span["char_end"]
                    if not 0 <= start < end <= len(text) or text[start:end] != span["text"]:
                        raise ValueError("FILING_MISMATCH")
                for span in filing["snippets"][:1]:
                    citations.append(
                        Citation(
                            accession_number=filing["accession_number"],
                            section=span["section"],
                            excerpt_sha256=digest(span["text"].encode()),
                            summary="Source excerpt available in the filing snapshot.",
                        )
                    )
        if not citations:
            abstentions.append("No verifiable filing excerpts available.")
    else:
        abstentions.append("Filing review was not performed.")
    kind = meta["data"]["kind"]
    contextual = []
    if (root / "context.json").exists():
        snapshot = read(root, "context.json")
        if snapshot["symbol"] not in meta["symbols"] or snapshot["asof_utc"][:10] > asof:
            raise ValueError("INVALID_CONTEXT")
        contextual.append(
            "Additional context is descriptive only and was excluded from model training and evaluation. See context.json for source dates and limitations."
        )
        for key in ("news", "fundamentals", "macro"):
            if snapshot[key]["status"] != "ok":
                abstentions.append(f"No verified {key} observations.")
    if meta["config"].get("cross_sectional"):
        contextual.append(
            "Cross-sectional comparisons assume simultaneous session closes. Matching session dates alone cannot prove this."
        )
    return Report(
        query=query,
        tickers=meta["symbols"],
        asof_date=asof,
        executive_finding=finding,
        numeric_claims=claims,
        filing_citations=citations,
        limitations=[
            *contextual,
            (
                "Synthetic integrity test only."
                if kind == "synthetic"
                else "Historical smoke test only. No live forecast."
            ),
            (
                "The source is declared point-in-time. Its historical completeness is unverified."
                if meta["data"]["point_in_time"]
                else "The source is not a point-in-time archive. Revisions and missing market sessions are possible."
            ),
            "Revised source data may introduce look-ahead contamination. Past results cannot establish future performance.",
        ],
        abstentions=abstentions,
    )


def findings(report: Report) -> list[str]:
    """Limit model-selected emphasis to statements supported by the measurements."""
    net = report.numeric_claims[1::2]
    winners = [item.claim_text.split()[0] for item in net if float(item.claimed_value) > 0]
    costs = (
        "Positive simulated net returns came from " + ", ".join(winners) + "."
        if winners
        else "No model produced a positive simulated net return at the selected cost."
    )
    filings = (
        "The filing snapshot includes dated source excerpts."
        if report.filing_citations
        else "There is no verified filing evidence for this analysis."
    )
    base = report.executive_finding
    return [base, base + " " + costs, base + " " + filings]


def verify(report: Report, root: Path, query: str, cost: float) -> list[str]:
    expected = evidence(root, query, cost)
    metrics = read(root, "metrics.json")
    errors = []
    for field in Report.model_fields:
        if field == "executive_finding" and report.executive_finding in findings(expected):
            continue
        if field == "numeric_claims":
            continue
        if getattr(report, field) != getattr(expected, field):
            errors.append(f"Unexpected {field}")
    if len(report.numeric_claims) != len(expected.numeric_claims):
        errors.append("Incomplete or extra claims")
    for a, b in zip(report.numeric_claims, expected.numeric_claims):
        actual_value: Any = metrics
        # Only walk paths generated from trusted report fields. Quoted keys preserve fractional costs.
        for quoted, plain in re.findall(r'\["([^"]+)"\]|([^.\[\]]+)', b.json_path):
            actual_value = actual_value[quoted or plain]
        actual = float(actual_value)
        if (
            a.model_dump(exclude={"claimed_value"}) != b.model_dump(exclude={"claimed_value"})
            or isinstance(a.claimed_value, str)
            or abs(a.claimed_value - actual) > max(1e-6, 1e-4 * abs(actual))
        ):
            errors.append(f"Incorrect claim at {b.json_path}")
    if ADVICE.search(report.model_dump_json(exclude={"query", "tickers"})):
        errors.append("Forbidden advice")
    return errors


def render(report: Report) -> str:
    lines = [
        "# Research audit",
        ", ".join(report.tickers) + " through " + report.asof_date,
        report.executive_finding,
        "## Measurements",
    ]
    lines.extend(
        f"- {x.claim_text} = {x.claimed_value} (`{x.source_artifact}` → `{x.json_path}`)"
        for x in report.numeric_claims
    )
    lines.append("## Filing evidence")
    lines.extend(
        f"- {c.accession_number} {c.section} (`{c.excerpt_sha256}`)"
        for c in report.filing_citations
    )
    lines.extend(report.abstentions)
    lines.extend(["## Limits", *report.limitations])
    return "\n\n".join(lines) + "\n"
