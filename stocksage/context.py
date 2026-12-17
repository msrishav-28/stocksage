"""Read-only research context. Never mix retrospective data into model inputs."""

import json
import math
import re
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

from . import edgar
from .data import digest, write_json
from .ingest import SourceError, check_symbol, get_bytes

FED = "https://markets.newyorkfed.org/api/rates/unsecured/effr/search.json"
SEC_FACTS = "https://data.sec.gov/api/xbrl/companyfacts/"
POSITIVE = {
    "gain",
    "gains",
    "growth",
    "rises",
    "rally",
    "rallies",
    "surges",
    "beats",
    "upgrades",
    "profit",
    "record",
}
NEGATIVE = {
    "drops",
    "decline",
    "declines",
    "falls",
    "misses",
    "loss",
    "losses",
    "lawsuit",
    "downgrades",
    "plunges",
    "cuts",
    "slump",
}


def tone(title: str) -> str:
    words = set(re.findall("[a-z]+", title.lower()))
    if words & {"never", "not", "no", "without"}:
        return "neutral"
    score = len(words & POSITIVE) - len(words & NEGATIVE)
    return "positive" if score > 0 else "negative" if score < 0 else "neutral"


def _news(symbol: str, cutoff: datetime) -> list[dict]:
    import yfinance as yf

    try:
        articles = yf.Ticker(symbol).get_news(count=20)
    except Exception:  # noqa: BLE001 - avoid revealing provider internals
        raise SourceError("NETWORK_ERROR") from None
    seen = set()
    items = []
    for row in articles[:20]:
        try:
            content = row["content"]
            published = datetime.fromisoformat(content["pubDate"])
            if not published.tzinfo or not cutoff - timedelta(days=14) <= published <= cutoff:
                continue
            title = " ".join(content["title"].split())
            link = (content.get("canonicalUrl") or content["clickThroughUrl"])["url"]
            parts = urlsplit(link)
            if (
                parts.scheme != "https"
                or not parts.hostname
                or parts.username is not None
                or len(link) > 2048
                or "\\" in link
                or re.search(r"[\s\x00-\x1f]", link)
                or not 1 <= len(title) <= 300
                or title.casefold() in seen
            ):
                continue
            source = content["provider"]["displayName"].strip()
            if not 1 <= len(source) <= 100:
                continue
            seen.add(title.casefold())
            items.append(
                {
                    "title": title,
                    "source": source,
                    "url": link,
                    "published_at": published.astimezone(UTC).isoformat(),
                    "sentiment": tone(title),
                }
            )
        except (KeyError, TypeError, AttributeError, ValueError):
            continue
    return sorted(items, key=lambda item: item["published_at"], reverse=True)[:6]


def _rate(cutoff: datetime) -> list[dict]:
    before = cutoff.date()
    after = before - timedelta(days=21)
    url = f"{FED}?startDate={after}&endDate={before}"
    rates = json.loads(get_bytes(url, {}))["refRates"]
    selected = {}
    for row in rates[:25]:
        day = date.fromisoformat(row["effectiveDate"])
        if row["type"] == "EFFR" and after <= day < before and math.isfinite(row["percentRate"]):
            selected[day] = row["percentRate"]
    # The next rate's effective date gives a conservative business-day publication buffer.
    if len(selected) < 2:
        return []
    day = sorted(selected)[-2]
    return [
        {
            "label": "Effective federal funds rate",
            "value": selected[day],
            "unit": "%",
            "date": day.isoformat(),
            "url": url,
        }
    ]


def _fundamentals(symbol: str, cutoff: datetime) -> list[dict]:
    agent = edgar._user_agent()
    cik = edgar._cik(symbol, agent)
    if not cik:
        return []
    accepted = edgar._lookup(cik, agent, edgar.FORMATS, cutoff, 4)
    if not accepted:
        return []
    url = f"{SEC_FACTS}CIK{cik}.json"
    company = json.loads(edgar._get(url, agent))
    if int(company["cik"]) != int(cik):
        raise ValueError("CIK mismatch")
    facts = company["facts"]["us-gaap"]
    fields = {
        "Assets": "Assets",
        "Liabilities": "Liabilities",
        "StockholdersEquity": "Shareholders’ equity",
        "CashAndCashEquivalentsAtCarryingValue": "Cash and equivalents",
    }
    result = []
    stamp, accession, form, doc = max(accepted)
    if stamp > cutoff:
        return []
    source = f"{edgar.SEC}/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{doc}"
    for tag, label in fields.items():
        observations = facts.get(tag, {}).get("units", {}).get("USD", [])
        rows = [
            r
            for r in observations[-2000:]
            if r["accn"] == accession
            and r["form"] == form
            and date.fromisoformat(r["end"]) <= stamp.date()
            and type(r["val"]) in (int, float)
            and math.isfinite(r["val"])
        ]
        if rows:
            end = max(r["end"] for r in rows)
            values = {r["val"] for r in rows if r["end"] == end}
            if len(values) != 1:
                continue
            result.append(
                {
                    "label": label,
                    "value": values.pop(),
                    "unit": "USD",
                    "date": end,
                    "url": source,
                    "accession_number": accession,
                    "accepted_at": stamp.isoformat(),
                    "tag": tag,
                }
            )
    return result


def collect(symbol: str, asof: str, out: Path, synthetic: bool = False) -> dict:
    check_symbol(symbol)
    now = datetime.now(UTC)
    cutoff = min(now, edgar._cutoff(asof))
    result: dict = {"symbol": symbol, "asof_utc": cutoff.isoformat()}
    specialists = []
    for name, source, url, fetch, description in [
        (
            "news",
            "Yahoo Finance",
            f"https://finance.yahoo.com/quote/{symbol}/news/",
            lambda: _news(symbol, cutoff),
            "Recent headlines only. Tone uses English keywords and can miss nuance. Relevance is assigned by the provider.",
        ),
        (
            "fundamentals",
            "SEC EDGAR",
            "https://www.sec.gov/edgar/search/",
            lambda: _fundamentals(symbol, cutoff),
            "US GAAP balance sheet items from the latest accepted annual or quarterly filing. Coverage may be partial.",
        ),
        (
            "macro",
            "Federal Reserve Bank of New York",
            "https://www.newyorkfed.org/markets/reference-rates/effr",
            lambda: _rate(cutoff),
            "US overnight rate, lagged for publication. Revised history, not a vintage archive.",
        ),
    ]:
        started = perf_counter()
        section: dict = {
            "source": source,
            "url": url,
            "status": "unsupported",
            "items": [],
            "summary": description,
        }
        if synthetic or (name == "fundamentals" and edgar._foreign(symbol)):
            section["summary"] = "Unavailable for this instrument."
        else:
            try:
                items = fetch()
                section["items"] = items
                section["status"] = "ok" if items else "no_data"
                if not items:
                    section["summary"] = "No eligible observations returned. " + description
            except (ValueError, TypeError, AttributeError, KeyError, OverflowError) as exc:
                section.update(
                    status="unavailable",
                    error_code=getattr(exc, "code", "INVALID_RESPONSE"),
                    summary="Source unavailable. No observations inferred.",
                )
        result[name] = section
        specialists.append(
            {
                "name": name,
                "status": section["status"],
                "elapsed_ms": (perf_counter() - started) * 1000,
                "observations": len(section["items"]),
                "error_code": section.get("error_code"),
            }
        )
    result["retrieved_at"] = datetime.now(UTC).isoformat()
    path = out / "context.json"
    write_json(path, result)
    return {
        "sha256": digest(path.read_bytes()),
        "specialists": specialists,
        "sources": {k: result[k]["status"] for k in ("news", "fundamentals", "macro")},
    }
