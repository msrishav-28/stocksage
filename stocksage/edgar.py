"""Point-in-time filing retrieval. All document contents are untrusted."""

import json
import os
import re
import threading
import time
from datetime import UTC, date, datetime
from datetime import time as daytime
from pathlib import Path

from bs4 import BeautifulSoup

from .data import digest, staging, write_json
from .ingest import SourceError, check_symbol, get_bytes

_lock = threading.Lock()
_next_request = 0.0
SEC = "https://www.sec.gov"
SUBMISSIONS = "https://data.sec.gov/submissions/"
FORMATS = ("10-K", "10-Q")
ACCESSION = r"\d{10}-\d{2}-\d{6}"


def _get(url: str, agent: str) -> bytes:
    global _next_request
    with _lock:
        wait = _next_request - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _next_request = time.monotonic() + 0.25
        return get_bytes(url, {"User-Agent": agent}, sec=True)


def _cutoff(raw: str) -> datetime:
    if len(raw) == 10:
        return datetime.combine(date.fromisoformat(raw), daytime.max, tzinfo=UTC)
    result = datetime.fromisoformat(raw)
    if result.tzinfo is None:
        raise ValueError("UTC offset required")
    return result.astimezone(UTC)


def _eligible(data: dict, forms, cutoff: datetime):
    for form, accepted, accession, doc in zip(
        *(data[k] for k in ("form", "acceptanceDateTime", "accessionNumber", "primaryDocument")),
        strict=True,
    ):
        if form not in forms:
            continue
        if len(accepted) <= 10:
            raise ValueError("Missing acceptance time")
        stamp = _cutoff(accepted)
        if stamp > cutoff:
            continue
        if not re.fullmatch(ACCESSION, accession) or not re.fullmatch(
            r"[A-Za-z0-9_-][A-Za-z0-9_.-]{0,199}", doc
        ):
            raise ValueError("Invalid filing")
        yield stamp, accession, form, doc


def _lookup(cik: str, agent: str, forms, cutoff: datetime, limit: int) -> list:
    filings = json.loads(_get(f"{SUBMISSIONS}CIK{cik}.json", agent))["filings"]
    rows = list(_eligible(filings["recent"], forms, cutoff))
    archives = sorted(filings.get("files", []), key=lambda f: f["filingTo"], reverse=True)
    calls = 0
    for archive in archives:
        if archive["filingFrom"] > cutoff.date().isoformat():
            continue
        if (
            len(rows) >= limit
            and archive["filingTo"] < sorted(rows, reverse=True)[limit - 1][0].date().isoformat()
        ):
            break
        name = archive["name"]
        if calls >= 8 or not re.fullmatch(rf"CIK{cik}-submissions-\d+\.json", name):
            raise SourceError("NETWORK_ERROR")
        calls += 1
        rows.extend(_eligible(json.loads(_get(SUBMISSIONS + name, agent)), forms, cutoff))
    return sorted(rows, reverse=True)[:limit]


def _extract(raw: bytes) -> tuple[str, list]:
    soup = BeautifulSoup(raw, "html.parser")
    for tag in soup.find_all(["script", "style", "ix:header", "ix:hidden"]):
        tag.decompose()
    text = " ".join(soup.stripped_strings)
    if not text:
        raise ValueError("Empty filing")
    snippets = []
    for label, pattern in (
        ("Risk Factors", r"\brisk\s+factors\b"),
        ("MD&A", r"\bmanagement.s\s+discussion\s+and\s+analysis\b"),
    ):
        # Prefer the substantive heading over a table-of-contents entry.
        hits = [m.start() for m in re.finditer(pattern, text, re.IGNORECASE)]
        if hits:
            start = max(hits, key=lambda i: len(text[i : i + 1200].split()))
            end = min(start + 1200, len(text))
            snippets.append(
                {"section": label, "char_start": start, "char_end": end, "text": text[start:end]}
            )
    if not snippets:
        snippets.append(
            {
                "section": "Opening",
                "char_start": 0,
                "char_end": min(1200, len(text)),
                "text": text[:1200],
            }
        )
    return text, snippets


def untrusted_data(snippet: dict) -> str:
    safe = json.dumps(snippet, ensure_ascii=True).replace("<", "\\u003c").replace(">", "\\u003e")
    return "<untrusted_filing>" + safe + "</untrusted_filing>"


def _foreign(ticker: str) -> bool:
    return bool(re.search(r"\.(NS|BO|L|TO|AX|HK|DE|PA|T|SS|SZ|KS|TW|SW|SA|V)$", ticker))


def _user_agent() -> str:
    agent = os.getenv("SEC_EDGAR_USER_AGENT", "")
    if not re.fullmatch(r"[!-~]+/[!-~]+ \([^()\s@]+@[^()\s@]+\.[^()\s@]+\)", agent):
        raise SourceError("MISSING_USER_AGENT")
    return agent


def _cik(ticker: str, agent: str) -> str | None:
    companies = json.loads(_get(SEC + "/files/company_tickers.json", agent))
    matches = {
        int(v["cik_str"]) for v in companies.values() if v["ticker"] == ticker.replace(".", "-")
    }
    if not matches:
        return None
    if len(matches) != 1:
        raise ValueError("Ambiguous ticker")
    return f"{matches.pop():010d}"


def _collect(ticker: str, agent: str, forms, cutoff, limit, stage: Path) -> tuple[str | None, list]:
    cik = _cik(ticker, agent)
    if not cik:
        return None, []
    result = []
    for stamp, accession, form, doc in _lookup(cik, agent, forms, cutoff, limit):
        url = f"{SEC}/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{doc}"
        text, snippets = _extract(_get(url, agent))
        content = text.encode()
        (stage / f"{accession}.txt").write_bytes(content)
        result.append(
            {
                "accession_number": accession,
                "form_type": form,
                "accepted_datetime_utc": stamp.isoformat(),
                "source_url": url,
                "content_sha256": digest(content),
                "snippets": snippets,
            }
        )
    return cik, result


def fetch_edgar_filings(
    ticker: str, asof_date: str, out: Path, forms=FORMATS, limit: int = 3
) -> dict:
    check_symbol(ticker)
    if (
        type(limit) is not int
        or not 1 <= limit <= 10
        or not forms
        or len(forms) > 2
        or not set(forms) <= set(FORMATS)
    ):
        raise ValueError("Invalid forms or filing limit")
    cutoff = _cutoff(asof_date)
    if cutoff.date() > datetime.now(UTC).date():
        raise ValueError("Future cutoff")
    with staging(out) as stage:
        cik = None
        filings: list = []
        if _foreign(ticker):
            status = "abstained_non_us"
        else:
            agent = _user_agent()
            try:
                cik, filings = _collect(ticker, agent, forms, cutoff, limit, stage)
            except SourceError:
                raise
            except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
                raise SourceError("NETWORK_ERROR") from None
            status = "ok" if filings else "abstained_no_filings"
        report = {
            "ticker": ticker,
            "cik": cik,
            "asof_utc": cutoff.isoformat(),
            "retrieved_at": datetime.now(UTC).isoformat(),
            "status": status,
            "filings": filings,
        }
        write_json(stage / "edgar_snapshot.json", report)
    return report
