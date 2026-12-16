"""Explicit market sources. Both session bounds are inclusive."""

import json
import os
import re
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import httpx
import pandas as pd

from .data import COLUMNS, MAX_BYTES, MAX_ROWS, load_dataset, save_dataset, validate


class SourceError(ValueError):
    def __init__(self, code: str):
        self.code = code
        super().__init__(code)


def check_symbol(symbol: str) -> None:
    if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z0-9^][A-Z0-9.^-]{0,14}", symbol):
        raise SourceError("INVALID_TICKER")


def get_bytes(url: str, headers: dict, *, sec=False, params=None) -> bytes:
    try:
        with httpx.stream("GET", url, headers=headers, params=params, timeout=15) as response:
            if response.status_code == 429:
                raise SourceError("EDGAR_RATE_LIMITED" if sec else "PROVIDER_RATE_LIMITED")
            if response.status_code == 404 and not sec:
                raise SourceError("PROVIDER_NOT_FOUND")
            response.raise_for_status()
            data = bytearray()
            for chunk in response.iter_bytes(65536):
                if len(data) + len(chunk) > MAX_BYTES:
                    raise SourceError("NETWORK_ERROR")
                data.extend(chunk)
            return bytes(data)
    except (httpx.HTTPError, UnicodeError):
        raise SourceError("NETWORK_ERROR") from None


def _download(provider: str, symbol: str, start: str, end: str) -> pd.DataFrame:
    if provider == "yfinance":
        import yfinance as yf
        from yfinance.exceptions import YFPricesMissingError, YFRateLimitError, YFTzMissingError

        try:
            bars = yf.Ticker(symbol).history(
                start=start,
                end=str(date.fromisoformat(end) + timedelta(days=1)),
                auto_adjust=False,
                actions=False,
                keepna=True,
                raise_errors=True,
                timeout=15,
            )
        except YFRateLimitError:
            raise SourceError("PROVIDER_RATE_LIMITED") from None
        except (YFPricesMissingError, YFTzMissingError):
            raise SourceError("PROVIDER_NOT_FOUND") from None
        except Exception:  # noqa: BLE001 - redact third-party exception details
            raise SourceError("NETWORK_ERROR") from None
        bars = bars.rename(columns=str.lower).copy()
        if not bars.empty:
            bars["date"] = bars.index.strftime("%Y-%m-%d")
    elif provider in {"tiingo", "polygon"}:
        key = os.getenv(provider.upper() + "_API_KEY")
        if not key:
            raise SourceError("MISSING_API_KEY")
        if provider == "tiingo":
            bars = pd.DataFrame(
                json.loads(
                    get_bytes(
                        f"https://api.tiingo.com/tiingo/daily/{symbol}/prices",
                        {"Authorization": "Token " + key},
                        params={"startDate": start, "endDate": end},
                    )
                )
            )
            if not bars.empty:
                bars["date"] = bars.date.str[:10]
        else:
            response = json.loads(
                get_bytes(
                    f"https://api.massive.com/v2/aggs/ticker/{symbol}/range/1/day/{start}/{end}",
                    {"Authorization": "Bearer " + key},
                    params={"adjusted": "false", "sort": "asc", "limit": 50000},
                )
            )
            if response.get("next_url") or response.get("status") != "OK":
                raise SourceError("NETWORK_ERROR")
            bars = pd.DataFrame(response.get("results", [])).rename(
                columns=dict(zip("ohlcv", COLUMNS[2:]))
            )
            if not bars.empty:
                bars["date"] = (
                    pd.to_datetime(bars.t, unit="ms", utc=True)
                    .dt.tz_convert("America/New_York")
                    .dt.strftime("%Y-%m-%d")
                )
    else:
        raise SourceError("INVALID_PROVIDER")
    if bars.empty:
        raise SourceError("PROVIDER_NOT_FOUND")
    bars["symbol"] = symbol
    return bars[COLUMNS].reset_index(drop=True)


def _fetch(provider: str, symbol: str, start: str, end: str) -> pd.DataFrame:
    for delay in (2, 4, 0):
        try:
            frame = _download(provider, symbol, start, end)
            if frame.empty:
                raise SourceError("PROVIDER_NOT_FOUND")
            if not frame.date.between(start, end).all():
                raise SourceError("VALIDATION_FAILED")
            return validate(frame)
        except SourceError as exc:
            if exc.code != "PROVIDER_RATE_LIMITED" or not delay:
                raise
            time.sleep(delay)
        except (ValueError, AttributeError, KeyError, TypeError, OverflowError):
            raise SourceError("VALIDATION_FAILED") from None
    raise SourceError("PROVIDER_RATE_LIMITED")


def fetch_snapshot(
    symbols: list[str],
    start: str,
    end: str,
    out: Path,
    provider: str | None = None,
    align_calendar: bool = False,
    *,
    csv_path: Path | None = None,
    manifest_path: Path | None = None,
) -> dict:
    provider = provider or os.getenv("MARKET_DATA_PROVIDER", "yfinance")
    if not isinstance(symbols, list) or not 1 <= len(symbols) <= 20:
        raise SourceError("INVALID_TICKER")
    for symbol in symbols:
        check_symbol(symbol)
    if len(set(symbols)) != len(symbols):
        raise SourceError("INVALID_TICKER")
    try:
        a, b = date.fromisoformat(start), date.fromisoformat(end)
        if (
            str(a) != start
            or str(b) != end
            or not a <= b <= datetime.now(UTC).date()
            or (b - a).days > 50000
            or type(align_calendar) is not bool
        ):
            raise ValueError
    except (ValueError, TypeError):
        raise SourceError("VALIDATION_FAILED") from None
    if out.exists():
        raise SourceError("RUN_DIR_EXISTS")
    metadata: dict = {
        "kind": "market",
        "source": provider,
        "license": "Provider terms apply; redistribution rights unverified",
        "point_in_time": False,
        "adjustment": "split_adjusted" if provider == "yfinance" else "raw",
        "limitations": "Provider history may be revised. No vintage guarantee or dividend adjustment. Missing exchange sessions cannot be inferred.",
    }
    if provider == "local_csv":
        if not csv_path or not manifest_path:
            raise SourceError("FILE_NOT_FOUND")
        try:
            local, parent = load_dataset(csv_path, manifest_path)
        except OSError:
            raise SourceError("FILE_NOT_FOUND") from None
        except ValueError as exc:
            raise SourceError(
                "HASH_MISMATCH" if "SHA256" in str(exc) else "VALIDATION_FAILED"
            ) from None
        metadata = {
            k: parent[k]
            for k in ("kind", "source", "license", "point_in_time", "adjustment", "limitations")
        }
        metadata.update(
            upstream_sha256=parent["sha256"], upstream_retrieved_at=parent["retrieved_at"]
        )
        panels = [local[(local.symbol == s) & local.date.between(start, end)] for s in symbols]
        if any(p.empty for p in panels):
            raise SourceError("PROVIDER_NOT_FOUND")
    else:
        panels = []
        total = 0
        for symbol in symbols:
            frame = _fetch(provider, symbol, start, end)
            total += len(frame)
            if total > MAX_ROWS:
                raise SourceError("VALIDATION_FAILED")
            panels.append(frame)
    calendars = [set(p.date) for p in panels]
    common = set.intersection(*calendars)
    dropped = len(set.union(*calendars) - common)
    if dropped and not align_calendar:
        raise SourceError("CALENDAR_MISMATCH")
    if len(common) < 22:
        raise SourceError("INSUFFICIENT_HISTORY")
    frame = pd.concat([p[p.date.isin(common)] for p in panels], ignore_index=True)
    metadata.update(
        provider=provider,
        start=start,
        end=end,
        align_calendar=align_calendar,
        dropped_dates_count=dropped,
    )
    try:
        csv, manifest = save_dataset(frame, out, metadata)
    except ValueError:
        raise SourceError("VALIDATION_FAILED") from None
    return {
        "csv_path": str(csv),
        "manifest_path": str(manifest),
        "sha256": json.loads(manifest.read_bytes())["sha256"],
        "rows": len(frame),
        "dropped_dates_count": dropped,
    }
