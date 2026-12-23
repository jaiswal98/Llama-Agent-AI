"""Daily price data.

The rest of the app only uses `get_price_source()`, `PriceHistory` and the
errors below. To change provider, write a class with a `name` and a
`daily_history(symbol)` method, then add it to `PRICE_SOURCES`.
"""

import os
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Protocol
from urllib.parse import quote
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import requests


class PriceDataError(Exception):
    """Prices could not be fetched."""


class SymbolNotFound(PriceDataError):
    """The source has no daily prices for this symbol."""


@dataclass(frozen=True)
class PriceHistory:
    symbol: str
    currency: str
    dates: list[date]  # oldest first, finished sessions only
    closes: list[float]  # adjusted for splits, not for dividends


class PriceSource(Protocol):
    name: str

    def daily_history(self, symbol: str) -> PriceHistory: ...


class YahooPriceSource:
    """Yahoo Finance's chart endpoint. It needs no key.

    Yahoo does not document or support this endpoint, so it can change or
    rate-limit without notice. It covers US and Indian stocks, indices, crypto
    and forex, which is why it is the default while the market is undecided.
    """

    name = "Yahoo Finance"
    url = "https://query1.finance.yahoo.com/v8/finance/chart/"

    def __init__(self, timeout: float = 10):
        self.timeout = timeout

    def daily_history(self, symbol: str) -> PriceHistory:
        try:
            response = requests.get(
                self.url + quote(symbol, safe=""),
                params={"range": "2y", "interval": "1d"},
                # Yahoo rejects the default python-requests agent.
                headers={"User-Agent": "Mozilla/5.0"},
                timeout=self.timeout,
            )
            if response.status_code == 404:
                raise SymbolNotFound(symbol)
            response.raise_for_status()
            payload = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise PriceDataError(f"{self.name} request failed: {exc}") from exc
        return parse_yahoo_chart(symbol, payload, datetime.now(timezone.utc))


def parse_yahoo_chart(symbol: str, payload: dict, now: datetime) -> PriceHistory:
    try:
        results = payload["chart"]["result"]
        if not results:
            raise SymbolNotFound(symbol)
        result = results[0]
        meta = result["meta"]
        timestamps = result.get("timestamp") or []
        closes = result["indicators"]["quote"][0].get("close") or []
    except (KeyError, IndexError, TypeError) as exc:
        raise PriceDataError("Unexpected response from Yahoo Finance") from exc

    # Leave out today's bar while the session is open: its "close" is only the
    # latest trade, and it would skew the indicators.
    session = (meta.get("currentTradingPeriod") or {}).get("regular") or {}
    start, end = session.get("start"), session.get("end")
    open_since = start if start and end and now.timestamp() < end else None

    exchange_tz = _exchange_timezone(meta)
    by_date = {}
    for ts, close in zip(timestamps, closes):
        if close is None or (open_since is not None and ts >= open_since):
            continue
        by_date[datetime.fromtimestamp(ts, exchange_tz).date()] = float(close)
    if not by_date:
        raise SymbolNotFound(symbol)

    dates = sorted(by_date)
    return PriceHistory(
        symbol=meta.get("symbol") or symbol,
        currency=meta.get("currency") or "",
        dates=dates,
        closes=[by_date[d] for d in dates],
    )


def _exchange_timezone(meta: dict):
    try:
        return ZoneInfo(meta["exchangeTimezoneName"])
    except (KeyError, TypeError, ValueError, ZoneInfoNotFoundError):
        return timezone(timedelta(seconds=meta.get("gmtoffset") or 0))


class CachedPriceSource:
    """Keeps each symbol for a few minutes, so follow-ups don't refetch."""

    def __init__(self, source: PriceSource, ttl_seconds: float = 300):
        self.source = source
        self.name = source.name
        self.ttl_seconds = ttl_seconds
        self._cache = {}

    def daily_history(self, symbol: str) -> PriceHistory:
        cached = self._cache.get(symbol)
        if cached and time.monotonic() - cached[0] < self.ttl_seconds:
            return cached[1]
        history = self.source.daily_history(symbol)
        self._cache[symbol] = (time.monotonic(), history)
        return history


PRICE_SOURCES = {"yahoo": YahooPriceSource}


def get_price_source() -> PriceSource:
    name = os.environ.get("PRICE_SOURCE", "yahoo").lower()
    if name not in PRICE_SOURCES:
        raise ValueError(
            f"Unknown PRICE_SOURCE {name!r}. Choose from: {', '.join(PRICE_SOURCES)}"
        )
    return CachedPriceSource(PRICE_SOURCES[name]())
