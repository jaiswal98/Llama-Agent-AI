from datetime import date, datetime, timezone

import pytest
import requests

import market_data
from market_data import (
    CachedPriceSource, PriceDataError, PriceHistory, SymbolNotFound, YahooPriceSource,
    fill_missing_close, parse_yahoo_chart,
)  # fmt: skip


def ts(*args):
    return int(datetime(*args, tzinfo=timezone.utc).timestamp())


def chart(timestamps, closes, tz="America/New_York", session=None):
    meta = {"symbol": "AAPL", "currency": "USD", "exchangeTimezoneName": tz}
    if session:
        meta["currentTradingPeriod"] = {"regular": {"start": session[0], "end": session[1]}}
    return {"chart": {"error": None, "result": [{
        "meta": meta, "timestamp": timestamps,
        "indicators": {"quote": [{"close": closes}]},
    }]}}  # fmt: skip


OPEN_21, OPEN_22, CLOSE_22 = ts(2026, 12, 21, 14, 30), ts(2026, 12, 22, 14, 30), ts(2026, 12, 22, 21)


def test_open_session_is_left_out_until_it_closes():
    payload = chart([OPEN_21, OPEN_22], [100, 105], session=(OPEN_22, CLOSE_22))
    during = parse_yahoo_chart("AAPL", payload, datetime(2026, 12, 22, 18, tzinfo=timezone.utc))
    after = parse_yahoo_chart("AAPL", payload, datetime(2026, 12, 22, 22, tzinfo=timezone.utc))
    assert during.dates == [date(2026, 12, 21)] and during.closes == [100]
    assert after.dates[-1] == date(2026, 12, 22) and after.closes[-1] == 105


def test_skips_gaps_and_keeps_last_value_per_day():
    payload = chart([OPEN_21, OPEN_22, CLOSE_22], [None, 105, 106])
    history = parse_yahoo_chart("AAPL", payload, datetime.now(timezone.utc))
    assert history.dates == [date(2026, 12, 22)] and history.closes == [106]


def test_fills_blank_latest_close_from_day_chart():
    open_23, close_23 = ts(2026, 12, 23, 14, 30), ts(2026, 12, 23, 21)
    now = datetime(2026, 12, 23, 16, tzinfo=timezone.utc)
    session = (open_23, close_23)
    history = parse_yahoo_chart(
        "AAPL", chart([OPEN_21, OPEN_22, open_23], [100, None, 105], session=session), now
    )
    assert history.dates == [date(2026, 12, 21)] and history.missing == date(2026, 12, 22)

    day = chart([open_23], [105], session=session)
    day["chart"]["result"][0]["meta"]["chartPreviousClose"] = 103
    filled = fill_missing_close(history, day)
    assert filled.dates[-1] == date(2026, 12, 22) and filled.closes == [100, 103]
    assert filled.missing is None

    # Before the next session opens, the day chart still shows the 22nd.
    day["chart"]["result"][0]["timestamp"] = [OPEN_22]
    assert fill_missing_close(history, day) == history


def test_dates_follow_exchange_time_across_clock_changes():
    # Midnight in London is 23:00 UTC the day before during summer time.
    payload = chart([ts(2026, 6, 30, 23), ts(2026, 12, 22, 0)], [1.3, 1.4], tz="Europe/London")
    history = parse_yahoo_chart("GBPUSD=X", payload, datetime.now(timezone.utc))
    assert history.dates == [date(2026, 7, 1), date(2026, 12, 22)]


@pytest.mark.parametrize("payload, error", [
    ({"chart": {"result": None, "error": {"code": "Not Found"}}}, SymbolNotFound),
    (chart([], []), SymbolNotFound),
    ({"unexpected": 1}, PriceDataError),
])  # fmt: skip
def test_bad_payloads(payload, error):
    with pytest.raises(error):
        parse_yahoo_chart("X", payload, datetime.now(timezone.utc))


def test_http_failures(monkeypatch):
    def reply(status):
        response = requests.Response()
        response.status_code = status
        return lambda *a, **k: response

    monkeypatch.setattr(market_data.requests, "get", reply(404))
    with pytest.raises(SymbolNotFound):
        YahooPriceSource().daily_history("NOPE")
    monkeypatch.setattr(market_data.requests, "get", reply(429))
    with pytest.raises(PriceDataError) as caught:
        YahooPriceSource().daily_history("AAPL")
    assert not isinstance(caught.value, SymbolNotFound)


def test_cache_expires():
    class Source:
        name, calls = "Fake", 0

        def daily_history(self, symbol):
            self.calls += 1
            return PriceHistory(symbol, "USD", [date(2026, 12, 22)], [1.0])

    source = Source()
    cached = CachedPriceSource(source)
    cached.daily_history("A"), cached.daily_history("A")
    assert source.calls == 1
    cached.ttl_seconds = 0
    cached.daily_history("A")
    assert source.calls == 2
