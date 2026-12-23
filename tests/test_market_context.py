from datetime import date

import pytest

from market_context import describe, find_symbols
from market_data import PriceHistory


@pytest.mark.parametrize("text, expected", [
    ("What is TCS trading at?", ["TCS.NS"]),
    ("Is INFY's RSI high? And M&M.", ["INFY.NS", "M&M.NS"]),
    ("BAJAJ-AUTO or BAJAJ-AUTO.NS, and $m&m", ["BAJAJ-AUTO.NS", "M&M.NS"]),
    ("How is TCS.NS doing vs RELIANCE.BO?", ["TCS.NS", "RELIANCE.BO"]),
    ("Compare AAPL.US with $brk-b.us and $f.us.", ["AAPL", "BRK-B", "F"]),
    ("Look at BTC-USD.", ["BTC-USD"]),
    ("Is ^NSEI or EURUSD=X trending?", ["^NSEI", "EURUSD=X"]),
    ("Price of bitcoin and Nifty today", ["BTC-USD", "^NSEI"]),
    ("BTC then BTC again", ["BTC-USD"]),
    ("SBIN", ["SBIN.NS"]),
    ("$RSI", ["RSI.NS"]),
    ("TCS INFY WIPRO and ITC please", ["TCS.NS", "INFY.NS", "WIPRO.NS"]),
    ("Explain the RSI-SMA cross and the 20-DAY average", []),
    ("What is RSI? Explain MACD and the EMA", []),
    ("I risk $500 per trade, is a 1:2 RR OK?", []),
    ("WHAT IS A STOP LOSS", []),
    ("What is swing trading?", []),
])  # fmt: skip
def test_find_symbols(text, expected):
    assert find_symbols(text) == expected


def test_default_market_suffix(monkeypatch):
    monkeypatch.setenv("DEFAULT_SYMBOL_SUFFIX", "")
    assert find_symbols("AAPL, BRK-B and TCS.NS") == ["AAPL", "BRK-B", "TCS.NS"]


def test_unavailable_latest_close_is_stated():
    history = PriceHistory("X", "USD", [date(2026, 12, 21)], [1.082], date(2026, 12, 22))
    assert describe(history, "Test") == (
        "X: last daily close 1.0820 USD on 2026-12-21 (Test). "
        "The 2026-12-22 close is not available yet."
    )
