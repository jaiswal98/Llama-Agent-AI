from datetime import date

import pytest

from market_context import describe, find_symbols
from market_data import PriceHistory


@pytest.mark.parametrize("text, expected", [
    ("What is AAPL trading at?", ["AAPL"]),
    ("Is AAPL's RSI high? And MSFT.", ["AAPL", "MSFT"]),
    ("compare $f with $brk-b", ["F", "BRK-B"]),
    ("How is TCS.NS doing vs RELIANCE.NS?", ["TCS.NS", "RELIANCE.NS"]),
    ("Look at M&M.NS and BTC-USD.", ["M&M.NS", "BTC-USD"]),
    ("Is ^NSEI or EURUSD=X trending?", ["^NSEI", "EURUSD=X"]),
    ("Price of bitcoin and Nifty today", ["BTC-USD", "^NSEI"]),
    ("BTC then BTC again", ["BTC-USD"]),
    ("AAPL", ["AAPL"]),
    ("$RSI", ["RSI"]),
    ("AAPL MSFT NVDA and TSLA please", ["AAPL", "MSFT", "NVDA"]),
    ("What is RSI? Explain MACD and the EMA", []),
    ("I risk $500 per trade, is a 1:2 RR OK?", []),
    ("WHAT IS A STOP LOSS", []),
    ("What is swing trading?", []),
])  # fmt: skip
def test_find_symbols(text, expected):
    assert find_symbols(text) == expected


def test_default_market_suffix(monkeypatch):
    monkeypatch.setenv("DEFAULT_SYMBOL_SUFFIX", ".NS")
    assert find_symbols("TCS, INFY.BO and BTC") == ["TCS.NS", "INFY.BO", "BTC-USD"]


def test_unavailable_latest_close_is_stated():
    history = PriceHistory("X", "USD", [date(2026, 12, 21)], [1.082], date(2026, 12, 22))
    assert describe(history, "Test") == (
        "X: last daily close 1.0820 USD on 2026-12-21 (Test). "
        "The 2026-12-22 close is not available yet."
    )
