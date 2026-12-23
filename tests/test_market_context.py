import pytest

from market_context import find_symbols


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
