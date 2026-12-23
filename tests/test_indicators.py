import pytest

from indicators import ema, rsi, sma

# QQQQ closes from 14 Dec 2009, StockCharts' RSI example. Prices and RSI values
# as republished at https://www.timestored.com/b/rsi-relative-strength-index-kdb/
CLOSES = [
    44.34, 44.09, 44.15, 43.61, 44.33, 44.83, 45.10, 45.42, 45.84, 46.08, 45.89,
    46.03, 45.61, 46.28, 46.28, 46.00, 46.03, 46.41, 46.22, 45.64, 46.21, 46.25,
    45.71, 46.45, 45.78, 45.35, 44.03, 44.18, 44.22, 44.57, 43.42, 42.66, 43.13,
]  # fmt: skip
PUBLISHED_RSI = [
    70.53, 66.32, 66.55, 69.41, 66.36, 57.97, 62.93, 63.26, 56.06, 62.38, 54.71,
    50.42, 39.99, 41.46, 41.87, 45.46, 37.30, 33.08, 37.77,
]  # fmt: skip


@pytest.mark.parametrize("i, expected", list(enumerate(PUBLISHED_RSI)))
def test_rsi_matches_published_example(i, expected):
    # The published values came from unrounded prices, hence the tolerance.
    assert rsi(CLOSES[: 15 + i], 14) == pytest.approx(expected, abs=0.1)


# Expected values below were calculated with TA-Lib on the first 21 closes.
def test_matches_talib():
    prices = CLOSES[:21]
    assert rsi(prices, 14) == pytest.approx(62.8807, abs=1e-4)
    assert sma(prices, 10) == pytest.approx(46.071, abs=1e-4)
    assert ema(prices, 10) == pytest.approx(45.9321, abs=1e-4)


def test_too_few_prices():
    assert sma([1, 2], 3) is None
    assert ema([1, 2], 3) is None
    assert rsi(list(range(14)), 14) is None


def test_rsi_extremes():
    rising = list(range(1, 31))
    assert rsi(rising) == 100
    assert rsi(rising[::-1]) == 0
    assert rsi([5] * 30) == 50
