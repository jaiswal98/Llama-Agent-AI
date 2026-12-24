"""Rules for holding large NSE stocks, and the pass mark they are judged by.

A rule scores every stock from closes up to yesterday. The best scores are held in
equal amounts and reviewed on the first trading day of each month. NaN means the
stock can't be held.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np

YEAR, HALF_YEAR, MONTH = 240, 120, 20
UNIVERSE = 50  # the most traded shares over the past half year, chosen anew each month

Score = Callable[[np.ndarray, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class StockRule:
    score: Score
    positions: int
    sell_below_average: bool = False  # sell any day a stock is under its 200-day average


def _change(closes: np.ndarray, start: int, end: int = 1) -> np.ndarray:
    """Return between the closes `start` and `end` days back (1 is yesterday)."""
    if len(closes) < start:
        return np.full(closes.shape[1], np.nan)
    return closes[-end] / closes[-start] - 1


def above_average(closes: np.ndarray, days: int = 200) -> np.ndarray:
    if len(closes) < days:
        return np.zeros(closes.shape[1], dtype=bool)
    return closes[-1] > closes[-days:].mean(axis=0)  # False if any day is missing


def year_momentum(closes, nifty):
    """Past year's gain, leaving out the last month, which tends to reverse."""
    return _change(closes, YEAR, MONTH + 1)


def half_year_momentum(closes, nifty):
    return _change(closes, HALF_YEAR)


def momentum_in_rising_market(closes, nifty):
    if len(nifty) < 200 or nifty[-1] <= nifty[-200:].mean():
        return np.full(closes.shape[1], np.nan)
    return year_momentum(closes, nifty)


def strong_and_above_average(closes, nifty):
    return np.where(above_average(closes), half_year_momentum(closes, nifty), np.nan)


def calm(closes, nifty):
    if len(closes) < YEAR:
        return np.full(closes.shape[1], np.nan)
    recent = closes[-YEAR:]
    return -(recent[1:] / recent[:-1] - 1).std(axis=0)


def dip_in_uptrend(closes, nifty):
    return np.where(above_average(closes), -_change(closes, MONTH + 1), np.nan)


def hold_all(closes, nifty):
    return np.zeros(closes.shape[1])


# Fixed on 24 December 2026, before any of them was run: six ideas, each with 5 and
# with 10 stocks.
STOCK_RULES = {
    f"{name}, {n} stocks": StockRule(score, n, daily)
    for name, score, daily in [
        ("Best past year", year_momentum, False),
        ("Best past 6 months", half_year_momentum, False),
        ("Best year, rising Nifty only", momentum_in_rising_market, False),
        ("Strong, above 200-day average", strong_and_above_average, True),
        ("Calmest past year", calm, False),
        ("Dip in an uptrend", dip_in_uptrend, False),
    ]
    for n in (5, 10)
}

# Pass mark, also fixed beforehand. To be shortlisted, a rule must do all of this on
# 2015 to 2021, after costs:
#   1. close at least 30 trades
#   2. beat Nifty's yearly return in 2015-2018 and in 2019-2021 separately
#   3. still beat it overall when slippage is 0.3% instead of 0.1%
#   4. never fall further from its peak than Nifty did
# Only the shortlisted rule with the highest luck score then gets the one final check
# on 2022 onwards: it must again beat Nifty after costs without a deeper fall.
# With 12 versions tried, a luck score under 2.6 on the first years could be chance.
MIN_TRADES = 30
LUCK_BAR = 2.6
