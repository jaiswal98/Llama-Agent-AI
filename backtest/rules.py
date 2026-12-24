"""The trading rules, and the pass mark they are judged by.

A rule looks at closes up to yesterday and returns the spreads it wants to hold:
an empty tuple to stay out, or None while it has too little history.
"""

from dataclasses import dataclass
from functools import partial
from math import sqrt

UP, DOWN = 1, -1


@dataclass(frozen=True)
class Want:
    """A spread to hold. With `away` as None it is bought at Nifty's level. With a
    number it is sold that share of Nifty away, on the side Nifty should not reach."""

    direction: int
    away: float | None = None


@dataclass(frozen=True)
class Market:
    closes: list[float]  # Nifty, oldest first, ending yesterday
    vix: list[float]  # India VIX, the same way


Wants = tuple[Want, ...] | None


def _above_average(closes: list[float], days: int) -> bool | None:
    return closes[-1] > sum(closes[-days:]) / days if len(closes) >= days else None


def _vix_rank(vix: list[float], days: int = 250) -> float | None:
    """Share of the past year's days on which VIX was below yesterday's."""
    if len(vix) < days:
        return None
    return sum(v < vix[-1] for v in vix[-days:]) / days


def always(m: Market, wants: Wants) -> Wants:
    return wants


def follow_trend(m: Market, days: int, away: float | None = None) -> Wants:
    above = _above_average(m.closes, days)
    if above is None:
        return None
    return (Want(UP if above else DOWN, away),)


def only_above_average(m: Market, days: int, away: float | None = None) -> Wants:
    above = _above_average(m.closes, days)
    if above is None:
        return None
    return (Want(UP, away),) if above else ()


def stay_in_range(m: Market, away: float, only_high_vix: bool = False) -> Wants:
    if only_high_vix:
        rank = _vix_rank(m.vix)
        if rank is None or rank < 0.5:
            return None if rank is None else ()
    return Want(UP, away), Want(DOWN, away)


def expect_big_move(m: Market, vix_rank_below: float) -> Wants:
    rank = _vix_rank(m.vix)
    if rank is None:
        return None
    return (Want(UP), Want(DOWN)) if rank < vix_rank_below else ()


def buy_after_fall(m: Market, fall: float, days: int = 5) -> Wants:
    if len(m.closes) <= days:
        return None
    return (Want(UP),) if m.closes[-1] / m.closes[-1 - days] - 1 <= -fall else ()


def normal_range(m: Market, days: int = 45, only_high_vix: bool = False) -> Wants:
    """Sell on both sides at the distance VIX says Nifty should stay within about two
    times in three (one standard deviation)."""
    if only_high_vix:
        rank = _vix_rank(m.vix)
        if rank is None or rank < 0.5:
            return None if rank is None else ()
    if not m.vix:
        return None
    away = m.vix[-1] / 100 * sqrt(days / 365)
    return Want(UP, away), Want(DOWN, away)


def range_when_calm(m: Market, away: float, vix_below: float) -> Wants:
    if not m.vix:
        return None
    return (Want(UP, away), Want(DOWN, away)) if m.vix[-1] < vix_below else ()


def breakout(m: Market, enter: int, leave: int) -> Wants:
    """Follow a new high or low of `enter` days until the opposite one of `leave` days."""
    if len(m.closes) <= enter:
        return None
    side = 0
    for n in range(enter, len(m.closes)):
        now, before = m.closes[n], m.closes[:n]
        if side == UP and now < min(before[-leave:]):
            side = 0
        elif side == DOWN and now > max(before[-leave:]):
            side = 0
        if now > max(before[-enter:]):
            side = UP
        elif now < min(before[-enter:]):
            side = DOWN
    return (Want(side),) if side else ()


# The second round of rules, fixed on 23 December 2026 before any of them was run.
# Each has two settings. The bool says whether to close a trade early when the
# rule no longer wants it; the others are held until a week before expiry.
SECOND_ROUND = {
    "Sell puts 2% below": (partial(always, wants=(Want(UP, 0.02),)), False),
    "Sell puts 4% below": (partial(always, wants=(Want(UP, 0.04),)), False),
    "Same 2%, above 200-day only": (partial(only_above_average, days=200, away=0.02), True),
    "Same 4%, above 200-day only": (partial(only_above_average, days=200, away=0.04), True),
    "Sell 2% away, with 50-day trend": (partial(follow_trend, days=50, away=0.02), True),
    "Sell 4% away, with 50-day trend": (partial(follow_trend, days=50, away=0.04), True),
    "Stay within 3%": (partial(stay_in_range, away=0.03), False),
    "Stay within 5%": (partial(stay_in_range, away=0.05), False),
    "Stay within 3%, high VIX": (partial(stay_in_range, away=0.03, only_high_vix=True), False),
    "Stay within 5%, high VIX": (partial(stay_in_range, away=0.05, only_high_vix=True), False),
    "Big move, VIX in lower half": (partial(expect_big_move, vix_rank_below=0.5), False),
    "Big move, VIX in lowest fifth": (partial(expect_big_move, vix_rank_below=0.2), False),
    "Rise, above 100-day only": (partial(only_above_average, days=100), True),
    "Rise, above 200-day only": (partial(only_above_average, days=200), True),
    "Rise, after a 3% fall in 5 days": (partial(buy_after_fall, fall=0.03), False),
    "Rise, after a 5% fall in 5 days": (partial(buy_after_fall, fall=0.05), False),
}

# Pass mark, also fixed beforehand. A rule must meet all of these on 2015 to 2021:
#   1. at least 30 trades
#   2. a profit after charges and slippage, in 2015-2018 and in 2019-2021 separately
#   3. still a profit when slippage is 1% instead of 0.3%
#   4. never a fall of more than Rs 22,500 from its best point (the pilot's stop)
#   5. an average profit at least LUCK_BAR standard errors above zero
# Trying many rules makes a lucky one likely. With the 9 versions already tried and
# these 16, a bar of 2.9 keeps the chance that any useless rule passes near 5%.
MIN_TRADES = 30
MAX_FALL = 22_500
LUCK_BAR = 2.9

# The third round copies methods that well-known traders have published, fixed on 24
# December 2026 before any was run. The published option-selling methods leave the sold
# options uncovered. Here each one is covered 100 points further out, to cap the loss.
#   - One standard deviation, about 45 days, close at half the possible profit: tastylive
#   - Selling 1.5% either side while VIX is under 15: posted by Mitesh Patel for Bank
#     Nifty weeklies; used here on Nifty's monthly options
#   - 20-day and 55-day breakouts: the Turtle traders' two systems
# Values are (rule, follow_rule, other settings).
MONTH_AND_A_HALF = {"min_days": 35, "exit_days": 21, "take_profit": 0.5}
THIRD_ROUND = {
    "Normal range, half profit": (normal_range, False, MONTH_AND_A_HALF),
    "Same, high VIX only": (partial(normal_range, only_high_vix=True), False, MONTH_AND_A_HALF),
    "Within 1.5%, VIX under 15": (partial(range_when_calm, away=0.015, vix_below=15), False, {}),
    "Same, half profit": (
        partial(range_when_calm, away=0.015, vix_below=15), False, {"take_profit": 0.5},
    ),
    "20-day breakout": (partial(breakout, enter=20, leave=10), True, {}),
    "55-day breakout": (partial(breakout, enter=55, leave=20), True, {}),
}
# 31 option rules tried in all, so the bar for luck goes up.
THIRD_LUCK_BAR = 3.0
