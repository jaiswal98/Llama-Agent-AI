"""The trading rules, and the pass mark they are judged by.

A rule looks at closes up to yesterday and returns the spreads it wants to hold:
an empty tuple to stay out, or None while it has too little history.
"""

from dataclasses import dataclass
from functools import partial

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
