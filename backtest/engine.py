"""Runs the Nifty spread rules one day at a time.

The rules decide on one day's close and trade at the next day's close, so a
decision never uses a price it could not have known.
"""

import math
from bisect import bisect_left
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Callable

from backtest.charges import option_order_charges
from backtest.nse_data import Chain, Quote

UP, DOWN = 1, -1


@dataclass(frozen=True)
class Settings:
    trend_days: int = 50  # average that decides the direction
    direction: int | None = None  # UP or DOWN ignores the trend, for comparison
    width: float = 0.008  # gap between the strikes, as a share of Nifty
    min_days: int = 25  # least days to expiry when opening
    exit_days: int = 7  # close when this many days or fewer are left
    # Quantity x gap. Every trade is sized like one lot today (65 x 200 points), so
    # that rupee results from years with a lower Nifty can be compared.
    spread_size: float = 13_000
    slippage: float = 0.003  # share of the option price lost on each order
    min_slippage: float = 0.00002  # and at least this share of Nifty (0.5 at 25,000)
    min_volume: int = 100  # contracts traded that day in both options, to open
    max_trade_loss: float = 7_500
    max_month_loss: float = 15_000


@dataclass
class Trade:
    direction: int
    kind: str
    expiry: date
    long_strike: float
    short_strike: float
    quantity: int
    opened: date
    planned_loss: float  # price paid for the spread, before charges
    entry_charges: float
    closed: date | None = None
    reason: str = ""
    gross: float = 0.0
    charges: float = 0.0
    thin_exit: bool = False  # under 100 contracts traded, so the price may be stale

    @property
    def net(self) -> float:
        return self.gross - self.charges


@dataclass
class Result:
    settings: Settings
    trades: list[Trade] = field(default_factory=list)
    equity: list[tuple[date, float]] = field(default_factory=list)  # net profit so far
    skipped: dict[str, int] = field(default_factory=dict)  # reason -> days


def monthly_expiry(chain: Chain, day: date, min_days: int) -> date | None:
    """The first month-end expiry at least `min_days` away."""
    last_of_month: dict[tuple[int, int], date] = {}
    for expiry in {key[0] for key in chain}:
        month = expiry.year, expiry.month
        last_of_month[month] = max(expiry, last_of_month.get(month, expiry))
    far_enough = [e for e in last_of_month.values() if (e - day).days >= min_days]
    return min(far_enough, default=None)


def find_quote(chain: Chain, expiry: date, strike: float, kind: str) -> Quote | None:
    quote = chain.get((expiry, strike, kind))
    if quote:
        return quote
    # NSE sometimes moves an expiry by a few days, for a holiday or a rule change.
    moved = [
        key for key in chain
        if key[1:] == (strike, kind) and abs((key[0] - expiry).days) <= 4
    ]
    return chain[min(moved, key=lambda key: abs(key[0] - expiry))] if moved else None


def _slip(price: float, nifty: float, s: Settings) -> float:
    return max(price * s.slippage, nifty * s.min_slippage)


def spread_price(chain: Chain, trade: "Trade") -> tuple[float, int] | None:
    """What the open spread is worth per unit, and how well traded that price is.

    The file has each option's last trade of the day. For options deep in the
    money that can be hours old, which makes the difference between two of them
    meaningless. A call spread and the put spread on the same strikes always add
    up to the gap between the strikes (less a little interest), so the better
    traded of the two pairs is used.
    """
    gap = abs(trade.long_strike - trade.short_strike)
    found = []
    for kind in ("CE", "PE"):
        long_q = find_quote(chain, trade.expiry, trade.long_strike, kind)
        short_q = find_quote(chain, trade.expiry, trade.short_strike, kind)
        if long_q and short_q:
            value = long_q.close - short_q.close
            if kind != trade.kind:
                value += gap
            volume = min(long_q.volume, short_q.volume)
            found.append((volume, min(max(value, 0.0), gap)))
    if not found:
        return None
    volume, value = max(found)
    return value, volume


def _trend(closes: list[float], days: int) -> int | None:
    if len(closes) < days:
        return None
    return UP if closes[-1] > sum(closes[-days:]) / days else DOWN


def _open(chain: Chain, day: date, nifty: float, direction: int, s: Settings) -> Trade | str:
    expiry = monthly_expiry(chain, day, s.min_days)
    if expiry is None:
        return "no expiry"
    kind = "CE" if direction == UP else "PE"
    long_strike = round(nifty / 100) * 100.0
    # Strikes 100 points apart are far better traded than those 50 apart.
    gap = max(round(nifty * s.width / 100) * 100, 100)
    short_strike = long_strike + direction * gap
    long_q = chain.get((expiry, long_strike, kind))
    short_q = chain.get((expiry, short_strike, kind))
    if not long_q or not short_q or min(long_q.volume, short_q.volume) < s.min_volume:
        return "options too thinly traded"
    # A spread starting at Nifty's level costs about half the gap. Anything far from
    # that means the two last trades were at different times.
    if not 0.25 < (long_q.close - short_q.close) / gap < 0.75:
        return "prices out of line"
    quantity = round(s.spread_size / gap)
    paid = long_q.close + _slip(long_q.close, nifty, s)
    received = short_q.close - _slip(short_q.close, nifty, s)
    planned_loss = (paid - received) * quantity
    if planned_loss > s.max_trade_loss:
        return "over the loss limit"
    charges = option_order_charges(paid, quantity, True)
    charges += option_order_charges(received, quantity, False)
    return Trade(
        direction, kind, expiry, long_strike, short_strike, quantity, day,
        planned_loss, charges,
    )


def _close(
    trade: Trade, chain: Chain, value: float, volume: int, day: date, nifty: float,
    reason: str, s: Settings,
) -> Trade:
    long_q = find_quote(chain, trade.expiry, trade.long_strike, trade.kind)
    short_q = find_quote(chain, trade.expiry, trade.short_strike, trade.kind)
    long_price = long_q.close if long_q else value
    short_price = short_q.close if short_q else 0.0
    slip = _slip(long_price, nifty, s) + _slip(short_price, nifty, s)
    charges = option_order_charges(long_price, trade.quantity, False)
    charges += option_order_charges(short_price, trade.quantity, True)
    return replace(
        trade,
        closed=day,
        reason=reason,
        gross=(value - slip) * trade.quantity - trade.planned_loss,
        charges=trade.entry_charges + charges,
        thin_exit=volume < s.min_volume,
    )


def run(
    days: list[date],
    load_chain: Callable[[date], Chain],
    nifty: dict[date, float],
    settings: Settings = Settings(),
) -> Result:
    """`days` are the trading days to simulate; `nifty` holds earlier closes too."""
    s, result = settings, Result(settings)
    index_days = sorted(nifty)
    trade: Trade | None = None
    realised, month, month_loss = 0.0, None, 0.0

    def skip(reason: str) -> None:
        result.skipped[reason] = result.skipped.get(reason, 0) + 1

    for day in days:
        chain = load_chain(day)
        if not chain:
            continue
        if month != (day.year, day.month):
            month, month_loss = (day.year, day.month), 0.0

        # Only closes from before today decide what to do today.
        before = bisect_left(index_days, day)
        known = [nifty[d] for d in index_days[max(0, before - s.trend_days):before]]
        want = s.direction or _trend(known, s.trend_days)

        open_value = 0.0
        if trade:
            priced = spread_price(chain, trade)
            if priced is None:
                if (day - trade.expiry).days > 4:
                    raise RuntimeError(f"No closing price found for {trade}")
                skip("no price for the open trade")
                continue
            reason = ""
            if (trade.expiry - day).days <= s.exit_days:
                reason = "near expiry"
            elif want and want != trade.direction:
                reason = "trend changed"
            if reason:
                level = nifty.get(day, known[-1])
                done = _close(trade, chain, *priced, day, level, reason, s)
                result.trades.append(done)
                realised += done.net
                month_loss -= done.net
                trade = None
            else:
                open_value = priced[0] * trade.quantity - trade.planned_loss - trade.entry_charges

        if not trade and want and day in nifty:
            if month_loss >= s.max_month_loss:
                skip("monthly loss limit")
            else:
                opened = _open(chain, day, nifty[day], want, s)
                if isinstance(opened, str):
                    skip(opened)
                else:
                    trade = opened
                    open_value = -trade.entry_charges
        result.equity.append((day, realised + open_value))
    return result


@dataclass(frozen=True)
class Summary:
    trades: int
    wins: int
    net: float
    average: float
    margin: float  # 95% range either side of the average
    worst: float
    max_fall: float  # largest fall of closed-trade profit from its peak


def summarise(trades: list[Trade]) -> Summary:
    nets = [t.net for t in trades]
    n = len(nets)
    if not n:
        return Summary(0, 0, 0, 0, 0, 0, 0)
    average = sum(nets) / n
    spread = math.sqrt(sum((x - average) ** 2 for x in nets) / (n - 1)) if n > 1 else 0
    total = peak = fall = 0.0
    for x in nets:
        total += x
        peak = max(peak, total)
        fall = max(fall, peak - total)
    return Summary(
        n, sum(x > 0 for x in nets), total, average,
        1.96 * spread / math.sqrt(n), min(nets), fall,
    )
