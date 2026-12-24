"""Runs the Nifty spread rules one day at a time.

The rules decide on one day's close and trade at the next day's close, so a
decision never uses a price it could not have known.
"""

import math
from bisect import bisect_left
from dataclasses import dataclass, field, replace
from datetime import date
from functools import partial
from typing import Callable

from backtest.charges import option_order_charges
from backtest.nse_data import Chain, Quote
from backtest.rules import UP, Market, Want, Wants, follow_trend

HISTORY_DAYS = 260  # closes handed to a rule


@dataclass(frozen=True)
class Settings:
    rule: Callable[[Market], Wants] = partial(follow_trend, days=50)
    follow_rule: bool = True  # close early when the rule no longer wants the trade
    width: float = 0.008  # gap between the strikes, as a share of Nifty
    min_days: int = 25  # least days to expiry when opening
    exit_days: int = 7  # close when this many days or fewer are left
    # Quantity x gap. Every trade is sized like one lot today (65 x 200 points), so
    # that rupee results from years with a lower Nifty can be compared.
    spread_size: float = 13_000
    slippage: float = 0.003  # share of the option price lost on each order
    min_slippage: float = 0.00002  # and at least this share of Nifty (0.5 at 25,000)
    min_volume: int = 100  # contracts traded that day in both options, to open
    take_profit: float | None = None  # close after this share of the possible profit
    max_trade_loss: float = 7_500
    max_month_loss: float = 15_000


@dataclass(frozen=True)
class Spread:
    """Gains as Nifty moves in `direction` between two strikes. It can be built from
    calls or puts: the payoff is the same, only the premiums differ."""

    direction: int
    low: float
    high: float
    kind: str  # "CE" or "PE"

    @property
    def gap(self) -> float:
        return self.high - self.low

    @property
    def orders(self) -> tuple[tuple[float, bool], tuple[float, bool]]:
        """(strike, is it bought when opening)"""
        return (self.low, self.direction == UP), (self.high, self.direction != UP)

    def at_expiry(self, nifty: float) -> float:
        rise = min(max(nifty - self.low, 0), self.gap)
        return rise if self.direction == UP else self.gap - rise

    def value(self, low_price: float, high_price: float, kind: str) -> float:
        """Worth of owning the spread, from 0 to `gap`, given its options' prices."""
        rise = low_price - high_price
        if kind == "PE":
            rise += self.gap
        return rise if self.direction == UP else self.gap - rise


@dataclass
class Trade:
    wants: tuple[Want, ...]
    spreads: tuple[Spread, ...]
    expiry: date
    quantity: int
    opened: date
    cost: float  # rupee value of the spreads when opened, with slippage
    planned_loss: float  # the most it can lose at expiry, before charges
    best_profit: float  # the most it can make at expiry, before charges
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


def spread_price(chain: Chain, expiry: date, spread: Spread) -> tuple[float, int] | None:
    """What the spread is worth per unit, and how well traded that price is.

    The file has each option's last trade of the day. For options deep in the
    money that can be hours old, which makes the difference between two of them
    meaningless. The call and put versions of a spread are worth the same (less a
    little interest), so the better traded one is used.
    """
    found = []
    for kind in ("CE", "PE"):
        low = find_quote(chain, expiry, spread.low, kind)
        high = find_quote(chain, expiry, spread.high, kind)
        if low and high:
            value = spread.value(low.close, high.close, kind)
            found.append((min(low.volume, high.volume), min(max(value, 0.0), spread.gap)))
    if not found:
        return None
    volume, value = max(found)
    return value, volume


def build_spread(want: Want, nifty: float, s: Settings) -> Spread:
    # Strikes 100 points apart are far better traded than those 50 apart.
    gap = max(round(nifty * s.width / 100) * 100, 100)
    if want.away is None:
        near = round(nifty / 100) * 100.0
        above = want.direction == UP
    else:
        near = round(nifty * (1 - want.direction * want.away) / 100) * 100.0
        above = want.direction != UP
    low, high = (near, near + gap) if above else (near - gap, near)
    return Spread(want.direction, low, high, "CE" if above else "PE")


def _open(
    chain: Chain, day: date, nifty: float, wants: tuple[Want, ...], s: Settings
) -> Trade | str:
    expiry = monthly_expiry(chain, day, s.min_days)
    if expiry is None:
        return "no expiry"
    spreads = tuple(build_spread(want, nifty, s) for want in wants)
    quantity = round(s.spread_size / spreads[0].gap)
    cost = charges = 0.0
    for want, spread in zip(wants, spreads):
        quotes = [chain.get((expiry, strike, spread.kind)) for strike, _ in spread.orders]
        if None in quotes or min(q.volume for q in quotes) < s.min_volume:
            return "options too thinly traded"
        low, high = quotes
        # The premium is about half the gap for a spread at Nifty's level and less
        # further out. Anything else means the last trades were at different times.
        least = 0.25 if want.away is None else 0.02
        if not least < abs(low.close - high.close) / spread.gap < 0.75:
            return "prices out of line"
        if (low.close > high.close) != (spread.kind == "CE"):
            return "prices out of line"
        cost += spread.value(low.close, high.close, spread.kind) * quantity
        for quote, (_, bought) in zip(quotes, spread.orders):
            cost += _slip(quote.close, nifty, s) * quantity
            charges += option_order_charges(quote.close, quantity, bought)
    strikes = [strike for spread in spreads for strike in (spread.low, spread.high)]
    payoffs = [sum(spread.at_expiry(x) for spread in spreads) for x in strikes]
    worst = min(payoffs)
    planned_loss = cost - worst * quantity
    if planned_loss > s.max_trade_loss:
        return "over the loss limit"
    best_profit = max(payoffs) * quantity - cost
    return Trade(
        wants, spreads, expiry, quantity, day, cost, planned_loss, best_profit, charges
    )


def _value(chain: Chain, trade: Trade) -> tuple[float, int] | None:
    """Rupee value of the open trade and the lowest volume behind it."""
    priced = [spread_price(chain, trade.expiry, spread) for spread in trade.spreads]
    if None in priced:
        return None
    return sum(value for value, _ in priced) * trade.quantity, min(v for _, v in priced)


def _close(
    trade: Trade, chain: Chain, value: float, volume: int, day: date, nifty: float,
    reason: str, s: Settings,
) -> Trade:
    charges = trade.entry_charges
    for spread in trade.spreads:
        for strike, bought in spread.orders:
            quote = find_quote(chain, trade.expiry, strike, spread.kind)
            price = quote.close if quote else 0.0
            value -= _slip(price, nifty, s) * trade.quantity
            charges += option_order_charges(price, trade.quantity, not bought)
    return replace(
        trade,
        closed=day,
        reason=reason,
        gross=value - trade.cost,
        charges=charges,
        thin_exit=volume < s.min_volume,
    )


def _latest(days: list[date], closes: dict[date, float], before: date) -> list[float]:
    end = bisect_left(days, before)
    return [closes[d] for d in days[max(0, end - HISTORY_DAYS):end]]


def run(
    days: list[date],
    load_chain: Callable[[date], Chain],
    nifty: dict[date, float],
    settings: Settings = Settings(),
    vix: dict[date, float] | None = None,
) -> Result:
    """`days` are the trading days to simulate; `nifty` and `vix` hold earlier closes too."""
    s, result = settings, Result(settings)
    vix = vix or {}
    index_days, vix_days = sorted(nifty), sorted(vix)
    trade: Trade | None = None
    realised, month, month_loss = 0.0, None, 0.0
    last_profit = 0.0  # of the open trade at the previous close

    def skip(reason: str) -> None:
        result.skipped[reason] = result.skipped.get(reason, 0) + 1

    for day in days:
        chain = load_chain(day)
        if not chain:
            continue
        if month != (day.year, day.month):
            month, month_loss = (day.year, day.month), 0.0

        # Only closes from before today decide what to do today.
        market = Market(
            _latest(index_days, nifty, day), _latest(vix_days, vix, day)
        )
        wants = s.rule(market)

        open_value = 0.0
        if trade:
            priced = _value(chain, trade)
            if priced is None:
                if (day - trade.expiry).days > 4:
                    raise RuntimeError(f"No closing price found for {trade}")
                skip("no price for the open trade")
                continue
            reason = ""
            if (trade.expiry - day).days <= s.exit_days:
                reason = "near expiry"
            elif s.follow_rule and wants is not None and wants != trade.wants:
                reason = "rule changed"
            elif s.take_profit and last_profit >= s.take_profit * trade.best_profit:
                reason = "took profit"
            if reason:
                level = nifty.get(day, market.closes[-1])
                done = _close(trade, chain, *priced, day, level, reason, s)
                result.trades.append(done)
                realised += done.net
                month_loss -= done.net
                trade = None
            else:
                last_profit = priced[0] - trade.cost
                open_value = last_profit - trade.entry_charges

        if not trade and wants and day in nifty:
            if month_loss >= s.max_month_loss:
                skip("monthly loss limit")
            else:
                opened = _open(chain, day, nifty[day], wants, s)
                if isinstance(opened, str):
                    skip(opened)
                else:
                    trade, last_profit = opened, 0.0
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
