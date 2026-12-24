"""Tests buying or shorting large NSE stocks and closing the position the same day.

Each day starts with the same Rs 100,000, with no borrowed money, split equally between
the rule's positions. Stocks come from the 50 most traded over the past half year.

Two kinds of prices are used:
  - NSE's daily files give the opening and closing price from 2014. Trades open at the
    first and close at the last.
  - Yahoo's hourly prices start in January 2024. Trades open after the first hour or
    later, and close at 3:15 pm.
"""

import json
import math
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import requests

from backtest.charges import intraday_round_trip_charges
from backtest.stock_engine import Panel, most_traded
from backtest.stock_rules import HALF_YEAR, UNIVERSE

CAPITAL = 100_000
SLIPPAGE, HIGH_SLIPPAGE = 0.0005, 0.001  # lost on each order's price
GAP = 0.02
BARS = 7  # hourly bars from 9:15; the last one opens at 3:15 pm
INDIA = timezone(timedelta(hours=5, minutes=30))
HOURLY_DIR = Path("market_cache/yahoo_hourly")

# Fixed on 24 December 2026, before any of them was run. Nine ideas, each with 1 and
# with 3 stocks. +1 buys and -1 shorts.
OPENING_RULES = {
    "Buy after a gap down": ("gap", -1, 1),
    "Short after a gap up": ("gap", 1, -1),
    "Buy after a gap up": ("gap", 1, 1),
    "Short after a gap down": ("gap", -1, -1),
    "Buy yesterday's strongest": ("yesterday", 1, 1),
    "Buy yesterday's weakest": ("yesterday", -1, 1),
}
HOURLY_RULES = {
    "Follow the first hour": 1,
    "Bet against the first hour": -1,
    "First-hour range breakout": 0,
}
POSITIONS = (1, 3)
# Pass mark, also fixed beforehand. A rule must do all of this after costs:
#   1. make money in both halves: 2015-2018 and 2019-2021 for the daily files,
#      2024 and 2025 for the hourly prices
#   2. still make money when slippage is 0.1% instead of 0.05%
#   3. never fall more than Rs 22,500 from its peak
#   4. have a luck score of at least 2.8, the bar for 18 versions tried
# Only the passing rule with the highest luck score is then checked on the later years:
# 2022 onwards for the daily files, 2026 for the hourly prices.
MAX_FALL = 22_500
LUCK_BAR = 2.8
OPENING_HALVES = (date(2015, 1, 1), date(2019, 1, 1), date(2022, 1, 1))
HOURLY_HALVES = (date(2024, 1, 1), date(2025, 1, 1), date(2026, 1, 1))


@dataclass(frozen=True)
class Trade:
    day: date
    name: str
    side: int
    entry: float
    exit: float


def eligible(panel: Panel, d: int) -> np.ndarray:
    """The most traded stocks, knowing only the days before `d`."""
    return most_traded(panel.turnover[max(0, d - HALF_YEAR):d], UNIVERSE)


def opening_trades(panel: Panel, name: str, positions: int, start: date, end: date) -> list[Trade]:
    signal, sign, side = OPENING_RULES[name]
    trades = []
    for d, day in enumerate(panel.days):
        if not start <= day < end or d == 0:
            continue
        with np.errstate(invalid="ignore"):
            if signal == "gap":
                # Zero on the day of a split, so those days aren't read as gaps.
                move = panel.open[d] / panel.split[d] / panel.growth[d - 1] - 1
            else:
                move = panel.close[d - 1] / panel.open[d - 1] - 1
            score = np.where(eligible(panel, d), move * sign, np.nan)
            score[~(score >= (GAP if signal == "gap" else 0))] = np.nan
        score[np.isnan(panel.open[d]) | np.isnan(panel.close[d])] = np.nan
        for c in np.argsort(-score, kind="stable")[:positions]:
            if not np.isnan(score[c]):
                trades.append(Trade(day, panel.names[c], side, panel.open[d, c], panel.close[d, c]))
    return trades


def hourly_trades(
    panel: Panel, bars: dict[str, dict[date, np.ndarray]], name: str, positions: int,
    start: date, end: date,
) -> list[Trade]:
    """`bars` holds, for each stock and day, rows of open, high, low and close."""
    trades = []
    for d, day in enumerate(panel.days):
        if not start <= day < end or d == 0:
            continue
        today = {
            panel.names[c]: bars[panel.names[c]][day]
            for c in np.flatnonzero(eligible(panel, d))
            if day in bars.get(panel.names[c], {})
        }
        side = HOURLY_RULES[name]
        if side:
            moves = {n: b[0, 3] / b[0, 0] - 1 for n, b in today.items()}
            for n in sorted(moves, key=lambda n: (-abs(moves[n]), n))[:positions]:
                if moves[n]:
                    way = side * (1 if moves[n] > 0 else -1)
                    trades.append(Trade(day, n, way, today[n][1, 0], today[n][-1, 0]))
            continue
        # Breakout: an hour closes outside the first hour's range. Trade at the next
        # hour's opening price, strongest breakouts first, and none after 2:15 pm.
        held: set[str] = set()
        for hour in range(1, BARS - 2):
            found = []
            for n, b in today.items():
                close, high, low = b[hour, 3], b[0, 1], b[0, 2]
                if n not in held and close > high:
                    found.append((close / high - 1, n, 1))
                elif n not in held and close < low:
                    found.append((low / close - 1, n, -1))
            for _, n, way in sorted(found, reverse=True)[:positions - len(held)]:
                held.add(n)
                trades.append(Trade(day, n, way, today[n][hour + 1, 0], today[n][-1, 0]))
    return trades


def profit(trade: Trade, positions: int, slippage: float = SLIPPAGE, costs: bool = True) -> float:
    shares = math.floor(CAPITAL / positions / trade.entry)
    opened, closed = shares * trade.entry, shares * trade.exit
    gain = trade.side * (closed - opened)
    if not costs or not shares:
        return gain
    bought, sold = (opened, closed) if trade.side > 0 else (closed, opened)
    return gain - (opened + closed) * slippage - intraday_round_trip_charges(bought, sold)


@dataclass(frozen=True)
class Summary:
    trades: int
    before_costs: float
    halves: tuple[float, float]
    high_slippage: float
    max_fall: float
    luck: float

    @property
    def net(self) -> float:
        return sum(self.halves)

    @property
    def passed(self) -> bool:
        return (min(self.halves) > 0 and self.high_slippage > 0
                and self.max_fall <= MAX_FALL and self.luck >= LUCK_BAR)


def summarise(trades: list[Trade], days: list[date], positions: int, middle: date) -> Summary:
    """`days` are all the trading days tested, including those without a trade."""
    index = {day: i for i, day in enumerate(days)}
    daily = np.zeros(len(days))
    for t in trades:
        daily[index[t.day]] += profit(t, positions)
    total = np.concatenate([[0], np.cumsum(daily)])
    split = sum(day < middle for day in days)
    spread = daily.std(ddof=1)
    return Summary(
        len(trades),
        sum(profit(t, positions, costs=False) for t in trades),
        (float(daily[:split].sum()), float(daily[split:].sum())),
        sum(profit(t, positions, HIGH_SLIPPAGE) for t in trades),
        float((np.maximum.accumulate(total) - total).max()),
        float(daily.mean() / spread * math.sqrt(len(days))) if spread else 0.0,
    )


def hourly_bars(symbol: str) -> dict[date, np.ndarray]:
    """Yahoo's hourly prices by day, for days with all seven bars. Saved on disk."""
    path = HOURLY_DIR / f"{symbol}.json"
    if not path.exists():
        # Yahoo refuses 730 days for a stock listed more recently.
        for attempt, length in enumerate(("730d", "2y", "2y")):
            reply = requests.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}.NS",
                params={"interval": "60m", "range": length},
                headers={"User-Agent": "Mozilla/5.0"}, timeout=30,
            )
            if reply.status_code in (200, 404):
                break
            time.sleep(attempt + 1)
        else:
            reply.raise_for_status()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(reply.text if reply.status_code == 200 else "{}")
    result = (json.loads(path.read_text()).get("chart") or {}).get("result")
    if not result or not result[0].get("timestamp"):
        return {}
    quote = result[0]["indicators"]["quote"][0]
    by_day: dict[date, dict[int, list]] = {}
    for i, stamp in enumerate(result[0]["timestamp"]):
        when = datetime.fromtimestamp(stamp, INDIA)
        bar = [quote[k][i] for k in ("open", "high", "low", "close")]
        slot, extra = divmod(when.hour * 60 + when.minute - (9 * 60 + 15), 60)
        if extra == 0 and 0 <= slot < BARS and all(bar):
            by_day.setdefault(when.date(), {})[slot] = bar
    return {day: np.array([b[i] for i in range(BARS)]) for day, b in by_day.items() if len(b) == BARS}
