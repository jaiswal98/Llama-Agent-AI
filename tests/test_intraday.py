from datetime import date, timedelta

import numpy as np
import pytest

from backtest import intraday
from backtest.charges import intraday_round_trip_charges
from backtest.stock_engine import Panel

DAYS = [date(2025, 1, 1) + timedelta(days=n) for n in range(4)]
ALL = (date(2025, 1, 1), date(2026, 1, 1))


def make_panel():
    opens = np.array([[100.0, 100, 100]] * 4)
    closes = opens.copy()
    opens[2] = [95, 104, 50]  # 5% down, 4% up, and a split
    closes[2] = [97, 103, 50]
    return Panel(DAYS, ["A", "B", "C"], opens, closes, np.ones((4, 3)))


def test_gap_rules_pick_the_gap_and_ignore_splits():
    p = make_panel()
    trades = [t for t in intraday.opening_trades(p, "Buy after a gap down", 3, *ALL) if t.day == DAYS[2]]
    assert trades == [intraday.Trade(DAYS[2], "A", 1, 95, 97)]
    trades = [t for t in intraday.opening_trades(p, "Short after a gap up", 1, *ALL) if t.day == DAYS[2]]
    assert trades == [intraday.Trade(DAYS[2], "B", -1, 104, 103)]


def test_yesterdays_rules_use_only_the_day_before():
    trades = intraday.opening_trades(make_panel(), "Buy yesterday's strongest", 1, *ALL)
    assert [(t.day, t.name) for t in trades][-1] == (DAYS[3], "A")


def test_breakout_enters_the_hour_after_and_leaves_at_the_last_bar():
    bars = np.array([[100.0, 101, 99, 100]] * 7)
    bars[2, 3], bars[3, 0], bars[6, 0] = 102, 102.5, 105
    p = make_panel()
    trades = intraday.hourly_trades(p, {"A": {DAYS[1]: bars}}, "First-hour range breakout", 1, *ALL)
    assert trades == [intraday.Trade(DAYS[1], "A", 1, 102.5, 105)]


def test_first_hour_rules_trade_from_the_second_bar():
    bars = np.array([[100.0, 101, 99, 100]] * 7)
    bars[0, 3], bars[1, 0], bars[6, 0] = 98, 98, 96
    args = make_panel(), {"A": {DAYS[1]: bars}}
    assert intraday.hourly_trades(*args, "Follow the first hour", 1, *ALL)[0] == intraday.Trade(DAYS[1], "A", -1, 98, 96)
    assert intraday.hourly_trades(*args, "Bet against the first hour", 1, *ALL)[0].side == 1


def test_costs_and_profit():
    # Brokerage 20 + 20, fees 6.54, GST 18%, tax 25 and stamp duty 3.
    assert intraday_round_trip_charges(100_000, 100_000) == pytest.approx(82.9, abs=0.1)
    short = intraday.Trade(DAYS[0], "A", -1, 100, 98)
    assert intraday.profit(short, 1, costs=False) == 2000
    assert intraday.profit(short, 1) == pytest.approx(2000 - 99 - 82.7, abs=0.5)
    s = intraday.summarise([short], DAYS, 1, DAYS[1])
    assert s.trades == 1 and s.halves[1] == 0 and s.max_fall == 0 and not s.passed
