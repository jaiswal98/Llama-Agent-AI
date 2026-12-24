import json
from datetime import date, datetime, timedelta

import numpy as np
import pytest

from backtest import paper
from backtest.paper import CAPITAL, INDIA, update
from backtest.stock_engine import Panel


def trading_days(first, count):
    days, day = [], first
    while len(days) < count:
        if day.weekday() < 5:
            days.append(day)
        day += timedelta(days=1)
    return days


# 15 stocks; the first ones move least, so the rule should hold S0 to S9.
DAYS = trading_days(date(2025, 1, 1), 300)
WAVE = np.where(np.arange(300) % 2, 1, -1)[:, None] * np.linspace(0.001, 0.02, 15)
CLOSES = 100 * (1 + WAVE)


def panel(count, closes=CLOSES):
    c = closes[:count].copy()
    return Panel(DAYS[:count], [f"S{n}" for n in range(15)], c.copy(), c, np.ones_like(c))


def evening(day):
    return datetime(day.year, day.month, day.day, 20, 17, tzinfo=INDIA)


def step(folder, count, closes=CLOSES, now=None):
    p = panel(count, closes)
    return update(folder, p, np.arange(100.0, 100 + count), now or evening(DAYS[count - 1]))


def test_writes_orders_down_first_then_fills_them(tmp_path):
    first = step(tmp_path, 250)
    assert not first.problems and "- Buy about 99 S0 " in first.report
    assert (tmp_path / "orders.csv").read_text().count("\n") == 1  # only the header
    plan = json.loads((tmp_path / "account.json").read_text())["plans"][DAYS[249].isoformat()]
    assert sorted(plan["wanted"]) == sorted(f"S{n}" for n in range(10))

    second = step(tmp_path, 251)
    assert not second.problems
    orders = (tmp_path / "orders.csv").read_text().splitlines()[1:]
    assert len(orders) == 10 and all(o.startswith(f"{DAYS[250]},buy,") for o in orders)
    assert "written down in time on 1" in second.report


def test_running_daily_matches_one_long_run_and_repeats_change_nothing(tmp_path):
    for count in range(250, 300):
        assert not step(tmp_path, count).problems
    files = {p.name: p.read_text() for p in tmp_path.iterdir()}
    assert not step(tmp_path, 299, now=evening(DAYS[298]) + timedelta(hours=2)).problems
    assert files == {p.name: p.read_text() for p in tmp_path.iterdir()}
    result = paper._run(panel(299), np.ones(299), DAYS[249])
    last = files["daily.csv"].splitlines()[-1].split(",")
    assert last[0] == DAYS[298].isoformat()
    assert float(last[1]) == pytest.approx(result.equity[-1], abs=0.01)


def test_reports_a_missed_day_and_a_late_one(tmp_path):
    step(tmp_path, 250)
    assert step(tmp_path, 252).problems == [
        f"{DAYS[251]}: no orders were written down beforehand."
    ]
    other = tmp_path / "late"
    step(other, 250)
    step(other, 251, now=datetime.combine(DAYS[251], paper.MARKET_OPENS, INDIA))
    assert step(other, 252).problems == [
        f"{DAYS[251]}: the orders were written down after the market opened."
    ]


def test_reports_orders_that_differ_and_values_that_change(tmp_path):
    step(tmp_path, 250)
    account = json.loads((tmp_path / "account.json").read_text())
    account["plans"][DAYS[249].isoformat()]["wanted"][0] = "S14"
    (tmp_path / "account.json").write_text(json.dumps(account))
    assert any("don't match" in p for p in step(tmp_path, 251).problems)

    changed = CLOSES.copy()
    changed[250] *= 1.1
    problems = step(tmp_path, 252, changed).problems
    assert any("changed" in p and str(DAYS[250]) in p for p in problems)


def test_stops_after_the_loss_limit(tmp_path):
    crash = CLOSES.copy()
    crash[255:] *= 0.7
    # The fall comes during the day, so it isn't read as a split.
    for count in range(250, 300):
        p = panel(count, crash)
        if count > 255:
            p.open[255] = CLOSES[255]
            p.__post_init__()
        done = update(tmp_path, p, np.ones(count), evening(DAYS[count - 1]))
        assert not done.problems
    assert "STOPPED" in done.report
    orders = (tmp_path / "orders.csv").read_text().splitlines()[1:]
    assert {o.split(",")[0] for o in orders} == {DAYS[250].isoformat()}
    assert float((tmp_path / "daily.csv").read_text().splitlines()[-1].split(",")[1]) < CAPITAL * 0.775


def test_does_not_start_when_the_market_is_already_open(tmp_path):
    late = datetime.combine(DAYS[250], paper.MARKET_OPENS, INDIA)
    assert step(tmp_path, 250, now=late).report.startswith("Not started")
    assert not (tmp_path / "account.json").exists()
