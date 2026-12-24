from datetime import date, timedelta

import numpy as np
import pytest

from backtest import stock_engine
from backtest.charges import delivery_order_charges
from backtest.nse_data import save_rows
from backtest.stock_data import FIELDS, cache_path, file_url, parse_bhavcopy
from backtest.stock_engine import (
    Panel, load_panel, luck_score, most_traded, run_stocks, summarise_equity,
)
from backtest.stock_rules import (
    StockRule, calm, dip_in_uptrend, half_year_momentum, momentum_in_rising_market,
    strong_and_above_average, year_momentum,
)

OLD = """SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,TOTALTRADES,ISIN,
TCS,EQ,1734,1,1,1741.05,1,3514.1,1,8798250473.7,31-MAY-2018,1,INE467B01029,
NIFTYBEES,EQ,100,1,1,101,1,1,1,5000,31-MAY-2018,1,INF204KB14I2,
TCS,GB,1,1,1,1,1,1,1,1,31-MAY-2018,1,INE467B01029,
"""
NEW = """TckrSymb,SctySrs,ISIN,OpnPric,ClsPric,TtlTrfVal
RELIANCE,EQ,INE002A01018,1337.00,1334.35,14479733719.25
"""


def test_reads_both_layouts_without_funds_or_bonds():
    assert parse_bhavcopy(OLD) == [["TCS", "EQ", "INE467B01029", 1734, 1741.05, 8798250473.7]]
    assert parse_bhavcopy(NEW) == [
        ["RELIANCE", "EQ", "INE002A01018", 1337, 1334.35, 14479733719.25]
    ]
    assert file_url(date(2020, 1, 15)).endswith("EQUITIES/2020/JAN/cm15JAN2020bhav.csv.zip")


def test_delivery_charges():
    # Rs 20,000: brokerage 20, exchange 0.614, SEBI 0.02, protection 0.02, plus 18% GST
    fees = (20 + 0.614 + 0.02 + 0.02) * 1.18
    assert delivery_order_charges(20_000, True) == pytest.approx(fees + 20 + 3)
    assert delivery_order_charges(20_000, False) == pytest.approx(fees + 20 * 1.18 + 20)
    assert delivery_order_charges(1_000, True) == pytest.approx((5 + 0.0327) * 1.18 + 1.15)


def make_panel(closes, opens=None, turnover=None, start=date(2020, 1, 1)):
    closes = np.array(closes, dtype=float)
    opens = closes.copy() if opens is None else np.array(opens, dtype=float)
    turnover = np.ones_like(closes) if turnover is None else np.array(turnover, dtype=float)
    days = [start + timedelta(days=n) for n in range(len(closes))]
    names = [f"S{c}" for c in range(closes.shape[1])]
    return Panel(days, names, opens, closes, turnover)


def test_a_split_is_not_a_loss_but_a_crash_is():
    panel = make_panel(
        closes=[[1000, 100], [1000, 100], [505, 60], [510, 61]],
        opens=[[1000, 100], [1000, 100], [500, 95], [505, 60]],
    )
    assert panel.growth[:, 0] == pytest.approx([1000, 1000, 1010, 1020])
    assert panel.growth[:, 1] == pytest.approx([100, 100, 60, 61])
    assert panel.splits() == [(panel.days[2], "S0", 0.5)]


def test_a_fall_to_the_daily_limit_is_real_and_a_listed_demerger_is_not(monkeypatch):
    panel = make_panel([[100], [80], [80]])
    assert panel.growth[:, 0].tolist() == [100, 80, 80]
    monkeypatch.setattr(stock_engine, "DEMERGERS", {("S0", date(2020, 1, 2))})
    assert make_panel([[100], [80], [84]]).growth[:, 0] == pytest.approx([100, 100, 105])


def test_links_a_company_through_a_new_name_and_a_new_code(tmp_path, monkeypatch):
    monkeypatch.setattr(stock_engine, "cache_path", lambda day: cache_path(day, tmp_path))
    days = [date(2020, 1, d) for d in (1, 2, 3, 4)]
    rows = [
        [["TATAGLOBAL", "EQ", "INE1", 10, 10, 900]],
        [["TATACONSUM", "EQ", "INE1", 11, 11, 900]],  # new name
        [],  # a holiday
        [["TATACONSUM", "EQ", "INE2", 12, 12, 900]],  # new code
    ]
    for day, day_rows in zip(days, rows):
        save_rows(FIELDS, day_rows, cache_path(day, tmp_path))
    panel = load_panel(days)
    assert panel.names == ["TATACONSUM"]
    assert panel.close[:, 0].tolist() == [10, 11, 12]


def test_universe_is_the_most_traded():
    turnover = np.array([[5, 9, 0, 1], [5, 9, 0, 1], [5, 0, 0, 1]])
    assert most_traded(turnover, 2).tolist() == [True, True, False, False]
    assert most_traded(turnover, 4).tolist() == [True, True, False, True]


def prefer_first(closes, nifty):
    return -np.arange(closes.shape[1], dtype=float)


def test_buys_at_the_open_and_accounts_for_every_rupee():
    panel = make_panel([[100, 50]] * 20 + [[110, 50]] * 20, start=date(2020, 1, 15))
    result = run_stocks(
        panel, np.ones(40), StockRule(prefer_first, 1), date(2020, 1, 20), date(2020, 2, 20),
        slippage=0,
    )
    shares = (100_000 * 0.995 - 25) // 100
    cost = delivery_order_charges(shares * 100, True)
    assert result.equity[0] == pytest.approx(100_000 - cost)
    assert result.equity[-1] == pytest.approx(100_000 - cost + shares * 10)
    assert result.costs == pytest.approx(cost)


def test_decisions_do_not_see_the_day_they_trade_on():
    seen = []

    def spy(closes, nifty):
        seen.append((len(closes), len(nifty)))
        return prefer_first(closes, nifty)

    panel = make_panel([[100, 50]] * 40, start=date(2020, 1, 15))
    run_stocks(panel, np.ones(40), StockRule(spy, 1), date(2020, 1, 20), date(2020, 2, 20))
    first_of_february = panel.days.index(date(2020, 2, 1))
    assert seen == [(5, 5), (first_of_february, first_of_february)]


def test_holding_through_a_split_changes_nothing():
    closes = [[100]] * 10 + [[20]] * 10
    panel = make_panel(closes)
    result = run_stocks(
        panel, np.ones(20), StockRule(prefer_first, 1), date(2020, 1, 3), date(2020, 1, 20)
    )
    assert result.equity[-1] == pytest.approx(result.equity[0])


def test_waits_to_sell_a_stock_that_stops_trading():
    def swap(closes, nifty):
        return np.array([0.0, 1.0]) if len(closes) > 25 else np.array([1.0, 0.0])

    closes = np.full((50, 2), 100.0)
    closes[30:35, 0] = np.nan  # not traded from 31 January to 4 February
    result = run_stocks(
        make_panel(closes), np.ones(50), StockRule(swap, 1), date(2020, 1, 10), date(2020, 2, 15)
    )
    assert result.stuck == 4
    assert [(day, name) for day, name, _ in result.closed] == [(date(2020, 2, 5), "S0")]


def test_sells_below_the_average_without_waiting_for_the_month():
    closes = [[100.0 + n / 10] for n in range(230)] + [[60.0]] * 10
    opens = [[c[0]] for c in closes]
    opens[230] = [120.0]  # the fall comes during the day, so it isn't read as a split
    panel = make_panel(closes, opens, start=date(2020, 1, 1))
    rule = StockRule(strong_and_above_average, 1, sell_below_average=True)
    result = run_stocks(panel, np.ones(240), rule, date(2020, 8, 1), date(2020, 8, 27))
    assert [day for day, _, _ in result.closed] == [panel.days[231]]


def test_scores():
    steady = np.linspace(100, 200, 240)
    jumpy = steady * np.where(np.arange(240) % 2, 1.05, 0.95)
    late = np.concatenate([np.full(200, 100.0), np.linspace(100, 300, 40)])
    closes = np.column_stack([steady, jumpy, late])
    flat = np.full(240, 1.0)
    assert np.argmax(half_year_momentum(closes, flat)) == 2
    assert year_momentum(closes, flat)[0] == pytest.approx(steady[-21] / steady[0] - 1)
    assert np.argmax(calm(closes, flat)) == 0
    assert np.isnan(momentum_in_rising_market(closes, flat)).all()
    assert not np.isnan(momentum_in_rising_market(closes, steady)).any()
    dipped = np.column_stack([steady, np.append(steady[:-1], 190)])
    assert np.argmax(dip_in_uptrend(dipped, flat)) == 1
    assert np.isnan(year_momentum(closes[:100], flat)).all()


def test_equity_summary_and_luck_score():
    days = [date(2020, 1, 1), date(2020, 7, 1), date(2021, 1, 1)]
    s = summarise_equity(days, [120, 90, 110], 100)
    assert s.yearly == pytest.approx(0.1, abs=0.001)
    assert s.max_fall == pytest.approx(0.25)
    days = [date(2020, m, 1) for m in range(1, 7)]
    assert luck_score(days, [100, 111, 120, 133, 143, 158], [100] * 6) > 2.6
    assert luck_score(days, [100] * 6, [100] * 6) == 0
