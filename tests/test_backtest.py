import io
import math
import zipfile
from dataclasses import replace
from datetime import date, timedelta
from functools import partial
from statistics import NormalDist

import pytest

from backtest import nse_data
from backtest.charges import option_order_charges
from backtest.engine import (
    Settings, build_spread, find_quote, monthly_expiry, run, spread_price, summarise,
)
from backtest.nse_data import Quote, file_url, load_day, parse_bhavcopy
from backtest.rules import (
    DOWN, UP, Market, Want, always, breakout, buy_after_fall, normal_range,
    range_when_calm, expect_big_move, follow_trend,
    only_above_average, stay_in_range,
)

OLD = """INSTRUMENT,SYMBOL,EXPIRY_DT,STRIKE_PR,OPTION_TYP,OPEN,HIGH,LOW,CLOSE,SETTLE_PR,CONTRACTS,VAL_INLAKH,OPEN_INT,CHG_IN_OI,TIMESTAMP,
FUTIDX,NIFTY,30-Jan-2020,0,XX,1,1,1,12300,12300,5,1,1,1,15-JAN-2020,
OPTIDX,NIFTY,30-Jan-2020,12300,CE,150,170,140,155.5,155.5,2000,1,1,1,15-JAN-2020,
OPTIDX,BANKNIFTY,30-Jan-2020,32000,CE,1,1,1,310,310,20,1,1,1,15-JAN-2020,
"""
NEW = """FinInstrmTp,TckrSymb,XpryDt,StrkPric,OptnTp,ClsPric,TtlTradgVol
IDO,NIFTY,2027-01-25,25500.00,PE,410.25,0
IDO,NIFTYNXT50,2027-01-25,70000.00,PE,900,10
STO,RELIANCE,2027-01-25,1500.00,PE,20,10
"""


def test_reads_both_file_layouts():
    assert parse_bhavcopy(OLD) == {(date(2020, 1, 30), 12300.0, "CE"): Quote(155.5, 2000)}
    assert parse_bhavcopy(NEW) == {(date(2027, 1, 25), 25500.0, "PE"): Quote(410.25, 0)}


def test_file_urls_change_in_july_2024():
    assert file_url(date(2024, 7, 5)).endswith("DERIVATIVES/2024/JUL/fo05JUL2024bhav.csv.zip")
    assert file_url(date(2024, 7, 8)).endswith("BhavCopy_NSE_FO_0_0_0_20240708_F_0000.csv.zip")


class FakeResponse:
    def __init__(self, status, content=b""):
        self.status_code, self.content = status, content

    def raise_for_status(self):
        assert self.status_code == 200


def test_downloads_once_and_remembers_holidays(tmp_path, monkeypatch):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("day.csv", OLD)
    replies = [FakeResponse(200, archive.getvalue()), FakeResponse(404)]
    monkeypatch.setattr(nse_data.requests, "get", lambda *a, **k: replies.pop(0))
    day, holiday = date(2020, 1, 15), date(2020, 1, 26)
    assert nse_data.download_day(day, tmp_path) == "saved"
    assert nse_data.download_day(holiday, tmp_path) == "no file"
    assert nse_data.download_day(day, tmp_path) == "cached"
    assert nse_data.download_day(holiday, tmp_path) == "cached"
    assert load_day(day, tmp_path) == parse_bhavcopy(OLD)
    assert load_day(holiday, tmp_path) == {}


def test_charges_match_a_hand_calculation():
    # Rs 32,500 premium: 20 + 11.38475 + 0.0325 + 0.1625 = 31.57975, plus 18% GST
    assert option_order_charges(500, 65, True) == pytest.approx(37.264105 + 0.975)
    assert option_order_charges(500, 65, False) == pytest.approx(37.264105 + 48.75)


def test_monthly_expiry_skips_weekly_ones():
    day = date(2026, 1, 1)
    expiries = [date(2026, 1, 27), date(2026, 2, 3), date(2026, 2, 24), date(2026, 3, 30)]
    chain = {(e, 100.0, "CE"): Quote(1, 1) for e in expiries}
    assert monthly_expiry(chain, day, 25) == date(2026, 1, 27)
    assert monthly_expiry(chain, day, 27) == date(2026, 2, 24)
    assert monthly_expiry(chain, day, 200) is None


def test_finds_an_option_whose_expiry_moved():
    chain = {(date(2025, 9, 30), 100.0, "CE"): Quote(7, 1), (date(2025, 9, 23), 100.0, "CE"): Quote(3, 1)}
    assert find_quote(chain, date(2025, 9, 25), 100.0, "CE") == Quote(3, 1)
    assert find_quote(chain, date(2025, 10, 28), 100.0, "CE") is None


# A made-up market: Nifty jumps between levels, and options are priced with a
# normal distribution whose spread shrinks to nothing at expiry.
EXPIRY = date(2020, 3, 26)
NO_COSTS = Settings(
    rule=partial(follow_trend, days=2), slippage=0, min_slippage=0, max_trade_loss=1e9,
    min_volume=1,
)
ALWAYS_UP = partial(always, wants=(Want(UP),))


def market(levels, volume=10):
    start = date(2020, 2, 3)
    nifty = {start + timedelta(days=n): float(level) for n, level in enumerate(levels)}

    def chain(day):
        spread = 60 * math.sqrt(max((EXPIRY - day).days, 0.01))
        out = {}
        for strike in range(8500, 11550, 50):
            money = nifty[day] - strike
            z = NormalDist(0, spread)
            call = money * z.cdf(money) + spread**2 * z.pdf(money)
            out[EXPIRY, float(strike), "CE"] = Quote(call, volume)
            out[EXPIRY, float(strike), "PE"] = Quote(call - money, volume)
        return out

    return sorted(nifty), chain, nifty


def _spread(trade):
    (spread,) = trade.spreads
    return spread.direction, spread.low, spread.high, spread.kind


def test_trades_the_day_after_the_signal_and_closes_near_expiry():
    # Rises on day 1, so the first trade can only open on day 2.
    days, chain, nifty = market([10000, 10100] + [10200] * 60)
    result = run([d for d in days if d <= EXPIRY], chain, nifty, NO_COSTS)
    first = result.trades[0]
    assert first.opened == days[2]
    assert _spread(first) == (UP, 10200, 10300, "CE")


def test_profit_matches_the_option_prices():
    days, chain, nifty = market([10000, 10100, 10200] + [10400] * 60)
    s = replace(NO_COSTS, rule=ALWAYS_UP)
    trade = run([d for d in days if d <= EXPIRY], chain, nifty, s).trades[0]
    assert trade.reason == "near expiry"
    assert (EXPIRY - trade.closed).days == s.exit_days
    _, low, high, _ = _spread(trade)
    long_key, short_key = (EXPIRY, low, "CE"), (EXPIRY, high, "CE")
    opened, closed = chain(trade.opened), chain(trade.closed)
    paid = opened[long_key].close - opened[short_key].close
    got = closed[long_key].close - closed[short_key].close
    assert trade.gross == pytest.approx((got - paid) * trade.quantity)


def test_flips_when_the_trend_changes():
    days, chain, nifty = market([10000, 10100, 10200, 10300, 9800, 9700, 9700])
    trades = run(days, chain, nifty, replace(NO_COSTS, min_days=0)).trades
    assert trades[0].reason == "rule changed"
    assert trades[0].closed == days[5]  # Nifty fell on day 4


def test_direction_ignores_the_close_it_trades_at():
    for traded_at in (9500, 10900):
        days, chain, nifty = market([10000, 10100, 10200, traded_at, 9000, 8900])
        trade = run(days, chain, nifty, replace(NO_COSTS, rule=partial(follow_trend, days=3), min_days=0)).trades[0]
        assert (trade.opened, trade.spreads[0].direction) == (days[3], UP)


def test_a_stale_deep_option_does_not_create_profit():
    days, chain, nifty = market([10000, 10100, 10200] + [10900] * 60)
    s = replace(NO_COSTS, rule=ALWAYS_UP)
    days = [d for d in days if d <= EXPIRY]
    good = run(days, chain, nifty, s).trades[0]

    def stale(day):
        # The sold call last traded hours earlier, far below its real price.
        key = (EXPIRY, good.spreads[0].high, "CE")
        return {**chain(day), key: Quote(200, 1)} if day == good.closed else chain(day)

    bad = run(days, stale, nifty, s).trades[0]
    assert bad.gross == pytest.approx(good.gross, abs=300)
    assert bad.gross + bad.planned_loss <= 100 * bad.quantity


def test_loss_never_exceeds_the_price_paid_plus_costs():
    days, chain, nifty = market([10000, 10100, 10200] + [9000] * 60)
    s = replace(NO_COSTS, rule=ALWAYS_UP, slippage=0.003, min_slippage=0.00005)
    trade = run([d for d in days if d <= EXPIRY], chain, nifty, s).trades[0]
    # The last two orders can still cost a little slippage on worthless options.
    assert -trade.planned_loss - 1.0 * trade.quantity <= trade.gross < 0


def test_limits_and_untraded_options_block_new_trades():
    days, chain, nifty = market([10000, 10100, 10200, 10200])
    small = run(days, chain, nifty, replace(NO_COSTS, max_trade_loss=1))
    assert not small.trades and small.skipped == {"over the loss limit": 2}
    days, chain, nifty = market([10000, 10100, 10200, 10200], volume=0)
    assert run(days, chain, nifty, NO_COSTS).skipped == {"options too thinly traded": 2}


def test_monthly_loss_limit_stops_new_trades():
    days, chain, nifty = market([10000, 10100, 10200, 10200, 9800, 9700, 9700, 9700])
    s = replace(NO_COSTS, min_days=0, max_month_loss=1)
    result = run(days, chain, nifty, s)
    assert len(result.trades) == 1
    assert result.skipped["monthly loss limit"] >= 2


def test_summary():
    days, chain, nifty = market([10000, 10100, 10200, 10200, 9800, 9700, 9700])
    trade = run(days, chain, nifty, replace(NO_COSTS, min_days=0)).trades[0]
    trades = [replace(trade, gross=g, charges=0) for g in (100, -300, -100, 500)]
    s = summarise(trades)
    assert (s.trades, s.wins, s.net, s.worst, s.max_fall) == (4, 2, 200, -300, 400)
    assert summarise([]).trades == 0


def test_builds_each_kind_of_spread():
    s = Settings(width=0.01)
    built = [
        build_spread(want, 10000, s)
        for want in (Want(UP), Want(DOWN), Want(UP, 0.02), Want(DOWN, 0.02))
    ]
    assert [(b.low, b.high, b.kind) for b in built] == [
        (10000, 10100, "CE"), (9900, 10000, "PE"), (9700, 9800, "PE"), (10200, 10300, "CE"),
    ]
    # Buying one option and selling the other, whichever way round it is built.
    assert [[bought for _, bought in b.orders] for b in built] == [
        [True, False], [False, True], [True, False], [False, True],
    ]
    # Sold spreads win when Nifty stays put; both kinds lose if it moves against them.
    assert [b.at_expiry(10000) for b in built] == [0, 0, 100, 100]
    assert [b.at_expiry(9000) for b in built] == [0, 100, 0, 100]


def test_call_and_put_versions_are_worth_the_same():
    days, chain, _ = market([10000])
    prices = chain(days[0])
    for direction in (UP, DOWN):
        spread = build_spread(Want(direction, 0.02), 10000, NO_COSTS)
        values = [
            spread.value(prices[EXPIRY, spread.low, k].close, prices[EXPIRY, spread.high, k].close, k)
            for k in ("CE", "PE")
        ]
        assert values[0] == pytest.approx(values[1])
        assert spread_price(prices, EXPIRY, spread)[0] == pytest.approx(values[0])


@pytest.mark.parametrize("end, wins", [(10000, True), (9000, False), (11000, False)])
def test_range_trade_wins_only_if_nifty_stays_put(end, wins):
    days, chain, nifty = market([10000, 10000, 10000] + [end] * 60)
    s = replace(NO_COSTS, rule=partial(stay_in_range, away=0.03), follow_rule=False, exit_days=0)
    trade = run([d for d in days if d <= EXPIRY], chain, nifty, s).trades[0]
    credit = 100 * trade.quantity - trade.planned_loss
    expected = credit if wins else -trade.planned_loss
    assert 0 < credit < 100 * trade.quantity
    assert trade.gross == pytest.approx(expected, abs=20)


def test_big_move_trade_loses_at_most_what_was_planned():
    days, chain, nifty = market([10000] * 70)
    s = replace(NO_COSTS, rule=partial(always, wants=(Want(UP), Want(DOWN))), exit_days=0)
    trade = run([d for d in days if d <= EXPIRY], chain, nifty, s).trades[0]
    assert -trade.planned_loss - 1 <= trade.gross < 0


def test_a_sold_spread_is_charged_on_all_four_orders():
    days, chain, nifty = market([10000] * 70)
    s = replace(NO_COSTS, rule=partial(always, wants=(Want(UP, 0.02),)))
    trade = run([d for d in days if d <= EXPIRY], chain, nifty, s).trades[0]
    assert trade.charges > 4 * 20 * 1.18


def test_rules():
    flat, rising, fallen = [100.0] * 250, [float(n) for n in range(1, 251)], [100.0] * 249 + [96.0]
    calm, tense = [20.0] * 249 + [10.0], [20.0] * 249 + [40.0]
    assert follow_trend(Market(rising, []), 50) == (Want(UP),)
    assert follow_trend(Market(fallen, []), 50, 0.02) == (Want(DOWN, 0.02),)
    assert follow_trend(Market(rising[:49], []), 50) is None
    assert only_above_average(Market(fallen, []), 200) == ()
    assert buy_after_fall(Market(fallen, []), 0.03) == (Want(UP),)
    assert buy_after_fall(Market(flat, []), 0.03) == ()
    both = (Want(UP, 0.03), Want(DOWN, 0.03))
    assert stay_in_range(Market(flat, tense), 0.03, only_high_vix=True) == both
    assert stay_in_range(Market(flat, calm), 0.03, only_high_vix=True) == ()
    assert expect_big_move(Market(flat, calm), 0.2) == (Want(UP), Want(DOWN))
    assert expect_big_move(Market(flat, tense), 0.2) == ()
    assert expect_big_move(Market(flat, []), 0.2) is None


def test_published_rules():
    calm, tense = Market([100.0], [14.0]), Market([100.0], [16.0])
    assert range_when_calm(calm, 0.015, 15) == (Want(UP, 0.015), Want(DOWN, 0.015))
    assert range_when_calm(tense, 0.015, 15) == ()
    up, down = normal_range(tense)
    assert (up.direction, down.direction) == (UP, DOWN)
    assert up.away == down.away == pytest.approx(0.16 * math.sqrt(45 / 365))

    flat = [100.0, 101.0] * 15
    assert breakout(Market(flat, []), 20, 10) == ()
    assert breakout(Market(flat[:20], []), 20, 10) is None
    assert breakout(Market([*flat, 102.0], []), 20, 10) == (Want(UP),)
    assert breakout(Market([*flat, 102.0, 101.0], []), 20, 10) == (Want(UP),)
    # Under the 10-day low is an exit; under the 20-day low is a new trade downwards.
    rising = [100.0 + n for n in range(30)]
    assert breakout(Market([*rising, 115.0], []), 20, 10) == ()
    assert breakout(Market([*rising, 105.0], []), 20, 10) == (Want(DOWN),)


def test_takes_profit_the_day_after_reaching_the_target():
    days, chain, nifty = market([10000] * 70)
    days = [d for d in days if d <= EXPIRY]
    s = replace(
        NO_COSTS, rule=partial(stay_in_range, away=0.03), follow_rule=False, exit_days=0,
        take_profit=0.5,
    )
    trade = run(days, chain, nifty, s).trades[0]
    assert trade.reason == "took profit"

    def profit(day):
        prices = chain(day)
        worth = sum(spread_price(prices, EXPIRY, spread)[0] for spread in trade.spreads)
        return worth * trade.quantity - trade.cost

    reached = next(d for d in days if d >= trade.opened and profit(d) >= trade.best_profit / 2)
    assert trade.closed == reached + timedelta(days=1)
