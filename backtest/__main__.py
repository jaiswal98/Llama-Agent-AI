"""python -m backtest download    fetch NSE's daily files (about half an hour the first time)
python -m backtest run         test the first rule and its variations
python -m backtest compare     test the second round of rules, 2015 to 2021 only"""

import argparse
import csv
import math
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from functools import partial
from pathlib import Path

import requests

from backtest.engine import Result, Settings, Trade, run, summarise
from backtest.nse_data import CACHE_DIR, download, load_day
from backtest.rules import (
    DOWN, LUCK_BAR, MAX_FALL, MIN_TRADES, SECOND_ROUND, UP, Want, always, follow_trend,
)
from market_data import YahooPriceSource, parse_yahoo_chart

START = date(2015, 1, 1)
CHECK_FROM = date(2022, 1, 1)  # these years were kept aside for one final check

BASE = Settings()
NO_COSTS = replace(BASE, slippage=0, min_slippage=0)
VARIATIONS = {
    "Base rules": BASE,
    "Trend over 20 days": replace(BASE, rule=partial(follow_trend, days=20)),
    "Trend over 100 days": replace(BASE, rule=partial(follow_trend, days=100)),
    "Trend over 200 days": replace(BASE, rule=partial(follow_trend, days=200)),
    "Twice as wide (1.6%)": replace(BASE, width=0.016),
    "Close 14 days before expiry": replace(BASE, exit_days=14),
    "Slippage of 1%": replace(BASE, slippage=0.01),
    "Always bet on a rise": replace(BASE, rule=partial(always, wants=(Want(UP),))),
    "Always bet on a fall": replace(BASE, rule=partial(always, wants=(Want(DOWN),))),
}


# Half the width, so that spreads sold away from Nifty also stay under the loss limit.
NARROW = replace(BASE, width=0.004, spread_size=6_500)
HALVES = date(2019, 1, 1)


def index_closes(symbol: str, start: date) -> dict[date, float]:
    begin = datetime(start.year, start.month, start.day, tzinfo=timezone.utc)
    now = datetime.now(timezone.utc)
    response = requests.get(
        YahooPriceSource.url + symbol.replace("^", "%5E"),
        params={
            "period1": int(begin.timestamp()),
            "period2": int(now.timestamp()),
            "interval": "1d",
        },
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=30,
    )
    response.raise_for_status()
    history = parse_yahoo_chart(symbol, response.json(), now)
    return dict(zip(history.dates, history.closes))


def cached_days(start: date, end: date) -> list[date]:
    days = (date.fromisoformat(p.name[:10]) for p in CACHE_DIR.glob("*/*.csv.gz"))
    return sorted(d for d in days if start <= d <= end)


def _run(job: tuple) -> Result:
    settings, days, nifty, vix = job
    return run(days, load_day, nifty, settings, vix)


def _row(name: str, trades: list, before_charges: bool = False) -> str:
    if before_charges:
        trades = [replace(t, charges=0) for t in trades]
    s = summarise(trades)
    if not s.trades:
        return f"{name:<32} no trades"
    return (
        f"{name:<32}{s.trades:>7}{s.wins / s.trades:>7.0%}{s.net:>12,.0f}"
        f"{s.average:>10,.0f}{s.margin:>9,.0f}{s.worst:>10,.0f}{s.max_fall:>11,.0f}"
    )


HEADER = (
    f"{'':<32}{'trades':>7}{'won':>7}{'net Rs':>12}{'average':>10}{'+/-':>9}"
    f"{'worst':>10}{'max fall':>11}"
)


def _describe(trade: Trade) -> str:
    return " + ".join(
        f"{'buy' if bought else 'sell'} {strike:.0f} {spread.kind}"
        for spread in trade.spreads for strike, bought in spread.orders
    )


def _failures(trades: list[Trade], costly: list[Trade]) -> list[str]:
    """The parts of the pass mark in rules.py that a rule misses."""
    s = summarise(trades)
    early = sum(t.net for t in trades if t.opened < HALVES)
    late = sum(t.net for t in trades if t.opened >= HALVES)
    checks = {
        "few trades": s.trades >= MIN_TRADES,
        "loss 2015-18": early > 0,
        "loss 2019-21": late > 0,
        "loss at 1% slippage": sum(t.net for t in costly) > 0,
        "deep fall": s.max_fall <= MAX_FALL,
        "may be luck": s.margin > 0 and s.average / (s.margin / 1.96) >= LUCK_BAR,
    }
    return [name for name, passed in checks.items() if not passed]


def compare(start: date, end: date) -> None:
    """Judge the second round of rules, on the building years only."""
    days = cached_days(start, min(end, CHECK_FROM - timedelta(days=1)))
    if not days:
        raise SystemExit("No prices yet. Run: python -m backtest download")
    nifty = index_closes("^NSEI", start - timedelta(days=400))
    vix = index_closes("^INDIAVIX", start - timedelta(days=400))
    settings = [
        replace(NARROW, rule=rule, follow_rule=follow) for rule, follow in SECOND_ROUND.values()
    ]
    costly = [replace(s, slippage=0.01) for s in settings]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(_run, [(s, days, nifty, vix) for s in settings + costly]))
    print(f"{days[0]} to {days[-1]}\n{HEADER}   t  misses")
    for name, normal, dear in zip(SECOND_ROUND, results, results[len(settings):]):
        s = summarise(normal.trades)
        score = s.average / (s.margin / 1.96) if s.margin else math.nan
        missed = ", ".join(_failures(normal.trades, dear.trades)) or "nothing: PASSED"
        print(f"{_row(name, normal.trades)}{score:>5.1f}  {missed}")
        if normal.skipped:
            print(f"{'':<4}days without a trade: {normal.skipped}")


def report(start: date, end: date, include_check: bool, trades_file: Path | None) -> None:
    days = cached_days(start, end)
    if not days:
        raise SystemExit("No prices yet. Run: python -m backtest download")
    nifty = index_closes("^NSEI", start - timedelta(days=400))
    names = [*VARIATIONS, "Base rules, no costs"]
    settings = [*VARIATIONS.values(), NO_COSTS]
    with ProcessPoolExecutor() as pool:
        results = dict(zip(names, pool.map(_run, [(s, days, nifty, None) for s in settings])))

    periods = [("Building years", start, min(CHECK_FROM - timedelta(days=1), end))]
    if include_check:
        periods.append(("Years kept aside", CHECK_FROM, end))
    for title, first, last in periods:
        print(f"\n{title}: {first} to {last}\n{HEADER}")
        for name, result in results.items():
            trades = [t for t in result.trades if first <= t.opened <= last]
            print(_row(name, trades, before_charges="no costs" in name))
        inside = [d for d in sorted(nifty) if first <= d <= last]
        change = nifty[inside[-1]] / nifty[inside[0]] - 1
        print(f"Nifty itself changed {change:+.0%}, before dividends.")

    base = results["Base rules"]
    shown = [t for t in base.trades if include_check or t.opened < CHECK_FROM]
    print("\nBase rules, net Rs by year opened:")
    for year in sorted({t.opened.year for t in shown}):
        nets = [t.net for t in shown if t.opened.year == year]
        print(f"  {year}: {sum(nets):>10,.0f}  ({len(nets)} trades)")
    print("Closed because:", dict(Counter(t.reason for t in shown)))
    print("Closed when thinly traded:", sum(t.thin_exit for t in shown))
    print("Days without a new trade (all years):", base.skipped)
    if trades_file:
        with open(trades_file, "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(
                "opened closed expiry spreads quantity "
                "planned_loss gross charges net reason".split()
            )
            for t in shown:
                writer.writerow([
                    t.opened, t.closed, t.expiry, _describe(t), t.quantity, round(t.planned_loss), round(t.gross), round(t.charges),
                    round(t.net), t.reason,
                ])


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m backtest", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["download", "run", "compare"])
    parser.add_argument("--start", type=date.fromisoformat, default=START)
    parser.add_argument("--end", type=date.fromisoformat, default=date.today())
    parser.add_argument("--final-check", action="store_true",
                        help="also show the years kept aside")
    parser.add_argument("--trades", type=Path, help="write the trades to this CSV file")
    args = parser.parse_args()
    if args.command == "download":
        results = download(args.start, args.end)
        print({name: len(days) for name, days in results.items()})
        if results.get("failed"):
            raise SystemExit(f"Run it again to retry: {results['failed']}")
    elif args.command == "compare":
        compare(args.start, args.end)
    else:
        report(args.start, args.end, args.final_check, args.trades)


if __name__ == "__main__":
    main()
