"""python -m backtest download    fetch NSE's daily files (about half an hour the first time)
python -m backtest run         test the first rule and its variations
python -m backtest compare     test the second round of rules, 2015 to 2021 only
python -m backtest published   test methods published by well-known traders, same years
python -m backtest download-stocks    fetch NSE's daily share prices
python -m backtest stocks      test the stock rules, 2015 to 2021 only
python -m backtest intraday    test same-day stock trades, without the later years
python -m backtest paper       bring the pretend-money account up to date"""

import argparse
import csv
import json
import math
from bisect import bisect_right
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import replace
from datetime import date, datetime, timedelta, timezone
from functools import partial
from pathlib import Path

import numpy as np
import requests

from backtest import intraday, paper, stock_data
from backtest.engine import Result, Settings, Trade, run, summarise
from backtest.nse_data import CACHE_DIR, download, load_day
from backtest.rules import (
    DOWN, LUCK_BAR, MAX_FALL, MIN_TRADES, SECOND_ROUND, THIRD_LUCK_BAR, THIRD_ROUND, UP,
    Want, always, follow_trend,
)
from backtest.stock_engine import (
    StockResult, load_panel, luck_score, run_stocks, summarise_equity,
)
from backtest.stock_rules import MIN_TRADES as MIN_STOCK_TRADES
from backtest.stock_rules import STOCK_RULES, StockRule, hold_all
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


def _failures(trades: list[Trade], costly: list[Trade], luck_bar: float) -> list[str]:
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
        "may be luck": s.margin > 0 and s.average / (s.margin / 1.96) >= luck_bar,
    }
    return [name for name, passed in checks.items() if not passed]


def compare(start: date, end: date, rules: dict, luck_bar: float) -> None:
    """Judge a round of option rules, on the building years only."""
    days = cached_days(start, min(end, CHECK_FROM - timedelta(days=1)))
    if not days:
        raise SystemExit("No prices yet. Run: python -m backtest download")
    nifty = index_closes("^NSEI", start - timedelta(days=400))
    vix = index_closes("^INDIAVIX", start - timedelta(days=400))
    settings = [
        replace(NARROW, rule=rule, follow_rule=follow, **(other[0] if other else {}))
        for rule, follow, *other in rules.values()
    ]
    costly = [replace(s, slippage=0.01) for s in settings]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(_run, [(s, days, nifty, vix) for s in settings + costly]))
    print(f"{days[0]} to {days[-1]}\n{HEADER}   t  misses")
    for name, normal, dear in zip(rules, results, results[len(settings):]):
        s = summarise(normal.trades)
        score = s.average / (s.margin / 1.96) if s.margin else math.nan
        missed = ", ".join(_failures(normal.trades, dear.trades, luck_bar)) or "nothing: PASSED"
        print(f"{_row(name, normal.trades)}{score:>5.1f}  {missed}")
        if normal.skipped:
            print(f"{'':<4}days without a trade: {normal.skipped}")


def _nifty_on(days: list[date]) -> np.ndarray:
    """Nifty's close on each day, or the latest one on the few days Yahoo leaves blank."""
    index = index_closes("^NSEI", days[0] - timedelta(days=30))
    known = sorted(index)
    return np.array([index[known[bisect_right(known, d) - 1]] for d in days])


def update_paper(folder: Path) -> None:
    now = datetime.now(paper.INDIA)
    account = folder / "account.json"
    begun = now.date()
    if account.exists():
        begun = date.fromisoformat(json.loads(account.read_text())["starts_after"])
    days = [begun - paper.HISTORY + timedelta(days=n)
            for n in range((now.date() - begun + paper.HISTORY).days + 1)]
    results = download(days[0], days[-1], stock_data.download_day)
    if results.get("failed"):
        raise SystemExit(f"Could not download {results['failed']}. Run it again later.")
    panel = load_panel([d for d in days if stock_data.cache_path(d).exists()])
    done = paper.update(folder, panel, _nifty_on(panel.days), now)
    print(done.report)
    if done.problems:
        raise SystemExit("Problems found: " + " ".join(done.problems))


def compare_intraday() -> None:
    """Shows only the first years. The later ones stay unseen for one final check."""
    files = sorted(stock_data.CACHE_DIR.glob("*/*.csv.gz"))
    days = [date.fromisoformat(f.name[:10]) for f in files]
    if not days:
        raise SystemExit("No prices yet. Run: python -m backtest download-stocks")
    print(f"{'Rule':40}{'Trades':>7}{'No costs':>11}{'Net':>11}{'1st half':>11}"
          f"{'2nd half':>11}{'Worst fall':>11}{'Luck':>6}")
    for halves, names in (
        (intraday.OPENING_HALVES, intraday.OPENING_RULES),
        (intraday.HOURLY_HALVES, intraday.HOURLY_RULES),
    ):
        first, middle, end = halves
        panel = load_panel([d for d in days if first - timedelta(days=300) <= d < end])
        tested = [d for d in panel.days if d >= first]
        hourly = names is intraday.HOURLY_RULES
        if hourly:
            used = set()
            for d, day in enumerate(panel.days):
                if day >= first:
                    used.update(np.flatnonzero(intraday.eligible(panel, d)))
            symbols = [panel.names[c] for c in sorted(used)]
            with ThreadPoolExecutor(4) as pool:
                bars = dict(zip(symbols, pool.map(intraday.hourly_bars, symbols)))
            missing = [s for s in symbols if not bars[s]]
            print(f"Hourly prices for {len(symbols) - len(missing)} of {len(symbols)} "
                  f"stocks. Missing: {', '.join(missing) or 'none'}.")
            tested = [d for d in tested if any(d in b for b in bars.values())]
        print(f"{tested[0]} to {tested[-1]}, {len(tested)} days")
        for name in names:
            for n in intraday.POSITIONS:
                if hourly:
                    trades = intraday.hourly_trades(panel, bars, name, n, first, end)
                else:
                    trades = intraday.opening_trades(panel, name, n, first, end)
                s = intraday.summarise(trades, tested, n, middle)
                label = f"{name}, {n} stock{'s' if n > 1 else ''}"
                print(f"{label:40}{s.trades:7}{s.before_costs:11,.0f}{s.net:11,.0f}"
                      f"{s.halves[0]:11,.0f}{s.halves[1]:11,.0f}{s.max_fall:11,.0f}"
                      f"{s.luck:6.1f}  {'PASSED' if s.passed else 'failed'}")


def _stock_run(job: tuple) -> StockResult:
    panel, nifty, rule, start, end, options = job
    return run_stocks(panel, nifty, rule, start, end, **options)


def compare_stocks(start: date, end: date, final_check: bool) -> None:
    last = end if final_check else min(end, CHECK_FROM - timedelta(days=1))
    first_file = start - timedelta(days=365)
    files = sorted(stock_data.CACHE_DIR.glob("*/*.csv.gz"))
    days = [d for d in (date.fromisoformat(p.name[:10]) for p in files) if first_file <= d <= last]
    if not days:
        raise SystemExit("No prices yet. Run: python -m backtest download-stocks")
    panel = load_panel(days)
    nifty = _nifty_on(panel.days)
    building_end = min(last, CHECK_FROM - timedelta(days=1))

    def line(name: str, result: StockResult, extra: str = "") -> str:
        s = summarise_equity(result.days, result.equity, 100_000)
        return (
            f"{name:<38}{s.yearly:>8.1%}{s.max_fall:>10.1%}{len(result.closed):>8}"
            f"{result.costs:>10,.0f}  {extra}"
        )

    def nifty_over(result: StockResult) -> list[float]:
        inside = np.isin(panel.days, result.days)
        closes = nifty[inside]
        return [float(x) for x in closes / closes[0] * 100_000]

    jobs = [(panel, nifty, rule, start, building_end, {}) for rule in STOCK_RULES.values()]
    jobs += [(*job[:5], {"slippage": 0.003}) for job in jobs]
    everything = StockRule(hold_all, 50)
    jobs.append((panel, nifty, everything, start, building_end, {"capital": 10_000_000}))
    with ProcessPoolExecutor() as pool:
        *results, all_fifty = pool.map(_stock_run, jobs)
    count = len(STOCK_RULES)

    market = nifty_over(results[0])
    split = next(i for i, d in enumerate(results[0].days) if d >= HALVES)
    whole = summarise_equity(results[0].days, market, market[0])
    print(f"{start} to {building_end}, Rs 100,000 to start")
    print(f"{'':<38}{'yearly':>8}{'max fall':>10}{'sales':>8}{'costs Rs':>10}")
    print(f"{'Nifty 50, before dividends':<38}{whole.yearly:>8.1%}{whole.max_fall:>10.1%}")
    all_fifty.equity = [x / 100 for x in all_fifty.equity]
    all_fifty.costs /= 100
    print(line("All 50 stocks equally (for comparison)", all_fifty))
    shortlist = []
    for name, normal, dear in zip(STOCK_RULES, results, results[count:]):
        s = summarise_equity(normal.days, normal.equity, 100_000)
        mid = normal.equity[split - 1]
        halves = [
            (normal.equity[split - 1] / 100_000, market[split - 1] / market[0]),
            (normal.equity[-1] / mid, market[-1] / market[split - 1]),
        ]
        checks = {
            "few sales": len(normal.closed) >= MIN_STOCK_TRADES,
            "behind Nifty 2015-18": halves[0][0] > halves[0][1],
            "behind Nifty 2019-21": halves[1][0] > halves[1][1],
            "behind at 0.3% slippage": dear.equity[-1] / 100_000 > market[-1] / market[0],
            "deeper fall": s.max_fall <= whole.max_fall,
        }
        missed = [check for check, passed in checks.items() if not passed]
        score = luck_score(normal.days, normal.equity, market)
        if not missed:
            shortlist.append((score, name))
        print(line(name, normal, f"luck {score:>4.1f}  " + (", ".join(missed) or "SHORTLISTED")))
    if not shortlist:
        print("\nNo rule is shortlisted, so the later years stay unseen.")
        return
    best = max(shortlist)[1]
    print(f"\nBest shortlisted rule: {best}")
    if final_check and last >= CHECK_FROM:
        result = run_stocks(panel, nifty, STOCK_RULES[best], CHECK_FROM, last)
        later = nifty_over(result)
        s = summarise_equity(result.days, later, later[0])
        print(f"Final check, {CHECK_FROM} to {last}:")
        print(f"{'Nifty 50, before dividends':<38}{s.yearly:>8.1%}{s.max_fall:>10.1%}")
        print(line(best, result, f"luck {luck_score(result.days, result.equity, later):>4.1f}"))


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
    parser.add_argument("command", choices=[
        "download", "run", "compare", "published", "download-stocks",
        "stocks", "paper", "intraday",
    ])
    parser.add_argument("--start", type=date.fromisoformat, default=START)
    parser.add_argument("--end", type=date.fromisoformat, default=date.today())
    parser.add_argument("--final-check", action="store_true",
                        help="also show the years kept aside; for stocks, only for "
                             "the best shortlisted rule")
    parser.add_argument("--trades", type=Path, help="write the trades to this CSV file")
    parser.add_argument("--folder", type=Path, default=Path("market_cache/paper"),
                        help="where the pretend-money account is kept")
    args = parser.parse_args()
    if args.command in ("download", "download-stocks"):
        if args.command == "download":
            results = download(args.start, args.end)
        else:
            # The rules need a year of prices before their first trade.
            first = args.start - timedelta(days=365)
            results = download(first, args.end, stock_data.download_day)
        print({name: len(days) for name, days in results.items()})
        if results.get("failed"):
            raise SystemExit(f"Run it again to retry: {results['failed']}")
    elif args.command == "intraday":
        compare_intraday()
    elif args.command == "paper":
        update_paper(args.folder)
    elif args.command == "stocks":
        compare_stocks(args.start, args.end, args.final_check)
    elif args.command == "compare":
        compare(args.start, args.end, SECOND_ROUND, LUCK_BAR)
    elif args.command == "published":
        compare(args.start, args.end, THIRD_ROUND, THIRD_LUCK_BAR)
    else:
        report(args.start, args.end, args.final_check, args.trades)


if __name__ == "__main__":
    main()
