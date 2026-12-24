"""A pretend-money account that follows one stock rule from day to day.

After each close it writes down the orders for the next trading day, before that
day's prices exist. On the next run it fills them at the real opening price and checks
that they match what was written down. It places no real orders.
"""

import csv
import json
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from backtest.stock_engine import Panel, StockResult, choose, run_stocks, whole_shares
from backtest.stock_rules import STOCK_RULES

INDIA = ZoneInfo("Asia/Kolkata")
MARKET_OPENS = time(9, 0)  # NSE's pre-open session, when opening prices are set
RULE_NAME = "Calmest past year, 10 stocks"
CAPITAL = 100_000
MAX_LOSS = 22_500  # the pilot's stop
HISTORY = timedelta(days=400)  # enough for a year of trading days
TEST_LENGTH = timedelta(days=91)


@dataclass
class Update:
    report: str
    problems: list[str]


def _next_weekday(day: date) -> date:
    day += timedelta(days=1)
    while day.weekday() > 4:
        day += timedelta(days=1)
    return day


def _run(panel: Panel, nifty: np.ndarray, after: date) -> StockResult:
    return run_stocks(
        panel, nifty, STOCK_RULES[RULE_NAME], after + timedelta(days=1), panel.days[-1],
        capital=CAPITAL, max_loss=MAX_LOSS,
    )


def _plan(panel: Panel, nifty: np.ndarray, result: StockResult, now: datetime) -> dict:
    """Orders for the next trading day. `wanted` is kept even when no review is due, in
    case a holiday moves the next trading day into a new month."""
    last = panel.days[-1]
    cash = result.cash if result.days else CAPITAL
    stop = bool(result.equity) and result.equity[-1] <= CAPITAL - MAX_LOSS
    review = not result.days or _next_weekday(last).month != last.month
    wanted = [] if stop else choose(
        panel, nifty, STOCK_RULES[RULE_NAME], len(panel.days), cash, result.units
    )
    price = panel.growth[-1] * panel.split[-1]
    slot = (cash + sum(n * panel.growth[-1, c] for c, n in result.units.items())) / 10
    plan = {
        "recorded_at": now.astimezone(INDIA).isoformat(timespec="seconds"),
        "wanted": [panel.names[c] for c in wanted],
        "review_due": review and not stop,
        "sell": [], "buy": [],
    }
    if plan["review_due"]:
        plan["sell"] = sorted(panel.names[c] for c in result.units if c not in wanted)
        plan["buy"] = [
            {"name": panel.names[c], "about_shares": whole_shares(slot, price[c]),
             "last_close": round(float(price[c]), 2)}
            for c in wanted if c not in result.units
        ]
    return plan


def _check(panel: Panel, result: StockResult, plans: dict) -> tuple[list[str], int]:
    """Problems found, and how many days had their orders written down in time."""
    problems, in_time = [], 0
    for day in result.days:
        before = panel.days[panel.days.index(day) - 1]
        plan = plans.get(before.isoformat())
        opens = datetime.combine(day, MARKET_OPENS, INDIA)
        if plan is None:
            problems.append(f"{day}: no orders were written down beforehand.")
            continue
        if datetime.fromisoformat(plan["recorded_at"]) >= opens:
            problems.append(f"{day}: the orders were written down after the market opened.")
            continue
        in_time += 1
        bought = {o.name for o in result.orders if o.day == day and o.is_buy}
        sold = {o.name for o in result.orders if o.day == day and not o.is_buy}
        if not bought <= set(plan["wanted"]) or sold & set(plan["wanted"]):
            problems.append(f"{day}: the orders filled don't match the ones written down.")
    return problems, in_time


def _read_equity(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    with open(path, newline="") as handle:
        return {row["day"]: float(row["account"]) for row in csv.DictReader(handle)}


def _write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def update(folder: Path, panel: Panel, nifty: np.ndarray, now: datetime) -> Update:
    """Bring the account in `folder` up to the panel's last day. Safe to repeat."""
    folder.mkdir(parents=True, exist_ok=True)
    account_file, equity_file = folder / "account.json", folder / "daily.csv"
    last = panel.days[-1]
    if account_file.exists():
        account = json.loads(account_file.read_text())
    elif now >= datetime.combine(_next_weekday(last), MARKET_OPENS, INDIA):
        # Orders for that day could no longer be written down before it opened.
        return Update(f"Not started: waiting for prices newer than {last}.", [])
    else:
        account = {"rule": RULE_NAME, "capital": CAPITAL, "starts_after": last.isoformat(),
                   "plans": {}}
    after, plans = date.fromisoformat(account["starts_after"]), account["plans"]

    result = _run(panel, nifty, after)
    problems, in_time = _check(panel, result, plans)
    values = {day.isoformat(): value for day, value in zip(result.days, result.equity)}
    for day, saved in _read_equity(equity_file).items():
        if abs(values.get(day, 0) - saved) > 0.02:
            problems.append(f"{day}: the account value changed from {saved:,.2f} after the event.")
            break

    # The first version written down stands, so a repeat run can't improve on it.
    plan = plans.setdefault(last.isoformat(), _plan(panel, nifty, result, now))
    account_file.write_text(json.dumps(account, indent=1) + "\n")

    base = nifty[panel.days.index(after)]
    index = [CAPITAL * nifty[panel.days.index(day)] / base for day in result.days]
    _write_csv(equity_file, ["day", "account", "same_money_in_nifty"], [
        [day, f"{value:.2f}", f"{other:.2f}"]
        for day, value, other in zip(result.days, result.equity, index)
    ])
    _write_csv(folder / "orders.csv", ["day", "order", "stock", "shares", "price", "costs"], [
        [o.day, "buy" if o.is_buy else "sell", o.name, f"{o.shares:g}", f"{o.price:.2f}",
         f"{o.cost:.2f}"] for o in result.orders
    ])
    report = _report(panel, result, index, plan, problems, in_time, after)
    (folder / "README.md").write_text(report)
    return Update(report, problems)


def _report(
    panel: Panel, result: StockResult, index: list[float], plan: dict,
    problems: list[str], in_time: int, after: date,
) -> str:
    last = panel.days[-1]
    lines = ["# Paper trading account", "", "Pretend money only. No real orders are placed.", ""]
    if result.stopped or (result.equity and result.equity[-1] <= CAPITAL - MAX_LOSS):
        lines += [f"**STOPPED: the account has lost Rs {MAX_LOSS:,} or more. No new orders.**", ""]
    if result.days:
        value, other = result.equity[-1], index[-1]
        lines += [
            f"| On {last} | Value | Change |", "| --- | --- | --- |",
            f"| Account | Rs {value:,.0f} | {value / CAPITAL - 1:+.1%} |",
            f"| Same money in Nifty 50 | Rs {other:,.0f} | {other / CAPITAL - 1:+.1%} |", "",
            f"Charges and slippage so far: Rs {result.costs:,.0f}. Dividends, tax and "
            "broker API fees are not included.", "",
        ]
    else:
        lines += [f"The account starts on the first trading day after {after}.", ""]
    lines += [
        f"- Rule: {RULE_NAME.lower()}, reviewed on the first trading day of each month",
        f"- Trading days so far: {len(result.days)}, with orders written down in time on {in_time}",
        f"- The three-month test runs until at least {after + TEST_LENGTH}", "",
        f"## Orders for the next trading day after {last}", "",
        f"Written down at {plan['recorded_at']}.", "",
    ]
    orders = [f"- Sell all {name}" for name in plan["sell"]]
    orders += [
        f"- Buy about {b['about_shares']} {b['name']} (last close Rs {b['last_close']:,.2f})"
        for b in plan["buy"]
    ]
    lines += orders or ["None."]
    if result.units:
        lines += ["", "## Holdings", "", "| Stock | Shares | Last close | Value |", "| --- | --- | --- | --- |"]
        for c in sorted(result.units, key=lambda c: panel.names[c]):
            value = result.units[c] * panel.growth[-1, c]
            shares = result.units[c] / panel.split[-1, c]
            lines.append(f"| {panel.names[c]} | {shares:g} | {value / shares:,.2f} | {value:,.0f} |")
        lines.append(f"| Cash | | | {result.cash:,.0f} |")
    lines += ["", "## Problems", ""] + ([f"- {p}" for p in problems] or ["None."])
    lines += ["", "Every order is in `orders.csv` and every day's value is in `daily.csv`.", ""]
    return "\n".join(lines)
