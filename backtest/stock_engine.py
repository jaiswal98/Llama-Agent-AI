"""Runs a stock rule day by day. It decides on one day's close and trades at the
next day's opening price."""

import csv
import gzip
import math
from dataclasses import dataclass, field
from datetime import date

import numpy as np

from backtest.charges import delivery_order_charges
from backtest.stock_data import cache_path
from backtest.stock_rules import HALF_YEAR, UNIVERSE, StockRule, above_average

# An opening price this far from the last close is read as a split, bonus issue or
# demerger, not as a real move. The holder is assumed to keep the full value. Real
# crashes can open 20% down, the daily limit for many shares, so the line is lower.
SPLIT_BELOW, SPLIT_ABOVE = 0.78, 1.25
# Demergers that the opening price doesn't show. Holders got shares in the parts, so
# the day's fall wasn't a loss.
DEMERGERS = {("ADANIENT", date(2015, 6, 3)), ("GRASIM", date(2017, 7, 19))}


@dataclass
class Panel:
    """Rows are trading days and columns are companies. NaN means not traded."""

    days: list[date]
    names: list[str]  # the latest symbol
    open: np.ndarray
    close: np.ndarray
    turnover: np.ndarray  # rupees traded, 0 when not in normal (EQ) trading
    split: np.ndarray = field(init=False)  # running product of split ratios
    growth: np.ndarray = field(init=False)  # closes adjusted for splits, gaps filled

    def __post_init__(self):
        ratio = np.ones_like(self.close)
        last = np.full(self.close.shape[1], np.nan)
        for d in range(len(self.days)):
            with np.errstate(invalid="ignore"):
                gap = self.open[d] / last
                jumped = (gap < SPLIT_BELOW) | (gap > SPLIT_ABOVE)
            ratio[d, jumped] = gap[jumped]
            for name, day in DEMERGERS:
                if day == self.days[d] and name in self.names:
                    c = self.names.index(name)
                    ratio[d, c] = self.close[d, c] / last[c]
            last = np.where(np.isnan(self.close[d]), last, self.close[d])
        self.split = np.cumprod(ratio, axis=0)
        self.growth = self.close / self.split
        for d in range(1, len(self.days)):
            missing = np.isnan(self.growth[d])
            self.growth[d, missing] = self.growth[d - 1, missing]

    def splits(self) -> list[tuple[date, str, float]]:
        before = np.vstack([np.ones((1, self.split.shape[1])), self.split[:-1]])
        ratios = self.split / before
        return [
            (self.days[d], self.names[c], float(ratios[d, c]))
            for d, c in zip(*np.nonzero(np.abs(ratios - 1) > 1e-9))
        ]


def load_panel(days: list[date], keep_rank: int = 120) -> Panel:
    """Load the companies that were ever among the `keep_rank` most traded in a day."""
    parent: dict[str, str] = {}

    def find(name: str) -> str:
        while parent.setdefault(name, name) != name:
            parent[name] = name = parent[parent[name]]
        return name

    loaded, large, latest = [], set(), {}
    for day in days:
        with gzip.open(cache_path(day), "rt", newline="") as handle:
            rows = list(csv.reader(handle))[1:]
        if not rows:
            continue  # a holiday
        loaded.append((day, rows))
        for symbol, _, isin, *_ in rows:
            # A new name keeps the ISIN code and a split keeps the name, so either
            # one links a company to its past.
            parent[find(symbol)] = find(isin)
            latest[symbol] = day
        top = sorted((r for r in rows if r[1] == "EQ"), key=lambda r: -float(r[5]))
        large.update(r[0] for r in top[:keep_rank])

    keys = sorted({find(symbol) for symbol in large})
    column = {key: i for i, key in enumerate(keys)}
    names = [""] * len(keys)
    for symbol in sorted(latest, key=latest.get):
        if find(symbol) in column:
            names[column[find(symbol)]] = symbol
    shape = len(loaded), len(keys)
    opens, closes, turnover = np.full(shape, np.nan), np.full(shape, np.nan), np.zeros(shape)
    for d, (_, rows) in enumerate(loaded):
        for symbol, series, _, open_, close, value in rows:
            c = column.get(find(symbol))
            if c is not None:
                opens[d, c], closes[d, c] = float(open_), float(close)
                if series == "EQ":
                    turnover[d, c] = float(value)
    opens[opens <= 0] = np.nan
    return Panel([day for day, _ in loaded], names, opens, closes, turnover)


@dataclass(frozen=True)
class Order:
    day: date
    name: str
    is_buy: bool
    shares: float
    price: float
    cost: float  # charges and slippage


@dataclass
class StockResult:
    days: list[date] = field(default_factory=list)
    equity: list[float] = field(default_factory=list)
    closed: list[tuple[date, str, float]] = field(default_factory=list)  # day, name, net Rs
    costs: float = 0.0  # charges and slippage
    traded: float = 0.0  # rupees bought and sold
    stuck: int = 0  # sales that had to wait because the share didn't trade
    orders: list[Order] = field(default_factory=list)
    cash: float = 0.0
    units: dict[int, float] = field(default_factory=dict)  # column -> split-adjusted shares
    stopped: date | None = None  # when the loss limit was reached


def most_traded(turnover: np.ndarray, count: int) -> np.ndarray:
    """Which companies are the most traded over the given days."""
    typical = np.median(turnover, axis=0)
    chosen = np.zeros(len(typical), dtype=bool)
    chosen[np.argsort(-typical, kind="stable")[:count]] = True
    return chosen & (typical > 0)


def choose(
    panel: Panel, nifty: np.ndarray, rule: StockRule, d: int, cash: float,
    units: dict[int, float], universe: int = UNIVERSE,
) -> list[int]:
    """The companies to hold, best first, knowing only the panel's first `d` days."""
    seen = panel.growth[:d]
    score = rule.score(seen, nifty[:d]).astype(float)
    score[~most_traded(panel.turnover[max(0, d - HALF_YEAR):d], universe)] = np.nan
    slot = (cash + sum(n * seen[-1, c] for c, n in units.items())) / rule.positions
    # Shares are bought whole, so one costing more than a slot is passed over.
    affordable = seen[-1] * panel.split[d - 1] <= slot
    affordable[list(units)] = True
    score[~affordable] = np.nan
    ranked = [int(c) for c in np.argsort(-score, kind="stable") if not np.isnan(score[c])]
    return ranked[:rule.positions]


def whole_shares(money: float, price: float) -> int:
    """How many shares `money` buys, leaving room for costs."""
    return max(math.floor(money * 0.995 / price - 25 / price), 0)


def run_stocks(
    panel: Panel, nifty: np.ndarray, rule: StockRule, start: date, end: date,
    capital: float = 100_000, slippage: float = 0.001, universe: int = UNIVERSE,
    max_loss: float | None = None,
) -> StockResult:
    """`nifty` holds a close for each of the panel's days. After a loss of `max_loss`
    rupees at a close, no more orders are placed."""
    result = StockResult()
    cash, units, paid = capital, {}, {}  # units are split-adjusted shares
    leaving: set[int] = set()
    entering: list[int] = []

    def fill(day: date, c: int, shares: float, price: float, is_buy: bool) -> float:
        """Cash that changes hands for an order at the opening price."""
        value = shares * price
        cost = value * slippage + delivery_order_charges(value, is_buy)
        result.costs += cost
        result.traded += value
        result.orders.append(Order(day, panel.names[c], is_buy, shares, price, cost))
        return value + cost if is_buy else value - cost

    for d, day in enumerate(panel.days):
        if not start <= day <= end or d == 0:
            continue
        if max_loss is not None and not result.stopped and result.equity:
            if result.equity[-1] <= capital - max_loss:
                result.stopped = result.days[-1]
        if result.stopped:
            leaving, entering = set(), []
        elif day.month != panel.days[d - 1].month or not result.days:
            wanted = choose(panel, nifty, rule, d, cash, units, universe)
            leaving = set(units) - set(wanted)
            entering = [c for c in wanted if c not in units]
        if rule.sell_below_average and units and not result.stopped:
            falling = ~above_average(panel.growth[:d])
            leaving |= {c for c in units if falling[c]}

        for c in sorted(leaving):
            if np.isnan(panel.open[d, c]):
                result.stuck += 1
                continue
            got = fill(day, c, units.pop(c) / panel.split[d, c], panel.open[d, c], False)
            cash += got
            result.closed.append((day, panel.names[c], got - paid.pop(c)))
            leaving = leaving - {c}

        if entering:
            held = sum(n * panel.growth[d - 1, c] for c, n in units.items())
            slot = (cash + held) / rule.positions
            for c in entering:
                price = panel.open[d, c]
                if np.isnan(price):
                    continue
                shares = whole_shares(min(slot, cash), price)
                if shares < 1:
                    continue
                spent = fill(day, c, shares, price, True)
                cash -= spent
                units[c], paid[c] = shares * panel.split[d, c], spent
            entering = []

        result.days.append(day)
        result.equity.append(cash + sum(n * panel.growth[d, c] for c, n in units.items()))
    result.cash, result.units = cash, units
    return result


@dataclass(frozen=True)
class StockSummary:
    yearly: float  # compound yearly return
    max_fall: float  # largest fall from a peak, as a share of the peak


def summarise_equity(days: list[date], equity: list[float], first: float) -> StockSummary:
    years = (days[-1] - days[0]).days / 365.25
    values = np.array([first, *equity])
    falls = 1 - values / np.maximum.accumulate(values)
    return StockSummary((values[-1] / first) ** (1 / years) - 1, float(falls.max()))


def luck_score(days: list[date], equity: list[float], nifty: list[float]) -> float:
    """How many standard errors the average monthly lead over Nifty is above zero."""
    ends = [i for i, day in enumerate(days) if i + 1 == len(days) or days[i + 1].month != day.month]
    mine, index = np.array(equity)[ends], np.array(nifty)[ends]
    lead = np.diff(mine) / mine[:-1] - np.diff(index) / index[:-1]
    if len(lead) < 2 or lead.std(ddof=1) == 0:
        return 0.0
    return float(lead.mean() / (lead.std(ddof=1) / math.sqrt(len(lead))))
