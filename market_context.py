"""Finds symbols in a question and turns their prices into text."""

import logging
import os
import re
from dataclasses import dataclass

from indicators import ema, rsi, sma
from market_data import PriceDataError, PriceHistory, PriceSource, SymbolNotFound

logger = logging.getLogger(__name__)

MAX_SYMBOLS = 3

# Common names, matched in any case. Values are Yahoo Finance symbols.
ALIASES = {
    "BTC": "BTC-USD",
    "BITCOIN": "BTC-USD",
    "ETH": "ETH-USD",
    "ETHEREUM": "ETH-USD",
    "NIFTY": "^NSEI",
    "BANKNIFTY": "^NSEBANK",
    "SENSEX": "^BSESN",
    "SPX": "^GSPC",
    "EURUSD": "EURUSD=X",
    "GBPUSD": "GBPUSD=X",
    "USDINR": "USDINR=X",
}

# Capitalised words in trading questions that are not symbols. Write $WORD to
# ask about a ticker that is on this list.
NOT_SYMBOLS = set(
    """
    AI AM AN AND API ARE AS AT ATH ATL ATM ATR ADX BE BSE BUY BY CAN CAGR CCI CEO
    CFD CPI DCA DO DMA EMA EOD EPS ETF EU EUR EV FAQ FED FII FNO FOMC FOMO FOR
    FX GBP GDP HFT HODL HOLD HOW IF IN INR IPO IS IT ITM IV JPY LONG LTP MA MACD
    ME MFI MY NAV NFT NO NOT NOW NSE NYSE OBV OF OHLC OI OK ON OR OTC OTM PE PM PNL
    PCR POC PSAR QA RBI ROC ROE ROI RR RSI SEBI SEC SELL SHORT SIP SL SMA SMC SO
    STOP THE TO TP TV UK US USA USD USDT VIX VWAP VS WHAT WHY WMA YES YOLO YOY YTD
    """.split()
)

_DOLLAR = re.compile(r"(?<!\w)\$([A-Za-z][A-Za-z0-9&]*(?:[.\-][A-Za-z0-9]+)?)")
# Exchange suffixes (TCS.NS, BTC-USD), forex and futures (EURUSD=X), indices (^NSEI)
_QUALIFIED = re.compile(
    r"(?<![\w.^$])(\^[A-Z][A-Z0-9]*|[A-Z0-9&]+(?:\.[A-Z]{1,3}|-[A-Z]{1,4}|=[XF]))(?![\w-])"
)
_BARE = re.compile(r"(?<![\w.^$\-/])[A-Z][A-Z&]{1,11}(?![\w=\-/]|\.\w)")
_WORD = re.compile(r"(?<![\w.^$\-])[A-Za-z]+(?![\w=\-]|\.\w)")


def find_symbols(text: str) -> list[str]:
    found = []  # (position, symbol)

    for match in _DOLLAR.finditer(text):
        found.append((match.start(), _resolve(match[1].upper())))
    for match in _QUALIFIED.finditer(text):
        found.append((match.start(), match[1]))
    for match in _WORD.finditer(text):
        if match[0].upper() in ALIASES:
            found.append((match.start(), ALIASES[match[0].upper()]))

    # In a sentence typed in capitals, any word could look like a ticker.
    shouting = len(text.split()) > 1 and not re.search(r"[a-z]", text)
    if not shouting:
        for match in _BARE.finditer(text):
            if match[0] not in NOT_SYMBOLS:
                found.append((match.start(), _resolve(match[0])))

    return list(dict.fromkeys(symbol for _, symbol in sorted(found)))[:MAX_SYMBOLS]


def _resolve(ticker: str) -> str:
    if ticker in ALIASES:
        return ALIASES[ticker]
    if re.search(r"[.\-]", ticker):
        return ticker
    # Plain tickers are read as US stocks unless a suffix is set. This is a
    # guess: the project has not settled on a market yet. ".NS" means NSE India.
    return ticker + os.environ.get("DEFAULT_SYMBOL_SUFFIX", "")


@dataclass(frozen=True)
class MarketContext:
    prompt: str = ""  # added to the model's prompt
    note: str = ""  # shown to the user above the model's answer

    def add_to_reply(self, reply: str) -> str:
        # The model may misquote or leave out the figures, so the app always
        # shows the fetched ones itself.
        return f"{self.note}\n\n{reply.strip()}" if self.note else reply


def build_market_context(message: str, source: PriceSource) -> MarketContext:
    lines = []
    for symbol in find_symbols(message):
        try:
            lines.append(describe(source.daily_history(symbol), source.name))
        except SymbolNotFound:
            lines.append(f"{symbol}: no daily prices found on {source.name}.")
        except PriceDataError as exc:
            logger.warning("No prices for %s: %s", symbol, exc)
            lines.append(f"{symbol}: prices could not be fetched from {source.name}.")
    if not lines:
        return MarketContext()

    note = "\n".join(lines)
    prompt = (
        "Market data fetched for the next question:\n"
        f"{note}\n"
        "Use only these figures for prices and indicators, and give the date with any "
        "price. They are daily closes, not live quotes. If a figure is missing, say so "
        "and do not guess it.\n"
    )
    return MarketContext(prompt=prompt, note=note)


def describe(history: PriceHistory, source_name: str) -> str:
    closes = history.closes
    values = [(f"SMA{n}", sma(closes, n)) for n in (20, 50, 200)]
    values.append(("EMA20", ema(closes, 20)))
    parts = [f"{label} {_price(v)}" for label, v in values if v is not None]
    strength = rsi(closes, 14)
    if strength is not None:
        parts.append(f"RSI14 {strength:.1f}")

    price = f"{_price(closes[-1])} {history.currency}".strip()
    text = (
        f"{history.symbol}: last daily close {price} on "
        f"{history.dates[-1].isoformat()} ({source_name})."
    )
    if history.missing:
        text += f" The {history.missing.isoformat()} close is not available yet."
    return f"{text} {', '.join(parts)}." if parts else text


def _price(value: float) -> str:
    if abs(value) >= 10:
        return f"{value:,.2f}"
    return f"{value:.4f}" if abs(value) >= 1 else f"{value:.5g}"
