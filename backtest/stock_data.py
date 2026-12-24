"""Share prices from NSE's free daily cash-market files.

The files list every share that traded that day, including companies that were
later delisted, so the test isn't limited to today's survivors.
"""

import csv
import io
import os
from datetime import date
from pathlib import Path

from backtest.nse_data import BASE_URL, NEW_FORMAT_FROM, fetch_day

CACHE_DIR = Path(os.environ.get("NSE_STOCK_CACHE_DIR", "market_cache/nse_stocks"))
FIELDS = ["symbol", "series", "isin", "open", "close", "turnover"]
# EQ is normal trading. BE and BZ are restricted lists a troubled share can move to.
SERIES = {"EQ", "BE", "BZ"}


def file_url(day: date) -> str:
    if day >= NEW_FORMAT_FROM:
        return f"{BASE_URL}cm/BhavCopy_NSE_CM_0_0_0_{day:%Y%m%d}_F_0000.csv.zip"
    month = f"{day:%b}".upper()
    return (
        f"{BASE_URL}historical/EQUITIES/{day:%Y}/{month}/"
        f"cm{day:%d}{month}{day:%Y}bhav.csv.zip"
    )


def parse_bhavcopy(text: str) -> list[list]:
    rows = []
    for row in csv.DictReader(io.StringIO(text)):
        if "TckrSymb" in row:
            names = ["TckrSymb", "SctySrs", "ISIN", "OpnPric", "ClsPric", "TtlTrfVal"]
        else:
            names = ["SYMBOL", "SERIES", "ISIN", "OPEN", "CLOSE", "TOTTRDVAL"]
        symbol, series, isin, *numbers = (row[name].strip() for name in names)
        # Fund units, such as index ETFs, have codes starting INF.
        if series in SERIES and not isin.startswith("INF"):
            rows.append([symbol, series, isin, *map(float, numbers)])
    return rows


def cache_path(day: date, folder: Path = CACHE_DIR) -> Path:
    return folder / f"{day:%Y}" / f"{day.isoformat()}.csv.gz"


def download_day(day: date, folder: Path = CACHE_DIR) -> str:
    return fetch_day(day, file_url(day), cache_path(day, folder), FIELDS, parse_bhavcopy)
