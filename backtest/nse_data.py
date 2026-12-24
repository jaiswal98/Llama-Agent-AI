"""Nifty option prices from NSE's free daily F&O files ("bhavcopy").

Each day is downloaded once, cut down to Nifty options and kept in a cache
folder. A day with no file (a holiday) is remembered as an empty marker.
"""

import csv
import gzip
import io
import logging
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Callable

import requests

logger = logging.getLogger(__name__)

BASE_URL = "https://nsearchives.nseindia.com/content/"
NEW_FORMAT_FROM = date(2024, 7, 8)  # NSE stopped the old layout after 5 July 2024
CACHE_DIR = Path(os.environ.get("NSE_CACHE_DIR", "market_cache/nse_fo"))
FIELDS = ["expiry", "strike", "type", "close", "volume"]


@dataclass(frozen=True)
class Quote:
    close: float
    volume: int  # 0 means nothing traded, so the close is only NSE's estimate


# (expiry, strike, "CE" or "PE") -> Quote
Chain = dict[tuple[date, float, str], Quote]


def file_url(day: date) -> str:
    if day >= NEW_FORMAT_FROM:
        return f"{BASE_URL}fo/BhavCopy_NSE_FO_0_0_0_{day:%Y%m%d}_F_0000.csv.zip"
    month = f"{day:%b}".upper()
    return (
        f"{BASE_URL}historical/DERIVATIVES/{day:%Y}/{month}/"
        f"fo{day:%d}{month}{day:%Y}bhav.csv.zip"
    )


def parse_bhavcopy(text: str) -> Chain:
    """Read the Nifty options out of either file layout."""
    chain = {}
    for row in csv.DictReader(io.StringIO(text)):
        if "TckrSymb" in row:
            if row["TckrSymb"] != "NIFTY" or row["FinInstrmTp"] != "IDO":
                continue
            expiry = date.fromisoformat(row["XpryDt"])
            strike, kind = row["StrkPric"], row["OptnTp"]
            close, volume = row["ClsPric"], row["TtlTradgVol"]
        else:
            if row["SYMBOL"] != "NIFTY" or row["INSTRUMENT"] != "OPTIDX":
                continue
            expiry = datetime.strptime(row["EXPIRY_DT"].strip(), "%d-%b-%Y").date()
            strike, kind = row["STRIKE_PR"], row["OPTION_TYP"]
            close, volume = row["CLOSE"], row["CONTRACTS"]
        chain[expiry, float(strike), kind] = Quote(float(close), int(float(volume)))
    return chain


def _cache_path(day: date, folder: Path) -> Path:
    return folder / f"{day:%Y}" / f"{day.isoformat()}.csv.gz"


def _rows(chain: Chain) -> list[list]:
    return [
        [expiry.isoformat(), strike, kind, quote.close, quote.volume]
        for (expiry, strike, kind), quote in chain.items()
    ]


def save_rows(fields: list[str], rows: list[list], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    with gzip.open(partial, "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        writer.writerows(rows)
    partial.replace(path)


def load_day(day: date, folder: Path = CACHE_DIR) -> Chain:
    path = _cache_path(day, folder)
    if not path.exists():
        return {}
    with gzip.open(path, "rt", newline="") as handle:
        return {
            (date.fromisoformat(r["expiry"]), float(r["strike"]), r["type"]): Quote(
                float(r["close"]), int(r["volume"])
            )
            for r in csv.DictReader(handle)
        }


def fetch_day(
    day: date, url: str, path: Path, fields: list[str],
    to_rows: Callable[[str], list[list]], attempts: int = 4,
) -> str:
    """Returns "cached", "saved", "no file" or "failed"."""
    if path.exists():
        return "cached"
    for attempt in range(attempts):
        if attempt:
            time.sleep(2**attempt)
        try:
            response = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=40)
            if response.status_code == 404:
                # A recent file may just not be out yet, so don't remember it.
                if day < date.today() - timedelta(days=7):
                    save_rows(fields, [], path)
                return "no file"
            response.raise_for_status()
            archive = zipfile.ZipFile(io.BytesIO(response.content))
            rows = to_rows(archive.read(archive.namelist()[0]).decode())
            if not rows:
                raise ValueError("nothing usable in the file")
            save_rows(fields, rows, path)
            return "saved"
        except (requests.RequestException, zipfile.BadZipFile, ValueError, KeyError) as exc:
            logger.warning("%s attempt %d: %s", day, attempt + 1, exc)
    return "failed"


def download_day(day: date, folder: Path = CACHE_DIR) -> str:
    return fetch_day(
        day, file_url(day), _cache_path(day, folder), FIELDS,
        lambda text: _rows(parse_bhavcopy(text)),
    )


def download(
    start: date, end: date, one_day: Callable[[date], str] = download_day
) -> dict[str, list[date]]:
    # Weekends are included because NSE holds a few special sessions on them.
    days = [start + timedelta(days=n) for n in range((end - start).days + 1)]
    results: dict[str, list[date]] = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for day, result in zip(days, pool.map(one_day, days)):
            results.setdefault(result, []).append(day)
    return results
