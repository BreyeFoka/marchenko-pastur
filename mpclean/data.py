"""Download daily adjusted closes and turn them into a clean return matrix."""

from __future__ import annotations

import csv
import io
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

CONSTITUENTS = (
    "https://raw.githubusercontent.com/datasets/s-and-p-500-companies/main/data/constituents.csv"
)
CHART = "https://query1.finance.yahoo.com/v8/finance/chart/"

# Yahoo's adjusted close jumps 61% on the day Danaher spun off Fortive (2016-07-05).
BAD_DATA = {"DHR"}


def _get(url: str, tries: int = 4) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            if error.code == 404 or attempt == tries - 1:
                raise
        except (urllib.error.URLError, TimeoutError):
            if attempt == tries - 1:
                raise
        time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def sp500_symbols() -> list[str]:
    """Today's S&P 500 members (so any backtest on them has survivorship bias)."""
    rows = csv.DictReader(io.StringIO(_get(CONSTITUENTS).decode()))
    return sorted(row["Symbol"].replace(".", "-") for row in rows)


def _download_one(symbol: str, start: str, end: str) -> pd.Series | None:
    query = urllib.parse.urlencode(
        {
            "period1": int(pd.Timestamp(start, tz="UTC").timestamp()),
            "period2": int(pd.Timestamp(end, tz="UTC").timestamp()),
            "interval": "1d",
        }
    )
    try:
        raw = json.loads(_get(f"{CHART}{urllib.parse.quote(symbol)}?{query}"))
        result = raw["chart"]["result"][0]
        close = result["indicators"]["adjclose"][0]["adjclose"]
        dates = pd.to_datetime(result["timestamp"], unit="s").normalize()
    except (urllib.error.URLError, TimeoutError, KeyError, TypeError, IndexError):
        return None
    series = pd.Series(close, index=dates, name=symbol, dtype=float)
    return series[~series.index.duplicated(keep="last")]


def download_prices(symbols: list[str], start: str, end: str, cache: Path) -> pd.DataFrame:
    """Download prices, or read them back from `cache` if it already exists."""
    if cache.exists():
        return pd.read_csv(cache, index_col=0, parse_dates=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        series = list(pool.map(lambda s: _download_one(s, start, end), symbols))
    missing = [s for s, x in zip(symbols, series) if x is None]
    if len(missing) > 0.1 * len(symbols):
        raise RuntimeError(f"{len(missing)} of {len(symbols)} downloads failed, not caching")
    if missing:
        print(f"no data for {', '.join(missing)}")
    prices = pd.concat([x for x in series if x is not None], axis=1).sort_index()
    cache.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(cache)
    return prices


def clean_returns(prices: pd.DataFrame, min_coverage: float = 0.99) -> pd.DataFrame:
    """Simple daily returns for stocks with a (nearly) complete history.

    Dates on which most stocks have no price are dropped first. Short gaps are
    forward filled, so a missing day becomes a zero return, never a guess that
    uses later prices.
    """
    prices = prices[prices.notna().mean(axis=1) > 0.5]
    prices = prices.drop(columns=BAD_DATA & set(prices.columns))
    keep = (prices.notna().mean() >= min_coverage) & prices.iloc[0].notna()
    returns = prices.loc[:, keep].ffill().pct_change(fill_method=None).iloc[1:]
    if not np.isfinite(returns.to_numpy()).all():
        raise ValueError("returns contain missing or infinite values")
    return returns
