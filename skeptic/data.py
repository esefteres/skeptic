"""Price data layer for Skeptic.

Downloads daily OHLCV prices from Yahoo Finance (via yfinance), checks them,
and keeps a local Parquet cache so each stock is only downloaded once.

Usage from the command line (from the repository folder):
    python -m skeptic.data ^NSEI RELIANCE.NS TCS.NS --start 2015-01-01

Usage from code:
    from skeptic.data import get_prices, to_wide
    result = get_prices(["^NSEI", "RELIANCE.NS"], start="2015-01-01")
    closes = to_wide(result.prices)          # one column of Close per symbol
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from skeptic.config import CACHE_DIR

log = logging.getLogger("data")

PRICE_COLS = ["Open", "High", "Low", "Close", "Volume"]
LONG_COLS = ["Date", "Symbol", *PRICE_COLS]
JUMP_WARN = 0.20          # flag single-day moves bigger than 20%


class DataError(Exception):
    """Raised when a symbol's data can't be downloaded or is unusable."""


@dataclass
class PriceResult:
    prices: pd.DataFrame                                  # long format, LONG_COLS
    failed: dict[str, str] = field(default_factory=dict)  # symbol -> reason
    warnings: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- download

def _fetch_raw(symbol: str, start: date, end: date) -> pd.DataFrame:
    """One call to Yahoo. Kept tiny so tests can replace it with fake data."""
    import yfinance as yf
    # yfinance treats `end` as exclusive, so ask for one extra day.
    return yf.Ticker(symbol).history(
        start=start, end=end + timedelta(days=1), auto_adjust=True, actions=False
    )


def _download(symbol: str, start: date, end: date,
              retries: int = 3, base_delay: float = 1.0) -> pd.DataFrame:
    """Fetch with retries and exponential backoff (1s, 2s, 4s...)."""
    last_error: Exception | None = None
    for attempt in range(retries):
        try:
            raw = _fetch_raw(symbol, start, end)
            if raw is None or raw.empty:
                raise DataError("no data returned (bad ticker or no trading in range)")
            return _to_long(raw, symbol)
        except Exception as e:                    # network errors, rate limits, empty data
            last_error = e
            if attempt < retries - 1:
                delay = base_delay * 2 ** attempt
                log.warning("%s: attempt %d failed (%s); retrying in %.0fs",
                            symbol, attempt + 1, e, delay)
                time.sleep(delay)
    raise DataError(f"{symbol}: gave up after {retries} attempts: {last_error}")


def _to_long(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """yfinance frame (Date index, timezone-aware) -> long format rows."""
    missing = [c for c in PRICE_COLS if c not in raw.columns]
    if missing:
        raise DataError(f"missing columns {missing}")
    df = raw[PRICE_COLS].copy()
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_localize(None)               # keep the exchange's local date
    df.index = idx.normalize()                    # drop the time-of-day part
    df.index.name = "Date"
    df = df.reset_index()
    df.insert(1, "Symbol", symbol)
    return df[LONG_COLS]


# ---------------------------------------------------------------- validation

def _validate(df: pd.DataFrame, symbol: str) -> tuple[pd.DataFrame, list[str]]:
    """Remove rows that can't be right; warn about rows that might not be."""
    warnings: list[str] = []
    n0 = len(df)

    df = df.drop_duplicates(subset="Date", keep="last")
    df = df.dropna(subset=["Close"])
    df = df[(df[["Open", "High", "Low", "Close"]] > 0).all(axis=1)]
    dropped = n0 - len(df)
    if dropped:
        warnings.append(f"{symbol}: dropped {dropped} duplicate/empty/non-positive rows")

    bad_range = df["High"] < df["Low"]
    if bad_range.any():
        warnings.append(f"{symbol}: {bad_range.sum()} rows with High < Low")

    df = df.sort_values("Date")
    jumps = df["Close"].pct_change().abs() > JUMP_WARN
    for d in df.loc[jumps, "Date"]:
        warnings.append(f"{symbol}: move over {JUMP_WARN:.0%} on {d:%Y-%m-%d} "
                        "(real event or bad data? check it)")
    return df.reset_index(drop=True), warnings


# ---------------------------------------------------------------- cache

def _cache_paths(symbol: str, cache_dir: Path) -> tuple[Path, Path]:
    safe = symbol.replace("^", "IDX_")            # "^NSEI" -> "IDX_NSEI"
    return cache_dir / f"{safe}.parquet", cache_dir / f"{safe}.json"


def _read_cache(symbol: str, start: date, end: date, cache_dir: Path) -> pd.DataFrame | None:
    data_path, meta_path = _cache_paths(symbol, cache_dir)
    if not (data_path.exists() and meta_path.exists()):
        return None
    meta = json.loads(meta_path.read_text())
    covers = (date.fromisoformat(meta["start"]) <= start
              and date.fromisoformat(meta["end"]) >= end)
    return pd.read_parquet(data_path) if covers else None


def _read_any_cache(symbol: str, cache_dir: Path) -> pd.DataFrame | None:
    """Whatever is cached, even if it doesn't cover the requested dates."""
    data_path, _ = _cache_paths(symbol, cache_dir)
    return pd.read_parquet(data_path) if data_path.exists() else None


def _write_cache(symbol: str, df: pd.DataFrame, start: date, end: date,
                 cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_path, meta_path = _cache_paths(symbol, cache_dir)
    df.to_parquet(data_path, index=False)
    # Never claim to cover days after today: those prices didn't exist yet.
    covered_end = min(end, date.today())
    meta_path.write_text(json.dumps({"start": start.isoformat(),
                                     "end": covered_end.isoformat(),
                                     "rows": len(df)}))


# ---------------------------------------------------------------- public API

def get_prices(symbols: list[str], start: str | date, end: str | date | None = None,
               cache_dir: Path | str = CACHE_DIR, use_cache: bool = True,
               retries: int = 3, base_delay: float = 1.0,
               offline: bool | None = None) -> PriceResult:
    """Daily OHLCV for each symbol, in long format.

    One bad symbol never stops the others: it is reported in `result.failed`.
    If a download fails but older data is cached, the cached data is used (with a warning).
    offline=True (or SKEPTIC_OFFLINE=1) never downloads: it serves only what is cached.
    That is how the deployed demo runs, since cloud servers are often blocked by Yahoo.
    """
    if offline is None:
        offline = os.getenv("SKEPTIC_OFFLINE") == "1"
    start = pd.Timestamp(start).date()
    end = pd.Timestamp(end).date() if end else date.today()
    if start > end:
        raise ValueError(f"start {start} is after end {end}")
    cache_dir = Path(cache_dir)

    frames, failed, warnings = [], {}, []
    for symbol in dict.fromkeys(s.strip().upper() for s in symbols):   # dedupe, keep order
        df = _read_cache(symbol, start, end, cache_dir) if use_cache else None
        if df is not None:
            log.info("%s: from cache", symbol)
        elif offline:
            df = _read_any_cache(symbol, cache_dir)
            if df is None:
                failed[symbol] = f"{symbol}: not in the offline data snapshot"
                continue
            log.info("%s: from offline snapshot", symbol)
        else:
            try:
                df = _download(symbol, start, end, retries, base_delay)
            except DataError as e:
                stale = _read_any_cache(symbol, cache_dir) if use_cache else None
                if stale is None:
                    failed[symbol] = str(e)
                    log.error("%s", e)
                    continue
                warnings.append(f"{symbol}: download failed, using cached data up to "
                                f"{stale['Date'].max():%Y-%m-%d}")
                frames.append(stale[(stale["Date"] >= pd.Timestamp(start))
                                    & (stale["Date"] <= pd.Timestamp(end))])
                continue
            df, w = _validate(df, symbol)
            warnings.extend(w)
            _write_cache(symbol, df, start, end, cache_dir)
            log.info("%s: downloaded %d rows", symbol, len(df))

        in_range = (df["Date"] >= pd.Timestamp(start)) & (df["Date"] <= pd.Timestamp(end))
        frames.append(df[in_range])

    prices = (pd.concat(frames, ignore_index=True) if frames
              else pd.DataFrame(columns=LONG_COLS))
    prices = prices.sort_values(["Date", "Symbol"]).reset_index(drop=True)
    return PriceResult(prices=prices, failed=failed, warnings=warnings)


def to_wide(prices: pd.DataFrame, field_name: str = "Close") -> pd.DataFrame:
    """Long -> wide: rows are dates, one column per symbol."""
    return prices.pivot(index="Date", columns="Symbol", values=field_name)


# ---------------------------------------------------------------- CLI

def main() -> None:
    p = argparse.ArgumentParser(description="Download and cache daily prices.")
    p.add_argument("symbols", nargs="+", help="e.g. ^NSEI RELIANCE.NS TCS.NS")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--end", default=None)
    p.add_argument("--no-cache", action="store_true")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    r = get_prices(args.symbols, args.start, args.end, use_cache=not args.no_cache)

    print(f"\n{len(r.prices)} rows for {r.prices['Symbol'].nunique()} symbol(s)")
    if not r.prices.empty:
        summary = r.prices.groupby("Symbol")["Date"].agg(["min", "max", "count"])
        print(summary.to_string())
    for w in r.warnings:
        print("WARNING:", w)
    for s, reason in r.failed.items():
        print("FAILED:", reason)


if __name__ == "__main__":
    main()
