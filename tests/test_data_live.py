"""Live tests: these really download from Yahoo Finance.

Skipped by default, because they need the internet and Yahoo can be slow or
throttle you. Turn them on with the RUN_LIVE environment variable:

    macOS / Linux:       RUN_LIVE=1 python -m pytest tests/test_data_live.py -v
    Windows PowerShell:  $env:RUN_LIVE=1; python -m pytest tests/test_data_live.py -v
    Windows cmd:         set RUN_LIVE=1 && python -m pytest tests/test_data_live.py -v
"""
import os

import pytest

from skeptic import data

pytestmark = pytest.mark.skipif(os.getenv("RUN_LIVE") != "1",
                                reason="live Yahoo test; set RUN_LIVE=1 to run")

START, END = "2024-01-01", "2024-03-31"        # a fixed past period, so answers don't change


def test_real_download_index_and_stock(tmp_path):
    r = data.get_prices(["^NSEI", "RELIANCE.NS"], START, END, cache_dir=tmp_path)

    assert not r.failed, f"downloads failed: {r.failed}"
    assert set(r.prices["Symbol"]) == {"^NSEI", "RELIANCE.NS"}

    nsei = r.prices[r.prices["Symbol"] == "^NSEI"]
    assert 55 <= len(nsei) <= 65                 # about 61 NSE trading days in Q1 2024
    assert nsei["Close"].between(15_000, 30_000).all()   # NIFTY 50 was ~21-22.5k then
    assert (nsei["High"] >= nsei["Low"]).all()


def test_real_cache_is_used_second_time(tmp_path, monkeypatch):
    data.get_prices(["^NSEI"], START, END, cache_dir=tmp_path)      # real download

    def must_not_download(*args, **kwargs):
        raise AssertionError("downloaded again instead of using the cache")
    monkeypatch.setattr(data, "_fetch_raw", must_not_download)

    r = data.get_prices(["^NSEI"], START, END, cache_dir=tmp_path)  # should hit cache
    assert not r.failed and len(r.prices) > 0


def test_real_bad_ticker_fails_cleanly(tmp_path):
    r = data.get_prices(["NOTAREALTICKER123.NS"], START, END,
                        cache_dir=tmp_path, retries=1, base_delay=0)
    assert "NOTAREALTICKER123.NS" in r.failed
    assert r.prices.empty
