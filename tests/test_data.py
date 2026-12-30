"""Tests for data.py. They use fake downloads, so no internet is needed.

Run with:  python -m pytest tests/test_data.py -v
"""
import pandas as pd
import pytest

from skeptic import data


def fake_yahoo_frame(start="2024-01-01", days=10, first_close=100.0):
    """Looks like what yfinance returns: timezone-aware Date index, OHLCV columns."""
    idx = pd.bdate_range(start, periods=days, tz="Asia/Kolkata", name="Date")
    close = pd.Series([first_close + i for i in range(days)], index=idx, dtype=float)
    return pd.DataFrame({"Open": close - 0.5, "High": close + 1, "Low": close - 1,
                         "Close": close, "Volume": 1000}, index=idx)


@pytest.fixture
def calls(monkeypatch):
    """Replace the real Yahoo call with a fake one and count calls per symbol."""
    counter = {}

    def fake_fetch(symbol, start, end):
        counter[symbol] = counter.get(symbol, 0) + 1
        if symbol == "BAD.NS":
            return pd.DataFrame()                      # what Yahoo gives a bad ticker
        return fake_yahoo_frame()

    monkeypatch.setattr(data, "_fetch_raw", fake_fetch)
    return counter


def test_long_format(calls, tmp_path):
    r = data.get_prices(["RELIANCE.NS", "TCS.NS"], "2024-01-01", "2024-01-31",
                        cache_dir=tmp_path)
    assert list(r.prices.columns) == data.LONG_COLS
    assert set(r.prices["Symbol"]) == {"RELIANCE.NS", "TCS.NS"}
    assert len(r.prices) == 20
    assert r.prices["Date"].dt.tz is None              # timezone removed


def test_cache_prevents_second_download(calls, tmp_path):
    data.get_prices(["RELIANCE.NS"], "2024-01-01", "2024-01-31", cache_dir=tmp_path)
    data.get_prices(["RELIANCE.NS"], "2024-01-01", "2024-01-31", cache_dir=tmp_path)
    assert calls["RELIANCE.NS"] == 1


def test_wider_range_redownloads(calls, tmp_path):
    data.get_prices(["RELIANCE.NS"], "2024-01-01", "2024-01-31", cache_dir=tmp_path)
    data.get_prices(["RELIANCE.NS"], "2023-01-01", "2024-01-31", cache_dir=tmp_path)
    assert calls["RELIANCE.NS"] == 2


def test_bad_symbol_does_not_stop_others(calls, tmp_path):
    r = data.get_prices(["BAD.NS", "TCS.NS"], "2024-01-01", "2024-01-31",
                        cache_dir=tmp_path, retries=2, base_delay=0)
    assert "BAD.NS" in r.failed
    assert set(r.prices["Symbol"]) == {"TCS.NS"}
    assert calls["BAD.NS"] == 2                        # it retried


def test_validation_drops_bad_rows_and_flags_jumps():
    df = data._to_long(fake_yahoo_frame(days=5), "X.NS")
    df.loc[1, "Close"] = None                          # missing price
    df.loc[3, "Close"] = 200.0                         # suspicious jump
    clean, warnings = data._validate(df, "X.NS")
    assert len(clean) == 4
    assert any("dropped 1" in w for w in warnings)
    assert any("move over" in w for w in warnings)


def test_to_wide(calls, tmp_path):
    r = data.get_prices(["RELIANCE.NS", "TCS.NS"], "2024-01-01", "2024-01-31",
                        cache_dir=tmp_path)
    wide = data.to_wide(r.prices)
    assert list(wide.columns) == ["RELIANCE.NS", "TCS.NS"]
    assert len(wide) == 10


def test_stale_cache_is_used_when_download_fails(calls, tmp_path, monkeypatch):
    data.get_prices(["RELIANCE.NS"], "2024-01-01", "2024-01-31", cache_dir=tmp_path)
    monkeypatch.setattr(data, "_fetch_raw", lambda *a: pd.DataFrame())       # Yahoo now down
    r = data.get_prices(["RELIANCE.NS"], "2024-01-01", "2024-02-29", cache_dir=tmp_path,
                        retries=1, base_delay=0)
    assert not r.failed and len(r.prices) == 10
    assert any("using cached data" in w for w in r.warnings)


def test_offline_mode_never_downloads(calls, tmp_path):
    data.get_prices(["RELIANCE.NS"], "2024-01-01", "2024-01-31", cache_dir=tmp_path)
    r = data.get_prices(["RELIANCE.NS", "TCS.NS"], "2024-01-01", "2030-01-01",
                        cache_dir=tmp_path, offline=True)
    assert calls == {"RELIANCE.NS": 1}                 # no new download for either
    assert "TCS.NS" in r.failed and len(r.prices) == 10
