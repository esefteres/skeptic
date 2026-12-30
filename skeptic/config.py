"""Settings for Skeptic. Market-specific details live here, not in the code."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent      # the repository folder
CACHE_DIR = ROOT / "data_cache"                    # price snapshot (committed to git)
TRACE_DB = ROOT / "skeptic_runs.db"                # run history (not committed)

BENCHMARK = "^NSEI"                 # NIFTY 50
DEFAULT_START = "2015-01-01"
DEFAULT_COST_BPS = 10               # 0.10% per buy or sell

# Large, liquid NIFTY 50 stocks used by the "other stocks" attack.
NSE_UNIVERSE = [
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS", "ICICIBANK.NS",
    "HINDUNILVR.NS", "ITC.NS", "SBIN.NS", "BHARTIARTL.NS", "KOTAKBANK.NS",
    "LT.NS", "AXISBANK.NS", "ASIANPAINT.NS", "MARUTI.NS", "SUNPHARMA.NS",
]

# Everyday names -> Yahoo tickers, used by the parser.
NAME_TO_TICKER = {
    "nifty 50": "^NSEI", "nifty": "^NSEI",
    "reliance": "RELIANCE.NS", "tcs": "TCS.NS",
    "hdfc bank": "HDFCBANK.NS", "hdfc": "HDFCBANK.NS",
    "infosys": "INFY.NS", "infy": "INFY.NS",
    "icici bank": "ICICIBANK.NS", "icici": "ICICIBANK.NS",
    "hindustan unilever": "HINDUNILVR.NS", "hul": "HINDUNILVR.NS",
    "itc": "ITC.NS", "sbi": "SBIN.NS", "state bank": "SBIN.NS",
    "bharti airtel": "BHARTIARTL.NS", "airtel": "BHARTIARTL.NS",
    "kotak": "KOTAKBANK.NS", "larsen": "LT.NS", "l&t": "LT.NS",
    "axis bank": "AXISBANK.NS", "axis": "AXISBANK.NS",
    "asian paints": "ASIANPAINT.NS", "maruti": "MARUTI.NS",
    "sun pharma": "SUNPHARMA.NS",
}
