"""Performance metrics for one index or stock: total return, CAGR, volatility, Sharpe ratio,
max drawdown (with its dates), best and worst day.

Two sources:
    python scripts/metrics.py --symbol ^NSEI --start 2015-01-01    (cached Yahoo data)
    python scripts/metrics.py --csv NIFTY_500.csv                    (a CSV downloaded from NSE)
Add --rf 0.06 to use a 6% risk-free rate in the Sharpe ratio.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def load_nse_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()                      # "Close " -> "Close"
    df["Date"] = pd.to_datetime(df["Date"].str.strip(), format="%d-%b-%Y")
    df = df.sort_values("Date").set_index("Date")            # NSE files are newest-first
    for col in ["Open", "High", "Low", "Close"]:
        df[col] = pd.to_numeric(df[col].astype(str).str.replace(",", ""), errors="raise")
    return df


def sanity_checks(df: pd.DataFrame) -> list[str]:
    issues = []
    if df.index.duplicated().any():
        issues.append("duplicate dates")
    if df[["Open", "High", "Low", "Close"]].isna().any().any():
        issues.append("missing prices")
    bad = (df["High"] < df[["Open", "Close", "Low"]].max(axis=1)) | (
        df["Low"] > df[["Open", "Close", "High"]].min(axis=1))
    if bad.any():
        issues.append(f"{bad.sum()} rows where High/Low are inconsistent")
    weekend = df.index.dayofweek >= 5
    if weekend.any():
        days = ", ".join(d.strftime("%a %d-%b-%Y") for d in df.index[weekend])
        issues.append(f"weekend session(s): {days}")
    return issues


def metrics(close: pd.Series, risk_free: float = 0.0) -> dict:
    daily = close.pct_change().dropna()                      # Close / Close.shift(1) - 1
    total_return = close.iloc[-1] / close.iloc[0] - 1
    ann_return = daily.mean() * TRADING_DAYS
    ann_vol = daily.std() * np.sqrt(TRADING_DAYS)
    sharpe = (ann_return - risk_free) / ann_vol

    equity = (1 + daily).cumprod()
    drawdown = equity / equity.cummax() - 1
    trough = drawdown.idxmin()
    peak = equity.loc[:trough].idxmax()

    return {
        "days": len(daily),
        "total_return": total_return,
        "ann_return": ann_return,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_drawdown": drawdown.min(),
        "dd_peak": peak,
        "dd_trough": trough,
        "best_day": (daily.idxmax(), daily.max()),
        "worst_day": (daily.idxmin(), daily.min()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--symbol", help="Yahoo ticker, e.g. ^NSEI or RELIANCE.NS")
    src.add_argument("--csv", help="path to an NSE historical-data CSV")
    p.add_argument("--start", default="2015-01-01")
    p.add_argument("--rf", type=float, default=0.0, help="risk-free rate, e.g. 0.06")
    args = p.parse_args()

    if args.csv:
        df = load_nse_csv(args.csv)
        for issue in sanity_checks(df) or ["none"]:
            print(f"Data check: {issue}")
        close, label = df["Close"], Path(args.csv).name
    else:
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # find the skeptic package
        from skeptic.data import get_prices, to_wide
        res = get_prices([args.symbol], args.start)
        if res.failed:
            sys.exit(f"data error: {res.failed}")
        close, label = to_wide(res.prices)[args.symbol.upper()], args.symbol

    m = metrics(close, args.rf)
    years = m["days"] / TRADING_DAYS
    cagr = (1 + m["total_return"]) ** (1 / years) - 1
    print(f"{label}: {close.index[0]:%d-%b-%Y} to {close.index[-1]:%d-%b-%Y} ({m['days']} days)")
    print(f"Total return:           {m['total_return']:+.2%}")
    print(f"CAGR:                   {cagr:+.2%}")
    print(f"Annualized volatility:  {m['ann_vol']:.2%}")
    print(f"Sharpe ratio (rf={args.rf:.1%}): {m['sharpe']:.2f}")
    print(f"Max drawdown:           {m['max_drawdown']:.2%}  "
          f"(peak {m['dd_peak']:%d-%b-%Y}, trough {m['dd_trough']:%d-%b-%Y})")
    print(f"Best day:               {m['best_day'][1]:+.2%} on {m['best_day'][0]:%d-%b-%Y}")
    print(f"Worst day:              {m['worst_day'][1]:+.2%} on {m['worst_day'][0]:%d-%b-%Y}")


if __name__ == "__main__":
    main()
