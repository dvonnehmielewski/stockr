"""Raw data fetchers. Each returns a DataFrame indexed by naive DatetimeIndex."""
from __future__ import annotations

import pandas as pd

OHLCV = ["Open", "High", "Low", "Close", "Volume"]
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}"


def _naive_index(df: pd.DataFrame) -> pd.DataFrame:
    idx = pd.to_datetime(df.index, utc=True).tz_convert(None).normalize().as_unit("ns")
    df.index = idx
    df.index.name = "Date"
    return df.sort_index()


def fetch_yahoo(ticker: str, start: str) -> pd.DataFrame:
    import yfinance as yf

    df = yf.download(ticker, start=start, progress=False, actions=False, auto_adjust=False)
    if df.empty:
        raise RuntimeError(f"Yahoo returned no rows for {ticker}")
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    return _naive_index(df[[c for c in OHLCV if c in df.columns]])


def fetch_fred(series_id: str, start: str) -> pd.DataFrame:
    df = pd.read_csv(FRED_URL.format(sid=series_id), na_values=".")
    df = df.rename(columns={df.columns[0]: "Date", df.columns[1]: series_id})
    df = df.set_index("Date")
    df[series_id] = pd.to_numeric(df[series_id], errors="coerce")
    df = _naive_index(df).dropna()
    return df[df.index >= start]


def load_price_csv(path: str, start: str) -> pd.DataFrame:
    df = pd.read_csv(path, index_col="Date")
    df = _naive_index(df)[OHLCV]
    return df[df.index >= start]
