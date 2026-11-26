"""Load, clean and align everything the models need."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial

import pandas as pd

from ..config import Config
from .align import align_asof
from .quality import QualityReport, clean_prices
from .sources import fetch_fred, fetch_yahoo, load_price_csv
from .store import Store


@dataclass
class MarketData:
    prices: pd.DataFrame          # cleaned OHLCV + range_ok/volume_ok flags
    aux: pd.DataFrame             # point-in-time aligned cross-asset/macro series
    quality: QualityReport
    sources: dict                 # what was actually used, for the report


def _log(msg: str) -> None:
    print(f"[stockr] {msg}")


def _warn(msg: str) -> None:
    """Loud on GitHub Actions (shows as a yellow annotation), plain elsewhere."""
    import os
    prefix = "::warning::" if os.environ.get("GITHUB_ACTIONS") else "[stockr] WARNING "
    print(f"{prefix}{msg}")


def _load_prices(cfg: Config, store: Store, source: str) -> tuple[pd.DataFrame, str]:
    d = cfg.data
    if source == "csv":
        return load_price_csv(d.csv_path, d.start), f"csv:{d.csv_path}"
    errors = []
    for t in (d.price_ticker, d.price_fallback):
        try:
            return store.get(f"px_{t.strip('^')}", partial(fetch_yahoo, t), d.start), f"yahoo:{t}"
        except Exception as e:  # noqa: BLE001 - network failures vary widely
            errors.append(f"{t}: {e}")
    if source == "yahoo":
        raise RuntimeError("; ".join(errors))
    _log(f"Yahoo unavailable ({errors[0][:80]}...); using {d.csv_path}")
    return load_price_csv(d.csv_path, d.start), f"csv:{d.csv_path}"


def _load_aux(cfg: Config, store: Store, index: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    d = cfg.data
    cols, used = {}, {}
    for name, t in d.yahoo_aux.items():
        try:
            raw = store.get(f"aux_{name}", partial(fetch_yahoo, t), d.start)
            cols[name] = align_asof(index, raw["Close"].rename(name), lag_bdays=0)
            used[name] = f"yahoo:{t}"
        except Exception as e:  # noqa: BLE001
            _warn(f"skipped {name} ({t}): {str(e)[:120]}")
    for name, sid in d.fred.items():
        try:
            raw = store.get(f"fred_{sid}", partial(fetch_fred, sid), d.start)
            cols[name] = align_asof(index, raw[sid].rename(name), lag_bdays=d.fred_release_lag_days)
            used[name] = f"fred:{sid}"
        except Exception as e:  # noqa: BLE001
            _warn(f"skipped {name} (FRED {sid}): {str(e)[:120]}")
    return pd.DataFrame(cols, index=index), used


def load_market_data(cfg: Config, source: str | None = None) -> MarketData:
    source = source or cfg.data.source
    store = Store(cfg.data.cache_dir)
    raw, px_src = _load_prices(cfg, store, source)
    prices, rep = clean_prices(raw)
    if source == "csv":
        aux, used = pd.DataFrame(index=prices.index), {}
    else:
        aux, used = _load_aux(cfg, store, prices.index)
    return MarketData(prices, aux, rep, {"prices": px_src, **used})
