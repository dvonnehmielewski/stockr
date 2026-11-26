"""On-disk cache with incremental refresh.

Each series is stored as data/cache/<name>.csv. On refresh we re-download only a short
overlap window and merge, so daily runs are fast and history stays stable.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd

OVERLAP_DAYS = 10   # re-fetch a few days to pick up late revisions


class Store:
    def __init__(self, cache_dir: str):
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)

    def path(self, name: str) -> Path:
        return self.dir / f"{name}.csv"

    def read(self, name: str) -> pd.DataFrame | None:
        p = self.path(name)
        if not p.exists():
            return None
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        df.index = pd.DatetimeIndex(df.index).as_unit("ns")
        return df

    def get(self, name: str, fetch: Callable[[str], pd.DataFrame], start: str,
            refresh: bool = True) -> pd.DataFrame:
        cached = self.read(name)
        if cached is not None and not refresh:
            return cached
        if cached is None or cached.empty:
            fresh = fetch(start)
        else:
            since = (cached.index.max() - pd.Timedelta(days=OVERLAP_DAYS)).strftime("%Y-%m-%d")
            fresh = fetch(since)
            fresh = pd.concat([cached[cached.index < fresh.index.min()], fresh])
        fresh = fresh[~fresh.index.duplicated(keep="last")].sort_index()
        fresh.to_csv(self.path(name))
        return fresh
