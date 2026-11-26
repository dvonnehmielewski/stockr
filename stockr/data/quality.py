"""Data validation and cleaning for daily OHLCV bars.

Principles:
  * Repair what is provably wrong (zero/negative prices, OHLC inconsistencies, bad volume).
  * Flag, never delete, extreme moves: 1987, 2008 and 2020 are real and the model must see them.
  * Record every action in a QualityReport so a run is auditable.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd


@dataclass
class QualityReport:
    rows_in: int = 0
    rows_out: int = 0
    duplicate_dates: int = 0
    nonpositive_prices: int = 0
    open_imputed: int = 0
    ohlc_repaired: int = 0
    flat_bars: int = 0                 # O=H=L=C: no intraday range recorded
    volume_imputed: int = 0
    stale_closes: int = 0              # close unchanged 3+ sessions in a row
    calendar_gaps: list = field(default_factory=list)
    extreme_moves: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def summary(self) -> str:
        lines = [f"rows {self.rows_in} -> {self.rows_out}"]
        for k in ("duplicate_dates", "nonpositive_prices", "open_imputed", "ohlc_repaired",
                  "flat_bars", "volume_imputed", "stale_closes"):
            v = getattr(self, k)
            if v:
                lines.append(f"{k}: {v}")
        if self.calendar_gaps:
            lines.append(f"calendar gaps > 5 days: {len(self.calendar_gaps)}")
        if self.extreme_moves:
            top = ", ".join(f"{d} ({r:+.1%})" for d, r in self.extreme_moves[:5])
            lines.append(f"extreme moves kept (|robust z| > 8): {len(self.extreme_moves)}; e.g. {top}")
        return "\n".join(lines)


def clean_prices(raw: pd.DataFrame) -> tuple[pd.DataFrame, QualityReport]:
    rep = QualityReport(rows_in=len(raw))
    df = raw.copy().sort_index()

    dup = df.index.duplicated(keep="last")
    rep.duplicate_dates = int(dup.sum())
    df = df[~dup]

    px = ["Open", "High", "Low", "Close"]
    bad = df[px] <= 0
    rep.nonpositive_prices = int(bad.values.sum())
    df[px] = df[px].mask(bad)
    df = df[df["Close"].notna()]

    prev_close = df["Close"].shift()
    rep.open_imputed = int(df["Open"].isna().sum())
    df["Open"] = df["Open"].fillna(prev_close).fillna(df["Close"])
    df["High"] = df["High"].fillna(df[["Open", "Close"]].max(axis=1))
    df["Low"] = df["Low"].fillna(df[["Open", "Close"]].min(axis=1))

    hi = df[["Open", "High", "Close"]].max(axis=1)
    lo = df[["Open", "Low", "Close"]].min(axis=1)
    rep.ohlc_repaired = int(((df["High"] < hi) | (df["Low"] > lo)).sum())
    df["High"], df["Low"] = hi, lo

    flat = (df["High"] - df["Low"]) <= 1e-12
    rep.flat_bars = int(flat.sum())
    df["range_ok"] = ~flat

    vol_bad = df["Volume"].isna() | (df["Volume"] <= 0)
    rep.volume_imputed = int(vol_bad.sum())
    df["Volume"] = df["Volume"].mask(vol_bad).ffill()
    df["volume_ok"] = ~vol_bad

    same = df["Close"].diff().eq(0)
    run = same.groupby((~same).cumsum()).cumsum()
    rep.stale_closes = int((run >= 2).sum())

    gaps = df.index.to_series().diff().dt.days
    rep.calendar_gaps = [str(d.date()) for d in gaps[gaps > 5].index]

    r = np.log(df["Close"]).diff()
    med = r.rolling(252, min_periods=60).median()
    mad = (r - med).abs().rolling(252, min_periods=60).median() * 1.4826
    z = (r - med) / mad
    ext = z.abs() > 8
    rep.extreme_moves = sorted(
        [(str(d.date()), float(np.expm1(r[d]))) for d in z[ext].index],
        key=lambda t: -abs(t[1]))

    rep.rows_out = len(df)
    return df, rep
