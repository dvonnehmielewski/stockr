"""Typed configuration. Defaults live here; override any field from a TOML file.

    stockr --config config/default.toml run-all
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path


@dataclass
class DataConfig:
    source: str = "auto"                      # auto | yahoo | csv
    start: str = "1990-01-01"
    price_ticker: str = "^GSPC"
    price_fallback: str = "SPY"
    csv_path: str = "sp500.csv"               # bundled snapshot for offline / reproducible runs
    cache_dir: str = "data/cache"
    # Daily cross-asset series from Yahoo (close only)
    yahoo_aux: dict = field(default_factory=lambda: {
        "vix": "^VIX", "vix3m": "^VIX3M", "tnx": "^TNX", "irx": "^IRX",
    })
    # FRED series (public CSV endpoint, no API key)
    fred: dict = field(default_factory=lambda: {
        "baa10y": "BAA10Y",        # Moody's Baa corporate minus 10y Treasury
        "hy_oas": "BAMLH0A0HYM2",  # ICE BofA US high-yield option-adjusted spread
        "t10y3m": "T10Y3M",        # 10y minus 3m Treasury
    })
    fred_release_lag_days: int = 1            # FRED dailies publish the next business day


@dataclass
class TaskConfig:
    direction_horizon: int = 5                # predict sign of the 5-day forward return
    vol_horizon: int = 21                     # forecast realized vol over the next 21 days


@dataclass
class BacktestConfig:
    test_start: str = "2005-01-01"
    retrain_every: int = 126                  # trading days between refits (~6 months)
    retune_every: int = 4                     # re-run the hyperparameter search every N refits
    cv_folds: int = 4                         # purged k-fold inside each training window
    embargo_days: int = 10                    # rows dropped after each CV test fold
    min_train_days: int = 2520                # ~10 years before the first out-of-sample day


@dataclass
class ModelConfig:
    direction_models: list = field(default_factory=lambda: ["logit", "rf", "hgb", "xgb"])
    vol_models: list = field(default_factory=lambda: ["ewma", "har", "ridge", "hgb", "xgb"])
    direction_primary: str = "hgb"
    vol_primary: str = "har"
    random_state: int = 42


@dataclass
class PortfolioConfig:
    target_vol: float = 0.15                  # annualized volatility target
    max_leverage: float = 1.5
    cost_bps: float = 5.0                     # charged on |change in weight|
    bearish_weight: float = 0.5               # tilt multiplier when the direction model is bearish


@dataclass
class EvalConfig:
    n_bootstrap: int = 1000
    mean_block: int = 21                      # stationary bootstrap mean block length (days)


@dataclass
class Config:
    data: DataConfig = field(default_factory=DataConfig)
    task: TaskConfig = field(default_factory=TaskConfig)
    backtest: BacktestConfig = field(default_factory=BacktestConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    portfolio: PortfolioConfig = field(default_factory=PortfolioConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    out_dir: str = "results"


def _apply(obj, overrides: dict, path: str = "") -> None:
    names = {f.name for f in fields(obj)}
    for key, val in overrides.items():
        if key not in names:
            raise KeyError(f"unknown config key: {path}{key}")
        cur = getattr(obj, key)
        if is_dataclass(cur) and isinstance(val, dict):
            _apply(cur, val, f"{path}{key}.")
        else:
            setattr(obj, key, val)


def load_config(path: str | None = None) -> Config:
    cfg = Config()
    if path:
        _apply(cfg, tomllib.loads(Path(path).read_text()))
    return cfg
