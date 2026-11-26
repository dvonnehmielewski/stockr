"""Expanding-window walk-forward evaluation.

For each test block starting at row i:
  1. train on rows < i - horizon (only labels already realized by the close of day i-1);
  2. every `retune_every` blocks, choose hyperparameters with purged K-fold inside that window;
  3. predict rows i .. i + retrain_every - 1 and move on.
Every prediction is therefore genuinely out-of-sample.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import Config
from ..models import PurgedKFold, get_spec, tune


MIN_OBS = 252   # a feature needs a year of non-missing history in the window to be used


def usable_columns(Xtr: pd.DataFrame) -> list[str]:
    """Columns with enough non-missing, non-constant history *in this training window*.
    Decided from training rows only, so it is point-in-time (e.g. VIX3M, which starts in
    2007, simply joins the feature set at the first refit where it has a year of data)."""
    ok = (Xtr.notna().sum() >= MIN_OBS) & (Xtr.nunique() > 1)
    return list(Xtr.columns[ok])


@dataclass
class Block:
    train_start: str
    train_end: str
    test_start: str
    test_end: str
    n_train: int
    n_features: int
    params: dict
    cv_score: float


def walk_forward(X: pd.DataFrame, y: pd.Series, model: str, task: str, horizon: int,
                 cfg: Config, verbose: bool = True) -> tuple[pd.Series, list[Block]]:
    bt = cfg.backtest
    key, spec = get_spec(model, task)
    first = int(np.searchsorted(X.index.values, np.datetime64(bt.test_start)))
    first = max(first, bt.min_train_days + horizon)
    if first >= len(X):
        raise ValueError("not enough history before test_start")

    cv = PurgedKFold(bt.cv_folds, horizon, bt.embargo_days)
    labeled = y.notna().to_numpy()
    preds, blocks = [], []
    params, cv_score = spec.grid[0], float("nan")
    t0 = time.time()

    for k, i in enumerate(range(first, len(X), bt.retrain_every)):
        j = min(i + bt.retrain_every, len(X))
        stop = i - horizon
        mask = labeled[:stop]
        Xtr, ytr = X.iloc[:stop][mask], y.iloc[:stop][mask]
        if task == "clf":
            ytr = ytr.astype(int)
        cols = usable_columns(Xtr)
        if key == "ewma" or key == "har":
            cols = list(X.columns)          # fixed-input baselines select their own columns
        Xtr = Xtr[cols]
        if k % bt.retune_every == 0:
            params, cv_score = tune(spec, Xtr, ytr, cv, cfg.model.random_state)
        m = spec.build(params, cfg.model.random_state)
        m.fit(Xtr, ytr)

        Xte = X.iloc[i:j][cols]
        out = m.predict_proba(Xte)[:, 1] if task == "clf" else m.predict(Xte)
        preds.append(pd.Series(out, index=Xte.index))
        blocks.append(Block(str(Xtr.index[0].date()), str(Xtr.index[-1].date()),
                            str(Xte.index[0].date()), str(Xte.index[-1].date()),
                            len(Xtr), len(cols), params, round(cv_score, 4)))

    if verbose:
        print(f"  {key:<8} {len(blocks)} refits, {time.time() - t0:5.1f}s")
    return pd.concat(preds).rename(key), blocks


def fit_final(X: pd.DataFrame, y: pd.Series, model: str, task: str, horizon: int, cfg: Config):
    """Fit on all labeled history (for live prediction and explanations).
    Returns (model, params, columns); predict with X[columns]."""
    key, spec = get_spec(model, task)
    mask = y.notna()
    cols = list(X.columns) if key in ("ewma", "har") else usable_columns(X[mask])
    Xtr, ytr = X.loc[mask, cols], y[mask]
    if task == "clf":
        ytr = ytr.astype(int)
    cv = PurgedKFold(cfg.backtest.cv_folds, horizon, cfg.backtest.embargo_days)
    params, _ = tune(spec, Xtr, ytr, cv, cfg.model.random_state)
    m = spec.build(params, cfg.model.random_state)
    m.fit(Xtr, ytr)
    return m, params, cols
