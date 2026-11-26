"""Hyperparameter selection with purged CV, run strictly inside a training window."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_squared_error, roc_auc_score

from .cv import PurgedKFold
from .registry import Spec


def _score(spec: Spec, model, X, y) -> float:
    if spec.task == "clf":
        p = model.predict_proba(X)[:, 1]
        return roc_auc_score(y, p) if len(np.unique(y)) > 1 else 0.5
    return -mean_squared_error(y, model.predict(X))


def tune(spec: Spec, X, y, cv: PurgedKFold, random_state: int) -> tuple[dict, float]:
    if len(spec.grid) == 1:
        return spec.grid[0], float("nan")
    best, best_score = spec.grid[0], -np.inf
    for params in spec.grid:
        scores = []
        for tr, te in cv.split(X):
            Xf = X.iloc[tr]
            cols = Xf.columns[Xf.notna().any() & (Xf.nunique() > 1)]   # per-fold guard
            m = spec.build(params, random_state)
            m.fit(Xf[cols], y.iloc[tr])
            scores.append(_score(spec, m, X.iloc[te][cols], y.iloc[te]))
        s = float(np.mean(scores))
        if s > best_score:
            best, best_score = params, s
    return best, best_score
