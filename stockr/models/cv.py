"""Purged K-fold cross-validation with embargo (López de Prado, AFML ch. 7).

Ordinary K-fold leaks in time series with overlapping labels: a training row just before
a test fold has a label built from prices inside that fold. We therefore
  * purge: drop training rows whose label window [i, i+horizon] overlaps the test fold;
  * embargo: drop training rows in the `embargo` days right after the test fold, where
    serial correlation in features still carries information about the fold.
"""
from __future__ import annotations

import numpy as np


class PurgedKFold:
    def __init__(self, n_splits: int = 4, horizon: int = 5, embargo: int = 10):
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2")
        self.n_splits, self.horizon, self.embargo = n_splits, horizon, embargo

    def get_n_splits(self, *_, **__) -> int:
        return self.n_splits

    def split(self, X, y=None, groups=None):
        n = len(X)
        idx = np.arange(n)
        for test in np.array_split(idx, self.n_splits):
            lo, hi = test[0], test[-1]
            keep = (idx < lo - self.horizon) | (idx > hi + self.embargo)
            yield idx[keep], test
