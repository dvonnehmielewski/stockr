"""Model zoo. Each entry builds an sklearn-compatible estimator from a param dict
and declares a small hyperparameter grid searched with purged CV."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier, HistGradientBoostingRegressor,
                              RandomForestClassifier)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline

from ..features import HAR_COLS


class EWMABaseline(BaseEstimator, RegressorMixin):
    """RiskMetrics forecast: tomorrow's vol = today's EWMA vol. Nothing to fit."""

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.log(X["ewma_vol"].to_numpy() + 1e-4)


def _linear(model):
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


@dataclass
class Spec:
    task: str                               # "clf" or "reg"
    build: Callable[[dict, int], object]
    grid: list                              # list of param dicts; [{}] = nothing to tune


def _xgb_clf(p, rs):
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=p.get("n_estimators", 300), max_depth=p.get("max_depth", 3),
                         learning_rate=p.get("learning_rate", 0.03), subsample=0.8,
                         colsample_bytree=0.7, min_child_weight=p.get("min_child_weight", 20),
                         reg_lambda=1.0, random_state=rs, n_jobs=2, verbosity=0)


def _xgb_reg(p, rs):
    from xgboost import XGBRegressor
    return XGBRegressor(n_estimators=p.get("n_estimators", 400), max_depth=p.get("max_depth", 3),
                        learning_rate=p.get("learning_rate", 0.03), subsample=0.8,
                        colsample_bytree=0.7, min_child_weight=p.get("min_child_weight", 20),
                        random_state=rs, n_jobs=2, verbosity=0)


REGISTRY: dict[str, Spec] = {
    # ---------------- direction (classification) ----------------
    "logit": Spec("clf", lambda p, rs: _linear(
        LogisticRegression(C=p.get("C", 0.1), max_iter=2000)),
        [{"C": 0.01}, {"C": 0.1}, {"C": 1.0}]),
    "rf": Spec("clf", lambda p, rs: make_pipeline(SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=200, max_depth=p.get("max_depth", 6),
                               min_samples_leaf=p.get("min_samples_leaf", 50),
                               max_features="sqrt", random_state=rs, n_jobs=-1)),
        [{"max_depth": 4, "min_samples_leaf": 100}, {"max_depth": 8, "min_samples_leaf": 50}]),
    "hgb": Spec("clf", lambda p, rs: HistGradientBoostingClassifier(
        max_iter=p.get("max_iter", 200), learning_rate=p.get("learning_rate", 0.03),
        max_depth=p.get("max_depth", 3), min_samples_leaf=p.get("min_samples_leaf", 100),
        l2_regularization=1.0, random_state=rs),
        [{"max_depth": 2, "max_iter": 150}, {"max_depth": 3, "max_iter": 200},
         {"max_depth": 4, "max_iter": 300, "learning_rate": 0.02}]),
    "xgb": Spec("clf", _xgb_clf,
        [{"max_depth": 2}, {"max_depth": 3, "min_child_weight": 50}]),

    # ---------------- volatility (regression on log forward vol) ----------------
    "ewma": Spec("reg", lambda p, rs: EWMABaseline(), [{}]),
    "har": Spec("reg", lambda p, rs: make_pipeline(
        ColumnTransformer([("har", SimpleImputer(strategy="median"), HAR_COLS)]),
        LinearRegression()), [{}]),
    "ridge": Spec("reg", lambda p, rs: _linear(Ridge(alpha=p.get("alpha", 10.0))),
        [{"alpha": 1.0}, {"alpha": 10.0}, {"alpha": 100.0}]),
    "hgb_reg": Spec("reg", lambda p, rs: HistGradientBoostingRegressor(
        max_iter=p.get("max_iter", 300), learning_rate=p.get("learning_rate", 0.03),
        max_depth=p.get("max_depth", 3), min_samples_leaf=p.get("min_samples_leaf", 100),
        l2_regularization=1.0, random_state=rs),
        [{"max_depth": 2}, {"max_depth": 3}, {"max_depth": 4, "max_iter": 400}]),
    "xgb_reg": Spec("reg", _xgb_reg, [{"max_depth": 2}, {"max_depth": 3}]),
}

# friendly aliases so configs can say "hgb"/"xgb" for either task
ALIASES = {("reg", "hgb"): "hgb_reg", ("reg", "xgb"): "xgb_reg"}


def get_spec(name: str, task: str) -> tuple[str, Spec]:
    key = ALIASES.get((task, name), name)
    spec = REGISTRY[key]
    if spec.task != task:
        raise ValueError(f"model {name!r} is not a {task} model")
    return key, spec
