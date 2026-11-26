"""Global feature attributions: SHAP for tree models, permutation importance otherwise."""
from __future__ import annotations

import numpy as np
import pandas as pd


def feature_importance(model, X: pd.DataFrame, y: pd.Series | None = None,
                       max_rows: int = 2000, seed: int = 0) -> pd.Series:
    Xs = X.sample(min(max_rows, len(X)), random_state=seed)
    est = model.steps[-1][1] if hasattr(model, "steps") else model
    try:
        import shap

        if not hasattr(model, "steps"):
            sv = shap.TreeExplainer(est).shap_values(Xs)
            if isinstance(sv, list):
                sv = sv[1]
            if sv.ndim == 3:
                sv = sv[..., 1]
            return pd.Series(np.abs(sv).mean(axis=0), index=Xs.columns,
                             name="mean_abs_shap").sort_values(ascending=False)
    except Exception:  # noqa: BLE001 - fall through to model-agnostic method
        pass
    from sklearn.inspection import permutation_importance

    ys = y.loc[Xs.index] if y is not None else None
    pi = permutation_importance(model, Xs, ys, n_repeats=5, random_state=seed)
    return pd.Series(pi.importances_mean, index=Xs.columns,
                     name="permutation_importance").sort_values(ascending=False)
