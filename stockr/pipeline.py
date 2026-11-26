"""End-to-end research run: data -> features -> walk-forward models -> portfolios -> stats."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from . import labels
from .backtest import (fit_final, simulate, walk_forward, weights_buy_hold, weights_direction,
                       weights_vol_target, weights_vol_target_tilt)
from .config import Config
from .data import MarketData, load_market_data
from .evaluation import (auc_ci, diebold_mariano, direction_metrics, feature_importance, perf,
                         sharpe_diff_ci, vol_metrics)
from .features import build_features


def _log(msg):
    print(f"[stockr] {msg}")


def prepare(cfg: Config, source: str | None = None):
    md: MarketData = load_market_data(cfg, source)
    X = build_features(md.prices, md.aux)
    core = ["ret_252", "ma200_gap", "rv_63", "vol_of_vol_63"]
    X = X[X[core].notna().all(axis=1)]
    close = md.prices["Close"]
    Hd, Hv = cfg.task.direction_horizon, cfg.task.vol_horizon
    y_dir = labels.direction(close, Hd).reindex(X.index)
    y_vol = np.log(labels.forward_realized_vol(close, Hv) + 1e-4).reindex(X.index)
    return md, X, y_dir, y_vol


def run_research(cfg: Config, source: str | None = None) -> dict:
    md, X, y_dir, y_vol = prepare(cfg, source)
    Hd, Hv = cfg.task.direction_horizon, cfg.task.vol_horizon
    ev = cfg.eval
    _log(f"{len(X):,} rows x {X.shape[1]} features, {X.index[0].date()}..{X.index[-1].date()}")
    _log("data quality:\n  " + md.quality.summary().replace("\n", "\n  "))

    # ---------- direction ----------
    _log(f"direction models ({Hd}-day sign), walk-forward from {cfg.backtest.test_start}")
    dir_preds, dir_blocks, dir_metrics = {}, {}, {}
    for name in cfg.model.direction_models:
        p, blocks = walk_forward(X, y_dir, name, "clf", Hd, cfg)
        dir_preds[p.name], dir_blocks[p.name] = p, [asdict(b) for b in blocks]
        m = direction_metrics(y_dir, p)
        d = pd.concat([y_dir, p], axis=1).dropna()
        m["auc_bootstrap"] = auc_ci(d.iloc[:, 0], d.iloc[:, 1], ev.mean_block, ev.n_bootstrap)
        dir_metrics[p.name] = m

    # ---------- volatility ----------
    _log(f"volatility models ({Hv}-day realized vol)")
    vol_preds, vol_blocks, vol_metrics_ = {}, {}, {}
    for name in cfg.model.vol_models:
        p, blocks = walk_forward(X, y_vol, name, "reg", Hv, cfg)
        vol_preds[p.name], vol_blocks[p.name] = p, [asdict(b) for b in blocks]
    base = vol_preds["ewma"]
    for k, p in vol_preds.items():
        m = vol_metrics(y_vol, p, base)
        d = pd.concat([y_vol, p, base], axis=1).dropna()
        if k != "ewma":
            m["dm_vs_ewma"] = diebold_mariano((d.iloc[:, 0] - d.iloc[:, 1]) ** 2,
                                              (d.iloc[:, 0] - d.iloc[:, 2]) ** 2, Hv)
        vol_metrics_[k] = m

    # ---------- portfolios ----------
    idx = pd.concat(list(dir_preds.values()) + list(vol_preds.values()), axis=1).dropna().index
    close = md.prices["Close"]
    dkey = "hgb" if cfg.model.direction_primary == "hgb" else cfg.model.direction_primary
    vkey = {"hgb": "hgb_reg", "xgb": "xgb_reg"}.get(cfg.model.vol_primary, cfg.model.vol_primary)
    p_up = dir_preds[dkey].reindex(idx)
    vol_f = np.exp(vol_preds[vkey].reindex(idx))
    # point-in-time threshold: long-run share of up periods among labels already realized
    thr = y_dir.shift(Hd).expanding().mean().reindex(idx)
    pc = cfg.portfolio
    weights = {
        "buy_hold": weights_buy_hold(idx),
        "direction": weights_direction(p_up, thr),
        "vol_target": weights_vol_target(vol_f, pc),
        "vol_target_tilt": weights_vol_target_tilt(vol_f, p_up, thr, pc),
    }
    sims = {k: simulate(w, close, pc.cost_bps).iloc[:-1] for k, w in weights.items()}
    port = {k: perf(s) for k, s in sims.items()}
    bh = sims["buy_hold"]["ret"]
    for k in ("direction", "vol_target", "vol_target_tilt"):
        port[k]["sharpe_vs_buy_hold"] = sharpe_diff_ci(sims[k]["ret"], bh, ev.mean_block,
                                                       ev.n_bootstrap)

    # ---------- explanations (final models on all history) ----------
    _log("fitting final models for explanations")
    expl = {}
    for name, task, y, H in ((dkey, "clf", y_dir, Hd), ("hgb", "reg", y_vol, Hv)):
        m, params, cols = fit_final(X, y, name, task, H, cfg)
        imp = feature_importance(m, X.loc[y.notna(), cols], y[y.notna()])
        expl[f"{task}:{name}"] = {"params": params, "method": imp.name,
                                  "top": imp.head(15).round(5).to_dict()}

    table = pd.DataFrame({"close": close.reindex(idx), "y_up": y_dir.reindex(idx),
                          "realized_vol_fwd": np.exp(y_vol.reindex(idx)), "threshold": thr})
    for k, p in dir_preds.items():
        table[f"p_up_{k}"] = p.reindex(idx)
    for k, p in vol_preds.items():
        table[f"vol_fcst_{k}"] = np.exp(p.reindex(idx))
    for k, s in sims.items():
        table[f"w_{k}"] = s["weight"]
        table[f"ret_{k}"] = s["ret"]
        table[f"equity_{k}"] = s["equity"]

    return {
        "meta": {"sources": md.sources, "rows": len(X), "n_features": X.shape[1],
                 "features": list(X.columns), "test_start": str(idx[0].date()),
                 "test_end": str(idx[-2].date()), "direction_primary": dkey,
                 "vol_primary": vkey, "quality": md.quality.to_dict()},
        "direction": dir_metrics, "volatility": vol_metrics_, "portfolio": port,
        "explain": expl, "blocks": {"direction": dir_blocks, "volatility": vol_blocks},
        "_table": table,
    }
