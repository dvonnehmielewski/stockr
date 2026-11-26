"""Command line interface.

    stockr quality                 # fetch/clean data and print the quality report
    stockr run-all                 # full research run -> results/
    stockr predict --log           # today's signal; append to signals/log.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import load_config


def cmd_quality(cfg, source):
    from .data import load_market_data

    md = load_market_data(cfg, source)
    print(f"sources: {md.sources}")
    print(md.quality.summary())
    if not md.aux.empty:
        print("aux coverage:\n" + md.aux.notna().mean().round(3).to_string())


def cmd_run_all(cfg, source):
    from .pipeline import run_research
    from .reporting.report import write_report

    res = run_research(cfg, source)
    out = write_report(res, cfg.out_dir)
    show = {k: res[k] for k in ("direction", "volatility", "portfolio")}
    print(json.dumps(show, indent=1, default=str)[:6000])
    print(f"[stockr] report written to {out}/REPORT.md")


def cmd_predict(cfg, source, log: bool):
    from .backtest import fit_final, weights_vol_target_tilt
    from .pipeline import prepare

    md, X, y_dir, y_vol = prepare(cfg, source)
    Hd, Hv = cfg.task.direction_horizon, cfg.task.vol_horizon
    dm, _, dcols = fit_final(X, y_dir, cfg.model.direction_primary, "clf", Hd, cfg)
    vm, _, vcols = fit_final(X, y_vol, cfg.model.vol_primary, "reg", Hv, cfg)
    last = X.iloc[[-1]]
    p_up = float(dm.predict_proba(last[dcols])[0, 1])
    vol = float(np.exp(vm.predict(last[vcols])[0]))
    thr = float(y_dir.dropna().mean())
    w = float(weights_vol_target_tilt(pd.Series([vol]), pd.Series([p_up]), thr,
                                      cfg.portfolio).iloc[0])
    row = {"as_of": str(last.index[0].date()), "close": round(float(md.prices["Close"].iloc[-1]), 2),
           "p_up_5d": round(p_up, 4), "base_rate": round(thr, 4),
           "vol_forecast_21d": round(vol, 4), "target_weight": round(w, 3),
           "price_source": md.sources["prices"],
           "sources_loaded": len(md.sources)}
    print(json.dumps(row, indent=2))
    if log:
        path = Path("signals/log.csv")
        path.parent.mkdir(exist_ok=True)
        df = pd.DataFrame([row])
        if path.exists():
            old = pd.read_csv(path)
            df = pd.concat([old[old["as_of"] != row["as_of"]], df])
        df.to_csv(path, index=False)
    return row


def main(argv=None):
    ap = argparse.ArgumentParser(prog="stockr", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["quality", "run-all", "predict"])
    ap.add_argument("--config", help="TOML file overriding defaults")
    ap.add_argument("--source", choices=["auto", "yahoo", "csv"])
    ap.add_argument("--out-dir")
    ap.add_argument("--log", action="store_true", help="predict: append to signals/log.csv")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    if a.out_dir:
        cfg.out_dir = a.out_dir
    if a.command == "quality":
        cmd_quality(cfg, a.source)
    elif a.command == "run-all":
        cmd_run_all(cfg, a.source)
    else:
        cmd_predict(cfg, a.source, a.log)
    return 0   # console script passes this to sys.exit; any non-int would mean failure


if __name__ == "__main__":
    main()
