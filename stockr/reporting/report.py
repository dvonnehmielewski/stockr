"""Write results: Power BI-ready CSV, metrics JSON, charts, and a Markdown report."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

COLORS = {"buy_hold": "#8a8f98", "direction": "#d1495b", "vol_target": "#1f6feb",
          "vol_target_tilt": "#2a9d8f"}
LABELS = {"buy_hold": "Buy & hold", "direction": "Direction signal (long/cash)",
          "vol_target": "Volatility targeting", "vol_target_tilt": "Vol targeting + direction tilt"}


def _style(ax, title):
    ax.set_title(title, fontsize=11, loc="left")
    ax.grid(alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def charts(res: dict, out: Path) -> None:
    t = res["_table"]
    figs = out / "figures"
    figs.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4.6))
    for k in ("buy_hold", "direction", "vol_target", "vol_target_tilt"):
        ax.plot(t.index, t[f"equity_{k}"], label=LABELS[k], color=COLORS[k], lw=1.5)
    ax.set_yscale("log")
    ax.set_ylabel("Growth of $1 (log)")
    _style(ax, "Out-of-sample walk-forward backtest, S&P 500 (after costs)")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(figs / "equity_curves.png", dpi=150); plt.close(fig)

    vk = res["meta"]["vol_primary"]
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t.index, t["realized_vol_fwd"], color="#8a8f98", lw=0.9, label="Realized (next 21d)")
    ax.plot(t.index, t[f"vol_fcst_{vk}"], color="#1f6feb", lw=1.1, label=f"Forecast ({vk})")
    ax.set_ylabel("Annualized volatility")
    _style(ax, "Volatility forecast vs. what actually happened")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout(); fig.savefig(figs / "vol_forecast.png", dpi=150); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 3.8))
    for col in [c for c in t.columns if c.startswith("p_up_")]:
        d = t[["y_up", col]].dropna()
        roll = [roc_auc_score(d["y_up"].iloc[i - 252:i], d[col].iloc[i - 252:i])
                for i in range(252, len(d), 21)]
        ax.plot(d.index[252::21][:len(roll)], roll, lw=1.1, label=col[5:])
    ax.axhline(0.5, color="black", lw=0.8, ls="--")
    ax.set_ylabel("Trailing 1y AUC")
    _style(ax, "Direction models: rolling out-of-sample AUC (0.5 = coin flip)")
    ax.legend(frameon=False, fontsize=9, ncol=4)
    fig.tight_layout(); fig.savefig(figs / "rolling_auc.png", dpi=150); plt.close(fig)

    items = list(res["explain"].items())
    fig, axes = plt.subplots(1, len(items), figsize=(11, 4.6))
    for ax, (k, e) in zip(np.atleast_1d(axes), items):
        s = pd.Series(e["top"]).head(12)[::-1]
        ax.barh(s.index, s.values, color="#1f6feb")
        _style(ax, f"{k} ({e['method'].replace('_', ' ')})")
        ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout(); fig.savefig(figs / "feature_importance.png", dpi=150); plt.close(fig)


def _md_table(rows: list[list], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def markdown(res: dict) -> str:
    m = res["meta"]
    pct = lambda x: f"{x:.1%}"  # noqa: E731
    d_rows = [[k, v["roc_auc"], f"[{v['auc_bootstrap']['ci95'][0]}, {v['auc_bootstrap']['ci95'][1]}]",
               v["auc_bootstrap"]["p_value_auc_le_0.5"], v["brier"], v["brier_climatology"]]
              for k, v in res["direction"].items()]
    v_rows = [[k, v["r2_oos_vs_baseline"], v["qlike"], v["corr"],
               v.get("dm_vs_ewma", {}).get("dm_stat", "—"),
               v.get("dm_vs_ewma", {}).get("p_value_two_sided", "—")]
              for k, v in res["volatility"].items()]
    p_rows = []
    for k, v in res["portfolio"].items():
        s = v.get("sharpe_vs_buy_hold", {})
        p_rows.append([LABELS[k], pct(v["cagr"]), pct(v["ann_vol"]), v["sharpe"],
                       pct(v["max_drawdown"]), v["calmar"],
                       f"{s['sharpe_diff']:+} [{s['ci95'][0]}, {s['ci95'][1]}]" if s else "—"])
    return f"""# Stockr research report

Out-of-sample period **{m['test_start']} to {m['test_end']}** · {m['rows']:,} trading days of
history · {m['n_features']} features · data: {', '.join(f'{k}={v}' for k, v in m['sources'].items())}

## 1. Can we predict the direction of the next 5 days?

{_md_table(d_rows, ['model', 'AUC', '95% CI (block bootstrap)', 'p (AUC ≤ 0.5)', 'Brier', 'Brier, base rate'])}

## 2. Can we forecast volatility over the next 21 days?

R² is out-of-sample relative to the EWMA (RiskMetrics) baseline. Diebold-Mariano < 0 means lower
error than EWMA.

{_md_table(v_rows, ['model', 'R² vs EWMA', 'QLIKE', 'corr', 'DM stat', 'p-value'])}

## 3. Does it make money after 5 bps costs?

{_md_table(p_rows, ['strategy', 'CAGR', 'vol', 'Sharpe', 'max DD', 'Calmar', 'ΔSharpe vs B&H [95% CI]'])}

![equity](figures/equity_curves.png)
![vol](figures/vol_forecast.png)
![auc](figures/rolling_auc.png)
![importance](figures/feature_importance.png)
"""


def write_report(res: dict, out_dir: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t = res["_table"].copy()
    t.index.name = "date"
    t.round(6).to_csv(out / "predictions.csv")       # Power BI: Get Data > Text/CSV
    body = {k: v for k, v in res.items() if not k.startswith("_")}
    (out / "metrics.json").write_text(json.dumps(body, indent=2, default=str))
    charts(res, out)
    (out / "REPORT.md").write_text(markdown(res))
    return out
