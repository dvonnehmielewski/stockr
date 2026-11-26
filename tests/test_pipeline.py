"""Tests focus on the failure modes that silently invalidate a backtest: look-ahead,
label leakage across train/test, mis-timed returns, and dirty data."""
import numpy as np
import pandas as pd
import pytest

from stockr import labels
from stockr.backtest import simulate, walk_forward
from stockr.config import Config, load_config
from stockr.data.align import align_asof
from stockr.data.quality import clean_prices
from stockr.evaluation.stats import diebold_mariano, stationary_bootstrap
from stockr.features import build_features
from stockr.models import PurgedKFold


def synthetic_prices(n=1800, seed=0):
    rng = np.random.default_rng(seed)
    vol = 0.01 * np.exp(np.cumsum(rng.normal(0, 0.05, n)) * 0.3)   # vol clustering
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, vol)))
    idx = pd.bdate_range("2000-01-03", periods=n)
    o = close * (1 + rng.normal(0, 0.002, n))
    hi = np.maximum(o, close) * (1 + rng.uniform(0, 0.008, n))
    lo = np.minimum(o, close) * (1 - rng.uniform(0, 0.008, n))
    return pd.DataFrame({"Open": o, "High": hi, "Low": lo, "Close": close,
                         "Volume": rng.integers(1e6, 5e6, n).astype(float),
                         "range_ok": True}, index=idx)


def synthetic_aux(index, seed=1):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"vix": 15 + np.cumsum(rng.normal(0, .5, len(index))).clip(-8, 40),
                         "vix3m": 17.0, "tnx": 3.0, "irx": 1.0, "baa10y": 2.0,
                         "t10y3m": 1.5}, index=index)


# ---------------- features & labels ----------------

def test_features_never_look_ahead():
    """Changing every price after day t must not change any feature at or before t."""
    px = synthetic_prices()
    aux = synthetic_aux(px.index)
    t = 1300
    before = build_features(px, aux).iloc[: t + 1]
    px2, aux2 = px.copy(), aux.copy()
    px2.iloc[t + 1:, :5] *= 3.7
    aux2.iloc[t + 1:] *= 2.0
    after = build_features(px2, aux2).iloc[: t + 1]
    pd.testing.assert_frame_equal(before, after)


def test_direction_label_and_unknown_tail():
    px = synthetic_prices(300)
    y = labels.direction(px["Close"], 5)
    assert y.iloc[-5:].isna().all()
    c = px["Close"].values
    np.testing.assert_array_equal(y.values[:-5], (c[5:] > c[:-5]).astype(float))


def test_forward_vol_uses_exactly_next_h_returns():
    px = synthetic_prices(200)
    c = px["Close"]
    v = labels.forward_realized_vol(c, 21)
    r = np.log(c).diff()
    t = 50
    expected = np.sqrt((r.iloc[t + 1:t + 22] ** 2).mean() * 252)
    assert v.iloc[t] == pytest.approx(expected)
    assert v.iloc[-21:].isna().all()


def test_triple_barrier_values():
    c = pd.Series([100, 101, 103, 99, 98, 97, 100, 100, 100.0])
    vol = pd.Series(0.20, index=c.index)       # 5-day barrier = 0.2*sqrt(5/252) ~ 2.8%
    tb = labels.triple_barrier(c, 5, vol)
    assert tb.iloc[0] == 1                      # +3% at t+2 before any -2.8%
    assert tb.iloc[2] == -1                     # 103 -> 99 is -3.9%


# ---------------- data layer ----------------

def test_cleaning_repairs_and_flags():
    px = synthetic_prices(400).drop(columns="range_ok")
    px.iloc[10, px.columns.get_loc("Open")] = 0            # bad open
    px.iloc[20, px.columns.get_loc("High")] = px["Low"].iloc[20] * 0.9   # high < low
    px.iloc[30, px.columns.get_loc("Volume")] = 0          # bad volume
    px.iloc[40, :4] = px["Close"].iloc[40]                 # flat bar
    px = pd.concat([px, px.iloc[[50]]])                    # duplicate date
    clean, rep = clean_prices(px)
    assert rep.duplicate_dates == 1 and rep.nonpositive_prices == 1
    assert rep.ohlc_repaired >= 1 and rep.volume_imputed == 1 and rep.flat_bars == 1
    assert (clean["High"] >= clean[["Open", "Close", "Low"]].max(axis=1) - 1e-12).all()
    assert not clean["range_ok"].iloc[40]
    assert clean.index.is_unique and len(clean) == 400


def test_asof_alignment_respects_release_lag():
    idx = pd.bdate_range("2021-01-04", periods=10)
    s = pd.Series(np.arange(10.0), index=idx, name="x")
    a = align_asof(idx, s, lag_bdays=1)
    assert np.isnan(a.iloc[0])
    np.testing.assert_array_equal(a.values[1:], s.values[:-1])  # yesterday's value today


# ---------------- validation scheme ----------------

def test_purged_kfold_has_no_label_overlap():
    cv = PurgedKFold(n_splits=4, horizon=5, embargo=10)
    for tr, te in cv.split(np.zeros(400)):
        lo, hi = te.min(), te.max()
        before, after = tr[tr < lo], tr[tr > hi]
        assert before.size == 0 or before.max() + 5 < lo        # purge
        assert after.size == 0 or after.min() > hi + 10          # embargo


def test_walk_forward_trains_only_on_realized_labels():
    px = synthetic_prices(2000)
    X = build_features(px).dropna(subset=["ret_252", "ma200_gap"])
    y = labels.direction(px["Close"], 5).reindex(X.index)
    cfg = Config()
    cfg.backtest.test_start = str(X.index[1200].date())
    cfg.backtest.min_train_days = 600
    cfg.backtest.retrain_every = 150
    preds, blocks = walk_forward(X, y, "logit", "clf", 5, cfg, verbose=False)
    pos = {d: i for i, d in enumerate(X.index)}
    for b in blocks:
        assert pos[pd.Timestamp(b.train_end)] + 5 < pos[pd.Timestamp(b.test_start)]
    assert preds.index.is_monotonic_increasing and preds.index.is_unique
    assert preds.between(0, 1).all()


def test_late_starting_feature_joins_without_crashing():
    """A series that starts mid-history (like VIX3M in 2007) must not break any model."""
    px = synthetic_prices(2000)
    X = build_features(px).dropna(subset=["ret_252", "ma200_gap"])
    X["late"] = np.where(np.arange(len(X)) > 1100, np.random.default_rng(0).normal(size=len(X)), np.nan)
    y = labels.direction(px["Close"], 5).reindex(X.index)
    cfg = Config()
    cfg.backtest.test_start = str(X.index[1000].date())
    cfg.backtest.min_train_days = 600
    cfg.backtest.retrain_every = 300
    preds, blocks = walk_forward(X, y, "hgb", "clf", 5, cfg, verbose=False)
    assert preds.notna().all()
    assert blocks[-1].n_features == blocks[0].n_features + 1


# ---------------- portfolio & stats ----------------

def test_weight_earns_next_day_return_with_costs():
    idx = pd.bdate_range("2020-01-01", periods=4)
    close = pd.Series([100, 110, 99, 99.0], index=idx)
    w = pd.Series([1.0, 0.0, 1.0, 1.0], index=idx)
    sim = simulate(w, close, cost_bps=10)
    # day0: hold through +10%, pay 10bp entry; day1: flat, pay exit; day2: re-enter
    np.testing.assert_allclose(sim["ret"].values[:3], [0.10 - 0.001, -0.001, -0.001])


def test_stationary_bootstrap_shape_and_range():
    idx = stationary_bootstrap(100, 10, 5, np.random.default_rng(0))
    assert idx.shape == (5, 100) and idx.min() >= 0 and idx.max() < 100


def test_diebold_mariano_detects_better_forecast():
    rng = np.random.default_rng(0)
    y = rng.normal(size=2000)
    good, bad = y + rng.normal(0, 0.5, 2000), y + rng.normal(0, 1.0, 2000)
    dm = diebold_mariano((y - good) ** 2, (y - bad) ** 2)
    assert dm["dm_stat"] < -5 and dm["p_value_two_sided"] < 1e-4


def test_config_toml_override(tmp_path):
    p = tmp_path / "c.toml"
    p.write_text('[portfolio]\ntarget_vol = 0.10\n[task]\nvol_horizon = 10\n')
    cfg = load_config(str(p))
    assert cfg.portfolio.target_vol == 0.10 and cfg.task.vol_horizon == 10
    p.write_text('[portfolio]\nnot_a_key = 1\n')
    with pytest.raises(KeyError):
        load_config(str(p))


# ---------------- regressions from the first live run ----------------

def test_asof_alignment_mixed_datetime_units():
    """Cached CSVs come back as datetime64[s]/[us]; live data as [ns]. Must still join."""
    idx = pd.DatetimeIndex(pd.bdate_range("2021-01-04", periods=10)).as_unit("ns")
    s = pd.Series(np.arange(10.0), index=idx.as_unit("s"), name="x")
    a = align_asof(idx, s, lag_bdays=1)
    np.testing.assert_array_equal(a.values[1:], s.values[:-1])


def test_store_roundtrip_then_align(tmp_path):
    from stockr.data.store import Store
    idx = pd.bdate_range("2021-01-04", periods=30)
    st = Store(str(tmp_path))
    st.get("fred_X", lambda start: pd.DataFrame({"X": np.arange(30.0)}, index=idx), "2021-01-01")
    cached = st.read("fred_X")
    a = align_asof(idx.as_unit("ns"), cached["X"], lag_bdays=1)
    assert a.notna().sum() == 29


def test_cli_exit_code_is_zero_on_success():
    from stockr.cli import main
    assert main(["quality", "--source", "csv"]) == 0
