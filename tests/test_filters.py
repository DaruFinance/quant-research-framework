"""Regime and direction filters learned on the training bars."""
import numpy as np
import pytest

import backtester as bt
from test_target_search import make_df, _settings  # noqa: F401  (autouse)


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name in ("blocked_regimes", "blocked_directions"):
        monkeypatch.setattr(bt, name, set())
    monkeypatch.setattr(bt, "blocked_pairs", {})


def _losing(side, n=60):
    return [(side, i, i + 1, 100.0, 100.0) for i in range(n)], [-0.01] * n


@pytest.mark.parametrize("side,name", [(1, "long"), (-1, "short")])
def test_a_losing_direction_is_blocked(monkeypatch, side, name):
    monkeypatch.setattr(bt, "FILTER_DIRECTIONS", True)
    bt.evaluate_filters(*_losing(side))
    assert bt.blocked_directions == {name}


def test_a_losing_regime_and_pair_are_blocked(monkeypatch):
    trades, rets = _losing(-1)
    regimes = np.array(["Uptrend"] * 100)
    monkeypatch.setattr(bt, "FILTER_REGIMES", True)
    bt.evaluate_filters(trades, rets, regimes)
    assert bt.blocked_regimes == {"Uptrend"}
    monkeypatch.setattr(bt, "FILTER_DIRECTIONS", True)
    bt.evaluate_filters(trades, rets, regimes)
    assert bt.blocked_pairs == {"Uptrend": {"short"}}


def test_a_blocked_entry_still_closes_the_open_position(monkeypatch):
    monkeypatch.setattr(bt, "FILTER_DIRECTIONS", True)
    bt.blocked_directions.add("short")
    sig = np.array([0, 1, 0, 3, 0, 1, 0, 3], dtype=np.int8)
    assert bt.filter_signals(sig).tolist() == [0, 1, 0, 2, 0, 1, 0, 2]
    df = make_df(1_500)
    dfi = bt.compute_indicators(df, 16)
    codes = bt.parse_signals(bt.create_raw_signals(dfi, 16), dfi["time"])
    both = [t for t in bt.backtest(dfi, codes)[0] if t[0] == 1]
    longs = bt.backtest(dfi, bt.filter_signals(codes))[0]
    assert len(both) > 5
    assert [t[:7] for t in longs] == [t[:7] for t in both]


def test_the_direction_filter_works_without_regimes(monkeypatch, tmp_path):
    for name, value in dict(FILTER_DIRECTIONS=True, USE_WFO=False,
                            BACKTEST_CANDLES=2_500, OOS_CANDLES=1_000,
                            EXPORT_PATH=str(tmp_path / "l.csv")).items():
        monkeypatch.setattr(bt, name, value)
    monkeypatch.setattr(bt, "evaluate_filters",
                        lambda *a, **k: bt.blocked_directions.add("short"))
    seen = []
    backtest = bt.backtest
    monkeypatch.setattr(bt, "backtest", lambda *a, **k: seen.append(backtest(*a, **k)) or seen[-1])
    bt.classic_single_run(make_df(3_500))
    assert seen[-1][0] and {t[0] for t in seen[-1][0]} == {1}
