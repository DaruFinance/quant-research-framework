"""Regime mode trades the user's strategy with choices made on training bars."""
import numpy as np
import pandas as pd
import pytest

import backtester as bt
from test_target_search import make_df


@pytest.fixture(autouse=True)
def _settings(monkeypatch, tmp_path):
    for name, value in dict(
        FOREX_MODE=False, TRADE_SESSIONS=False, USE_REGIME_SEG=True,
        USE_SL=True, USE_TP=True, SL_PERCENTAGE=1.0, TP_PERCENTAGE=3.0,
        OPTIMIZE_RRR=True, FEE_PCT=0.02, SLIPPAGE_PCT=0.03, FUNDING_FEE=0.01,
        RISK_AMOUNT=2_500.0, ACCOUNT_SIZE=100_000.0, MAX_HOLD_BARS=0,
        CLAMP_RESULTS=False, SHARPE_MODE="trade", OPT_METRIC="Sharpe",
        PRINT_EQUITY_CURVE=False, USE_MONTE_CARLO=False,
        LOOKBACK_RANGE=(12, 20), DEFAULT_LB=16, MIN_TRADES=1,
        BACKTEST_CANDLES=1_200, OOS_CANDLES=1_200, WFO_TRIGGER_VAL=600,
        WFO_TRIGGER_MODE="candles", ROBUSTNESS_SCENARIOS={"d": ("ENTRY_DRIFT",)},
        EXPORT_PATH=str(tmp_path / "ledger.csv"),
    ).items():
        monkeypatch.setattr(bt, name, value)


def momentum(df, lb):
    """A strategy with no moving average in it."""
    move = (df["close"].shift(1) - df["close"].shift(1 + lb)).to_numpy()
    return np.where(move > 0, 1, np.where(move < 0, -1, 0)).astype(np.int8)


def test_each_bar_takes_the_users_signal_at_its_regimes_lookback(monkeypatch):
    monkeypatch.setattr(bt, "create_raw_signals", momentum)
    df = make_df(900)
    regimes = pd.Series(np.resize(bt.REGIME_LABELS, len(df)))
    lbs = {"Uptrend": 12, "Downtrend": 17, "Ranging": None}
    raw = bt.create_regime_signals(df, lbs, regimes)
    for i, reg in enumerate(regimes):
        want = 0 if lbs[reg] is None else momentum(df, lbs[reg])[i]
        assert raw[i] == want


def test_search_and_walk_forward_never_leave_the_users_strategy(monkeypatch):
    """A strategy that never signals must never trade."""
    monkeypatch.setattr(bt, "create_raw_signals",
                        lambda df, lb: np.zeros(len(df), dtype=np.int8))
    monkeypatch.setattr(bt, "MIN_TRADES", 0)
    rets, *_ = bt.walk_forward(make_df(2_400), None, np.array([1.0]))
    assert len(rets) == 0
