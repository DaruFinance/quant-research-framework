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


REGIMES3 = ("Uptrend", "Downtrend", "Ranging")


def test_a_trade_keeps_the_target_of_the_regime_it_was_opened_in():
    df = pd.DataFrame({"time": pd.date_range("2024-01-01 01:00", periods=212, freq="h", tz="UTC"),
                       "open": 100.0, "high": 100.1, "low": 99.9, "close": 100.0})
    df.loc[205, "high"] = 102.5          # above 2x, below 3x
    sig = np.zeros(len(df), dtype=np.int8)
    sig[203] = 1
    for entry_regime, exit_bar in (("Uptrend", 205), ("Downtrend", 211)):
        regimes = np.array([entry_regime] * 205 + ["Ranging"] * 7)
        tp = bt._regime_targets(regimes, {"Uptrend": 2, "Downtrend": 3, "Ranging": 1})
        trades = bt.backtest(df, sig, tp_by_bar=tp)[0]
        assert [(t[1], t[2]) for t in trades] == [(203, exit_bar)]


def test_a_regime_without_a_chosen_target_uses_the_configured_one():
    tp = bt._regime_targets(np.array(REGIMES3), {"Uptrend": 2, "Downtrend": None})
    assert tp.tolist() == [2.0, 3.0, 3.0]
    assert bt._regime_targets(np.array(REGIMES3), {"Uptrend": None}) is None


@pytest.mark.parametrize("use_wfo", [False, True])
def test_targets_are_chosen_on_training_bars_only(monkeypatch, use_wfo):
    """Every backtest on test bars uses the multiples found in training."""
    monkeypatch.setattr(bt, "USE_WFO", use_wfo)
    df = make_df(2_400, seed=8)
    found, off_plan, searching = [], [], []
    search, backtest = bt.optimize_regimes_sequential, bt.backtest

    def spy_search(*a, **k):
        searching.append(1)
        out = search(*a, **k)
        searching.pop()
        found.append(out[1])
        return out

    def spy_backtest(dfi, sig, carry_in=None, tp_by_bar=None):
        if not searching and found:
            allowed = {float(v) for v in found[-1].values() if v is not None}
            if not set(np.unique(tp_by_bar)) <= allowed | {bt.TP_PERCENTAGE}:
                off_plan.append(dfi["time"].iloc[0])
            seen.append(len(dfi))
        return backtest(dfi, sig, carry_in, tp_by_bar)

    seen = []
    monkeypatch.setattr(bt, "optimize_regimes_sequential", spy_search)
    monkeypatch.setattr(bt, "backtest", spy_backtest)
    if use_wfo:
        bt.walk_forward(df, None, np.array([1.0]))
    else:
        bt.classic_single_run(df)
        bt.signals_cache["df"] = df
        bt.run_robustness_tests()
    assert seen and not off_plan
    assert any(v not in (None, 3) for d in found for v in d.values())


def test_changing_the_test_bars_cannot_change_the_first_test_trade_target(monkeypatch):
    monkeypatch.setattr(bt, "USE_WFO", False)
    df = make_df(2_400, seed=8)
    crash = df.copy()
    tail = crash.index[2_000:]
    crash.loc[tail, ["open", "high", "low", "close"]] *= np.linspace(1, 0.4, len(tail))[:, None]
    ledgers = []
    for frame in (df, crash):
        bt.classic_single_run(frame)
        trades = bt.backtest_continuous_regime(
            frame.iloc[1_200:].reset_index(drop=True),
            bt.signals_cache["best_lbs"], bt.signals_cache["best_rrrs"])[0]
        ledgers.append([tuple(t) for t in trades if t[2] < 799])
    assert ledgers[0] and ledgers[0] == ledgers[1]


def test_drawdown_limit_applies_in_the_regime_search(monkeypatch):
    monkeypatch.setattr(bt, "dd_constraint", 0.0)
    lbs, _ = bt.optimize_regimes_sequential(make_df(1_200))
    assert set(lbs.values()) == {None}


@pytest.mark.parametrize("wfo", [False, True])
def test_the_lookback_stress_moves_every_label_the_same_way(monkeypatch, wfo):
    lbs = {"Uptrend": 14, "Downtrend": 15, "Ranging": 16}
    rrrs = dict.fromkeys(lbs, 3)
    seen = []
    real = bt.create_regime_signals
    monkeypatch.setattr(bt, "create_regime_signals",
                        lambda df, used, regimes: seen.append(dict(used)) or real(df, used, regimes))
    monkeypatch.setattr(bt, "optimize_regimes_sequential", lambda *a, **k: (dict(lbs), dict(rrrs)))
    monkeypatch.setattr(bt, "ROBUSTNESS_SCENARIOS", {"v": ("INDICATOR_VARIANCE",)})
    df = make_df(2_400)
    if wfo:
        bt.walk_forward(df, None, np.array([1.0]))
    else:
        monkeypatch.setattr(bt, "USE_WFO", False)
        bt.classic_single_run(df)
        bt.run_robustness_tests()
    moves = {tuple(used[r] - lbs[r] for r in lbs) for used in seen}
    assert (0, 0, 0) in moves and len(moves) == 2
    assert moves - {(0, 0, 0)} <= {(1, 1, 1), (-1, -1, -1)}
