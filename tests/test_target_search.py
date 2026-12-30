"""The target multiple is chosen by backtest, after costs, and carried on."""
import numpy as np
import pandas as pd
import pytest

import backtester as bt


def make_df(n, seed=5, vol=0.004):
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0, vol, n)))
    open_ = np.concatenate(([100.0], close[:-1]))
    wick = 1 + np.abs(rng.normal(0, vol / 2, (2, n)))
    return pd.DataFrame({
        "time": pd.date_range("2022-01-01", periods=n, freq="h", tz="UTC"),
        "open": open_, "high": np.maximum(open_, close) * wick[0],
        "low": np.minimum(open_, close) / wick[1], "close": close,
    })


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    for name, value in dict(
        FOREX_MODE=False, TRADE_SESSIONS=False, USE_REGIME_SEG=False,
        USE_SL=True, USE_TP=True, SL_PERCENTAGE=1.0, TP_PERCENTAGE=3.0,
        OPTIMIZE_RRR=True, FEE_PCT=0.02, SLIPPAGE_PCT=0.03, FUNDING_FEE=0.01,
        RISK_AMOUNT=2_500.0, ACCOUNT_SIZE=100_000.0, MAX_HOLD_BARS=0,
        CLAMP_RESULTS=False, SHARPE_MODE="trade", OPT_METRIC="Sharpe",
        PRINT_EQUITY_CURVE=False, USE_MONTE_CARLO=False,
        LOOKBACK_RANGE=(12, 24), DEFAULT_LB=16, MIN_TRADES=1,
    ).items():
        monkeypatch.setattr(bt, name, value)


def _signals(df, lb):
    dfi = bt.compute_indicators(df, lb)
    return dfi, bt.parse_signals(bt.create_raw_signals(dfi, lb), dfi["time"])


def test_search_keeps_the_multiple_with_the_best_net_result():
    chosen = set()
    for seed in range(12):
        df = make_df(1_500, seed)
        dfi, sig = _signals(df, 16)
        net = {}
        for rrr in (1, 2, 3):
            bt.TP_PERCENTAGE = float(rrr)
            net[rrr] = bt.backtest(dfi, sig)[1]["ROI"]
        bt.TP_PERCENTAGE = 3.0
        rrr, (_, met, *_), _ = bt._search_target(dfi, sig)
        assert met["ROI"] == max(net.values()) == net[rrr]
        assert met["RRR"] == rrr
        assert (bt.TP_PERCENTAGE, bt.USE_TP) == (3.0, True)
        chosen.add(rrr)
    assert len(chosen) > 1          # the data do exercise the choice


def test_optimiser_reports_the_metrics_of_the_searched_target():
    for seed in range(6):
        df = make_df(1_500, seed)
        lb, met = bt.optimiser(df, range(12, 24), "Sharpe", 1)
        dfi, sig = _signals(df, lb)
        rrr, (_, expected, *_), _ = bt._search_target(dfi, sig)
        assert met == expected


def test_costs_can_change_the_chosen_multiple(monkeypatch):
    """The search sees funding, which grows with the holding time: a high rate
    moves the choice for at least one sample path."""
    moved = 0
    for seed in range(12):
        dfi, sig = _signals(make_df(1_500, seed), 16)
        monkeypatch.setattr(bt, "FUNDING_FEE", 0.0)
        free = bt._search_target(dfi, sig)[0]
        monkeypatch.setattr(bt, "FUNDING_FEE", 0.2)
        moved += free != bt._search_target(dfi, sig)[0]
    assert moved


# --- walk-forward ----------------------------------------------------------
WFO = dict(BACKTEST_CANDLES=1_200, OOS_CANDLES=1_800, USE_WFO=True,
           WFO_TRIGGER_MODE="candles", WFO_TRIGGER_VAL=600,
           ROBUSTNESS_SCENARIOS={"fee": ("FEE_SHOCK",)})


@pytest.mark.parametrize("mode,val", [("candles", 600), ("trades", 15)])
def test_every_run_of_a_window_uses_the_target_found_in_training(
        monkeypatch, tmp_path, mode, val):
    for name, value in dict(WFO, WFO_TRIGGER_MODE=mode, WFO_TRIGGER_VAL=val,
                            EXPORT_PATH=str(tmp_path / "t.csv")).items():
        monkeypatch.setattr(bt, name, value)
    found, used, searching = [], [], []
    optimiser, backtest = bt.optimiser, bt.backtest

    def spy_optimiser(*a, **k):
        searching.append(1)
        lb, met = optimiser(*a, **k)
        searching.pop()
        found.append(met["RRR"])
        used.append(set())
        return lb, met

    def spy_backtest(*a, **k):
        if not searching:
            used[-1].add(bt.TP_PERCENTAGE)
        return backtest(*a, **k)

    monkeypatch.setattr(bt, "optimiser", spy_optimiser)
    monkeypatch.setattr(bt, "backtest", spy_backtest)
    bt.walk_forward(make_df(3_000, seed=3), None, np.array([1.0]))
    assert set(found) != {3}                        # not just the default
    assert used == [{rrr * bt.SL_PERCENTAGE} for rrr in found]
    assert bt.TP_PERCENTAGE == 3.0


def test_window_result_equals_a_direct_backtest_with_the_found_target(
        monkeypatch, tmp_path):
    for name, value in dict(WFO, EXPORT_PATH=str(tmp_path / "t.csv")).items():
        monkeypatch.setattr(bt, name, value)
    df = make_df(3_000, seed=3)
    rets, *_ = bt.walk_forward(df, None, np.array([1.0]))
    expected = []
    for start in range(1_200, 3_000, 600):
        lb, met = bt.optimiser(df.iloc[start - 1_200:start].reset_index(drop=True),
                               range(12, 24), "Sharpe", 1)
        dfi, sig = _signals(df.iloc[start:start + 600].reset_index(drop=True), lb)
        with bt._target(met["RRR"]):
            expected.extend(bt.backtest(dfi, sig)[3])
    assert rets == pytest.approx(expected, rel=1e-12)
