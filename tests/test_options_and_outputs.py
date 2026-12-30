"""Options that are off by default, outputs that no other test reads, and small
data cases. Expected values come from hand calculation, from a table of made-up
results, or from a second calculation written here."""
import contextlib
import io
import random

import numpy as np
import pandas as pd
import pytest

import backtester as bt
from test_target_search import make_df

LABELS = ("Uptrend", "Downtrend", "Ranging")


@pytest.fixture(autouse=True)
def _settings(monkeypatch, tmp_path):
    for name, value in dict(
        FOREX_MODE=False, TRADE_SESSIONS=False, USE_REGIME_SEG=False,
        USE_SL=False, USE_TP=False, SL_PERCENTAGE=1.0, TP_PERCENTAGE=3.0,
        OPTIMIZE_RRR=True, FEE_PCT=0.0, SLIPPAGE_PCT=0.0, FUNDING_FEE=0.0,
        RISK_AMOUNT=1_000.0, ACCOUNT_SIZE=100_000.0, MAX_HOLD_BARS=0,
        CLAMP_RESULTS=False, SHARPE_MODE="trade", OPT_METRIC="Sharpe",
        CONFLUENCES=None, MASK_EXITS=False, SMART_OPTIMIZATION=False,
        FILTER_REGIMES=False, FILTER_DIRECTIONS=False, USE_OOS2=False,
        PRINT_EQUITY_CURVE=False, USE_MONTE_CARLO=False, OVERFIT_REPORT=False,
        EMIT_OPT_SURFACE=False, EMIT_OPT_SURFACE_SL=False, dd_constraint=None,
        LOOKBACK_RANGE=(12, 20), DEFAULT_LB=16, MIN_TRADES=1,
        BACKTEST_CANDLES=1_200, OOS_CANDLES=1_200, USE_WFO=True,
        WFO_TRIGGER_MODE="candles", WFO_TRIGGER_VAL=500, WFO_WINDOW_MODE="rolling",
        EXPORT_PATH=str(tmp_path / "ledger.csv"),
    ).items():
        monkeypatch.setattr(bt, name, value)


# --- small runs, by hand ----------------------------------------------------
def path(opens, highs=None, lows=None):
    o = np.asarray(opens, dtype=float)
    return pd.DataFrame({
        "time": pd.date_range("2024-01-01 01:00", periods=len(o), freq="h", tz="UTC"),
        "open": o, "high": o if highs is None else highs,
        "low": o if lows is None else lows, "close": o})


def trades_of(returns):
    """Long trades, one bar each, that return the given fractions of 1,000."""
    opens, sig = [], []
    for r in returns:
        opens += [100.0, 100.0 * (1 + r)]
        sig += [1, 2]
    return bt.backtest(path(opens + [100.0]), np.array(sig + [0], dtype=np.int8))


def test_a_run_without_trades():
    trades, met, eq, rets, _ = trades_of([])
    assert len(trades) == len(rets) == 0
    assert met == dict(Trades=0, ROI=0.0, PF=np.inf, WinRate=0.0, Exp=0.0,
                       Sharpe=0.0, MaxDrawdown=0.0, Consistency=0.0)
    assert list(eq) == [1.0]


def test_a_run_with_one_trade():
    _, met, eq, rets, _ = trades_of([0.5])
    assert list(rets) == pytest.approx([0.005])
    assert (met["Trades"], met["WinRate"], met["Sharpe"], met["MaxDrawdown"]) == (1, 1.0, 0.0, 0.0)
    assert met["Exp"] == pytest.approx(0.005)
    assert list(eq) == pytest.approx([1.0, 1.005])


def test_a_run_with_two_trades():
    met = trades_of([0.5, 0.25])[1]
    mean, sd = 0.00375, 0.00125
    assert met["Sharpe"] == pytest.approx(mean / sd * 2 ** 0.5)


def test_a_trade_of_zero_counts_as_a_loss_of_zero():
    met = trades_of([0.5, 0.0, -0.25])[1]
    assert met["WinRate"] == pytest.approx(1 / 3)
    assert met["PF"] == pytest.approx(2.0)
    assert met["Exp"] == pytest.approx(0.005 / 3 - 0.00125 * 2 / 3)


def test_trades_that_are_all_zero():
    met = trades_of([0.0, 0.0])[1]
    assert (met["WinRate"], met["Exp"], met["Sharpe"], met["ROI"]) == (0.0, 0.0, 0.0, 0.0)
    assert met["PF"] == trades_of([0.5, 0.0])[1]["PF"] == np.inf


def test_drawdown_counts_from_the_starting_capital():
    met = trades_of([-0.5, -0.25, 0.25])[1]
    assert met["MaxDrawdown"] == pytest.approx(0.0075)
    met = trades_of([0.5, -0.5, 1.0])[1]
    assert met["MaxDrawdown"] == pytest.approx(0.005 / 1.005)


@pytest.mark.parametrize("n", [1, 4, 5, 7, 13])
def test_consistency_weights_five_blocks_of_trades(n):
    r = [0.01 * (k * k % 11 - 4) for k in range(n)]
    met = trades_of(r)[1]
    size = [n // 5 + (k >= 5 - n % 5) for k in range(5)]        # later blocks take the rest
    ends = np.cumsum(size)
    blocks = [sum(r[e - s:e]) / 100 for e, s in zip(ends, size)]
    want = 0.6 * sum(a * b for a, b in zip((0.0117, 0.0317, 0.0861, 0.2341, 0.6364), blocks))
    assert met["Consistency"] == pytest.approx(want + 0.4 * sum(r) / 100)


def test_every_trade_is_leg_zero_of_its_own_group():
    df = path([100.0] * 12, highs=[100.0] * 6 + [104.0] + [100.0] * 5, lows=[100.0] * 9 + [95.0] + [100.0] * 2)
    # exit by signal, by flip in both directions, by target, by stop, at the end
    sig = np.array([1, 2, 3, 1, 3, 1, 0, 3, 4, 1, 3, 0], dtype=np.int8)
    bt.USE_SL = bt.USE_TP = True
    trades = bt.backtest(df, sig)[0]
    assert [(t[0], t[1], t[2]) for t in trades] == [
        (1, 0, 1), (-1, 2, 3), (1, 3, 4), (-1, 4, 5), (1, 5, 6), (-1, 7, 8), (1, 9, 9), (-1, 10, 11)]
    assert [(t[7], t[8]) for t in trades] == [(0, k) for k in range(8)]


# --- options of the kernel --------------------------------------------------
@pytest.mark.parametrize("hold", [1, 3])
def test_a_position_is_closed_after_the_holding_limit(hold):
    bt.MAX_HOLD_BARS = hold
    opens = 100.0 + np.arange(12)
    for code, side in ((1, 1), (3, -1)):
        sig = np.zeros(12, dtype=np.int8)
        sig[2] = code
        trades, *_ = bt.backtest(path(opens), sig)
        (t,) = trades
        assert (t[0], t[1], t[2]) == (side, 2, 2 + hold)
        assert t[6] == pytest.approx(1_000 / 102 * side * hold)


@pytest.mark.parametrize("forex", [False, True])
@pytest.mark.parametrize("side,open_after,r", [
    (1, 97.0, -1.0), (1, 99.5, -0.5), (1, 104.0, 2.0), (1, 101.5, 1.5),
    (-1, 103.0, -1.0), (-1, 100.5, -0.5), (-1, 96.0, 2.0), (-1, 98.5, 1.5)])
def test_clamped_results_lie_between_the_stop_and_the_target(forex, side, open_after, r):
    """Entry at 100, stop distance 1, target distance 2: one R is a move of 1."""
    bt.CLAMP_RESULTS, bt.TP_PERCENTAGE, bt.FOREX_MODE = True, 2.0, forex
    bt.FEE_PCT = 0.1
    sig = np.array([1 if side == 1 else 3, 2 if side == 1 else 4, 0], dtype=np.int8)
    t = bt.backtest(path([100.0, open_after, open_after]), sig)[0][0]
    qty = 1.0 if forex else 10.0
    fees = qty * 0.001 * (100 + open_after)
    assert t[6] == pytest.approx(qty * r - fees)


def test_clamping_needs_a_stop_distance():
    bt.CLAMP_RESULTS, bt.SL_PERCENTAGE = True, 0.0
    t = bt.backtest(path([100.0, 90.0, 90.0]), np.array([1, 2, 0], dtype=np.int8))[0][0]
    assert t[6] == pytest.approx(-100.0)


@pytest.mark.parametrize("side,code,name", [(1, 2, "long"), (-1, 4, "short")])
def test_a_position_can_be_carried_in(side, code, name):
    bt.FEE_PCT, bt.FUNDING_FEE = 0.1, 0.05
    df = path([110.0] * 8 + [120.0, 120.0])                      # bar 7 is 08:00 UTC
    assert df["time"].iloc[7].hour == 8
    sig = np.zeros(10, dtype=np.int8)
    sig[8] = code
    (t,) = bt.backtest(df, sig, carry_in=(name, -3, 100.0))[0]
    assert (t[0], t[1], t[2], t[3], t[5]) == (side, -3, 8, 100.0, 10.0)
    costs = 1.0 + 1.2 + 10 * 110 * 0.0005
    assert t[6] == pytest.approx(side * 200.0 - costs)
    assert t[11] == pytest.approx(10 * 110 * 0.0005)
    bt.MAX_HOLD_BARS = 5
    (t,) = bt.backtest(df, np.zeros(10, dtype=np.int8), carry_in=(name, -3, 100.0))[0]
    assert t[2] == 2


def test_no_carried_position_unless_asked():
    assert bt.backtest(path([100.0] * 5), np.zeros(5, dtype=np.int8))[0] == []


@pytest.mark.parametrize("bar,entered", [(198, False), (199, False), (200, True), (201, True)])
def test_regime_runs_trade_from_bar_200(bar, entered):
    bt.USE_REGIME_SEG = True
    sig = np.zeros(210, dtype=np.int8)
    sig[bar] = 1
    assert [t[1] for t in bt.backtest(path([100.0] * 210), sig)[0]] == ([bar] if entered else [])


# --- signal filter ----------------------------------------------------------
@pytest.mark.parametrize("rule", ["RSIge50", "BW_filter"])
def test_a_confluence_removes_the_entries_it_forbids_and_nothing_else(monkeypatch, rule):
    df = make_df(800, seed=4)
    dfi = bt.compute_indicators(df, 13)
    raw = np.where(dfi["EMA_20"] > dfi["EMA_13"], 1, -1).astype(np.int8)
    monkeypatch.setitem(bt._runtime_state, "_last_df", dfi)     # as the bundled strategy does
    monkeypatch.setitem(bt._runtime_state, "_last_lb", 13)
    plain = bt.parse_signals(raw, dfi["time"])
    monkeypatch.setattr(bt, "CONFLUENCES", rule)
    codes = bt.make_codes(dfi, raw, 13)
    got = bt.parse_signals(raw, dfi["time"])
    want = [c if codes[i] else 0 for i, c in enumerate(plain)]
    assert got.tolist() == want
    assert 0 < np.count_nonzero(got) < np.count_nonzero(plain)


@pytest.mark.parametrize("mask", [False, True])
def test_the_confluence_can_also_hold_back_exits(monkeypatch, mask):
    codes = np.array([0, 1, 3, 0, 1, 3, 0, 1, 3, 0, 1, 3], dtype=np.int8)
    plain = np.array([1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4], dtype=np.int8)
    monkeypatch.setattr(bt, "CONFLUENCES", "RSIge50")
    monkeypatch.setattr(bt, "MASK_EXITS", mask)
    monkeypatch.setattr(bt, "make_codes", lambda *a: codes)
    monkeypatch.setattr(bt, "_parse_signals_numba", lambda *a: plain.copy())
    monkeypatch.setitem(bt._runtime_state, "_last_df", path([100.0] * 12))
    got = bt.parse_signals(np.zeros(12, dtype=np.int8), path([100.0] * 12)["time"])
    exits = [0, 2, 2] if mask else [2, 2, 2]
    assert got.tolist() == [0, 1, 1, *exits, 0, 3, 3, *(0 if c == 0 else 4 for c in exits)]


# --- the search on made-up results ------------------------------------------
def fake_search(monkeypatch, table):
    """Every backtest result is read from `table`: lookback -> metrics."""
    monkeypatch.setattr(bt, "OPTIMIZE_RRR", False)
    monkeypatch.setattr(bt, "compute_indicators", lambda df, lb: df)
    monkeypatch.setattr(bt, "create_raw_signals", lambda df, lb: np.full(len(df), lb))
    monkeypatch.setattr(bt, "parse_signals", lambda raw, times: raw)
    tried = []

    def backtest(df, sig, **_):
        lb = int(sig[0])
        tried.append(lb)
        met = dict(Trades=50, ROI=0.0, PF=1.0, Sharpe=0.0, MaxDrawdown=0.1)
        met.update(table.get(lb, {}))
        return [], met, np.array([1.0]), np.zeros(0), None

    monkeypatch.setattr(bt, "backtest", backtest)
    return tried


def search(lo=10, hi=20, metric="Sharpe", min_trades=1):
    return bt.optimiser(path([100.0] * 5), range(lo, hi), metric, min_trades)[0]


def test_the_search_tries_every_second_lookback_then_the_two_neighbours(monkeypatch):
    tried = fake_search(monkeypatch, {14: {"Sharpe": 2.0}, 11: {"Sharpe": 9.0}})
    assert search() == 14
    assert tried == [10, 12, 14, 16, 18, 13, 15]


@pytest.mark.parametrize("best,neighbour", [(14, 13), (14, 15), (18, 19), (10, 11)])
def test_a_better_neighbour_wins(monkeypatch, best, neighbour):
    fake_search(monkeypatch, {best: {"Sharpe": 2.0}, neighbour: {"Sharpe": 2.5}})
    assert search() == neighbour


def test_the_ends_of_the_range_have_one_neighbour(monkeypatch):
    """The first lookback is best in the coarse search. The last one is better
    still, but it is not a neighbour of the first."""
    tried = fake_search(monkeypatch, {10: {"Sharpe": 2.0}, 19: {"Sharpe": 9.0}})
    assert search() == 10
    assert tried == [10, 12, 14, 16, 18, 11]
    fake_search(monkeypatch, {20: {"Sharpe": 2.0}})
    assert search(hi=21) == 20


def test_the_search_skips_lookbacks_with_too_few_trades(monkeypatch):
    fake_search(monkeypatch, {12: {"Sharpe": 9.0, "Trades": 9}, 16: {"Sharpe": 2.0, "Trades": 10}})
    assert search(min_trades=10) == 16


def test_the_search_skips_lookbacks_beyond_the_drawdown_limit(monkeypatch):
    fake_search(monkeypatch, {12: {"Sharpe": 9.0, "MaxDrawdown": 0.21},
                              16: {"Sharpe": 2.0, "MaxDrawdown": 0.2}})
    monkeypatch.setattr(bt, "dd_constraint", 0.2)
    assert search() == 16


def test_no_valid_lookback_returns_the_default(monkeypatch):
    fake_search(monkeypatch, {})
    monkeypatch.setattr(bt, "dd_constraint", 0.05)
    assert search() == bt.DEFAULT_LB


def test_the_search_by_drawdown_takes_the_smallest(monkeypatch):
    fake_search(monkeypatch, {12: {"MaxDrawdown": 0.3}, 16: {"MaxDrawdown": 0.02}})
    assert search(metric="MaxDrawdown") == 16


@pytest.mark.parametrize("profit_factors,want", [
    ({12: 2.0, 13: 2.0, 14: 2.1, 15: 2.0, 16: 2.0}, 14),    # not a spike
    ({12: 0.5, 13: 1.0, 14: 2.1, 15: 2.1, 16: 2.1}, 15),    # 14 and 13 beat the one below
    ({12: 2.1, 13: 2.1, 14: 2.1, 15: 1.0, 16: 0.5}, 13),    # 14 beats 15
    ({12: 1.8, 13: 2.0, 14: 2.1, 15: 1.0, 16: 0.5}, 14),    # 13 beats 12 by more than 10%
    ({12: 0.5, 13: 1.0, 14: 1.12, 15: 0.9, 16: 0.5}, 14),   # every candidate is a spike: keep the best
])
def test_smart_optimization_avoids_a_lookback_that_beats_its_neighbours(
        monkeypatch, profit_factors, want):
    table = {lb: {"PF": pf} for lb, pf in profit_factors.items()}
    table[14]["Sharpe"], table[13]["Sharpe"], table[15]["Sharpe"] = 3.0, 2.0, 1.0
    fake_search(monkeypatch, table)
    assert search() == 14
    monkeypatch.setattr(bt, "SMART_OPTIMIZATION", True)
    assert search() == want


def test_smart_optimization_ignores_neighbours_without_a_result(monkeypatch):
    fake_search(monkeypatch, {14: {"Sharpe": 3.0, "PF": 2.0}, 13: {"PF": 0.5, "Trades": 0},
                              15: {"PF": 1.9}})
    monkeypatch.setattr(bt, "SMART_OPTIMIZATION", True)
    assert search() == 14


def test_the_overfitting_report_sees_every_trial_of_the_search(monkeypatch):
    monkeypatch.setattr(bt, "OVERFIT_REPORT", True)
    monkeypatch.setattr(bt, "FEE_PCT", 0.02)
    df = make_df(900, seed=2)
    with quiet():
        bt.optimiser(df, range(12, 20), "Sharpe", 1)
    sharpes, curves = {}, {}
    for v in range(12, 20):
        dfi = bt.compute_indicators(df, v)
        sig = bt.parse_signals(bt.create_raw_signals(dfi, v), dfi["time"])
        for rrr in (1, 2, 3):
            with bt._target(rrr):
                trades, _, _, rets, _ = bt.backtest(dfi, sig)
            sharpes[v, rrr] = rets.mean() / rets.std(ddof=1)
            money = np.zeros(len(df))
            for t in trades:
                money[t[2]:] += t[6]
                money[t[1]:t[2]] += t[0] * t[5] * (df["close"].to_numpy()[t[1]:t[2]] - t[3])
            curves[v, rrr] = money
    got = bt._runtime_state["_last_trial_sharpes"]
    assert set(np.round(got, 9)) <= set(np.round(list(sharpes.values()), 9))
    assert len(got) in (15, 18)                 # three targets at 4 lookbacks and 1 or 2 neighbours
    assert {round(sharpes[v, r], 9) for v in (12, 14, 16, 18) for r in (1, 2, 3)} <= set(np.round(got, 9))
    matrix = bt._runtime_state["_last_trial_equity"]
    assert matrix.shape == (len(df), len(got))
    for column in matrix.T:
        assert min(np.abs(column - c).max() for c in curves.values()) < 1e-6


# --- the regime search on made-up results -----------------------------------
def fake_regime_search(monkeypatch, regimes, result, lookbacks=(12, 19)):
    """`result(lookback per regime, target per regime)` gives the metrics."""
    monkeypatch.setattr(bt, "LOOKBACK_RANGE", lookbacks)
    monkeypatch.setattr(bt, "MIN_TRADES", 10)
    monkeypatch.setattr(bt, "detect_regimes", lambda df: pd.Series(regimes))
    monkeypatch.setattr(bt, "create_raw_signals", lambda df, lb: np.full(len(df), lb))
    monkeypatch.setattr(bt, "parse_signals", lambda raw, times: raw)
    first = {r: regimes.index(r) for r in set(regimes)}

    def backtest(df, sig, tp_by_bar=None):
        lbs = {r: int(sig[i]) for r, i in first.items()}
        tps = {r: None if tp_by_bar is None else float(tp_by_bar[i]) for r, i in first.items()}
        met = dict(Trades=50, ROI=0.0, PF=1.0, Sharpe=0.0, MaxDrawdown=0.1)
        met.update(result(lbs, tps))
        return [], met, np.array([1.0]), np.zeros(0), None

    monkeypatch.setattr(bt, "backtest", backtest)
    with quiet():
        return bt.optimize_regimes_sequential(path([100.0] * len(regimes)))


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def peak(at, height=1.0):
    return lambda lb: height - abs(lb - at)


@pytest.mark.parametrize("up,down", [(14, 17), (15, 12), (13, 18)])
def test_each_regime_gets_its_own_best_lookback_and_target(monkeypatch, up, down):
    """Odd offsets from 12 are reached only as neighbours of the coarse best."""
    def result(lbs, tps):
        score = peak(up)(lbs["Uptrend"]) + peak(down)(lbs["Downtrend"])
        gain = -abs((tps["Uptrend"] or 0) - 4) - abs((tps["Downtrend"] or 0) - 2)
        return dict(Sharpe=score, ROI=gain)
    lbs, rrrs = fake_regime_search(monkeypatch, ["Downtrend", "Uptrend"] * 3, result)
    assert (lbs["Uptrend"], lbs["Downtrend"]) == (up, down)
    assert (rrrs["Uptrend"], rrrs["Downtrend"]) == (4, 2)


def test_a_regime_absent_from_training_keeps_the_default_and_the_rest_are_searched(monkeypatch):
    lbs, rrrs = fake_regime_search(
        monkeypatch, ["Downtrend", "Ranging"] * 3,
        lambda lbs, tps: dict(Sharpe=peak(14)(lbs["Downtrend"]) + peak(18)(lbs["Ranging"])))
    assert lbs == {"Uptrend": 16, "Downtrend": 14, "Ranging": 18}
    assert rrrs == {"Uptrend": None, "Downtrend": 1, "Ranging": 1}


@pytest.mark.parametrize("trades,want", [(9, 14), (10, 18)])
def test_the_regime_search_needs_the_minimum_number_of_trades(monkeypatch, trades, want):
    lbs, _ = fake_regime_search(
        monkeypatch, ["Uptrend"] * 4,
        lambda lbs, tps: {14: dict(Sharpe=1.0), 18: dict(Sharpe=2.0, Trades=trades)}.get(lbs["Uptrend"], {}))
    assert lbs["Uptrend"] == want


@pytest.mark.parametrize("fall,want", [(0.21, 14), (0.2, 18)])
def test_the_regime_search_obeys_the_drawdown_limit(monkeypatch, fall, want):
    monkeypatch.setattr(bt, "dd_constraint", 0.2)
    lbs, _ = fake_regime_search(
        monkeypatch, ["Uptrend"] * 4,
        lambda lbs, tps: {14: dict(Sharpe=1.0), 18: dict(Sharpe=2.0, MaxDrawdown=fall)}.get(lbs["Uptrend"], {}))
    assert lbs["Uptrend"] == want


def test_the_regime_search_by_drawdown_takes_the_smallest(monkeypatch):
    monkeypatch.setattr(bt, "OPT_METRIC", "MaxDrawdown")
    lbs, _ = fake_regime_search(
        monkeypatch, ["Uptrend"] * 4,
        lambda lbs, tps: dict(MaxDrawdown=0.1 + 0.01 * abs(lbs["Uptrend"] - 14)))
    assert lbs["Uptrend"] == 14


def test_the_regime_search_skips_the_span_of_the_fast_average(monkeypatch):
    tried = set()
    fake_regime_search(monkeypatch, ["Uptrend"] * 4,
                       lambda lbs, tps: tried.add(lbs["Uptrend"]) or dict(Sharpe=peak(21)(lbs["Uptrend"])),
                       lookbacks=(18, 24))
    assert 20 not in tried and 21 in tried


# --- regime labels ----------------------------------------------------------
def test_labels_need_eight_closed_bars_on_one_side_of_the_average(capsys):
    df = make_df(3_000, seed=11, vol=0.002)
    labels = bt.get_regimes(bt.compute_indicators(df, 16))
    close, mean, average = df["close"].tolist(), df["close"].iloc[0], []
    for c in close:
        mean += (c - mean) * 2 / 201
        average.append(mean)
    want = []
    for i in range(len(df)):
        last = range(i - 8, i)                                  # closed bars only
        up = i >= 8 and all(close[k] > average[k] for k in last)
        down = i >= 8 and all(close[k] < average[k] for k in last)
        want.append("Uptrend" if up else "Downtrend" if down else "Ranging")
    assert labels.tolist() == want
    assert set(want) == set(LABELS)
    share = ", ".join(f"{r} {100 * want.count(r) / len(want):.1f}%" for r in LABELS)
    assert capsys.readouterr().out == f"Regime distribution: {share}\n"


# --- walk-forward: everything it returns, prints and writes -----------------
SCENARIOS = {"a": ("FEE_SHOCK",), "b": ("SLIPPAGE_SHOCK",), "none": (),
             "c": ("ENTRY_DRIFT", "INDICATOR_VARIANCE"), "d": ("NEWS_CANDLES_INJECTION",)}
CHANGES = {None: (1, 1, 0, 0, 0), "FEE": (2, 1, 0, 0, 0), "SLI": (1, 3, 0, 0, 0),
           "ENT+IND": (1, 1, 1, random.Random(42).choice([-1, 1]), 0), "NWS": (1, 1, 0, 0, 1)}


def segment(df, regimes, choice, change):
    """One run of a window, put together from the parts of the engine."""
    fee, slip, drift, move, news = CHANGES[change]
    lb, rrr = choice
    if news:
        df = bt.inject_news_candles(df.copy())
    old = bt.FEE_PCT, bt.SLIPPAGE_PCT, bt.TP_PERCENTAGE, bt.USE_TP
    bt.FEE_PCT, bt.SLIPPAGE_PCT = old[0] * fee, old[1] * slip
    tp = None
    if regimes is None:
        raw = bt.create_raw_signals(bt.compute_indicators(df, lb + move), lb + move)
        bt.TP_PERCENTAGE, bt.USE_TP = float(rrr), True
    else:
        raw, tp = np.zeros(len(df), dtype=np.int8), np.full(len(df), bt.TP_PERCENTAGE)
        for r, v in lb.items():
            here = (regimes == r).to_numpy()
            if v is not None:
                raw[here] = bt.create_raw_signals(bt.compute_indicators(df, v + move), v + move)[here]
            if rrr[r] is not None:
                tp[here] = rrr[r]
    sig = bt.parse_signals(raw, df["time"])
    if drift:
        moved = np.zeros_like(sig)
        for i in np.flatnonzero((sig == 1) | (sig == 3)):
            if i + 1 < len(sig):
                moved[i + 1] = sig[i]
        sig = moved
    trades, met, eq, rets, _ = bt.backtest(df, sig, tp_by_bar=tp)
    bt.FEE_PCT, bt.SLIPPAGE_PCT, bt.TP_PERCENTAGE, bt.USE_TP = old
    if regimes is None:
        met["RRR"] = rrr
    return trades, met, eq, rets


def second_walk_forward(df, regime, cadence, value):
    """The walk-forward again, window by window. Returns what it should
    return, print and write."""
    n, train = len(df), bt.BACKTEST_CANDLES
    start = first = max(n - bt.OOS_CANDLES, train)
    regimes = bt.detect_regimes(bt.compute_indicators(df, 16)) if regime else None
    cut = lambda a, b: (df.iloc[a:b].reset_index(drop=True),
                        regimes.iloc[a:b].reset_index(drop=True) if regime else None)
    seeds, rets, lines, ledger, bounds, window = {}, {k: [] for k in CHANGES}, [], [], [], 0
    while start < n:
        window += 1
        left = first - train if bt.WFO_WINDOW_MODE == "expanding" else start - train
        training = cut(left, start)
        if regime:
            choice = bt.optimize_regimes_sequential(training[0])
            tag = ",".join(f"{r}:{v}" for r, v in choice[0].items() if v is not None)
        else:
            lb, met = bt.optimiser(training[0], range(*bt.LOOKBACK_RANGE), "Sharpe", bt.MIN_TRADES)
            choice = lb, met["RRR"]
        end = min(start + value, n)
        if cadence == "trades":
            closed = [t[2] for t in segment(*cut(start, n), choice, None)[0]]
            end = min(start + int(closed[value - 1]) + 1, n) if len(closed) >= value else n
        for change in CHANGES:
            runs = [segment(*part, choice, change) for part in (training, cut(start, end))]
            if window == 1:
                seeds[change] = runs[0][2]
            rets[change].extend(runs[1][3])
            move = CHANGES[change][3]
            shown = (",".join(f"{r}:{v + move}" for r, v in choice[0].items() if v is not None)
                     if regime else choice[0] + move)
            for sample, run in zip(("IS", "OOS"), runs):
                lines.append((f"W{window:02d} {sample}" + (f"+{change}" if change else ""), run[1], shown))
            if change is None:
                for sample, a, run in zip(("IS", "OOS"), (left, start), runs):
                    if sample == "OOS" or window == 1:
                        ledger += [(f"W{window:02d}", sample, a + t[1], a + t[2], t[6]) for t in run[0]]
        bounds.append((left, start, end))
        start = end
    curve = {k: np.concatenate([seeds[k], seeds[k][-1] + np.cumsum(rets[k])]) for k in CHANGES}
    return rets, curve, len(seeds[None]) - 1, lines, ledger, bounds


@pytest.mark.parametrize("mode", ["rolling", "expanding"])
@pytest.mark.parametrize("cadence,value", [("candles", 500), ("trades", 12)])
@pytest.mark.parametrize("regime", [False, True])
def test_walk_forward_returns_prints_and_writes_what_a_second_walk_gives(
        monkeypatch, capsys, mode, cadence, value, regime):
    for name, v in dict(USE_REGIME_SEG=regime, WFO_WINDOW_MODE=mode, WFO_TRIGGER_MODE=cadence,
                        WFO_TRIGGER_VAL=value, ROBUSTNESS_SCENARIOS=SCENARIOS, USE_SL=True, USE_TP=True,
                        FEE_PCT=0.02, SLIPPAGE_PCT=0.03, FUNDING_FEE=0.01).items():
        monkeypatch.setattr(bt, name, v)
    df = make_df(2_700, seed=9)                      # training starts at bar 300, not 0
    searched = []
    name = "optimize_regimes_sequential" if regime else "optimiser"
    real = getattr(bt, name)
    monkeypatch.setattr(bt, name, lambda d, *a, **k: searched.append((d["time"].iloc[0], len(d))) or real(d, *a, **k))
    rets, curve, stress, split = bt.walk_forward(df, None, np.array([1.0]))
    printed = capsys.readouterr().out.splitlines()
    windows = list(searched)
    monkeypatch.setattr(bt, name, real)

    want, curves, want_split, lines, ledger, bounds = second_walk_forward(df, regime, cadence, value)
    assert len(bounds) >= 3
    trained = [(df["time"].iloc[a], b - a) for a, b, _ in bounds]
    assert sorted(set(windows)) == sorted(set(trained))
    assert rets.tolist() == want[None]
    assert split == want_split
    np.testing.assert_allclose(curve, curves[None], rtol=0, atol=1e-12)
    assert list(stress) == [k for k in CHANGES if k]
    for k, got in stress.items():
        np.testing.assert_allclose(got, curves[k], rtol=0, atol=1e-12)

    capsys.readouterr()
    for line in lines:
        bt.prettyprint(*line)
    shown = [v for v in printed if v.lstrip().startswith("W") and "Trades:" in v]
    assert shown == capsys.readouterr().out.splitlines()

    file = pd.read_csv(bt.EXPORT_PATH)
    assert file[["window", "sample"]].values.tolist() == [[w, s] for w, s, *_ in ledger]
    times = df["time"].tolist()
    assert pd.to_datetime(file["entry_time"], utc=True).tolist() == [times[e] for *_, e, _, _ in ledger]
    assert pd.to_datetime(file["exit_time"], utc=True).tolist() == [times[x] for *_, x, _ in ledger]
    assert file["pnl"].tolist() == pytest.approx([p for *_, p in ledger], abs=1e-9)


@pytest.mark.parametrize("regime", [False, True])
def test_the_surface_file_holds_every_lookback_of_every_window(monkeypatch, regime):
    for name, v in dict(USE_REGIME_SEG=regime, EMIT_OPT_SURFACE=True, ROBUSTNESS_SCENARIOS={"d": ("FEE_SHOCK",)},
                        USE_SL=True, USE_TP=True, FEE_PCT=0.02).items():
        monkeypatch.setattr(bt, name, v)
    df = make_df(2_400, seed=9)
    with quiet():
        bt.walk_forward(df, None, np.array([1.0]))
        surface = pd.read_csv(bt.EXPORT_PATH + ".opt_surface.csv", dtype={0: str})
    assert sorted(surface.iloc[:, 0].unique()) == ["01", "02", "03"]
    if regime:
        assert set(surface.iloc[:, 1]) <= set(LABELS)
        return
    assert surface.iloc[:, 2].tolist() == list(range(12, 20)) * 3
    for w, block in surface.groupby(surface.columns[0]):
        start = 1_200 + 500 * (int(w) - 1)
        training = df.iloc[start - 1_200:start].reset_index(drop=True)
        for lb, roi in zip(block.iloc[:, 2], block["roi"]):
            dfi = bt.compute_indicators(training, lb)
            sig = bt.parse_signals(bt.create_raw_signals(dfi, lb), dfi["time"])
            best = []
            for rrr in (1, 2, 3):
                with bt._target(rrr):
                    best.append(bt.backtest(dfi, sig)[1]["ROI"])
            assert roi == pytest.approx(max(best), abs=1e-9)


@pytest.mark.parametrize("regime", [False, True])
def test_walk_forward_stops_when_no_lookback_is_valid(monkeypatch, regime):
    """The regime search then gives no lookback; without regimes the default is used."""
    monkeypatch.setattr(bt, "USE_REGIME_SEG", regime)
    monkeypatch.setattr(bt, "MIN_TRADES", 10_000)
    monkeypatch.setattr(bt, "ROBUSTNESS_SCENARIOS", {"d": ("FEE_SHOCK",)})
    used = []
    real = bt.create_raw_signals
    with quiet():
        monkeypatch.setattr(bt, "create_raw_signals", lambda df, lb: used.append(lb) or real(df, lb))
        rets, curve, stress, split = bt.walk_forward(make_df(2_400, seed=9), None, np.array([1.0, 1.5]))
    if regime:
        assert len(rets) == 0 and curve.tolist() == [1.0, 1.5] and stress == {} and split == 1
    else:
        assert len(rets) > 0 and used[-1] == bt.DEFAULT_LB
