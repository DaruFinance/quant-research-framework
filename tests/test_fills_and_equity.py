"""Fill rules and equity accounting on hand-built bars.

Every expected price below is worked out from the bar and the settings, not
read back from the engine. The Rust port carries the same cases in
tests/fills_and_equity.rs.
"""
import numpy as np
import pandas as pd
import pytest

import backtester as bt

SLIP = 0.0003      # 0.03 %
LONG, EXIT_LONG, SHORT, EXIT_SHORT = 1, 2, 3, 4


@pytest.fixture(autouse=True)
def _settings(monkeypatch):
    for name, value in dict(
        FOREX_MODE=False, TRADE_SESSIONS=False, USE_REGIME_SEG=False,
        USE_SL=True, USE_TP=True, SL_PERCENTAGE=1.0, TP_PERCENTAGE=3.0,
        FEE_PCT=0.02, SLIPPAGE_PCT=0.03, FUNDING_FEE=0.01,
        RISK_AMOUNT=2_500.0, ACCOUNT_SIZE=100_000.0,
        MAX_HOLD_BARS=0, CLAMP_RESULTS=False, SHARPE_MODE="trade",
    ).items():
        monkeypatch.setattr(bt, name, value)


def _run(bars, codes, start="2024-01-01 01:00"):
    """bars: (open, high, low, close) per hour; codes: {bar: signal code}."""
    o, h, l, c = (np.array(x, dtype=float) for x in zip(*bars))
    df = pd.DataFrame({
        "time": pd.date_range(start, periods=len(bars), freq="h", tz="UTC"),
        "open": o, "high": h, "low": l, "close": c,
    })
    sig = np.zeros(len(bars), dtype=np.int8)
    for i, code in codes.items():
        sig[i] = code
    trades, metrics, equity, rets, _ = bt.backtest(df, sig)
    return trades, metrics, equity, rets


FLAT = (100.0, 100.1, 99.9, 100.0)


# --- stop fills when the bar opens beyond the stop -------------------------
@pytest.mark.parametrize("code,gap,side", [
    (LONG,  (95.0, 96.0, 94.0, 95.0), 1),
    (SHORT, (105.0, 106.0, 104.0, 105.0), -1),
])
def test_stop_fills_at_the_open_when_the_bar_opens_beyond_it(code, gap, side):
    trades, *_ = _run([FLAT, FLAT, gap, FLAT], {1: code})
    t = trades[0]
    assert (t[0], t[1], t[2]) == (side, 1, 2)
    assert t[4] == pytest.approx(gap[0] * (1 - side * SLIP), rel=1e-12)


def test_stop_inside_the_bar_still_fills_at_the_stop():
    entry = 100.0 * (1 + SLIP)
    trades, *_ = _run([FLAT, FLAT, (100.0, 100.1, 98.0, 98.5), FLAT], {1: LONG})
    assert trades[0][4] == pytest.approx(entry * 0.99 * (1 - SLIP), rel=1e-12)


def test_target_passed_at_the_open_fills_at_the_target():
    entry = 100.0 * (1 + SLIP)
    trades, *_ = _run([FLAT, FLAT, (110.0, 111.0, 109.0, 110.0), FLAT], {1: LONG})
    assert trades[0][4] == pytest.approx(entry * 1.03 * (1 - SLIP), rel=1e-12)


# --- the entry bar ---------------------------------------------------------
@pytest.mark.parametrize("code,bar,level,side", [
    (LONG,  (100.0, 100.5, 98.0, 99.5), 0.99, 1),      # stop
    (SHORT, (100.0, 102.0, 99.5, 100.5), 1.01, -1),
    (LONG,  (100.0, 104.0, 99.5, 103.5), 1.03, 1),     # target
    (SHORT, (100.0, 100.5, 96.0, 96.5), 0.97, -1),
    (LONG,  (100.0, 104.0, 98.0, 101.0), 0.99, 1),     # both: the stop
])
def test_levels_are_checked_on_the_entry_bar(code, bar, level, side):
    entry = 100.0 * (1 + side * SLIP)
    trades, *_ = _run([FLAT, bar, FLAT, FLAT], {1: code})
    assert len(trades) == 1
    t = trades[0]
    assert (t[0], t[1], t[2]) == (side, 1, 1)
    assert t[4] == pytest.approx(entry * level * (1 - side * SLIP), rel=1e-12)


def test_reversal_bar_closes_at_the_open_then_checks_the_new_position():
    trades, *_ = _run([FLAT, FLAT, (100.0, 102.0, 99.5, 101.0), FLAT],
                      {1: LONG, 2: SHORT})
    assert [(t[0], t[1], t[2]) for t in trades] == [(1, 1, 2), (-1, 2, 2)]
    assert trades[0][4] == pytest.approx(100.0 * (1 - SLIP), rel=1e-12)
    assert trades[1][4] == pytest.approx(
        100.0 * (1 - SLIP) * 1.01 * (1 + SLIP), rel=1e-12)


# --- a position closed at the open is gone for the rest of the bar ---------
@pytest.mark.parametrize("bar", [(100.0, 100.5, 98.0, 99.0),
                                 (100.0, 104.0, 99.5, 103.0)])
def test_exit_at_the_open_precedes_levels_later_in_the_bar(bar):
    trades, *_ = _run([FLAT, FLAT, bar, FLAT], {1: LONG, 2: EXIT_LONG})
    assert len(trades) == 1
    assert trades[0][4] == pytest.approx(100.0 * (1 - SLIP), rel=1e-12)


# --- funding ---------------------------------------------------------------
@pytest.mark.parametrize("code,exit_code", [
    (LONG, EXIT_LONG), (SHORT, EXIT_SHORT), (LONG, SHORT), (LONG, None),
])
def test_funding_reaches_equity_once(code, exit_code):
    """Held over 08:00, 16:00 and 00:00 UTC, closed by a signal, a reversal
    or the end of the data."""
    codes = {1: code} if exit_code is None else {1: code, 26: exit_code}
    trades, metrics, equity, rets = _run([FLAT] * 30, codes)
    first = trades[0]
    qty = first[5]
    assert first[11] == pytest.approx(3 * qty * 100.0 * 0.0001, rel=1e-12)
    assert metrics["ROI"] == pytest.approx(sum(rets), abs=1e-12)
    assert metrics["ROI"] == pytest.approx(
        sum(t[13] for t in trades) / bt.ACCOUNT_SIZE, abs=1e-12)
    assert equity[-1] - equity[0] == pytest.approx(sum(rets), abs=1e-12)
    for t in trades:
        assert t[12] - t[9] - t[10] - t[11] == pytest.approx(t[13], abs=1e-9)


def test_funding_reaches_equity_once_when_a_stop_closes_the_trade():
    bars = [FLAT] * 26 + [(100.0, 100.1, 98.0, 98.5)] + [FLAT] * 3
    trades, metrics, _, rets = _run(bars, {1: LONG})
    assert trades[0][11] > 0
    assert metrics["ROI"] == pytest.approx(sum(rets), abs=1e-12)


# --- a disabled stop has no effect -----------------------------------------
@pytest.mark.parametrize("code,wide,side", [
    (LONG, (100.0, 104.0, 98.0, 100.0), 1),
    (SHORT, (100.0, 102.0, 96.0, 100.0), -1),
])
def test_target_fills_when_the_bar_also_touches_a_disabled_stop(
        monkeypatch, code, wide, side):
    monkeypatch.setattr(bt, "USE_SL", False)
    entry = 100.0 * (1 + side * SLIP)
    trades, *_ = _run([FLAT, FLAT, wide, FLAT, FLAT], {1: code})
    assert trades[0][2] == 2
    assert trades[0][4] == pytest.approx(
        entry * (1 + side * 0.03) * (1 - side * SLIP), rel=1e-12)


def test_stop_wins_when_one_bar_touches_both_levels():
    entry = 100.0 * (1 + SLIP)
    trades, *_ = _run([FLAT, FLAT, (100.0, 104.0, 98.0, 100.0), FLAT], {1: LONG})
    assert trades[0][4] == pytest.approx(entry * 0.99 * (1 - SLIP), rel=1e-12)


def test_prices_are_read_exactly(tmp_path):
    prices = [99.97000899730081, 100.03000900270082, 1.1234567890123457, 0.07 * 1.0003]
    path = tmp_path / "bars.csv"
    path.write_text("time,open,high,low,close\n" + "".join(
        f"{3600 * i},{p!r},{p!r},{p!r},{p!r}\n" for i, p in enumerate(prices)))
    assert bt.load_ohlc(str(path))["open"].tolist() == prices


def test_a_loss_on_the_first_trade_counts_in_the_drawdown():
    trades, metrics, *_ = _run([FLAT, FLAT, (100.0, 100.1, 98.0, 98.5), FLAT], {1: LONG})
    assert len(trades) == 1 and metrics["ROI"] < 0
    assert metrics["MaxDrawdown"] == pytest.approx(-metrics["ROI"], rel=1e-12)
