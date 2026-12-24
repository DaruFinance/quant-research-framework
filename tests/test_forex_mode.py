"""Forex mode on hand-worked trades: pip distances and R units.

Every expected number comes from the bars and the settings below.
"""
import warnings

import pytest

import backtester as bt
from test_fills_and_equity import (  # noqa: F401  (_settings is autouse)
    EXIT_LONG, LONG, SHORT, _run, _settings)

PIP = 0.0001


@pytest.fixture(autouse=True)
def _forex(monkeypatch, _settings):  # noqa: F811
    for name, value in dict(
        FOREX_MODE=True, PIP_SIZE=PIP, SL_PERCENTAGE=20 * PIP,
        TP_PERCENTAGE=60 * PIP, RISK_AMOUNT=1.0, ACCOUNT_SIZE=1.0,
        POSITION_SIZE=1.0, FEE_PCT=0.0, SLIPPAGE_PCT=0.5,
    ).items():
        monkeypatch.setattr(bt, name, value)


def bar(o, h=None, l=None, c=None):
    return (o, h or o + PIP, l or o - PIP, c or o)


@pytest.mark.parametrize("price,pip", [(1.1, 0.0001), (150.0, 0.01)])
@pytest.mark.parametrize("code,side", [(LONG, 1), (SHORT, -1)])
def test_slippage_is_a_distance_in_pips(monkeypatch, price, pip, code, side):
    monkeypatch.setattr(bt, "PIP_SIZE", pip)
    monkeypatch.setattr(bt, "SL_PERCENTAGE", 20 * pip)
    monkeypatch.setattr(bt, "TP_PERCENTAGE", 60 * pip)
    flat = (price, price + pip, price - pip, price)
    t = _run([flat] * 4, {1: code})[0][0]
    assert t[3] - price == pytest.approx(side * 0.5 * pip, rel=1e-6)
    assert t[4] - price == pytest.approx(-side * 0.5 * pip, rel=1e-6)


FLAT = bar(1.1)


def test_a_stop_that_the_bar_gaps_past_books_the_real_loss():
    slip = 0.5 * PIP
    gap = bar(1.1 - 50 * PIP)               # opens 30 pips past the stop
    t = _run([FLAT, FLAT, gap, FLAT], {1: LONG})[0][0]
    assert t[4] == pytest.approx(1.1 - 50 * PIP - slip, abs=1e-12)
    assert t[6] == pytest.approx(-51 / 20)      # 50 pips and two half pips


def test_a_stop_and_a_target_inside_the_bar():
    down = bar(1.1, l=1.1 - 30 * PIP)
    up = bar(1.1, h=1.1 + 80 * PIP)
    loss, gain = (_run([FLAT, FLAT, x, FLAT], {1: LONG})[0][0][6] for x in (down, up))
    assert loss == pytest.approx(-(20 + 0.5) / 20)
    assert gain == pytest.approx((60 - 0.5) / 20)


def test_a_signal_exit_is_not_capped():
    far = bar(1.1 + 100 * PIP)
    bars = [FLAT, FLAT, far, FLAT]
    bt.USE_TP = False
    try:
        t = _run(bars, {1: LONG, 2: EXIT_LONG})[0][0]
    finally:
        bt.USE_TP = True
    assert t[6] == pytest.approx((100 - 1) / 20)


@pytest.mark.parametrize("code,side", [(LONG, 1), (SHORT, -1)])
def test_the_fee_is_a_percentage_of_the_position(monkeypatch, code, side):
    monkeypatch.setattr(bt, "FEE_PCT", 0.02)
    monkeypatch.setattr(bt, "SLIPPAGE_PCT", 0.0)
    t = _run([FLAT] * 4, {1: code})[0][0]
    units = 1 / (20 * PIP)                  # 1 R per 20 pips
    fee = 2 * units * 1.1 * 0.0002
    assert t[5] == pytest.approx(units)
    assert t[9] == pytest.approx(fee)
    assert t[6] == pytest.approx(-fee)


def test_costs_add_up(monkeypatch):
    monkeypatch.setattr(bt, "FEE_PCT", 0.02)
    t = _run([FLAT, FLAT, bar(1.1 + 10 * PIP), FLAT], {1: LONG, 2: EXIT_LONG})[0][0]
    fee, slippage, funding, gross, net = t[9:14]
    assert slippage == pytest.approx(2 * 0.5 / 20)
    assert funding == 0
    assert gross == pytest.approx(10 / 20)
    assert net == t[6] == pytest.approx(gross - fee - slippage)


def test_bar_sharpe_marks_the_open_position_in_r(monkeypatch):
    monkeypatch.setattr(bt, "SHARPE_MODE", "bar")
    monkeypatch.setattr(bt, "SLIPPAGE_PCT", 0.0)
    path = [1.1, 1.1, 1.1 + 5 * PIP, 1.1 + 15 * PIP, 1.1 + 10 * PIP, 1.1 + 10 * PIP]
    met = _run([bar(p) for p in path], {1: LONG, 5: EXIT_LONG})[1]
    step = [0, 5 / 20, 10 / 20, -5 / 20, 0]
    mean = sum(step) / 5
    sd = (sum((s - mean) ** 2 for s in step) / 5) ** 0.5
    assert met["Sharpe"] == pytest.approx(mean / sd * (31_557_600 / 3600) ** 0.5)


def test_a_stop_distance_is_required(monkeypatch):
    monkeypatch.setattr(bt, "SL_PERCENTAGE", 0.0)
    with pytest.raises(ValueError, match="stop distance"):
        _run([FLAT] * 4, {1: LONG})


@pytest.mark.parametrize("name,pip", [("USDJPY_1h.csv", 0.01), ("usdjpy_1h.csv", 0.01),
                                      ("eurusd_1h.csv", 0.0001)])
def test_the_pip_size_does_not_depend_on_the_case_of_the_file_name(monkeypatch, name, pip):
    monkeypatch.delenv("BT_PIP_SIZE", raising=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert bt._resolve_pip_size(name) == pip
