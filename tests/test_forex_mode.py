"""Forex mode on hand-worked trades: pip distances and R units.

Every expected number comes from the bars and the settings below.
"""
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
