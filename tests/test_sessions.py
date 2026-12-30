"""Session mode: where a session starts and ends."""
import numpy as np
import pandas as pd
import pytest

import backtester as bt


@pytest.fixture(autouse=True)
def _sessions(monkeypatch):
    for name, value in dict(TRADE_SESSIONS=True, SESSION_START="8:00", SESSION_END="16:50",
                            CONFLUENCES=None, FOREX_MODE=False).items():
        monkeypatch.setattr(bt, name, value)


def flat_bars(times):
    price = np.full(len(times), 100.0)
    return pd.DataFrame(dict(time=times, open=price, high=price, low=price, close=price))


def test_a_position_is_closed_each_day_when_the_file_has_session_bars_only():
    hours = pd.date_range("2024-03-04 09:00", periods=8 + 24 * 3, freq="h", tz=bt.NY_TZ)
    df = flat_bars(pd.Series(hours[(hours.hour >= 9) & (hours.hour <= 16)]))
    raw = np.where(np.arange(len(df)) >= 2, 1, 0).astype(np.int8)
    trades = bt.backtest(df, bt.parse_signals(raw, df["time"]))[0]
    assert [(t[1], t[2]) for t in trades] == [(2, 7)]


def test_a_signal_change_overnight_opens_nothing_on_the_next_day():
    hours = pd.date_range("2024-03-04 09:00", periods=8 + 24, freq="h", tz=bt.NY_TZ)
    df = flat_bars(pd.Series(hours[(hours.hour >= 9) & (hours.hour <= 16)]))
    raw = np.where(np.arange(len(df)) >= 8, 1, -1).astype(np.int8)
    raw[0] = 0
    sig = bt.parse_signals(raw, df["time"])
    assert np.flatnonzero(sig).tolist() == [1]


@pytest.mark.parametrize("minutes,last", [(1, "16:49"), (5, "16:45"), (10, "16:40"), (60, "16:00")])
def test_the_session_ends_before_its_end_time(minutes, last):
    times = pd.Series(pd.date_range("2024-03-04 08:00", "2024-03-04 20:00",
                                    freq=f"{minutes}min", tz=bt.NY_TZ))
    df = flat_bars(times)
    raw = np.where(np.arange(len(df)) >= 2, 1, 0).astype(np.int8)
    (trade,) = bt.backtest(df, bt.parse_signals(raw, df["time"]))[0]
    assert times[trade[2]].strftime("%H:%M") == last
