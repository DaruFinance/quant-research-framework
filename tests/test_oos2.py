"""USE_OOS2: two test windows, stress tests on the first one."""
import numpy as np
import pytest

import backtester as bt
from test_target_search import make_df, _settings  # noqa: F401  (autouse)


@pytest.fixture(autouse=True)
def _oos2(monkeypatch, tmp_path, _settings):  # noqa: F811
    for name, value in dict(
        BACKTEST_CANDLES=1_000, OOS_CANDLES=1_600, USE_OOS2=True, USE_WFO=False,
        ROBUSTNESS_SCENARIOS={"fee": ("FEE_SHOCK",)},
        EXPORT_PATH=str(tmp_path / "ledger.csv"),
    ).items():
        monkeypatch.setattr(bt, name, value)


@pytest.mark.parametrize("n,start,split", [(3_000, 1_400, 800), (2_200, 1_000, 600)])
@pytest.mark.parametrize("regime", [False, True])
def test_stress_tests_run_on_the_bars_labelled_oos1(monkeypatch, n, start, split, regime):
    """The second case has less data than the two full windows."""
    monkeypatch.setattr(bt, "USE_REGIME_SEG", regime)
    df = make_df(n)
    base = bt.classic_single_run(df)
    bt.signals_cache["df"] = df
    seen, backtest = [], bt.backtest

    def spy(dfi, *a, **k):
        seen.append((dfi["time"].iloc[0], dfi["time"].iloc[-1]))
        return backtest(dfi, *a, **k)

    monkeypatch.setattr(bt, "backtest", spy)
    bt.run_robustness_tests()
    t = df["time"]
    assert seen == [(t[start - 1_000], t[start - 1]), (t[start], t[start + split - 1])]
    seen.clear()
    bt.apply_news_injection()
    assert seen[1] == (t[start], t[start + split - 1])
    assert base[f"met_oos1_{'reg' if regime else 'opt'}"]["Trades"] > 0
    assert base[f"met_oos2_{'reg' if regime else 'opt'}"]["Trades"] > 0


def test_drawdown_of_a_split_counts_a_loss_on_its_first_trade(monkeypatch):
    trade = lambda pnl: (1, 0, 1, 100.0, 100.0, 1.0, pnl)  # noqa: E731
    met = bt._metrics_from_trades([trade(-1_000.0), trade(500.0)])
    assert met["MaxDrawdown"] == pytest.approx(0.01)
