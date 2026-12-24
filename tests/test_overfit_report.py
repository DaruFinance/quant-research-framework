"""The overfitting report gets everything it needs from the search."""
from itertools import combinations
import math

import numpy as np
import pytest

import backtester as bt
from backtester import pbo
from test_target_search import make_df, _settings  # noqa: F401  (autouse)


def test_the_report_computes_pbo_from_the_search_trials(monkeypatch, tmp_path, capsys):
    df = make_df(3_000, seed=3)
    csv = tmp_path / "bars.csv"
    out = df.assign(time=df["time"].astype("int64") // 10**9)
    out.to_csv(csv, index=False)
    for name, value in dict(
        CSV_FILE=str(csv), EXPORT_PATH=str(tmp_path / "ledger.csv"),
        BACKTEST_CANDLES=1_200, OOS_CANDLES=1_800, WFO_TRIGGER_VAL=600,
        USE_WFO=True, OVERFIT_REPORT=True, ROBUSTNESS_SCENARIOS={"fee": ("FEE_SHOCK",)},
    ).items():
        monkeypatch.setattr(bt, name, value)
    bt.main()
    text = capsys.readouterr().out
    line, = [x for x in text.splitlines() if x.strip().startswith("PBO")]
    assert "skipped" not in line and "unavailable" not in line

    # The same number from the trials of the first training window.
    df = bt.load_ohlc(str(csv))
    bt.optimiser(df.iloc[:1_200].reset_index(drop=True), range(12, 24), "Sharpe", 1)
    equity = bt._runtime_state["_last_trial_equity"]
    sharpes = bt._runtime_state["_last_trial_sharpes"]
    assert equity.shape == (1_200, len(sharpes))
    assert len(sharpes) % len(bt.RRR_MULTIPLES) == 0
    assert pbo.report(equity, S=16).strip() == line.strip()


def test_trial_equity_ends_at_the_trials_net_result():
    df = make_df(1_200)
    dfi = bt.compute_indicators(df, 16)
    sig = bt.parse_signals(bt.create_raw_signals(dfi, 16), dfi["time"])
    trades = bt.backtest(dfi, sig)[0]
    equity = bt._bar_equity(dfi, trades, 0.0)
    assert equity[-1] == pytest.approx(sum(t[6] for t in trades))
    assert equity[0] == 0.0


def _slow_cscv(equity, S):
    """The definition, one split and one trial at a time."""
    rets = np.diff(equity, axis=0, prepend=equity[:1])
    T, N = rets.shape
    folds = np.array_split(np.arange(T), S)
    lambdas = []
    for c in combinations(range(S), S // 2):
        inside = np.concatenate([folds[k] for k in c])
        outside = np.setdiff1d(np.arange(T), inside)
        def sharpe(idx, n):
            r = rets[idx, n]
            r = r[np.isfinite(r)]
            sd = r.std(ddof=1)
            return r.mean() / sd * math.sqrt(r.size) if sd > 0 else 0.0
        best = int(np.argmax([sharpe(inside, n) for n in range(N)]))
        out = np.array([sharpe(outside, n) for n in range(N)])
        rank = int(np.where(np.argsort(out, kind="stable") == best)[0][0]) + 1
        lambdas.append(math.log(rank / (N + 1 - rank)))
    return np.array(lambdas)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("seed", range(4))
def test_cscv_matches_its_definition(seed):
    rng = np.random.default_rng(seed)
    rets = rng.standard_normal((160, 9))
    rets[:, 2] = 0.0                       # a trial that never trades
    rets[:, 5] = rets[:, 4]                # a tie
    equity = np.cumsum(rets, axis=0)
    out = pbo.cscv(equity, S=8)
    assert out["n_splits"] == 70
    assert out["lambdas"] == pytest.approx(_slow_cscv(equity, 8), abs=1e-12)


def test_regime_mode_reports_on_the_trials_of_the_regime_search(monkeypatch, tmp_path):
    from backtester import overfit_report
    df = make_df(3_000, seed=3)
    csv = tmp_path / "bars.csv"
    df.assign(time=df["time"].astype("int64") // 10**9).to_csv(csv, index=False)
    for name, value in dict(
        CSV_FILE=str(csv), EXPORT_PATH=str(tmp_path / "ledger.csv"), USE_REGIME_SEG=True,
        BACKTEST_CANDLES=1_200, OOS_CANDLES=1_800, WFO_TRIGGER_VAL=600,
        USE_WFO=True, OVERFIT_REPORT=True, ROBUSTNESS_SCENARIOS={"fee": ("FEE_SHOCK",)},
    ).items():
        monkeypatch.setattr(bt, name, value)
    given = {}
    monkeypatch.setattr(overfit_report, "emit", lambda **kw: given.update(kw))
    bt.main()

    bt._runtime_state.pop("_first_regime_trials")
    first = bt.load_ohlc(str(csv)).iloc[:1_200].reset_index(drop=True)
    bt.optimize_regimes_sequential(first)
    sharpes, equity = bt._runtime_state["_first_regime_trials"]
    assert equity.shape == (1_200, len(sharpes)) and len(sharpes) > 0
    assert given["trial_sharpes"] == sharpes
    np.testing.assert_array_equal(given["equity_matrix"], equity)
