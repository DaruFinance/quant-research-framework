//! Tests of private engine parts: the search, the windows and regime mode.
//! The Python reference carries the same rules in tests/test_target_search.py,
//! tests/test_regime_mode.py and tests/test_oos2.py.

use super::*;

/// A random walk of hourly bars.
fn walk(n: usize, seed: u64) -> Vec<Bar> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut price = 100.0;
    (0..n).map(|i| {
        let open: f64 = price;
        price *= 1.0 + 0.008 * (rng.random::<f64>() - 0.5) + 0.006 * (rng.random::<f64>() - 0.5);
        let up = 1.0 + 0.003 * rng.random::<f64>();
        let down = 1.0 - 0.003 * rng.random::<f64>();
        Bar::ohlc(1_640_995_200 + 3600 * i as i64, open,
                  open.max(price) * up, open.min(price) * down, price)
    }).collect()
}

fn config(name: &str) -> Config {
    let mut cfg = Config::new();
    cfg.use_monte_carlo = false;
    cfg.export_path = std::env::temp_dir()
        .join(format!("qrf-{name}-{}.csv", std::process::id()))
        .to_str().unwrap().into();
    cfg
}

fn signals(bars: &[Bar], lb: usize, cfg: &Config) -> Vec<i8> {
    parse_signals_for(&default_ema_signal(bars, lb), bars, cfg)
}

#[test]
fn search_keeps_the_multiple_with_the_best_net_result() {
    let cfg = config("search");
    let mut chosen = HashSet::new();
    for seed in 0..12 {
        let bars = walk(1_500, seed);
        let sig = signals(&bars, 16, &cfg);
        let net: Vec<f64> = (1..=3).map(|rrr| {
            let mut c = cfg.clone();
            c.tp_percentage = rrr as f64;
            run_backtest(&bars, &sig, &c).1.roi
        }).collect();
        let met = search_target(&bars, &sig, &cfg);
        let rrr = met.rrr.unwrap();
        assert_eq!(met.roi, net[rrr - 1]);
        assert_eq!(met.roi, net.iter().copied().fold(f64::NEG_INFINITY, f64::max));
        chosen.insert(rrr);
    }
    assert!(chosen.len() > 1, "the data do exercise the choice");
}

#[test]
fn optimiser_reports_the_metrics_of_the_searched_target() {
    let cfg = config("optimiser");
    for seed in 0..4 {
        let bars = walk(3_000, seed);
        let (lb, met) = optimiser(&bars, &cfg, default_ema_signal);
        let expected = search_target(&bars, &signals(&bars, lb.unwrap(), &cfg), &cfg);
        assert_eq!((met.rrr, met.roi, met.trades), (expected.rrr, expected.roi, expected.trades));
    }
}

#[test]
fn walk_forward_windows_trade_the_target_found_in_training() {
    let mut cfg = config("windows");
    cfg.oos_candles = 15_000;
    let bars = walk(25_000, 5);
    let out = walk_forward_collect(&bars, &[1.0], &mut cfg, "test", default_ema_signal);
    let mut rets = Vec::new();
    for (i, (is, oos)) in out.per_window_is_ranges.iter().zip(&out.per_window_oos_ranges).enumerate() {
        let (lb, met) = optimiser(&bars[is.0..is.1], &cfg, default_ema_signal);
        assert_eq!((Some(out.per_window_lbs[i]), out.per_window_rrrs[i]), (lb, met.rrr));
        let mut c = cfg.clone();
        c.tp_percentage = met.rrr.unwrap() as f64;
        let oos = &bars[oos.0..oos.1];
        rets.extend(run_backtest(oos, &signals(oos, lb.unwrap(), &cfg), &c).3);
    }
    assert_eq!(out.all_oos_rets, rets);
    assert!(out.per_window_rrrs.iter().any(|&r| r != Some(3)), "the data do exercise the choice");
}

#[test]
fn trade_count_window_needs_the_full_count() {
    let trade = |i: usize| Trade {
        side: 1, entry_idx: i as i32, exit_idx: i as i32, entry_price: 0.0, exit_price: 0.0,
        qty: 0.0, pnl: 0.0, leg_id: 0, trade_group_id: 0, fee: 0.0, slippage: 0.0,
        funding: 0.0, gross_pnl: 0.0, net_pnl: 0.0,
    };
    let n = 100 + 2 * WFO_TRIGGER_VAL;
    let trades: Vec<Trade> = (0..WFO_TRIGGER_VAL).map(trade).collect();
    assert_eq!(trade_window_end(100, &trades, n), 100 + WFO_TRIGGER_VAL);
    assert_eq!(trade_window_end(100, &trades[1..], n), n);
    assert_eq!(trade_window_end(100, &[], n), n);
}

/// A strategy with no moving average in it.
fn momentum(bars: &[Bar], lb: usize) -> Vec<i8> {
    (0..bars.len()).map(|i| if i < lb + 1 { 0 } else {
        let move_ = bars[i - 1].close - bars[i - 1 - lb].close;
        if move_ > 0.0 { 1 } else if move_ < 0.0 { -1 } else { 0 }
    }).collect()
}
fn never(bars: &[Bar], _: usize) -> Vec<i8> { vec![0; bars.len()] }

#[test]
fn each_bar_takes_the_users_signal_at_its_regimes_lookback() {
    let bars = walk(900, 1);
    let regimes: Vec<u8> = (0..bars.len()).map(|i| (i % 3) as u8).collect();
    let raw = create_regime_signals(&bars, &[Some(12), Some(17), None], &regimes, momentum);
    let (a, b) = (momentum(&bars, 12), momentum(&bars, 17));
    for i in 0..bars.len() { assert_eq!(raw[i], [a[i], b[i], 0][i % 3]); }
}

#[test]
fn a_trade_keeps_the_target_of_the_regime_it_was_opened_in() {
    let mut bars: Vec<Bar> = (0..12)
        .map(|i| Bar::ohlc(1_704_070_800 + 3600 * i, 100.0, 100.1, 99.9, 100.0)).collect();
    bars[5].high = 102.5;                  // above 2x, below 3x
    let mut sig = vec![0i8; 12];
    sig[3] = 1;
    let mut cfg = config("targets");
    cfg.use_tp = false;                    // a searched target is always active
    for (entry_regime, exit_bar) in [(0u8, 5), (1, 11)] {
        let regimes: Vec<u8> = (0..12).map(|i| if i < 5 { entry_regime } else { 2 }).collect();
        let trades = run_regime_backtest(&bars, &sig, &regimes, &[Some(2), Some(3), Some(1)], &cfg).0;
        assert_eq!((trades[0].entry_idx, trades[0].exit_idx), (3, exit_bar));
    }
}

fn regime_ledger(name: &str, sig_fn: RawSignalsFn, bars: &[Bar]) -> (Config, Vec<String>) {
    let mut cfg = config(name);
    cfg.oos_candles = 10_000;
    cfg.use_regime_seg = true;
    let _ = std::fs::remove_file(&cfg.export_path);
    walk_forward_regime(bars, &mut cfg, &RegimeConfig::default(), &[1.0], sig_fn);
    let text = std::fs::read_to_string(&cfg.export_path).unwrap_or_default();
    let _ = std::fs::remove_file(&cfg.export_path);
    (cfg, text.lines().skip(1).filter(|l| l.contains(",OOS,")).map(str::to_string).collect())
}

#[test]
fn regime_windows_trade_the_users_strategy_with_choices_from_training() {
    let bars = walk(20_000, 2);
    assert!(regime_ledger("never", never, &bars).1.is_empty());

    let (cfg, ledger) = regime_ledger("momentum", momentum, &bars);
    let labels = default_regime_detector(&bars);
    let (mut trades, mut multiples) = (0, HashSet::new());
    for start in [10_000, 15_000] {
        let train = &bars[start - 10_000..start];
        let (lbs, rrrs) = optimize_regimes_sequential_rs(
            train, &default_regime_detector(train), 3, &cfg, momentum);
        multiples.extend(rrrs.iter().flatten().copied());
        let (test, regimes) = (&bars[start..start + 5_000], &labels[start..start + 5_000]);
        let raw = create_regime_signals(test, &lbs, regimes, momentum);
        let sig = parse_signals_for(&raw, test, &cfg);
        trades += run_regime_backtest(test, &sig, regimes, &rrrs, &cfg).0.len();
    }
    assert!(trades > 0 && ledger.len() == trades, "{} ledger rows, {trades} trades", ledger.len());
    assert!(multiples.iter().any(|&m| m != 3), "the data do exercise the choice");
}

#[test]
fn the_reported_result_uses_the_target_of_the_search_with_any_stop() {
    let mut cfg = config("stop");
    cfg.oos_candles = 10_000;
    cfg.sl_override = Some(1.7);
    let bars = walk(20_000, 4);
    let (lb, met) = optimiser(&bars[..10_000], &cfg, default_ema_signal);
    let res = classic_single_run(&bars, &mut cfg, "test", default_ema_signal);
    assert_eq!((res.best_lb, res.best_rrr), (lb, met.rrr));
    assert_eq!(res.met_is_opt.unwrap().roi, met.roi);
}

// Bars the strategy was called on, as (first time, length), for the next test.
thread_local!(static SEEN: std::cell::RefCell<Vec<(i64, usize)>> = const { std::cell::RefCell::new(Vec::new()) });
fn spy(bars: &[Bar], lb: usize) -> Vec<i8> {
    SEEN.with_borrow_mut(|s| s.push((bars[0].time_unix, bars.len())));
    default_ema_signal(bars, lb)
}

#[test]
fn stress_tests_run_on_the_bars_labelled_oos1() {
    // The second case has less data than the two full windows.
    for (n, start) in [(30_000, 14_000), (22_000, 10_000)] {
        let mut cfg = config("oos2");
        cfg.oos_candles = 16_000;
        let bars = walk(n, 6);
        for (use_oos2, tested) in [(true, (n - start) / 2), (false, n - start)] {
            cfg.use_oos2 = use_oos2;
            SEEN.take();
            run_robustness_tests(&bars, Some(20), Some(2), &cfg, spy);
            let seen = SEEN.take();
            assert_eq!(seen.len(), 8);
            for pair in seen.chunks(2) {
                assert_eq!(pair[0], (bars[start - 10_000].time_unix, 10_000));
                assert_eq!(pair[1], (bars[start].time_unix, tested));
            }
        }
    }
}

#[test]
fn oos_halves_split_the_test_trades_by_exit() {
    let cfg = config("halves");
    let bars = walk(3_000, 7);
    let (trades, all, _, _) = run_backtest(&bars, &signals(&bars, 16, &cfg), &cfg);
    let [a, b] = split_oos(&trades, 1_500);
    assert!(a.iter().all(|t| t.exit_idx < 1_500) && b.iter().all(|t| t.exit_idx >= 1_500));
    let (ma, mb) = (metrics_from_trades(a, &cfg), metrics_from_trades(b, &cfg));
    assert!(ma.trades > 0 && mb.trades > 0);
    assert_eq!(ma.trades + mb.trades, all.trades);
    assert!((ma.roi + mb.roi - all.roi).abs() < 1e-12);
    // A loss on the first trade counts in the drawdown.
    let mut first = a[0].clone();
    first.pnl = -1_000.0;
    assert!((metrics_from_trades(&[first], &cfg).max_drawdown - 0.01).abs() < 1e-12);
}

#[test]
fn the_walk_forward_summary_is_in_r_in_forex_mode() {
    let text = wfo_summary("WFO Summary", &[2.0, -1.0, 4.0], 0.5, true);
    assert!(text.contains("Total OOS ROI: 5.00R") && text.contains("Final equity: 5.50R"), "{text}");
    let text = wfo_summary("WFO Summary", &[0.002, -0.001], 1.0, false);
    assert!(text.contains("Total OOS ROI: $100.00") && text.contains("Final equity: $100100.00"), "{text}");
}

#[test]
fn the_search_keeps_the_target_with_the_best_net_result() {
    let mut cfg = config("target");
    cfg.funding_fee = 0.2;                     // costs grow with the holding time
    let (mut chosen, mut costs_matter) = (HashSet::new(), false);
    for seed in 1..=40 {
        let bars = walk(1_500, seed);
        let sig = signals(&bars, 16, &cfg);
        let run = |rrr: usize| run_backtest(&bars, &sig, &cfg.with_rrr(Some(rrr)));
        let net: Vec<f64> = (1..=3).map(|k| run(k).1.roi).collect();
        let gross: Vec<f64> = (1..=3).map(|k| run(k).0.iter().map(|t| t.gross_pnl).sum()).collect();
        let first_best = |v: &[f64]| 1 + (0..3).rev().max_by(|&a, &b| v[a].total_cmp(&v[b])).unwrap();
        let met = search_target(&bars, &sig, &cfg);
        assert_eq!(met.rrr, Some(first_best(&net)), "seed {seed}: {net:?}");
        assert_eq!(met.roi, net[met.rrr.unwrap() - 1]);
        chosen.insert(met.rrr);
        costs_matter |= first_best(&gross) != first_best(&net);
    }
    // The data exercise the choice, and some choices differ without costs.
    assert!(chosen.len() > 1 && costs_matter);
}
