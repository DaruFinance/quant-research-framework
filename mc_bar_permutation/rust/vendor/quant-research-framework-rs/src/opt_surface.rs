//! IS parameter-robustness isosurface: dense in-sample objective
//! grid emit. OPT-IN, parity-safe. Compiled unconditionally (pure std + f64,
//! zero new crates); only INVOKED when `cfg.emit_opt_surface` is true, so
//! default runs never touch this module and stay byte-identical.
//!
//! Runs the optimiser's own target search for every cell, over the DENSE
//! lookback range (and an optional SL grid) instead of the sparse coarse+fine
//! subset, keeping every cell. Never calls `optimiser()`; never mutates its behaviour.
//!
//! Schema (identical to backtester/opt_surface.py):
//!   window_idx,regime,lb,rrr,sl_idx,sl,sharpe_mode,roi,pf,sharpe,mdd,n_trades,split
//! `split` is always "IS" (the surface is the IS objective landscape only ,
//! no OOS bars, no look-ahead). `sl_idx` is the integer SL-grid index used as
//! the cross-engine parity join key. `sharpe_mode` records the run's Sharpe
//! convention so a "Sharpe" surface never silently mixes trade/bar.
//!
//! 3-axis SL sweep is CRYPTO-ONLY: forex's module-load pip-scaling of the SL
//! makes a multiplicative SL grid ambiguous across engines, so we reject it.

use std::fs::{File, OpenOptions};
use std::io::Write;

use crate::{Bar, Config, Metrics, RawSignalsFn, parse_signals_for, run_backtest, search_target,
            lookback_range, regime_lookbacks, raw_by_lookback, search_regime_target,
            OPTIMIZE_RRR};

/// Multiplicative SL grid for 3-axis mode, applied around the base
/// stop. Mirrors `_SL_GRID_MULTIPLIERS` in backtester/opt_surface.py.
pub const SL_GRID_MULTIPLIERS: [f64; 5] = [0.5, 0.75, 1.0, 1.25, 1.5];

pub(crate) fn surface_path(cfg: &Config) -> std::path::PathBuf {
    let ledger = std::path::Path::new(&cfg.export_path);
    let name = ledger.file_name().expect("Trade ledger path needs a filename").to_string_lossy();
    let surface = if name == "trade_list.csv" { "opt_surface.csv".to_owned() }
                  else { format!("{}.opt_surface.csv", name) };
    ledger.with_file_name(surface)
}
const HEADER: &str = "window_idx,regime,lb,rrr,sl_idx,sl,sharpe_mode,roi,pf,sharpe,mdd,n_trades,split";

struct SurfaceRow {
    window_idx: String,
    regime: String,
    lb: usize,
    rrr: usize,      // 0 when OPTIMIZE_RRR off / no RRR chosen
    sl_idx: usize,   // integer SL-grid index (parity join key)
    sl: f64,         // crypto-equivalent SL percentage (pre-pip base * mult)
    roi: f64,
    pf: f64,
    sharpe: f64,
    mdd: f64,
    n_trades: usize,
}

/// f64 -> string. `{:?}` is the shortest round-trippable decimal; parity
/// compares values at rel 1e-3 + abs floor so exact digits aren't load-bearing.
fn fmtf(v: f64) -> String {
    if v.is_nan() { "nan".to_string() }
    else if v.is_infinite() { if v > 0.0 { "inf".to_string() } else { "-inf".to_string() } }
    else { format!("{:?}", v) }
}

fn sharpe_mode_str(cfg: &Config) -> &'static str {
    if cfg.sharpe_bar { "bar" } else { "trade" }
}

fn write_rows(path: &str, rows: &[SurfaceRow], smode: &str, write_header: bool) {
    let mut file = if write_header {
        let mut f = File::create(path).expect("Cannot create opt_surface file");
        writeln!(f, "{}", HEADER).unwrap();
        f
    } else {
        OpenOptions::new().append(true).open(path)
            .expect("Cannot open opt_surface file")
    };
    for r in rows {
        writeln!(
            file,
            "{},{},{},{},{},{},{},{},{},{},{},{},IS",
            r.window_idx, r.regime, r.lb, r.rrr, r.sl_idx, fmtf(r.sl), smode,
            fmtf(r.roi), fmtf(r.pf), fmtf(r.sharpe), fmtf(r.mdd), r.n_trades,
        ).unwrap();
    }
}

/// Classic per-cell metric for one (lb, sl) pair. `sl_override` substitutes the
/// swept SL into the actual stop-loss, of which targets are multiples
/// (threaded through Config.sl_override into backtest_core). When `None` the
/// base const is used, reproducing the optimiser exactly.
///
/// MIN_TRADES / drawdown filters do NOT drop the cell (we want the full
/// landscape, including rejected basins); they only would have set the cell to
/// None in the optimiser's cache. The argmax cell still matches the optimiser.
fn eval_cell_classic(
    bars: &[Bar], lb: usize, sl_override: Option<f64>,
    cfg: &Config, sig_fn: RawSignalsFn,
) -> (Metrics, usize) {
    let raw = sig_fn(bars, lb);
    let sig = parse_signals_for(&raw, bars, cfg);

    let mut c = cfg.clone();
    c.sl_override = sl_override;              // the swept stop is the real one
    if !OPTIMIZE_RRR {
        let (_, m, _, _) = run_backtest(bars, &sig, &c);
        return (m, 0);
    }
    let m = search_target(bars, &sig, &c);
    let rrr = m.rrr.unwrap_or(0);
    (m, rrr)
}

/// Emit the dense classic (non-regime) IS surface for one WFO window.
/// 3-axis SL sweep is crypto-only; in forex it is silently downgraded to the
/// 2-axis single-SL surface (the caller-level guard also rejects it).
pub fn emit_surface_classic(
    is_bars: &[Bar], window_idx: &str, cfg: &Config, sig_fn: RawSignalsFn,
    write_header: bool,
) {
    let all_lbs = lookback_range();
    let do_sl = cfg.emit_opt_surface_sl && !cfg.use_forex;
    let sl_mults: Vec<f64> = if do_sl { SL_GRID_MULTIPLIERS.to_vec() } else { vec![1.0] };
    let smode = sharpe_mode_str(cfg);
    let mut rows: Vec<SurfaceRow> = Vec::with_capacity(all_lbs.len() * sl_mults.len());
    for (si, &mult) in sl_mults.iter().enumerate() {
        let sl_cell = cfg.stop() * mult;
        let sl_override = if do_sl { Some(sl_cell) } else { None };
        for &lb in &all_lbs {
            let (m, rrr) = eval_cell_classic(is_bars, lb, sl_override, cfg, sig_fn);
            rows.push(SurfaceRow {
                window_idx: window_idx.to_string(), regime: String::new(),
                lb, rrr, sl_idx: si, sl: sl_cell,
                roi: m.roi, pf: m.pf, sharpe: m.sharpe, mdd: m.max_drawdown,
                n_trades: m.trades,
            });
        }
    }
    write_rows(&surface_path(cfg).to_string_lossy(), &rows, smode, write_header);
}

/// Emit the dense regime IS surface for one WFO window: one grid block per
/// (window, present-regime). `best_lbs` and `best_rrrs` = the optimiser's
/// FINAL per-regime picks; `labels` supplies the regime label strings.
pub fn emit_surface_regime(
    is_bars: &[Bar], regimes: &[u8], best_lbs: &[Option<usize>], best_rrrs: &[Option<usize>],
    labels: &[String], window_idx: &str, cfg: &Config, sig_fn: RawSignalsFn, write_header: bool,
) {
    let all_lbs = regime_lookbacks();
    let raw_by_lb = raw_by_lookback(
        is_bars, all_lbs.iter().chain(best_lbs.iter().flatten()).copied(), sig_fn);
    let do_sl = cfg.emit_opt_surface_sl && !cfg.use_forex;
    let sl_mults: Vec<f64> = if do_sl { SL_GRID_MULTIPLIERS.to_vec() } else { vec![1.0] };
    let smode = sharpe_mode_str(cfg);
    let n_regimes = labels.len();
    let mut rows: Vec<SurfaceRow> = Vec::new();
    for r in 0..n_regimes {
        if !regimes.iter().any(|&v| v as usize == r) { continue; }
        let label = &labels[r];
        for (si, &mult) in sl_mults.iter().enumerate() {
            let sl_cell = cfg.stop() * mult;
            let mut c = cfg.clone();
            if do_sl { c.sl_override = Some(sl_cell); }
            for &lb in &all_lbs {
                let mut lbs = best_lbs.to_vec();
                lbs[r] = Some(lb);
                let m = search_regime_target(is_bars, regimes, &raw_by_lb, &lbs, best_rrrs, r, &c);
                let rrr = m.rrr.unwrap_or(0);
                rows.push(SurfaceRow {
                    window_idx: window_idx.to_string(), regime: label.clone(),
                    lb, rrr, sl_idx: si, sl: sl_cell,
                    roi: m.roi, pf: m.pf, sharpe: m.sharpe, mdd: m.max_drawdown,
                    n_trades: m.trades,
                });
            }
        }
    }
    write_rows(&surface_path(cfg).to_string_lossy(), &rows, smode, write_header);
}
