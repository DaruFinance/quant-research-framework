// Crate-wide clippy carve-outs. Each is intentional and reviewed; collected
// here so CI can run `clippy -- -D warnings` without spurious failures.
//
// * `needless_range_loop`, the WFO/regime/news-injection inner loops use
//   index arithmetic deliberately (parity with the Python numba kernels,
//   which are also index-based). Iterator rewrites change locality and
//   make the parity diff harder to read.
// * `too_many_arguments`, `run_wfo_window` mirrors the Python
//   `_run_wfo_window` signature 1:1; refactoring to a struct would diverge
//   from the reference.
// * `manual_rem_euclid` / `manual_is_multiple_of`, the manual forms are
//   identical to what the Python source does and the lints flag stylistic
//   modernisation that would only obscure parity.
// * `field_reassign_with_default`, the `Metrics { pf: INFINITY, .. }`
//   builder used in `compute_metrics_for` is post-hoc on the empty branch
//   and not worth a struct-update rewrite.
// * `neg_cmp_op_on_partial_ord`, the regime detector explicitly uses
//   `!(a > b)` semantics; NaN guards are inserted ahead of the comparison
//   so the negation is intentional. See comment at the call site.
// * `new_without_default`, `Config::new()` is the public constructor that
//   reads the engine's compile-time constants; a `Default::default()` would
//   look like it could be reassigned to "all zeros" and is confusing here.
#![allow(clippy::needless_range_loop)]
#![allow(clippy::too_many_arguments)]
#![allow(clippy::manual_rem_euclid)]
#![allow(clippy::manual_is_multiple_of)]
#![allow(clippy::field_reassign_with_default)]
#![allow(clippy::neg_cmp_op_on_partial_ord)]
#![allow(clippy::new_without_default)]

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write as IoWrite};
use std::path::Path;
mod ledger_lock;
use ledger_lock::LedgerGuard;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

/// Set by `run` / `run_with_regime` from cfg.use_forex so prettyprint can
/// format ROI / Exp / MaxDD in R-units (forex) or dollars (crypto).
static DISPLAY_FOREX: AtomicBool = AtomicBool::new(false);

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use chrono::{TimeZone, Timelike};
use chrono_tz::America::New_York;

pub mod monte_carlo;
pub use monte_carlo::{run_trade_monte_carlo, MonteCarloMode, MonteCarloResult};
pub mod bar_permutation;
pub use bar_permutation::permute_bars;

// ============================================================================
// CONFIGURATION, mirrors backtester.py constants
// ============================================================================
// CSV path is taken from $BT_CSV at runtime (see src/main.rs); there is
// no compile-time constant for it.
const ACCOUNT_SIZE: f64 = 100_000.0;
const RISK_AMOUNT: f64 = 2_500.0;
const SLIPPAGE_PCT_DEFAULT: f64 = 0.03;
const FEE_PCT_DEFAULT: f64 = 0.02;
pub const FUNDING_FEE: f64 = 0.01;
pub const DEFAULT_LB: usize = 50;
pub const BACKTEST_CANDLES: usize = 10_000;
const OOS_CANDLES_BASE: usize = 90_000;
const USE_OOS2: bool = false;
/// `Consistency` is a project-specific example designed by Daniel Gatto. The
/// name does not refer to an established financial metric; see README.
pub const OPT_METRIC: &str = "Sharpe";
pub const MIN_TRADES: usize = 10;
pub const SMART_OPTIMIZATION: bool = false;
const DRAWDOWN_CONSTRAINT: Option<f64> = None;
const USE_MONTE_CARLO: bool = true;
const MC_MODE: MonteCarloMode = MonteCarloMode::Resampling;
const MC_SEED: u64 = 42;
const USE_SL: bool = true;
const SL_PERCENTAGE: f64 = 1.0;
const USE_TP_DEFAULT: bool = true;
const TP_PERCENTAGE_DEFAULT: f64 = 3.0;
pub const OPTIMIZE_RRR: bool = true;
pub const USE_WFO: bool = true;
const WFO_TRIGGER_MODE: &str = "candles";
pub const WFO_TRIGGER_VAL: usize = 5000;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WfoWindowMode {
    Rolling,
    Expanding,
}

impl WfoWindowMode {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "rolling" => Ok(Self::Rolling),
            "expanding" => Ok(Self::Expanding),
            _ => Err(format!(
                "BT_WFO_WINDOW_MODE must be 'rolling' or 'expanding'; got {value:?}"
            )),
        }
    }
}
const FAST_EMA_SPAN: usize = 20;

// Forex mode: the stop, target and slippage are distances in pips, results are
// in R (one R = the loss at the stop distance) and there is no funding. The
// default stop is wide enough for hourly bars of the major pairs, whose median
// range is about 13 pips. Switch it on with `Config::with_forex`.
const USE_FOREX: bool = false;
const FOREX_SL_PIPS: f64 = 30.0;
const FOREX_TP_PIPS: f64 = 90.0;
/// Sharpe convention. false = per-trade statistic (default, unchanged);
/// true = standard bar-based calendar-time Sharpe on the mark-to-market equity
/// curve. Mirrors Python `SHARPE_MODE` ("trade" | "bar").
const SHARPE_BAR: bool = false;

// Session mode: when true, only entries inside the NY tz
// [SESSION_START_HOUR:00, SESSION_END_HOUR:SESSION_END_MINUTE) window are taken; positions are
// force-closed on the last in-session bar of each NY-tz day. Times are
// interpreted in America/New_York with DST (matches Python's load_ohlc
// + in_session semantics).
const USE_SESSIONS: bool = false;
const SESSION_START_HOUR: u32 = 8;    // NY local hour
const SESSION_END_HOUR: u32 = 16;     // NY local time of the end (exclusive),
const SESSION_END_MINUTE: u32 = 50;   // 16:50 as in Python's SESSION_END.

// Robustness scenario flag: news-candle injection (sparse high-vol wicks).
// When the scenario list contains "NEWS_CANDLES_INJECTION", inject_news_candles
// produces a perturbed copy of the bar series before backtest.
const NEWS_INJECTION_SEED: u64 = 42;
// INDICATOR_VARIANCE seed: previously unseeded (paper-time review noted that
// the +/- 1 LB perturbation propagated to a different optimised parameter
// across host architectures). Seeded to 42 here so the perturbation is
// deterministic and the cross-architecture parity claim covers IND too.
const IND_VARIANCE_SEED: u64 = 42;

fn robustness_scenarios() -> Vec<(&'static str, Vec<&'static str>)> {
    vec![
        ("Test 1", vec!["ENTRY_DRIFT"]),
        ("Test 2", vec!["FEE_SHOCK"]),
        ("Test 3", vec!["SLIPPAGE_SHOCK"]),
        ("Test 4", vec!["ENTRY_DRIFT", "INDICATOR_VARIANCE"]),
    ]
}
const MAX_ROBUSTNESS_SCENARIOS: usize = 5;
const METRICS_LIST: [&str; 6] = ["ROI", "PF", "Sharpe", "WinRate", "Exp", "MaxDrawdown"];
const AGE_DATASET: usize = 0;

// ============================================================================
// DATA STRUCTURES
// ============================================================================
/// First bar of the test period: the last `oos_candles` bars, or everything
/// after the first training window when the data is shorter than that.
fn test_start(n: usize, cfg: &Config) -> usize {
    assert!(n > BACKTEST_CANDLES,
        "not enough data: {n} bars, but the first training window alone needs {BACKTEST_CANDLES}; use a longer file");
    n.saturating_sub(cfg.oos_candles).max(BACKTEST_CANDLES)
}

pub mod invariants;
pub mod metrics;
pub mod objectives;
pub mod orchestrator;

#[cfg(feature = "panel")]
pub mod panel;

#[cfg(feature = "pairs")]
pub mod pairs;

#[cfg(feature = "carry")]
pub mod carry;

// Deflated Sharpe Ratio post-processing (roadmap item 09, Rust mirror of
// `backtester/dsr.py`). Standalone scalar utility gated behind its own
// lightweight `dsr` feature so it does not drag in the panel/pairs stack.
#[cfg(feature = "dsr")]
pub mod dsr;

// Shared TradingView/pandas-style indicators (roadmap item 5, indicator
// parity). Single source of truth for the example strategies; gated behind
// the `indicators` feature so it never touches the default build or the
// default EMA-cross parity surface. Guarded by tools/parity_indicators.py.
#[cfg(feature = "indicators")]
pub mod indicators;

// Overfitting-statistics layer (roadmap item 3). PBO/CSCV + multiple-testing
// haircut. Gated behind `overfit` (pulls in `dsr` for PSR/MinTRL). Outside
// the engine parity surface; guarded by tools/parity_pbo.py / parity_multitest.py.
#[cfg(feature = "overfit")]
pub mod pbo;
#[cfg(feature = "overfit")]
pub mod multitest;
#[cfg(feature = "overfit")]
pub mod haircut;

// Volume indicators (v0.6.0). UNCONDITIONAL like src/metrics.rs.
pub mod volume;

// IS parameter-robustness isosurface emit (pure std + f64).
pub mod opt_surface;

#[derive(Clone)]
pub struct Bar {
    pub time_unix: i64,
    pub open: f64,
    pub high: f64,
    pub low: f64,
    pub close: f64,
    /// (v0.6.0): per-bar volume; 0.0 when 6th CSV column absent.
    pub volume: f64,
}

impl Bar {
    /// Construct a clean OHLC bar with volume defaulted to 0.0.
    pub fn ohlc(time_unix: i64, open: f64, high: f64, low: f64, close: f64) -> Self {
        Bar { time_unix, open, high, low, close, volume: 0.0 }
    }
}

#[derive(Clone, Debug)]
pub struct Trade {
    pub side: i8,
    pub entry_idx: i32,
    pub exit_idx: i32,
    pub entry_price: f64,
    pub exit_price: f64,
    pub qty: f64,
    pub pnl: f64,
    /// leg index within a multi-leg trade group. Always 0 in
    /// single-leg single-asset mode. Set by the backtest core at every
    /// `trades.push(...)` site; aggregation lives downstream.
    pub leg_id: u32,
    /// shared group id across legs of the same logical trade.
    /// Single-leg mode emits `trade_group_id == trades.len()` at push
    /// time so every leg row is its own group. The trade ledger CSV
    /// schema stays at 15 columns (these fields are internal); parity
    /// vs Python is preserved.
    pub trade_group_id: u64,
    /// cost decomposition. fee + slippage + funding +
    /// net_pnl == gross_pnl by construction, satisfying the leg-level
    /// identity to floating-point tolerance. net_pnl == pnl. In forex
    /// mode slippage and funding are 0 (R-unit math folds them in).
    pub fee: f64,
    pub slippage: f64,
    pub funding: f64,
    pub gross_pnl: f64,
    pub net_pnl: f64,
}

#[derive(Clone, Debug)]
pub struct Metrics {
    pub trades: usize,
    pub roi: f64,
    pub pf: f64,
    pub win_rate: f64,
    pub exp: f64,
    pub sharpe: f64,
    pub max_drawdown: f64,
    /// Daniel Gatto's project-specific example objective, not a standard
    /// financial metric.
    pub consistency: f64,
    pub rrr: Option<usize>,
}
impl Default for Metrics {
    fn default() -> Self {
        Metrics { trades:0, roi:0.0, pf:0.0, win_rate:0.0, exp:0.0, sharpe:0.0,
                  max_drawdown:0.0, consistency:0.0, rrr:None }
    }
}
impl Metrics {
    fn get(&self, key: &str) -> f64 {
        match key {
            "ROI" => self.roi, "PF" => self.pf, "Sharpe" => self.sharpe,
            "WinRate" => self.win_rate, "Exp" => self.exp,
            "MaxDrawdown" => self.max_drawdown, "Consistency" => self.consistency, _ => 0.0,
        }
    }
}

#[derive(Clone)]
pub struct Config {
    /// Per-run ledger destination. Defaults to BT_EXPORT_PATH or trade_list.csv.
    pub export_path: String,
    pub tp_percentage: f64,
    pub use_tp: bool,
    pub use_sl: bool,
    pub fee_pct: f64,
    pub slippage_pct: f64,
    pub oos_candles: usize,
    pub wfo_window_mode: WfoWindowMode,
    pub position_size: f64,
    /// Set through `with_forex`, which also sets the target and the R units.
    pub use_forex: bool,
    /// Forex mode's stop distance in pips.
    pub forex_sl_pips: f64,
    /// Forex mode's target in pips, copied to `tp_percentage` by `with_forex`.
    pub forex_tp_pips: f64,
    /// false = per-trade Sharpe (default); true = bar-based standard Sharpe.
    pub sharpe_bar: bool,
    /// Run completed-trade Monte Carlo diagnostics on the first IS sample.
    pub use_monte_carlo: bool,
    /// One null model per invocation. Resampling is the default because it
    /// produces distributions for order-invariant as well as path metrics.
    pub mc_mode: MonteCarloMode,
    /// Number of trade-level simulations. Bar permutation uses its own runner.
    pub mc_runs: usize,
    /// Stable seed for trade-level Monte Carlo diagnostics.
    pub mc_seed: u64,
    pub use_sessions: bool,
    pub session_start_hour: u32,
    pub session_end_hour: u32,
    /// Minutes past `session_end_hour`; the end itself is outside the session.
    pub session_end_minute: u32,
    /// Split the test period into two halves, OOS1 and OOS2: both are
    /// reported and the stress tests run on OOS1.
    pub use_oos2: bool,
    /// When true, the backtest core skips the first 200 bars of each
    /// segment (warm-up), mirrors Python's `use_regime` flag passed to
    /// `_backtest_numba_core`. Set true automatically by the
    /// `run_with_regime` / `run_with_regime_cfg` entrypoints; otherwise
    /// stays false and the warmup does not fire. Affects every backtest
    /// in the run, not just the regime-rotated ones, matching Python's
    /// global-flag semantics.
    pub use_regime_seg: bool,
    /// pip size for forex mode. Default 0.0001 (4-decimal pairs); set to
    /// 0.01 for JPY pairs. Ignored unless `use_forex` is true.
    pub pip_size: f64,
    /// Forex-mode account/risk normaliser. In forex mode Python sets
    /// RISK = ACCOUNT = POSITION = 1.0 so all metrics are reported in
    /// R-units; we surface the same as a single field. Default 100_000
    /// preserves crypto-mode dollar semantics when use_forex is false.
    pub account_size: f64,
    /// Confluence-filter exit-side option, mirroring Python's MASK_EXITS
    /// flag. Default false: confluence rule applies only to entries (1, 3);
    /// exits (2, 4) pass unconditionally. The Rust port does not currently
    /// implement the confluence machinery (Python's `CONFLUENCES`); this
    /// field is reserved so the Config surface stays symmetric and
    /// strategies can be ported without API churn when confluence lands.
    pub mask_exits: bool,
    /// maximum hold period in bars. 0 = no force-close
    /// (engine behaves as pre-#46). When > 0, the kernel emits a code-2
    /// / code-4 close at bar i for any open position with
    /// `(i - ent_bar) >= max_hold_bars`. Priority: news/session >
    /// hold-period > SL/TP intrabar > signal-driven.
    pub max_hold_bars: usize,
    /// Clip every trade's P&L before costs to [-1R, +RRR*R], where R is the
    /// stop distance times the quantity. Default false: a bar that opens
    /// beyond the stop books its real loss.
    pub clamp_results: bool,
    // ---- IS isosurface emit ----
    pub emit_opt_surface: bool,
    pub emit_opt_surface_sl: bool,
    pub sl_override: Option<f64>,
    // ---- benchmark v2: funding parameterization ----
    /// Funding rate (% per 8h per leg). Default = FUNDING_FEE so existing
    /// callers and the NET golden are unchanged; set 0.0 for a GROSS run.
    pub funding_fee: f64,
}
impl Config {
    pub fn new() -> Self {
        let default_oos = if USE_OOS2 { OOS_CANDLES_BASE * 2 } else { OOS_CANDLES_BASE };
        let oos = std::env::var("BT_OOS_CANDLES")
            .map(|value| value.parse::<usize>().expect("BT_OOS_CANDLES must be a positive integer"))
            .unwrap_or(default_oos);
        let mc_mode = std::env::var("BT_MC_MODE")
            .map(|value| MonteCarloMode::parse(&value).unwrap_or_else(|error| panic!("{error}")))
            .unwrap_or(MC_MODE);
        let wfo_window_mode = std::env::var("BT_WFO_WINDOW_MODE")
            .map(|value| WfoWindowMode::parse(&value).unwrap_or_else(|error| panic!("{error}")))
            .unwrap_or(WfoWindowMode::Rolling);
        let mc_runs = std::env::var("BT_MC_RUNS")
            .map(|value| value.parse::<usize>().expect("BT_MC_RUNS must be a positive integer"))
            .unwrap_or_else(|_| mc_mode.default_runs());
        Config { export_path: std::env::var("BT_EXPORT_PATH").unwrap_or_else(|_| "trade_list.csv".into()),
                 tp_percentage: TP_PERCENTAGE_DEFAULT, use_tp: USE_TP_DEFAULT, use_sl: USE_SL,
                 fee_pct: FEE_PCT_DEFAULT, slippage_pct: SLIPPAGE_PCT_DEFAULT,
                 oos_candles: oos, wfo_window_mode, position_size: RISK_AMOUNT,
                 use_forex: USE_FOREX, forex_sl_pips: FOREX_SL_PIPS, forex_tp_pips: FOREX_TP_PIPS,
                 sharpe_bar: std::env::var("BT_SHARPE_MODE").map(|v| v == "bar").unwrap_or(SHARPE_BAR),
                 use_monte_carlo: std::env::var("BT_USE_MONTE_CARLO")
                     .map(|v| v != "0" && v != "false").unwrap_or(USE_MONTE_CARLO),
                 mc_mode,
                 mc_runs,
                 mc_seed: std::env::var("BT_MC_SEED")
                     .map(|value| value.parse::<u64>().expect("BT_MC_SEED must be a non-negative integer"))
                     .unwrap_or(MC_SEED),
                 use_sessions: USE_SESSIONS,
                 session_start_hour: SESSION_START_HOUR,
                 session_end_hour: SESSION_END_HOUR,
                 session_end_minute: SESSION_END_MINUTE,
                 use_oos2: USE_OOS2, use_regime_seg: false, pip_size: 0.0001,
                 account_size: ACCOUNT_SIZE, mask_exits: false,
                 max_hold_bars: 0, clamp_results: false,
                 emit_opt_surface: std::env::var("EMIT_OPT_SURFACE")
                     .map(|v| v == "1" || v == "true").unwrap_or(false),
                 emit_opt_surface_sl: std::env::var("EMIT_OPT_SURFACE_SL")
                     .map(|v| v == "1" || v == "true").unwrap_or(false),
                 sl_override: None,
                 funding_fee: FUNDING_FEE }
    }
    /// Forex mode with the stop and target of `forex_sl_pips` and
    /// `forex_tp_pips`, and account and position set to 1 (one R). Set those
    /// two fields first. `with_forex(false)` returns to the default account,
    /// position and target.
    pub fn with_forex(mut self, on: bool) -> Self {
        if on {
            self.tp_percentage = self.forex_tp_pips;
            self.position_size = 1.0;
            self.account_size = 1.0;
        } else if self.use_forex {
            self.tp_percentage = TP_PERCENTAGE_DEFAULT;
            self.position_size = RISK_AMOUNT;
            self.account_size = ACCOUNT_SIZE;
        }
        self.use_forex = on;
        self
    }
    pub fn with_wfo_window_mode(mut self, mode: WfoWindowMode) -> Self {
        self.wfo_window_mode = mode;
        self
    }
    /// Switch the reported Sharpe to the standard bar-based calendar-time
    /// convention (default off = per-trade statistic).
    pub fn with_sharpe_bar(mut self, on: bool) -> Self { self.sharpe_bar = on; self }
    pub fn with_monte_carlo(mut self, on: bool) -> Self { self.use_monte_carlo = on; self }
    pub fn with_monte_carlo_mode(mut self, mode: MonteCarloMode) -> Self {
        self.mc_mode = mode;
        self
    }
    pub fn with_monte_carlo_runs(mut self, runs: usize) -> Self {
        assert!(runs > 0, "Monte Carlo runs must be positive");
        self.mc_runs = runs;
        self
    }
    pub fn with_monte_carlo_seed(mut self, seed: u64) -> Self { self.mc_seed = seed; self }
    /// Same as `with_forex(true)`.
    pub fn with_forex_defaults(self) -> Self { self.with_forex(true) }
    /// Set `pip_size` from the dataset path, mirroring the Python
    /// reference's import-time `PIP_SIZE` resolution. Chain after
    /// `with_forex_defaults` so JPY-quoted pairs size correctly:
    /// `Config::new().with_forex_defaults().with_pip_size_for(&csv)`.
    pub fn with_pip_size_for(mut self, csv_path: &str) -> Self {
        self.pip_size = resolve_pip_size(csv_path);
        self
    }
    /// Session from `start_h`:00 to `end_h`:00 New York time, end excluded.
    pub fn with_sessions(mut self, on: bool, start_h: u32, end_h: u32) -> Self {
        self.use_sessions = on; self.session_start_hour = start_h; self.session_end_hour = end_h;
        self.session_end_minute = 0;
        self
    }
    pub fn with_oos2(mut self, on: bool) -> Self {
        if on && !self.use_oos2 { self.oos_candles *= 2; }
        if !on && self.use_oos2 { self.oos_candles /= 2; }
        self.use_oos2 = on;
        self
    }
    pub fn with_mask_exits(mut self, on: bool) -> Self { self.mask_exits = on; self }
    /// cap the number of bars a position can be held.
    /// 0 (default) disables; >0 makes the kernel force-close at bar i
    /// when `(i - ent_bar) >= max_hold_bars`. Mirrors Python's
    /// `MAX_HOLD_BARS` module constant.
    pub fn with_max_hold_bars(mut self, n: usize) -> Self {
        self.max_hold_bars = n;
        self
    }
    /// See `Config::clamp_results`.
    pub fn with_clamp_results(mut self, on: bool) -> Self { self.clamp_results = on; self }
    pub fn with_emit_opt_surface(mut self, on: bool) -> Self { self.emit_opt_surface = on; self }
    pub fn with_emit_opt_surface_sl(mut self, on: bool) -> Self { self.emit_opt_surface_sl = on; self }
    /// The stop distance, in the units of `tp_percentage`: a percentage of
    /// the entry price, or pips in forex mode.
    fn stop(&self) -> f64 {
        self.sl_override.unwrap_or(if self.use_forex { self.forex_sl_pips } else { SL_PERCENTAGE })
    }
    /// The same configuration with the target at `rrr` times the stop.
    /// `None` keeps the configured target.
    fn with_rrr(&self, rrr: Option<usize>) -> Self {
        let mut cfg = self.clone();
        if let Some(rrr) = rrr {
            cfg.tp_percentage = rrr as f64 * self.stop();
            cfg.use_tp = true;
        }
        cfg
    }
    fn fee_rate(&self) -> f64 { self.fee_pct / 100.0 }
    fn slip(&self) -> f64 { self.slippage_pct * 0.01 }
    fn funding_rate(&self) -> f64 { self.funding_fee / 100.0 }
    fn dd_constraint(&self) -> Option<f64> { DRAWDOWN_CONSTRAINT.map(|d| d / 100.0) }
}

// ============================================================================
// Time helpers: UTC for funding (matches Python's UTC funding schedule),
// New_York for sessions (matches Python's load_ohlc tz_convert + DST).
// ============================================================================
fn utc_hour_minute(unix_ts: i64) -> (u32, u32) {
    let secs_in_day = ((unix_ts % 86400) + 86400) % 86400;
    let hour = (secs_in_day / 3600) as u32;
    let minute = ((secs_in_day % 3600) / 60) as u32;
    (hour, minute)
}

fn ny_date(unix_ts: i64) -> chrono::NaiveDate {
    chrono::Utc.timestamp_opt(unix_ts, 0).single()
        .expect("invalid unix timestamp")
        .with_timezone(&New_York).date_naive()
}

fn ny_hour_minute(unix_ts: i64) -> (u32, u32) {
    let dt = chrono::Utc.timestamp_opt(unix_ts, 0).single()
        .expect("invalid unix timestamp");
    let ny = dt.with_timezone(&New_York);
    (ny.hour(), ny.minute())
}

// ============================================================================
// 1. LOAD DATA
// ============================================================================
/// Resolve the forex pip size for a dataset path.
///
/// Mirrors the Python reference's `_resolve_pip_size`: an explicit
/// `BT_PIP_SIZE` wins, otherwise a path containing "JPY" resolves to the
/// two-decimal pip of JPY-quoted crosses and anything else to 0.0001.
/// The substring heuristic is fragile (it fires on a file named
/// "FUJPYR.csv" too), so it warns, exactly as the Python side does.
pub fn resolve_pip_size(csv_path: &str) -> f64 {
    if let Ok(raw) = std::env::var("BT_PIP_SIZE") {
        match raw.parse::<f64>() {
            Ok(v) => return v,
            Err(_) => panic!("BT_PIP_SIZE={:?} is not a valid float", raw),
        }
    }
    if csv_path.to_uppercase().contains("JPY") {
        eprintln!(
            "warning: pip_size auto-set to 0.01 because CSV path {:?} contains \
             'JPY'. This substring heuristic is fragile; set BT_PIP_SIZE \
             explicitly to silence this warning.",
            csv_path
        );
        return 0.01;
    }
    0.0001
}

pub fn load_ohlc(path: &str) -> Vec<Bar> {
    let file = File::open(path).unwrap_or_else(|_| panic!("CSV file not found: {}", path));
    let reader = BufReader::new(file);
    let mut bars: Vec<Bar> = Vec::new();
    for (i, line) in reader.lines().enumerate() {
        let line = line.expect("Failed to read line");
        if i == 0 { continue; }
        let fields: Vec<&str> = line.split(',').collect();
        if fields.len() < 5 { continue; }
        let time_unix: i64 = fields[0].trim().parse().expect("bad time");
        let open: f64 = fields[1].trim().parse().expect("bad open");
        let high: f64 = fields[2].trim().parse().expect("bad high");
        let low: f64 = fields[3].trim().parse().expect("bad low");
        let close: f64 = fields[4].trim().parse().expect("bad close");
        let volume: f64 = fields.get(5)
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .and_then(|s| s.parse::<f64>().ok())
            .unwrap_or(0.0);
        bars.push(Bar { time_unix, open, high, low, close, volume });
    }
    bars.sort_by_key(|b| b.time_unix);
    bars
}

fn age_dataset(bars: Vec<Bar>, age: usize) -> Vec<Bar> {
    if age == 0 { return bars; }
    bars[..bars.len() - age].to_vec()
}

// ============================================================================
// 2. INDICATORS - EMA matching pandas ewm(span=X, adjust=False)
// ============================================================================
pub fn compute_ema(close: &[f64], span: usize) -> Vec<f64> {
    // Ablation hook for the speed-up decomposition (tools/ablations/
    // rolling_materialized.sh). With QRF_ROLLING=materialized set, dispatch to
    // a naive O(n*w) window recompute that is numerically equivalent to the
    // shipped O(n) recursion below. That isolates the algorithmic term (rolling
    // statistics materialised the way pandas computes them) from the language
    // term. With the variable unset this is the shipped path, unchanged.
    if rolling_is_materialized() {
        return compute_ema_materialized(close, span);
    }
    let alpha = 2.0 / (span as f64 + 1.0);
    let mut ema = vec![0.0f64; close.len()];
    if close.is_empty() { return ema; }
    ema[0] = close[0];
    for i in 1..close.len() {
        // pandas' ewm kernel skips the update whenever the running average
        // already equals the incoming observation, and we mirror it. Without
        // the guard, alpha*x + (1-alpha)*x does not round back to x at every
        // span and price level: it lands one unit in the last place away for
        // 125 of the 780 (span, price) pairs we probed, always by 1.42e-14 at
        // the magnitudes involved. On a run of constant-price bars, where the
        // fast and slow EMAs are equal in exact arithmetic, that residue is
        // enough to flip a strict indicator comparison and open a trade the
        // reference does not. Forward-filled non-trading hours make such runs
        // common in FX series.
        ema[i] = if ema[i - 1] == close[i] {
            close[i]
        } else {
            alpha * close[i] + (1.0 - alpha) * ema[i - 1]
        };
    }
    ema
}

/// True iff QRF_ROLLING=materialized is set.
#[inline]
fn rolling_is_materialized() -> bool {
    std::env::var("QRF_ROLLING")
        .map(|v| v == "materialized")
        .unwrap_or(false)
}

/// Window multiplier for the materialised EMA. With adjust=False the EMA is an
/// infinite geometric-weighted sum of past closes with ratio (1-alpha), so a
/// finite window of W = MULT*span truncates a tail of weight (1-alpha)^W. At
/// MULT=40 that tail is ~exp(-80) for any span, far inside the 1e-3 parity
/// tolerance, while the per-bar work is still a genuine O(n*w) recompute.
const EMA_MAT_WINDOW_MULT: usize = 40;

/// Effective window multiplier; QRF_ROLLING_MULT overrides the default. Dialling
/// it down tightens the window and shows the apparent algorithmic factor is a
/// function of the window, not a property of the engines.
#[inline]
fn ema_mat_window_mult() -> usize {
    std::env::var("QRF_ROLLING_MULT")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&m| m >= 1)
        .unwrap_or(EMA_MAT_WINDOW_MULT)
}

/// Naive O(n*w) EMA. For every output bar, re-walk a finite window of preceding
/// closes and accumulate the geometric weights from scratch, mimicking how a
/// materialised rolling reduction recomputes each window.
fn compute_ema_materialized(close: &[f64], span: usize) -> Vec<f64> {
    let n = close.len();
    let mut ema = vec![0.0f64; n];
    if n == 0 { return ema; }
    let alpha = 2.0 / (span as f64 + 1.0);
    let one_minus = 1.0 - alpha;
    let window = span.saturating_mul(ema_mat_window_mult()).max(1);
    ema[0] = close[0];
    for i in 1..n {
        let start = i.saturating_sub(window);
        // Seed on the truncation boundary: below `window` bars of history the
        // window covers the whole series, so seed with close[0] exactly as the
        // recursion does; past it, the truncated tail is negligible.
        let mut acc = if start == 0 {
            close[0] * one_minus.powi(i as i32)
        } else {
            close[start] * one_minus.powi((i - start) as i32)
        };
        for k in (start + 1)..=i {
            acc += alpha * close[k] * one_minus.powi((i - k) as i32);
        }
        ema[i] = acc;
    }
    ema
}

// ============================================================================
// 3. RAW SIGNALS, provided by the caller. See src/main.rs for the reference
// EMA-crossover implementation and examples/atr_cross.rs for an ATR variant.
// ============================================================================
pub type RawSignalsFn = fn(&[Bar], usize) -> Vec<i8>;

/// Pluggable regime-detector contract, mirrors Python's `detect_regimes`.
/// Returns one label per bar drawn from `REGIME_LABELS` (encoded as a u8
/// index into that slice). Length must match `bars`. Detectors must be free
/// of look-ahead, only data from bars `0..i` may inform the label at bar `i`.
///
/// Plug a custom detector through `RegimeConfig::new(labels, detector)` and
/// run via `run_with_regime` / `run_with_regime_cfg`. The engine handles
/// per-regime LB optimisation and OOS LB rotation inside each WFO window.
pub type RegimeDetectorFn = fn(&[Bar]) -> Vec<u8>;
pub const REGIME_LABELS: &[&str] = &["Uptrend", "Downtrend", "Ranging"];

// ============================================================================
// 4. PARSE SIGNALS (flip detection)
// ============================================================================
pub fn parse_signals(raw: &[i8]) -> Vec<i8> {
    parse_signals_with_flags(raw, None)
}

/// Session-aware parse: when an out-of-session bar is hit, `pos` is dropped
/// and the *next* in-session bar snaps `pos` to that bar's raw value WITHOUT
/// emitting a flip (matches Python's `_parse_signals_numba` semantics).
/// `in_flags` must be the same length as `raw` if provided.
pub fn parse_signals_with_flags(raw: &[i8], in_flags: Option<&[bool]>) -> Vec<i8> {
    parse_signals_core(raw, in_flags, None)
}

fn parse_signals_core(raw: &[i8], in_flags: Option<&[bool]>, new_day: Option<&[bool]>) -> Vec<i8> {
    let n = raw.len();
    let mut sig = vec![0i8; n];
    let mut pos: i8 = 0;
    let initial_in = in_flags.map(|f| f.first().copied().unwrap_or(true)).unwrap_or(true);
    let mut in_prev = initial_in;
    for i in 0..n {
        let r = raw[i];
        let in_now = in_flags.map(|f| f[i]).unwrap_or(true);
        if !in_now {
            in_prev = false;
            continue;
        }
        if !in_prev || new_day.is_some_and(|d| d[i]) {
            pos = r;
            in_prev = true;
            continue;
        }
        if r == 1 && pos != 1 { sig[i] = 1; pos = 1; }
        else if r == -1 && pos != -1 { sig[i] = 3; pos = -1; }
    }
    sig
}

/// Build the in-session mask for a slice of bars given a Config.
/// Matches the in-session computation used inside `backtest_core`.
pub fn compute_in_flags(bars: &[Bar], cfg: &Config) -> Vec<bool> {
    bars.iter().map(|b| {
        if !cfg.use_sessions { return true; }
        let (h, m) = ny_hour_minute(b.time_unix);
        h >= cfg.session_start_hour
            && h * 60 + m < cfg.session_end_hour * 60 + cfg.session_end_minute
    }).collect()
}

/// True where a bar's New York date differs from the bar before it. A session
/// never runs past midnight, so the change of date ends it even when the file
/// has no bar outside the session.
fn new_day(bars: &[Bar]) -> Vec<bool> {
    let days: Vec<_> = bars.iter().map(|b| ny_date(b.time_unix)).collect();
    (0..days.len()).map(|i| i > 0 && days[i] != days[i - 1]).collect()
}

/// Engine-internal session-aware parse: applies the session mask up front
/// when `cfg.use_sessions` is set, mirroring Python's `parse_signals(raw, times)`.
fn parse_signals_for(raw: &[i8], bars: &[Bar], cfg: &Config) -> Vec<i8> {
    if cfg.use_sessions {
        let flags = compute_in_flags(bars, cfg);
        parse_signals_core(raw, Some(&flags), Some(&new_day(bars)))
    } else {
        parse_signals_with_flags(raw, None)
    }
}

// ============================================================================
// 5. BACKTEST CORE
// ============================================================================
/// An open position and what it has cost so far.
struct Position {
    side: i8,
    bar: usize,
    price: f64,
    qty: f64,
    fee: f64,
    funding: f64,
    /// Target distance, fixed when the position opens.
    target: f64,
}

/// Net P&L of a trade. With `clamp_results`, P&L before costs is clipped to
/// [-1R, +RRR*R], where R is the stop distance times the quantity.
fn net_pnl(p: &Position, exit_price: f64, costs: f64, stop: f64, cfg: &Config) -> f64 {
    let gain = if p.side == 1 { exit_price - p.price } else { p.price - exit_price };
    if cfg.clamp_results && stop > 0.0 {
        let r_size = if cfg.use_forex { stop } else { p.price * (stop / 100.0) };
        let r_value = (gain / r_size).max(-1.0).min(p.target / stop);
        r_value * p.qty * r_size - costs
    } else {
        p.qty * gain - costs
    }
}

/// `targets` gives the target distance per bar, in the units of
/// `tp_percentage`; a trade keeps the one of its entry bar.
fn backtest_core(bars: &[Bar], sig: &[i8], cfg: &Config, targets: Option<&[f64]>) -> (Vec<Trade>, Metrics, Vec<f64>, Vec<f64>) {
    let n = bars.len();
    let fee_rate = cfg.fee_rate();
    let funding_rate = cfg.funding_rate();
    // In forex mode the stop, target and slippage are pip distances and one
    // unit of risk is 1 R.
    let unit = if cfg.use_forex { cfg.pip_size } else { 1.0 };
    let stop = cfg.stop() * unit;
    assert!(!cfg.use_forex || stop > 0.0, "forex mode needs a stop distance: 1 R is the loss at the stop");
    let position_size = if cfg.use_forex { 1.0 } else { cfg.position_size };
    let slip = if cfg.use_forex { cfg.slippage_pct * unit } else { cfg.slip() };
    // Price of an order after slippage; `direction` is 1 to buy, -1 to sell.
    // Slippage is a price distance in forex mode, a fraction of price otherwise.
    let fill = |price: f64, direction: f64| {
        if cfg.use_forex { price + direction * slip } else { price * (1.0 + direction * slip) }
    };
    // Price at a distance from the entry: additive in forex mode, a
    // percentage otherwise.
    let level = |price: f64, direction: f64, distance: f64| {
        if cfg.use_forex { price + direction * distance }
        else { price * (1.0 + direction * distance / 100.0) }
    };

    let funding_mask: Vec<bool> = if cfg.use_forex {
        vec![false; bars.len()]
    } else {
        bars.iter().map(|b| {
            let (h, m) = utc_hour_minute(b.time_unix);
            m == 0 && (h == 0 || h == 8 || h == 16)
        }).collect()
    };

    let in_session: Vec<bool> = compute_in_flags(bars, cfg);
    let session_end_bar: Vec<bool> = {
        let mut out = vec![false; bars.len()];
        if cfg.use_sessions {
            let new_day = new_day(bars);
            for i in 0..bars.len() {
                let next_in = i + 1 < bars.len() && in_session[i + 1] && !new_day[i + 1];
                if in_session[i] && !next_in { out[i] = true; }
            }
        }
        out
    };

    let mut trades: Vec<Trade> = Vec::new();
    let mut equity_list: Vec<f64> = vec![cfg.account_size];

    let open = |side: i8, idx: usize, price: f64| -> Position {
        let price = fill(price, side as f64);
        let (qty, fee) = if cfg.use_forex {
            // A move of the stop distance is worth one unit of risk.
            let qty = position_size / stop;
            (qty, qty * price * fee_rate)
        } else {
            (position_size / price, position_size * fee_rate)
        };
        let target = targets.map_or(cfg.tp_percentage, |t| t[idx]) * unit;
        Position { side, bar: idx, price, qty, fee, funding: 0.0, target }
    };
    // Close at `price` before slippage and book the trade.
    let mut close = |p: Position, idx: usize, price: f64| {
        let exit_price = fill(price, -(p.side as f64));
        let fee_exit = p.qty * exit_price * fee_rate;
        let pnl = net_pnl(&p, exit_price, p.fee + fee_exit + p.funding, stop, cfg);
        let (fee, slippage, funding, gross_pnl) = decompose_costs(
            p.side, p.price, exit_price, p.qty, p.fee, fee_exit, p.funding, slip,
            cfg.use_forex, pnl);
        trades.push(Trade { side: p.side, entry_idx: p.bar as i32, exit_idx: idx as i32,
            entry_price: p.price, exit_price, qty: p.qty, pnl, leg_id: 0,
            trade_group_id: trades.len() as u64, fee, slippage, funding,
            gross_pnl, net_pnl: pnl });
        let last_eq = *equity_list.last().unwrap();
        equity_list.push(last_eq + pnl);
    };
    let mut position: Option<Position> = None;

    for idx in 0..n {
        // Match Python's `for idx in session_idxs:` behaviour, out-of-session
        // bars are skipped entirely so neither funding, SL/TP, nor entries fire.
        if cfg.use_sessions && !in_session[idx] { continue; }

        if funding_mask[idx] {
            if let Some(p) = &mut position {
                // Accrued here, charged once: it is part of the trade's net PnL,
                // which is what moves equity when the position closes.
                p.funding += p.qty * bars[idx].open * funding_rate;
            }
        }
        let mut code = sig[idx];

        // 200-bar warmup mirrors Python's `if use_regime and idx < 200: continue`
        // in `_backtest_numba_core`. Active only when the regime engine is in
        // use; otherwise this is a no-op. See `Config::use_regime_seg`.
        if cfg.use_regime_seg && idx < 200 { continue; }

        // On the last in-session bar of the NY day an open position is closed
        // at the open, whatever the signal, and no position is opened. Same
        // rule as Python's `_backtest_numba_core`.
        let close_code = position.as_ref().map_or(0, |p| if p.side == 1 { 2 } else { 4 });
        if cfg.use_sessions && session_end_bar[idx] {
            code = close_code;
        } else if cfg.max_hold_bars > 0 && code != 2 && code != 4 {
            // Holding limit; the session end takes precedence.
            if position.as_ref().is_some_and(|p| idx - p.bar >= cfg.max_hold_bars) {
                code = close_code;
            }
        }
        let price_open = bars[idx].open;

        // 1 = long, 3 = short: close the opposite position, open if flat.
        // 2 = exit long, 4 = exit short.
        let (closes, opens) = match code { 1 => (-1, 1), 3 => (1, -1), 2 => (1, 0), 4 => (-1, 0), _ => (0, 0) };
        if let Some(p) = position.take_if(|p| p.side == closes) { close(p, idx, price_open); }
        if opens != 0 && position.is_none() { position = Some(open(opens, idx, price_open)); }

        // SL/TP check. Runs after the orders at this bar's open, on whatever
        // position is then held, so a position opened on this bar is
        // protected from its first bar and one closed at the open cannot also
        // hit a level later in the same bar.
        let Some(p) = &position else { continue };
        let side = p.side as f64;
        let (sl_pr, tp_pr) = (level(p.price, -side, stop), level(p.price, side, p.target));
        let bar = &bars[idx];
        let hit_sl = cfg.use_sl && if p.side == 1 { bar.low <= sl_pr } else { bar.high >= sl_pr };
        let hit_tp = cfg.use_tp && if p.side == 1 { bar.high >= tp_pr } else { bar.low <= tp_pr };
        // Both levels inside one bar: the order is unknown, so the stop wins.
        let exit = if hit_sl {
            // The bar opened beyond the stop: the stop price was never
            // available, so the fill is the open.
            if p.bar == idx { sl_pr }
            else if p.side == 1 { sl_pr.min(price_open) }
            else { sl_pr.max(price_open) }
        } else if hit_tp {
            // A target passed at the open still fills at the target, the
            // conservative side.
            tp_pr
        } else { continue };
        close(position.take().unwrap(), idx, exit);
    }

    // A position still open at the end of the data closes at the last bar's
    // open, as in the Python reference.
    if let Some(p) = position { close(p, n - 1, bars[n - 1].open); }

    // Equity / returns scaling: forex normalises to position_size_fx (=1.0)
    // → eq_frac becomes cumulative R-units starting at 0; crypto normalises
    // to ACCOUNT_SIZE. Matches Python's `if use_forex` branch in numba_core.
    let (eq_frac, rets): (Vec<f64>, Vec<f64>) = if cfg.use_forex {
        let pnls: Vec<f64> = trades.iter().map(|t| t.pnl / position_size).collect();
        let mut eq = vec![0.0f64];
        let mut cum = 0.0;
        for &r in &pnls { cum += r; eq.push(cum); }
        (eq, pnls)
    } else {
        let eq: Vec<f64> = equity_list.iter().map(|e| e / cfg.account_size).collect();
        let r: Vec<f64> = trades.iter().map(|t| t.pnl / cfg.account_size).collect();
        (eq, r)
    };
    let mut metrics = compute_metrics_for(&rets, &eq_frac, cfg.use_forex);
    // Standard (bar-based) Sharpe override. Default sharpe_bar=false leaves the
    // per-trade statistic untouched (bit-identical to prior releases).
    if cfg.sharpe_bar {
        metrics.sharpe = bar_based_sharpe(bars, &trades, cfg);
    }
    (trades, metrics, eq_frac, rets)
}

fn run_backtest(bars: &[Bar], sig: &[i8], cfg: &Config) -> (Vec<Trade>, Metrics, Vec<f64>, Vec<f64>) {
    backtest_core(bars, sig, cfg, None)
}

#[derive(Clone, Debug)]
pub struct FrozenBacktestResult {
    pub trades: Vec<Trade>,
    pub metrics: Metrics,
    pub equity: Vec<f64>,
    pub returns: Vec<f64>,
}

/// Run one frozen strategy specification on the supplied bars.
///
/// This entrypoint does not optimise parameters. The caller provides the
/// strategy function and fixed lookback, so bar-permutation runs regenerate
/// signals from every permuted OHLCV path instead of replaying old signals.
pub fn run_frozen_backtest(
    bars: &[Bar],
    cfg: &Config,
    lookback: usize,
    signal_fn: RawSignalsFn,
) -> Result<FrozenBacktestResult, String> {
    if bars.len() < 2 {
        return Err("a frozen backtest requires at least 2 bars".into());
    }
    let raw = signal_fn(bars, lookback);
    if raw.len() != bars.len() {
        return Err(format!(
            "strategy returned {} signals for {} bars",
            raw.len(),
            bars.len()
        ));
    }
    if raw.iter().any(|signal| !matches!(*signal, -1..=1)) {
        return Err("raw strategy signals must be -1, 0 or 1".into());
    }
    let signals = parse_signals_for(&raw, bars, cfg);
    let (trades, metrics, equity, returns) = run_backtest(bars, &signals, cfg);
    Ok(FrozenBacktestResult { trades, metrics, equity, returns })
}

/// Benchmark-only access to the existing signal-driven core with SL/TP
/// exits disabled. The `benchmark-internal` feature keeps this adapter out
/// of the default public API while allowing external engines to consume the
/// same precomputed event codes and execution contract.
#[cfg(feature = "benchmark-internal")]
#[doc(hidden)]
pub fn benchmark_backtest(
    bars: &[Bar],
    sig: &[i8],
    cfg: &Config,
) -> (Vec<Trade>, Metrics, Vec<f64>, Vec<f64>) {
    let mut cfg = cfg.clone();
    cfg.use_tp = false;
    cfg.use_sl = false;
    backtest_core(bars, sig, &cfg, None)
}

/// cost decomposition for a single trade leg. Returns
/// `(fee, slippage, funding, gross_pnl)` satisfying
/// `gross_pnl - fee - slippage - funding == pnl` to fp tolerance.
/// Crypto recovers raw prices via the inverse slippage adjust:
///   `raw_entry = entry_price / (1 + slip)`  for long entry
///   `raw_exit  = exit_price  / (1 - slip)`  for long exit
///   (mirror for short)
/// In forex mode `slip` is a price distance, so `slippage = 2 * qty * slip`.
fn decompose_costs(
    side_val: i8,
    entry_price: f64,
    exit_price: f64,
    qty: f64,
    fee_entry: f64,
    fee_exit: f64,
    funding_acc: f64,
    slip: f64,
    use_forex: bool,
    pnl: f64,
) -> (f64, f64, f64, f64) {
    let fee_total = fee_entry + fee_exit;
    if use_forex {
        let slippage = 2.0 * qty * slip;
        return (fee_total, slippage, funding_acc, pnl + fee_total + slippage + funding_acc);
    }
    let (raw_entry, raw_exit) = if side_val == 1 {
        (entry_price / (1.0 + slip), exit_price / (1.0 - slip))
    } else {
        (entry_price / (1.0 - slip), exit_price / (1.0 + slip))
    };
    let slippage = qty * slip * (raw_entry + raw_exit);
    let funding = funding_acc;
    let gross_pnl = pnl + fee_total + slippage + funding;
    (fee_total, slippage, funding, gross_pnl)
}

pub fn compute_metrics_for(rets: &[f64], eq_frac: &[f64], use_forex: bool) -> Metrics {
    let tc = rets.len();
    if tc == 0 {
        let mut m = Metrics::default();
        m.pf = f64::INFINITY;
        return m;
    }
    let wr = rets.iter().filter(|&&r| r > 0.0).count() as f64 / tc as f64;
    let roi = if use_forex { *eq_frac.last().unwrap() } else { eq_frac.last().unwrap() - 1.0 };
    let wins_sum: f64 = rets.iter().filter(|&&r| r > 0.0).sum();
    let losses_sum: f64 = rets.iter().filter(|&&r| r <= 0.0).map(|r| -r).sum();
    let pf = if losses_sum > 0.0 { wins_sum / losses_sum } else { f64::INFINITY };
    let wins_count = rets.iter().filter(|&&r| r > 0.0).count();
    let losses_count = rets.iter().filter(|&&r| r <= 0.0).count();
    let mw = if wins_count > 0 { wins_sum / wins_count as f64 } else { 0.0 };
    let ml = if losses_count > 0 { losses_sum / losses_count as f64 } else { 0.0 };
    let exp = mw * wr - ml * (1.0 - wr);
    let mean: f64 = rets.iter().sum::<f64>() / tc as f64;
    let variance: f64 = rets.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / tc as f64;
    let std = variance.sqrt();
    let shp = if tc > 1 && std > 0.0 { mean / std * (tc as f64).sqrt() } else { 0.0 };
    let mut hw = vec![0.0f64; eq_frac.len()];
    hw[0] = eq_frac[0];
    for i in 1..eq_frac.len() { hw[i] = hw[i-1].max(eq_frac[i]); }
    let dd = if use_forex {
        (0..eq_frac.len()).map(|i| hw[i] - eq_frac[i]).fold(0.0f64, f64::max)
    } else {
        (0..eq_frac.len()).map(|i| if hw[i] > 0.0 { (hw[i]-eq_frac[i])/hw[i] } else { 0.0 }).fold(0.0f64, f64::max)
    };
    // Daniel Gatto's project-specific Consistency example weights 5
    // chronological return segments and blends them with total ROI.
    let w = [0.0117, 0.0317, 0.0861, 0.2341, 0.6364];
    let segments = split_into_5(rets);
    let seg_sums: Vec<f64> = segments.iter().map(|s| s.iter().sum::<f64>()).collect();
    let weighted: f64 = w.iter().zip(seg_sums.iter()).map(|(wi, si)| wi * si).sum();
    let consistency = 0.6 * weighted + 0.4 * roi;
    Metrics { trades: tc, roi, pf, win_rate: wr, exp, sharpe: shp, max_drawdown: dd, consistency, rrr: None }
}

/// Equity at every bar: `start`, plus the P&L of closed trades, plus the open
/// position marked at the bar's close. Mirrors Python's `_bar_equity`.
fn bar_equity(bars: &[Bar], trades: &[Trade], start: f64) -> Vec<f64> {
    let n = bars.len();
    let mut realized = vec![0.0f64; n];
    let mut unreal = vec![0.0f64; n];
    for t in trades {
        if t.exit_idx < t.entry_idx { continue; }
        let (e, x) = (t.entry_idx as usize, t.exit_idx as usize);
        if x < n { realized[x..].iter_mut().for_each(|r| *r += t.pnl); }
        let d = if t.side == 1 { 1.0 } else { -1.0 };
        for i in e..x.min(n) { unreal[i] = d * t.qty * (bars[i].close - t.entry_price); }
    }
    realized.iter().zip(&unreal).map(|(r, u)| start + r + u).collect()
}

/// Standard calendar-time Sharpe on the per-bar mark-to-market equity curve.
/// 1:1 with Python `_bar_based_sharpe` (parity): equity at every bar is
/// account + realised PnL of closed trades + unrealised MtM of the open
/// position; per-bar returns are compounding (crypto) or additive R (forex),
/// annualised by periods-per-Julian-year from the median bar spacing.
fn bar_based_sharpe(bars: &[Bar], trades: &[Trade], cfg: &Config) -> f64 {
    let n = bars.len();
    if n < 3 || trades.is_empty() { return 0.0; }
    let equity = bar_equity(bars, trades, if cfg.use_forex { 0.0 } else { cfg.account_size });
    let ret = equity.windows(2).map(|w| {
        if cfg.use_forex { w[1] - w[0] } else { (w[1] - w[0]) / w[0] }
    });
    let ret: Vec<f64> = ret.filter(|r| r.is_finite()).collect();
    if ret.len() < 2 { return 0.0; }
    let mean = ret.iter().sum::<f64>() / ret.len() as f64;
    let var = ret.iter().map(|r| (r - mean).powi(2)).sum::<f64>() / ret.len() as f64;
    let std = var.sqrt();
    if std <= 0.0 { return 0.0; }
    let mut diffs: Vec<i64> = (1..n).map(|i| bars[i].time_unix - bars[i-1].time_unix).collect();
    diffs.sort_unstable();
    let m = diffs.len();
    let sec = if m == 0 { 0.0 }
        else if m % 2 == 1 { diffs[m/2] as f64 }
        else { (diffs[m/2 - 1] + diffs[m/2]) as f64 / 2.0 };
    let ppy = if sec > 0.0 { 31_557_600.0 / sec } else { 1.0 };
    mean / std * ppy.sqrt()
}

fn split_into_5(arr: &[f64]) -> Vec<Vec<f64>> {
    let n = arr.len();
    let mut result = Vec::with_capacity(5);
    let mut start = 0;
    for k in 0..5usize {
        let end = start + (n + k) / 5;
        result.push(arr[start..end].to_vec());
        start = end;
    }
    result
}

// ============================================================================
// 6. OPTIMISER
// ============================================================================
fn lookback_range() -> Vec<usize> {
    let lo = (DEFAULT_LB as f64 * 0.25) as usize;
    let hi = (DEFAULT_LB as f64 * 1.5) as usize + 1;
    (lo..hi).collect()
}

/// Targets tried by the search, as multiples of the stop.
const RRR_MULTIPLES: std::ops::RangeInclusive<usize> = 1..=3;

/// Backtest each target multiple and keep the one with the highest net
/// result, all costs included. The smallest multiple wins a tie. The chosen
/// multiple is in `Metrics::rrr`. Mirrors Python's `_search_target`.
fn search_target(bars: &[Bar], sig: &[i8], cfg: &Config) -> Metrics {
    let mut best: Option<Metrics> = None;
    for rrr in RRR_MULTIPLES {
        let (_, mut met, _, _) = run_backtest(bars, sig, &cfg.with_rrr(Some(rrr)));
        met.rrr = Some(rrr);
        if best.as_ref().is_none_or(|b| met.roi > b.roi) { best = Some(met); }
    }
    best.unwrap()
}

fn optimiser(bars: &[Bar], cfg: &Config, sig_fn: RawSignalsFn) -> (Option<usize>, Metrics) {
    let all_lbs = lookback_range();
    let mut eval_cache: HashMap<usize, Option<(f64, usize, Metrics)>> = HashMap::new();

    let evaluate = |lb: usize, cache: &mut HashMap<usize, Option<(f64, usize, Metrics)>>| -> Option<(f64, usize, Metrics)> {
        if let Some(cached) = cache.get(&lb) { return cached.clone(); }
        let raw = sig_fn(bars, lb);
        let sig = parse_signals_for(&raw, bars, cfg);
        let met = if !OPTIMIZE_RRR {
            let (_, m, _, _) = run_backtest(bars, &sig, cfg);
            m
        } else {
            search_target(bars, &sig, cfg)
        };
        if met.trades < MIN_TRADES { cache.insert(lb, None); return None; }
        if let Some(dd_c) = cfg.dd_constraint() {
            if met.max_drawdown > dd_c { cache.insert(lb, None); return None; }
        }
        let val = if OPT_METRIC == "MaxDrawdown" { -met.get(OPT_METRIC) } else { met.get(OPT_METRIC) };
        let result = Some((val, lb, met));
        cache.insert(lb, result.clone());
        result
    };

    let coarse_lbs: Vec<usize> = all_lbs.iter().step_by(2).copied().collect();
    let mut coarse_results: Vec<(f64, usize, Metrics)> = Vec::new();
    for &lb in &coarse_lbs {
        if let Some(r) = evaluate(lb, &mut eval_cache) { coarse_results.push(r); }
    }
    if coarse_results.is_empty() {
        println!("No lookback meets drawdown constraint, using raw LB {}", DEFAULT_LB);
        let raw = sig_fn(bars, DEFAULT_LB);
        let sig = parse_signals_for(&raw, bars, cfg);
        let (_, m, _, _) = run_backtest(bars, &sig, cfg);
        return (Some(DEFAULT_LB), m);
    }
    coarse_results.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let (_, best_lb, _) = coarse_results[0].clone();
    let idx_in_all = all_lbs.iter().position(|&l| l == best_lb).unwrap();
    let mut candidates: Vec<(f64, usize, Metrics)> = vec![coarse_results[0].clone()];
    if idx_in_all > 0 {
        if let Some(r) = evaluate(all_lbs[idx_in_all - 1], &mut eval_cache) { candidates.push(r); }
    }
    if idx_in_all + 1 < all_lbs.len() {
        if let Some(r) = evaluate(all_lbs[idx_in_all + 1], &mut eval_cache) { candidates.push(r); }
    }
    candidates.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());

    let mut selected = candidates[0].clone();
    if SMART_OPTIMIZATION {
        let all_lb_set: HashSet<usize> = all_lbs.iter().copied().collect();
        for cand in &candidates {
            let (_, lb_cand, ref met_cand) = *cand;
            let pf_cand = met_cand.pf;
            let mut ok = true;
            for &delta in &[-1i64, 1i64] {
                let neigh = (lb_cand as i64 + delta) as usize;
                if all_lb_set.contains(&neigh) {
                    if let Some(neigh_res) = evaluate(neigh, &mut eval_cache) {
                        if pf_cand > 1.10 * neigh_res.2.pf { ok = false; break; }
                    }
                }
            }
            if ok {
                if lb_cand != candidates[0].1 {
                    println!("Smart Optimization: switched from LB {} to LB {} because PF spike exceeded 10% vs neighbors.", candidates[0].1, lb_cand);
                }
                selected = cand.clone();
                break;
            }
        }
    }
    (Some(selected.1), selected.2)
}

// ============================================================================
// 7. MONTE CARLO
// ============================================================================
fn print_monte_carlo(arr: &[f64], cfg: &Config) {
    if arr.is_empty() {
        println!(" Monte Carlo skipped: no return series provided.");
        return;
    }
    let mut result = run_trade_monte_carlo(
        arr,
        cfg.mc_mode,
        cfg.mc_runs,
        cfg.mc_seed,
        cfg.use_forex,
    )
    .unwrap_or_else(|error| panic!("Monte Carlo failed: {error}"));
    println!(
        "\n Monte Carlo ({}, seed={}, runs={})",
        result.mode.as_str(), result.seed, result.completed_runs
    );
    println!(" Sharpe: {}", result.sharpe_convention);
    println!(" Drawdown: {}", result.drawdown_convention);
    for metric in &result.metrics {
        println!(
            "  {:>12}: {:7.3}th percentile (ties={})",
            metric.name, metric.percentile_midrank, metric.ties
        );
    }
    result
        .equity_finals
        .sort_by(|left, right| left.partial_cmp(right).unwrap());
    println!("\n Equity Curve Final Value Percentiles ");
    for percentile in [5usize, 25, 50, 75, 95] {
        let index = ((percentile as f64 / 100.0 * result.equity_finals.len() as f64) as usize)
            .min(result.equity_finals.len() - 1);
        println!("  {:>2}th pct: {:9.4}", percentile, result.equity_finals[index]);
    }
    println!("\nSimulations ending with LOSS:           {:5.1}%", result.loss_percent);
    println!(
        "Simulations max-DD > 80 %:              {:5.1}%\n",
        result.drawdown_over_80_percent
    );
}

// ============================================================================
// 8. PRINTER
// ============================================================================
fn fmt_money(val: f64) -> String {
    let s = format!("{:.2}", val.abs());
    let parts: Vec<&str> = s.split('.').collect();
    let int_part = parts[0];
    let dec_part = parts[1];
    let chars: Vec<char> = int_part.chars().collect();
    let mut result = String::new();
    for (i, c) in chars.iter().enumerate() {
        if i > 0 && (chars.len() - i) % 3 == 0 { result.push(','); }
        result.push(*c);
    }
    if val < 0.0 { format!("-{}.{}", result, dec_part) } else { format!("{}.{}", result, dec_part) }
}

fn prettyprint(tag: &str, m: &Metrics, lb: Option<usize>) {
    let lb_note = if let Some(l) = lb { format!("(LB {}) ", l) } else { String::new() };
    let rrr_note = if let Some(r) = m.rrr { format!("  RRR:{}", r) } else { String::new() };
    if DISPLAY_FOREX.load(Ordering::Relaxed) {
        // Forex: R-unit display, no dollar scaling. Matches Python's
        // FOREX_MODE branch in prettyprint.
        println!("{:>8} {}| Trades:{:4}  ROI:{:7.2}R  PF:{:6.2}  Shp:{:6.2}  Win:{:6.2}%  Exp:{:7.2}R  MaxDD:{:7.2}R{}",
            tag, lb_note, m.trades, m.roi, m.pf, m.sharpe,
            m.win_rate * 100.0, m.exp, m.max_drawdown, rrr_note);
    } else {
        println!("{:>8} {}| Trades:{:4}  ROI:${}  PF:{:6.2}  Shp:{:6.2}  Win:{:6.2}%  Exp:${}  MaxDD:${}{}",
            tag, lb_note, m.trades, fmt_money(m.roi * ACCOUNT_SIZE), m.pf, m.sharpe,
            m.win_rate * 100.0, fmt_money(m.exp * ACCOUNT_SIZE), fmt_money(m.max_drawdown * ACCOUNT_SIZE), rrr_note);
    }
}

// ============================================================================
// 9. EXPORT TRADES
// ============================================================================
fn export_trades(trades: &[Trade], bars: &[Bar], strat: &str, window: &str, sample: &str,
    path: &str, write_header: bool) {
    let _ledger = LedgerGuard::acquire(path);
    let file = if write_header {
        File::create(path).expect("Cannot create export file")
    } else {
        std::fs::OpenOptions::new().append(true).open(path).expect("Cannot open export file")
    };
    let mut writer = BufWriter::new(file);
    if write_header {
        writeln!(writer, "strategy,window,sample,side,entry_time,open_entry,high_entry,low_entry,close_entry,exit_time,open_exit,high_exit,low_exit,close_exit,pnl")
            .expect("Cannot write export header");
    }
    for t in trades {
        let ei = t.entry_idx as usize; let xi = t.exit_idx as usize;
        let side_str = if t.side == 1 { "long" } else { "short" };
        writeln!(writer, "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            strat, window, sample, side_str,
            bars[ei].time_unix, bars[ei].open, bars[ei].high, bars[ei].low, bars[ei].close,
            bars[xi].time_unix, bars[xi].open, bars[xi].high, bars[xi].low, bars[xi].close,
            t.pnl).expect("Cannot write trade ledger");
    }
    writer.flush().expect("Cannot flush trade ledger");
}

// ============================================================================
// UTILITY
// ============================================================================
fn drift_entries(sig: &[i8]) -> Vec<i8> {
    let mut out = vec![0i8; sig.len()];
    for (i, &code) in sig.iter().enumerate() {
        if code == 1 || code == 3 { if i + 1 < sig.len() { out[i + 1] = code; } }
        else if code == 2 || code == 4 { out[i] = code; }
    }
    out
}

#[derive(Clone)]
struct RobustnessOpts { fee_mult: f64, slip_mult: f64, drift_on: bool, var_on: bool, news_on: bool }

fn opts_from_flags(flags: &[&str]) -> RobustnessOpts {
    let tokens: Vec<String> = flags.iter().map(|f| f.trim().to_lowercase().replace(' ', "_")).collect();
    RobustnessOpts {
        fee_mult: if tokens.iter().any(|t| t == "fee_shock") { 2.0 } else { 1.0 },
        slip_mult: if tokens.iter().any(|t| t == "slippage_shock") { 3.0 } else { 1.0 },
        drift_on: tokens.iter().any(|t| t == "entry_drift"),
        var_on: tokens.iter().any(|t| t == "indicator_variance"),
        news_on: tokens.iter().any(|t| t == "news_candles_injection"),
    }
}

fn label_from_flags(flags: &[&str]) -> String {
    let parts: Vec<&str> = flags.iter().map(|f| match f.trim().to_lowercase().replace(' ', "_").as_str() {
        "fee_shock" => "FEE", "slippage_shock" => "SLI", "entry_drift" => "ENT",
        "indicator_variance" => "IND", "news_candles_injection" => "NEWS", _ => "???",
    }).collect();
    if parts.is_empty() { "NONE".to_string() } else { parts.join("+") }
}

/// Return a perturbed copy of `bars` where every 500..1000 bars a burst of
/// 1..2 candles gets oversized wicks (~2..5× the average true range over
/// the previous 100 bars). Open/close are unchanged; only high/low stretch.
/// Mirrors `inject_news_candles` in `backtester.py`.
fn inject_news_candles(bars: &[Bar], seed: u64) -> Vec<Bar> {
    let mut out = bars.to_vec();
    if out.is_empty() { return out; }
    let mut rng = StdRng::seed_from_u64(seed);
    let n = out.len();
    let mut i: usize = 0;
    loop {
        i += rng.random_range(500..=1000);
        if i >= n { break; }
        let burst = rng.random_range(1..=2);
        for j in 0..burst {
            let idx = i + j;
            if idx >= n { break; }
            let w_start = idx.saturating_sub(100);
            let mut total = 0.0; let mut count = 0usize;
            for k in w_start..idx {
                total += (out[k].high - out[k].low).abs();
                count += 1;
            }
            let avg_range = if count > 0 { total / count as f64 } else {
                let mut t2 = 0.0; let mut c2 = 0usize;
                for b in &out { t2 += (b.high - b.low).abs(); c2 += 1; }
                if c2 > 0 { t2 / c2 as f64 } else { 0.0 }
            };
            if avg_range == 0.0 || !avg_range.is_finite() { continue; }
            let extent = avg_range * (2.0 + rng.random::<f64>() * 3.0);
            let direction = rng.random_range(0..3);     // 0=up, 1=down, 2=both
            let op = out[idx].open; let cp = out[idx].close;
            let hi = out[idx].high; let lo = out[idx].low;
            let top = op.max(cp).max(hi); let bot = op.min(cp).min(lo);
            match direction {
                0 => { out[idx].high = top + extent; }
                1 => { out[idx].low  = bot - extent; }
                _ => { out[idx].high = top + extent; out[idx].low = bot - extent; }
            }
        }
    }
    out
}

// ============================================================================
// 10. CLASSIC SINGLE RUN
// ============================================================================
/// Result struct returned by [`classic_single_run`]. Public so external
/// drivers (e.g. parallel batch runners) can read the optimised IS / OOS
/// metrics without parsing stdout.
pub struct ClassicResult {
    pub met_is_raw: Metrics, pub eq_is_raw: Vec<f64>,
    pub met_is_opt: Option<Metrics>, pub met_oos_opt: Option<Metrics>,
    pub best_lb: Option<usize>, pub best_rrr: Option<usize>,
}

/// Run one IS / OOS / smart-optimised pass on a pre-loaded bar slice and
/// return its metrics. This is the building block of [`run_cfg`] (which
/// adds robustness + WFO + printing on top); external parallel drivers
/// can call this directly to avoid stdout interleaving across workers.
pub fn classic_single_run(all_bars: &[Bar], cfg: &mut Config, strategy: &str, sig_fn: RawSignalsFn) -> ClassicResult {
    let _ledger = LedgerGuard::acquire(&cfg.export_path);
    let export_path_owned = cfg.export_path.clone();
    let export_path = export_path_owned.as_str();
    if let Err(err) = std::fs::remove_file(export_path) {
        if err.kind() != std::io::ErrorKind::NotFound {
            panic!("Cannot reset trade ledger {}: {}", export_path, err);
        }
    }
    let n = all_bars.len();
    let oos_start = test_start(n, cfg);
    if oos_start + cfg.oos_candles > n {
        println!("Note: {n} bars are fewer than BACKTEST_CANDLES + oos_candles; \
                  testing on the {} bars after the first training window.", n - oos_start);
    }
    let is_start = oos_start - BACKTEST_CANDLES;
    let is_bars = &all_bars[is_start..oos_start];
    let oos_bars = &all_bars[oos_start..n];

    // RAW baseline
    let raw_is = sig_fn(is_bars, DEFAULT_LB);
    let sig_is = parse_signals_for(&raw_is, is_bars, cfg);
    let (_, met_is_raw, eq_is_raw, rets_is_raw) = run_backtest(is_bars, &sig_is, cfg);
    prettyprint("IS-raw", &met_is_raw, None);

    let raw_oos = sig_fn(oos_bars, DEFAULT_LB);
    let sig_oos = parse_signals_for(&raw_oos, oos_bars, cfg);
    let (_, met_oos_raw, _, _) = run_backtest(oos_bars, &sig_oos, cfg);
    prettyprint("OOS-raw", &met_oos_raw, None);

    println!("\n Replication BEFORE optimisation ");
    for mm in &METRICS_LIST {
        let is_val = met_is_raw.get(mm);
        let oos_val = met_oos_raw.get(mm);
        let r = if is_val != 0.0 { oos_val / is_val } else { f64::NAN };
        println!("  {:>12}: {:6.3}", mm, r);
    }

    // Optimise
    let (best_lb, met_is_opt) = optimiser(is_bars, cfg, sig_fn);

    // emit the baseline IS objective surface (opt-in, default off).
    if cfg.emit_opt_surface {
        let header = !crate::opt_surface::surface_path(cfg).exists();
        crate::opt_surface::emit_surface_classic(is_bars, "baseline", cfg, sig_fn, header);
    }

    if let Some(lb) = best_lb {
        let best_rrr = if OPTIMIZE_RRR { met_is_opt.rrr } else { None };
        let rrr_note = if let Some(r) = best_rrr { format!("  |  Best RRR = {}", r) } else { String::new() };
        println!("\nBest {} look-back = {}{}\n", OPT_METRIC, lb, rrr_note);
        prettyprint("IS-opt", &met_is_opt, Some(lb));

        let cfg = &cfg.with_rrr(best_rrr);

        let raw_is_opt = sig_fn(is_bars, lb);
        let sig_is_opt = parse_signals_for(&raw_is_opt, is_bars, cfg);
        let (tr_is_opt, met_is_opt2, _, rets_is_opt) = run_backtest(is_bars, &sig_is_opt, cfg);

        let raw_oos_opt = sig_fn(oos_bars, lb);
        let sig_oos_opt = parse_signals_for(&raw_oos_opt, oos_bars, cfg);
        let (tr_oos_opt, mut met_oos_opt, _, _) = run_backtest(oos_bars, &sig_oos_opt, cfg);
        if let Some(r) = best_rrr { met_oos_opt.rrr = Some(r); }
        if cfg.use_oos2 {
            let split = oos1_bars(oos_bars, cfg);
            for (name, half) in ["OOS1", "OOS2"].iter().zip(split_oos(&tr_oos_opt, split)) {
                prettyprint(&format!("{name}-opt"), &metrics_from_trades(half, cfg), Some(lb));
            }
        }

        export_trades(&tr_is_opt, is_bars, strategy, &format!("LB{}", lb), "IS-opt", export_path, true);
        prettyprint("OOS-opt", &met_oos_opt, Some(lb));
        export_trades(&tr_oos_opt, oos_bars, strategy, &format!("LB{}", lb), "OOS-opt", export_path, false);

        println!("\n Replication OOS-opt / IS-opt ");
        for mm in &METRICS_LIST {
            let is_val = met_is_opt2.get(mm);
            let oos_val = met_oos_opt.get(mm);
            let r = if is_val != 0.0 { oos_val / is_val } else { f64::NAN };
            println!("  {:>12}: {:6.3}", mm, r);
        }

        if cfg.use_monte_carlo { print_monte_carlo(&rets_is_opt, cfg); }

        return ClassicResult {
            met_is_raw, eq_is_raw,
            met_is_opt: Some(met_is_opt2), met_oos_opt: Some(met_oos_opt),
            best_lb: Some(lb), best_rrr,
        };
    }

    if cfg.use_monte_carlo { print_monte_carlo(&rets_is_raw, cfg); }
    ClassicResult { met_is_raw, eq_is_raw, met_is_opt: None, met_oos_opt: None, best_lb: None, best_rrr: None }
}

// ============================================================================
// 11. WALK-FORWARD
// ============================================================================
/// Run one window. `cfg` already holds the window's target; `rrr` is its
/// multiple of the stop, for the printed lines.
fn run_wfo_window(is_bars: &[Bar], oos_bars: &[Bar], lb: usize, rrr: Option<usize>, window_tag: &str,
    cfg: &Config, strategy: &str, sig_fn: RawSignalsFn,
    rb_scenarios: &[(String, RobustnessOpts)], export_is: bool,
) -> (Vec<f64>, Vec<f64>) {
    let export_path = cfg.export_path.as_str();

    let raw_is = sig_fn(is_bars, lb);
    let sig_is = parse_signals_for(&raw_is, is_bars, cfg);
    let (tr_is, mut met_is, eq_is, _) = run_backtest(is_bars, &sig_is, cfg);
    met_is.rrr = rrr;

    let raw_oos = sig_fn(oos_bars, lb);
    let sig_oos = parse_signals_for(&raw_oos, oos_bars, cfg);
    let (tr_oos, mut met_oos, _, rets_oos) = run_backtest(oos_bars, &sig_oos, cfg);
    met_oos.rrr = rrr;

    prettyprint(&format!("{} IS", window_tag), &met_is, Some(lb));
    prettyprint(&format!("{} OOS", window_tag), &met_oos, Some(lb));

    let header_needed = !Path::new(export_path).exists();
    let wfo_tag = format!("{}-WFO", strategy);
    if export_is {
        export_trades(&tr_is, is_bars, &wfo_tag, window_tag, "IS", export_path, header_needed);
    }
    let header_needed2 = !Path::new(export_path).exists();
    export_trades(&tr_oos, oos_bars, &wfo_tag, window_tag, "OOS", export_path, if export_is { false } else { header_needed2 });

    // Robustness overlays
    for (label, opts) in rb_scenarios {
        if opts.fee_mult == 1.0 && opts.slip_mult == 1.0 && !opts.drift_on && !opts.var_on && !opts.news_on { continue; }
        let mut cfg_rb = cfg.clone();
        cfg_rb.fee_pct *= opts.fee_mult;
        cfg_rb.slippage_pct *= opts.slip_mult;
        let lb_rb = if opts.var_on {
            let offset: i32 = { let mut r = StdRng::seed_from_u64(IND_VARIANCE_SEED); if r.random::<bool>() { 1 } else { -1 } };
            (lb as i32 + offset).max(1) as usize
        } else { lb };

        let is_owned: Vec<Bar>;
        let oos_owned: Vec<Bar>;
        let is_work: &[Bar] = if opts.news_on {
            is_owned = inject_news_candles(is_bars, NEWS_INJECTION_SEED);
            &is_owned
        } else { is_bars };
        let oos_work: &[Bar] = if opts.news_on {
            oos_owned = inject_news_candles(oos_bars, NEWS_INJECTION_SEED.wrapping_add(1));
            &oos_owned
        } else { oos_bars };

        let raw_is_rb = sig_fn(is_work, lb_rb);
        let mut sig_is_rb = parse_signals_for(&raw_is_rb, is_work, &cfg_rb);
        if opts.drift_on { sig_is_rb = drift_entries(&sig_is_rb); }
        let (_, mut met_is_rb, _, _) = run_backtest(is_work, &sig_is_rb, &cfg_rb);

        let raw_oos_rb = sig_fn(oos_work, lb_rb);
        let mut sig_oos_rb = parse_signals_for(&raw_oos_rb, oos_work, &cfg_rb);
        if opts.drift_on { sig_oos_rb = drift_entries(&sig_oos_rb); }
        let (_, mut met_oos_rb, _, _) = run_backtest(oos_work, &sig_oos_rb, &cfg_rb);
        met_is_rb.rrr = rrr;
        met_oos_rb.rrr = rrr;

        prettyprint(&format!("{} IS+{}", window_tag, label), &met_is_rb, Some(lb_rb));
        prettyprint(&format!("{} OOS+{}", window_tag, label), &met_oos_rb, Some(lb_rb));
    }

    (rets_oos, eq_is)
}

fn validate_wfo_window(n: usize, cfg: &Config) {
    if cfg.wfo_window_mode == WfoWindowMode::Expanding
        && (BACKTEST_CANDLES == 0
            || cfg.oos_candles == 0
            || n < cfg.oos_candles.saturating_add(BACKTEST_CANDLES))
    {
        panic!(
            "expanding WFO requires data length >= oos_candles + BACKTEST_CANDLES with both windows positive; reduce oos_candles or the initial BACKTEST_CANDLES"
        );
    }
}

fn wfo_is_raw_start(cur_start: i64, first_is_start: i64, cfg: &Config) -> i64 {
    match cfg.wfo_window_mode {
        WfoWindowMode::Rolling => cur_start - BACKTEST_CANDLES as i64,
        WfoWindowMode::Expanding => first_is_start,
    }
}

/// End of a window that lasts WFO_TRIGGER_VAL trades: the bar after the last
/// of them closes, or the end of the data if fewer remain.
fn trade_window_end(cur_start: usize, trades: &[Trade], n: usize) -> usize {
    trades.get(WFO_TRIGGER_VAL - 1).map_or(n, |t| (cur_start + t.exit_idx as usize + 1).min(n))
}

/// Exclusive end of the test window that starts at `cur_start`.
fn wfo_window_end(all_bars: &[Bar], cur_start: usize, lb: usize, cfg: &Config, sig_fn: RawSignalsFn) -> usize {
    let n = all_bars.len();
    if WFO_TRIGGER_MODE == "candles" { return (cur_start + WFO_TRIGGER_VAL).min(n); }
    let rest = &all_bars[cur_start..];
    let (trades, _, _, _) = run_backtest(rest, &parse_signals_for(&sig_fn(rest, lb), rest, cfg), cfg);
    trade_window_end(cur_start, &trades, n)
}

/// The stress tests of a walk-forward window, with their labels.
fn window_scenarios() -> Vec<(String, RobustnessOpts)> {
    robustness_scenarios().iter().take(MAX_ROBUSTNESS_SCENARIOS)
        .map(|(_, flags)| (label_from_flags(flags), opts_from_flags(flags)))
        .filter(|(_, o)| o.fee_mult != 1.0 || o.slip_mult != 1.0 || o.drift_on || o.var_on || o.news_on)
        .collect()
}

fn walk_forward(all_bars: &[Bar], eq_is_baseline: &[f64], cfg: &mut Config, strategy: &str, sig_fn: RawSignalsFn) {
    let rb_scenarios_parsed = window_scenarios();

    let n = all_bars.len();
    let ni = n as i64;
    let start_total = test_start(n, cfg) as i64;
    validate_wfo_window(n, cfg);
    let first_is_start = start_total - BACKTEST_CANDLES as i64;
    let mut cur_start: i64 = start_total;
    let mut window_no = 1usize;
    let mut all_oos_rets: Vec<f64> = Vec::new();
    let mut eq_is_first: Option<Vec<f64>> = None;

    while cur_start < ni {
        let is_s = wfo_is_raw_start(cur_start, first_is_start, cfg) as usize;
        let is_e = cur_start as usize;
        let is_bars_roll = &all_bars[is_s..is_e];
        let (Some(lb), met) = optimiser(is_bars_roll, cfg, sig_fn) else { break };
        // The target found in training applies to every run of the window.
        let cfg_w = cfg.with_rrr(met.rrr);
        let (oos_s, oos_e) = (is_e, wfo_window_end(all_bars, is_e, lb, &cfg_w, sig_fn));
        // emit the per-window IS objective surface (opt-in, default off).
        if cfg.emit_opt_surface {
            let header = !crate::opt_surface::surface_path(cfg).exists();
            crate::opt_surface::emit_surface_classic(
                is_bars_roll, &format!("{:02}", window_no), cfg, sig_fn, header);
        }
        let oos_slice = &all_bars[oos_s..oos_e];

        let (rets_oos, eq_is_window) = run_wfo_window(
            is_bars_roll, oos_slice, lb, met.rrr, &format!("W{:02}", window_no),
            &cfg_w, strategy, sig_fn, &rb_scenarios_parsed, window_no == 1);

        if eq_is_first.is_none() { eq_is_first = Some(eq_is_window); }
        all_oos_rets.extend_from_slice(&rets_oos);
        cur_start = oos_e as i64;
        window_no += 1;
    }

    let eq_seed = eq_is_first.as_deref().unwrap_or(eq_is_baseline);
    let seed_last = *eq_seed.last().unwrap_or(&1.0);
    print!("{}", wfo_summary("WFO Summary", &all_oos_rets, seed_last, cfg.use_forex));
}

/// The closing lines of a walk-forward run: money, or R in forex mode.
fn wfo_summary(title: &str, rets: &[f64], start: f64, forex: bool) -> String {
    let total: f64 = rets.iter().sum();
    let show = |v: f64| if forex { format!("{v:.2}R") } else { format!("${:.2}", v * ACCOUNT_SIZE) };
    format!("\n {title} \n  Total OOS return segments: {}\n  Total OOS ROI: {}\n  Final equity: {}\n",
            rets.len(), show(total), show(start + total))
}

// ============================================================================
// (benchmark v2): read-only WFO-harvest surface + default signal fn.
// `walk_forward_collect` mirrors `walk_forward` (above) but RETURNS the OOS
// harvest instead of printing the summary, with an EMPTY scenario set (no
// robustness overlays). The harvested baseline rets_oos is overlay-independent,
// so this is harvest-equivalent. No existing caller of `walk_forward` changes.
// ============================================================================

/// Out-of-sample harvest of one walk-forward run (benchmark path).
/// `all_oos_rets` = concatenated OOS per-trade stream; `eq_wfo_oos_fraction` =
/// OOS-only equity fraction (1.0 crypto / 0.0 forex, NOT seed-prefixed, so MDD
/// agrees with the Python runner); `agg` = aggregated Metrics; `per_window_oos`
/// = per-window OOS Metrics (dispersion / window count).
pub struct WfoOut {
    pub all_oos_rets: Vec<f64>,
    pub eq_wfo_oos_fraction: Vec<f64>,
    pub agg: Metrics,
    pub per_window_oos: Vec<Metrics>,
    /// Half-open `(start, end)` bar indices for each IS window.
    pub per_window_is_ranges: Vec<(usize, usize)>,
    /// Half-open `(start, end)` bar indices for each OOS window.
    pub per_window_oos_ranges: Vec<(usize, usize)>,
    /// Lookback selected independently on each IS window.
    pub per_window_lbs: Vec<usize>,
    /// Target multiple selected independently on each IS window.
    pub per_window_rrrs: Vec<Option<usize>>,
}

/// Like `walk_forward` but RETURNS the OOS harvest (no summary print) and runs
/// the WFO loop with an EMPTY scenario set. Read-only; no engine behaviour change.
pub fn walk_forward_collect(
    all_bars: &[Bar], eq_is_baseline: &[f64], cfg: &mut Config,
    strategy: &str, sig_fn: RawSignalsFn,
) -> WfoOut {
    let _ledger = LedgerGuard::acquire(&cfg.export_path);
    let _ = eq_is_baseline; // OOS-only fraction starts at base0; seed not needed
    let rb_scenarios_parsed: Vec<(String, RobustnessOpts)> = Vec::new(); // EMPTY

    let n = all_bars.len();
    let ni = n as i64;
    let start_total = test_start(n, cfg) as i64;
    validate_wfo_window(n, cfg);
    let first_is_start = start_total - BACKTEST_CANDLES as i64;
    let mut cur_start: i64 = start_total;
    let mut window_no = 1usize;
    let mut all_oos_rets: Vec<f64> = Vec::new();
    let mut per_window_oos: Vec<Metrics> = Vec::new();
    let mut per_window_is_ranges: Vec<(usize, usize)> = Vec::new();
    let mut per_window_oos_ranges: Vec<(usize, usize)> = Vec::new();
    let mut per_window_lbs: Vec<usize> = Vec::new();
    let mut per_window_rrrs: Vec<Option<usize>> = Vec::new();
    let base0 = if cfg.use_forex { 0.0 } else { 1.0 };

    while cur_start < ni {
        let is_s = wfo_is_raw_start(cur_start, first_is_start, cfg) as usize;
        let is_e = cur_start as usize;
        let is_bars_roll = &all_bars[is_s..is_e];
        let (Some(lb), met) = optimiser(is_bars_roll, cfg, sig_fn) else { break };
        // The target found in training applies to every run of the window.
        let cfg_w = cfg.with_rrr(met.rrr);
        let (oos_s, oos_e) = (is_e, wfo_window_end(all_bars, is_e, lb, &cfg_w, sig_fn));
        per_window_lbs.push(lb);
        per_window_rrrs.push(met.rrr);
        let oos_slice = &all_bars[oos_s..oos_e];
        per_window_is_ranges.push((is_s, is_e));
        per_window_oos_ranges.push((oos_s, oos_e));

        let (rets_oos, _eq_is_window) = run_wfo_window(
            is_bars_roll, oos_slice, lb, met.rrr, &format!("W{:02}", window_no),
            &cfg_w, strategy, sig_fn, &rb_scenarios_parsed, window_no == 1);

        let mut eq_w = vec![base0];
        let mut acc_w = base0;
        for r in &rets_oos { acc_w += r; eq_w.push(acc_w); }
        per_window_oos.push(compute_metrics_for(&rets_oos, &eq_w, cfg.use_forex));

        all_oos_rets.extend_from_slice(&rets_oos);
        cur_start = oos_e as i64;
        window_no += 1;
    }

    let mut eq = vec![base0];
    let mut acc = base0;
    for r in &all_oos_rets { acc += r; eq.push(acc); }
    let agg = compute_metrics_for(&all_oos_rets, &eq, cfg.use_forex);

    WfoOut {
        all_oos_rets,
        eq_wfo_oos_fraction: eq,
        agg,
        per_window_oos,
        per_window_is_ranges,
        per_window_oos_ranges,
        per_window_lbs,
        per_window_rrrs,
    }
}

/// The engine's built-in default raw-signal function (EMA(FAST_EMA_SPAN) x
/// EMA(lb)), the signal the parity harness validates (mirror of
/// src/main.rs::ema_crossover). Exposed read-only so the benchmark runner
/// exercises the real default path on `engine_ema`, not a hand copy.
pub fn default_ema_signal(bars: &[Bar], lb: usize) -> Vec<i8> {
    let close: Vec<f64> = bars.iter().map(|b| b.close).collect();
    let ema_fast = compute_ema(&close, FAST_EMA_SPAN);
    let ema_slow = compute_ema(&close, lb);
    let n = bars.len();
    let mut raw = vec![0i8; n];
    for i in 1..n {
        if ema_fast[i - 1] > ema_slow[i - 1] {
            raw[i] = 1;
        } else if ema_fast[i - 1] < ema_slow[i - 1] {
            raw[i] = -1;
        }
    }
    raw
}

// ============================================================================
// ROBUSTNESS TESTS
// ============================================================================
/// Bars of OOS1: half of the test period, or all of it without `use_oos2`.
fn oos1_bars(oos: &[Bar], cfg: &Config) -> usize {
    if cfg.use_oos2 { oos.len() / 2 } else { oos.len() }
}

/// Trades that closed in OOS1 and in OOS2 (trades are in exit order).
fn split_oos(trades: &[Trade], split: usize) -> [&[Trade]; 2] {
    let (a, b) = trades.split_at(trades.partition_point(|t| (t.exit_idx as usize) < split));
    [a, b]
}

/// Metrics of a subset of trades on its own equity curve.
fn metrics_from_trades(trades: &[Trade], cfg: &Config) -> Metrics {
    let (start, size) = if cfg.use_forex { (0.0, 1.0) } else { (1.0, cfg.account_size) };
    let rets: Vec<f64> = trades.iter().map(|t| t.pnl / size).collect();
    let mut eq = vec![start];
    for r in &rets { eq.push(eq.last().unwrap() + r); }
    compute_metrics_for(&rets, &eq, cfg.use_forex)
}

/// Stress tests on the training period and on OOS1.
fn run_robustness_tests(all_bars: &[Bar], best_lb: Option<usize>, best_rrr: Option<usize>, cfg: &Config, sig_fn: RawSignalsFn) {
    let scenarios = robustness_scenarios();
    for (name, flags) in scenarios.iter().take(MAX_ROBUSTNESS_SCENARIOS) {
        let opts = opts_from_flags(flags);
        if opts.fee_mult == 1.0 && opts.slip_mult == 1.0 && !opts.drift_on && !opts.var_on && !opts.news_on { continue; }
        let label = label_from_flags(flags);
        println!("\n Robustness Test: {} ({}) ", label, name);
        let mut cfg_rb = cfg.with_rrr(best_rrr);
        cfg_rb.fee_pct *= opts.fee_mult;
        cfg_rb.slippage_pct *= opts.slip_mult;
        let lb = best_lb.unwrap_or(DEFAULT_LB);
        let lb_use = if opts.var_on {
            let offset: i32 = { let mut r = StdRng::seed_from_u64(IND_VARIANCE_SEED); if r.random::<bool>() { 1 } else { -1 } };
            (lb as i32 + offset).max(1) as usize
        } else { lb };

        let n = all_bars.len();
        let oos_start = test_start(n, cfg);
        let is_start = oos_start - BACKTEST_CANDLES;
        let is_bars_view = &all_bars[is_start..oos_start];
        let oos_bars_view = &all_bars[oos_start..n];
        let oos_bars_view = &oos_bars_view[..oos1_bars(oos_bars_view, cfg)];

        let is_owned: Vec<Bar>;
        let oos_owned: Vec<Bar>;
        let is_bars: &[Bar] = if opts.news_on {
            is_owned = inject_news_candles(is_bars_view, NEWS_INJECTION_SEED);
            &is_owned
        } else { is_bars_view };
        let oos_bars: &[Bar] = if opts.news_on {
            oos_owned = inject_news_candles(oos_bars_view, NEWS_INJECTION_SEED.wrapping_add(1));
            &oos_owned
        } else { oos_bars_view };

        let raw_is = sig_fn(is_bars, lb_use);
        let mut sig_is = parse_signals_for(&raw_is, is_bars, &cfg_rb);
        if opts.drift_on { sig_is = drift_entries(&sig_is); }
        let (_, met_is, _, _) = run_backtest(is_bars, &sig_is, &cfg_rb);

        let raw_oos = sig_fn(oos_bars, lb_use);
        let mut sig_oos = parse_signals_for(&raw_oos, oos_bars, &cfg_rb);
        if opts.drift_on { sig_oos = drift_entries(&sig_oos); }
        let (_, met_oos, _, _) = run_backtest(oos_bars, &sig_oos, &cfg_rb);

        // No lookback note: the reference prints these robustness stages
        // without one (`prettyprint(f"{label} IS", ...)` in __init__.py), and a
        // label that differs cannot be compared tag-to-tag.
        prettyprint(&format!("{} IS", label), &met_is, None);
        prettyprint(&format!("{} OOS1", label), &met_oos, None);
    }
}

// ============================================================================
// MAIN
// ============================================================================
/// Run the full backtester pipeline (IS/OOS baseline + optimiser + robustness
/// + walk-forward) with a user-supplied raw-signals function.
///
/// See `src/main.rs` for the reference EMA-crossover strategy and
/// `examples/atr_cross.rs` for an ATR-cross variant.
pub fn run(bars: &[Bar], strategy: &str, sig_fn: RawSignalsFn) {
    let total_start = Instant::now();
    let bars = age_dataset(bars.to_vec(), AGE_DATASET);
    let mut cfg = Config::new();
    let _ledger = LedgerGuard::acquire(&cfg.export_path);
    DISPLAY_FOREX.store(cfg.use_forex, Ordering::Relaxed);
    let base = classic_single_run(&bars, &mut cfg, strategy, sig_fn);

    println!(" Baseline Optimized Metrics ");
    if let Some(ref met) = base.met_is_opt {
        prettyprint("Baseline IS", met, None);
        if let Some(ref met_oos) = base.met_oos_opt {
            prettyprint("Baseline OOS", met_oos, None);
        }
    }

    run_robustness_tests(&bars, base.best_lb, base.best_rrr, &cfg, sig_fn);

    if USE_WFO {
        println!("\n Running Walk-Forward Windows ");
        walk_forward(&bars, &base.eq_is_raw, &mut cfg, strategy, sig_fn);
    }

    println!("\nTotal runtime: {:.2}s", total_start.elapsed().as_secs_f64());
}

/// Same as [`run`] but accepts a pre-built [`Config`]. Use this to enable
/// forex / session / oos2 modes from a single binary without forking
/// `main.rs`. Mirrors `run_with_regime_cfg` but skips regime segmentation.
pub fn run_cfg(bars: &[Bar], strategy: &str, sig_fn: RawSignalsFn, mut cfg: Config) {
    validate_wfo_window(bars.len(), &cfg);
    let _ledger = LedgerGuard::acquire(&cfg.export_path);
    let total_start = Instant::now();
    let bars = age_dataset(bars.to_vec(), AGE_DATASET);
    DISPLAY_FOREX.store(cfg.use_forex, Ordering::Relaxed);
    let base = classic_single_run(&bars, &mut cfg, strategy, sig_fn);

    println!(" Baseline Optimized Metrics ");
    if let Some(ref met) = base.met_is_opt {
        prettyprint("Baseline IS", met, None);
        if let Some(ref met_oos) = base.met_oos_opt {
            prettyprint("Baseline OOS", met_oos, None);
        }
    }

    run_robustness_tests(&bars, base.best_lb, base.best_rrr, &cfg, sig_fn);

    if USE_WFO {
        println!("\n Running Walk-Forward Windows ");
        walk_forward(&bars, &base.eq_is_raw, &mut cfg, strategy, sig_fn);
    }

    println!("\nTotal runtime: {:.2}s", total_start.elapsed().as_secs_f64());
}

/// Convenience: resolve the CSV path from the first CLI arg (or a default),
/// load it, and call [`run`]. Panics with a helpful message if the CSV is missing.
pub fn run_with_csv(default_csv: &str, strategy: &str, sig_fn: RawSignalsFn) {
    let csv_path = std::env::args().nth(1).unwrap_or_else(|| default_csv.to_string());
    if !Path::new(&csv_path).exists() {
        panic!("CSV file not found: {}\n\nPut an OHLC CSV at that path, or pass one as the first CLI arg.\nExpected columns: time (unix seconds),open,high,low,close.", csv_path);
    }
    println!("Loading data from: {}", csv_path);
    let load_start = Instant::now();
    let bars = load_ohlc(&csv_path);
    println!("Loaded {} bars in {:.2}s", bars.len(), load_start.elapsed().as_secs_f64());
    run(&bars, strategy, sig_fn);
}

// ============================================================================
// 12. REGIME SEGMENTATION ENGINE (v0.2.1)
// Mirrors backtester.py's get_regimes / optimize_regimes_sequential /
// create_regime_signals / walk_forward (regime path). User-pluggable via
// RegimeConfig: pass any (labels, detector) pair with 2..=5 labels.
// ============================================================================

/// Default 3-regime EMA-200 / 8-bar consistency detector. Matches Python's
/// `get_regimes`: bar `i` is Uptrend (0) if close[i-1..i-8] all > EMA200[i-1..i-8],
/// Downtrend (1) if all <, else Ranging (2).
pub fn default_regime_detector(bars: &[Bar]) -> Vec<u8> {
    let n = bars.len();
    let mut out = vec![2u8; n];                // default = Ranging
    if n < 9 { return out; }
    let close: Vec<f64> = bars.iter().map(|b| b.close).collect();
    let ema200 = compute_ema(&close, 200);
    const LEN: usize = 8;
    for i in LEN..n {
        let mut all_up = true; let mut all_dn = true;
        for k in 0..LEN {
            let idx = i - k - 1;               // shift(1): yesterday and back
            // Explicit NaN handling: if either side is NaN (e.g. EMA200 not
            // warmed up), the bar can be neither strictly > nor strictly <
            // EMA200, so it falls through to the default Ranging label. This
            // mirrors Python's NaN comparison semantics (NaN > x and NaN < x
            // are both False) and is now intentional rather than implicit.
            let c = close[idx];
            let e = ema200[idx];
            if c.is_nan() || e.is_nan() {
                all_up = false;
                all_dn = false;
            } else {
                if !(c > e) { all_up = false; }
                if !(c < e) { all_dn = false; }
            }
            if !all_up && !all_dn { break; }
        }
        if all_up      { out[i] = 0; }
        else if all_dn { out[i] = 1; }
    }
    out
}

/// User-supplied regime detector + label set. Length must be in [2, 5].
#[derive(Clone)]
pub struct RegimeConfig {
    pub labels: Vec<String>,
    pub detector: RegimeDetectorFn,
}
impl Default for RegimeConfig {
    fn default() -> Self {
        Self {
            labels:  REGIME_LABELS.iter().map(|s| s.to_string()).collect(),
            detector: default_regime_detector,
        }
    }
}
impl RegimeConfig {
    pub fn new(labels: Vec<String>, detector: RegimeDetectorFn) -> Self {
        assert!(labels.len() >= 2 && labels.len() <= 5,
            "RegimeConfig.labels must have length 2..=5, got {}", labels.len());
        Self { labels, detector }
    }
}

/// Raw signals where each bar takes the strategy's signal at the lookback
/// chosen for that bar's regime. A regime without a lookback holds 0.
/// Mirrors Python's `create_regime_signals`.
fn create_regime_signals(
    bars: &[Bar], best_lbs: &[Option<usize>], regimes: &[u8], sig_fn: RawSignalsFn,
) -> Vec<i8> {
    pick_by_regime(&raw_by_lookback(bars, best_lbs.iter().flatten().copied(), sig_fn), best_lbs, regimes)
}

fn raw_by_lookback(bars: &[Bar], lbs: impl Iterator<Item = usize>, sig_fn: RawSignalsFn) -> HashMap<usize, Vec<i8>> {
    let mut out = HashMap::new();
    for lb in lbs { out.entry(lb).or_insert_with(|| sig_fn(bars, lb)); }
    out
}

fn pick_by_regime(raw_by_lb: &HashMap<usize, Vec<i8>>, best_lbs: &[Option<usize>], regimes: &[u8]) -> Vec<i8> {
    let raw: Vec<Option<&Vec<i8>>> = best_lbs.iter().map(|lb| lb.map(|lb| &raw_by_lb[&lb])).collect();
    regimes.iter().enumerate()
        .map(|(i, &r)| raw.get(r as usize).copied().flatten().map_or(0, |s| s[i]))
        .collect()
}

/// Backtest with the target multiple chosen for the regime of each entry bar.
/// A regime without a multiple keeps `tp_percentage`.
fn run_regime_backtest(
    bars: &[Bar], sig: &[i8], regimes: &[u8], best_rrrs: &[Option<usize>], cfg: &Config,
) -> (Vec<Trade>, Metrics, Vec<f64>, Vec<f64>) {
    if best_rrrs.iter().all(Option::is_none) { return run_backtest(bars, sig, cfg); }
    let targets: Vec<f64> = regimes.iter()
        .map(|&r| best_rrrs.get(r as usize).copied().flatten()
            .map_or(cfg.tp_percentage, |rrr| rrr as f64 * cfg.stop()))
        .collect();
    let mut cfg = cfg.clone();
    cfg.use_tp = true;
    backtest_core(bars, sig, &cfg, Some(&targets))
}

/// Targets tried for each regime, as multiples of the stop.
const REGIME_RRR_MULTIPLES: std::ops::RangeInclusive<usize> = 1..=5;

/// Lookbacks of the regime search. The default strategy crosses
/// EMA(FAST_EMA_SPAN), so that span has no signal; Python skips it too.
fn regime_lookbacks() -> Vec<usize> {
    lookback_range().into_iter().filter(|&lb| lb != FAST_EMA_SPAN).collect()
}

/// Backtest regime `r` at the lookback already in `lbs[r]`, once per target
/// multiple, with the other regimes at their current choices. Returns the
/// multiple with the highest net result; the smallest wins a tie.
fn search_regime_target(
    bars: &[Bar], regimes: &[u8], raw_by_lb: &HashMap<usize, Vec<i8>>,
    lbs: &[Option<usize>], rrrs: &[Option<usize>], r: usize, cfg: &Config,
) -> Metrics {
    let sig = parse_signals_for(&pick_by_regime(raw_by_lb, lbs, regimes), bars, cfg);
    if !OPTIMIZE_RRR { return run_regime_backtest(bars, &sig, regimes, rrrs, cfg).1; }
    let mut rrrs = rrrs.to_vec();
    let mut best: Option<Metrics> = None;
    for rrr in REGIME_RRR_MULTIPLES {
        rrrs[r] = Some(rrr);
        let mut met = run_regime_backtest(bars, &sig, regimes, &rrrs, cfg).1;
        met.rrr = Some(rrr);
        if best.as_ref().is_none_or(|b| met.roi > b.roi) { best = Some(met); }
    }
    best.unwrap()
}

/// Per-regime search. For each regime in turn, sweeps coarse lookbacks while
/// the other regimes hold their current choice (DEFAULT_LB at first), then
/// tries the winner's two neighbours. Every lookback is scored at its best
/// target. Mirrors Python's `optimize_regimes_sequential`.
/// Returns `(best_lbs, best_rrrs)` indexed by regime.
fn optimize_regimes_sequential_rs(
    bars: &[Bar], regimes: &[u8], n_regimes: usize, cfg: &Config, sig_fn: RawSignalsFn,
) -> (Vec<Option<usize>>, Vec<Option<usize>>) {
    let mut best_lbs: Vec<Option<usize>> = vec![Some(DEFAULT_LB); n_regimes];
    let mut best_rrrs: Vec<Option<usize>> = vec![None; n_regimes];
    let all_lbs = regime_lookbacks();
    if all_lbs.is_empty() { return (vec![None; n_regimes], vec![None; n_regimes]); }
    let coarse_lbs: Vec<usize> = all_lbs.iter().step_by(2).copied().collect();
    let raw_by_lb = raw_by_lookback(bars, all_lbs.iter().copied().chain([DEFAULT_LB]), sig_fn);

    // Returns (score, rrr_used, met).
    let evaluate = |best_lbs: &[Option<usize>], best_rrrs: &[Option<usize>], r: usize, lb: usize|
        -> Option<(f64, Option<usize>, Metrics)>
    {
        let mut cand = best_lbs.to_vec(); cand[r] = Some(lb);
        let met = search_regime_target(bars, regimes, &raw_by_lb, &cand, best_rrrs, r, cfg);

        if met.trades < MIN_TRADES { return None; }
        if let Some(dd_c) = cfg.dd_constraint() {
            if met.max_drawdown > dd_c { return None; }
        }
        let val = if OPT_METRIC == "MaxDrawdown" { -met.get(OPT_METRIC) } else { met.get(OPT_METRIC) };
        Some((val, met.rrr, met))
    };

    for r in 0..n_regimes {
        if !regimes.iter().any(|&v| v as usize == r) { continue; }

        let mut coarse: Vec<(f64, usize, Option<usize>)> = Vec::new();
        for &lb in &coarse_lbs {
            if let Some((v, rr, _)) = evaluate(&best_lbs, &best_rrrs, r, lb) {
                coarse.push((v, lb, rr));
            }
        }
        if coarse.is_empty() { best_lbs[r] = None; best_rrrs[r] = None; continue; }
        coarse.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let (best_val, best_lb, best_rrr) = coarse[0];

        let mut cands: Vec<(f64, usize, Option<usize>)> = vec![(best_val, best_lb, best_rrr)];
        if let Some(idx) = all_lbs.iter().position(|&l| l == best_lb) {
            for delta in [-1i64, 1i64] {
                let n_idx = idx as i64 + delta;
                if n_idx >= 0 && (n_idx as usize) < all_lbs.len() {
                    let lb = all_lbs[n_idx as usize];
                    if let Some((v, rr, _)) = evaluate(&best_lbs, &best_rrrs, r, lb) {
                        cands.push((v, lb, rr));
                    }
                }
            }
        }
        cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        best_lbs[r]  = Some(cands[0].1);
        best_rrrs[r] = cands[0].2;
    }
    (best_lbs, best_rrrs)
}

fn fmt_lb_tag(best_lbs: &[Option<usize>], labels: &[String]) -> String {
    best_lbs.iter().enumerate()
        .filter_map(|(i, lb)| lb.map(|l| format!("{}:{}", labels[i], l)))
        .collect::<Vec<_>>()
        .join(",")
}

fn prettyprint_str(tag: &str, m: &Metrics, lb_tag: &str) {
    let lb_note = if lb_tag.is_empty() { String::new() } else { format!("(LB {}) ", lb_tag) };
    let rrr_note = if let Some(r) = m.rrr { format!("  RRR:{}", r) } else { String::new() };
    if DISPLAY_FOREX.load(Ordering::Relaxed) {
        println!("{:>8} {}| Trades:{:4}  ROI:{:7.2}R  PF:{:6.2}  Shp:{:6.2}  Win:{:6.2}%  Exp:{:7.2}R  MaxDD:{:7.2}R{}",
            tag, lb_note, m.trades, m.roi, m.pf, m.sharpe,
            m.win_rate * 100.0, m.exp, m.max_drawdown, rrr_note);
    } else {
        println!("{:>8} {}| Trades:{:4}  ROI:${}  PF:{:6.2}  Shp:{:6.2}  Win:{:6.2}%  Exp:${}  MaxDD:${}{}",
            tag, lb_note, m.trades, fmt_money(m.roi * ACCOUNT_SIZE), m.pf, m.sharpe,
            m.win_rate * 100.0, fmt_money(m.exp * ACCOUNT_SIZE), fmt_money(m.max_drawdown * ACCOUNT_SIZE), rrr_note);
    }
}

/// Walk-forward path with regime segmentation. Mirrors the v0.2.0 Python
/// fix exactly: the WFO walk is driven by `WFO_TRIGGER_VAL` (candles) /
/// trade count, NOT by regime change indices. Inside each window the active
/// LB rotates per bar based on the regime label; window boundaries are
/// independent of regime flips.
fn walk_forward_regime(
    all_bars: &[Bar], cfg: &mut Config,
    regime_cfg: &RegimeConfig, eq_is_baseline: &[f64], sig_fn: RawSignalsFn,
) {
    let rb_scenarios_parsed = window_scenarios();

    let regimes_full = (regime_cfg.detector)(all_bars);
    assert_eq!(regimes_full.len(), all_bars.len(),
        "regime detector returned {} labels for {} bars", regimes_full.len(), all_bars.len());
    let n_regimes = regime_cfg.labels.len();

    let n = all_bars.len();
    let ni = n as i64;
    let start_total = test_start(n, cfg) as i64;
    validate_wfo_window(n, cfg);
    let first_is_start = start_total - BACKTEST_CANDLES as i64;
    let mut cur_start: i64 = start_total;
    let mut window_no = 1usize;
    let mut all_oos_rets: Vec<f64> = Vec::new();
    let mut eq_is_first: Option<Vec<f64>> = None;

    while cur_start < ni {
        let is_raw_start = wfo_is_raw_start(cur_start, first_is_start, cfg);
        let (is_s, is_e) = (is_raw_start as usize, cur_start as usize);
        let is_bars = &all_bars[is_s..is_e];
        let regimes_is = &regimes_full[is_s..is_e];

        // Mirrors Python: optimize_regimes_sequential() re-detects regimes
        // *locally* on the IS slice (because EMA_200 with adjust=False on a
        // slice differs from EMA_200 on the full series). The actual IS/OOS
        // run still uses the globally-detected regimes sliced.
        let regimes_is_local = (regime_cfg.detector)(is_bars);
        let (best_lbs, best_rrrs) = optimize_regimes_sequential_rs(
            is_bars, &regimes_is_local, n_regimes, cfg, sig_fn);
        if best_lbs.iter().all(|x| x.is_none()) { break; }

        let oos_s = is_e;
        let oos_e = if WFO_TRIGGER_MODE == "candles" { (oos_s + WFO_TRIGGER_VAL).min(n) } else {
            let (rest, regimes) = (&all_bars[oos_s..], &regimes_full[oos_s..]);
            let raw = create_regime_signals(rest, &best_lbs, regimes, sig_fn);
            let sig = parse_signals_for(&raw, rest, cfg);
            trade_window_end(oos_s, &run_regime_backtest(rest, &sig, regimes, &best_rrrs, cfg).0, n)
        };
        let oos_bars = &all_bars[oos_s..oos_e];
        let regimes_oos = &regimes_full[oos_s..oos_e];
        let lb_tag = fmt_lb_tag(&best_lbs, &regime_cfg.labels);

        // emit the regime IS surface over the labels of the search, holding
        // the other regimes at their final choices.
        if cfg.emit_opt_surface {
            let header = !crate::opt_surface::surface_path(cfg).exists();
            crate::opt_surface::emit_surface_regime(
                is_bars, &regimes_is_local, &best_lbs, &best_rrrs, &regime_cfg.labels,
                &format!("{:02}", window_no), cfg, sig_fn, header);
        }

        // IS run (for equity seed and reporting)
        let raw_is = create_regime_signals(is_bars, &best_lbs, regimes_is, sig_fn);
        let sig_is = parse_signals_for(&raw_is, is_bars, cfg);
        let (tr_is, met_is, eq_is, _) = run_regime_backtest(is_bars, &sig_is, regimes_is, &best_rrrs, cfg);

        // OOS run
        let raw_oos = create_regime_signals(oos_bars, &best_lbs, regimes_oos, sig_fn);
        let sig_oos = parse_signals_for(&raw_oos, oos_bars, cfg);
        let (tr_oos, met_oos, _, rets_oos) = run_regime_backtest(oos_bars, &sig_oos, regimes_oos, &best_rrrs, cfg);

        let header_needed = !Path::new(&cfg.export_path).exists();
        let window_tag = format!("W{:02}", window_no);
        if window_no == 1 {
            export_trades(&tr_is, is_bars, "Regime-WFO", &window_tag, "IS", &cfg.export_path, header_needed);
        }
        let header_needed = !Path::new(&cfg.export_path).exists();
        export_trades(&tr_oos, oos_bars, "Regime-WFO", &window_tag, "OOS", &cfg.export_path, header_needed);

        prettyprint_str(&format!("W{:02} IS",  window_no), &met_is,  &lb_tag);
        prettyprint_str(&format!("W{:02} OOS", window_no), &met_oos, &lb_tag);

        // Robustness overlays (regime-aware: rotate LBs with ±1 jitter on var_on)
        for (label, opts) in &rb_scenarios_parsed {
            let mut cfg_rb = cfg.clone();
            cfg_rb.fee_pct *= opts.fee_mult;
            cfg_rb.slippage_pct *= opts.slip_mult;
            let lbs_rb: Vec<Option<usize>> = if opts.var_on {
                best_lbs.iter().map(|lb| lb.map(|v| {
                    let off: i32 = { let mut r = StdRng::seed_from_u64(IND_VARIANCE_SEED); if r.random::<bool>() { 1 } else { -1 } };
                    (v as i32 + off).max(1) as usize
                })).collect()
            } else { best_lbs.clone() };
            let lb_tag_rb = fmt_lb_tag(&lbs_rb, &regime_cfg.labels);

            // News injection (replaces bar series with a perturbed copy)
            let is_owned: Vec<Bar>;
            let oos_owned: Vec<Bar>;
            let is_w: &[Bar] = if opts.news_on {
                is_owned = inject_news_candles(is_bars, NEWS_INJECTION_SEED); &is_owned
            } else { is_bars };
            let oos_w: &[Bar] = if opts.news_on {
                oos_owned = inject_news_candles(oos_bars, NEWS_INJECTION_SEED.wrapping_add(1)); &oos_owned
            } else { oos_bars };

            let raw_is_rb = create_regime_signals(is_w, &lbs_rb, regimes_is, sig_fn);
            let mut sig_is_rb = parse_signals_for(&raw_is_rb, is_w, &cfg_rb);
            if opts.drift_on { sig_is_rb = drift_entries(&sig_is_rb); }
            let (_, met_is_rb, _, _) = run_regime_backtest(is_w, &sig_is_rb, regimes_is, &best_rrrs, &cfg_rb);

            let raw_oos_rb = create_regime_signals(oos_w, &lbs_rb, regimes_oos, sig_fn);
            let mut sig_oos_rb = parse_signals_for(&raw_oos_rb, oos_w, &cfg_rb);
            if opts.drift_on { sig_oos_rb = drift_entries(&sig_oos_rb); }
            let (_, met_oos_rb, _, _) = run_regime_backtest(oos_w, &sig_oos_rb, regimes_oos, &best_rrrs, &cfg_rb);

            prettyprint_str(&format!("W{:02} IS+{}",  window_no, label), &met_is_rb,  &lb_tag_rb);
            prettyprint_str(&format!("W{:02} OOS+{}", window_no, label), &met_oos_rb, &lb_tag_rb);
        }

        if eq_is_first.is_none() { eq_is_first = Some(eq_is); }
        all_oos_rets.extend_from_slice(&rets_oos);
        cur_start = oos_e as i64;
        window_no += 1;
    }

    let eq_seed = eq_is_first.as_deref().unwrap_or(eq_is_baseline);
    let seed_last = *eq_seed.last().unwrap_or(&1.0);
    print!("{}", wfo_summary("WFO+Regime Summary", &all_oos_rets, seed_last, cfg.use_forex));
}

/// Run the full pipeline with regime segmentation. Use this entry point
/// instead of `run()` when you have a custom regime detector or label set.
/// Every bar trades `sig_fn` at the lookback chosen for its regime, with
/// that regime's target; both are chosen on the window's training bars.
pub fn run_with_regime(
    bars: &[Bar], strategy: &str, sig_fn: RawSignalsFn, regime_cfg: RegimeConfig,
) {
    let total_start = Instant::now();
    let bars = age_dataset(bars.to_vec(), AGE_DATASET);
    let mut cfg = Config::new();
    let _ledger = LedgerGuard::acquire(&cfg.export_path);
    cfg.use_regime_seg = true;       // matches Python's global USE_REGIME_SEG flag
    DISPLAY_FOREX.store(cfg.use_forex, Ordering::Relaxed);
    let base = classic_single_run(&bars, &mut cfg, strategy, sig_fn);

    println!(" Baseline Optimized Metrics ");
    if let Some(ref met) = base.met_is_opt { prettyprint("Baseline IS", met, None); }
    if let Some(ref met) = base.met_oos_opt { prettyprint("Baseline OOS", met, None); }
    run_robustness_tests(&bars, base.best_lb, base.best_rrr, &cfg, sig_fn);

    println!("\n Running Walk-Forward Windows (regime-rotated LB) ");
    walk_forward_regime(&bars, &mut cfg, &regime_cfg, &base.eq_is_raw, sig_fn);

    println!("\nTotal runtime: {:.2}s", total_start.elapsed().as_secs_f64());
}


/// Like `run_with_regime` but takes a pre-built `Config` so callers can
/// flip use_forex / use_sessions / use_oos2 / etc. before the engine runs.
pub fn run_with_regime_cfg(
    bars: &[Bar], strategy: &str, sig_fn: RawSignalsFn,
    regime_cfg: RegimeConfig, mut cfg: Config,
) {
    validate_wfo_window(bars.len(), &cfg);
    let _ledger = LedgerGuard::acquire(&cfg.export_path);
    let total_start = std::time::Instant::now();
    let bars = age_dataset(bars.to_vec(), AGE_DATASET);
    cfg.use_regime_seg = true;       // matches Python's global USE_REGIME_SEG flag
    DISPLAY_FOREX.store(cfg.use_forex, Ordering::Relaxed);
    let base = classic_single_run(&bars, &mut cfg, strategy, sig_fn);
    println!(" Baseline Optimized Metrics ");
    if let Some(ref met) = base.met_is_opt { prettyprint("Baseline IS", met, None); }
    if let Some(ref met) = base.met_oos_opt { prettyprint("Baseline OOS", met, None); }
    run_robustness_tests(&bars, base.best_lb, base.best_rrr, &cfg, sig_fn);
    println!("\n Running Walk-Forward Windows (regime-rotated LB) ");
    walk_forward_regime(&bars, &mut cfg, &regime_cfg, &base.eq_is_raw, sig_fn);
    println!("\nTotal runtime: {:.2}s", total_start.elapsed().as_secs_f64());
}

#[cfg(test)]
mod engine_tests;
#[cfg(test)]
mod export_tests;
