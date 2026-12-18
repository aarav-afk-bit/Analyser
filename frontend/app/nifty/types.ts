export type Quantiles = Record<"p05" | "p10" | "p16" | "p25" | "p50" | "p75" | "p84" | "p90" | "p95", number>;

export interface SessionForecast {
  label: string;
  date: string;
  method: string;
  reference_close: number;
  median: number;
  mean_return_pct: number;
  sigma_pct: number;
  p_up: number;
  p_up_vs_spot: number;
  call_reference: string;
  quantiles: Quantiles;
  range_50: [number, number];
  range_80: [number, number];
  range_90: [number, number];
  open: Quantiles;
  high: Quantiles;
  low: Quantiles;
  expected_range_pts: number;
  histogram: { x: number; p: number }[];
  direction_call: string;
  conviction?: { high: boolean; threshold: number; p_up: number; read: string; backtest?: any };
  p_up_session_only?: number;
  direction_call_session_only?: string;
  two_session_high?: Quantiles;
  two_session_low?: Quantiles;
}

export interface LadderRow {
  strike: number;
  side: "above" | "below";
  p_above_engine: number;
  p_above_market: number;
  p_above_heston?: number;
  edge_pp: number;
  p_touch_engine: number;
  p_touch_market_approx: number;
}

export interface TouchRow {
  level: string;
  price: number;
  side: "above" | "below";
  p_touch: number;
  p_close_beyond: number;
  p_touch_2_sessions: number | null;
}

export interface StrategyRow {
  name: string;
  bias: string;
  aligned_with_view?: boolean;
  legs: string[];
  horizon: string;
  ev_pts: number;
  pop: number;
  edge_pct_of_risk: number;
  max_loss_pts: number;
  max_profit_pts: number | null;
  breakevens: number[];
  cvar5_pts?: number;
  costs_pts?: number;
  net_premium?: number;
  ev_session_pts?: number;
  pop_session?: number;
  ev_expiry_pts?: number;
  pop_expiry?: number;
  greeks_per_lot?: Record<string, number>;
}

export interface Recommendation extends StrategyRow {
  sizing: {
    lots: number;
    quantity: number;
    max_loss_rupees: number;
    risk_budget_rupees: number;
    risk_per_lot_rupees: number;
    capital_needed_for_one_lot: number;
    kelly_fraction_full: number;
    note: string | null;
  };
  exit_plan: string[];
  payoff: { spot: number; expiry: number; next_session: number }[];
}

export interface NiftyData {
  context: {
    mode: "eod" | "pre_open" | "live";
    phase: string;
    session1: string;
    session2: string;
    origin_date: string;
    prev_close: number;
    spot: number;
    frac_remaining: number;
    warnings: string[];
    data_quality?: { kind: string; severity: "warn" | "info"; message: string }[];
    generated_at: string;
    partial: { open: number; high: number; low: number; last: number } | null;
  };
  data: { source: string; is_synthetic: boolean; notes: string[]; bars: number; first_date: string; last_date: string };
  bottom_line: string[];
  forecast: {
    session1: SessionForecast;
    session2: SessionForecast;
    gap: {
      expected_gap_pct?: number;
      expected_open?: number;
      open_range_80?: [number, number];
      p_gap_up?: number;
      cues?: Record<string, number | null> | null;
      actual_gap_pct?: number;
      open?: number;
    } | null;
    notes: string[];
  };
  levels: {
    touch: TouchRow[];
    pivots: Record<string, Record<string, number>>;
    cpr_width_percentile: number;
    cpr_read: string;
    nearest_support: number | null;
    nearest_resistance: number | null;
  };
  regimes: {
    markov: {
      labels: string[];
      transition_matrix: number[][];
      stationary: number[];
      current_state: number;
      current_label: string;
      next_probs: number[];
      next_p_up: number;
      unconditional_p_up: number;
      p_value: number;
      state_up_freq: number[];
      next_p_up_by_state?: number[];
      expected_duration_days: number[];
    };
    hmm: {
      labels: string[];
      vol_annual: number[];
      mean_daily: number[];
      current_probs: number[];
      next_probs: number[];
      current_regime: number;
      current_label: string;
      expected_duration_days: number[];
      history: { date: string; regime: number }[];
    };
    note: string;
  };
  volatility: {
    forecast_next_session_ann_pct: number;
    expected_daily_move_pts: number;
    tail_risk?: {
      n_residuals: number;
      window: number;
      reference_close: number;
      xi_down: number;
      xi_down_se: number;
      xi_up: number;
      xi_up_se: number;
      levels: {
        prob: number; var_down_pts: number; es_down_pts: number; var_up_pts: number; es_up_pts: number;
        gauss_var_down_pts: number; gauss_var_up_pts: number;
      }[];
      es_down_rupees_per_futures_lot: number;
      es_up_rupees_per_futures_lot: number;
      read: string;
    } | null;
    blend_weights: Record<string, number | null>;
    calibration_kappa: number;
    break_multiplier?: number | null;
    components_ann_pct: Record<string, number | null>;
    garch: Record<string, any> & { term_structure_ann_pct: number[] };
    realized: Record<string, Record<string, number>>;
    cone: { window: number; min: number; p10: number; p25: number; median: number; p75: number; p90: number; max: number; current: number; percentile: number }[];
    vix: { current?: number | null; rank?: number | null; percentile?: number | null; low?: number; high?: number; vrp_ratio?: number };
    jumps: { jumps_per_year: number; jump_mean: number; jump_sd: number; diffusion_sigma: number };
    forecast_vs_vix?: number;
    read?: string;
    rough?: { H: number; H_naive: number; nu: number; in_blend: boolean; forecast_ann_pct: number; read: string };
    realized_garch?: {
      beta: number; gamma: number; phi: number; tau1: number; tau2: number; sigma_u: number;
      persistence: number; half_life_days: number; in_blend: boolean; forecast_ann_pct: number;
      term_structure_ann_pct: number[]; read: string;
    };
  };
  options: {
    expiry: string;
    sessions_to_expiry: number;
    chain_source: string;
    chain_is_model: boolean;
    analytics: Record<string, any>;
    atm_iv: number;
    forecast_vol_to_expiry_ann: number;
    vol_ratio: number;
    expected_move_to_expiry_pts: number;
    lot_size: number;
    capital: number;
    risk_per_trade_pct: number;
    view_direction: string;
    view_volatility: string;
    ranked: StrategyRow[];
    recommendations: Recommendation[];
    stand_aside: boolean;
    notes: string[];
    chain_preview: Record<string, number | null>[];
    strike_ladder?: LadderRow[];
    risk_neutral?: RiskNeutral | null;
  };
  technical: {
    signals: { indicator: string; category: string; signal: "buy" | "sell" | "neutral"; detail: string }[];
    score: number;
    bias: string;
    buy: number;
    sell: number;
    neutral: number;
    values: Record<string, number>;
    squeeze_on: boolean;
    nr7: boolean;
    score_history: { date: string; score: number }[];
  };
  patterns: { pattern: string; bias: string; note: string }[];
  chart: Record<string, any>[];
  fundamentals: {
    index: { verdict: string; note: string; signals: { metric: string; value: number; z: number | null; read?: string }[]; equity_risk_premium_pct?: number; earnings_yield_pct?: number };
    constituents?: Record<string, any>;
  };
  models: {
    rows: { key: string; model: string; signal_z: number | null; view: string; trailing_ic: number | null; weight: number | null }[];
    combined_signal: number;
    calibration_slope: number;
    final_z: number;
    note: string;
  };
  track_record: {
    window_sessions: number;
    eod?: { n: number; hit_rate: number; hit_ci95: [number, number]; always_up_rate: number; brier_skill: number; auc: number; cov80: number; cov90: number };
    pre_open?: { n: number; hit_rate: number; hit_ci95: [number, number]; always_up_rate: number; brier_skill: number; auc: number; cov80: number };
    recent?: { date: string; p_up: number; realized_pct: number; hit: boolean }[];
    note?: string;
  };
  backtest: {
    period?: { first_forecast_for: string; last_forecast_for: string; sessions: number };
    eod_hit_rate?: number;
    eod_always_up?: number;
    eod_auc?: number;
    pre_open_hit_rate?: number;
    pre_open_auc?: number;
    gap_direction_hit_rate?: number;
    eod_coverage?: Record<string, number>;
    verdict?: string;
  } | null;
  disclaimer: string;
}

export interface NiftyResponse {
  report_text: string;
  data: NiftyData | null;
  error: string | null;
  cached: boolean;
}

export interface RiskNeutral {
  forward: number;
  params: { a: number; b: number; rho: number; m: number; s: number };
  rmse_vol_pts: number;
  max_err_vol_pts: number;
  n_quotes: number;
  k_range: number[];
  butterfly: { arbitrage_free: boolean; min_g: number; k_at_min_g: number; min_total_variance: number };
  repaired: boolean;
  density_mass: number;
  mean_over_forward: number;
  quantiles: { q: number; rn: number; engine: number }[];
  sd_log_rn: number;
  sd_log_engine: number;
  vol_ann_rn: number;
  vol_ann_engine: number;
  skew_rn: number;
  skew_engine: number;
  excess_kurt_rn: number;
  excess_kurt_engine: number;
  tails: { move_sd: number; below: number; above: number; p_below_rn: number; p_below_engine: number; p_above_rn: number; p_above_engine: number }[];
  curve: { x: number; rn: number; engine: number }[];
  read: string;
}
