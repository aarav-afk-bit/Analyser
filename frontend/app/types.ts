export interface SignalRow {
  indicator: string;
  signal: "buy" | "sell" | "neutral";
  detail: string;
  category?: string;
}

export interface EnsembleModelRow {
  name: string;
  prediction: number;
  mae: number;
  weight: number;
  direction: "up" | "down";
}

export interface ChartPoint {
  date: string;
  Open?: number | null;
  High?: number | null;
  Low?: number | null;
  Close?: number | null;
  Volume?: number | null;
  RSI?: number | null;
  MACD?: number | null;
  MACD_sig?: number | null;
  MACD_hist?: number | null;
  BB_upper?: number | null;
  BB_mid?: number | null;
  BB_lower?: number | null;
  SMA_20?: number | null;
  SMA_50?: number | null;
  SMA_200?: number | null;
  EMA_9?: number | null;
  EMA_21?: number | null;
}

export interface CompanyInfo {
  name: string;
  sector: string;
  industry: string;
  country: string;
  exchange: string;
  website: string;
}

export interface Fundamentals {
  market_cap: number | null;
  market_cap_fmt: string;
  pe_ttm: number | null;
  forward_pe: number | null;
  peg_ratio: number | null;
  pb_ratio: number | null;
  eps_ttm: number | null;
  revenue_growth: number | null;
  profit_margin: number | null;
  roe: number | null;
  dividend_yield: number | null;
  debt_to_equity: number | null;
  analyst_rating: string;
}

export interface PriceSummary {
  current_price: number | null;
  prev_close: number | null;
  day_change_pct: number | null;
  week52_high: number | null;
  week52_low: number | null;
  avg_volume: number | null;
}

export interface ValuationModel {
  method: string;
  value: number;
  upside_pct: number;
  note: string;
  in_blend: boolean;
}

export interface Valuation {
  price: number | null;
  currency: string;
  financial_currency: string;
  is_financial: boolean;
  models: ValuationModel[];
  fair_value: number | null;
  fair_value_low: number | null;
  fair_value_high: number | null;
  upside_pct: number | null;
  margin_of_safety: number | null;
  verdict: string;
  score: number | null;
  signals: SignalRow[];
  signal_counts: { buy: number; sell: number; neutral: number };
  assumptions: {
    risk_free: number | null;
    beta: number | null;
    equity_risk_premium: number | null;
    cost_of_equity: number | null;
    cost_of_debt_pre_tax: number | null;
    tax_rate: number | null;
    debt_weight: number | null;
    wacc: number | null;
    growth_estimate: number | null;
    growth_inputs: Record<string, number | null>;
    terminal_growth: number | null;
  };
  dcf: {
    value: number | null;
    fcff_base: number | null;
    terminal_value_share: number | null;
    implied_growth: number | null;
    sensitivity: {
      wacc: number[];
      terminal_growth: number[];
      values: (number | null)[][];
    } | null;
  };
  analyst: {
    target_mean: number | null;
    target_low: number | null;
    target_high: number | null;
    count: number | null;
    upside_pct: number | null;
  };
  multiples: {
    pe_ttm: number | null;
    pe_fwd: number | null;
    pb: number | null;
    ps: number | null;
    peg: number | null;
    ev_ebitda: number | null;
    ev_sales: number | null;
    sector: string;
    sector_pe: number | null;
    sector_ev_ebitda: number | null;
    sector_pb: number | null;
  };
}

export interface Quality {
  earnings_yield: number | null;
  fcf_yield: number | null;
  bond_yield: number | null;
  yield_gap: number | null;
  roic: number | null;
  roic_spread: number | null;
  interest_coverage: number | null;
  current_ratio: number | null;
  quick_ratio: number | null;
  gross_margin: number | null;
  operating_margin: number | null;
  roa: number | null;
  roe: number | null;
  piotroski_score: number | null;
  piotroski_tested: number;
  piotroski_scaled: number | null;
  piotroski_tests: { test: string; passed: boolean }[];
  altman_z: number | null;
  altman_zone: string;
  quality_score: number | null;
}

export interface FibLevel {
  ratio: number;
  label: string;
  price: number;
}

export interface TechnicalsExt {
  atr: number | null;
  atr_pct: number | null;
  adx: number | null;
  plus_di: number | null;
  minus_di: number | null;
  ichimoku: {
    tenkan: number | null;
    kijun: number | null;
    cloud_top: number | null;
    cloud_bottom: number | null;
    future_cloud_bullish: boolean;
  };
  williams_r: number | null;
  stoch_rsi: number | null;
  ultimate_osc: number | null;
  roc: number | null;
  trix: number | null;
  trix_signal: number | null;
  cmf: number | null;
  vwap_20: number | null;
  rvol: number | null;
  keltner_upper: number | null;
  keltner_lower: number | null;
  squeeze_on: boolean;
  bb_pct_b: number | null;
  bb_width: number | null;
  bb_width_rank: number | null;
  donchian_high: number | null;
  donchian_low: number | null;
  hv_20: number | null;
  hv_252: number | null;
  returns: Record<"1m" | "3m" | "6m" | "12m" | "12_1m", number | null>;
  pivots: {
    classic: Record<"r2" | "r1" | "pivot" | "s1" | "s2", number | null>;
    camarilla: Record<"r4" | "r3" | "s3" | "s4", number | null>;
    fibonacci: Record<"r2" | "r1" | "s1" | "s2", number | null>;
  };
  fib_retracement: {
    high: number | null;
    low: number | null;
    uptrend: boolean;
    levels: FibLevel[];
    nearest: FibLevel | null;
  };
}

// The backend also flattens every other scalar metric it computed (beta,
// sharpe_ratio, ensemble_pred, confidence, grade, verdict, ...) straight
// into this object — that's why it's a loose index signature.
export interface AnalysisData {
  ticker: string;
  company: CompanyInfo;
  fundamentals: Fundamentals;
  fundamentals_source?: { source: string; as_of: string | null; error: string | null; note: string | null };
  price_summary: PriceSummary;
  signals_structured: SignalRow[];
  ensemble_models_table: EnsembleModelRow[];
  chart_data: ChartPoint[];
  valuation?: Valuation;
  quality?: Quality;
  technicals_ext?: TechnicalsExt;
  category_tally?: Record<string, { buy: number; sell: number; neutral: number }>;
  buy_count?: number;
  sell_count?: number;
  neutral_count?: number;
  verdict?: string;
  vdetail?: string;
  grade?: string;
  comp_score?: number;
  final_price?: number;
  final_chg?: number;
  final_chg_pct?: number;
  confidence?: number;
  ci_low?: number;
  ci_high?: number;
  ensemble_pred?: number;
  chg_pct?: number;
  accuracy_pct?: number;
  beta?: number;
  alpha_annual?: number;
  sharpe_ratio?: number;
  sortino_ratio?: number;
  annual_vol?: number;
  max_dd?: number;
  calmar?: number;
  var_95_daily?: number;
  cvar_95?: number;
  risk_score?: number;
  risk_lbl?: string;
  yield_spread?: number;
  yield_signal?: string;
  credit_spread?: number;
  credit_signal?: string;
  sma_20?: number;
  sma_50?: number;
  sma_200?: number;
  ema_9?: number;
  ema_21?: number;
  close?: number;
  rsi?: number;
  macd?: number;
  mfi?: number;
  s1?: number;
  s2?: number;
  r1?: number;
  r2?: number;
  pivot?: number;
  swing_high?: number;
  swing_low?: number;
  news_articles?: Array<{
    title: string;
    source?: { name?: string };
    publishedAt?: string;
    description?: string;
    url?: string;
  }>;
  [key: string]: unknown;
}

export interface AnalyzeResponse {
  report_text: string;
  data: AnalysisData;
  error: string | null;
  cached: boolean;
}
