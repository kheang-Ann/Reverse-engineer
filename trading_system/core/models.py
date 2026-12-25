"""Shared strongly-typed domain models across strategies, execution, journal, and UI."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import numpy as np


@dataclass
class StrategyConfig:
    """Parameters controlling strategy evaluation and SL/TP geometry."""

    style: str = "SCALPING"
    timeframe: str = "M5"
    direction: str = "BOTH"  # BOTH, LONG_ONLY, SHORT_ONLY
    sl_mode: str = "SWING_ATR"  # SWING_ATR, ATR, POINTS
    sl_points: float = 6000.0
    swing_lookback: int = 6
    atr_buffer: float = 0.35
    min_sl_atr: float = 0.9
    max_sl_atr: float = 2.2
    tp_mode: str = "RR"  # RR, POINTS
    rr_ratio: float = 2.0
    tp_points: float = 12000.0
    max_hold_bars: int = 0  # Optional time-stop for fast scalping (0 = disabled)
    session_filter: bool = True
    skip_ny_open_spike: bool = True
    avoid_rollover: bool = True
    require_htf_bias: bool = True
    point: float = 0.001
    digits: int = 3


@dataclass
class MarketSnapshot:
    """Precomputed closed-bar indicator state passed into every strategy plugin."""

    opens: np.ndarray
    highs: np.ndarray
    lows: np.ndarray
    closes: np.ndarray
    volumes: np.ndarray
    bar_utc_dt: datetime
    entry_ask: float
    entry_bid: float

    ema5: np.ndarray
    ema9: np.ndarray
    ema13: np.ndarray
    ema21: np.ndarray
    ema50: np.ndarray
    ema200: np.ndarray
    atr_arr: np.ndarray
    rsi_arr: np.ndarray
    adx_arr: np.ndarray
    pdi_arr: np.ndarray
    mdi_arr: np.ndarray

    atr: float
    rsi: float
    adx: float
    pdi: float
    mdi: float
    bb_mid: float
    bb_upper: float
    bb_lower: float
    bb_z: float
    vwap: float
    rel_vol: float
    avg_body: float
    body1: float
    rng1: float
    body_ratio: float
    lower_wick_ratio: float
    upper_wick_ratio: float
    close_pos: float
    dist_ema21_atr: float
    ema50_slope_atr: float

    htf_bias: int
    htf_label: str
    ema_state: str
    sess_name: str
    is_prime: bool
    is_ny_spike: bool
    is_rollover: bool
    bull_fvg_zone: Optional[tuple[float, float]]
    bear_fvg_zone: Optional[tuple[float, float]]


@dataclass
class SignalResult:
    """Result emitted by a strategy plugin on a closed bar."""

    signal: Optional[str] = None  # "LONG", "SHORT", or None
    strategy_used: str = ""
    confidence: float = 0.0
    sl_price: float = 0.0
    tp_price: float = 0.0
    risk_price: float = 0.0
    atr: float = 0.0
    sl_atr_ratio: float = 0.0
    max_hold_bars: int = 0
    reason_context: str = ""
    diagnostics: dict[str, Any] = field(default_factory=dict)


@dataclass
class BacktestTrade:
    open_time: str
    close_time: str
    strategy: str
    direction: str
    entry: float
    sl: float
    tp: float
    exit_price: float
    risk_usd: float
    pnl_usd: float
    r_mult: float
    outcome: str  # WIN, BE, LOSS
    reason_context: str
    mfe_r: float = 0.0
    mae_r: float = 0.0
    hold_bars: int = 0
    exit_reason: str = ""


@dataclass
class BacktestResult:
    strategy: str
    total_trades: int = 0
    wins: int = 0
    be_trades: int = 0
    losses: int = 0
    win_rate: float = 0.0
    win_rate_excl_be: float = 0.0
    profit_factor: float = 0.0
    net_pnl_usd: float = 0.0
    net_return_pct: float = 0.0
    expectancy_r: float = 0.0
    max_drawdown_pct: float = 0.0
    max_consec_losses: int = 0
    sharpe_like: float = 0.0
    avg_mfe_r: float = 0.0
    avg_mae_r: float = 0.0
    final_balance: float = 10_000.0
    equity_times: list[str] = field(default_factory=list)
    equity_values: list[float] = field(default_factory=list)
    trades: list[BacktestTrade] = field(default_factory=list)


@dataclass
class DiagnosticItem:
    severity: str  # CRITICAL, WARNING, INFO, GOOD
    title: str
    detail: str
    recommendation: str


@dataclass
class TradeTelemetry:
    """Rich lifecycle telemetry for closed-loop learning (stored in trade_telemetry.jsonl)."""

    ticket: str
    timestamp_open: str
    timestamp_close: str
    symbol: str
    timeframe: str
    strategy: str
    side: str  # LONG or SHORT
    mode: str  # LIVE or DRY
    lots: float
    entry_price: float
    sl_price: float
    tp_price: float
    exit_price: float
    risk_usd: float
    net_pnl_usd: float
    r_mult: float
    outcome: str  # WIN, BE, LOSS
    exit_reason: str  # TP_HIT, SL_HIT, BE_HIT, TRAIL_HIT, TIME_STOP, MANUAL
    hold_minutes: float = 0.0
    mfe_r: float = 0.0
    mae_r: float = 0.0
    utc_hour: int = 0
    session: str = ""
    htf_bias: str = ""
    adx: float = 0.0
    rsi: float = 0.0
    atr: float = 0.0
    sl_atr_ratio: float = 0.0
    spread_pts: float = 0.0
    confidence: float = 0.0
    reason_context: str = ""
    mistake_tags: list[str] = field(default_factory=list)
    trader_note: str = ""


@dataclass
class JournalAnalysis:
    total_rows: int = 0
    open_count: int = 0
    raw_close_count: int = 0
    unique_close_count: int = 0
    duplicate_close_count: int = 0
    unmatched_open_count: int = 0
    mislabeled_be_count: int = 0

    tp_wins: int = 0
    be_count: int = 0
    sl_losses: int = 0

    true_net_pnl: float = 0.0
    raw_reported_pnl: float = 0.0
    gross_profit: float = 0.0
    gross_loss: float = 0.0
    true_win_rate: float = 0.0
    win_rate_excl_be: float = 0.0
    profit_factor: float = 0.0
    expectancy_usd: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    payoff_ratio: float = 0.0
    max_drawdown_usd: float = 0.0
    max_consec_losses: int = 0

    stacked_entries_count: int = 0
    oversized_sl_count: int = 0
    oversized_sl_pnl: float = 0.0

    equity_curve: list[tuple[str, float]] = field(default_factory=list)
    by_side: dict[str, dict[str, float]] = field(default_factory=dict)
    by_style: dict[str, dict[str, float]] = field(default_factory=dict)
    by_hour: dict[int, dict[str, float]] = field(default_factory=dict)
    by_utc_hour: dict[int, dict[str, float]] = field(default_factory=dict)
    by_sl_bucket: list[dict[str, Any]] = field(default_factory=list)
    diagnostics: list[DiagnosticItem] = field(default_factory=list)
    display_rows: list[dict[str, str]] = field(default_factory=list)
