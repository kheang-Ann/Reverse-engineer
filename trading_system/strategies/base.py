"""Plugin Strategy Architecture: BaseStrategy ABC, Registry, Snapshot Builder & SL/TP Engine.

To add a brand-new strategy in the future:
  1. Create a new file in `trading_system/strategies/my_strategy.py`.
  2. Subclass `BaseStrategy` and decorate it with `@register_strategy`.
  3. Import it in `trading_system/strategies/__init__.py`.
  It will automatically appear in the Live Trader GUI, Backtester, Paper Simulator,
  and Adaptive Learning Engine with zero UI or engine edits.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional, Type

import numpy as np

from trading_system.core.indicators import (
    adx_series,
    atr_series,
    classify_session_utc,
    compute_htf_bias,
    compute_session_vwap,
    ema_series,
    find_recent_fvg_zones,
    rsi_series,
)
from trading_system.core.models import MarketSnapshot, SignalResult, StrategyConfig


@dataclass
class StrategyDraft:
    signal: str  # "LONG" or "SHORT"
    strategy_used: str
    confidence: float
    reason_context: str
    override_rr: Optional[float] = None
    override_target: Optional[float] = None
    max_target_rr: Optional[float] = None
    max_hold_bars: int = 0


class BaseStrategy(ABC):
    """Abstract base class for every pluggable trading strategy."""

    name: str = ""
    label: str = ""
    description: str = ""
    preset: dict[str, Any] = {}
    uses_session_filter: bool = False

    @abstractmethod
    def evaluate(
        self,
        snap: MarketSnapshot,
        cfg: StrategyConfig,
        *,
        enforce_session: bool = False,
    ) -> tuple[Optional[StrategyDraft], str]:
        """Inspect closed-bar snapshot and return (StrategyDraft | None, skip_reason)."""


# ---------------------------------------------------------------------------
# Strategy Registry
# ---------------------------------------------------------------------------
_REGISTRY: dict[str, BaseStrategy] = {}


def register_strategy(cls: Type[BaseStrategy]) -> Type[BaseStrategy]:
    instance = cls()
    if not instance.name:
        raise ValueError(f"Strategy class {cls.__name__} must define a non-empty `name`.")
    _REGISTRY[instance.name.upper()] = instance
    return cls


def get_strategy(name: str) -> BaseStrategy:
    key = name.upper()
    if key not in _REGISTRY:
        raise KeyError(f"Unknown strategy '{name}'. Registered: {list(_REGISTRY.keys())}")
    return _REGISTRY[key]


def list_strategies() -> tuple[str, ...]:
    return tuple(_REGISTRY.keys())


def get_strategy_presets() -> dict[str, dict[str, Any]]:
    return {k: dict(v.preset) for k, v in _REGISTRY.items()}


def get_strategy_descriptions() -> dict[str, str]:
    return {k: v.description for k, v in _REGISTRY.items()}


def get_strategy_labels() -> list[tuple[str, str]]:
    return [(k, v.label or k) for k, v in _REGISTRY.items()]


# ---------------------------------------------------------------------------
# Snapshot Builder & SL/TP Math
# ---------------------------------------------------------------------------
def build_market_snapshot(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    *,
    bar_utc_dt: datetime,
    entry_ask: float,
    entry_bid: float,
    htf_closes: Optional[np.ndarray] = None,
    utc_timestamps: Optional[np.ndarray] = None,
) -> Optional[MarketSnapshot]:
    n = len(closes)
    if n < 60:
        return None

    ema5 = ema_series(closes, 5)
    ema9 = ema_series(closes, 9)
    ema13 = ema_series(closes, 13)
    ema21 = ema_series(closes, 21)
    ema50 = ema_series(closes, 50)
    ema200 = ema_series(closes, min(200, n - 1))
    atr_arr = atr_series(highs, lows, closes, 14)
    rsi_arr = rsi_series(closes, 14)
    adx_arr, pdi_arr, mdi_arr = adx_series(highs, lows, closes, 14)

    atr = float(atr_arr[-1])
    if not np.isfinite(atr) or atr <= 0:
        return None

    o1, h1, l1, c1 = float(opens[-1]), float(highs[-1]), float(lows[-1]), float(closes[-1])
    rng1 = max(h1 - l1, 1e-12)
    body1 = abs(c1 - o1)
    body_ratio = body1 / rng1
    lower_wick_ratio = (min(o1, c1) - l1) / rng1
    upper_wick_ratio = (h1 - max(o1, c1)) / rng1
    close_pos = (c1 - l1) / rng1

    bodies = np.abs(closes[-21:-1] - opens[-21:-1])
    avg_body = float(np.mean(bodies)) if len(bodies) else body1
    vol_sma = float(np.mean(volumes[-21:-1])) if len(volumes) >= 21 else float(np.mean(volumes))
    rel_vol = float(volumes[-1]) / vol_sma if vol_sma > 0 else 1.0

    bb_window = closes[-20:]
    bb_mid = float(np.mean(bb_window))
    bb_std = float(np.std(bb_window))
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_z = (c1 - bb_mid) / bb_std if bb_std > 1e-12 else 0.0
    vwap = compute_session_vwap(highs, lows, closes, volumes, utc_timestamps)

    e9, e21, e50, e200 = float(ema9[-1]), float(ema21[-1]), float(ema50[-1]), float(ema200[-1])
    htf_bias, htf_label = compute_htf_bias(htf_closes)
    if htf_closes is None or len(htf_closes) < 25:
        if e50 > e200 and c1 > e50:
            htf_bias, htf_label = 1, "BULL(LTF)"
        elif e50 < e200 and c1 < e50:
            htf_bias, htf_label = -1, "BEAR(LTF)"
        else:
            htf_bias, htf_label = 0, "NEUTRAL"

    dist_ema21_atr = (c1 - e21) / atr
    ema50_slope_atr = abs(e50 - float(ema50[-11])) / atr if n >= 12 else 0.0
    ema_state = "BULL" if (e9 > e21 > e50) else ("BEAR" if (e9 < e21 < e50) else "MIXED")
    sess_name, is_prime, is_ny_spike, is_rollover = classify_session_utc(bar_utc_dt)
    bull_fvg_zone, bear_fvg_zone = find_recent_fvg_zones(highs, lows, lookback=8)

    return MarketSnapshot(
        opens=opens,
        highs=highs,
        lows=lows,
        closes=closes,
        volumes=volumes,
        bar_utc_dt=bar_utc_dt,
        entry_ask=entry_ask,
        entry_bid=entry_bid,
        ema5=ema5,
        ema9=ema9,
        ema13=ema13,
        ema21=ema21,
        ema50=ema50,
        ema200=ema200,
        atr_arr=atr_arr,
        rsi_arr=rsi_arr,
        adx_arr=adx_arr,
        pdi_arr=pdi_arr,
        mdi_arr=mdi_arr,
        atr=atr,
        rsi=float(rsi_arr[-1]),
        adx=float(adx_arr[-1]),
        pdi=float(pdi_arr[-1]),
        mdi=float(mdi_arr[-1]),
        bb_mid=bb_mid,
        bb_upper=bb_upper,
        bb_lower=bb_lower,
        bb_z=bb_z,
        vwap=vwap,
        rel_vol=rel_vol,
        avg_body=avg_body,
        body1=body1,
        rng1=rng1,
        body_ratio=body_ratio,
        lower_wick_ratio=lower_wick_ratio,
        upper_wick_ratio=upper_wick_ratio,
        close_pos=close_pos,
        dist_ema21_atr=dist_ema21_atr,
        ema50_slope_atr=ema50_slope_atr,
        htf_bias=htf_bias,
        htf_label=htf_label,
        ema_state=ema_state,
        sess_name=sess_name,
        is_prime=is_prime,
        is_ny_spike=is_ny_spike,
        is_rollover=is_rollover,
        bull_fvg_zone=bull_fvg_zone,
        bear_fvg_zone=bear_fvg_zone,
    )


def build_sl_tp(
    signal: str,
    entry_price: float,
    highs: np.ndarray,
    lows: np.ndarray,
    atr: float,
    cfg: StrategyConfig,
    *,
    override_rr: Optional[float] = None,
    override_target: Optional[float] = None,
    max_target_rr: Optional[float] = None,
) -> tuple[float, float, float, float, Optional[str]]:
    """Compute validated SL/TP with strict ATR bounds to prevent chased oversized stops."""
    swing_n = max(2, min(cfg.swing_lookback, len(lows)))
    rr = override_rr if override_rr is not None else cfg.rr_ratio

    if signal == "LONG":
        if cfg.sl_mode == "SWING_ATR":
            raw_sl = float(np.min(lows[-swing_n:])) - cfg.atr_buffer * atr
        elif cfg.sl_mode == "ATR":
            raw_sl = entry_price - max(1.2, cfg.min_sl_atr) * atr
        else:
            raw_sl = entry_price - cfg.sl_points * cfg.point

        risk = entry_price - raw_sl
        if risk <= 0:
            return 0.0, 0.0, 0.0, 0.0, "Invalid SL (>= entry)"
        sl_atr = risk / atr if atr > 0 else 0.0
        if cfg.sl_mode == "SWING_ATR" and atr > 0:
            if sl_atr > cfg.max_sl_atr:
                return 0.0, 0.0, risk, sl_atr, f"Rejected chased SL ({sl_atr:.2f}x ATR > max {cfg.max_sl_atr:.1f}x)"
            if sl_atr < cfg.min_sl_atr:
                raw_sl = entry_price - cfg.min_sl_atr * atr
                risk = entry_price - raw_sl
                sl_atr = cfg.min_sl_atr

        sl = round(raw_sl, cfg.digits)
        if override_target is not None and override_target > entry_price + 1.15 * risk:
            cap = entry_price + (max_target_rr or rr) * risk
            tp = round(min(override_target, cap), cfg.digits)
        elif cfg.tp_mode == "RR":
            tp = round(entry_price + rr * risk, cfg.digits)
        else:
            tp = round(entry_price + cfg.tp_points * cfg.point, cfg.digits)
        return sl, tp, risk, sl_atr, None

    else:
        if cfg.sl_mode == "SWING_ATR":
            raw_sl = float(np.max(highs[-swing_n:])) + cfg.atr_buffer * atr
        elif cfg.sl_mode == "ATR":
            raw_sl = entry_price + max(1.2, cfg.min_sl_atr) * atr
        else:
            raw_sl = entry_price + cfg.sl_points * cfg.point

        risk = raw_sl - entry_price
        if risk <= 0:
            return 0.0, 0.0, 0.0, 0.0, "Invalid SL (<= entry)"
        sl_atr = risk / atr if atr > 0 else 0.0
        if cfg.sl_mode == "SWING_ATR" and atr > 0:
            if sl_atr > cfg.max_sl_atr:
                return 0.0, 0.0, risk, sl_atr, f"Rejected chased SL ({sl_atr:.2f}x ATR > max {cfg.max_sl_atr:.1f}x)"
            if sl_atr < cfg.min_sl_atr:
                raw_sl = entry_price + cfg.min_sl_atr * atr
                risk = raw_sl - entry_price
                sl_atr = cfg.min_sl_atr

        sl = round(raw_sl, cfg.digits)
        if override_target is not None and override_target < entry_price - 1.15 * risk:
            cap = entry_price - (max_target_rr or rr) * risk
            tp = round(max(override_target, cap), cfg.digits)
        elif cfg.tp_mode == "RR":
            tp = round(entry_price - rr * risk, cfg.digits)
        else:
            tp = round(entry_price - cfg.tp_points * cfg.point, cfg.digits)
        return sl, tp, risk, sl_atr, None


def calculate_dynamic_lot_size(
    *,
    balance: float,
    risk_percent: float,
    sl_distance_price: float,
    tick_value: float,
    tick_size: float,
    volume_min: float,
    volume_max: float,
    volume_step: float,
    fallback_lot: float = 0.01,
) -> float:
    """Compute broker-compliant lot size strictly risking `risk_percent`% of balance."""
    if balance <= 0 or risk_percent <= 0 or sl_distance_price <= 0:
        return max(volume_min, fallback_lot)
    if tick_value <= 0 or tick_size <= 0 or volume_step <= 0:
        return max(volume_min, fallback_lot)

    risk_money = balance * (risk_percent / 100.0)
    loss_per_lot = (sl_distance_price / tick_size) * tick_value
    if loss_per_lot <= 0:
        return max(volume_min, fallback_lot)

    raw_lots = risk_money / loss_per_lot
    lots = np.floor(raw_lots / volume_step) * volume_step
    lots = max(volume_min, min(volume_max, lots))
    step_str = f"{volume_step:.8f}".rstrip("0")
    dec = len(step_str.split(".")[1]) if "." in step_str else 0
    return round(float(lots), dec)


def evaluate_bar_signal(
    opens: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    *,
    bar_utc_dt: datetime,
    entry_ask: float,
    entry_bid: float,
    cfg: StrategyConfig,
    htf_closes: Optional[np.ndarray] = None,
    utc_timestamps: Optional[np.ndarray] = None,
    fast_skip: bool = False,
) -> SignalResult:
    """Evaluate the configured strategy plugin on strictly closed bars."""
    if len(closes) < 60:
        return SignalResult(diagnostics={"skip_reason": f"Insufficient bars ({len(closes)} < 60)"})

    strategy = get_strategy(cfg.style)
    sess_name, is_prime, is_ny_spike, is_rollover = classify_session_utc(bar_utc_dt)

    if fast_skip:
        if cfg.avoid_rollover and is_rollover:
            return SignalResult(diagnostics={"session": sess_name, "skip_reason": f"Rollover ({sess_name})"})
        if cfg.skip_ny_open_spike and is_ny_spike:
            return SignalResult(diagnostics={"session": sess_name, "skip_reason": "NY Open spike window"})
        if strategy.uses_session_filter and cfg.session_filter and not is_prime:
            return SignalResult(diagnostics={"session": sess_name, "skip_reason": f"Outside prime session ({sess_name})"})

    snap = build_market_snapshot(
        opens, highs, lows, closes, volumes,
        bar_utc_dt=bar_utc_dt,
        entry_ask=entry_ask,
        entry_bid=entry_bid,
        htf_closes=htf_closes,
        utc_timestamps=utc_timestamps,
    )
    if snap is None:
        return SignalResult(diagnostics={"skip_reason": "ATR invalid/zero"})

    diag: dict[str, Any] = {
        "htf_bias": snap.htf_label,
        "ema_state": snap.ema_state,
        "adx": round(snap.adx, 1),
        "rsi": round(snap.rsi, 1),
        "atr": round(snap.atr, cfg.digits),
        "dist_ema_atr": round(snap.dist_ema21_atr, 2),
        "rel_vol": round(snap.rel_vol, 2),
        "bb_z": round(snap.bb_z, 2),
        "session": snap.sess_name,
        "utc_hour": bar_utc_dt.hour,
        "utc_time": bar_utc_dt.strftime("%H:%M UTC"),
        "regime": "TRENDING" if snap.adx >= 22.0 else "RANGING",
        "skip_reason": "",
    }

    if cfg.avoid_rollover and snap.is_rollover:
        diag["skip_reason"] = f"Rollover dead-zone ({snap.sess_name})"
        return SignalResult(atr=snap.atr, diagnostics=diag)
    if cfg.skip_ny_open_spike and snap.is_ny_spike:
        diag["skip_reason"] = "NY Open volatility spike window (12:55-13:15 UTC)"
        return SignalResult(atr=snap.atr, diagnostics=diag)
    if snap.rng1 > 3.2 * snap.atr:
        diag["skip_reason"] = f"News/Spike candle rejected (range {snap.rng1/snap.atr:.1f}x ATR)"
        return SignalResult(atr=snap.atr, diagnostics=diag)

    draft, skip_reason = strategy.evaluate(snap, cfg)
    if draft is None:
        diag["skip_reason"] = skip_reason
        return SignalResult(atr=snap.atr, diagnostics=diag)

    entry = entry_ask if draft.signal == "LONG" else entry_bid
    sl, tp, risk, sl_atr, rej = build_sl_tp(
        draft.signal,
        entry,
        highs,
        lows,
        snap.atr,
        cfg,
        override_rr=draft.override_rr,
        override_target=draft.override_target,
        max_target_rr=draft.max_target_rr,
    )
    if rej is not None:
        diag["skip_reason"] = rej
        return SignalResult(atr=snap.atr, sl_atr_ratio=sl_atr, diagnostics=diag)

    eff_hold_bars = (
        cfg.max_hold_bars
        if cfg.max_hold_bars > 0
        else (draft.max_hold_bars if cfg.style.upper() == "AUTO_REGIME" else 0)
    )
    diag["skip_reason"] = f"SIGNAL: {draft.signal} ({draft.strategy_used}, conf={draft.confidence:.0f}%)"
    return SignalResult(
        signal=draft.signal,
        strategy_used=draft.strategy_used,
        confidence=round(draft.confidence, 1),
        sl_price=sl,
        tp_price=tp,
        risk_price=risk,
        atr=snap.atr,
        sl_atr_ratio=round(sl_atr, 2),
        max_hold_bars=eff_hold_bars,
        reason_context=draft.reason_context,
        diagnostics=diag,
    )
