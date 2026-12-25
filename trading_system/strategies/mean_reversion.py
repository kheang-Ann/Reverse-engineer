"""MEAN_REVERSION Strategy Plugin: Flat-Range Bollinger + VWAP + RSI Climax Reversal."""

from __future__ import annotations

from typing import Optional

from trading_system.core.models import MarketSnapshot, StrategyConfig
from trading_system.strategies.base import BaseStrategy, StrategyDraft, register_strategy


@register_strategy
class MeanReversionStrategy(BaseStrategy):
    name = "MEAN_REVERSION"
    label = "MEAN REVERSION (Flat Range BB/VWAP)"
    uses_session_filter = False
    description = (
        "VWAP / Bollinger Extreme Reversal (Flat Ranges): Strictly activates in flat ranges "
        "(ADX<22, flat EMA50 slope) when price stretches outside Bollinger 2.0-std & VWAP with "
        "extreme RSI and prints a rejection snapback candle targeting the Bollinger mean."
    )
    preset = {
        "timeframe": "M5",
        "sl_mode": "SWING_ATR",
        "swing_lookback": 5,
        "atr_buffer": 0.50,
        "min_sl_atr": 1.1,
        "max_sl_atr": 2.3,
        "tp_mode": "RR",
        "rr_ratio": 1.5,
        "max_hold_bars": 24,
        "be_enabled": True,
        "be_trigger_r": 0.95,
        "be_lock_r": 0.12,
        "trail_enabled": False,
        "trail_start_r": 1.2,
        "trail_atr_mult": 0.8,
        "cooldown_bars": 4,
        "loss_cooldown_bars": 8,
        "max_daily_trades": 5,
        "session_filter": False,
        "skip_ny_open_spike": True,
    }

    def evaluate(
        self,
        snap: MarketSnapshot,
        cfg: StrategyConfig,
        *,
        enforce_session: bool = False,
    ) -> tuple[Optional[StrategyDraft], str]:
        if snap.adx >= 22.0:
            return None, f"Market trending (ADX={snap.adx:.1f} >= 22) — Mean Reversion paused"
        if snap.ema50_slope_atr >= 0.85:
            return None, f"EMA50 sloped ({snap.ema50_slope_atr:.2f} ATR) — not a flat range"

        o1, h1, l1, c1 = float(snap.opens[-1]), float(snap.highs[-1]), float(snap.lows[-1]), float(snap.closes[-1])
        h2, l2 = float(snap.highs[-2]), float(snap.lows[-2])
        rsi_prev = float(snap.rsi_arr[-2])
        rsi_min2 = min(snap.rsi, rsi_prev)
        rsi_max2 = max(snap.rsi, rsi_prev)

        allow_long = cfg.direction in ("BOTH", "LONG_ONLY")
        allow_short = cfg.direction in ("BOTH", "SHORT_ONLY")
        htf_safe_long = snap.htf_bias != -1
        htf_safe_short = snap.htf_bias != 1

        stretched_low = (l1 <= snap.bb_lower or l2 <= snap.bb_lower) and (c1 < snap.vwap) and (rsi_min2 <= 37.0)
        stretched_high = (h1 >= snap.bb_upper or h2 >= snap.bb_upper) and (c1 > snap.vwap) and (rsi_max2 >= 63.0)

        bull_rej = (c1 > o1) and (c1 > snap.bb_lower) and (snap.close_pos >= 0.58) and (snap.body_ratio >= 0.30 or snap.lower_wick_ratio >= 0.32)
        bear_rej = (c1 < o1) and (c1 < snap.bb_upper) and (snap.close_pos <= 0.42) and (snap.body_ratio >= 0.30 or snap.upper_wick_ratio >= 0.32)

        if allow_long and htf_safe_long and stretched_low and bull_rej:
            conf = min(90.0, 66.0 + max(0.0, 38.0 - rsi_min2) + max(0.0, 22.0 - snap.adx))
            return StrategyDraft(
                signal="LONG",
                strategy_used=self.name,
                confidence=conf,
                reason_context=f"MEAN_REV: BB_Z={snap.bb_z:.2f} + FlatRange(ADX={snap.adx:.0f}) + RSI={rsi_min2:.0f}",
                override_rr=min(cfg.rr_ratio, 1.5),
                override_target=snap.bb_mid,
                max_target_rr=1.6,
                max_hold_bars=24,
            ), ""

        if allow_short and htf_safe_short and stretched_high and bear_rej:
            conf = min(90.0, 66.0 + max(0.0, rsi_max2 - 62.0) + max(0.0, 22.0 - snap.adx))
            return StrategyDraft(
                signal="SHORT",
                strategy_used=self.name,
                confidence=conf,
                reason_context=f"MEAN_REV: BB_Z={snap.bb_z:+.2f} + FlatRange(ADX={snap.adx:.0f}) + RSI={rsi_max2:.0f}",
                override_rr=min(cfg.rr_ratio, 1.5),
                override_target=snap.bb_mid,
                max_target_rr=1.6,
                max_hold_bars=24,
            ), ""

        return None, f"Waiting for flat-range extreme (BB_Z={snap.bb_z:+.2f}, RSI={snap.rsi:.1f}, ADX={snap.adx:.1f})"
