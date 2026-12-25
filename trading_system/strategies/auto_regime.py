"""AUTO_REGIME Strategy Plugin: Adaptive Meta-Router across Registered Plugins."""

from __future__ import annotations

from typing import Optional

from trading_system.core.models import MarketSnapshot, StrategyConfig
from trading_system.strategies.base import BaseStrategy, StrategyDraft, get_strategy, register_strategy


@register_strategy
class AutoRegimeStrategy(BaseStrategy):
    name = "AUTO_REGIME"
    label = "AUTO REGIME (Adaptive ADX Router)"
    uses_session_filter = False
    description = (
        "Adaptive Regime Router: Dynamically classifies the live market regime on every bar — "
        "deploys SWING/SCALPING in strong trends (ADX>=24 + HTF bias), SCALPING/BREAKOUT in "
        "active prime sessions (ADX 20-24), and MEAN_REVERSION strictly in flat ranges (ADX<20)."
    )
    preset = {
        "timeframe": "M5",
        "sl_mode": "SWING_ATR",
        "swing_lookback": 7,
        "atr_buffer": 0.40,
        "min_sl_atr": 0.9,
        "max_sl_atr": 2.5,
        "tp_mode": "RR",
        "rr_ratio": 2.2,
        "max_hold_bars": 0,
        "be_enabled": True,
        "be_trigger_r": 1.20,
        "be_lock_r": 0.15,
        "trail_enabled": True,
        "trail_start_r": 1.5,
        "trail_atr_mult": 1.1,
        "cooldown_bars": 3,
        "loss_cooldown_bars": 6,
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
        if snap.adx >= 24.0 and snap.htf_bias != 0:
            candidates = ("SWING", "SCALPING", "BREAKOUT")
        elif snap.adx >= 20.0 and snap.is_prime:
            candidates = ("SCALPING", "MICRO_SCALP", "BREAKOUT")
        elif snap.adx < 20.0 and snap.ema50_slope_atr < 0.70:
            candidates = ("MEAN_REVERSION",)
        else:
            return None, f"Transitional chop (ADX={snap.adx:.1f}, HTF={snap.htf_label}, {snap.sess_name}) — standing aside"

        last_reason = "No sub-strategy triggered"
        for name in candidates:
            plugin = get_strategy(name)
            draft, reason = plugin.evaluate(snap, cfg, enforce_session=(name in ("SCALPING", "MICRO_SCALP", "BREAKOUT")))
            if draft is not None:
                return draft, ""
            last_reason = reason
        return None, last_reason
