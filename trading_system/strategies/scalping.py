"""SCALPING Strategy Plugin: M5 Smart Trend-Pullback + H1 Bias + FVG."""

from __future__ import annotations

from typing import Optional

import numpy as np

from trading_system.core.models import MarketSnapshot, StrategyConfig
from trading_system.strategies.base import BaseStrategy, StrategyDraft, register_strategy


@register_strategy
class ScalpingStrategy(BaseStrategy):
    name = "SCALPING"
    label = "SCALPING (M5 Pullback + H1 Bias)"
    uses_session_filter = True
    description = (
        "Smart Trend-Pullback Scalp (M5 + H1 Bias): Trades WITH H1 trend & EMA9/21/50 stack "
        "strictly after a controlled pullback into EMA21/FVG value zone (never chases spikes). "
        "Guarded by ADX>=20, RSI 44-66/34-56, ATR-clamped SL [0.9-2.2 ATR], active London/NY sessions."
    )
    preset = {
        "timeframe": "M5",
        "sl_mode": "SWING_ATR",
        "swing_lookback": 6,
        "atr_buffer": 0.35,
        "min_sl_atr": 0.9,
        "max_sl_atr": 2.2,
        "tp_mode": "RR",
        "rr_ratio": 2.0,
        "max_hold_bars": 28,
        "be_enabled": True,
        "be_trigger_r": 1.20,
        "be_lock_r": 0.15,
        "trail_enabled": True,
        "trail_start_r": 1.5,
        "trail_atr_mult": 1.0,
        "cooldown_bars": 3,
        "loss_cooldown_bars": 6,
        "max_daily_trades": 6,
        "session_filter": True,
        "skip_ny_open_spike": True,
    }

    def evaluate(
        self,
        snap: MarketSnapshot,
        cfg: StrategyConfig,
        *,
        enforce_session: bool = False,
    ) -> tuple[Optional[StrategyDraft], str]:
        if (cfg.session_filter or enforce_session) and not snap.is_prime:
            return None, f"Outside London/NY prime session ({snap.sess_name})"
        if snap.adx < 20.0:
            return None, f"ADX too weak for scalp ({snap.adx:.1f} < 20)"

        e9, e21, e50 = float(snap.ema9[-1]), float(snap.ema21[-1]), float(snap.ema50[-1])
        o1, c1 = float(snap.opens[-1]), float(snap.closes[-1])
        h2, l2 = float(snap.highs[-2]), float(snap.lows[-2])

        recent_low3 = float(np.min(snap.lows[-3:]))
        recent_high3 = float(np.max(snap.highs[-3:]))
        touched_bull_fvg = snap.bull_fvg_zone is not None and recent_low3 <= snap.bull_fvg_zone[1] and c1 >= snap.bull_fvg_zone[0]
        touched_bear_fvg = snap.bear_fvg_zone is not None and recent_high3 >= snap.bear_fvg_zone[0] and c1 <= snap.bear_fvg_zone[1]

        allow_long = cfg.direction in ("BOTH", "LONG_ONLY")
        allow_short = cfg.direction in ("BOTH", "SHORT_ONLY")
        htf_ok_long = (not cfg.require_htf_bias) or (snap.htf_bias == 1)
        htf_ok_short = (not cfg.require_htf_bias) or (snap.htf_bias == -1)

        e21_up = e21 > float(snap.ema21[-4])
        e21_dn = e21 < float(snap.ema21[-4])
        long_trend = (e9 > e21) and (e21 > e50) and e21_up and (c1 > e50) and (snap.pdi > snap.mdi)
        short_trend = (e9 < e21) and (e21 < e50) and e21_dn and (c1 < e50) and (snap.mdi > snap.pdi)

        long_pb = (recent_low3 <= e21 + 0.35 * snap.atr or touched_bull_fvg) and (snap.dist_ema21_atr <= 1.15)
        short_pb = (recent_high3 >= e21 - 0.35 * snap.atr or touched_bear_fvg) and (snap.dist_ema21_atr >= -1.15)

        long_trig = (c1 > o1) and (c1 > e9) and (snap.body_ratio >= 0.40) and (snap.close_pos >= 0.62) and ((c1 > h2) or (snap.lower_wick_ratio >= 0.22) or touched_bull_fvg)
        short_trig = (c1 < o1) and (c1 < e9) and (snap.body_ratio >= 0.40) and (snap.close_pos <= 0.38) and ((c1 < l2) or (snap.upper_wick_ratio >= 0.22) or touched_bear_fvg)

        if allow_long and htf_ok_long and long_trend and long_pb and (44.0 <= snap.rsi <= 66.0) and long_trig:
            conf = min(95.0, 66.0 + (10.0 if touched_bull_fvg else 0.0) + min(18.0, snap.adx - 20.0))
            tag = "FVG+EMA" if touched_bull_fvg else "EMA21"
            return StrategyDraft(
                signal="LONG",
                strategy_used=self.name,
                confidence=conf,
                reason_context=f"SCALP: {snap.htf_label} + {tag} Pullback + ADX={snap.adx:.0f} + RSI={snap.rsi:.0f} [{snap.sess_name}]",
                max_hold_bars=28,
            ), ""

        if allow_short and htf_ok_short and short_trend and short_pb and (34.0 <= snap.rsi <= 56.0) and short_trig:
            conf = min(95.0, 66.0 + (10.0 if touched_bear_fvg else 0.0) + min(18.0, snap.adx - 20.0))
            tag = "FVG+EMA" if touched_bear_fvg else "EMA21"
            return StrategyDraft(
                signal="SHORT",
                strategy_used=self.name,
                confidence=conf,
                reason_context=f"SCALP: {snap.htf_label} + {tag} Pullback + ADX={snap.adx:.0f} + RSI={snap.rsi:.0f} [{snap.sess_name}]",
                max_hold_bars=28,
            ), ""

        return None, f"No pullback confirmation (HTF={snap.htf_label}, EMA={snap.ema_state}, dEMA={snap.dist_ema21_atr:+.2f}ATR)"
