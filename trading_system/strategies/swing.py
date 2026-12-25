"""SWING Strategy Plugin: M15/H1 Multi-Timeframe Structure & Momentum Continuation."""

from __future__ import annotations

from typing import Optional

import numpy as np

from trading_system.core.models import MarketSnapshot, StrategyConfig
from trading_system.strategies.base import BaseStrategy, StrategyDraft, register_strategy


@register_strategy
class SwingStrategy(BaseStrategy):
    name = "SWING"
    label = "SWING (M15/H1 MTF Structure)"
    uses_session_filter = False
    description = (
        "MTF Structure & Momentum Swing (M15/H1 + H1/H4 Bias): Uses fully converged EMA21/50/200 "
        "+ aligned HTF bias + sloping trend + ADX>=20, entering on disciplined pullbacks with volume. "
        "Wider structure SL [1.0-3.0 ATR] targeting 1:2.5 R:R with ATR trailing stop."
    )
    preset = {
        "timeframe": "M15",
        "sl_mode": "SWING_ATR",
        "swing_lookback": 10,
        "atr_buffer": 0.50,
        "min_sl_atr": 1.0,
        "max_sl_atr": 3.0,
        "tp_mode": "RR",
        "rr_ratio": 2.5,
        "max_hold_bars": 0,
        "be_enabled": True,
        "be_trigger_r": 1.25,
        "be_lock_r": 0.15,
        "trail_enabled": True,
        "trail_start_r": 1.6,
        "trail_atr_mult": 1.2,
        "cooldown_bars": 4,
        "loss_cooldown_bars": 8,
        "max_daily_trades": 3,
        "session_filter": False,
        "skip_ny_open_spike": False,
    }

    def evaluate(
        self,
        snap: MarketSnapshot,
        cfg: StrategyConfig,
        *,
        enforce_session: bool = False,
    ) -> tuple[Optional[StrategyDraft], str]:
        if snap.adx < 20.0:
            return None, f"ADX too weak for swing ({snap.adx:.1f} < 20)"

        e21, e50, e200 = float(snap.ema21[-1]), float(snap.ema50[-1]), float(snap.ema200[-1])
        e21_up = e21 > float(snap.ema21[-4])
        e21_dn = e21 < float(snap.ema21[-4])
        o1, c1 = float(snap.opens[-1]), float(snap.closes[-1])
        o2, c2 = float(snap.opens[-2]), float(snap.closes[-2])
        recent_low4 = float(np.min(snap.lows[-4:]))
        recent_high4 = float(np.max(snap.highs[-4:]))

        allow_long = cfg.direction in ("BOTH", "LONG_ONLY")
        allow_short = cfg.direction in ("BOTH", "SHORT_ONLY")
        htf_ok_long = (not cfg.require_htf_bias) or (snap.htf_bias == 1)
        htf_ok_short = (not cfg.require_htf_bias) or (snap.htf_bias == -1)

        long_struct = (e21 > e50) and (c1 > e50) and e21_up and (c1 >= e200 * 0.998)
        short_struct = (e21 < e50) and (c1 < e50) and e21_dn and (c1 <= e200 * 1.002)

        long_pb = (recent_low4 <= e21 + 0.30 * snap.atr) and (snap.dist_ema21_atr <= 1.35)
        short_pb = (recent_high4 >= e21 - 0.30 * snap.atr) and (snap.dist_ema21_atr >= -1.35)

        long_trig = (c1 > o1) and (snap.body_ratio >= 0.42) and (c1 > max(o2, c2)) and (snap.rel_vol >= 0.80)
        short_trig = (c1 < o1) and (snap.body_ratio >= 0.42) and (c1 < min(o2, c2)) and (snap.rel_vol >= 0.80)

        if allow_long and htf_ok_long and long_struct and long_pb and (44.0 <= snap.rsi <= 66.0) and long_trig:
            conf = min(95.0, 68.0 + min(15.0, snap.adx - 20.0) + (10.0 if e50 > e200 else 0.0))
            return StrategyDraft(
                signal="LONG",
                strategy_used=self.name,
                confidence=conf,
                reason_context=f"SWING: {snap.htf_label} + EMA21>50 Pullback + ADX={snap.adx:.0f} + RVOL={snap.rel_vol:.1f}",
            ), ""

        if allow_short and htf_ok_short and short_struct and short_pb and (34.0 <= snap.rsi <= 56.0) and short_trig:
            conf = min(95.0, 68.0 + min(15.0, snap.adx - 20.0) + (10.0 if e50 < e200 else 0.0))
            return StrategyDraft(
                signal="SHORT",
                strategy_used=self.name,
                confidence=conf,
                reason_context=f"SWING: {snap.htf_label} + EMA21<50 Pullback + ADX={snap.adx:.0f} + RVOL={snap.rel_vol:.1f}",
            ), ""

        return None, f"Waiting for MTF swing pullback (HTF={snap.htf_label}, ADX={snap.adx:.1f})"
