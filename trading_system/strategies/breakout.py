"""BREAKOUT Strategy Plugin: SMC Structure Breakout (MSS) & Trend-Continuation Stop-Hunt."""

from __future__ import annotations

from typing import Optional

import numpy as np

from trading_system.core.models import MarketSnapshot, StrategyConfig
from trading_system.strategies.base import BaseStrategy, StrategyDraft, register_strategy


@register_strategy
class BreakoutStrategy(BaseStrategy):
    name = "BREAKOUT"
    label = "BREAKOUT (SMC MSS + Trend Sweep)"
    uses_session_filter = False
    description = (
        "SMC Structure Breakout & Trend Sweep: Captures HTF-aligned 10-bar structure breakouts "
        "with clean momentum close & volume, plus trend-continuation stop-hunt sweeps that reclaim "
        "EMA21. Protected by tight 4-bar breakout shelf SL [1.0-2.6 ATR] and ATR trailing stop."
    )
    preset = {
        "timeframe": "M5",
        "sl_mode": "SWING_ATR",
        "swing_lookback": 4,
        "atr_buffer": 0.45,
        "min_sl_atr": 1.0,
        "max_sl_atr": 2.6,
        "tp_mode": "RR",
        "rr_ratio": 2.2,
        "max_hold_bars": 0,
        "be_enabled": True,
        "be_trigger_r": 1.25,
        "be_lock_r": 0.20,
        "trail_enabled": True,
        "trail_start_r": 1.75,
        "trail_atr_mult": 0.85,
        "cooldown_bars": 4,
        "loss_cooldown_bars": 7,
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
        if (cfg.session_filter or enforce_session) and not snap.is_prime:
            return None, f"Breakout requires London/NY liquidity ({snap.sess_name})"
        if snap.adx < 20.0:
            return None, f"ADX too weak for breakout ({snap.adx:.1f} < 20)"

        e21, e50 = float(snap.ema21[-1]), float(snap.ema50[-1])
        e21_up = e21 > float(snap.ema21[-4])
        e21_dn = e21 < float(snap.ema21[-4])
        o1, h1, l1, c1 = float(snap.opens[-1]), float(snap.highs[-1]), float(snap.lows[-1]), float(snap.closes[-1])
        c2 = float(snap.closes[-2])

        allow_long = cfg.direction in ("BOTH", "LONG_ONLY")
        allow_short = cfg.direction in ("BOTH", "SHORT_ONLY")
        htf_ok_long = (not cfg.require_htf_bias) or (snap.htf_bias == 1)
        htf_ok_short = (not cfg.require_htf_bias) or (snap.htf_bias == -1)

        prev_sh10 = float(np.max(snap.highs[-11:-1]))
        prev_sl10 = float(np.min(snap.lows[-11:-1]))
        bull_mss = (
            (c1 > prev_sh10) and (c2 <= prev_sh10) and (c1 > o1)
            and (snap.body_ratio >= 0.42) and (snap.close_pos >= 0.62) and (snap.rel_vol >= 0.90)
            and (e21 > e50) and e21_up and (snap.pdi > snap.mdi) and (48.0 <= snap.rsi <= 76.0)
            and (snap.dist_ema21_atr <= 2.40)
        )
        bear_mss = (
            (c1 < prev_sl10) and (c2 >= prev_sl10) and (c1 < o1)
            and (snap.body_ratio >= 0.42) and (snap.close_pos <= 0.38) and (snap.rel_vol >= 0.90)
            and (e21 < e50) and e21_dn and (snap.mdi > snap.pdi) and (24.0 <= snap.rsi <= 52.0)
            and (snap.dist_ema21_atr >= -2.40)
        )

        prev_sl8 = float(np.min(snap.lows[-10:-1]))
        prev_sh8 = float(np.max(snap.highs[-10:-1]))
        bull_sweep = (
            (l1 < prev_sl8) and (c1 > prev_sl8) and (c1 > e21) and (c1 > o1)
            and (snap.lower_wick_ratio >= 0.26) and (snap.close_pos >= 0.60)
            and (e21 > e50) and e21_up and (45.0 <= snap.rsi <= 68.0)
        )
        bear_sweep = (
            (h1 > prev_sh8) and (c1 < prev_sh8) and (c1 < e21) and (c1 < o1)
            and (snap.upper_wick_ratio >= 0.26) and (snap.close_pos <= 0.40)
            and (e21 < e50) and e21_dn and (32.0 <= snap.rsi <= 55.0)
        )

        if allow_long and (bull_mss or bull_sweep) and htf_ok_long:
            kind = "MSS_Break" if bull_mss else "TrendSweep"
            return StrategyDraft(
                signal="LONG",
                strategy_used=self.name,
                confidence=82.0 if bull_mss else 76.0,
                reason_context=f"SMC_BO: {kind} + {snap.htf_label} + ADX={snap.adx:.0f} + RVOL={snap.rel_vol:.1f} [{snap.sess_name}]",
            ), ""

        if allow_short and (bear_mss or bear_sweep) and htf_ok_short:
            kind = "MSS_Break" if bear_mss else "TrendSweep"
            return StrategyDraft(
                signal="SHORT",
                strategy_used=self.name,
                confidence=82.0 if bear_mss else 76.0,
                reason_context=f"SMC_BO: {kind} + {snap.htf_label} + ADX={snap.adx:.0f} + RVOL={snap.rel_vol:.1f} [{snap.sess_name}]",
            ), ""

        return None, f"No confirmed HTF Structure Breakout or Trend Sweep (HTF={snap.htf_label}, ADX={snap.adx:.0f})"
