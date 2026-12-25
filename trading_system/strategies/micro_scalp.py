"""MICRO_SCALP Strategy Plugin: Fast M1/M5 VWAP + EMA5/13 Momentum Scalp with Time-Stop.

Designed specifically for traders who want faster, higher-frequency scalping than
the standard M5 pullback scalper:
  - Uses fast EMA5 > EMA13 > EMA50 ribbon + Session VWAP side alignment + HTF trend guard
  - Catches quick micro-pullbacks to EMA5/EMA13 with momentum resumption
  - Quick 1:1.6 R:R target, fast Break-Even at 1.05R (+0.15R lock), tight SL [1.0-2.0 ATR]
  - Built-in 20-bar Time-Stop prevents stalled scalps from lingering into reversals
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from trading_system.core.models import MarketSnapshot, StrategyConfig
from trading_system.strategies.base import BaseStrategy, StrategyDraft, register_strategy


@register_strategy
class MicroScalpStrategy(BaseStrategy):
    name = "MICRO_SCALP"
    label = "MICRO SCALP (Fast M1/M5 VWAP+EMA5/13)"
    uses_session_filter = True
    description = (
        "High-Frequency Fast Scalper (M1/M5): Trades quick micro-pullbacks to EMA5/EMA13 on the "
        "right side of Session VWAP & H1 trend during liquid London/NY sessions. Uses quick 1:1.6 R:R "
        "(capped <=1.7R), Spread-Aware BE @ 1.05R (+0.15R lock), SL [1.0-2.0 ATR], and a 20-bar Time-Stop."
    )
    preset = {
        "timeframe": "M5",
        "sl_mode": "SWING_ATR",
        "swing_lookback": 5,
        "atr_buffer": 0.40,
        "min_sl_atr": 1.0,
        "max_sl_atr": 2.0,
        "tp_mode": "RR",
        "rr_ratio": 1.6,
        "max_hold_bars": 20,
        "be_enabled": True,
        "be_trigger_r": 1.05,
        "be_lock_r": 0.15,
        "trail_enabled": False,
        "trail_start_r": 1.2,
        "trail_atr_mult": 0.8,
        "cooldown_bars": 2,
        "loss_cooldown_bars": 5,
        "max_daily_trades": 8,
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
            return None, f"Micro-Scalp waits for London/NY liquidity ({snap.sess_name})"
        if snap.adx < 19.0:
            return None, f"ADX too flat for micro-scalp ({snap.adx:.1f} < 19)"

        e5, e13, e50 = float(snap.ema5[-1]), float(snap.ema13[-1]), float(snap.ema50[-1])
        e13_up = e13 > float(snap.ema13[-3])
        e13_dn = e13 < float(snap.ema13[-3])
        o1, c1 = float(snap.opens[-1]), float(snap.closes[-1])
        l1, h1 = float(snap.lows[-1]), float(snap.highs[-1])
        l2, h2 = float(snap.lows[-2]), float(snap.highs[-2])

        allow_long = cfg.direction in ("BOTH", "LONG_ONLY")
        allow_short = cfg.direction in ("BOTH", "SHORT_ONLY")
        htf_ok_long = (not cfg.require_htf_bias) or (snap.htf_bias == 1)
        htf_ok_short = (not cfg.require_htf_bias) or (snap.htf_bias == -1)

        # Micro-pullback touched EMA5/EMA13 within last 2 bars without stretching far from EMA13
        dist_e13_atr = (c1 - e13) / snap.atr
        long_ribbon = (e5 > e13 > e50) and e13_up and (c1 > snap.vwap) and (snap.pdi > snap.mdi)
        short_ribbon = (e5 < e13 < e50) and e13_dn and (c1 < snap.vwap) and (snap.mdi > snap.pdi)

        long_dip = (min(l1, l2) <= e13 + 0.30 * snap.atr) and (0.0 <= dist_e13_atr <= 1.05)
        short_pop = (max(h1, h2) >= e13 - 0.30 * snap.atr) and (-1.05 <= dist_e13_atr <= 0.0)

        long_snap = (c1 > o1) and (c1 > e5) and (snap.body_ratio >= 0.38) and (snap.close_pos >= 0.62) and (snap.rel_vol >= 0.85)
        short_snap = (c1 < o1) and (c1 < e5) and (snap.body_ratio >= 0.38) and (snap.close_pos <= 0.38) and (snap.rel_vol >= 0.85)

        if allow_long and htf_ok_long and long_ribbon and long_dip and (46.0 <= snap.rsi <= 67.0) and long_snap:
            conf = min(92.0, 68.0 + min(15.0, snap.adx - 19.0) + (5.0 if snap.rel_vol >= 1.2 else 0.0))
            return StrategyDraft(
                signal="LONG",
                strategy_used=self.name,
                confidence=conf,
                reason_context=f"MICRO_SCALP: {snap.htf_label} + AboveVWAP + EMA5/13 Dip + ADX={snap.adx:.0f} [{snap.sess_name}]",
                override_rr=min(cfg.rr_ratio, 1.7),
                max_hold_bars=20,
            ), ""

        if allow_short and htf_ok_short and short_ribbon and short_pop and (33.0 <= snap.rsi <= 54.0) and short_snap:
            conf = min(92.0, 68.0 + min(15.0, snap.adx - 19.0) + (5.0 if snap.rel_vol >= 1.2 else 0.0))
            return StrategyDraft(
                signal="SHORT",
                strategy_used=self.name,
                confidence=conf,
                reason_context=f"MICRO_SCALP: {snap.htf_label} + BelowVWAP + EMA5/13 Pop + ADX={snap.adx:.0f} [{snap.sess_name}]",
                override_rr=min(cfg.rr_ratio, 1.7),
                max_hold_bars=20,
            ), ""

        return None, f"Waiting for fast VWAP+EMA5/13 micro-dip (HTF={snap.htf_label}, dE13={dist_e13_atr:+.2f}ATR)"
