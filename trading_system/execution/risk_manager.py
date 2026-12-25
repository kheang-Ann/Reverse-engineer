"""Centralized Risk Manager, Circuit Breakers & Closed-Loop Adaptive Guardrails."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

from trading_system.journal.learner import AdaptiveLearner


@dataclass
class RiskDecision:
    allowed: bool
    risk_scale: float = 1.0
    reason: str = ""


class RiskManager:
    """Enforces anti-stacking, anti-hedging, cooldowns, daily drawdown locks, and learned guardrails."""

    def __init__(self, learner: Optional[AdaptiveLearner] = None) -> None:
        self.learner = learner
        self.current_utc_day: Optional[int] = None
        self.day_start_balance: Optional[float] = None
        self.daily_trades_count: int = 0
        self.daily_locked: bool = False
        self.consec_losses: int = 0
        self.cooldown_remaining: int = 0

    def reset_session(self, balance: Optional[float] = None) -> None:
        self.daily_locked = False
        self.consec_losses = 0
        self.cooldown_remaining = 0
        if balance is not None:
            self.day_start_balance = balance

    def on_new_utc_day(self, utc_day: int, balance: float) -> bool:
        """Reset daily counters when UTC day rolls over. Returns True on rollover."""
        if self.current_utc_day != utc_day:
            self.current_utc_day = utc_day
            self.day_start_balance = balance
            self.daily_trades_count = 0
            self.daily_locked = False
            self.consec_losses = 0
            return True
        if self.day_start_balance is None and balance > 0:
            self.day_start_balance = balance
        return False

    def on_new_bar(self) -> None:
        if self.cooldown_remaining > 0:
            self.cooldown_remaining -= 1

    def check_daily_drawdown(self, equity: float, daily_max_loss_pct: float) -> tuple[bool, float, float]:
        """Update and return (newly_locked, day_pnl_usd, day_pnl_pct)."""
        base = self.day_start_balance if (self.day_start_balance and self.day_start_balance > 0) else max(1.0, equity)
        day_pnl = equity - base
        day_pct = (day_pnl / base) * 100.0
        newly_locked = False
        if not self.daily_locked and day_pct <= -daily_max_loss_pct:
            self.daily_locked = True
            newly_locked = True
        return newly_locked, day_pnl, day_pct

    def on_trade_opened(self, cooldown_bars: int) -> None:
        self.daily_trades_count += 1
        self.cooldown_remaining = max(self.cooldown_remaining, cooldown_bars)

    def on_trade_closed(self, outcome: str, cooldown_bars: int, loss_cooldown_bars: int) -> None:
        out = outcome.upper()
        if out == "LOSS":
            self.consec_losses += 1
            self.cooldown_remaining = max(self.cooldown_remaining, loss_cooldown_bars)
        elif out == "WIN":
            self.consec_losses = 0
            self.cooldown_remaining = max(self.cooldown_remaining, cooldown_bars)
        else:
            self.cooldown_remaining = max(self.cooldown_remaining, cooldown_bars)

    def evaluate_entry(
        self,
        *,
        strategy: str,
        side: str,
        utc_hour: int,
        sl_distance_price: float,
        spread_pts: float,
        active_directions: list[str],
        params: dict[str, Any],
        symbol: str = "",
    ) -> RiskDecision:
        if self.daily_locked:
            return RiskDecision(False, 0.0, "Daily max loss circuit breaker active")
        if self.daily_trades_count >= params["max_daily_trades"]:
            return RiskDecision(False, 0.0, f"Max daily trades ({params['max_daily_trades']}) reached")
        if self.consec_losses >= params["max_consec_loss"]:
            return RiskDecision(False, 0.0, f"Consecutive loss pause ({self.consec_losses}/{params['max_consec_loss']})")
        if self.cooldown_remaining > 0:
            return RiskDecision(False, 0.0, f"Cooldown active ({self.cooldown_remaining} bar(s) remaining)")
        if params["max_spread"] > 0 and spread_pts > params["max_spread"]:
            return RiskDecision(False, 0.0, f"Spread {spread_pts:.0f} > max {params['max_spread']:.0f} pts")
        if len(active_directions) >= params["max_trades"]:
            return RiskDecision(False, 0.0, f"Max open trades ({params['max_trades']}) reached")
        if active_directions.count(side) >= params["max_per_dir"]:
            return RiskDecision(False, 0.0, f"Anti-stacking guard ({active_directions.count(side)} {side} already open)")

        opposite = "SHORT" if side == "LONG" else "LONG"
        if params["block_hedging"] and opposite in active_directions:
            return RiskDecision(False, 0.0, f"Anti-hedging guard ({opposite} position currently open)")

        # Closed-loop Adaptive Learner Guardrail
        if self.learner is not None and params.get("adaptive_guard", True):
            ok, scale, note = self.learner.evaluate_trade_guardrail(
                strategy=strategy,
                side=side,
                utc_hour=utc_hour,
                sl_distance_price=sl_distance_price,
                symbol=symbol,
                enabled=True,
            )
            if not ok:
                return RiskDecision(False, 0.0, note)
            return RiskDecision(True, scale, note)

        return RiskDecision(True, 1.0, "")
