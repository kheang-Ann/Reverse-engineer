"""Realistic Paper / Dry-Run Broker Simulator with MFE, MAE, BE, Trail & Time-Stop."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Optional

from trading_system.core.models import SignalResult, TradeTelemetry
from trading_system.core.symbols import format_money
from trading_system.journal.store import append_journal_row, append_telemetry, classify_outcome


class PaperBroker:
    """Simulates live order execution, tick-by-tick BE/Trail/SL/TP/Time-Stop, and telemetry."""

    def __init__(self, initial_balance: float = 10_000.0, currency: str = "USD") -> None:
        self._base_balance = float(initial_balance)
        self.currency = str(currency or "USD").upper()
        self.realized_pnl = 0.0
        self.synced_from_mt5 = False
        self.positions: list[dict[str, Any]] = []
        self._ticket_seq = 900_000

    @property
    def balance(self) -> float:
        return self._base_balance + self.realized_pnl

    @balance.setter
    def balance(self, value: float) -> None:
        self._base_balance = float(value) - self.realized_pnl

    def sync_real_balance(self, real_balance: float, currency: Optional[str] = None) -> None:
        """Anchor paper simulator base balance (and optional currency) to the real MT5 account."""
        self._base_balance = float(real_balance)
        if currency:
            self.currency = str(currency).upper()
        self.synced_from_mt5 = True

    @property
    def floating_pnl(self) -> float:
        return sum(float(p.get("unrealized", 0.0)) for p in self.positions)

    @property
    def equity(self) -> float:
        return self.balance + self.floating_pnl

    @property
    def active_directions(self) -> list[str]:
        return [str(p["direction"]) for p in self.positions]

    def open_position(
        self,
        *,
        symbol: str,
        timeframe: str,
        sig: SignalResult,
        entry: float,
        lots: float,
        risk_usd: float,
        spread_pts: float,
        digits: int,
    ) -> dict[str, Any]:
        self._ticket_seq += 1
        tkt = self._ticket_seq
        now_dt = datetime.now()
        now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")

        pos = {
            "ticket": tkt,
            "open_dt": now_dt,
            "open_time_str": now_str,
            "symbol": symbol,
            "timeframe": timeframe,
            "style": sig.strategy_used,
            "direction": sig.signal,
            "lots": lots,
            "entry": entry,
            "sl": sig.sl_price,
            "init_sl": sig.sl_price,
            "tp": sig.tp_price,
            "init_risk": sig.risk_price,
            "risk_usd": risk_usd,
            "atr": sig.atr,
            "sl_atr_ratio": sig.sl_atr_ratio,
            "max_hold_bars": sig.max_hold_bars,
            "bars_held": 0,
            "mfe_r": 0.0,
            "mae_r": 0.0,
            "be_done": False,
            "trailed": False,
            "unrealized": 0.0,
            "spread_pts": spread_pts,
            "confidence": sig.confidence,
            "diagnostics": dict(sig.diagnostics),
            "context": sig.reason_context,
        }
        self.positions.append(pos)

        append_journal_row({
            "timestamp": now_str,
            "ticket": tkt,
            "symbol": symbol,
            "timeframe": timeframe,
            "style": sig.strategy_used,
            "direction": sig.signal,
            "lots": f"{lots:.2f}",
            "entry_price": f"{entry:.{digits}f}",
            "sl": f"{sig.sl_price:.{digits}f}",
            "tp": f"{sig.tp_price:.{digits}f}",
            "exit_price": "",
            "profit": "",
            "outcome": "OPEN",
            "mode": "DRY",
            "reason_context": sig.reason_context,
        })
        return pos

    def on_new_bar(self) -> None:
        for p in self.positions:
            p["bars_held"] = int(p.get("bars_held", 0)) + 1

    def on_tick(
        self,
        *,
        bid: float,
        ask: float,
        digits: int,
        tick_value: float,
        tick_size: float,
        params: dict[str, Any],
        on_log: Callable[[str, str], None],
        currency: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        """Process live tick across open paper positions. Returns list of closed summaries."""
        spread_price = max(0.0, ask - bid)
        still_open: list[dict[str, Any]] = []
        closed_events: list[dict[str, Any]] = []

        for p in self.positions:
            is_long = p["direction"] == "LONG"
            cur_price = bid if is_long else ask
            diff = (cur_price - p["entry"]) if is_long else (p["entry"] - cur_price)
            init_risk = p["init_risk"]
            cur_r = (diff / init_risk) if init_risk > 0 else 0.0

            # Track MFE / MAE in R-multiples for self-learning engine
            if cur_r > p["mfe_r"]:
                p["mfe_r"] = cur_r
            if cur_r < 0 and abs(cur_r) > p["mae_r"]:
                p["mae_r"] = abs(cur_r)

            pnl_usd = (diff / tick_size) * tick_value * p["lots"] if tick_size > 0 else 0.0
            p["unrealized"] = pnl_usd

            hit_sl = (cur_price <= p["sl"]) if is_long else (cur_price >= p["sl"])
            hit_tp = (cur_price >= p["tp"]) if is_long else (cur_price <= p["tp"])
            hit_time = (p["max_hold_bars"] > 0) and (p["bars_held"] >= p["max_hold_bars"])

            if hit_sl or hit_tp or hit_time:
                if hit_tp:
                    exit_p, exit_reason, tag = p["tp"], "TP_HIT", "[tp]"
                elif hit_sl:
                    exit_p = p["sl"]
                    if p["trailed"]:
                        exit_reason, tag = "TRAIL_HIT", "[trail]"
                    elif p["be_done"]:
                        exit_reason, tag = "BE_HIT", "[be]"
                    else:
                        exit_reason, tag = "SL_HIT", "[sl]"
                else:
                    exit_p, exit_reason, tag = cur_price, "TIME_STOP", "[time]"

                final_diff = (exit_p - p["entry"]) if is_long else (p["entry"] - exit_p)
                final_pnl = (final_diff / tick_size) * tick_value * p["lots"] if tick_size > 0 else 0.0
                final_r = (final_diff / init_risk) if init_risk > 0 else 0.0
                self.realized_pnl += final_pnl
                outcome = classify_outcome(final_pnl, risk_usd=p["risk_usd"])
                close_dt = datetime.now()
                close_str = close_dt.strftime("%Y-%m-%d %H:%M:%S")
                hold_min = max(0.0, (close_dt - p["open_dt"]).total_seconds() / 60.0)

                mistake_tags: list[str] = []
                if outcome == "LOSS" and p["mfe_r"] >= 0.85:
                    mistake_tags.append("MFE_REVERSAL")
                if exit_reason == "TIME_STOP":
                    mistake_tags.append("STALLED_SCALP")
                if outcome == "BE" and p["mfe_r"] >= 1.4:
                    mistake_tags.append("BE_CHOKED_WINNER")

                append_journal_row({
                    "timestamp": close_str,
                    "ticket": p["ticket"],
                    "symbol": p["symbol"],
                    "timeframe": p["timeframe"],
                    "style": p["style"],
                    "direction": "CLOSE_SELL" if is_long else "CLOSE_BUY",
                    "lots": f"{p['lots']:.2f}",
                    "entry_price": f"{p['entry']:.{digits}f}",
                    "sl": f"{p['init_sl']:.{digits}f}",
                    "tp": f"{p['tp']:.{digits}f}",
                    "exit_price": f"{exit_p:.{digits}f}",
                    "profit": f"{final_pnl:.2f}",
                    "outcome": outcome,
                    "mode": "DRY",
                    "reason_context": f"{tag} MFE={p['mfe_r']:.2f}R MAE={p['mae_r']:.2f}R | {p['context']}",
                })

                d = p.get("diagnostics", {})
                append_telemetry(TradeTelemetry(
                    ticket=str(p["ticket"]),
                    timestamp_open=p["open_time_str"],
                    timestamp_close=close_str,
                    symbol=p["symbol"],
                    timeframe=p["timeframe"],
                    strategy=p["style"],
                    side=p["direction"],
                    mode="DRY",
                    lots=p["lots"],
                    entry_price=round(p["entry"], digits),
                    sl_price=round(p["init_sl"], digits),
                    tp_price=round(p["tp"], digits),
                    exit_price=round(exit_p, digits),
                    risk_usd=round(p["risk_usd"], 2),
                    net_pnl_usd=round(final_pnl, 2),
                    r_mult=round(final_r, 2),
                    outcome=outcome,
                    exit_reason=exit_reason,
                    hold_minutes=round(hold_min, 1),
                    mfe_r=round(p["mfe_r"], 2),
                    mae_r=round(p["mae_r"], 2),
                    utc_hour=int(d.get("utc_hour", 0)),
                    session=str(d.get("session", "")),
                    htf_bias=str(d.get("htf_bias", "")),
                    adx=float(d.get("adx", 0.0)),
                    rsi=float(d.get("rsi", 0.0)),
                    atr=float(p["atr"]),
                    sl_atr_ratio=float(p["sl_atr_ratio"]),
                    spread_pts=float(p["spread_pts"]),
                    confidence=float(p["confidence"]),
                    reason_context=p["context"],
                    mistake_tags=mistake_tags,
                ))

                cur = currency or self.currency
                on_log(
                    f"[PAPER CLOSE] #{p['ticket']} {outcome} ({exit_reason}) {format_money(final_pnl, cur, signed=True)} ({final_r:+.2f}R | MFE {p['mfe_r']:.2f}R)",
                    "ORDER" if final_pnl >= 0 else "WARN",
                )
                closed_events.append({"ticket": p["ticket"], "outcome": outcome, "pnl": final_pnl})
                continue

            # Spread-aware Break-Even
            if params["be_enabled"] and not p["be_done"] and cur_r >= params["be_trigger_r"]:
                lock = max(params["be_lock_r"] * init_risk, 1.5 * spread_price)
                new_sl = round((p["entry"] + lock) if is_long else (p["entry"] - lock), digits)
                if (is_long and new_sl > p["sl"]) or ((not is_long) and new_sl < p["sl"]):
                    p["sl"] = new_sl
                    p["be_done"] = True
                    on_log(f"[PAPER BE] #{p['ticket']} moved SL -> {new_sl:.{digits}f} (+{params['be_lock_r']}R lock)", "SIGNAL")

            # ATR Trailing Stop
            if params["trail_enabled"] and cur_r >= params["trail_start_r"]:
                tr_dist = params["trail_atr_mult"] * p["atr"]
                cand_sl = round((cur_price - tr_dist) if is_long else (cur_price + tr_dist), digits)
                if (is_long and cand_sl > p["sl"] and cand_sl < cur_price) or ((not is_long) and cand_sl < p["sl"] and cand_sl > cur_price):
                    p["sl"] = cand_sl
                    p["trailed"] = True

            still_open.append(p)

        self.positions = still_open
        return closed_events

    def close_all(self) -> int:
        cnt = len(self.positions)
        self.positions.clear()
        return cnt
