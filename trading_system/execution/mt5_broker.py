"""Clean MetaTrader 5 Broker Adapter (Isolated MT5 IPC, Auto-UTC, BE/Trail & Telemetry Sync)."""

from __future__ import annotations

import time
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional

from trading_system.core.models import SignalResult, TradeTelemetry
from trading_system.core.symbols import (
    cent_to_major_amount,
    discover_broker_symbols,
    format_money,
    is_cent_account,
    resolve_mt5_symbol,
)
from trading_system.journal.store import (
    append_journal_row,
    append_telemetry,
    classify_outcome,
    load_existing_close_tickets,
)


class MT5Broker:
    """Encapsulates all MetaTrader 5 operations cleanly away from UI and Strategy code."""

    def __init__(self) -> None:
        self.mt5: Any = None
        self.logged_closed_deals: set[str] = load_existing_close_tickets()
        self.position_meta: dict[int, dict[str, Any]] = {}
        self.last_symbol_meta: dict[str, Any] = {}
        self.account_currency: str = "USD"
        self.is_cent: bool = False

    def connect(self) -> None:
        try:
            import MetaTrader5 as mt5  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("MetaTrader5 package not installed. Run: pip install MetaTrader5") from exc
        if not mt5.initialize():
            raise RuntimeError(f"MT5 initialize() failed: {mt5.last_error()}")
        self.mt5 = mt5

    def disconnect(self) -> None:
        if self.mt5 is not None:
            try:
                self.mt5.shutdown()
            finally:
                self.mt5 = None

    def get_account_snapshot(
        self,
        *,
        include_symbols: bool = False,
        account_mode: str = "AUTO",
    ) -> Optional[dict[str, Any]]:
        """Read real MT5 account balance, equity, floating profit, currency, Cent flag, and metadata."""
        if self.mt5 is None:
            return None
        acct = self.mt5.account_info()
        if acct is None:
            return None
        trade_mode = int(getattr(acct, "trade_mode", -1))
        demo_mode = getattr(self.mt5, "ACCOUNT_TRADE_MODE_DEMO", 0)
        contest_mode = getattr(self.mt5, "ACCOUNT_TRADE_MODE_CONTEST", 1)
        real_mode = getattr(self.mt5, "ACCOUNT_TRADE_MODE_REAL", 2)
        if trade_mode == real_mode:
            acct_type = "Real"
        elif trade_mode == demo_mode:
            acct_type = "Demo"
        elif trade_mode == contest_mode:
            acct_type = "Contest"
        else:
            acct_type = "MT5"
        balance = float(getattr(acct, "balance", 0.0))
        equity = float(getattr(acct, "equity", 0.0))
        currency = str(getattr(acct, "currency", "USD") or "USD")
        server = str(getattr(acct, "server", "") or "")
        is_cent = is_cent_account(currency=currency, server=server)
        self.account_currency = currency
        self.is_cent = is_cent

        major_bal = cent_to_major_amount(balance, currency) if is_cent else None
        major_eq = cent_to_major_amount(equity, currency) if is_cent else None
        snap: dict[str, Any] = {
            "balance": balance,
            "equity": equity,
            "profit": float(getattr(acct, "profit", 0.0)),
            "margin_free": float(getattr(acct, "margin_free", 0.0)),
            "currency": currency,
            "is_cent": is_cent,
            "major_currency": major_bal[1] if major_bal else currency,
            "major_balance": major_bal[0] if major_bal else balance,
            "major_equity": major_eq[0] if major_eq else equity,
            "login": int(getattr(acct, "login", 0) or 0),
            "server": server,
            "account_type": acct_type,
        }
        if include_symbols:
            snap["available_symbols"] = list(
                discover_broker_symbols(self.mt5, is_cent=is_cent, account_mode=account_mode)
            )
        return snap

    @classmethod
    def fetch_account_snapshot(
        cls,
        *,
        include_symbols: bool = False,
        account_mode: str = "AUTO",
    ) -> Optional[dict[str, Any]]:
        """One-shot MT5 connect -> fetch real account snapshot -> disconnect."""
        broker = cls()
        try:
            broker.connect()
            return broker.get_account_snapshot(include_symbols=include_symbols, account_mode=account_mode)
        finally:
            broker.disconnect()

    def resolve_symbol(
        self,
        symbol: str,
        *,
        account_mode: str = "AUTO",
        require_tradeable: bool = True,
    ) -> str:
        resolved, meta = resolve_mt5_symbol(
            self.mt5,
            symbol,
            account_mode=account_mode,
            require_tradeable=require_tradeable,
        )
        self.last_symbol_meta = meta
        self.is_cent = bool(meta.get("is_cent", self.is_cent))
        if meta.get("currency"):
            self.account_currency = str(meta["currency"])
        return resolved

    def resolve_timeframe(self, tf_name: str) -> int:
        return {
            "M1": self.mt5.TIMEFRAME_M1,
            "M5": self.mt5.TIMEFRAME_M5,
            "M15": self.mt5.TIMEFRAME_M15,
            "M30": self.mt5.TIMEFRAME_M30,
            "H1": self.mt5.TIMEFRAME_H1,
        }.get(tf_name.upper(), self.mt5.TIMEFRAME_M5)

    def resolve_htf(self, tf_name: str) -> tuple[int, str]:
        if tf_name.upper() in ("M1", "M5", "M15"):
            return self.mt5.TIMEFRAME_H1, "H1"
        return self.mt5.TIMEFRAME_H4, "H4"

    def detect_filling_mode(self, sym_info) -> int:
        fm = getattr(sym_info, "filling_mode", 0)
        if fm & 2:
            return self.mt5.ORDER_FILLING_IOC
        if fm & 1:
            return self.mt5.ORDER_FILLING_FOK
        return self.mt5.ORDER_FILLING_RETURN

    @staticmethod
    def detect_broker_utc_offset(tick_time: int, fallback: int) -> int:
        if tick_time <= 0:
            return fallback
        diff = round((tick_time - time.time()) / 3600.0)
        return int(diff) if -12 <= diff <= 14 else fallback

    def check_live_permissions(self, on_log: Callable[[str, str], None]) -> bool:
        """Verify MT5 terminal and account allow live automated order execution."""
        ok = True
        term = self.mt5.terminal_info()
        acct = self.mt5.account_info()
        if term is not None and not getattr(term, "trade_allowed", True):
            on_log("LIVE SAFETY WARNING: MT5 'Algo Trading' button is OFF. Enable Algo Trading in MetaTrader 5 toolbar.", "ERROR")
            ok = False
        if acct is not None:
            if not getattr(acct, "trade_allowed", True):
                on_log("LIVE SAFETY WARNING: Account trading is disabled (check investor password / broker restrictions).", "ERROR")
                ok = False
            if not getattr(acct, "trade_expert", True):
                on_log("LIVE SAFETY WARNING: Automated EA/API trading is disabled on this MT5 account.", "ERROR")
                ok = False
        return ok

    def get_bot_positions(self, symbol: str, magic: int) -> list[Any]:
        return [p for p in (self.mt5.positions_get(symbol=symbol) or ()) if p.magic == magic]

    def place_order(
        self,
        *,
        symbol: str,
        sym_info,
        timeframe: str,
        sig: SignalResult,
        entry: float,
        lots: float,
        risk_usd: float,
        magic: int,
        on_log: Callable[[str, str], None],
    ) -> Optional[int]:
        # Guard against closed / close-only market mode
        trade_mode = getattr(sym_info, "trade_mode", None)
        disabled_mode = getattr(self.mt5, "SYMBOL_TRADE_MODE_DISABLED", 0)
        closeonly_mode = getattr(self.mt5, "SYMBOL_TRADE_MODE_CLOSEONLY", 3)
        if trade_mode in (disabled_mode, closeonly_mode):
            on_log(f"ORDER BLOCKED ({sig.signal}): Symbol '{symbol}' trade mode is disabled/close-only ({trade_mode}).", "WARN")
            return None

        order_type = self.mt5.ORDER_TYPE_BUY if sig.signal == "LONG" else self.mt5.ORDER_TYPE_SELL

        # Pre-trade real margin check
        acct = self.mt5.account_info()
        acct_cur = str(getattr(acct, "currency", self.account_currency) or self.account_currency) if acct is not None else self.account_currency
        calc_margin_fn = getattr(self.mt5, "order_calc_margin", None)
        if acct is not None and callable(calc_margin_fn):
            req_margin = calc_margin_fn(order_type, symbol, lots, entry)
            free_margin = float(getattr(acct, "margin_free", 0.0))
            if req_margin is not None and req_margin > 0 and free_margin > 0 and req_margin > free_margin * 0.95:
                on_log(
                    f"ORDER BLOCKED ({sig.signal}): Insufficient free margin "
                    f"(need {format_money(req_margin, acct_cur)}, free {format_money(free_margin, acct_cur)}).",
                    "ERROR",
                )
                return None

        req = {
            "action": self.mt5.TRADE_ACTION_DEAL,
            "symbol": symbol,
            "volume": lots,
            "type": order_type,
            "price": entry,
            "sl": sig.sl_price,
            "tp": sig.tp_price,
            "deviation": 20,
            "magic": magic,
            "comment": f"RE3_{sig.strategy_used[:4]}_{sig.signal[:1]}",
            "type_time": self.mt5.ORDER_TIME_GTC,
            "type_filling": self.detect_filling_mode(sym_info),
        }

        # Pre-flight broker validation via order_check before sending real order
        order_check_fn = getattr(self.mt5, "order_check", None)
        if callable(order_check_fn):
            chk = order_check_fn(req)
            if chk is not None and chk.retcode not in (0, self.mt5.TRADE_RETCODE_DONE):
                on_log(f"ORDER CHECK REJECTED ({sig.signal}): retcode={chk.retcode} ({getattr(chk, 'comment', '')})", "ERROR")
                return None

        res = self.mt5.order_send(req)
        if not (res and res.retcode == self.mt5.TRADE_RETCODE_DONE):
            err_detail = f"{res.retcode} ({getattr(res, 'comment', '')})" if res else str(self.mt5.last_error())
            on_log(f"ORDER FAILED ({sig.signal}): {err_detail}", "ERROR")
            return None

        pos_id = int(res.order)
        actual_entry = float(res.price) if getattr(res, "price", 0.0) else entry
        actual_lots = float(res.volume) if getattr(res, "volume", 0.0) else lots
        actual_risk = abs(actual_entry - sig.sl_price) if sig.sl_price > 0 else sig.risk_price
        if actual_risk <= 0:
            actual_risk = sig.risk_price
        actual_sl_atr = (actual_risk / sig.atr) if sig.atr > 0 else sig.sl_atr_ratio

        tick_val = getattr(sym_info, "trade_tick_value_loss", 0.0) or sym_info.trade_tick_value or 1.0
        tick_size = sym_info.trade_tick_size or sym_info.point
        actual_risk_usd = (actual_risk / tick_size) * tick_val * actual_lots if tick_size > 0 else risk_usd

        now_dt = datetime.now()
        now_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
        dig = sym_info.digits

        self.position_meta[pos_id] = {
            "open_dt": now_dt,
            "open_time_str": now_str,
            "timeframe": timeframe,
            "entry": actual_entry,
            "sl": sig.sl_price,
            "tp": sig.tp_price,
            "init_risk": actual_risk,
            "risk_usd": actual_risk_usd,
            "atr": sig.atr,
            "sl_atr_ratio": round(actual_sl_atr, 2),
            "max_hold_bars": sig.max_hold_bars,
            "bars_held": 0,
            "mfe_r": 0.0,
            "mae_r": 0.0,
            "be_done": False,
            "trailed": False,
            "style": sig.strategy_used,
            "side": sig.signal,
            "spread_pts": sym_info.spread,
            "confidence": sig.confidence,
            "diagnostics": dict(sig.diagnostics),
            "context": sig.reason_context,
        }
        append_journal_row({
            "timestamp": now_str,
            "ticket": pos_id,
            "symbol": symbol,
            "timeframe": timeframe,
            "style": sig.strategy_used,
            "direction": sig.signal,
            "lots": f"{actual_lots:.2f}",
            "entry_price": f"{actual_entry:.{dig}f}",
            "sl": f"{sig.sl_price:.{dig}f}",
            "tp": f"{sig.tp_price:.{dig}f}",
            "exit_price": "",
            "profit": "",
            "outcome": "OPEN",
            "mode": "LIVE",
            "reason_context": sig.reason_context,
        })
        on_log(
            f"[LIVE ORDER] #{pos_id} {sig.signal} {symbol} {actual_lots:.2f} @ {actual_entry:.{dig}f} | "
            f"SL={sig.sl_price:.{dig}f} ({actual_sl_atr:.2f}ATR) | TP={sig.tp_price:.{dig}f} | {sig.reason_context}",
            "ORDER",
        )
        return pos_id

    def on_new_bar(self) -> None:
        for meta in self.position_meta.values():
            meta["bars_held"] = int(meta.get("bars_held", 0)) + 1

    def manage_positions(
        self,
        *,
        symbol: str,
        sym_info,
        tick,
        positions: list[Any],
        params: dict[str, Any],
        on_log: Callable[[str, str], None],
    ) -> None:
        spread_price = max(0.0, tick.ask - tick.bid)
        stop_lvl = getattr(sym_info, "trade_stops_level", 0) * sym_info.point
        freeze_lvl = getattr(sym_info, "trade_freeze_level", 0) * sym_info.point
        min_stop_dist = max(stop_lvl, freeze_lvl, spread_price)

        for pos in positions:
            if pos.sl == 0.0:
                continue
            is_buy = (pos.type == self.mt5.POSITION_TYPE_BUY)
            open_price = pos.price_open
            if pos.ticket not in self.position_meta:
                already_be = (pos.sl >= open_price) if is_buy else (pos.sl <= open_price)
                if already_be:
                    rr_est = max(float(params.get("rr_ratio", 2.0)), 1.0)
                    recovered_risk = (abs(pos.tp - open_price) / rr_est) if pos.tp > 0 else 0.0
                else:
                    recovered_risk = abs(open_price - pos.sl)
                self.position_meta[pos.ticket] = {
                    "open_dt": datetime.now(),
                    "open_time_str": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "entry": open_price,
                    "sl": pos.sl,
                    "tp": pos.tp,
                    "init_risk": recovered_risk,
                    "atr": recovered_risk * 0.7,
                    "max_hold_bars": 0,
                    "bars_held": 0,
                    "mfe_r": 0.0,
                    "mae_r": 0.0,
                    "be_done": already_be,
                    "trailed": False,
                    "style": params["style"],
                    "side": "LONG" if is_buy else "SHORT",
                    "context": pos.comment or "",
                }
            meta = self.position_meta[pos.ticket]
            init_risk = meta["init_risk"]
            if init_risk <= 0:
                continue

            cur_price = tick.bid if is_buy else tick.ask
            fav_move = (cur_price - open_price) if is_buy else (open_price - cur_price)
            cur_r = fav_move / init_risk

            # Live MFE / MAE tracking
            if cur_r > meta["mfe_r"]:
                meta["mfe_r"] = cur_r
            if cur_r < 0 and abs(cur_r) > meta["mae_r"]:
                meta["mae_r"] = abs(cur_r)

            # Respect broker freeze level before attempting close/SL modification
            if freeze_lvl > 0:
                near_sl = abs(cur_price - pos.sl) <= freeze_lvl
                near_tp = (pos.tp > 0) and (abs(pos.tp - cur_price) <= freeze_lvl)
                if near_sl or near_tp:
                    continue

            # Time-Stop exit for fast scalping strategies
            if meta.get("max_hold_bars", 0) > 0 and meta.get("bars_held", 0) >= meta["max_hold_bars"]:
                self._close_single_position(pos, sym_info, tick, params["magic"], "RE3_TIME_STOP", on_log)
                continue

            # Spread-aware Break-Even
            if params["be_enabled"] and not meta["be_done"] and cur_r >= params["be_trigger_r"]:
                lock_dist = max(params["be_lock_r"] * init_risk, 1.5 * spread_price)
                new_sl = round((open_price + lock_dist) if is_buy else (open_price - lock_dist), sym_info.digits)
                valid_dist = (cur_price - new_sl >= min_stop_dist) if is_buy else (new_sl - cur_price >= min_stop_dist)
                improves = (new_sl > pos.sl) if is_buy else (new_sl < pos.sl)
                if valid_dist and improves and self._modify_sl(symbol, pos.ticket, new_sl, pos.tp, "BE LOCK", on_log):
                    meta["be_done"] = True

            # ATR Trailing Stop
            if params["trail_enabled"] and cur_r >= params["trail_start_r"] and meta["atr"] > 0:
                tr_dist = max(params["trail_atr_mult"] * meta["atr"], min_stop_dist * 1.2)
                cand_sl = round((cur_price - tr_dist) if is_buy else (cur_price + tr_dist), sym_info.digits)
                step_min = max(0.15 * meta["atr"], 5 * sym_info.point)
                if is_buy and cand_sl > pos.sl + step_min and cand_sl < cur_price - min_stop_dist:
                    if self._modify_sl(symbol, pos.ticket, cand_sl, pos.tp, "ATR TRAIL", on_log):
                        meta["trailed"] = True
                elif (not is_buy) and cand_sl < pos.sl - step_min and cand_sl > cur_price + min_stop_dist:
                    if self._modify_sl(symbol, pos.ticket, cand_sl, pos.tp, "ATR TRAIL", on_log):
                        meta["trailed"] = True

    def _modify_sl(self, symbol: str, ticket: int, new_sl: float, tp: float, label: str, on_log: Callable[[str, str], None]) -> bool:
        res = self.mt5.order_send({"action": self.mt5.TRADE_ACTION_SLTP, "symbol": symbol, "position": ticket, "sl": new_sl, "tp": tp})
        if res and res.retcode == self.mt5.TRADE_RETCODE_DONE:
            on_log(f"Moved SL ({label}) #{ticket} -> {new_sl}", "SIGNAL")
            return True
        on_log(f"SL modify failed ({label}) on #{ticket}: {res.retcode if res else self.mt5.last_error()}", "WARN")
        return False

    def _close_single_position(self, pos, sym_info, tick, magic: int, comment: str, on_log: Callable[[str, str], None]) -> None:
        is_buy = (pos.type == self.mt5.POSITION_TYPE_BUY)
        res = self.mt5.order_send({
            "action": self.mt5.TRADE_ACTION_DEAL,
            "symbol": pos.symbol,
            "volume": pos.volume,
            "type": self.mt5.ORDER_TYPE_SELL if is_buy else self.mt5.ORDER_TYPE_BUY,
            "position": pos.ticket,
            "price": tick.bid if is_buy else tick.ask,
            "deviation": 20,
            "magic": magic,
            "comment": comment,
            "type_time": self.mt5.ORDER_TIME_GTC,
            "type_filling": self.detect_filling_mode(sym_info),
        })
        on_log(f"Closed #{pos.ticket} ({comment}): retcode={res.retcode if res else self.mt5.last_error()}", "WARN")

    def close_all_positions(self, magic: int, on_log: Callable[[str, str], None]) -> int:
        bot_pos = [p for p in (self.mt5.positions_get() or ()) if p.magic == magic]
        if not bot_pos:
            on_log("No open live bot positions to close.", "INFO")
            return 0
        for pos in bot_pos:
            tk_info = self.mt5.symbol_info_tick(pos.symbol)
            s_info = self.mt5.symbol_info(pos.symbol)
            if tk_info and s_info:
                self._close_single_position(pos, s_info, tk_info, magic, "RE3_CLOSE_ALL", on_log)
        return len(bot_pos)

    def sync_closed_deals(
        self,
        *,
        symbol: str,
        params: dict[str, Any],
        on_log: Callable[[str, str], None],
    ) -> list[dict[str, Any]]:
        """Sync newly closed live MT5 deals (7-day window + broker buffer) to CSV & telemetry."""
        now_utc = datetime.now(timezone.utc)
        deals = self.mt5.history_deals_get(now_utc - timedelta(days=7), now_utc + timedelta(days=1)) or ()
        closed_events: list[dict[str, Any]] = []

        for d in deals:
            if d.magic != params["magic"] or d.symbol != symbol or d.entry != self.mt5.DEAL_ENTRY_OUT:
                continue
            tkt_str = str(d.ticket)
            if tkt_str in self.logged_closed_deals:
                continue

            net_profit = float(d.profit) + float(getattr(d, "commission", 0.0)) + float(getattr(d, "swap", 0.0))
            meta = self.position_meta.pop(d.position_id, None)
            risk_usd = meta.get("risk_usd") if meta else None
            outcome = classify_outcome(net_profit, risk_usd=risk_usd)

            now_dt = datetime.now()
            close_str = now_dt.strftime("%Y-%m-%d %H:%M:%S")
            entry_val = float(meta["entry"]) if (meta and meta.get("entry")) else 0.0
            sl_val = float(meta["sl"]) if (meta and meta.get("sl")) else 0.0
            tp_val = float(meta["tp"]) if (meta and meta.get("tp")) else 0.0
            mfe_r = float(meta.get("mfe_r", 0.0)) if meta else 0.0
            mae_r = float(meta.get("mae_r", 0.0)) if meta else 0.0
            r_mult = (net_profit / risk_usd) if (risk_usd and risk_usd > 0) else 0.0

            ctx_parts = [p for p in (d.comment, meta.get("context") if meta else "") if p]
            wrote = append_journal_row({
                "timestamp": close_str,
                "ticket": tkt_str,
                "symbol": d.symbol,
                "timeframe": meta.get("timeframe", params["timeframe"]) if meta else params["timeframe"],
                "style": meta.get("style", params["style"]) if meta else params["style"],
                "direction": "CLOSE_SELL" if d.type == self.mt5.DEAL_TYPE_SELL else "CLOSE_BUY",
                "lots": d.volume,
                "entry_price": f"{entry_val:.5f}" if entry_val else "",
                "sl": f"{sl_val:.5f}" if sl_val else "",
                "tp": f"{tp_val:.5f}" if tp_val else "",
                "exit_price": d.price,
                "profit": f"{net_profit:.2f}",
                "outcome": outcome,
                "mode": "LIVE",
                "reason_context": " | ".join(ctx_parts) or "MT5 closed deal",
            })
            self.logged_closed_deals.add(tkt_str)

            if wrote:
                diag = meta.get("diagnostics", {}) if meta else {}
                hold_min = ((now_dt - meta["open_dt"]).total_seconds() / 60.0) if (meta and meta.get("open_dt")) else 0.0
                exit_reason = "TP_HIT" if "[tp" in (d.comment or "").lower() else ("BE_HIT" if outcome == "BE" else "SL_HIT")
                mistake_tags: list[str] = []
                if outcome == "LOSS" and mfe_r >= 0.85:
                    mistake_tags.append("MFE_REVERSAL")

                append_telemetry(TradeTelemetry(
                    ticket=tkt_str,
                    timestamp_open=meta.get("open_time_str", close_str) if meta else close_str,
                    timestamp_close=close_str,
                    symbol=d.symbol,
                    timeframe=meta.get("timeframe", params["timeframe"]) if meta else params["timeframe"],
                    strategy=meta.get("style", params["style"]) if meta else params["style"],
                    side="LONG" if d.type == self.mt5.DEAL_TYPE_SELL else "SHORT",
                    mode="LIVE",
                    lots=float(d.volume),
                    entry_price=entry_val,
                    sl_price=sl_val,
                    tp_price=tp_val,
                    exit_price=float(d.price),
                    risk_usd=float(risk_usd or 0.0),
                    net_pnl_usd=round(net_profit, 2),
                    r_mult=round(r_mult, 2),
                    outcome=outcome,
                    exit_reason=exit_reason,
                    hold_minutes=round(max(0.0, hold_min), 1),
                    mfe_r=round(mfe_r, 2),
                    mae_r=round(mae_r, 2),
                    utc_hour=int(diag.get("utc_hour", 0)),
                    session=str(diag.get("session", "")),
                    htf_bias=str(diag.get("htf_bias", "")),
                    adx=float(diag.get("adx", 0.0)),
                    rsi=float(diag.get("rsi", 0.0)),
                    atr=float(meta.get("atr", 0.0)) if meta else 0.0,
                    sl_atr_ratio=float(meta.get("sl_atr_ratio", 0.0)) if meta else 0.0,
                    spread_pts=float(meta.get("spread_pts", 0.0)) if meta else 0.0,
                    confidence=float(meta.get("confidence", 0.0)) if meta else 0.0,
                    reason_context=" | ".join(ctx_parts),
                    mistake_tags=mistake_tags,
                ))
                acct = self.mt5.account_info()
                acct_cur = str(getattr(acct, "currency", self.account_currency) or self.account_currency) if acct is not None else self.account_currency
                on_log(
                    f"[CLOSED DEAL] #{tkt_str} {outcome} Net={format_money(net_profit, acct_cur, signed=True)} @ {d.price}",
                    "ORDER" if net_profit >= 0 else "WARN",
                )
                closed_events.append({"ticket": tkt_str, "outcome": outcome, "pnl": net_profit})

        return closed_events
