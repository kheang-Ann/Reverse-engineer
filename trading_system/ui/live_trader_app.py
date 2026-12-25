"""Live Auto-Trader Pro v3 — Lean Modular Coordinator wiring UI Tabs, Brokers, Risk & Learner."""

from __future__ import annotations

import subprocess
import sys
import threading
import time
import tkinter as tk
from datetime import datetime, timezone
from tkinter import messagebox, ttk
from typing import Any, Optional

import matplotlib
matplotlib.use("TkAgg")
import numpy as np

from trading_system.core.config import (
    JOURNAL_PATH,
    LESSONS_PATH,
    PROJECT_ROOT,
    SETTINGS_PATH,
    TELEMETRY_PATH,
    load_json_settings,
    save_json_settings,
)
from trading_system.core.models import StrategyConfig
from trading_system.core.symbols import (
    adapt_symbol_for_mode,
    cent_to_major_amount,
    extract_base_symbol,
    format_money,
    is_cent_account,
    is_index_symbol,
    symbols_for_mode,
)
from trading_system.execution import MT5Broker, PaperBroker, RiskManager
from trading_system.journal import AdaptiveLearner, ensure_journal_file
from trading_system.strategies import (
    calculate_dynamic_lot_size,
    evaluate_bar_signal,
    get_strategy_descriptions,
    get_strategy_presets,
)
from trading_system.ui.tabs import (
    BacktesterTab,
    ConsoleTab,
    JournalTab,
    LearningTab,
    LogTab,
    RiskTab,
)
from trading_system.ui.theme import (
    AMBER,
    BG_CARD,
    BG_ROOT,
    BG_SURFACE,
    BLUE,
    BLUE_BTN,
    BORDER,
    GREEN,
    GREEN_BG,
    PURPLE,
    RED,
    RED_BG,
    SLATE,
    TEXT_MAIN,
    TEXT_MUTED,
    apply_dark_theme,
    create_kpi_card,
)


def _fmt_money(amount: float, currency: str = "USD", signed: bool = False) -> str:
    return format_money(amount, currency=currency, signed=signed)


class LiveTraderApp:
    """Top-level coordinator for the 6-tab Modular Dark-Mode Quant Trading Command Center."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("MT5 Auto-Trader Pro v3  |  Modular Quant & Self-Learning Command Center")
        self.root.geometry("1340x870")
        self.root.minsize(1100, 720)
        apply_dark_theme(self.root)

        # Core decoupled services
        ensure_journal_file(JOURNAL_PATH)
        self.learner = AdaptiveLearner(JOURNAL_PATH, TELEMETRY_PATH, LESSONS_PATH)
        self.risk_mgr = RiskManager(learner=self.learner)
        self.paper_broker = PaperBroker(initial_balance=0.0)
        self.mt5_broker = MT5Broker()

        self.running = False
        self._closed = False
        self._mt5_lock = threading.Lock()
        self._syncing_account = False
        self.last_account_snapshot: Optional[dict[str, Any]] = None
        self.last_real_balance: Optional[float] = None
        self.account_currency: str = "USD"
        self.is_cent_account: bool = False
        self.broker_symbols: tuple[str, ...] = ()
        self.worker_thread: Optional[threading.Thread] = None
        self.close_all_event = threading.Event()
        self.last_bar_time: Optional[int] = None

        self._init_variables()
        self._load_saved_settings()
        self._build_ui()
        self.on_account_mode_changed(log_change=False, adapt_symbol=False)
        self.on_style_selected(log_change=False)
        self.refresh_journal_and_learning()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.root.after(150, lambda: self.refresh_account_balance(silent=True))

    def _init_variables(self) -> None:
        self.account_mode_var = tk.StringVar(value="AUTO")
        self.account_hint_var = tk.StringVar(value="Auto: Cent (-c) & USD (-m/Raw)")
        self.symbol_var = tk.StringVar(value="XAUUSDc")
        self.style_var = tk.StringVar(value="SCALPING")
        self.timeframe_var = tk.StringVar(value="M5")
        self.direction_var = tk.StringVar(value="BOTH")
        self.sizing_mode_var = tk.StringVar(value="RISK_PCT")
        self.risk_pct_var = tk.StringVar(value="0.5")
        self.lot_size_var = tk.StringVar(value="0.05")
        self.dry_run_var = tk.BooleanVar(value=True)

        self.sl_mode_var = tk.StringVar(value="SWING_ATR")
        self.sl_points_var = tk.StringVar(value="6000")
        self.swing_lookback_var = tk.StringVar(value="6")
        self.atr_buffer_var = tk.StringVar(value="0.35")
        self.min_sl_atr_var = tk.StringVar(value="0.9")
        self.max_sl_atr_var = tk.StringVar(value="2.2")
        self.tp_mode_var = tk.StringVar(value="RR")
        self.rr_ratio_var = tk.StringVar(value="2.0")
        self.tp_points_var = tk.StringVar(value="12000")
        self.max_hold_bars_var = tk.StringVar(value="28")

        self.be_enabled_var = tk.BooleanVar(value=True)
        self.be_trigger_r_var = tk.StringVar(value="1.20")
        self.be_lock_r_var = tk.StringVar(value="0.15")
        self.trail_enabled_var = tk.BooleanVar(value=True)
        self.trail_start_r_var = tk.StringVar(value="1.5")
        self.trail_atr_mult_var = tk.StringVar(value="1.0")

        self.max_spread_var = tk.StringVar(value="350")
        self.max_trades_var = tk.StringVar(value="1")
        self.max_per_dir_var = tk.StringVar(value="1")
        self.block_hedging_var = tk.BooleanVar(value=True)
        self.cooldown_bars_var = tk.StringVar(value="3")
        self.loss_cooldown_bars_var = tk.StringVar(value="6")
        self.daily_max_loss_var = tk.StringVar(value="3.0")
        self.max_daily_trades_var = tk.StringVar(value="6")
        self.max_consec_loss_var = tk.StringVar(value="3")
        self.adaptive_guard_var = tk.BooleanVar(value=True)
        self.session_filter_var = tk.BooleanVar(value=True)
        self.skip_ny_spike_var = tk.BooleanVar(value=True)
        self.avoid_rollover_var = tk.BooleanVar(value=True)
        self.require_htf_var = tk.BooleanVar(value=True)
        self.auto_utc_var = tk.BooleanVar(value=True)
        self.utc_offset_var = tk.StringVar(value="0")
        self.magic_var = tk.StringVar(value="20261225")
        self.poll_sec_var = tk.StringVar(value="1.5")

        # KPI & Diagnostics vars
        self.status_var = tk.StringVar(value="STOPPED")
        self.utc_badge_var = tk.StringVar(value="Broker UTC: Auto")
        self.balance_var = tk.StringVar(value="--")
        self.balance_sub_var = tk.StringVar(value="Syncing MT5 Balance...")
        self.equity_var = tk.StringVar(value="--")
        self.floating_sub_var = tk.StringVar(value="Float: --")
        self.daily_pnl_var = tk.StringVar(value="$0.00 (0.00%)")
        self.daily_sub_var = tk.StringVar(value="Trades: 0 / 6 | OK")
        self.price_var = tk.StringVar(value="-- / --")
        self.spread_sub_var = tk.StringVar(value="Spread: -- pts")
        self.open_pos_var = tk.StringVar(value="0")
        self.open_sub_var = tk.StringVar(value="Max 1 | No Stack")
        self.brain_var = tk.StringVar(value="IDLE")
        self.brain_sub_var = tk.StringVar(value="HTF: -- | ADX: -- | RSI: --")
        self.diag_line_var = tk.StringVar(value="Ready. Pick SCALPING, MICRO_SCALP, SWING, BREAKOUT, MEAN_REVERSION, or AUTO_REGIME.")
        self.strategy_desc_var = tk.StringVar(value=get_strategy_descriptions().get("SCALPING", ""))

    def _settings_map(self) -> dict[str, tk.Variable]:
        return {
            "account_mode": self.account_mode_var, "symbol": self.symbol_var, "style": self.style_var,
            "timeframe": self.timeframe_var,
            "direction": self.direction_var, "sizing_mode": self.sizing_mode_var, "risk_pct": self.risk_pct_var,
            "lot_size": self.lot_size_var, "dry_run": self.dry_run_var, "sl_mode": self.sl_mode_var,
            "sl_points": self.sl_points_var, "swing_lookback": self.swing_lookback_var, "atr_buffer": self.atr_buffer_var,
            "min_sl_atr": self.min_sl_atr_var, "max_sl_atr": self.max_sl_atr_var, "tp_mode": self.tp_mode_var,
            "rr_ratio": self.rr_ratio_var, "tp_points": self.tp_points_var, "max_hold_bars": self.max_hold_bars_var,
            "be_enabled": self.be_enabled_var, "be_trigger_r": self.be_trigger_r_var, "be_lock_r": self.be_lock_r_var,
            "trail_enabled": self.trail_enabled_var, "trail_start_r": self.trail_start_r_var, "trail_atr_mult": self.trail_atr_mult_var,
            "max_spread": self.max_spread_var, "max_trades": self.max_trades_var, "max_per_dir": self.max_per_dir_var,
            "block_hedging": self.block_hedging_var, "cooldown_bars": self.cooldown_bars_var,
            "loss_cooldown_bars": self.loss_cooldown_bars_var, "daily_max_loss": self.daily_max_loss_var,
            "max_daily_trades": self.max_daily_trades_var, "max_consec_loss": self.max_consec_loss_var,
            "adaptive_guard": self.adaptive_guard_var, "session_filter": self.session_filter_var,
            "skip_ny_spike": self.skip_ny_spike_var, "avoid_rollover": self.avoid_rollover_var,
            "require_htf": self.require_htf_var, "auto_utc": self.auto_utc_var, "utc_offset": self.utc_offset_var,
            "magic": self.magic_var, "poll_sec": self.poll_sec_var,
        }

    def save_settings(self, notify: bool = True) -> None:
        try:
            save_json_settings({k: v.get() for k, v in self._settings_map().items()}, SETTINGS_PATH)
            if notify:
                self.log(f"Settings saved to {SETTINGS_PATH.name}", "INFO")
        except OSError as exc:
            if notify:
                self.log(f"Failed to save settings: {exc}", "ERROR")

    def _load_saved_settings(self) -> None:
        data = load_json_settings(SETTINGS_PATH)
        smap = self._settings_map()
        for k, val in data.items():
            if k in smap:
                try:
                    smap[k].set(val)
                except Exception:
                    pass

    def _build_ui(self) -> None:
        # Command Bar
        header = tk.Frame(self.root, bg=BG_SURFACE, height=54)
        header.pack(fill=tk.X)
        tk.Frame(self.root, bg=BORDER, height=1).pack(fill=tk.X)

        left = tk.Frame(header, bg=BG_SURFACE)
        left.pack(side=tk.LEFT, padx=14, pady=10)
        tk.Label(left, text="MT5 AUTO-TRADER PRO", bg=BG_SURFACE, fg=TEXT_MAIN, font=("Segoe UI", 13, "bold")).pack(side=tk.LEFT)
        tk.Label(left, text=" v3.0 MODULAR ", bg="#1f3a5f", fg=BLUE, font=("Segoe UI", 8, "bold"), padx=6, pady=2).pack(side=tk.LEFT, padx=(8, 10))
        tk.Label(left, textvariable=self.utc_badge_var, bg=BG_CARD, fg=TEXT_MUTED, font=("Consolas", 8, "bold"), padx=8, pady=3).pack(side=tk.LEFT)

        right = tk.Frame(header, bg=BG_SURFACE)
        right.pack(side=tk.RIGHT, padx=14, pady=10)
        ttk.Button(right, text="Sync MT5", command=lambda: self.refresh_account_balance(silent=False)).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(right, text="Open Rule Miner", command=self._launch_miner).pack(side=tk.LEFT, padx=(0, 10))
        self.status_lbl = tk.Label(right, textvariable=self.status_var, font=("Segoe UI", 9, "bold"), fg="#ffffff", bg=SLATE, padx=14, pady=4)
        self.status_lbl.pack(side=tk.LEFT)

        # KPI Strip
        kpi_bar = tk.Frame(self.root, bg=BG_ROOT)
        kpi_bar.pack(fill=tk.X, padx=12, pady=(10, 6))
        for i in range(6):
            kpi_bar.columnconfigure(i, weight=1, uniform="kpi")

        c0, _ = create_kpi_card(kpi_bar, "Balance", self.balance_var, accent=BLUE, sub_var=self.balance_sub_var)
        c1, self.eq_val_lbl = create_kpi_card(kpi_bar, "Equity", self.equity_var, accent=GREEN, sub_var=self.floating_sub_var)
        c2, self.day_val_lbl = create_kpi_card(kpi_bar, "Daily P&L", self.daily_pnl_var, accent=AMBER, sub_var=self.daily_sub_var)
        c3, _ = create_kpi_card(kpi_bar, "Bid / Ask", self.price_var, accent=PURPLE, sub_var=self.spread_sub_var)
        c4, _ = create_kpi_card(kpi_bar, "Open Positions", self.open_pos_var, accent=BLUE, sub_var=self.open_sub_var)
        c5, _ = create_kpi_card(kpi_bar, "Market Brain", self.brain_var, accent=GREEN, sub_var=self.brain_sub_var)
        for idx, card in enumerate((c0, c1, c2, c3, c4, c5)):
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0))

        # Modular Tabs
        self.notebook = ttk.Notebook(self.root)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=12, pady=(4, 10))

        self.console_tab = ConsoleTab(self.notebook, self)
        self.risk_tab = RiskTab(self.notebook, self)
        self.backtester_tab = BacktesterTab(self.notebook, self)
        self.journal_tab = JournalTab(self.notebook, self)
        self.learning_tab = LearningTab(self.notebook, self)
        self.log_tab = LogTab(self.notebook)

        self.notebook.add(self.console_tab, text="  Trading Console  ")
        self.notebook.add(self.risk_tab, text="  Risk & Protection  ")
        self.notebook.add(self.backtester_tab, text="  Strategy Backtester  ")
        self.notebook.add(self.journal_tab, text="  Trade Journal  ")
        self.notebook.add(self.learning_tab, text="  AI Mistake Learner  ")
        self.notebook.add(self.log_tab, text="  Execution Log  ")

        self.log("MT5 Auto-Trader Pro v3 initialized (Modular Plugin Engine + Closed-Loop Mistake Learner).", "INFO")
        self.log(f"Loaded {len(self.mt5_broker.logged_closed_deals)} existing closed tickets for duplicate protection.", "INFO")

    # ------------------------------------------------------------------
    # Actions & Synchronization
    # ------------------------------------------------------------------
    def _safe_ui(self, fn) -> None:
        if self._closed:
            return
        try:
            self.root.after(0, fn)
        except tk.TclError:
            pass

    def log(self, msg: str, tag: str = "INFO") -> None:
        self._safe_ui(lambda m=msg, t=tag: self.log_tab.append(m, t))

    def set_status(self, text: str, color: str) -> None:
        self._safe_ui(lambda: (self.status_var.set(text), self.status_lbl.configure(bg=color)))

    def _apply_account_snapshot(self, snap: dict[str, Any]) -> None:
        prev_login = self.last_account_snapshot.get("login") if self.last_account_snapshot else None
        prev_cur = self.account_currency
        self.last_account_snapshot = dict(snap)
        self.last_real_balance = float(snap["balance"])
        self.account_currency = str(snap.get("currency", "USD") or "USD")
        self.is_cent_account = bool(
            snap.get(
                "is_cent",
                is_cent_account(currency=self.account_currency, server=str(snap.get("server", "") or "")),
            )
        )
        if "available_symbols" in snap:
            self.broker_symbols = tuple(str(s) for s in (snap.get("available_symbols") or ()) if str(s).strip())
        elif prev_login != snap.get("login") or prev_cur != self.account_currency:
            self.broker_symbols = ()
        self.paper_broker.sync_real_balance(self.last_real_balance, currency=self.account_currency)

    def _update_account_hint(self) -> None:
        mode = (self.account_mode_var.get() or "AUTO").upper()
        if mode == "EXNESS_CENT":
            self.account_hint_var.set("Exness Cent (USC · -c suffix)")
        elif mode == "EXNESS_STD":
            self.account_hint_var.set("Exness Standard (USD · -m suffix)")
        elif mode == "USD_RAW":
            self.account_hint_var.set("USD Pro / Raw / Zero (no suffix)")
        elif self.last_account_snapshot is not None:
            if self.is_cent_account:
                self.account_hint_var.set(f"Auto: Cent ({self.account_currency} · -c)")
            else:
                has_m = any(extract_base_symbol(s)[1] == "m" for s in self.broker_symbols)
                tag = "-m" if has_m else "Raw"
                self.account_hint_var.set(f"Auto: {self.account_currency} ({tag})")
        else:
            self.account_hint_var.set("Auto: Cent (-c) & USD (-m/Raw)")

    def _pick_matching_broker_symbol(self, current_symbol: str, candidates: tuple[str, ...]) -> Optional[str]:
        cur_base, _ = extract_base_symbol(current_symbol)
        if not cur_base:
            return None
        for cand in candidates:
            cand_base, _ = extract_base_symbol(cand)
            if cand_base == cur_base:
                return cand
        return None

    def on_account_mode_changed(self, log_change: bool = True, adapt_symbol: bool = True) -> None:
        mode = (self.account_mode_var.get() or "AUTO").upper()
        connected_cent = self.is_cent_account if self.last_account_snapshot is not None else None
        syms = symbols_for_mode(
            mode,
            is_cent=connected_cent,
            broker_symbols=self.broker_symbols if mode == "AUTO" else None,
        )
        if hasattr(self, "console_tab") and hasattr(self.console_tab, "symbol_cb"):
            self.console_tab.symbol_cb.configure(values=syms)

        self._update_account_hint()

        if not adapt_symbol:
            return

        cur_sym = self.symbol_var.get().strip()
        if not cur_sym:
            if syms:
                self.symbol_var.set(syms[0])
            return

        want_cent = (mode == "EXNESS_CENT") or (mode == "AUTO" and connected_cent is True)
        if want_cent and is_index_symbol(cur_sym):
            fallback = syms[0] if syms else "XAUUSDc"
            self.symbol_var.set(fallback)
            if log_change:
                self.log(
                    f"'{cur_sym}' is an index (unavailable on Exness Standard Cent) — switched symbol to '{fallback}'.",
                    "WARN",
                )
            return

        if mode == "AUTO" and connected_cent is None:
            return

        matched = self._pick_matching_broker_symbol(cur_sym, syms)
        if matched:
            new_sym = matched
        else:
            new_sym = adapt_symbol_for_mode(cur_sym, mode, is_cent=connected_cent)

        if new_sym and new_sym != cur_sym:
            self.symbol_var.set(new_sym)
            if log_change:
                self.log(f"Account mode [{mode}]: adapted symbol '{cur_sym}' -> '{new_sym}'.", "INFO")

    def _sync_ui_for_connected_account(self, log_adaptation: bool = True) -> None:
        self._render_idle_account_snapshot()
        mode = (self.account_mode_var.get() or "AUTO").upper()
        self.on_account_mode_changed(log_change=log_adaptation, adapt_symbol=(mode == "AUTO"))

    def _format_balance_subtitle(self, dry_run: bool, snap: Optional[dict[str, Any]]) -> str:
        if snap is None:
            return "Paper (MT5 Not Connected)" if dry_run else "MT5 Not Connected"
        acct_type = snap.get("account_type", "MT5")
        login = snap.get("login", 0)
        acct_tag = f"MT5 {acct_type} #{login}" if login else f"MT5 {acct_type}"
        cur = self.account_currency
        is_cent = bool(snap.get("is_cent", self.is_cent_account))
        major_note = ""
        if is_cent:
            major = cent_to_major_amount(float(snap["balance"]), cur)
            if major is not None:
                major_note = f"Cent ≈ {_fmt_money(major[0], major[1])}"
            else:
                major_note = "Cent"
        if dry_run:
            sim_pnl = self.paper_broker.realized_pnl
            if abs(sim_pnl) >= 0.005:
                return f"Real {_fmt_money(snap['balance'], cur)} | Sim {_fmt_money(sim_pnl, cur, signed=True)}"
            return f"{acct_tag} (Paper · {major_note})" if major_note else f"{acct_tag} (Paper)"
        return f"Live {acct_tag} ({major_note})" if major_note else f"Live {acct_tag}"

    def _render_idle_account_snapshot(self) -> None:
        snap = self.last_account_snapshot
        if snap is None:
            return
        dry_run = bool(self.dry_run_var.get())
        cur = self.account_currency
        if dry_run and (self.paper_broker.positions or abs(self.paper_broker.realized_pnl) >= 0.005):
            bal = self.paper_broker.balance
            eq = self.paper_broker.equity
        else:
            bal = float(snap["balance"])
            eq = float(snap["equity"])
        fp = eq - bal
        self.balance_var.set(_fmt_money(bal, cur))
        self.balance_sub_var.set(self._format_balance_subtitle(dry_run, snap))
        self.equity_var.set(_fmt_money(eq, cur))
        self.eq_val_lbl.configure(fg=GREEN if fp >= 0 else RED)
        self.floating_sub_var.set(f"Float: {_fmt_money(fp, cur, signed=True)}")
        if self.risk_mgr.daily_trades_count == 0:
            self.daily_pnl_var.set(f"{_fmt_money(0.0, cur)} (0.00%)")

    def on_dry_run_toggled(self) -> None:
        if not self.running:
            self._render_idle_account_snapshot()

    def refresh_account_balance(self, silent: bool = False) -> None:
        """Fetch real MT5 account balance/equity in a background thread when the bot is stopped."""
        if self._closed or self.running or self._syncing_account:
            return
        self._syncing_account = True

        def worker() -> None:
            acquired = self._mt5_lock.acquire(blocking=False)
            if not acquired:
                self._syncing_account = False
                return
            try:
                mode = (self.account_mode_var.get() or "AUTO").upper()
                snap = MT5Broker.fetch_account_snapshot(include_symbols=True, account_mode=mode)
                if snap is not None:
                    self._apply_account_snapshot(snap)
                    self._safe_ui(lambda: self._sync_ui_for_connected_account(log_adaptation=True))
                    cur = self.account_currency
                    acct_tag = f"{snap.get('account_type', 'MT5')} #{snap.get('login', 0)}" if snap.get("login") else "MT5"
                    cent_note = ""
                    if self.is_cent_account:
                        major = cent_to_major_amount(float(snap["balance"]), cur)
                        cent_note = f" [Exness Cent ≈ {_fmt_money(major[0], major[1])}]" if major else " [Cent Account]"
                    self.log(
                        f"Synced real {acct_tag} balance: {_fmt_money(snap['balance'], cur)}{cent_note} "
                        f"(Equity: {_fmt_money(snap['equity'], cur)}).",
                        "INFO",
                    )
                else:
                    self._safe_ui(lambda: self.balance_sub_var.set("MT5 Account Unavailable"))
                    if not silent:
                        self.log("MT5 connected, but account_info() returned no account.", "WARN")
            except Exception as exc:
                self._safe_ui(lambda: self.balance_sub_var.set("MT5 Not Connected"))
                if not silent:
                    self.log(f"MT5 balance sync failed: {exc}", "WARN")
            finally:
                self._mt5_lock.release()
                self._syncing_account = False

        threading.Thread(target=worker, daemon=True).start()

    def on_style_selected(self, log_change: bool = True) -> None:
        st = self.style_var.get()
        self.strategy_desc_var.set(get_strategy_descriptions().get(st, ""))
        if log_change:
            self.log(f"Selected strategy plugin: {st}", "INFO")

    def apply_preset(self, style_name: str) -> None:
        p = get_strategy_presets().get(style_name)
        if not p:
            return
        self.style_var.set(style_name)
        self.timeframe_var.set(str(p["timeframe"]))
        self.sl_mode_var.set(str(p["sl_mode"]))
        self.swing_lookback_var.set(str(p["swing_lookback"]))
        self.atr_buffer_var.set(str(p["atr_buffer"]))
        self.min_sl_atr_var.set(str(p["min_sl_atr"]))
        self.max_sl_atr_var.set(str(p["max_sl_atr"]))
        self.tp_mode_var.set(str(p["tp_mode"]))
        self.rr_ratio_var.set(str(p["rr_ratio"]))
        self.max_hold_bars_var.set(str(p.get("max_hold_bars", 0)))
        self.be_enabled_var.set(bool(p["be_enabled"]))
        self.be_trigger_r_var.set(str(p["be_trigger_r"]))
        self.be_lock_r_var.set(str(p["be_lock_r"]))
        self.trail_enabled_var.set(bool(p["trail_enabled"]))
        self.trail_start_r_var.set(str(p["trail_start_r"]))
        self.trail_atr_mult_var.set(str(p["trail_atr_mult"]))
        self.cooldown_bars_var.set(str(p["cooldown_bars"]))
        self.loss_cooldown_bars_var.set(str(p["loss_cooldown_bars"]))
        self.max_daily_trades_var.set(str(p["max_daily_trades"]))
        self.session_filter_var.set(bool(p["session_filter"]))
        self.skip_ny_spike_var.set(bool(p["skip_ny_open_spike"]))
        self.on_style_selected(log_change=False)
        self.log(f"Applied {style_name} preset ({p['timeframe']}, RR 1:{p['rr_ratio']}, MaxHold={p.get('max_hold_bars', 0)} bars).", "SIGNAL")

    def refresh_journal_and_learning(self) -> None:
        guardrails, analysis = self.learner.learn_from_history(save=True)
        self.journal_tab.refresh(analysis)
        self.learning_tab.refresh(guardrails)

    def _launch_miner(self) -> None:
        script = PROJECT_ROOT / "gui.py"
        if script.exists():
            subprocess.Popen([sys.executable, str(script)])
            self.log("Launched Strategy Reverse-Engineer GUI.", "INFO")

    def parse_settings(self) -> dict[str, Any]:
        return {
            "account_mode": (self.account_mode_var.get() or "AUTO").strip().upper(),
            "symbol": self.symbol_var.get().strip(),
            "style": self.style_var.get(),
            "timeframe": self.timeframe_var.get(),
            "direction": self.direction_var.get(),
            "sizing_mode": self.sizing_mode_var.get(),
            "risk_pct": max(0.05, float(self.risk_pct_var.get())),
            "lot_size": max(0.01, float(self.lot_size_var.get())),
            "sl_mode": self.sl_mode_var.get(),
            "sl_points": float(self.sl_points_var.get()),
            "swing_lookback": max(2, int(self.swing_lookback_var.get())),
            "atr_buffer": float(self.atr_buffer_var.get()),
            "min_sl_atr": max(0.3, float(self.min_sl_atr_var.get())),
            "max_sl_atr": max(0.8, float(self.max_sl_atr_var.get())),
            "tp_mode": self.tp_mode_var.get(),
            "rr_ratio": max(0.5, float(self.rr_ratio_var.get())),
            "tp_points": float(self.tp_points_var.get()),
            "max_hold_bars": max(0, int(self.max_hold_bars_var.get())),
            "be_enabled": bool(self.be_enabled_var.get()),
            "be_trigger_r": float(self.be_trigger_r_var.get()),
            "be_lock_r": float(self.be_lock_r_var.get()),
            "trail_enabled": bool(self.trail_enabled_var.get()),
            "trail_start_r": float(self.trail_start_r_var.get()),
            "trail_atr_mult": float(self.trail_atr_mult_var.get()),
            "max_spread": float(self.max_spread_var.get()),
            "max_trades": max(1, int(self.max_trades_var.get())),
            "max_per_dir": max(1, int(self.max_per_dir_var.get())),
            "block_hedging": bool(self.block_hedging_var.get()),
            "cooldown_bars": max(0, int(self.cooldown_bars_var.get())),
            "loss_cooldown_bars": max(0, int(self.loss_cooldown_bars_var.get())),
            "daily_max_loss": max(0.5, float(self.daily_max_loss_var.get())),
            "max_daily_trades": max(1, int(self.max_daily_trades_var.get())),
            "max_consec_loss": max(1, int(self.max_consec_loss_var.get())),
            "adaptive_guard": bool(self.adaptive_guard_var.get()),
            "session_filter": bool(self.session_filter_var.get()),
            "skip_ny_spike": bool(self.skip_ny_spike_var.get()),
            "avoid_rollover": bool(self.avoid_rollover_var.get()),
            "require_htf": bool(self.require_htf_var.get()),
            "auto_utc": bool(self.auto_utc_var.get()),
            "utc_offset": int(self.utc_offset_var.get()),
            "magic": int(self.magic_var.get()),
            "poll_sec": max(0.5, float(self.poll_sec_var.get())),
            "dry_run": bool(self.dry_run_var.get()),
        }

    # ------------------------------------------------------------------
    # Start / Stop / Close-All
    # ------------------------------------------------------------------
    def start_bot(self) -> None:
        try:
            params = self.parse_settings()
        except ValueError:
            messagebox.showerror("Invalid Input", "Verify all numeric fields contain valid numbers.")
            return
        if params["min_sl_atr"] >= params["max_sl_atr"]:
            messagebox.showerror("Invalid SL Bounds", "Min SL (xATR) must be strictly less than Max SL (xATR).")
            return
        if not params["dry_run"]:
            if not messagebox.askyesno(
                "Confirm LIVE Trading",
                f"Dry-Run is OFF — REAL MT5 orders will be placed!\n\n"
                f"  Symbol: {params['symbol']} ({params['timeframe']})\n"
                f"  Strategy: {params['style']} | Dir: {params['direction']}\n"
                f"  Daily Max Loss Lock: -{params['daily_max_loss']}%\n"
                f"  Adaptive Learning Guard: {'ON' if params['adaptive_guard'] else 'OFF'}\n\nProceed?",
            ):
                return

        self.save_settings(notify=False)
        self.running = True
        self.close_all_event.clear()
        self.last_bar_time = None
        self.risk_mgr.reset_session()
        if self.risk_mgr.daily_trades_count == 0:
            self.risk_mgr.day_start_balance = None
        self.console_tab.start_btn.configure(state=tk.DISABLED)
        self.console_tab.stop_btn.configure(state=tk.NORMAL)
        self.set_status("RUNNING (PAPER)" if params["dry_run"] else "RUNNING (LIVE)", BLUE_BTN if params["dry_run"] else GREEN_BG)
        self.log(f"Starting [{params['style']}] on {params['symbol']} {params['timeframe']} | DryRun={params['dry_run']} | AdaptiveGuard={params['adaptive_guard']}", "ORDER")

        self.worker_thread = threading.Thread(target=self._trading_loop, args=(params,), daemon=True)
        self.worker_thread.start()

    def stop_bot(self) -> None:
        self.running = False
        self.set_status("STOPPING...", "#9e6a03")
        self.log("Stop requested...", "WARN")

    def close_all_positions(self) -> None:
        if self.dry_run_var.get() and self.paper_broker.positions:
            cnt = self.paper_broker.close_all()
            self.log(f"Closed {cnt} paper position(s).", "WARN")
            for item in self.console_tab.pos_tree.get_children():
                self.console_tab.pos_tree.delete(item)
            return

        if self.running:
            self.close_all_event.set()
            self.log("Queued thread-safe Close-All inside active MT5 session...", "WARN")
            return

        try:
            params = self.parse_settings()
        except ValueError as exc:
            messagebox.showerror("Invalid Settings", str(exc))
            return

        def worker() -> None:
            with self._mt5_lock:
                broker = MT5Broker()
                try:
                    broker.connect()
                    broker.close_all_positions(params["magic"], self.log)
                except Exception as exc:
                    self.log(f"Close-All error: {exc}", "ERROR")
                finally:
                    broker.disconnect()

        threading.Thread(target=worker, daemon=True).start()

    def _on_close(self) -> None:
        self._closed = True
        self.running = False
        self.save_settings(notify=False)
        self.root.destroy()

    def _reset_buttons(self) -> None:
        self.running = False
        self.console_tab.start_btn.configure(state=tk.NORMAL)
        self.console_tab.stop_btn.configure(state=tk.DISABLED)
        self.set_status("STOPPED", SLATE)

    # ------------------------------------------------------------------
    # Background Engine Loop (Delegates to MT5Broker, PaperBroker & RiskManager)
    # ------------------------------------------------------------------
    def _trading_loop(self, params: dict[str, Any]) -> None:
        with self._mt5_lock:
            try:
                self.mt5_broker.connect()
                if not params["dry_run"]:
                    self.mt5_broker.check_live_permissions(self.log)
                init_snap = self.mt5_broker.get_account_snapshot(
                    include_symbols=True,
                    account_mode=params["account_mode"],
                )
                if init_snap is not None:
                    self._apply_account_snapshot(init_snap)
                    self._safe_ui(lambda: self._sync_ui_for_connected_account(log_adaptation=False))
                symbol = self.mt5_broker.resolve_symbol(
                    params["symbol"],
                    account_mode=params["account_mode"],
                    require_tradeable=not params["dry_run"],
                )
                if symbol != params["symbol"]:
                    acct_kind = f"Cent ({self.account_currency})" if self.is_cent_account else self.account_currency
                    self.log(f"Auto-resolved symbol '{params['symbol']}' -> '{symbol}' for {acct_kind} account.", "SIGNAL")
                    self._safe_ui(lambda s=symbol: self.symbol_var.set(s))
                tf = self.mt5_broker.resolve_timeframe(params["timeframe"])
                htf, htf_name = self.mt5_broker.resolve_htf(params["timeframe"])
                init_sym_info = self.mt5_broker.mt5.symbol_info(symbol)
                spec_tag = ""
                if init_sym_info is not None:
                    spec_tag = (
                        f" | Digits={getattr(init_sym_info, 'digits', '?')} "
                        f"MinLot={getattr(init_sym_info, 'volume_min', '?')} "
                        f"Spread={getattr(init_sym_info, 'spread', '?')}pts"
                    )
                if init_snap is not None:
                    cent_note = ""
                    if self.is_cent_account:
                        major = cent_to_major_amount(float(init_snap["balance"]), self.account_currency)
                        cent_note = f" (~{_fmt_money(major[0], major[1])})" if major else " (Cent)"
                    self.log(
                        f"Connected to MT5 | {symbol}{spec_tag} | LTF={params['timeframe']} | HTF={htf_name} | "
                        f"Balance={_fmt_money(init_snap['balance'], self.account_currency)}{cent_note}",
                        "ORDER",
                    )
                else:
                    self.log(f"Connected to MT5 | {symbol}{spec_tag} | LTF={params['timeframe']} | HTF={htf_name}", "ORDER")

                while self.running:
                    mt5 = self.mt5_broker.mt5
                    acct = mt5.account_info()
                    snap = self.mt5_broker.get_account_snapshot()
                    if snap is not None:
                        self._apply_account_snapshot(snap)
                    tick = mt5.symbol_info_tick(symbol)
                    sym_info = mt5.symbol_info(symbol)

                    if self.close_all_event.is_set():
                        self.close_all_event.clear()
                        self.mt5_broker.close_all_positions(params["magic"], self.log)

                    utc_day = int(datetime.now(timezone.utc).timestamp() // 86400)
                    if params["dry_run"]:
                        cur_bal = self.paper_broker.balance
                    elif snap is not None:
                        cur_bal = snap["balance"]
                    elif self.last_real_balance is not None:
                        cur_bal = self.last_real_balance
                    else:
                        cur_bal = 0.0
                    if cur_bal > 0:
                        self.risk_mgr.on_new_utc_day(utc_day, cur_bal)

                    eff_utc = params["utc_offset"]
                    if params["auto_utc"] and tick and tick.time > 0:
                        eff_utc = MT5Broker.detect_broker_utc_offset(int(tick.time), params["utc_offset"])
                    self._safe_ui(lambda lbl=f"Broker UTC{eff_utc:+d} ({'Auto' if params['auto_utc'] else 'Manual'})": self.utc_badge_var.set(lbl))

                    live_positions = self.mt5_broker.get_bot_positions(symbol, params["magic"])

                    # Tick-level Paper or Live Position Management
                    closed_any = False
                    if params["dry_run"] and self.paper_broker.positions and tick and sym_info:
                        evts = self.paper_broker.on_tick(
                            bid=tick.bid, ask=tick.ask, digits=sym_info.digits,
                            tick_value=sym_info.trade_tick_value or 1.0,
                            tick_size=sym_info.trade_tick_size or sym_info.point,
                            params=params, on_log=self.log, currency=self.account_currency,
                        )
                        for e in evts:
                            self.risk_mgr.on_trade_closed(e["outcome"], params["cooldown_bars"], params["loss_cooldown_bars"])
                            closed_any = True
                    elif not params["dry_run"]:
                        if live_positions and tick and sym_info:
                            self.mt5_broker.manage_positions(symbol=symbol, sym_info=sym_info, tick=tick, positions=live_positions, params=params, on_log=self.log)
                        evts = self.mt5_broker.sync_closed_deals(symbol=symbol, params=params, on_log=self.log)
                        for e in evts:
                            self.risk_mgr.on_trade_closed(e["outcome"], params["cooldown_bars"], params["loss_cooldown_bars"])
                            closed_any = True

                    if closed_any:
                        self._safe_ui(self.refresh_journal_and_learning)

                    # KPI & Open Positions UI refresh
                    if snap and tick and sym_info:
                        disp_bal = self.paper_broker.balance if params["dry_run"] else snap["balance"]
                        disp_eq = self.paper_broker.equity if params["dry_run"] else snap["equity"]
                        fp = disp_eq - disp_bal
                        newly_locked, day_pnl, day_pct = self.risk_mgr.check_daily_drawdown(disp_eq, params["daily_max_loss"])
                        if newly_locked:
                            self.set_status("DAILY LOSS LOCK", RED_BG)
                            self.log(f"CIRCUIT BREAKER: Daily P&L {day_pct:.2f}% <= -{params['daily_max_loss']:.1f}%. Locked until next UTC day.", "ERROR")

                        oc = len(self.paper_broker.positions) if params["dry_run"] else len(live_positions)
                        snap_copy = dict(snap)
                        self._safe_ui(lambda b=disp_bal, e=disp_eq, fl=fp, dp=day_pnl, dpct=day_pct, bid=tick.bid, ask=tick.ask, sp=sym_info.spread, dig=sym_info.digits, c=oc, sc=snap_copy: self._update_kpis(b, e, fl, dp, dpct, bid, ask, sp, dig, c, params, sc))
                        self._update_positions_table(live_positions, sym_info, params["dry_run"])

                    # Bar-Close Signal Evaluation
                    rates = mt5.copy_rates_from_pos(symbol, tf, 0, 300)
                    if rates is not None and len(rates) >= 80:
                        cur_bar_time = int(rates[-1]["time"])
                        if self.last_bar_time is None:
                            self.last_bar_time = cur_bar_time
                            self.log(f"Synced to {params['timeframe']} bar. Waiting for next closed candle...", "INFO")
                        elif cur_bar_time != self.last_bar_time:
                            self.last_bar_time = cur_bar_time
                            self.risk_mgr.on_new_bar()
                            self.paper_broker.on_new_bar()
                            self.mt5_broker.on_new_bar()
                            htf_rates = mt5.copy_rates_from_pos(symbol, htf, 0, 120)
                            if tick and sym_info:
                                self._on_closed_bar(symbol, sym_info, tick, rates, htf_rates, live_positions, eff_utc, acct, params)

                    time.sleep(params["poll_sec"])

            except Exception as exc:
                self.log(f"Worker error: {exc}", "ERROR")
            finally:
                self.mt5_broker.disconnect()
                self.log("Disconnected from MT5. Bot stopped.", "INFO")
                self._safe_ui(self._reset_buttons)

    def _on_closed_bar(self, symbol, sym_info, tick, rates, htf_rates, live_positions, utc_offset, acct, params) -> None:
        closed = rates[:-1]
        opens = np.array([float(r["open"]) for r in closed], dtype=float)
        highs = np.array([float(r["high"]) for r in closed], dtype=float)
        lows = np.array([float(r["low"]) for r in closed], dtype=float)
        closes = np.array([float(r["close"]) for r in closed], dtype=float)
        vols = np.array([float(r["tick_volume"]) for r in closed], dtype=float)
        utc_ts = np.array([int(r["time"]) - utc_offset * 3600 for r in closed], dtype=np.int64)
        htf_closes = np.array([float(r["close"]) for r in htf_rates[:-1]], dtype=float) if (htf_rates is not None and len(htf_rates) > 26) else None
        bar_utc_dt = datetime.fromtimestamp(int(rates[-1]["time"]) - utc_offset * 3600, tz=timezone.utc)

        cfg = StrategyConfig(
            style=params["style"], timeframe=params["timeframe"], direction=params["direction"],
            sl_mode=params["sl_mode"], sl_points=params["sl_points"], swing_lookback=params["swing_lookback"],
            atr_buffer=params["atr_buffer"], min_sl_atr=params["min_sl_atr"], max_sl_atr=params["max_sl_atr"],
            tp_mode=params["tp_mode"], rr_ratio=params["rr_ratio"], tp_points=params["tp_points"],
            max_hold_bars=params["max_hold_bars"], session_filter=params["session_filter"],
            skip_ny_open_spike=params["skip_ny_spike"], avoid_rollover=params["avoid_rollover"],
            require_htf_bias=params["require_htf"], point=sym_info.point, digits=sym_info.digits,
        )
        sig = evaluate_bar_signal(
            opens, highs, lows, closes, vols,
            bar_utc_dt=bar_utc_dt, entry_ask=tick.ask, entry_bid=tick.bid,
            cfg=cfg, htf_closes=htf_closes, utc_timestamps=utc_ts,
        )

        d = sig.diagnostics
        self.root.after(0, lambda m=f"{d.get('htf_bias','--')} | {d.get('session','--')}", s=f"EMA:{d.get('ema_state','--')} ADX:{d.get('adx','--')} RSI:{d.get('rsi','--')} ATR:{d.get('atr','--')}", dm=f"[{d.get('utc_time','--')}] {d.get('skip_reason','Scanning...')}": (
            self.brain_var.set(m), self.brain_sub_var.set(s), self.diag_line_var.set(dm),
        ))

        if sig.signal is None:
            return

        active_dirs = (
            self.paper_broker.active_directions
            if params["dry_run"]
            else [("LONG" if p.type == self.mt5_broker.mt5.POSITION_TYPE_BUY else "SHORT") for p in live_positions]
        )
        decision = self.risk_mgr.evaluate_entry(
            strategy=sig.strategy_used,
            side=sig.signal,
            utc_hour=bar_utc_dt.hour,
            sl_distance_price=sig.risk_price,
            spread_pts=float(sym_info.spread),
            active_directions=active_dirs,
            params=params,
            symbol=symbol,
        )
        if not decision.allowed:
            self.log(f"Blocked {sig.signal} ({sig.strategy_used}): {decision.reason}", "WARN")
            return
        if decision.reason:
            self.log(f"Adaptive Risk Scale ({decision.risk_scale:.2f}x): {decision.reason}", "SIGNAL")

        entry = tick.ask if sig.signal == "LONG" else tick.bid
        min_stop = max(sym_info.trade_stops_level, getattr(sym_info, "trade_freeze_level", 0)) * sym_info.point
        if abs(entry - sig.sl_price) < min_stop or abs(sig.tp_price - entry) < min_stop:
            self.log(f"Skipped {sig.signal}: SL/TP closer than broker stop/freeze level.", "WARN")
            return

        if params["dry_run"]:
            bal = self.paper_broker.balance
        elif acct is not None:
            bal = float(acct.balance)
        elif self.last_real_balance is not None:
            bal = self.last_real_balance
        else:
            bal = 0.0
        if bal <= 0.0 and params["sizing_mode"] == "RISK_PCT":
            self.log(f"Blocked {sig.signal}: real MT5 account balance unavailable for RISK_PCT sizing.", "ERROR")
            return
        eff_risk_pct = params["risk_pct"] * decision.risk_scale
        tick_val_loss = getattr(sym_info, "trade_tick_value_loss", 0.0) or sym_info.trade_tick_value or 1.0
        tick_size = sym_info.trade_tick_size or sym_info.point

        if params["sizing_mode"] == "RISK_PCT":
            lots = calculate_dynamic_lot_size(
                balance=bal, risk_percent=eff_risk_pct, sl_distance_price=sig.risk_price,
                tick_value=tick_val_loss, tick_size=tick_size,
                volume_min=sym_info.volume_min, volume_max=sym_info.volume_max,
                volume_step=sym_info.volume_step, fallback_lot=params["lot_size"],
            )
        else:
            step = sym_info.volume_step or 0.01
            step_str = f"{step:.8f}".rstrip("0")
            vol_dec = len(step_str.split(".")[1]) if "." in step_str else 0
            lots = round(max(sym_info.volume_min, min(sym_info.volume_max, round((params["lot_size"] * decision.risk_scale) / step) * step)), vol_dec)

        est_risk_usd = (sig.risk_price / tick_size) * tick_val_loss * lots if tick_size > 0 else 0.0
        if (not params["dry_run"]) and params["sizing_mode"] == "RISK_PCT" and bal > 0 and est_risk_usd > 0:
            actual_risk_pct = (est_risk_usd / bal) * 100.0
            max_safe_pct = max(params["daily_max_loss"], params["risk_pct"] * 2.5)
            if actual_risk_pct > max_safe_pct:
                self.log(
                    f"Blocked LIVE {sig.signal}: broker min-lot {lots} forces {actual_risk_pct:.2f}% risk "
                    f"({_fmt_money(est_risk_usd, self.account_currency)}) > safety cap {max_safe_pct:.2f}%.",
                    "ERROR",
                )
                return

        if params["dry_run"]:
            pos = self.paper_broker.open_position(
                symbol=symbol, timeframe=params["timeframe"], sig=sig, entry=entry,
                lots=lots, risk_usd=est_risk_usd, spread_pts=float(sym_info.spread), digits=sym_info.digits,
            )
            self.risk_mgr.on_trade_opened(params["cooldown_bars"])
            self.log(f"[PAPER OPEN] #{pos['ticket']} {sig.signal} {symbol} {lots:.2f} @ {entry:.{sym_info.digits}f} | SL={sig.sl_price} ({sig.sl_atr_ratio:.2f}ATR) | TP={sig.tp_price} | {sig.reason_context}", "ORDER")
            self.root.after(0, self.refresh_journal_and_learning)
        else:
            order_id = self.mt5_broker.place_order(
                symbol=symbol, sym_info=sym_info, timeframe=params["timeframe"], sig=sig,
                entry=entry, lots=lots, risk_usd=est_risk_usd, magic=params["magic"], on_log=self.log,
            )
            if order_id is not None:
                self.risk_mgr.on_trade_opened(params["cooldown_bars"])
                self.root.after(0, self.refresh_journal_and_learning)

    def _update_kpis(self, bal, eq, fp, dp, dpct, bid, ask, sp, dig, oc, params, snap: Optional[dict[str, Any]] = None) -> None:
        cur = self.account_currency
        self.balance_var.set(_fmt_money(bal, cur))
        self.balance_sub_var.set(self._format_balance_subtitle(params["dry_run"], snap or self.last_account_snapshot))
        self.equity_var.set(_fmt_money(eq, cur))
        self.eq_val_lbl.configure(fg=GREEN if fp >= 0 else RED)
        self.floating_sub_var.set(f"Float: {_fmt_money(fp, cur, signed=True)}")
        if self.risk_mgr.daily_trades_count == 0:
            self.daily_pnl_var.set(f"{_fmt_money(0.0, cur)} (0.00%)")
        self.daily_pnl_var.set(f"{_fmt_money(dp, cur, signed=True)} ({dpct:+.2f}%)")
        self.day_val_lbl.configure(fg=RED if (self.risk_mgr.daily_locked or dp < 0) else GREEN)
        st = "LOCKED" if self.risk_mgr.daily_locked else ("CD" if self.risk_mgr.cooldown_remaining > 0 else "ACTIVE")
        self.daily_sub_var.set(f"Trades: {self.risk_mgr.daily_trades_count}/{params['max_daily_trades']} | {st}")
        self.price_var.set(f"{bid:.{dig}f} / {ask:.{dig}f}")
        self.spread_sub_var.set(f"Spread: {sp} pts")
        self.open_pos_var.set(str(oc))

    def _update_positions_table(self, live_positions, sym_info, dry_run: bool) -> None:
        d = sym_info.digits
        cur = self.account_currency
        rows = []
        if dry_run:
            for p in self.paper_broker.positions:
                st = "BE+TRAIL" if p["trailed"] else ("BE LOCKED" if p["be_done"] else "OPEN")
                pnl = p["unrealized"]
                rows.append((
                    p["ticket"], "PAPER", p["symbol"], p["direction"], f"{p['lots']:.2f}",
                    f"{p['entry']:.{d}f}", f"{p['sl']:.{d}f}", f"{p['tp']:.{d}f}",
                    _fmt_money(pnl, cur, signed=True), f"{p['mfe_r']:.2f}R / {p['mae_r']:.2f}R", st, p["context"],
                    "WIN" if pnl > 0 else ("LOSS" if pnl < 0 else "OPEN"),
                ))
        else:
            for p in live_positions:
                meta = self.mt5_broker.position_meta.get(p.ticket, {})
                st = "TRAIL" if meta.get("trailed") else ("BE LOCKED" if meta.get("be_done") else "OPEN")
                pnl = p.profit + getattr(p, "swap", 0.0)
                rows.append((
                    p.ticket, "LIVE", p.symbol, "LONG" if p.type == 0 else "SHORT", f"{p.volume:.2f}",
                    f"{p.price_open:.{d}f}", f"{p.sl:.{d}f}", f"{p.tp:.{d}f}",
                    _fmt_money(pnl, cur, signed=True), f"{meta.get('mfe_r',0.0):.2f}R / {meta.get('mae_r',0.0):.2f}R", st,
                    meta.get("context", p.comment or ""),
                    "WIN" if pnl > 0 else ("LOSS" if pnl < 0 else "OPEN"),
                ))

        def apply_rows() -> None:
            tree = self.console_tab.pos_tree
            for item in tree.get_children():
                tree.delete(item)
            for r in rows:
                tree.insert("", tk.END, values=r[:-1], tags=(r[-1],))

        self.root.after(0, apply_rows)


def launch_live_trader() -> None:
    root = tk.Tk()
    LiveTraderApp(root)
    root.mainloop()
