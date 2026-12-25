"""Tab 2: Risk, SL/TP, Break-Even, Trailing Stop, Time-Stop & Circuit Breakers."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from trading_system.ui.live_trader_app import LiveTraderApp


class RiskTab(ttk.Frame):
    def __init__(self, parent: ttk.Notebook, app: "LiveTraderApp") -> None:
        super().__init__(parent, padding=10)
        self.app = app
        self._build()

    def _build(self) -> None:
        a = self.app

        c1 = ttk.LabelFrame(self, text=" Stop Loss & Anti-Chasing ATR Clamps ", padding=10)
        c1.pack(fill=tk.X, pady=(0, 10))
        sl_fields = [
            ("SL Mode:", ttk.Combobox(c1, textvariable=a.sl_mode_var, values=("SWING_ATR", "ATR", "POINTS"), state="readonly", width=12)),
            ("Swing Bars:", ttk.Entry(c1, textvariable=a.swing_lookback_var, width=7)),
            ("ATR Buffer:", ttk.Entry(c1, textvariable=a.atr_buffer_var, width=7)),
            ("Min SL (xATR):", ttk.Entry(c1, textvariable=a.min_sl_atr_var, width=7)),
            ("Max SL (xATR):", ttk.Entry(c1, textvariable=a.max_sl_atr_var, width=7)),
            ("Fixed SL (pts):", ttk.Entry(c1, textvariable=a.sl_points_var, width=8)),
        ]
        for i, (lbl, w) in enumerate(sl_fields):
            ttk.Label(c1, text=lbl, style="Surface.TLabel").grid(row=0, column=i * 2, sticky="w", padx=(0 if i == 0 else 12, 4), pady=4)
            w.grid(row=0, column=i * 2 + 1, sticky="w", pady=4)

        c2 = ttk.LabelFrame(self, text=" Take Profit, Spread-Aware Break-Even, ATR Trailing & Time-Stop ", padding=10)
        c2.pack(fill=tk.X, pady=(0, 10))
        ttk.Label(c2, text="TP Mode:", style="Surface.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=4)
        ttk.Combobox(c2, textvariable=a.tp_mode_var, values=("RR", "POINTS"), state="readonly", width=9).grid(row=0, column=1, sticky="w", padx=(0, 14), pady=4)
        ttk.Label(c2, text="R:R Ratio:", style="Surface.TLabel").grid(row=0, column=2, sticky="w", padx=(0, 6), pady=4)
        ttk.Entry(c2, textvariable=a.rr_ratio_var, width=7).grid(row=0, column=3, sticky="w", padx=(0, 14), pady=4)
        ttk.Label(c2, text="Fixed TP (pts):", style="Surface.TLabel").grid(row=0, column=4, sticky="w", padx=(0, 6), pady=4)
        ttk.Entry(c2, textvariable=a.tp_points_var, width=8).grid(row=0, column=5, sticky="w", padx=(0, 14), pady=4)
        ttk.Label(c2, text="Max Hold Bars (0=off):", style="Surface.TLabel").grid(row=0, column=6, sticky="w", padx=(0, 6), pady=4)
        ttk.Entry(c2, textvariable=a.max_hold_bars_var, width=7).grid(row=0, column=7, sticky="w", pady=4)

        ttk.Checkbutton(c2, text="Enable Spread-Aware Break-Even", variable=a.be_enabled_var).grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 4))
        ttk.Label(c2, text="BE Trigger (R):", style="Surface.TLabel").grid(row=1, column=2, sticky="w", padx=(0, 6), pady=(8, 4))
        ttk.Entry(c2, textvariable=a.be_trigger_r_var, width=7).grid(row=1, column=3, sticky="w", padx=(0, 14), pady=(8, 4))
        ttk.Label(c2, text="BE Lock-In (R):", style="Surface.TLabel").grid(row=1, column=4, sticky="w", padx=(0, 6), pady=(8, 4))
        ttk.Entry(c2, textvariable=a.be_lock_r_var, width=7).grid(row=1, column=5, sticky="w", pady=(8, 4))

        ttk.Checkbutton(c2, text="Enable ATR Trailing Stop", variable=a.trail_enabled_var).grid(row=2, column=0, columnspan=2, sticky="w", pady=4)
        ttk.Label(c2, text="Trail Start (R):", style="Surface.TLabel").grid(row=2, column=2, sticky="w", padx=(0, 6), pady=4)
        ttk.Entry(c2, textvariable=a.trail_start_r_var, width=7).grid(row=2, column=3, sticky="w", padx=(0, 14), pady=4)
        ttk.Label(c2, text="Trail Dist (xATR):", style="Surface.TLabel").grid(row=2, column=4, sticky="w", padx=(0, 6), pady=4)
        ttk.Entry(c2, textvariable=a.trail_atr_mult_var, width=7).grid(row=2, column=5, sticky="w", pady=4)

        c3 = ttk.LabelFrame(self, text=" Anti-Stacking, Circuit Breakers & Self-Learning Guardrails ", padding=10)
        c3.pack(fill=tk.X, pady=(0, 10))
        row_a = [
            ("Max Open Trades:", a.max_trades_var),
            ("Max Per Direction:", a.max_per_dir_var),
            ("Entry Cooldown (bars):", a.cooldown_bars_var),
            ("Loss Cooldown (bars):", a.loss_cooldown_bars_var),
        ]
        for i, (lbl, var) in enumerate(row_a):
            ttk.Label(c3, text=lbl, style="Surface.TLabel").grid(row=0, column=i * 2, sticky="w", padx=(0 if i == 0 else 12, 4), pady=4)
            ttk.Entry(c3, textvariable=var, width=7).grid(row=0, column=i * 2 + 1, sticky="w", pady=4)

        row_b = [
            ("Daily Max Loss (%):", a.daily_max_loss_var),
            ("Max Daily Trades:", a.max_daily_trades_var),
            ("Pause Consec Losses:", a.max_consec_loss_var),
            ("Max Spread (pts):", a.max_spread_var),
        ]
        for i, (lbl, var) in enumerate(row_b):
            ttk.Label(c3, text=lbl, style="Surface.TLabel").grid(row=1, column=i * 2, sticky="w", padx=(0 if i == 0 else 12, 4), pady=4)
            ttk.Entry(c3, textvariable=var, width=7).grid(row=1, column=i * 2 + 1, sticky="w", pady=4)

        ttk.Checkbutton(c3, text="Block Simultaneous Hedging (No LONG + SHORT overlap)", variable=a.block_hedging_var).grid(row=2, column=0, columnspan=4, sticky="w", pady=(8, 2))
        ttk.Checkbutton(c3, text="Require H1 Higher-Timeframe Trend Bias", variable=a.require_htf_var).grid(row=2, column=4, columnspan=4, sticky="w", pady=(8, 2))
        ttk.Checkbutton(
            c3,
            text="Enable Closed-Loop Adaptive Learning Guard (auto-blocks toxic hours/SL & throttles losing sides)",
            variable=a.adaptive_guard_var,
        ).grid(row=3, column=0, columnspan=8, sticky="w", pady=(4, 2))

        c4 = ttk.LabelFrame(self, text=" Sessions, Auto-UTC & MT5 Engine ", padding=10)
        c4.pack(fill=tk.X)
        ttk.Checkbutton(c4, text="Auto-Detect Broker UTC Offset from MT5", variable=a.auto_utc_var).grid(row=0, column=0, columnspan=3, sticky="w", pady=4)
        ttk.Label(c4, text="Manual UTC:", style="Surface.TLabel").grid(row=0, column=3, sticky="w", padx=(12, 4))
        ttk.Entry(c4, textvariable=a.utc_offset_var, width=5).grid(row=0, column=4, sticky="w", padx=(0, 12))
        ttk.Label(c4, text="Magic #:", style="Surface.TLabel").grid(row=0, column=5, sticky="w", padx=(0, 4))
        ttk.Entry(c4, textvariable=a.magic_var, width=10).grid(row=0, column=6, sticky="w", padx=(0, 12))
        ttk.Label(c4, text="Poll (s):", style="Surface.TLabel").grid(row=0, column=7, sticky="w", padx=(0, 4))
        ttk.Entry(c4, textvariable=a.poll_sec_var, width=5).grid(row=0, column=8, sticky="w")

        ttk.Checkbutton(c4, text="Prime Session Filter (London/NY UTC)", variable=a.session_filter_var).grid(row=1, column=0, columnspan=3, sticky="w", pady=(6, 2))
        ttk.Checkbutton(c4, text="Skip NY Open Spike (12:55-13:15 UTC)", variable=a.skip_ny_spike_var).grid(row=1, column=3, columnspan=3, sticky="w", pady=(6, 2))
        ttk.Checkbutton(c4, text="Avoid Rollover Dead-Zone (21:00-00:30 UTC)", variable=a.avoid_rollover_var).grid(row=1, column=6, columnspan=3, sticky="w", pady=(6, 2))
