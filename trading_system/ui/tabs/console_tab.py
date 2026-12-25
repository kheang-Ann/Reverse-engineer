"""Tab 1: Trading Console — Dynamic Plugin Strategy Selector, Execution & Active Positions."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

from trading_system.core.config import ACCOUNT_MODES, DEFAULT_SYMBOLS, TIMEFRAME_NAMES
from trading_system.strategies import get_strategy_labels, list_strategies
from trading_system.ui.theme import BG_CARD, BLUE, BORDER, TEXT_MAIN, TEXT_MUTED, configure_tree_tags

if TYPE_CHECKING:
    from trading_system.ui.live_trader_app import LiveTraderApp


class ConsoleTab(ttk.Frame):
    def __init__(self, parent: ttk.Notebook, app: "LiveTraderApp") -> None:
        super().__init__(parent, padding=10)
        self.app = app
        self._build()

    def _build(self) -> None:
        top_grid = ttk.Frame(self)
        top_grid.pack(fill=tk.X)
        top_grid.columnconfigure(0, weight=3)
        top_grid.columnconfigure(1, weight=2)

        # Left: Dynamic Strategy Selector (auto-discovers registered plugins!)
        strat_frame = ttk.LabelFrame(top_grid, text=" Pluggable Strategy Engine & One-Click Presets ", padding=10)
        strat_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 8))

        radio_grid = ttk.Frame(strat_frame, style="Surface.TFrame")
        radio_grid.pack(fill=tk.X)
        for idx, (name, label) in enumerate(get_strategy_labels()):
            ttk.Radiobutton(
                radio_grid,
                text=label,
                variable=self.app.style_var,
                value=name,
                command=self.app.on_style_selected,
            ).grid(row=idx // 2, column=idx % 2, sticky="w", padx=(0, 14), pady=3)

        desc_box = tk.Frame(strat_frame, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1, padx=10, pady=8)
        desc_box.pack(fill=tk.X, pady=(8, 8))
        tk.Label(
            desc_box,
            textvariable=self.app.strategy_desc_var,
            bg=BG_CARD,
            fg=TEXT_MAIN,
            font=("Segoe UI", 8),
            wraplength=640,
            justify=tk.LEFT,
            anchor="w",
        ).pack(fill=tk.X)

        preset_row = ttk.Frame(strat_frame, style="Surface.TFrame")
        preset_row.pack(fill=tk.X)
        for name in list_strategies():
            short = name.replace("_", " ").title()
            ttk.Button(
                preset_row,
                text=short,
                command=lambda s=name: self.app.apply_preset(s),
            ).pack(side=tk.LEFT, padx=(0, 5))

        # Right: Order & Execution Controls
        ctrl_frame = ttk.LabelFrame(top_grid, text=" Market, Sizing & Controls ", padding=10)
        ctrl_frame.grid(row=0, column=1, sticky="nsew")

        r0 = ttk.Frame(ctrl_frame, style="Surface.TFrame")
        r0.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(r0, text="Account:", style="Surface.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=4)
        self.account_mode_cb = ttk.Combobox(r0, textvariable=self.app.account_mode_var, values=ACCOUNT_MODES, state="readonly", width=13)
        self.account_mode_cb.grid(row=0, column=1, sticky="w", padx=(0, 12), pady=4)
        self.account_mode_cb.bind("<<ComboboxSelected>>", lambda _e: self.app.on_account_mode_changed())
        ttk.Label(r0, text="Timeframe:", style="Surface.TLabel").grid(row=0, column=2, sticky="w", padx=(0, 6), pady=4)
        ttk.Combobox(r0, textvariable=self.app.timeframe_var, values=TIMEFRAME_NAMES, state="readonly", width=10).grid(row=0, column=3, sticky="w", pady=4)

        ttk.Label(r0, text="Symbol:", style="Surface.TLabel").grid(row=1, column=0, sticky="w", padx=(0, 6), pady=4)
        self.symbol_cb = ttk.Combobox(r0, textvariable=self.app.symbol_var, values=DEFAULT_SYMBOLS, width=13)
        self.symbol_cb.grid(row=1, column=1, sticky="w", padx=(0, 12), pady=4)
        ttk.Label(r0, text="Direction:", style="Surface.TLabel").grid(row=1, column=2, sticky="w", padx=(0, 6), pady=4)
        ttk.Combobox(r0, textvariable=self.app.direction_var, values=("BOTH", "LONG_ONLY", "SHORT_ONLY"), state="readonly", width=10).grid(row=1, column=3, sticky="w", pady=4)

        ttk.Label(r0, text="Sizing:", style="Surface.TLabel").grid(row=2, column=0, sticky="w", padx=(0, 6), pady=4)
        ttk.Combobox(r0, textvariable=self.app.sizing_mode_var, values=("RISK_PCT", "FIXED_LOT"), state="readonly", width=13).grid(row=2, column=1, sticky="w", padx=(0, 12), pady=4)
        ttk.Label(r0, text="Risk % / Trade:", style="Surface.TLabel").grid(row=2, column=2, sticky="w", padx=(0, 6), pady=4)
        ttk.Entry(r0, textvariable=self.app.risk_pct_var, width=10).grid(row=2, column=3, sticky="w", pady=4)

        ttk.Label(r0, text="Fixed Lot:", style="Surface.TLabel").grid(row=3, column=0, sticky="w", padx=(0, 6), pady=4)
        ttk.Entry(r0, textvariable=self.app.lot_size_var, width=13).grid(row=3, column=1, sticky="w", padx=(0, 12), pady=4)
        tk.Label(r0, textvariable=self.app.account_hint_var, bg=BG_CARD, fg=TEXT_MUTED, font=("Consolas", 8), padx=6, pady=2, anchor="w").grid(row=3, column=2, columnspan=2, sticky="ew", pady=4)

        ttk.Checkbutton(
            ctrl_frame,
            text="Dry-Run / Paper Simulator ON (live tick SL/TP/BE/MFE, NO real money)",
            variable=self.app.dry_run_var,
            command=self.app.on_dry_run_toggled,
        ).pack(anchor="w", pady=(5, 8))

        btn_row = ttk.Frame(ctrl_frame, style="Surface.TFrame")
        btn_row.pack(fill=tk.X)
        self.start_btn = ttk.Button(btn_row, text="START BOT", style="Success.TButton", command=self.app.start_bot)
        self.start_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.stop_btn = ttk.Button(btn_row, text="STOP", style="Danger.TButton", command=self.app.stop_bot, state=tk.DISABLED)
        self.stop_btn.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btn_row, text="Close All", style="Warning.TButton", command=self.app.close_all_positions).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(btn_row, text="Save", command=lambda: self.app.save_settings(True)).pack(side=tk.RIGHT)

        # Live Decision Engine Banner
        diag_bar = tk.Frame(self, bg=BG_CARD, highlightbackground=BORDER, highlightthickness=1, padx=12, pady=7)
        diag_bar.pack(fill=tk.X, pady=(10, 8))
        tk.Label(diag_bar, text="LIVE DECISION ENGINE:", bg=BG_CARD, fg=BLUE, font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT, padx=(0, 8))
        tk.Label(diag_bar, textvariable=self.app.diag_line_var, bg=BG_CARD, fg=TEXT_MAIN, font=("Consolas", 9), anchor="w").pack(side=tk.LEFT, fill=tk.X, expand=True)

        # Active Open Positions Treeview
        pos_frame = ttk.LabelFrame(self, text=" Active Open Positions (Live MT5 & Paper Simulator with MFE/MAE) ", padding=8)
        pos_frame.pack(fill=tk.BOTH, expand=True)

        pcols = ("ticket", "mode", "symbol", "side", "lots", "entry", "sl", "tp", "pnl", "mfe_mae", "status", "context")
        self.pos_tree = ttk.Treeview(pos_frame, columns=pcols, show="headings", height=10)
        configure_tree_tags(self.pos_tree)
        pwidths = {
            "ticket": 84, "mode": 54, "symbol": 76, "side": 56, "lots": 50,
            "entry": 82, "sl": 82, "tp": 82, "pnl": 78, "mfe_mae": 96, "status": 86, "context": 260,
        }
        for c in pcols:
            self.pos_tree.heading(c, text="MFE / MAE" if c == "mfe_mae" else c.upper())
            self.pos_tree.column(c, width=pwidths[c], anchor=tk.W if c == "context" else tk.CENTER)
        py = ttk.Scrollbar(pos_frame, orient=tk.VERTICAL, command=self.pos_tree.yview)
        self.pos_tree.configure(yscrollcommand=py.set)
        self.pos_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        py.pack(side=tk.RIGHT, fill=tk.Y)
