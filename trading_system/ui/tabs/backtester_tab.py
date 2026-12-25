"""Tab 3: Built-in Multi-Strategy Visual Backtester (Auto-benchmarks all registered plugins)."""

from __future__ import annotations

import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from typing import TYPE_CHECKING, Optional

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from trading_system.core.models import BacktestResult
from trading_system.core.symbols import format_money
from trading_system.data.loader import load_data
from trading_system.execution.backtester import run_all_strategies_benchmark
from trading_system.strategies import list_strategies
from trading_system.ui.theme import (
    AMBER,
    BG_CARD,
    BLUE,
    BORDER,
    GREEN,
    PURPLE,
    RED,
    TEXT_MAIN,
    configure_tree_tags,
    style_matplotlib_axis,
)

if TYPE_CHECKING:
    from trading_system.ui.live_trader_app import LiveTraderApp


class BacktesterTab(ttk.Frame):
    def __init__(self, parent: ttk.Notebook, app: "LiveTraderApp") -> None:
        super().__init__(parent, padding=10)
        self.app = app
        self.results: list[BacktestResult] = []
        self.csv_path: Optional[Path] = None

        self.source_var = tk.StringVar(value="mt5")
        self.tf_var = tk.StringVar(value="M5")
        self.bars_var = tk.StringVar(value="3500")
        self.bal_var = tk.StringVar(value="10000")
        self.risk_var = tk.StringVar(value="1.0")
        self.spread_var = tk.StringVar(value="0.20")
        self.status_var = tk.StringVar(
            value=f"Benchmark all {len(list_strategies())} registered strategies (incl. SCALPING & MICRO_SCALP) side-by-side."
        )
        self._build()

    def _build(self) -> None:
        bar = ttk.LabelFrame(self, text=" Multi-Strategy Zero-Lookahead Parity Benchmark ", padding=8)
        bar.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(bar, text="Data:", style="Surface.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Combobox(bar, textvariable=self.source_var, values=("demo", "mt5", "csv"), state="readonly", width=7).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(bar, text="CSV...", command=self._pick_csv).pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(bar, text="TF:", style="Surface.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Combobox(bar, textvariable=self.tf_var, values=("M1", "M5", "M15", "M30", "H1"), state="readonly", width=6).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(bar, text="Bars:", style="Surface.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Entry(bar, textvariable=self.bars_var, width=6).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(bar, text="Bal:", style="Surface.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Entry(bar, textvariable=self.bal_var, width=7).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(bar, text="Risk%:", style="Surface.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Entry(bar, textvariable=self.risk_var, width=5).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(bar, text="Spread:", style="Surface.TLabel").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Entry(bar, textvariable=self.spread_var, width=5).pack(side=tk.LEFT, padx=(0, 10))

        self.run_btn = ttk.Button(bar, text="Run All Strategies", style="Primary.TButton", command=self._run_async)
        self.run_btn.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(bar, text="Apply Winner to Bot", style="Success.TButton", command=self._apply_selected).pack(side=tk.RIGHT)

        ttk.Label(self, textvariable=self.status_var, style="RootMuted.TLabel").pack(anchor="w", pady=(0, 6))

        cols = ("strategy", "trades", "wins", "be", "losses", "wr", "pf", "ret_pct", "net_usd", "max_dd", "exp_r", "mfe_mae")
        self.tree = ttk.Treeview(self, columns=cols, show="headings", height=7)
        configure_tree_tags(self.tree)
        hdrs = {
            "strategy": ("STRATEGY", 130), "trades": ("TRADES", 60), "wins": ("WIN", 52),
            "be": ("BE", 46), "losses": ("LOSS", 54), "wr": ("WIN %", 66), "pf": ("PF", 62),
            "ret_pct": ("RETURN %", 80), "net_usd": ("NET P&L", 86), "max_dd": ("MAX DD%", 72),
            "exp_r": ("EXP (R)", 70), "mfe_mae": ("MFE / MAE", 92),
        }
        for c, (lbl, w) in hdrs.items():
            self.tree.heading(c, text=lbl)
            self.tree.column(c, width=w, anchor=tk.W if c == "strategy" else tk.CENTER)
        self.tree.pack(fill=tk.X, pady=(0, 8))
        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._draw_chart())

        chart_card = ttk.LabelFrame(self, text=" Multi-Strategy Equity Curves ", padding=6)
        chart_card.pack(fill=tk.BOTH, expand=True)
        self.fig = Figure(figsize=(8, 3.1), dpi=96)
        self.ax = self.fig.add_subplot(111)
        style_matplotlib_axis(self.fig, self.ax, title="Run benchmark to compare strategy equity curves", ylabel="Balance ($)")
        self.canvas = FigureCanvasTkAgg(self.fig, master=chart_card)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

    def _pick_csv(self) -> None:
        p = filedialog.askopenfilename(title="Select OHLCV CSV/TXT", filetypes=[("CSV / TXT", "*.csv *.txt"), ("All", "*.*")])
        if p:
            self.csv_path = Path(p)
            self.source_var.set("csv")
            self.status_var.set(f"CSV selected: {self.csv_path.name}")

    def _run_async(self) -> None:
        try:
            n_bars = max(400, int(self.bars_var.get()))
            init_bal = max(100.0, float(self.bal_var.get()))
            risk_pct = max(0.1, float(self.risk_var.get()))
            spread = max(0.0, float(self.spread_var.get()))
            utc_off = int(self.app.utc_offset_var.get())
        except ValueError:
            messagebox.showerror("Invalid Input", "Please check backtester numeric fields.")
            return

        src = self.source_var.get()
        tf = self.tf_var.get()
        sym = self.app.symbol_var.get().strip() or "XAUUSD"
        direction = self.app.direction_var.get()
        account_mode = (self.app.account_mode_var.get() or "AUTO").strip().upper()

        if src == "csv" and (self.csv_path is None or not self.csv_path.exists()):
            messagebox.showerror("CSV Required", "Click 'CSV...' to select an OHLCV file first.")
            return

        self.run_btn.configure(state=tk.DISABLED)
        self.status_var.set(f"Benchmarking {len(list_strategies())} strategies on {src.upper()} ({tf}, {n_bars} bars)...")

        def worker() -> None:
            try:
                t0 = time.perf_counter()
                df, desc = load_data(
                    demo=(src == "demo"), symbol=sym, timeframe=tf,
                    mt5_bars=n_bars, demo_bars=n_bars,
                    csv_path=self.csv_path if src == "csv" else None,
                    source=src, account_mode=account_mode,
                )
                results = run_all_strategies_benchmark(
                    df, initial_balance=init_bal, risk_percent=risk_pct,
                    spread_price=spread, broker_utc_offset=0 if src == "demo" else utc_off,
                    direction=direction, max_bars=n_bars,
                )
                dt = time.perf_counter() - t0
                self.after(0, lambda: self._populate(results, desc, len(df), dt))
            except Exception as exc:
                self.after(0, lambda e=exc: (self.status_var.set(f"Error: {e}"), messagebox.showerror("Backtest Error", str(e))))
            finally:
                self.after(0, lambda: self.run_btn.configure(state=tk.NORMAL))

        threading.Thread(target=worker, daemon=True).start()

    def _populate(self, results: list[BacktestResult], desc: str, bars: int, elapsed: float) -> None:
        self.results = results
        for item in self.tree.get_children():
            self.tree.delete(item)
        cur = getattr(self.app, "account_currency", "USD") or "USD"
        for idx, r in enumerate(results):
            tag = "WIN" if r.net_return_pct > 0 else ("LOSS" if r.net_return_pct < 0 else "odd")
            self.tree.insert(
                "", tk.END, iid=str(idx),
                values=(
                    r.strategy, r.total_trades, r.wins, r.be_trades, r.losses,
                    f"{r.win_rate:.1f}%", f"{r.profit_factor:.2f}", f"{r.net_return_pct:+.2f}%",
                    format_money(r.net_pnl_usd, cur, signed=True), f"{r.max_drawdown_pct:.2f}%",
                    f"{r.expectancy_r:+.3f}R", f"{r.avg_mfe_r:.2f} / {r.avg_mae_r:.2f}",
                ),
                tags=(tag,),
            )
        if results:
            self.tree.selection_set("0")
            self.status_var.set(f"Done on {desc} ({bars:,} bars) in {elapsed:.2f}s. Top: {results[0].strategy} (PF {results[0].profit_factor:.2f}, {results[0].net_return_pct:+.2f}%).")
        self._draw_chart()

    def _draw_chart(self) -> None:
        self.ax.clear()
        cur = getattr(self.app, "account_currency", "USD") or "USD"
        unit = "$" if cur == "USD" else cur
        style_matplotlib_axis(self.fig, self.ax, title=f"Strategy Equity Comparison ({unit})", ylabel=f"Account Balance ({unit})", xlabel="Trade #")
        if not self.results:
            self.canvas.draw_idle()
            return
        sel = self.tree.selection()
        sel_idx = int(sel[0]) if sel else 0
        palette = [GREEN, BLUE, PURPLE, AMBER, "#39c5cf", RED]
        for idx, r in enumerate(self.results):
            color = palette[idx % len(palette)]
            lw = 2.4 if idx == sel_idx else 1.2
            alpha = 1.0 if idx == sel_idx else 0.55
            self.ax.plot(range(len(r.equity_values)), r.equity_values, label=f"{r.strategy} ({r.net_return_pct:+.1f}%, PF {r.profit_factor:.2f})", color=color, linewidth=lw, alpha=alpha)
        self.ax.legend(facecolor=BG_CARD, edgecolor=BORDER, labelcolor=TEXT_MAIN, fontsize=8, loc="upper left")
        self.fig.tight_layout()
        self.canvas.draw_idle()

    def _apply_selected(self) -> None:
        sel = self.tree.selection()
        if not sel or not self.results:
            messagebox.showinfo("No Selection", "Run the benchmark and select a strategy row first.")
            return
        chosen = self.results[int(sel[0])].strategy
        self.app.apply_preset(chosen)
        self.app.notebook.select(0)
        self.app.log(f"Applied benchmark strategy '{chosen}' to Live Trader.", "ORDER")
