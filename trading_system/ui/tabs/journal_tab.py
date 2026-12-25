"""Tab 4: Forensic Trade Journal, Equity/Hourly Charts & Safe Backup-First Repair."""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import TYPE_CHECKING, Optional

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

from trading_system.core.config import JOURNAL_PATH
from trading_system.core.models import JournalAnalysis
from trading_system.core.symbols import format_money, is_cent_symbol
from trading_system.journal import analyze_journal, repair_journal_file
from trading_system.ui.theme import (
    AMBER,
    BG_ROOT,
    BLUE,
    GREEN,
    PURPLE,
    RED,
    TEXT_MUTED,
    configure_tree_tags,
    create_kpi_card,
    style_matplotlib_axis,
)

if TYPE_CHECKING:
    from trading_system.ui.live_trader_app import LiveTraderApp


class JournalTab(ttk.Frame):
    def __init__(self, parent: ttk.Notebook, app: "LiveTraderApp") -> None:
        super().__init__(parent, padding=10)
        self.app = app
        self.last_analysis: Optional[JournalAnalysis] = None

        self.net_var = tk.StringVar(value="$0.00")
        self.net_sub = tk.StringVar(value="0 unique closed")
        self.wr_var = tk.StringVar(value="0.0%")
        self.wr_sub = tk.StringVar(value="0 TP | 0 BE | 0 SL")
        self.pf_var = tk.StringVar(value="0.00")
        self.pf_sub = tk.StringVar(value="Payoff: 0.00x")
        self.dd_var = tk.StringVar(value="$0.00")
        self.dd_sub = tk.StringVar(value="Max CL: 0")
        self.issues_var = tk.StringVar(value="0")
        self.issues_sub = tk.StringVar(value="Dups: 0 | Bad BE: 0")
        self.filter_var = tk.StringVar(value="ALL")
        self._build()

    def _build(self) -> None:
        jkpi = tk.Frame(self, bg=BG_ROOT)
        jkpi.pack(fill=tk.X, pady=(0, 8))
        for i in range(5):
            jkpi.columnconfigure(i, weight=1, uniform="jkpi")

        j0, self.net_lbl = create_kpi_card(jkpi, "True Net P&L (Dedup)", self.net_var, accent=RED, sub_var=self.net_sub)
        j1, _ = create_kpi_card(jkpi, "True TP Win Rate", self.wr_var, accent=BLUE, sub_var=self.wr_sub)
        j2, _ = create_kpi_card(jkpi, "Profit Factor", self.pf_var, accent=GREEN, sub_var=self.pf_sub)
        j3, _ = create_kpi_card(jkpi, "Max Drawdown", self.dd_var, accent=AMBER, sub_var=self.dd_sub)
        j4, _ = create_kpi_card(jkpi, "Mistakes Flagged", self.issues_var, accent=PURPLE, sub_var=self.issues_sub)
        for idx, card in enumerate((j0, j1, j2, j3, j4)):
            card.grid(row=0, column=idx, sticky="nsew", padx=(0 if idx == 0 else 6, 0))

        mid = ttk.Frame(self)
        mid.pack(fill=tk.X, pady=(0, 8))
        mid.columnconfigure(0, weight=3)
        mid.columnconfigure(1, weight=2)

        ch_frame = ttk.LabelFrame(mid, text=" Deduplicated Equity Curve & Hourly P&L ", padding=6)
        ch_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.fig = Figure(figsize=(6.8, 2.3), dpi=92)
        self.ax_eq = self.fig.add_subplot(121)
        self.ax_hr = self.fig.add_subplot(122)
        self.fig.subplots_adjust(left=0.10, right=0.98, top=0.84, bottom=0.18, wspace=0.28)
        self.canvas = FigureCanvasTkAgg(self.fig, master=ch_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        diag_frame = ttk.LabelFrame(mid, text=" Forensic Mistake Diagnostics (Double-Click for Detail) ", padding=6)
        diag_frame.grid(row=0, column=1, sticky="nsew")
        self.diag_tree = ttk.Treeview(diag_frame, columns=("severity", "issue", "fix"), show="headings", height=7)
        configure_tree_tags(self.diag_tree)
        self.diag_tree.heading("severity", text="LEVEL")
        self.diag_tree.heading("issue", text="DETECTED MISTAKE")
        self.diag_tree.heading("fix", text="SYSTEM FIX")
        self.diag_tree.column("severity", width=70, anchor=tk.CENTER, stretch=False)
        self.diag_tree.column("issue", width=205, anchor=tk.W)
        self.diag_tree.column("fix", width=215, anchor=tk.W)
        dy = ttk.Scrollbar(diag_frame, orient=tk.VERTICAL, command=self.diag_tree.yview)
        self.diag_tree.configure(yscrollcommand=dy.set)
        self.diag_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        dy.pack(side=tk.RIGHT, fill=tk.Y)
        self.diag_tree.bind("<Double-1>", self._show_detail)

        bar = ttk.Frame(self)
        bar.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(bar, text="Filter:", style="RootMuted.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        cb = ttk.Combobox(bar, textvariable=self.filter_var, values=("ALL", "CLOSED", "WIN", "BE", "LOSS", "OPEN"), state="readonly", width=10)
        cb.pack(side=tk.LEFT, padx=(0, 10))
        cb.bind("<<ComboboxSelected>>", lambda _e: self._populate_table())
        ttk.Button(bar, text="Refresh", style="Primary.TButton", command=self.app.refresh_journal_and_learning).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(bar, text="Repair & Deduplicate CSV (Backup First)", style="Warning.TButton", command=self._repair).pack(side=tk.LEFT)
        ttk.Label(bar, text=f"File: {JOURNAL_PATH.name}", style="RootMuted.TLabel").pack(side=tk.RIGHT)

        h_frame = ttk.Frame(self)
        h_frame.pack(fill=tk.BOTH, expand=True)
        cols = ("timestamp", "ticket", "symbol", "style", "direction", "lots", "entry", "sl", "tp", "exit", "profit", "outcome", "mode", "context")
        self.tree = ttk.Treeview(h_frame, columns=cols, show="headings", height=9)
        configure_tree_tags(self.tree)
        widths = {
            "timestamp": 128, "ticket": 82, "symbol": 72, "style": 82, "direction": 74,
            "lots": 46, "entry": 74, "sl": 74, "tp": 74, "exit": 74, "profit": 68,
            "outcome": 60, "mode": 48, "context": 220,
        }
        for c in cols:
            self.tree.heading(c, text=c.upper())
            self.tree.column(c, width=widths[c], anchor=tk.W if c == "context" else tk.CENTER)
        jy = ttk.Scrollbar(h_frame, orient=tk.VERTICAL, command=self.tree.yview)
        self.tree.configure(yscrollcommand=jy.set)
        self.tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        jy.pack(side=tk.RIGHT, fill=tk.Y)

    def _display_currency(self, a: JournalAnalysis) -> str:
        cur = getattr(self.app, "account_currency", "USD") or "USD"
        if getattr(self.app, "last_account_snapshot", None) is not None:
            return cur
        closed_syms = [
            (r.get("symbol") or "").strip()
            for r in a.display_rows
            if (r.get("outcome") or "").upper() != "OPEN" and (r.get("symbol") or "").strip()
        ]
        if closed_syms and all(is_cent_symbol(s) for s in closed_syms):
            return "USC"
        return cur

    def refresh(self, analysis: Optional[JournalAnalysis] = None) -> JournalAnalysis:
        a = analysis or analyze_journal(JOURNAL_PATH)
        self.last_analysis = a
        cur = self._display_currency(a)

        self.net_var.set(format_money(a.true_net_pnl, cur, signed=True))
        self.net_lbl.configure(fg=GREEN if a.true_net_pnl >= 0 else RED)
        self.net_sub.set(f"{a.unique_close_count} unique closed (raw {format_money(a.raw_reported_pnl, cur, signed=True)})")
        self.wr_var.set(f"{a.true_win_rate:.1f}%")
        self.wr_sub.set(f"TP: {a.tp_wins} | BE: {a.be_count} | SL: {a.sl_losses}")
        self.pf_var.set(f"{a.profit_factor:.2f}")
        self.pf_sub.set(f"Payoff: {a.payoff_ratio:.2f}x | Exp: {format_money(a.expectancy_usd, cur, signed=True)}")
        self.dd_var.set(format_money(-a.max_drawdown_usd, cur) if a.max_drawdown_usd > 0 else format_money(0.0, cur))
        self.dd_sub.set(f"Max Consec Loss: {a.max_consec_losses}")
        n_crit = sum(1 for d in a.diagnostics if d.severity in ("CRITICAL", "WARNING"))
        self.issues_var.set(str(n_crit))
        self.issues_sub.set(f"Dups: {a.duplicate_close_count} | Bad BE: {a.mislabeled_be_count}")

        for item in self.diag_tree.get_children():
            self.diag_tree.delete(item)
        for idx, d in enumerate(a.diagnostics):
            self.diag_tree.insert("", tk.END, iid=str(idx), values=(d.severity, d.title, d.recommendation), tags=(d.severity,))

        self._draw_charts(a, cur)
        self._populate_table()
        return a

    def _draw_charts(self, a: JournalAnalysis, cur: str = "USD") -> None:
        self.ax_eq.clear()
        self.ax_hr.clear()
        unit = "$" if cur == "USD" else cur
        style_matplotlib_axis(self.fig, self.ax_eq, title=f"Cumulative Net P&L ({unit})", ylabel=cur)
        if a.equity_curve:
            ys = [0.0] + [v for _, v in a.equity_curve]
            color = GREEN if ys[-1] >= 0 else RED
            self.ax_eq.plot(range(len(ys)), ys, color=color, linewidth=1.8)
            self.ax_eq.axhline(0.0, color=TEXT_MUTED, linewidth=0.8, linestyle=":")
            self.ax_eq.fill_between(range(len(ys)), ys, 0, color=color, alpha=0.14)
        else:
            self.ax_eq.text(0.5, 0.5, "No closed trades yet", color=TEXT_MUTED, ha="center", va="center", transform=self.ax_eq.transAxes)

        style_matplotlib_axis(self.fig, self.ax_hr, title="Net P&L by Open Hour (Local)", ylabel=cur)
        if a.by_hour:
            hrs = sorted(a.by_hour.keys())
            vals = [a.by_hour[h]["net_pnl"] for h in hrs]
            self.ax_hr.bar([f"{h:02d}" for h in hrs], vals, color=[GREEN if v >= 0 else RED for v in vals], alpha=0.85, width=0.65)
            self.ax_hr.axhline(0.0, color=TEXT_MUTED, linewidth=0.8)
            self.ax_hr.tick_params(axis="x", labelsize=7)
        else:
            self.ax_hr.text(0.5, 0.5, "No hourly data", color=TEXT_MUTED, ha="center", va="center", transform=self.ax_hr.transAxes)

        self.canvas.draw_idle()

    def _populate_table(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        if not self.last_analysis:
            return
        flt = self.filter_var.get()
        for row in reversed(self.last_analysis.display_rows[-250:]):
            out = (row.get("outcome") or "").upper()
            if flt == "CLOSED" and out == "OPEN":
                continue
            if flt in ("WIN", "BE", "LOSS", "OPEN") and out != flt:
                continue
            tag = out if out in ("WIN", "LOSS", "BE", "OPEN") else "odd"
            self.tree.insert(
                "", tk.END,
                values=(
                    row.get("timestamp", ""), row.get("ticket", ""), row.get("symbol", ""),
                    row.get("style", ""), row.get("direction", ""), row.get("lots", ""),
                    row.get("entry_price", ""), row.get("sl", ""), row.get("tp", ""),
                    row.get("exit_price", ""), row.get("profit", ""), out,
                    row.get("mode", ""), row.get("reason_context", ""),
                ),
                tags=(tag,),
            )

    def _show_detail(self, _event) -> None:
        sel = self.diag_tree.selection()
        if not sel or not self.last_analysis:
            return
        d = self.last_analysis.diagnostics[int(sel[0])]
        messagebox.showinfo(f"[{d.severity}] {d.title}", f"FINDING:\n{d.detail}\n\nFIX / ACTION:\n{d.recommendation}")

    def _repair(self) -> None:
        if not JOURNAL_PATH.exists():
            return
        if not messagebox.askyesno(
            "Repair & Deduplicate CSV",
            "Create a timestamped backup first, remove duplicate closed rows, and fix mislabeled BE rows?",
        ):
            return
        try:
            backup, dups, be_fixed = repair_journal_file(JOURNAL_PATH)
            self.app.mt5_broker.logged_closed_deals.clear()
            self.app.refresh_journal_and_learning()
            self.app.log(f"Repaired CSV: removed {dups} duplicate(s), fixed {be_fixed} BE label(s). Backup: {backup.name}", "ORDER")
            messagebox.showinfo("Journal Repaired", f"Removed {dups} duplicates, fixed {be_fixed} BE labels.\nBackup: {backup}")
        except Exception as exc:
            messagebox.showerror("Repair Error", str(exc))
