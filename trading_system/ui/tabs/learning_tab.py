"""Tab 5: Closed-Loop Self-Learning & Mistake Improvement Center.

Displays:
  - Active Adaptive Guardrails learned from trade_journal.csv + trade_telemetry.jsonl
  - All auto-extracted Lessons (toxic hours, SL ceiling, side/strategy throttles, MFE/MAE insights)
  - Structured Telemetry & Trader Reflections log (attach personal lesson notes per trade!)
  - One-click 'Re-Learn from History' and 'Export Markdown Learning Report' actions
"""

from __future__ import annotations

import tkinter as tk
from tkinter import messagebox, ttk
from typing import TYPE_CHECKING

from trading_system.core.config import LEARNING_REPORT_PATH, TELEMETRY_PATH
from trading_system.core.models import TradeTelemetry
from trading_system.journal.learner import LearnedGuardrails
from trading_system.journal.store import load_telemetry, save_trader_note
from trading_system.ui.theme import (
    AMBER,
    BG_ROOT,
    BLUE,
    GREEN,
    PURPLE,
    RED,
    configure_tree_tags,
    create_kpi_card,
)

if TYPE_CHECKING:
    from trading_system.ui.live_trader_app import LiveTraderApp


class LearningTab(ttk.Frame):
    def __init__(self, parent: ttk.Notebook, app: "LiveTraderApp") -> None:
        super().__init__(parent, padding=10)
        self.app = app
        self.telemetry_rows: list[TradeTelemetry] = []

        self.hours_var = tk.StringVar(value="None")
        self.hours_sub = tk.StringVar(value="Auto-blocked UTC hours")
        self.sl_cap_var = tk.StringVar(value="ATR Only")
        self.sl_cap_sub = tk.StringVar(value="Learned SL price cap")
        self.throttle_var = tk.StringVar(value="All 1.0x")
        self.throttle_sub = tk.StringVar(value="Side & strategy scaling")
        self.mfe_var = tk.StringVar(value="--")
        self.mfe_sub = tk.StringVar(value="Telemetry MFE / MAE")
        self.note_var = tk.StringVar(value="")
        self._build()

    def _build(self) -> None:
        # Top Adaptive Guardrail KPI Strip
        kpi = tk.Frame(self, bg=BG_ROOT)
        kpi.pack(fill=tk.X, pady=(0, 8))
        for i in range(4):
            kpi.columnconfigure(i, weight=1, uniform="lkpi")

        c0, _ = create_kpi_card(kpi, "Blocked Toxic Hours (UTC)", self.hours_var, accent=RED, sub_var=self.hours_sub)
        c1, _ = create_kpi_card(kpi, "Learned SL Ceiling", self.sl_cap_var, accent=AMBER, sub_var=self.sl_cap_sub)
        c2, _ = create_kpi_card(kpi, "Risk Throttles", self.throttle_var, accent=PURPLE, sub_var=self.throttle_sub)
        c3, _ = create_kpi_card(kpi, "Telemetry MFE / MAE", self.mfe_var, accent=GREEN, sub_var=self.mfe_sub)
        for i, card in enumerate((c0, c1, c2, c3)):
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 0))

        # Action toolbar
        bar = ttk.Frame(self)
        bar.pack(fill=tk.X, pady=(0, 8))
        ttk.Checkbutton(
            bar,
            text="Auto-Enforce Learned Guardrails in Live & Paper Trading",
            variable=self.app.adaptive_guard_var,
        ).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Button(bar, text="Re-Learn from Journal & Telemetry", style="Primary.TButton", command=self.app.refresh_journal_and_learning).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(bar, text="Export Learning Report (.md)", style="Success.TButton", command=self._export_report).pack(side=tk.LEFT)

        # Lessons table
        l_frame = ttk.LabelFrame(self, text=" Learned Mistake Rules & Auto-Improvement Insights (lessons_learned.json) ", padding=6)
        l_frame.pack(fill=tk.X, pady=(0, 8))
        lcols = ("severity", "category", "enforced", "title", "evidence", "action")
        self.lessons_tree = ttk.Treeview(l_frame, columns=lcols, show="headings", height=7)
        configure_tree_tags(self.lessons_tree)
        lw = {"severity": 72, "category": 115, "enforced": 72, "title": 240, "evidence": 260, "action": 280}
        for c in lcols:
            self.lessons_tree.heading(c, text="AUTO" if c == "enforced" else c.upper())
            self.lessons_tree.column(c, width=lw[c], anchor=tk.CENTER if c in ("severity", "category", "enforced") else tk.W)
        ly = ttk.Scrollbar(l_frame, orient=tk.VERTICAL, command=self.lessons_tree.yview)
        self.lessons_tree.configure(yscrollcommand=ly.set)
        self.lessons_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ly.pack(side=tk.RIGHT, fill=tk.Y)

        # Rich Telemetry & Personal Reflection Notes
        t_frame = ttk.LabelFrame(self, text=" Rich Trade Telemetry (MFE / MAE / Mistake Tags / Trader Reflection Notes) ", padding=6)
        t_frame.pack(fill=tk.BOTH, expand=True)

        note_bar = ttk.Frame(t_frame, style="Surface.TFrame")
        note_bar.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(note_bar, text="Add Reflection Note to Selected Trade:", style="Surface.TLabel").pack(side=tk.LEFT, padx=(0, 6))
        ttk.Entry(note_bar, textvariable=self.note_var, width=58).pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
        ttk.Button(note_bar, text="Save Note", style="Primary.TButton", command=self._save_note).pack(side=tk.RIGHT)

        tcols = ("close_time", "ticket", "strategy", "side", "outcome", "exit_reason", "r_mult", "mfe", "mae", "hold_m", "tags", "note")
        self.tel_tree = ttk.Treeview(t_frame, columns=tcols, show="headings", height=8)
        configure_tree_tags(self.tel_tree)
        tw = {
            "close_time": 126, "ticket": 74, "strategy": 92, "side": 54, "outcome": 58,
            "exit_reason": 78, "r_mult": 58, "mfe": 56, "mae": 56, "hold_m": 56, "tags": 135, "note": 220,
        }
        for c in tcols:
            self.tel_tree.heading(c, text=c.upper())
            self.tel_tree.column(c, width=tw[c], anchor=tk.W if c in ("tags", "note") else tk.CENTER)
        ty = ttk.Scrollbar(t_frame, orient=tk.VERTICAL, command=self.tel_tree.yview)
        self.tel_tree.configure(yscrollcommand=ty.set)
        self.tel_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ty.pack(side=tk.RIGHT, fill=tk.Y)
        self.tel_tree.bind("<<TreeviewSelect>>", self._on_select_tel)

    def refresh(self, g: LearnedGuardrails) -> None:
        self.hours_var.set(", ".join(f"{h:02d}h" for h in g.blocked_utc_hours) if g.blocked_utc_hours else "None")
        self.hours_sub.set(f"{len(g.blocked_utc_hours)} toxic hour(s) flagged")

        self.sl_cap_var.set(f"<= {g.max_sl_price_cap:.1f} pts" if g.max_sl_price_cap else "ATR Clamped")
        self.sl_cap_sub.set(f"Rec BE Trigger: {g.recommended_be_trigger_r:.2f}R" if g.recommended_be_trigger_r else "Healthy BE rate")

        th_parts = [f"{k}:{v:.1f}x" for k, v in g.side_risk_multipliers.items() if v < 1.0]
        th_parts += [f"{k}:{v:.1f}x" for k, v in g.strategy_risk_multipliers.items() if v < 1.0]
        self.throttle_var.set(" | ".join(th_parts) if th_parts else "All 1.0x")
        self.throttle_sub.set(f"Updated {g.updated_at or '--'}")

        if g.telemetry_trades_analyzed > 0:
            self.mfe_var.set(f"W:{g.avg_mfe_r_winners:.2f}R / {g.avg_mae_r_winners:.2f}R")
            self.mfe_sub.set(f"Loser MFE: {g.avg_mfe_r_losers:.2f}R ({g.telemetry_trades_analyzed} logs)")
        else:
            self.mfe_var.set("0 logs yet")
            self.mfe_sub.set("Run Paper/Live trades to collect MFE/MAE")

        for item in self.lessons_tree.get_children():
            self.lessons_tree.delete(item)
        for idx, l in enumerate(g.lessons):
            self.lessons_tree.insert(
                "", tk.END, iid=str(idx),
                values=(l.severity, l.category, "ON" if l.auto_applied else "ADVICE", l.title, l.evidence, l.action),
                tags=(l.severity,),
            )

        self.telemetry_rows = list(reversed(load_telemetry(TELEMETRY_PATH)[-200:]))
        for item in self.tel_tree.get_children():
            self.tel_tree.delete(item)
        for idx, t in enumerate(self.telemetry_rows):
            tag = t.outcome if t.outcome in ("WIN", "LOSS", "BE") else "odd"
            self.tel_tree.insert(
                "", tk.END, iid=str(idx),
                values=(
                    t.timestamp_close, t.ticket, t.strategy, t.side, t.outcome, t.exit_reason,
                    f"{t.r_mult:+.2f}R", f"{t.mfe_r:.2f}R", f"{t.mae_r:.2f}R",
                    f"{t.hold_minutes:.0f}m", ", ".join(t.mistake_tags), t.trader_note,
                ),
                tags=(tag,),
            )

    def _on_select_tel(self, _event) -> None:
        sel = self.tel_tree.selection()
        if sel:
            idx = int(sel[0])
            if 0 <= idx < len(self.telemetry_rows):
                self.note_var.set(self.telemetry_rows[idx].trader_note)

    def _save_note(self) -> None:
        sel = self.tel_tree.selection()
        if not sel:
            messagebox.showinfo("Select Trade", "Select a telemetry trade row first to attach a reflection note.")
            return
        idx = int(sel[0])
        rec = self.telemetry_rows[idx]
        if save_trader_note(rec.ticket, self.note_var.get(), TELEMETRY_PATH):
            self.app.refresh_journal_and_learning()
            self.app.log(f"Saved trader reflection note on ticket #{rec.ticket}.", "INFO")

    def _export_report(self) -> None:
        try:
            out = self.app.learner.export_markdown_report(LEARNING_REPORT_PATH)
            self.app.log(f"Exported self-learning report to {out}", "ORDER")
            messagebox.showinfo("Report Exported", f"Saved Post-Mortem Learning Report to:\n{out}")
        except Exception as exc:
            messagebox.showerror("Export Error", str(exc))
