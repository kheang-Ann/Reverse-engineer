"""Desktop GUI for the Modular Trading Strategy Reverse-Engineering System v3."""

from __future__ import annotations

import subprocess
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext, ttk
from typing import Optional

import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import pandas as pd

from trading_system.core.config import DEFAULT_SYMBOLS, PROJECT_ROOT, MinerConfig
from trading_system.data.loader import load_data
from trading_system.mining import (
    DiscoveredRule,
    build_features,
    export_pine_script,
    label_outcomes,
    mine_rules_for_direction,
)
from trading_system.ui.theme import (
    BG_INPUT,
    BG_ROOT,
    BG_SURFACE,
    BLUE,
    BLUE_BTN,
    BORDER,
    FONT_MONO,
    GREEN,
    PURPLE,
    RED,
    TEXT_MAIN,
    TEXT_MUTED,
    apply_dark_theme,
    configure_tree_tags,
    create_kpi_card,
    style_matplotlib_axis,
)


class StrategyMinerApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Strategy Reverse-Engineer Pro v3  |  Rule Discovery & Pine v5")
        self.root.geometry("1260x820")
        self.root.minsize(1020, 680)
        apply_dark_theme(self.root)

        self.csv_path_var = tk.StringVar(value="")
        self.source_var = tk.StringVar(value="mt5")
        self.symbol_var = tk.StringVar(value=MinerConfig.symbol)
        self.timeframe_var = tk.StringVar(value=MinerConfig.timeframe)
        self.utc_offset_var = tk.StringVar(value=str(MinerConfig.broker_utc_offset))
        self.rr_ratio_var = tk.StringVar(value=str(MinerConfig.rr_ratio))
        self.lookforward_var = tk.StringVar(value=str(MinerConfig.lookforward))
        self.swing_lookback_var = tk.StringVar(value=str(MinerConfig.swing_lookback))
        self.atr_buffer_var = tk.StringVar(value=str(MinerConfig.atr_buffer))
        self.min_samples_var = tk.StringVar(value=str(MinerConfig.min_rule_samples))
        self.cost_r_var = tk.StringVar(value=str(MinerConfig.cost_per_trade_r))
        self.cooldown_var = tk.StringVar(value=str(MinerConfig.cooldown_bars))
        self.be_trigger_var = tk.StringVar(value=str(MinerConfig.be_trigger_r))
        self.status_var = tk.StringVar(value="Ready. Choose Data Source and click RUN ANALYSIS.")

        self.kpi_data_var = tk.StringVar(value="--")
        self.kpi_data_sub = tk.StringVar(value="Waiting for run")
        self.kpi_long_var = tk.StringVar(value="--")
        self.kpi_long_sub = tk.StringVar(value="No rules yet")
        self.kpi_short_var = tk.StringVar(value="--")
        self.kpi_short_sub = tk.StringVar(value="No rules yet")
        self.kpi_be_var = tk.StringVar(value="33.3%")
        self.kpi_be_sub = tk.StringVar(value="At 1:2.0 R:R")

        self.last_long_rules: list[DiscoveredRule] = []
        self.last_short_rules: list[DiscoveredRule] = []
        self._build_ui()

    def _build_ui(self) -> None:
        hdr = tk.Frame(self.root, bg=BG_SURFACE, height=52)
        hdr.pack(fill=tk.X)
        tk.Frame(self.root, bg=BORDER, height=1).pack(fill=tk.X)

        left = tk.Frame(hdr, bg=BG_SURFACE)
        left.pack(side=tk.LEFT, padx=14, pady=10)
        tk.Label(left, text="STRATEGY REVERSE-ENGINEER PRO", bg=BG_SURFACE, fg=TEXT_MAIN, font=("Segoe UI", 13, "bold")).pack(side=tk.LEFT)
        tk.Label(left, text=" v3.0 ZERO-LOOKAHEAD ", bg="#1f3a5f", fg=BLUE, font=("Segoe UI", 8, "bold"), padx=6, pady=2).pack(side=tk.LEFT, padx=8)

        right = tk.Frame(hdr, bg=BG_SURFACE)
        right.pack(side=tk.RIGHT, padx=14, pady=10)
        ttk.Button(right, text="Open Live Auto-Trader", command=self._launch_live_trader).pack(side=tk.LEFT, padx=(0, 8))
        self.run_btn = ttk.Button(right, text="RUN ANALYSIS", style="Success.TButton", command=self._start_analysis)
        self.run_btn.pack(side=tk.LEFT)

        kpi_bar = tk.Frame(self.root, bg=BG_ROOT)
        kpi_bar.pack(fill=tk.X, padx=12, pady=(10, 6))
        for i in range(4):
            kpi_bar.columnconfigure(i, weight=1, uniform="mkpi")
        k0, _ = create_kpi_card(kpi_bar, "Dataset", self.kpi_data_var, accent=BLUE, sub_var=self.kpi_data_sub)
        k1, self.kpi_long_lbl = create_kpi_card(kpi_bar, "Best LONG (30% Unseen)", self.kpi_long_var, accent=GREEN, sub_var=self.kpi_long_sub)
        k2, self.kpi_short_lbl = create_kpi_card(kpi_bar, "Best SHORT (30% Unseen)", self.kpi_short_var, accent=RED, sub_var=self.kpi_short_sub)
        k3, _ = create_kpi_card(kpi_bar, "Break-Even Win Rate", self.kpi_be_var, accent=PURPLE, sub_var=self.kpi_be_sub)
        for i, card in enumerate((k0, k1, k2, k3)):
            card.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 6, 0))

        ctrl = ttk.LabelFrame(self.root, text=" Data Source, Labeling & Out-of-Sample Validation Parameters ", padding=10)
        ctrl.pack(fill=tk.X, padx=12, pady=(2, 8))

        ttk.Label(ctrl, text="Source:", style="Surface.TLabel").grid(row=0, column=0, sticky="w", padx=(0, 6), pady=4)
        src_box = ttk.Frame(ctrl, style="Surface.TFrame")
        src_box.grid(row=0, column=1, columnspan=3, sticky="w", pady=4)
        ttk.Radiobutton(src_box, text="MetaTrader 5", variable=self.source_var, value="mt5").pack(side=tk.LEFT, padx=(0, 12))
        ttk.Radiobutton(src_box, text="CSV / TXT", variable=self.source_var, value="csv").pack(side=tk.LEFT, padx=(0, 12))
        ttk.Radiobutton(src_box, text="Demo (Multi-Regime)", variable=self.source_var, value="demo").pack(side=tk.LEFT)

        ttk.Label(ctrl, text="CSV File:", style="Surface.TLabel").grid(row=0, column=4, sticky="w", padx=(14, 4), pady=4)
        ttk.Entry(ctrl, textvariable=self.csv_path_var, width=34).grid(row=0, column=5, columnspan=3, sticky="ew", pady=4)
        ttk.Button(ctrl, text="Browse...", command=self._browse_csv).grid(row=0, column=8, sticky="w", padx=(6, 0), pady=4)

        row1 = [
            ("MT5 Symbol:", ttk.Combobox(ctrl, textvariable=self.symbol_var, values=DEFAULT_SYMBOLS, width=12)),
            ("Timeframe:", ttk.Combobox(ctrl, textvariable=self.timeframe_var, values=("M1", "M5", "M15", "M30", "H1"), state="readonly", width=7)),
            ("UTC Offset:", ttk.Entry(ctrl, textvariable=self.utc_offset_var, width=6)),
            ("R:R Ratio:", ttk.Entry(ctrl, textvariable=self.rr_ratio_var, width=6)),
            ("Lookforward:", ttk.Entry(ctrl, textvariable=self.lookforward_var, width=6)),
        ]
        for idx, (lbl, w) in enumerate(row1):
            ttk.Label(ctrl, text=lbl, style="Surface.TLabel").grid(row=1, column=idx * 2, sticky="w", padx=(0 if idx == 0 else 10, 4), pady=4)
            w.grid(row=1, column=idx * 2 + 1, sticky="w", pady=4)

        row2 = [
            ("Swing Lookback:", ttk.Entry(ctrl, textvariable=self.swing_lookback_var, width=7)),
            ("ATR Buffer:", ttk.Entry(ctrl, textvariable=self.atr_buffer_var, width=7)),
            ("Min Samples:", ttk.Entry(ctrl, textvariable=self.min_samples_var, width=7)),
            ("Cost (R):", ttk.Entry(ctrl, textvariable=self.cost_r_var, width=6)),
            ("Cooldown / BE(R):", None),
        ]
        for idx, (lbl, w) in enumerate(row2):
            ttk.Label(ctrl, text=lbl, style="Surface.TLabel").grid(row=2, column=idx * 2, sticky="w", padx=(0 if idx == 0 else 10, 4), pady=4)
            if w is not None:
                w.grid(row=2, column=idx * 2 + 1, sticky="w", pady=4)
            else:
                pair = ttk.Frame(ctrl, style="Surface.TFrame")
                pair.grid(row=2, column=idx * 2 + 1, sticky="w", pady=4)
                ttk.Entry(pair, textvariable=self.cooldown_var, width=5).pack(side=tk.LEFT, padx=(0, 4))
                ttk.Entry(pair, textvariable=self.be_trigger_var, width=5).pack(side=tk.LEFT)
        ctrl.columnconfigure(6, weight=1)

        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 6))

        results_tab = ttk.Frame(notebook, padding=8)
        notebook.add(results_tab, text="  Validation Rules (30% Unseen)  ")
        split = ttk.Frame(results_tab)
        split.pack(fill=tk.BOTH, expand=True)
        split.columnconfigure(0, weight=3)
        split.columnconfigure(1, weight=2)
        split.rowconfigure(0, weight=1)

        tables_col = ttk.Frame(split)
        tables_col.grid(row=0, column=0, sticky="nsew", padx=(0, 8))
        self.long_summary_lbl = ttk.Label(tables_col, text="LONG Rules (Select row for Equity Curve)", font=("Segoe UI", 9, "bold"), foreground=GREEN)
        self.long_summary_lbl.pack(anchor="w", pady=(0, 3))
        self.long_tree = self._create_rules_tree(tables_col, "LONG")

        self.short_summary_lbl = ttk.Label(tables_col, text="SHORT Rules (Select row for Equity Curve)", font=("Segoe UI", 9, "bold"), foreground=RED)
        self.short_summary_lbl.pack(anchor="w", pady=(10, 3))
        self.short_tree = self._create_rules_tree(tables_col, "SHORT")

        chart_col = ttk.LabelFrame(split, text=" Selected Rule Out-of-Sample R-Equity Curve ", padding=6)
        chart_col.grid(row=0, column=1, sticky="nsew")
        self.eq_fig = Figure(figsize=(4.8, 4.2), dpi=96)
        self.eq_ax = self.eq_fig.add_subplot(111)
        style_matplotlib_axis(self.eq_fig, self.eq_ax, title="Run analysis & select a rule", ylabel="Cumulative R")
        self.eq_canvas = FigureCanvasTkAgg(self.eq_fig, master=chart_col)
        self.eq_canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        pine_tab = ttk.Frame(notebook, padding=8)
        notebook.add(pine_tab, text="  TradingView Pine Script v5  ")
        tb = ttk.Frame(pine_tab)
        tb.pack(fill=tk.X, pady=(0, 6))
        ttk.Button(tb, text="Copy Pine Script", style="Primary.TButton", command=self._copy_pine).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(tb, text="Save .pine As...", command=self._save_pine).pack(side=tk.LEFT)
        self.pine_text = scrolledtext.ScrolledText(pine_tab, font=FONT_MONO, wrap=tk.NONE, bg=BG_INPUT, fg=TEXT_MAIN, insertbackground=TEXT_MAIN, selectbackground=BLUE_BTN, relief="flat", highlightbackground=BORDER, highlightthickness=1)
        self.pine_text.pack(fill=tk.BOTH, expand=True)

        log_tab = ttk.Frame(notebook, padding=8)
        notebook.add(log_tab, text="  Activity Log  ")
        self.log_text = scrolledtext.ScrolledText(log_tab, font=FONT_MONO, state=tk.DISABLED, bg=BG_INPUT, fg=TEXT_MAIN, relief="flat", highlightbackground=BORDER, highlightthickness=1)
        self.log_text.pack(fill=tk.BOTH, expand=True)

        sb = tk.Frame(self.root, bg=BG_SURFACE, padx=12, pady=5)
        sb.pack(fill=tk.X, side=tk.BOTTOM)
        self.progress = ttk.Progressbar(sb, mode="indeterminate", length=180)
        self.progress.pack(side=tk.RIGHT)
        tk.Label(sb, textvariable=self.status_var, bg=BG_SURFACE, fg=TEXT_MUTED, font=("Segoe UI", 9)).pack(side=tk.LEFT)

    def _create_rules_tree(self, parent: ttk.Frame, side: str) -> ttk.Treeview:
        cols = ("rank", "trades", "win_rate", "net_exp", "pf", "max_dd", "max_cl", "conditions")
        frame = ttk.Frame(parent)
        frame.pack(fill=tk.BOTH, expand=True)
        tree = ttk.Treeview(frame, columns=cols, show="headings", height=7)
        configure_tree_tags(tree)
        for col, text, w, anchor, stretch in [
            ("rank", "#", 30, tk.CENTER, False), ("trades", "TRADES", 56, tk.CENTER, False),
            ("win_rate", "WIN % (vs BE)", 118, tk.CENTER, False), ("net_exp", "NET EXP", 74, tk.CENTER, False),
            ("pf", "PF", 52, tk.CENTER, False), ("max_dd", "MAX DD", 64, tk.CENTER, False),
            ("max_cl", "CL", 38, tk.CENTER, False), ("conditions", "SIMPLIFIED RULE CONDITIONS", 360, tk.W, True),
        ]:
            tree.heading(col, text=text)
            tree.column(col, width=w, anchor=anchor, stretch=stretch)
        y = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=tree.yview)
        tree.configure(yscrollcommand=y.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        y.pack(side=tk.RIGHT, fill=tk.Y)
        tree.bind("<<TreeviewSelect>>", lambda _e, s=side, t=tree: self._on_rule_selected(s, t))
        return tree

    def _launch_live_trader(self) -> None:
        script = PROJECT_ROOT / "live_trader_gui.py"
        if script.exists():
            subprocess.Popen([sys.executable, str(script)])

    def _browse_csv(self) -> None:
        path = filedialog.askopenfilename(title="Select OHLCV CSV/TXT", filetypes=[("CSV / TXT", "*.csv *.txt"), ("All", "*.*")])
        if path:
            self.csv_path_var.set(path)
            self.source_var.set("csv")

    def _log(self, msg: str) -> None:
        def append() -> None:
            self.log_text.configure(state=tk.NORMAL)
            self.log_text.insert(tk.END, msg + "\n")
            self.log_text.see(tk.END)
            self.log_text.configure(state=tk.DISABLED)
        self.root.after(0, append)

    def _start_analysis(self) -> None:
        try:
            p = {
                "source": self.source_var.get(), "symbol": self.symbol_var.get().strip() or MinerConfig.symbol,
                "timeframe": self.timeframe_var.get(), "utc_offset": int(self.utc_offset_var.get()),
                "rr_ratio": float(self.rr_ratio_var.get()), "lookforward": int(self.lookforward_var.get()),
                "swing_lookback": int(self.swing_lookback_var.get()), "atr_buffer": float(self.atr_buffer_var.get()),
                "min_samples": int(self.min_samples_var.get()), "cost_r": float(self.cost_r_var.get()),
                "cooldown": max(1, int(self.cooldown_var.get())), "be_trigger_r": max(0.0, float(self.be_trigger_var.get())),
            }
        except ValueError:
            messagebox.showerror("Invalid Input", "Please enter valid numbers for all parameters.")
            return

        csv_txt = self.csv_path_var.get().strip()
        csv_path = Path(csv_txt) if csv_txt else None
        if p["source"] == "csv" and (csv_path is None or not csv_path.exists()):
            messagebox.showerror("CSV Not Found", "Please browse for a valid CSV/TXT file.")
            return

        self.run_btn.configure(state=tk.DISABLED)
        self.progress.start(12)
        self.status_var.set("Running zero-lookahead analysis...")
        threading.Thread(target=self._run_worker, args=(p, csv_path), daemon=True).start()

    def _run_worker(self, p: dict, csv_path: Optional[Path]) -> None:
        try:
            cfg = MinerConfig(
                symbol=p["symbol"], timeframe=p["timeframe"], broker_utc_offset=p["utc_offset"],
                rr_ratio=p["rr_ratio"], lookforward=p["lookforward"], swing_lookback=p["swing_lookback"],
                atr_buffer=p["atr_buffer"], min_rule_samples=p["min_samples"], cost_per_trade_r=p["cost_r"],
                cooldown_bars=p["cooldown"], be_trigger_r=p["be_trigger_r"],
            )
            df, desc = load_data(demo=(p["source"] == "demo"), symbol=cfg.symbol, timeframe=cfg.timeframe, mt5_bars=cfg.mt5_bars, demo_bars=cfg.demo_bars, demo_seed=cfg.demo_seed, csv_path=csv_path if p["source"] == "csv" else None, source=p["source"])
            self._log(f"Loaded {len(df):,} bars from {desc}")

            labels = label_outcomes(df, swing_lookback=cfg.swing_lookback, atr_period=cfg.atr_period, atr_buffer=cfg.atr_buffer, min_sl_atr=cfg.min_sl_atr, max_sl_atr=cfg.max_sl_atr, rr_ratio=cfg.rr_ratio, lookforward=cfg.lookforward, be_trigger_r=cfg.be_trigger_r)
            features = build_features(df, broker_utc_offset=cfg.broker_utc_offset, sweep_lookback=cfg.sweep_lookback, mss_swing_lookback=cfg.mss_swing_lookback, mss_displacement_mult=cfg.mss_displacement_mult, body_avg_period=cfg.body_avg_period, fvg_recent_bars=cfg.fvg_recent_bars, rvol_period=cfg.rvol_period, rvol_threshold=cfg.rvol_threshold, vp_bins=cfg.vp_bins)

            combined = pd.concat([features, labels], axis=1).loc[features.notna().all(axis=1)]
            fcols = list(features.columns)
            ldf = combined.loc[combined["valid_long"]]
            l_rules, l_stats = mine_rules_for_direction(ldf[fcols], ldf["target_long"], r_outcomes=ldf["r_long"], direction="LONG", train_ratio=cfg.train_ratio, tree_depths=cfg.tree_depths, min_samples_leaf=cfg.min_samples_leaf, min_rule_samples=cfg.min_rule_samples, min_win_rate=cfg.min_win_rate, rr_ratio=cfg.rr_ratio, cost_per_trade_r=cfg.cost_per_trade_r, cooldown_bars=cfg.cooldown_bars, top_n=cfg.top_n_rules)
            sdf = combined.loc[combined["valid_short"]]
            s_rules, s_stats = mine_rules_for_direction(sdf[fcols], sdf["target_short"], r_outcomes=sdf["r_short"], direction="SHORT", train_ratio=cfg.train_ratio, tree_depths=cfg.tree_depths, min_samples_leaf=cfg.min_samples_leaf, min_rule_samples=cfg.min_rule_samples, min_win_rate=cfg.min_win_rate, rr_ratio=cfg.rr_ratio, cost_per_trade_r=cfg.cost_per_trade_r, cooldown_bars=cfg.cooldown_bars, top_n=cfg.top_n_rules)

            pine_out = PROJECT_ROOT / cfg.pine_output_path
            export_pine_script(pine_out, long_rule=l_rules[0] if l_rules else None, short_rule=s_rules[0] if s_rules else None, broker_utc_offset=cfg.broker_utc_offset, rr_ratio=cfg.rr_ratio, cooldown_bars=cfg.cooldown_bars)
            pine_code = pine_out.read_text(encoding="utf-8")
            self._log(f"Exported Pine Script v5 -> {pine_out}")
            self.root.after(0, lambda: self._populate(desc, len(combined), len(fcols), l_rules, l_stats, s_rules, s_stats, cfg.rr_ratio, cfg.cost_per_trade_r, pine_code))
        except Exception as exc:
            self._log(f"ERROR: {exc}")
            self.root.after(0, lambda e=exc: (self.status_var.set("Error — check Activity Log"), messagebox.showerror("Analysis Error", str(e))))
        finally:
            self.root.after(0, lambda: (self.progress.stop(), self.run_btn.configure(state=tk.NORMAL)))

    def _populate(self, desc, n_bars, n_feats, l_rules, l_stats, s_rules, s_stats, rr, cost_r, pine_code) -> None:
        self.last_long_rules, self.last_short_rules = l_rules, s_rules
        be_pct = (1.0 / (1.0 + rr)) * 100.0
        self.kpi_data_var.set(f"{n_bars:,} bars")
        self.kpi_data_sub.set(f"{desc} ({n_feats} feats)")
        self.kpi_be_var.set(f"{be_pct:.1f}%")
        self.kpi_be_sub.set(f"1:{rr:.1f} R:R | Cost {cost_r:.2f}R")

        if l_rules:
            self.kpi_long_var.set(f"{l_rules[0].val_expectancy_r:+.2f}R (PF {l_rules[0].val_profit_factor:.2f})")
            self.kpi_long_lbl.configure(fg=GREEN if l_rules[0].val_expectancy_r > 0 else RED)
            self.kpi_long_sub.set(f"{l_rules[0].val_samples} trades | WR {l_rules[0].val_win_rate*100:.1f}%")
        if s_rules:
            self.kpi_short_var.set(f"{s_rules[0].val_expectancy_r:+.2f}R (PF {s_rules[0].val_profit_factor:.2f})")
            self.kpi_short_lbl.configure(fg=GREEN if s_rules[0].val_expectancy_r > 0 else RED)
            self.kpi_short_sub.set(f"{s_rules[0].val_samples} trades | WR {s_rules[0].val_win_rate*100:.1f}%")

        self._fill_tree(self.long_tree, l_rules, be_pct)
        self._fill_tree(self.short_tree, s_rules, be_pct)
        if l_rules:
            self.long_tree.selection_set("0")
            self._draw_eq(l_rules[0])
        elif s_rules:
            self.short_tree.selection_set("0")
            self._draw_eq(s_rules[0])

        self.pine_text.delete("1.0", tk.END)
        self.pine_text.insert("1.0", pine_code)
        self.status_var.set(f"Done. Found {len(l_rules)} LONG and {len(s_rules)} SHORT rules.")

    @staticmethod
    def _fill_tree(tree: ttk.Treeview, rules: list[DiscoveredRule], be_pct: float) -> None:
        for item in tree.get_children():
            tree.delete(item)
        for idx, r in enumerate(rules):
            wr = r.val_win_rate * 100.0
            tag = "WIN" if r.val_expectancy_r > 0 else ("BE" if r.val_expectancy_r > -0.10 else "LOSS")
            tree.insert("", tk.END, iid=str(idx), values=(idx + 1, r.val_samples, f"{wr:.1f}% ({wr - be_pct:+.1f}%)", f"{r.val_expectancy_r:+.2f}R", f"{r.val_profit_factor:.2f}", f"{r.val_max_dd_r:.1f}R", r.val_max_consec_losses, " AND ".join(r.conditions)), tags=(tag,))

    def _on_rule_selected(self, side: str, tree: ttk.Treeview) -> None:
        sel = tree.selection()
        if not sel:
            return
        rules = self.last_long_rules if side == "LONG" else self.last_short_rules
        idx = int(sel[0])
        if 0 <= idx < len(rules):
            self._draw_eq(rules[idx])

    def _draw_eq(self, rule: DiscoveredRule) -> None:
        self.eq_ax.clear()
        eq = rule.val_equity_r or [0.0]
        color = GREEN if eq[-1] >= 0 else RED
        style_matplotlib_axis(self.eq_fig, self.eq_ax, title=f"{rule.direction} | Exp {rule.val_expectancy_r:+.2f}R | PF {rule.val_profit_factor:.2f}", ylabel="Cumulative Net R", xlabel="OOS Trade #")
        self.eq_ax.plot(range(len(eq)), eq, color=color, linewidth=2.0)
        self.eq_ax.axhline(0.0, color=TEXT_MUTED, linewidth=0.8, linestyle=":")
        self.eq_ax.fill_between(range(len(eq)), eq, 0, color=color, alpha=0.14)
        self.eq_fig.tight_layout()
        self.eq_canvas.draw_idle()

    def _copy_pine(self) -> None:
        code = self.pine_text.get("1.0", tk.END).strip()
        if code:
            self.root.clipboard_clear()
            self.root.clipboard_append(code)
            self.status_var.set("Pine Script v5 copied to clipboard.")

    def _save_pine(self) -> None:
        code = self.pine_text.get("1.0", tk.END).strip()
        if not code:
            return
        path = filedialog.asksaveasfilename(title="Save Pine Script v5", defaultextension=".pine", initialfile=MinerConfig.pine_output_path, filetypes=[("Pine Script", "*.pine"), ("All", "*.*")])
        if path:
            Path(path).write_text(code, encoding="utf-8")
            self.status_var.set(f"Saved Pine Script to {path}")


def launch_miner_gui() -> None:
    root = tk.Tk()
    StrategyMinerApp(root)
    root.mainloop()
