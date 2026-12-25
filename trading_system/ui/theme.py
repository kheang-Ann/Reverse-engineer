"""Modern Institutional Dark-Mode Theme & Reusable UI Components for Tkinter + Matplotlib."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from typing import Optional


BG_ROOT = "#0d1117"
BG_SURFACE = "#161b22"
BG_CARD = "#1c2128"
BG_INPUT = "#0d1117"
BG_HOVER = "#262c36"
BG_ROW_ALT = "#131820"
BORDER = "#30363d"
BORDER_ACCENT = "#388bfd"

TEXT_MAIN = "#e6edf3"
TEXT_MUTED = "#8b949e"
TEXT_DIM = "#6e7681"

GREEN = "#3fb950"
GREEN_BG = "#1f6f3c"
GREEN_BTN = "#238636"
GREEN_BTN_HOVER = "#2ea043"

RED = "#f85149"
RED_BG = "#6e1f22"
RED_BTN = "#da3633"
RED_BTN_HOVER = "#f85149"

BLUE = "#58a6ff"
BLUE_BTN = "#1f6feb"
BLUE_BTN_HOVER = "#388bfd"

AMBER = "#e3b341"
AMBER_BG = "#5c4209"
PURPLE = "#a371f7"
SLATE = "#484f58"

FONT_UI = ("Segoe UI", 9)
FONT_UI_BOLD = ("Segoe UI", 9, "bold")
FONT_SECTION = ("Segoe UI", 10, "bold")
FONT_MONO = ("Consolas", 9)
FONT_KPI = ("Consolas", 13, "bold")
FONT_KPI_LABEL = ("Segoe UI", 8, "bold")


def apply_dark_theme(root: tk.Tk) -> ttk.Style:
    root.configure(bg=BG_ROOT)
    root.option_add("*TCombobox*Listbox.background", BG_SURFACE)
    root.option_add("*TCombobox*Listbox.foreground", TEXT_MAIN)
    root.option_add("*TCombobox*Listbox.selectBackground", BLUE_BTN)
    root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
    root.option_add("*Menu.background", BG_SURFACE)
    root.option_add("*Menu.foreground", TEXT_MAIN)

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    style.configure(".", background=BG_ROOT, foreground=TEXT_MAIN, font=FONT_UI, bordercolor=BORDER)
    style.configure("TFrame", background=BG_ROOT)
    style.configure("Surface.TFrame", background=BG_SURFACE)
    style.configure("Card.TFrame", background=BG_CARD)

    style.configure("TLabelframe", background=BG_SURFACE, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, borderwidth=1, relief="solid")
    style.configure("TLabelframe.Label", background=BG_SURFACE, foreground=BLUE, font=FONT_UI_BOLD, padding=(4, 0))

    style.configure("TLabel", background=BG_ROOT, foreground=TEXT_MAIN, font=FONT_UI)
    style.configure("Surface.TLabel", background=BG_SURFACE, foreground=TEXT_MAIN, font=FONT_UI)
    style.configure("Card.TLabel", background=BG_CARD, foreground=TEXT_MAIN, font=FONT_UI)
    style.configure("Muted.TLabel", background=BG_SURFACE, foreground=TEXT_MUTED, font=FONT_UI)
    style.configure("RootMuted.TLabel", background=BG_ROOT, foreground=TEXT_MUTED, font=FONT_UI)
    style.configure("Section.TLabel", background=BG_SURFACE, foreground=TEXT_MAIN, font=FONT_SECTION)
    style.configure("Accent.TLabel", background=BG_SURFACE, foreground=BLUE, font=FONT_UI_BOLD)

    style.configure("TEntry", fieldbackground=BG_INPUT, foreground=TEXT_MAIN, insertcolor=TEXT_MAIN, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, padding=(6, 4))
    style.map("TEntry", bordercolor=[("focus", BORDER_ACCENT)], lightcolor=[("focus", BORDER_ACCENT)])

    style.configure("TCombobox", fieldbackground=BG_INPUT, background=BG_CARD, foreground=TEXT_MAIN, arrowcolor=TEXT_MAIN, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, padding=(6, 4))
    style.map("TCombobox", fieldbackground=[("readonly", BG_INPUT), ("disabled", BG_SURFACE)], foreground=[("readonly", TEXT_MAIN)], bordercolor=[("focus", BORDER_ACCENT)])

    style.configure("TCheckbutton", background=BG_SURFACE, foreground=TEXT_MAIN, indicatorbackground=BG_INPUT, indicatorforeground=GREEN, font=FONT_UI)
    style.map("TCheckbutton", background=[("active", BG_SURFACE)], indicatorbackground=[("selected", BLUE_BTN), ("active", BG_HOVER)], indicatorforeground=[("selected", "#ffffff")])

    style.configure("TRadiobutton", background=BG_SURFACE, foreground=TEXT_MAIN, indicatorbackground=BG_INPUT, indicatorforeground=BLUE, font=FONT_UI)
    style.map("TRadiobutton", background=[("active", BG_SURFACE)], indicatorbackground=[("selected", BLUE_BTN), ("active", BG_HOVER)])

    style.configure("TButton", background=BG_CARD, foreground=TEXT_MAIN, bordercolor=BORDER, lightcolor=BORDER, darkcolor=BORDER, padding=(9, 5), font=FONT_UI_BOLD)
    style.map("TButton", background=[("active", BG_HOVER), ("disabled", BG_SURFACE)], foreground=[("disabled", TEXT_DIM)])

    style.configure("Primary.TButton", background=BLUE_BTN, foreground="#ffffff", bordercolor=BLUE_BTN, padding=(11, 5), font=FONT_UI_BOLD)
    style.map("Primary.TButton", background=[("active", BLUE_BTN_HOVER), ("disabled", SLATE)], foreground=[("disabled", TEXT_MUTED)])

    style.configure("Success.TButton", background=GREEN_BTN, foreground="#ffffff", bordercolor=GREEN_BTN, padding=(13, 6), font=FONT_UI_BOLD)
    style.map("Success.TButton", background=[("active", GREEN_BTN_HOVER), ("disabled", SLATE)], foreground=[("disabled", TEXT_MUTED)])

    style.configure("Danger.TButton", background=RED_BTN, foreground="#ffffff", bordercolor=RED_BTN, padding=(13, 6), font=FONT_UI_BOLD)
    style.map("Danger.TButton", background=[("active", RED_BTN_HOVER), ("disabled", SLATE)], foreground=[("disabled", TEXT_MUTED)])

    style.configure("Warning.TButton", background="#9e6a03", foreground="#ffffff", bordercolor="#9e6a03", padding=(10, 5), font=FONT_UI_BOLD)
    style.map("Warning.TButton", background=[("active", "#bb8009"), ("disabled", SLATE)])

    style.configure("TNotebook", background=BG_ROOT, bordercolor=BORDER, tabmargins=[2, 4, 2, 0])
    style.configure("TNotebook.Tab", background=BG_SURFACE, foreground=TEXT_MUTED, bordercolor=BORDER, padding=(12, 7), font=FONT_UI_BOLD)
    style.map("TNotebook.Tab", background=[("selected", BG_CARD), ("active", BG_HOVER)], foreground=[("selected", TEXT_MAIN), ("active", TEXT_MAIN)], expand=[("selected", [0, 2, 0, 0])])

    style.configure("Treeview", background=BG_SURFACE, foreground=TEXT_MAIN, fieldbackground=BG_SURFACE, bordercolor=BORDER, rowheight=24, font=FONT_MONO)
    style.configure("Treeview.Heading", background=BG_CARD, foreground=BLUE, bordercolor=BORDER, font=FONT_UI_BOLD, padding=(6, 5))
    style.map("Treeview", background=[("selected", "#1f3a5f")], foreground=[("selected", "#ffffff")])
    style.map("Treeview.Heading", background=[("active", BG_HOVER)])

    style.configure("Vertical.TScrollbar", background=BG_CARD, troughcolor=BG_ROOT, bordercolor=BG_ROOT, arrowcolor=TEXT_MUTED)
    style.configure("Horizontal.TScrollbar", background=BG_CARD, troughcolor=BG_ROOT, bordercolor=BG_ROOT, arrowcolor=TEXT_MUTED)
    style.configure("TProgressbar", background=BLUE_BTN, troughcolor=BG_SURFACE, bordercolor=BORDER)
    return style


def configure_tree_tags(tree: ttk.Treeview) -> None:
    tree.tag_configure("odd", background=BG_SURFACE, foreground=TEXT_MAIN)
    tree.tag_configure("even", background=BG_ROW_ALT, foreground=TEXT_MAIN)
    tree.tag_configure("WIN", background="#102819", foreground=GREEN)
    tree.tag_configure("LOSS", background="#2b1417", foreground=RED)
    tree.tag_configure("BE", background="#2a2310", foreground=AMBER)
    tree.tag_configure("OPEN", background="#102238", foreground=BLUE)
    tree.tag_configure("CRITICAL", background="#2b1417", foreground=RED)
    tree.tag_configure("WARNING", background="#2a2310", foreground=AMBER)
    tree.tag_configure("INFO", background="#102238", foreground=BLUE)
    tree.tag_configure("GOOD", background="#102819", foreground=GREEN)


def create_kpi_card(
    parent: tk.Widget,
    title: str,
    value_var: tk.StringVar,
    *,
    accent: str = BLUE,
    sub_var: Optional[tk.StringVar] = None,
) -> tuple[tk.Frame, tk.Label]:
    outer = tk.Frame(parent, bg=BORDER, bd=0, highlightthickness=0)
    inner = tk.Frame(outer, bg=BG_CARD, padx=12, pady=8)
    inner.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)

    tk.Frame(inner, bg=accent, height=2).pack(fill=tk.X, pady=(0, 6))
    tk.Label(inner, text=title.upper(), bg=BG_CARD, fg=TEXT_MUTED, font=FONT_KPI_LABEL, anchor="w").pack(fill=tk.X)
    val_lbl = tk.Label(inner, textvariable=value_var, bg=BG_CARD, fg=TEXT_MAIN, font=FONT_KPI, anchor="w")
    val_lbl.pack(fill=tk.X, pady=(2, 0))
    if sub_var is not None:
        tk.Label(inner, textvariable=sub_var, bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 8), anchor="w").pack(fill=tk.X, pady=(1, 0))
    return outer, val_lbl


def style_matplotlib_axis(fig, ax, *, title: str = "", ylabel: str = "", xlabel: str = "") -> None:
    fig.patch.set_facecolor(BG_SURFACE)
    ax.set_facecolor(BG_ROOT)
    ax.tick_params(colors=TEXT_MUTED, labelsize=8)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
    ax.grid(True, color="#21262d", linestyle="--", linewidth=0.6, alpha=0.8)
    if title:
        ax.set_title(title, color=TEXT_MAIN, fontsize=10, fontweight="bold", pad=8)
    if ylabel:
        ax.set_ylabel(ylabel, color=TEXT_MUTED, fontsize=8)
    if xlabel:
        ax.set_xlabel(xlabel, color=TEXT_MUTED, fontsize=8)
