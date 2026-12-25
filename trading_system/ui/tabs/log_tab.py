"""Tab 6: Color-Coded Execution Log Console."""

from __future__ import annotations

import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog, scrolledtext, ttk

from trading_system.ui.theme import (
    AMBER,
    BG_INPUT,
    BLUE,
    BLUE_BTN,
    BORDER,
    FONT_MONO,
    GREEN,
    RED,
    TEXT_MAIN,
)


class LogTab(ttk.Frame):
    def __init__(self, parent: ttk.Notebook) -> None:
        super().__init__(parent, padding=10)
        self._build()

    def _build(self) -> None:
        bar = ttk.Frame(self)
        bar.pack(fill=tk.X, pady=(0, 6))
        ttk.Button(bar, text="Clear Log", command=self.clear).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(bar, text="Export Log...", command=self.export).pack(side=tk.LEFT)

        self.text = scrolledtext.ScrolledText(
            self, font=FONT_MONO, bg=BG_INPUT, fg=TEXT_MAIN,
            insertbackground=TEXT_MAIN, selectbackground=BLUE_BTN,
            relief="flat", highlightbackground=BORDER, highlightthickness=1,
            state=tk.DISABLED,
        )
        self.text.pack(fill=tk.BOTH, expand=True)
        self.text.tag_configure("INFO", foreground=TEXT_MAIN)
        self.text.tag_configure("SIGNAL", foreground=BLUE)
        self.text.tag_configure("ORDER", foreground=GREEN)
        self.text.tag_configure("WARN", foreground=AMBER)
        self.text.tag_configure("ERROR", foreground=RED)

    def append(self, msg: str, tag: str = "INFO") -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] [{tag:6s}] {msg}\n"
        self.text.configure(state=tk.NORMAL)
        self.text.insert(tk.END, line, tag)
        self.text.see(tk.END)
        self.text.configure(state=tk.DISABLED)

    def clear(self) -> None:
        self.text.configure(state=tk.NORMAL)
        self.text.delete("1.0", tk.END)
        self.text.configure(state=tk.DISABLED)

    def export(self) -> None:
        path = filedialog.asksaveasfilename(title="Export Execution Log", defaultextension=".txt", initialfile="execution_log.txt", filetypes=[("Text", "*.txt"), ("All", "*.*")])
        if path:
            Path(path).write_text(self.text.get("1.0", tk.END), encoding="utf-8")
