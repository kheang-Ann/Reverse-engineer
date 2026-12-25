"""Modular Notebook Tab Views for Live Trader Command Center."""

from trading_system.ui.tabs.backtester_tab import BacktesterTab
from trading_system.ui.tabs.console_tab import ConsoleTab
from trading_system.ui.tabs.journal_tab import JournalTab
from trading_system.ui.tabs.learning_tab import LearningTab
from trading_system.ui.tabs.log_tab import LogTab
from trading_system.ui.tabs.risk_tab import RiskTab

__all__ = [
    "ConsoleTab",
    "RiskTab",
    "BacktesterTab",
    "JournalTab",
    "LearningTab",
    "LogTab",
]
