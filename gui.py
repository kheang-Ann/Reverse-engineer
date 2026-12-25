"""Thin entry point for Strategy Reverse-Engineer Pro v3."""

from trading_system.ui.miner_app import StrategyMinerApp, launch_miner_gui

# Backward-compatible alias
StrategyMinerGUI = StrategyMinerApp

if __name__ == "__main__":
    launch_miner_gui()
