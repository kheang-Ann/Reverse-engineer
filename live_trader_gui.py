"""Thin entry point for MT5 Live Auto-Trader Pro v3."""

from trading_system.ui.live_trader_app import LiveTraderApp, launch_live_trader

# Backward-compatible alias
LiveTraderGUI = LiveTraderApp

if __name__ == "__main__":
    launch_live_trader()
