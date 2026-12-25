"""Pluggable Strategy Registry.

Importing this package registers all built-in strategies automatically.
"""

from trading_system.strategies.base import (
    BaseStrategy,
    StrategyDraft,
    build_market_snapshot,
    build_sl_tp,
    calculate_dynamic_lot_size,
    evaluate_bar_signal,
    get_strategy,
    get_strategy_descriptions,
    get_strategy_labels,
    get_strategy_presets,
    list_strategies,
    register_strategy,
)

# Register built-in plugins in display order
from trading_system.strategies import (  # noqa: F401
    scalping,
    micro_scalp,
    swing,
    breakout,
    mean_reversion,
    auto_regime,
)

STRATEGY_NAMES = list_strategies()
STRATEGY_PRESETS = get_strategy_presets()
STRATEGY_DESCRIPTIONS = get_strategy_descriptions()

__all__ = [
    "BaseStrategy",
    "StrategyDraft",
    "register_strategy",
    "get_strategy",
    "list_strategies",
    "get_strategy_presets",
    "get_strategy_descriptions",
    "get_strategy_labels",
    "build_market_snapshot",
    "build_sl_tp",
    "calculate_dynamic_lot_size",
    "evaluate_bar_signal",
    "STRATEGY_NAMES",
    "STRATEGY_PRESETS",
    "STRATEGY_DESCRIPTIONS",
]
