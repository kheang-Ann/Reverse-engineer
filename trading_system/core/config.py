"""Centralized configuration paths and typed configuration dataclasses."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


from trading_system.core.symbols import (
    ACCOUNT_MODES,
    CENT_SYMBOLS,
    DEFAULT_SYMBOLS,
    EXNESS_STD_SYMBOLS,
    RAW_USD_SYMBOLS,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
JOURNAL_PATH = PROJECT_ROOT / "trade_journal.csv"
TELEMETRY_PATH = PROJECT_ROOT / "trade_telemetry.jsonl"
LESSONS_PATH = PROJECT_ROOT / "lessons_learned.json"
SETTINGS_PATH = PROJECT_ROOT / "live_trader_settings.json"
LEARNING_REPORT_PATH = PROJECT_ROOT / "learning_report.md"

TIMEFRAME_NAMES = ("M1", "M5", "M15", "M30", "H1")


@dataclass
class MinerConfig:
    """Configuration for the Reverse-Engineering Rule Miner."""

    symbol: str = "XAUUSD"
    timeframe: str = "M5"
    mt5_bars: int = 10_000
    broker_utc_offset: int = 0
    demo_bars: int = 8_000
    demo_seed: int = 42

    swing_lookback: int = 6
    atr_period: int = 14
    atr_buffer: float = 0.35
    min_sl_atr: float = 0.8
    max_sl_atr: float = 2.5
    rr_ratio: float = 2.0
    lookforward: int = 36
    be_trigger_r: float = 0.0

    sweep_lookback: int = 20
    mss_swing_lookback: int = 10
    mss_displacement_mult: float = 1.2
    body_avg_period: int = 20
    fvg_recent_bars: int = 3
    rvol_period: int = 20
    rvol_threshold: float = 1.5
    vp_bins: int = 24

    train_ratio: float = 0.70
    tree_depths: tuple[int, ...] = (3, 4)
    min_samples_leaf: int = 25
    min_rule_samples: int = 25
    min_win_rate: float = 0.35
    cost_per_trade_r: float = 0.05
    cooldown_bars: int = 4
    top_n_rules: int = 10
    pine_output_path: str = "best_strategy_rules.pine"


def save_json_settings(data: dict[str, Any], path: Path = SETTINGS_PATH) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def load_json_settings(path: Path = SETTINGS_PATH) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
