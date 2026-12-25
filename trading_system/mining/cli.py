"""CLI runner for the Reverse-Engineering Rule Discovery System."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from trading_system.core.config import PROJECT_ROOT, MinerConfig
from trading_system.data.loader import load_data
from trading_system.mining.features import build_features
from trading_system.mining.labeler import label_outcomes
from trading_system.mining.pine_exporter import export_pine_script
from trading_system.mining.rule_miner import DiscoveredRule, mine_rules_for_direction


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reverse-engineer R:R trading rules from OHLCV data.")
    parser.add_argument("--demo", action="store_true", help="Run using synthetic multi-regime OHLCV data.")
    parser.add_argument("--csv", type=Path, default=None, help="Explicit path to an OHLCV CSV/TXT file.")
    parser.add_argument("--symbol", type=str, default=MinerConfig.symbol)
    parser.add_argument("--account-mode", type=str, default="AUTO", help="AUTO, EXNESS_CENT, EXNESS_STD, or USD_RAW")
    parser.add_argument("--timeframe", type=str, default=MinerConfig.timeframe)
    parser.add_argument("--broker-utc-offset", type=int, default=MinerConfig.broker_utc_offset)
    parser.add_argument("--lookforward", type=int, default=MinerConfig.lookforward)
    parser.add_argument("--swing-lookback", type=int, default=MinerConfig.swing_lookback)
    parser.add_argument("--atr-buffer", type=float, default=MinerConfig.atr_buffer)
    parser.add_argument("--rr-ratio", type=float, default=MinerConfig.rr_ratio)
    parser.add_argument("--min-samples", type=int, default=MinerConfig.min_rule_samples)
    parser.add_argument("--cost-r", type=float, default=MinerConfig.cost_per_trade_r)
    parser.add_argument("--cooldown", type=int, default=MinerConfig.cooldown_bars)
    parser.add_argument("--be-trigger-r", type=float, default=MinerConfig.be_trigger_r)
    parser.add_argument("--pine-out", type=Path, default=PROJECT_ROOT / MinerConfig.pine_output_path)
    return parser.parse_args()


def print_rules(direction: str, rules: list[DiscoveredRule], stats: dict[str, float], *, rr_ratio: float, cost_r: float) -> None:
    be_pct = (1.0 / (1.0 + rr_ratio)) * 100.0
    print(f"\n{'=' * 116}")
    print(f"  {direction} — 30% UNSEEN VALIDATION (Non-Overlapping) | BE WR: {be_pct:.1f}% | Cost: {cost_r:.2f}R")
    print(f"  Discovery: {int(stats['train_bars'])} bars (base WR {stats['train_base_wr']:.1%}) | Validation: {int(stats['val_bars'])} bars (base WR {stats['val_base_wr']:.1%})")
    print(f"{'=' * 116}")
    if not rules:
        print("  No rules met the minimum sample/win-rate thresholds.")
        return
    print(f"  {'#':<3} {'Trades':>6} {'Win Rate (vs BE)':>18} {'Net Exp':>9} {'PF':>6} {'MaxDD':>7} {'MaxCL':>6}  {'Rule Conditions'}")
    print(f"  {'-' * 111}")
    for idx, r in enumerate(rules, start=1):
        wr_pct = r.val_win_rate * 100.0
        print(f"  {idx:<3} {r.val_samples:>6} {wr_pct:5.1f}% ({wr_pct - be_pct:+5.1f}%) {r.val_expectancy_r:>+8.2f}R {r.val_profit_factor:>6.2f} {r.val_max_dd_r:>6.1f}R {r.val_max_consec_losses:>6}  {' AND '.join(r.conditions)}")


def run_cli() -> None:
    args = parse_args()
    cfg = MinerConfig(
        symbol=args.symbol, timeframe=args.timeframe, broker_utc_offset=args.broker_utc_offset,
        lookforward=args.lookforward, swing_lookback=args.swing_lookback, atr_buffer=args.atr_buffer,
        rr_ratio=args.rr_ratio, min_rule_samples=args.min_samples, cost_per_trade_r=args.cost_r,
        cooldown_bars=args.cooldown, be_trigger_r=args.be_trigger_r,
    )

    print("1) Loading OHLCV data...")
    df, desc = load_data(demo=args.demo, symbol=cfg.symbol, timeframe=cfg.timeframe, mt5_bars=cfg.mt5_bars, demo_bars=cfg.demo_bars, demo_seed=cfg.demo_seed, csv_path=args.csv, account_mode=args.account_mode)
    print(f"   Loaded {len(df):,} bars from {desc}")

    print(f"2) Labeling zero-lookahead 1:{cfg.rr_ratio:.1f} R:R outcomes...")
    labels = label_outcomes(df, swing_lookback=cfg.swing_lookback, atr_period=cfg.atr_period, atr_buffer=cfg.atr_buffer, min_sl_atr=cfg.min_sl_atr, max_sl_atr=cfg.max_sl_atr, rr_ratio=cfg.rr_ratio, lookforward=cfg.lookforward, be_trigger_r=cfg.be_trigger_r)

    print("3) Engineering 28 zero-lookahead features...")
    features = build_features(df, broker_utc_offset=cfg.broker_utc_offset, sweep_lookback=cfg.sweep_lookback, mss_swing_lookback=cfg.mss_swing_lookback, mss_displacement_mult=cfg.mss_displacement_mult, body_avg_period=cfg.body_avg_period, fvg_recent_bars=cfg.fvg_recent_bars, rvol_period=cfg.rvol_period, rvol_threshold=cfg.rvol_threshold, vp_bins=cfg.vp_bins)

    combined = pd.concat([features, labels], axis=1).loc[features.notna().all(axis=1)]
    fcols = list(features.columns)
    print(f"   Modeling dataset ready: {len(combined):,} clean bars, {len(fcols)} features")

    long_df = combined.loc[combined["valid_long"]]
    long_rules, long_stats = mine_rules_for_direction(long_df[fcols], long_df["target_long"], r_outcomes=long_df["r_long"], direction="LONG", train_ratio=cfg.train_ratio, tree_depths=cfg.tree_depths, min_samples_leaf=cfg.min_samples_leaf, min_rule_samples=cfg.min_rule_samples, min_win_rate=cfg.min_win_rate, rr_ratio=cfg.rr_ratio, cost_per_trade_r=cfg.cost_per_trade_r, cooldown_bars=cfg.cooldown_bars, top_n=cfg.top_n_rules)

    short_df = combined.loc[combined["valid_short"]]
    short_rules, short_stats = mine_rules_for_direction(short_df[fcols], short_df["target_short"], r_outcomes=short_df["r_short"], direction="SHORT", train_ratio=cfg.train_ratio, tree_depths=cfg.tree_depths, min_samples_leaf=cfg.min_samples_leaf, min_rule_samples=cfg.min_rule_samples, min_win_rate=cfg.min_win_rate, rr_ratio=cfg.rr_ratio, cost_per_trade_r=cfg.cost_per_trade_r, cooldown_bars=cfg.cooldown_bars, top_n=cfg.top_n_rules)

    print_rules("LONG", long_rules, long_stats, rr_ratio=cfg.rr_ratio, cost_r=cfg.cost_per_trade_r)
    print_rules("SHORT", short_rules, short_stats, rr_ratio=cfg.rr_ratio, cost_r=cfg.cost_per_trade_r)

    pine_path = export_pine_script(args.pine_out, long_rule=long_rules[0] if long_rules else None, short_rule=short_rules[0] if short_rules else None, broker_utc_offset=cfg.broker_utc_offset, rr_ratio=cfg.rr_ratio, cooldown_bars=cfg.cooldown_bars)
    print(f"\n4) Exported Pine Script v5 -> {pine_path}")
