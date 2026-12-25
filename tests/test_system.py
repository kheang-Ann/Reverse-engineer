"""Comprehensive verification suite for the Modular Trading & Self-Learning System v3."""

from __future__ import annotations

import shutil
import tkinter as tk
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from trading_system.core.config import JOURNAL_PATH
from trading_system.core.models import StrategyConfig, TradeTelemetry
from trading_system.core.symbols import (
    adapt_symbol_for_mode,
    cent_to_major_amount,
    discover_broker_symbols,
    extract_base_symbol,
    format_money,
    is_cent_account,
    is_cent_currency,
    is_cent_symbol,
    is_index_symbol,
    resolve_mt5_symbol,
    symbols_same_instrument,
)
from trading_system.data.loader import find_local_data_file, generate_demo_data, load_data
from trading_system.execution import PaperBroker, RiskManager, run_all_strategies_benchmark, run_backtest
from trading_system.journal import (
    AdaptiveLearner,
    analyze_journal,
    append_journal_row,
    append_telemetry,
    classify_outcome,
    load_existing_close_tickets,
    load_telemetry,
    repair_journal_file,
    save_trader_note,
)
from trading_system.mining import (
    build_features,
    export_pine_script,
    label_outcomes,
    mine_rules_for_direction,
    simplify_conditions,
)
from trading_system.strategies import (
    BaseStrategy,
    StrategyDraft,
    calculate_dynamic_lot_size,
    evaluate_bar_signal,
    list_strategies,
    register_strategy,
)
from trading_system.strategies.base import _REGISTRY


def _make_ranging_df(n: int = 2500, seed: int = 123) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-11-01 00:00:00", periods=n, freq="5min", name="timestamp")
    price = 3600.0
    closes = np.empty(n, dtype=float)
    for i in range(n):
        shock = rng.normal(0.0, 0.00075) * (2.3 if rng.random() < 0.04 else 1.0)
        price *= float(np.exp(-0.075 * (price - 3600.0) / 3600.0 + shock))
        closes[i] = price
    opens = np.roll(closes, 1)
    opens[0] = 3600.0
    highs = np.maximum(opens, closes) + np.abs(rng.normal(0.0, 0.00045, n)) * closes
    lows = np.minimum(opens, closes) - np.abs(rng.normal(0.0, 0.00045, n)) * closes
    vols = np.round(rng.lognormal(4.8, 0.4, n))
    return pd.DataFrame({"open": opens, "high": highs, "low": lows, "close": closes, "volume": vols}, index=idx)


# ------------------------------------------------------------------
# 1. Modular Plugin Registry & Extensibility
# ------------------------------------------------------------------
def test_plugin_registry_and_dynamic_extension():
    names = list_strategies()
    for expected in ("SCALPING", "MICRO_SCALP", "SWING", "BREAKOUT", "MEAN_REVERSION", "AUTO_REGIME"):
        assert expected in names

    # Verify registering a brand-new plugin works dynamically with zero core edits
    @register_strategy
    class _TempDummyStrategy(BaseStrategy):
        name = "_TEMP_DUMMY"
        label = "Temp Dummy"
        description = "Unit test plugin"
        preset = {"timeframe": "M5"}

        def evaluate(self, snap, cfg, *, enforce_session=False):
            return StrategyDraft("LONG", self.name, 70.0, "DUMMY"), ""

    try:
        assert "_TEMP_DUMMY" in list_strategies()
    finally:
        _REGISTRY.pop("_TEMP_DUMMY", None)


def _seed_sample_journal(csv_path: Path) -> None:
    """Create a deterministic trade journal fixture with duplicates, BE mislabels, toxic hour & wide SLs."""
    # 6 wide-SL losses (>=12 pts) on LONG at 19:00 local (= 12:00 UTC), 0 wins -> triggers toxic hour, SL cap & LONG throttle
    for i in range(6):
        tkt = str(4711387400 + i)
        append_journal_row({
            "timestamp": f"2026-12-20 19:{i * 5:02d}:00", "ticket": tkt, "symbol": "XAUUSDm", "timeframe": "M5",
            "style": "SCALPING", "direction": "LONG", "lots": "0.10", "entry_price": "3600.000",
            "sl": "3586.000", "tp": "3628.000", "exit_price": "", "profit": "", "outcome": "OPEN",
            "mode": "LIVE", "reason_context": "wide SL test",
        }, path=csv_path, deduplicate_close=False)
        append_journal_row({
            "timestamp": f"2026-12-20 19:{i * 5 + 3:02d}:00", "ticket": tkt, "symbol": "XAUUSDm", "timeframe": "M5",
            "style": "SCALPING", "direction": "CLOSE_SELL", "lots": "0.10", "entry_price": "3600.000",
            "sl": "3586.000", "tp": "3628.000", "exit_price": "3586.000", "profit": "-180.00", "outcome": "LOSS",
            "mode": "LIVE", "reason_context": "SL hit",
        }, path=csv_path, deduplicate_close=False)

    # 3 more LONG losses + 1 LONG win so LONG has 10 trades with low PF
    for i in range(3):
        tkt = str(4711387410 + i)
        append_journal_row({
            "timestamp": f"2026-12-21 15:{i * 10:02d}:00", "ticket": tkt, "symbol": "XAUUSDm", "timeframe": "M5",
            "style": "SCALPING", "direction": "LONG", "lots": "0.10", "entry_price": "3600.000",
            "sl": "3594.000", "tp": "3612.000", "exit_price": "", "profit": "", "outcome": "OPEN",
            "mode": "LIVE", "reason_context": "normal SL",
        }, path=csv_path, deduplicate_close=False)
        append_journal_row({
            "timestamp": f"2026-12-21 15:{i * 10 + 5:02d}:00", "ticket": tkt, "symbol": "XAUUSDm", "timeframe": "M5",
            "style": "SCALPING", "direction": "CLOSE_SELL", "lots": "0.10", "entry_price": "3600.000",
            "sl": "3594.000", "tp": "3612.000", "exit_price": "3594.000", "profit": "-120.00", "outcome": "LOSS",
            "mode": "LIVE", "reason_context": "SL hit",
        }, path=csv_path, deduplicate_close=False)

    # 1 winning trade (plus 1 duplicate close row) + 2 mislabeled BE trades
    win_row = {
        "timestamp": "2026-12-21 16:10:00", "ticket": "4711387419", "symbol": "XAUUSDm", "timeframe": "M5",
        "style": "SCALPING", "direction": "CLOSE_SELL", "lots": "0.10", "entry_price": "3600.000",
        "sl": "3595.000", "tp": "3610.000", "exit_price": "3610.000", "profit": "453.85", "outcome": "WIN",
        "mode": "LIVE", "reason_context": "TP hit",
    }
    append_journal_row(win_row, path=csv_path, deduplicate_close=False)
    append_journal_row(win_row, path=csv_path, deduplicate_close=False)  # duplicate close

    for i, pnl in enumerate(("0.13", "-0.65")):
        append_journal_row({
            "timestamp": f"2026-12-21 17:{i * 10:02d}:00", "ticket": str(4711387430 + i), "symbol": "XAUUSDm",
            "timeframe": "M5", "style": "SCALPING", "direction": "CLOSE_BUY", "lots": "0.10",
            "entry_price": "3600.000", "sl": "3605.000", "tp": "3590.000", "exit_price": "3600.000",
            "profit": pnl, "outcome": "WIN", "mode": "LIVE", "reason_context": "mislabeled BE",
        }, path=csv_path, deduplicate_close=False)


# ------------------------------------------------------------------
# 2. Forensic Journal & Closed-Loop Adaptive Learner
# ------------------------------------------------------------------
def test_journal_analysis_and_repair(tmp_path: Path):
    tmp_csv = tmp_path / "trade_journal.csv"
    _seed_sample_journal(tmp_csv)

    a = analyze_journal(tmp_csv)
    assert a.unique_close_count == 12
    assert a.duplicate_close_count == 1
    assert a.mislabeled_be_count == 2
    expected_net = -180.0 * 6 - 120.0 * 3 + 453.85 + 0.13 - 0.65
    assert abs(a.true_net_pnl - expected_net) < 0.05

    assert classify_outcome(0.13) == "BE"
    assert classify_outcome(-0.65) == "BE"
    assert classify_outcome(162.25) == "WIN"

    backup, dups, be_fixed = repair_journal_file(tmp_csv)
    assert backup.exists() and dups == 1 and be_fixed == 2
    assert load_existing_close_tickets(tmp_csv)
    assert append_journal_row({"ticket": "4711387419", "outcome": "WIN", "profit": "453.85"}, path=tmp_csv) is False


def test_closed_loop_adaptive_learner_and_risk_guard(tmp_path: Path):
    tmp_csv = tmp_path / "trade_journal.csv"
    tmp_tel = tmp_path / "trade_telemetry.jsonl"
    tmp_lessons = tmp_path / "lessons_learned.json"
    tmp_report = tmp_path / "learning_report.md"
    _seed_sample_journal(tmp_csv)

    # Seed rich telemetry with losers that hit >= 1.0R MFE before reversing!
    for i in range(4):
        append_telemetry(TradeTelemetry(
            ticket=f"9900{i}", timestamp_open="2026-12-24 10:00:00", timestamp_close="2026-12-24 10:30:00",
            symbol="XAUUSDm", timeframe="M5", strategy="SCALPING", side="LONG", mode="DRY",
            lots=0.10, entry_price=3600.0, sl_price=3595.0, tp_price=3610.0, exit_price=3595.0,
            risk_usd=50.0, net_pnl_usd=-50.0, r_mult=-1.0, outcome="LOSS", exit_reason="SL_HIT",
            hold_minutes=30.0, mfe_r=1.10, mae_r=1.0, utc_hour=10, session="LONDON",
            mistake_tags=["MFE_REVERSAL"],
        ), path=tmp_tel)

    assert save_trader_note("99000", "Held through resistance without taking BE", path=tmp_tel) is True
    loaded_tel = load_telemetry(tmp_tel)
    assert loaded_tel[0].trader_note == "Held through resistance without taking BE"

    learner = AdaptiveLearner(tmp_csv, tmp_tel, tmp_lessons, local_utc_offset=7)
    g, _ = learner.learn_from_history(save=True)
    assert tmp_lessons.exists()
    assert 12 in g.blocked_utc_hours  # 19:00 local = 12:00 UTC lost -$977 in real CSV!
    assert g.max_sl_price_cap == 12.0  # SL >= 12 pts went 0/6 in real CSV!
    assert g.side_risk_multipliers["LONG"] == 0.5  # LONG side bled -$1,720 in real CSV!
    assert any(l.lesson_id == "MFE_REVERSAL_LEAK" for l in g.lessons)

    # Verify RiskManager enforces learned guardrails live!
    rm = RiskManager(learner=learner)
    base_params = {
        "max_daily_trades": 6, "max_consec_loss": 3, "max_spread": 350,
        "max_trades": 2, "max_per_dir": 1, "block_hedging": True, "adaptive_guard": True,
    }
    # Toxic hour blocked
    d_hour = rm.evaluate_entry(strategy="SCALPING", side="SHORT", utc_hour=12, sl_distance_price=5.0, spread_pts=150, active_directions=[], params=base_params)
    assert d_hour.allowed is False and "toxic hour" in d_hour.reason.lower()

    # Oversized SL blocked on XAUUSDm / XAUUSD / XAUUSDc, but NOT falsely blocked on USTEC / USTECm!
    d_sl = rm.evaluate_entry(strategy="SCALPING", side="SHORT", utc_hour=8, sl_distance_price=14.0, spread_pts=150, active_directions=[], params=base_params, symbol="XAUUSDm")
    assert d_sl.allowed is False and "learned cap" in d_sl.reason.lower()
    d_sl_xau = rm.evaluate_entry(strategy="SCALPING", side="SHORT", utc_hour=8, sl_distance_price=14.0, spread_pts=30, active_directions=[], params=base_params, symbol="XAUUSD")
    assert d_sl_xau.allowed is False and "learned cap" in d_sl_xau.reason.lower()
    d_sl_xauc = rm.evaluate_entry(strategy="SCALPING", side="SHORT", utc_hour=8, sl_distance_price=14.0, spread_pts=250, active_directions=[], params=base_params, symbol="XAUUSDc")
    assert d_sl_xauc.allowed is False and "learned cap" in d_sl_xauc.reason.lower()
    d_sl_ustec = rm.evaluate_entry(strategy="BREAKOUT", side="SHORT", utc_hour=8, sl_distance_price=45.0, spread_pts=200, active_directions=[], params=base_params, symbol="USTEC")
    assert d_sl_ustec.allowed is True
    d_sl_ustecm = rm.evaluate_entry(strategy="BREAKOUT", side="SHORT", utc_hour=8, sl_distance_price=45.0, spread_pts=200, active_directions=[], params=base_params, symbol="USTECm")
    assert d_sl_ustecm.allowed is True

    # Throttled LONG side scales risk to 0.5x
    d_long = rm.evaluate_entry(strategy="SWING", side="LONG", utc_hour=8, sl_distance_price=6.0, spread_pts=150, active_directions=[], params=base_params)
    assert d_long.allowed is True and d_long.risk_scale == 0.5

    # Export Markdown post-mortem report
    rep = learner.export_markdown_report(tmp_report)
    rep_txt = rep.read_text(encoding="utf-8")
    assert "Automated Trading Mistake & Self-Learning Report" in rep_txt
    assert "Held through resistance without taking BE" in rep_txt


# ------------------------------------------------------------------
# 3. PaperBroker Telemetry & Time-Stop Lifecycle
# ------------------------------------------------------------------
def test_paper_broker_mfe_mae_and_timestop(tmp_path: Path, monkeypatch):
    import trading_system.execution.paper_broker as pb_mod
    tmp_csv = tmp_path / "j.csv"
    tmp_tel = tmp_path / "t.jsonl"
    monkeypatch.setattr(pb_mod, "append_journal_row", lambda row: append_journal_row(row, path=tmp_csv))
    monkeypatch.setattr(pb_mod, "append_telemetry", lambda rec: append_telemetry(rec, path=tmp_tel))

    broker = PaperBroker(initial_balance=10_000.0)
    from trading_system.core.models import SignalResult
    sig = SignalResult(
        signal="LONG", strategy_used="MICRO_SCALP", confidence=80.0,
        sl_price=3595.0, tp_price=3608.0, risk_price=5.0, atr=4.0,
        sl_atr_ratio=1.25, max_hold_bars=3, reason_context="MICRO_SCALP test",
        diagnostics={"utc_hour": 9, "session": "LONDON", "htf_bias": "BULL", "adx": 25.0, "rsi": 55.0},
    )
    broker.open_position(symbol="XAUUSDm", timeframe="M5", sig=sig, entry=3600.0, lots=0.10, risk_usd=50.0, spread_pts=150, digits=3)
    params = {"be_enabled": True, "be_trigger_r": 0.9, "be_lock_r": 0.15, "trail_enabled": False, "trail_start_r": 1.5, "trail_atr_mult": 1.0}
    logs: list[tuple[str, str]] = []

    # Tick moves +0.6R favorable, then -0.3R adverse, then hits 3-bar time-stop at +0.4R
    broker.on_tick(bid=3603.0, ask=3603.2, digits=3, tick_value=0.10, tick_size=0.001, params=params, on_log=lambda m, t: logs.append((m, t)))
    broker.on_tick(bid=3598.5, ask=3598.7, digits=3, tick_value=0.10, tick_size=0.001, params=params, on_log=lambda m, t: logs.append((m, t)))
    for _ in range(3):
        broker.on_new_bar()
    closed = broker.on_tick(bid=3602.0, ask=3602.2, digits=3, tick_value=0.10, tick_size=0.001, params=params, on_log=lambda m, t: logs.append((m, t)))
    assert len(closed) == 1
    tel = load_telemetry(tmp_tel)
    assert len(tel) == 1
    assert tel[0].exit_reason == "TIME_STOP"
    assert tel[0].mfe_r == 0.60 and tel[0].mae_r == 0.30


# ------------------------------------------------------------------
# 4. Data Loader & Reverse-Engineering Miner Pipeline
# ------------------------------------------------------------------
def test_data_loader_and_mining_pipeline(tmp_path: Path):
    found = find_local_data_file()
    if found is not None:
        assert found.name.lower() != "trade_journal.csv"

    df, desc = load_data(source="demo", timeframe="M5", demo_bars=2200, demo_seed=42)
    assert len(df) == 2200 and "M5" in desc

    csv_file = tmp_path / "ohlcv.csv"
    df.reset_index().to_csv(csv_file, index=False)
    loaded, _ = load_data(source="csv", csv_path=csv_file)
    assert len(loaded) == 2200

    feats = build_features(df, broker_utc_offset=0)
    labels = label_outcomes(df, swing_lookback=6, atr_buffer=0.35, rr_ratio=2.0, lookforward=36)

    # Strict zero-lookahead check
    df_mut = df.copy()
    df_mut.iloc[-1, df_mut.columns.get_loc("close")] *= 1.5
    pd.testing.assert_frame_equal(feats.iloc[:-1], build_features(df_mut, broker_utc_offset=0).iloc[:-1])

    assert simplify_conditions([("rel_volume", "<=", 0.7), ("rel_volume", "<=", 0.4)]) == [("rel_volume", "<=", 0.4)]

    comb = pd.concat([feats, labels], axis=1).loc[feats.notna().all(axis=1)]
    fcols = list(feats.columns)
    ldf = comb.loc[comb["valid_long"]]
    l_rules, _ = mine_rules_for_direction(ldf[fcols], ldf["target_long"], r_outcomes=ldf["r_long"], direction="LONG", rr_ratio=2.0)
    pine_path = tmp_path / "out.pine"
    export_pine_script(pine_path, long_rule=l_rules[0] if l_rules else None, short_rule=None, rr_ratio=2.0)
    assert "//@version=5" in pine_path.read_text(encoding="utf-8")


# ------------------------------------------------------------------
# 5. Deep Verification of ALL 6 Strategies (incl. SCALPING & MICRO_SCALP)
# ------------------------------------------------------------------
def test_all_six_strategies_and_scalping():
    assert calculate_dynamic_lot_size(balance=10_000, risk_percent=1.0, sl_distance_price=10.0, tick_value=0.10, tick_size=0.001, volume_min=0.01, volume_max=50.0, volume_step=0.01) == 0.10

    df_m5 = generate_demo_data(n_bars=4000, seed=42, start_price=3600.0, timeframe="M5")
    res_m5 = {r.strategy: r for r in run_all_strategies_benchmark(df_m5, initial_balance=10_000.0, risk_percent=1.0, spread_price=0.20, broker_utc_offset=0)}

    for s in ("SCALPING", "MICRO_SCALP", "SWING", "BREAKOUT", "AUTO_REGIME"):
        assert res_m5[s].total_trades > 0, f"{s} produced 0 trades on M5"
        assert res_m5[s].max_drawdown_pct < 15.0

    # Verify flat range MEAN_REVERSION
    mr = run_backtest(_make_ranging_df(2500, seed=123), strategy="MEAN_REVERSION", spread_price=0.20)
    assert mr.total_trades > 0 and mr.profit_factor > 1.2

    # Verify rollover & NY spike guards
    cfg = StrategyConfig(style="MICRO_SCALP", avoid_rollover=True, skip_ny_open_spike=True)
    sig_roll = evaluate_bar_signal(
        df_m5["open"].to_numpy()[:250], df_m5["high"].to_numpy()[:250], df_m5["low"].to_numpy()[:250],
        df_m5["close"].to_numpy()[:250], df_m5["volume"].to_numpy()[:250],
        bar_utc_dt=datetime(2026, 12, 22, 22, 15, tzinfo=timezone.utc),
        entry_ask=3600.2, entry_bid=3600.0, cfg=cfg,
    )
    assert sig_roll.signal is None and "Rollover" in sig_roll.diagnostics["skip_reason"]


# ------------------------------------------------------------------
# 6. Modular Dark-Mode GUI Smoke Tests (All 6 Tabs + Miner GUI)
# ------------------------------------------------------------------
def test_modular_gui_smoke(tmp_path: Path, monkeypatch):
    import trading_system.ui.live_trader_app as lta_mod
    from live_trader_gui import LiveTraderGUI
    from gui import StrategyMinerGUI

    monkeypatch.setattr(lta_mod, "SETTINGS_PATH", tmp_path / "settings.json")
    tmp_csv = tmp_path / "trade_journal.csv"
    _seed_sample_journal(tmp_csv)
    monkeypatch.setattr(lta_mod, "JOURNAL_PATH", tmp_csv)
    monkeypatch.setattr(lta_mod, "LESSONS_PATH", tmp_path / "lessons.json")
    monkeypatch.setattr(lta_mod, "TELEMETRY_PATH", tmp_path / "telemetry.jsonl")

    r1 = tk.Tk()
    r1.withdraw()
    try:
        app1 = LiveTraderGUI(r1)
        assert app1.dry_run_var.get() is True
        assert app1.adaptive_guard_var.get() is True
        assert app1.backtester_tab.source_var.get() == "mt5"
        for st in list_strategies():
            app1.apply_preset(st)
        app1.refresh_journal_and_learning()
        assert app1.journal_tab.last_analysis is not None
        assert len(app1.learner.guardrails.lessons) >= 4
        r1.update_idletasks()
    finally:
        app1._closed = True
        r1.destroy()

    r2 = tk.Tk()
    r2.withdraw()
    try:
        StrategyMinerGUI(r2)
        r2.update_idletasks()
    finally:
        r2.destroy()


# ------------------------------------------------------------------
# 7. Live-Account Execution Safety Safeguards (MT5Broker & Overrides)
# ------------------------------------------------------------------
def test_live_mt5_broker_safeguards(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    import trading_system.execution.mt5_broker as mb_mod
    from trading_system.core.models import SignalResult

    tmp_csv = tmp_path / "live_journal.csv"
    monkeypatch.setattr(mb_mod, "append_journal_row", lambda row: append_journal_row(row, path=tmp_csv))

    sent_sl_mods: list[dict] = []

    class _MockMT5:
        TRADE_ACTION_DEAL = 1
        TRADE_ACTION_SLTP = 6
        ORDER_TYPE_BUY = 0
        ORDER_TYPE_SELL = 1
        POSITION_TYPE_BUY = 0
        POSITION_TYPE_SELL = 1
        ORDER_TIME_GTC = 0
        ORDER_FILLING_IOC = 2
        ORDER_FILLING_FOK = 1
        ORDER_FILLING_RETURN = 0
        TRADE_RETCODE_DONE = 10009
        SYMBOL_TRADE_MODE_DISABLED = 0
        SYMBOL_TRADE_MODE_CLOSEONLY = 3
        SYMBOL_TRADE_MODE_FULL = 4

        def __init__(self, free_margin: float = 5000.0):
            self._free_margin = free_margin

        def account_info(self):
            return SimpleNamespace(margin_free=self._free_margin, trade_allowed=True, trade_expert=True)

        def terminal_info(self):
            return SimpleNamespace(trade_allowed=True)

        def order_calc_margin(self, order_type, symbol, lots, price):
            return 1000.0

        def order_check(self, req):
            return SimpleNamespace(retcode=0, comment="Done")

        def order_send(self, req):
            if req["action"] == self.TRADE_ACTION_SLTP:
                sent_sl_mods.append(req)
                return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE)
            # Simulate realistic +0.30 slippage fill price
            return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, order=777001, price=req["price"] + 0.30, volume=req["volume"], comment="Filled")

    sym_info = SimpleNamespace(
        digits=3, point=0.001, spread=180, filling_mode=2,
        trade_mode=4, trade_stops_level=50, trade_freeze_level=200,
        trade_tick_value=0.10, trade_tick_value_loss=0.10, trade_tick_size=0.001,
    )
    sig = SignalResult(
        signal="LONG", strategy_used="SCALPING", confidence=80.0,
        sl_price=3595.0, tp_price=3610.0, risk_price=5.0, atr=4.0,
        sl_atr_ratio=1.25, max_hold_bars=28, reason_context="LIVE test",
        diagnostics={"utc_hour": 9},
    )

    # 1) Margin guard blocks insufficient free margin
    broker_low = mb_mod.MT5Broker()
    broker_low.mt5 = _MockMT5(free_margin=500.0)
    logs: list[tuple[str, str]] = []
    assert broker_low.place_order(
        symbol="XAUUSDm", sym_info=sym_info, timeframe="M5", sig=sig,
        entry=3600.0, lots=0.10, risk_usd=50.0, magic=20261225, on_log=lambda m, t: logs.append((m, t)),
    ) is None
    assert any("Insufficient free margin" in m for m, _ in logs)

    # 2) Successful fill records ACTUAL broker fill price & recomputed actual risk
    broker = mb_mod.MT5Broker()
    broker.mt5 = _MockMT5(free_margin=5000.0)
    order_id = broker.place_order(
        symbol="XAUUSDm", sym_info=sym_info, timeframe="M5", sig=sig,
        entry=3600.0, lots=0.10, risk_usd=50.0, magic=20261225, on_log=lambda m, t: logs.append((m, t)),
    )
    assert order_id == 777001
    assert abs(broker.position_meta[777001]["entry"] - 3600.30) < 1e-6
    assert abs(broker.position_meta[777001]["init_risk"] - 5.30) < 1e-6

    # 3) Restart-safe BE recovery: position already moved to BE must NOT divide by tiny open-SL!
    broker_restarted = mb_mod.MT5Broker()
    broker_restarted.mt5 = _MockMT5(free_margin=5000.0)
    pos_at_be = SimpleNamespace(ticket=888002, type=0, price_open=3600.0, sl=3600.75, tp=3612.0, comment="RE3")
    tick_mid = SimpleNamespace(bid=3605.0, ask=3605.2)
    params = {"style": "SCALPING", "rr_ratio": 2.0, "be_enabled": True, "be_trigger_r": 1.2, "be_lock_r": 0.15, "trail_enabled": True, "trail_start_r": 1.5, "trail_atr_mult": 1.0, "magic": 20261225}
    broker_restarted.manage_positions(symbol="XAUUSDm", sym_info=sym_info, tick=tick_mid, positions=[pos_at_be], params=params, on_log=lambda m, t: None)
    rec = broker_restarted.position_meta[888002]
    assert rec["be_done"] is True
    assert abs(rec["init_risk"] - 6.0) < 1e-6  # Recovered from (3612 - 3600) / 2.0, NOT 0.75!
    assert len(sent_sl_mods) == 0  # +5.0 / 6.0 = +0.83R < trail_start_r 1.5R -> no premature trail!

    # 4) Freeze-level guard skips SL modification when price is within freeze_lvl of TP
    tick_frozen = SimpleNamespace(bid=3611.90, ask=3612.10)  # 0.10 from TP <= freeze_lvl 0.20
    broker_restarted.manage_positions(symbol="XAUUSDm", sym_info=sym_info, tick=tick_frozen, positions=[pos_at_be], params=params, on_log=lambda m, t: None)
    assert len(sent_sl_mods) == 0


def test_real_mt5_balance_capture_and_paper_sync(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    import trading_system.execution.mt5_broker as mb_mod
    import trading_system.ui.live_trader_app as lta_mod
    from live_trader_gui import LiveTraderGUI

    monkeypatch.setattr(lta_mod, "SETTINGS_PATH", tmp_path / "settings.json")
    tmp_csv = tmp_path / "trade_journal.csv"
    _seed_sample_journal(tmp_csv)
    monkeypatch.setattr(lta_mod, "JOURNAL_PATH", tmp_csv)
    monkeypatch.setattr(lta_mod, "LESSONS_PATH", tmp_path / "lessons.json")
    monkeypatch.setattr(lta_mod, "TELEMETRY_PATH", tmp_path / "telemetry.jsonl")

    class _MockAcctMT5:
        ACCOUNT_TRADE_MODE_DEMO = 0
        ACCOUNT_TRADE_MODE_CONTEST = 1
        ACCOUNT_TRADE_MODE_REAL = 2

        def account_info(self):
            return SimpleNamespace(
                balance=2485.75,
                equity=2510.25,
                profit=24.50,
                margin_free=2100.0,
                currency="USD",
                login=55123456,
                server="Exness-MT5Real",
                trade_mode=2,
            )

    broker = mb_mod.MT5Broker()
    broker.mt5 = _MockAcctMT5()
    snap = broker.get_account_snapshot()
    assert snap is not None
    assert snap["balance"] == 2485.75
    assert snap["equity"] == 2510.25
    assert snap["currency"] == "USD"
    assert snap["account_type"] == "Real"
    assert snap["login"] == 55123456

    # PaperBroker syncs base balance to real MT5 balance while keeping realized paper P&L
    pb = PaperBroker(initial_balance=0.0)
    pb.sync_real_balance(2485.75)
    assert pb.balance == 2485.75
    assert pb.synced_from_mt5 is True
    pb.realized_pnl += 42.25
    assert abs(pb.balance - 2528.00) < 1e-6
    pb.sync_real_balance(3000.00)
    assert abs(pb.balance - 3042.25) < 1e-6

    # LiveTraderApp displays real MT5 balance in both Paper and Live modes (not fixed $10,000)
    root = tk.Tk()
    root.withdraw()
    try:
        app = LiveTraderGUI(root)
        assert app.balance_var.get() == "--"
        app._apply_account_snapshot(snap)
        app._render_idle_account_snapshot()
        assert app.balance_var.get() == "$2,485.75"
        assert app.equity_var.get() == "$2,510.25"
        assert "MT5 Real #55123456" in app.balance_sub_var.get()
        assert app.paper_broker.balance == 2485.75

        app.dry_run_var.set(False)
        app.on_dry_run_toggled()
        assert app.balance_sub_var.get() == "Live MT5 Real #55123456"
    finally:
        app._closed = True
        root.destroy()


# ------------------------------------------------------------------
# 8. Exness Cent (USC / -c) & USD (USD / -m / Raw) Dual-Account Engine
# ------------------------------------------------------------------
def test_exness_cent_and_usd_symbol_engine():
    # Base symbol & suffix extraction (must NEVER strip trailing 'C' from USTEC!)
    assert extract_base_symbol("XAUUSDc") == ("XAUUSD", "c")
    assert extract_base_symbol("XAUUSDm") == ("XAUUSD", "m")
    assert extract_base_symbol("XAUUSD") == ("XAUUSD", "")
    assert extract_base_symbol("XAUUSD.c") == ("XAUUSD", ".c")
    assert extract_base_symbol("XAUUSDC") == ("XAUUSD", "c")
    assert extract_base_symbol("eurusdc") == ("EURUSD", "c")
    assert extract_base_symbol("GBPUSDc") == ("GBPUSD", "c")
    assert extract_base_symbol("USDJPYc") == ("USDJPY", "c")
    assert extract_base_symbol("USTEC") == ("USTEC", "")
    assert extract_base_symbol("USTECm") == ("USTEC", "m")
    assert extract_base_symbol("US30") == ("US30", "")
    assert extract_base_symbol("US30m") == ("US30", "m")

    # Instrument matching across Cent, Standard, and Raw symbols
    assert symbols_same_instrument("XAUUSDc", "XAUUSDm") is True
    assert symbols_same_instrument("XAUUSDc", "XAUUSD") is True
    assert symbols_same_instrument("USTEC", "USTECm") is True
    assert symbols_same_instrument("US30", "US30m") is True
    assert symbols_same_instrument("XAUUSDc", "USTEC") is False
    assert is_cent_symbol("XAUUSDc") is True
    assert is_cent_symbol("USTEC") is False
    assert is_index_symbol("USTECm") is True
    assert is_index_symbol("XAUUSDc") is False

    # Mode adaptation
    assert adapt_symbol_for_mode("XAUUSDm", "EXNESS_CENT") == "XAUUSDc"
    assert adapt_symbol_for_mode("EURUSD", "EXNESS_CENT") == "EURUSDc"
    assert adapt_symbol_for_mode("XAUUSDc", "EXNESS_STD") == "XAUUSDm"
    assert adapt_symbol_for_mode("XAUUSDc", "USD_RAW") == "XAUUSD"
    assert adapt_symbol_for_mode("XAUUSDm", "AUTO", is_cent=True) == "XAUUSDc"
    assert adapt_symbol_for_mode("XAUUSDc", "AUTO", is_cent=False) == "XAUUSDm"

    # Cent currency & formatting
    assert is_cent_currency("USC") is True
    assert is_cent_currency("EUC") is True
    assert is_cent_currency("USD") is False
    assert is_cent_account(currency="USC", server="Exness-MT5Real12") is True
    assert is_cent_account(currency="USD", server="Exness-MT5Real12") is False
    assert cent_to_major_amount(10_000.0, "USC") == (100.0, "USD")
    assert format_money(10_000.0, "USC") == "10,000.00 USC"
    assert format_money(-25.5, "USC", signed=True) == "-25.50 USC"
    assert format_money(12.5, "USD", signed=True) == "+$12.50"
    assert format_money(-12.5, "USD", signed=True) == "-$12.50"


def test_mt5_dual_account_symbol_resolution():
    from types import SimpleNamespace
    import pytest

    class _MockBrokerMT5:
        SYMBOL_TRADE_MODE_DISABLED = 0
        SYMBOL_TRADE_MODE_CLOSEONLY = 3
        SYMBOL_TRADE_MODE_FULL = 4

        def __init__(self, currency: str, server: str, symbols: dict[str, SimpleNamespace]):
            self._currency = currency
            self._server = server
            self._symbols = symbols
            self.selected: list[str] = []

        def account_info(self):
            return SimpleNamespace(currency=self._currency, server=self._server)

        def symbol_info(self, name: str):
            return self._symbols.get(name)

        def symbols_get(self, group: str = "*"):
            needle = group.strip("*").upper()
            return tuple(info for name, info in self._symbols.items() if needle in name.upper())

        def symbol_select(self, name: str, enable: bool):
            if name in self._symbols:
                self.selected.append(name)
                return True
            return False

        def last_error(self):
            return (-1, "mock")

    # 1) Exness Cent account (USC): XAUUSDm disabled, XAUUSDc & EURUSDc full-tradeable
    cent_mt5 = _MockBrokerMT5(
        currency="USC",
        server="Exness-MT5Real9",
        symbols={
            "XAUUSDm": SimpleNamespace(name="XAUUSDm", trade_mode=0, visible=False),
            "XAUUSDc": SimpleNamespace(name="XAUUSDc", trade_mode=4, visible=True),
            "EURUSDc": SimpleNamespace(name="EURUSDc", trade_mode=4, visible=True),
            "GBPUSDc": SimpleNamespace(name="GBPUSDc", trade_mode=4, visible=True),
            "USDJPYc": SimpleNamespace(name="USDJPYc", trade_mode=4, visible=True),
            "USTEC": SimpleNamespace(name="USTEC", trade_mode=0, visible=False),
        },
    )
    resolved_xau, meta_xau = resolve_mt5_symbol(cent_mt5, "XAUUSDm", account_mode="AUTO")
    assert resolved_xau == "XAUUSDc"
    assert meta_xau["adapted"] is True and meta_xau["is_cent"] is True

    resolved_eur, _ = resolve_mt5_symbol(cent_mt5, "EURUSD", account_mode="AUTO")
    assert resolved_eur == "EURUSDc"

    discovered_cent = discover_broker_symbols(cent_mt5, is_cent=True, account_mode="AUTO")
    assert discovered_cent == ("XAUUSDc", "EURUSDc", "GBPUSDc", "USDJPYc")

    # Index on Cent account produces a clear actionable error
    with pytest.raises(RuntimeError, match="Exness Cent"):
        resolve_mt5_symbol(cent_mt5, "USTEC", account_mode="AUTO", require_tradeable=True)

    # 2) Exness Standard USD account: XAUUSDc disabled/missing, XAUUSDm & USTECm full-tradeable
    std_mt5 = _MockBrokerMT5(
        currency="USD",
        server="Exness-MT5Real3",
        symbols={
            "XAUUSDc": SimpleNamespace(name="XAUUSDc", trade_mode=0, visible=False),
            "XAUUSDm": SimpleNamespace(name="XAUUSDm", trade_mode=4, visible=True),
            "EURUSDm": SimpleNamespace(name="EURUSDm", trade_mode=4, visible=True),
            "USTECm": SimpleNamespace(name="USTECm", trade_mode=4, visible=True),
        },
    )
    resolved_std, meta_std = resolve_mt5_symbol(std_mt5, "XAUUSDc", account_mode="AUTO")
    assert resolved_std == "XAUUSDm"
    assert meta_std["adapted"] is True and meta_std["is_cent"] is False
    resolved_ustec, _ = resolve_mt5_symbol(std_mt5, "USTEC", account_mode="AUTO")
    assert resolved_ustec == "USTECm"

    # 3) Exness Pro / Raw USD account: unsuffixed XAUUSD & EURUSD full-tradeable
    raw_mt5 = _MockBrokerMT5(
        currency="USD",
        server="Exness-MT5Real5",
        symbols={
            "XAUUSD": SimpleNamespace(name="XAUUSD", trade_mode=4, visible=True),
            "EURUSD": SimpleNamespace(name="EURUSD", trade_mode=4, visible=True),
        },
    )
    resolved_raw, _ = resolve_mt5_symbol(raw_mt5, "XAUUSDc", account_mode="AUTO")
    assert resolved_raw == "XAUUSD"


def test_cent_and_small_usd_risk_and_classification():
    # Exness Cent ($100 = 10,000 USC), 0.5% risk = 50 USC, XAUUSDc SL=$5.00, tick_size=0.001, tick_val=0.10 USC
    lots_cent = calculate_dynamic_lot_size(
        balance=10_000.0,
        risk_percent=0.5,
        sl_distance_price=5.0,
        tick_value=0.10,
        tick_size=0.001,
        volume_min=0.01,
        volume_max=200.0,
        volume_step=0.01,
    )
    assert lots_cent == 0.10  # 0.10 cent lots -> 5000 ticks * 0.10 * 0.10 = 50 USC = 0.5%

    # Small USD ($100) and small Cent (1,000 USC = $10) must classify real wins/losses properly when risk_usd is known
    assert classify_outcome(1.00, risk_usd=0.50) == "WIN"
    assert classify_outcome(-0.50, risk_usd=0.50) == "LOSS"
    assert classify_outcome(0.05, risk_usd=0.50) == "BE"
    assert classify_outcome(10.0, risk_usd=5.0) == "WIN"
    assert classify_outcome(-5.0, risk_usd=5.0) == "LOSS"
    assert classify_outcome(0.40, risk_usd=5.0) == "BE"


def test_live_trader_dual_cent_and_usd_ui(tmp_path: Path, monkeypatch):
    import trading_system.ui.live_trader_app as lta_mod
    from live_trader_gui import LiveTraderGUI

    monkeypatch.setattr(lta_mod, "SETTINGS_PATH", tmp_path / "settings.json")
    monkeypatch.setattr(lta_mod, "JOURNAL_PATH", tmp_path / "empty_journal.csv")
    monkeypatch.setattr(lta_mod, "LESSONS_PATH", tmp_path / "lessons.json")
    monkeypatch.setattr(lta_mod, "TELEMETRY_PATH", tmp_path / "telemetry.jsonl")

    root = tk.Tk()
    root.withdraw()
    try:
        app = LiveTraderGUI(root)
        # Start with legacy USD symbol XAUUSDm; sync an Exness Cent (USC) snapshot
        app.symbol_var.set("XAUUSDm")
        cent_snap = {
            "balance": 10_000.0,
            "equity": 10_250.0,
            "profit": 250.0,
            "margin_free": 9_500.0,
            "currency": "USC",
            "is_cent": True,
            "login": 99887766,
            "server": "Exness-MT5Real9",
            "account_type": "Real",
            "available_symbols": ["XAUUSDc", "EURUSDc", "GBPUSDc", "USDJPYc"],
        }
        app._apply_account_snapshot(cent_snap)
        app._sync_ui_for_connected_account(log_adaptation=False)

        assert app.balance_var.get() == "10,000.00 USC"
        assert app.equity_var.get() == "10,250.00 USC"
        assert "Cent ≈ $100.00" in app.balance_sub_var.get()
        assert app.symbol_var.get() == "XAUUSDc"
        assert "EURUSDc" in app.console_tab.symbol_cb["values"]

        # Switching to EXNESS_STD converts XAUUSDc -> XAUUSDm and exposes indices
        app.account_mode_var.set("EXNESS_STD")
        app.on_account_mode_changed(log_change=False)
        assert app.symbol_var.get() == "XAUUSDm"
        assert "USTECm" in app.console_tab.symbol_cb["values"]

        # Picking an index then switching to EXNESS_CENT falls back cleanly to XAUUSDc
        app.symbol_var.set("USTECm")
        app.account_mode_var.set("EXNESS_CENT")
        app.on_account_mode_changed(log_change=False)
        assert app.symbol_var.get() == "XAUUSDc"

        # Switching to USD_RAW strips suffix cleanly -> XAUUSD
        app.account_mode_var.set("USD_RAW")
        app.on_account_mode_changed(log_change=False)
        assert app.symbol_var.get() == "XAUUSD"
    finally:
        app._closed = True
        root.destroy()
