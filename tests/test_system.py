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


# ------------------------------------------------------------------
# 2. Forensic Journal & Closed-Loop Adaptive Learner
# ------------------------------------------------------------------
def test_journal_analysis_and_repair(tmp_path: Path):
    a = analyze_journal(JOURNAL_PATH)
    assert a.unique_close_count == 31
    assert a.duplicate_close_count == 7
    assert a.mislabeled_be_count == 7
    assert abs(a.true_net_pnl - (-2327.95)) < 0.05

    assert classify_outcome(0.13) == "BE"
    assert classify_outcome(-0.65) == "BE"
    assert classify_outcome(162.25) == "WIN"

    tmp_csv = tmp_path / "trade_journal.csv"
    shutil.copy2(JOURNAL_PATH, tmp_csv)
    backup, dups, be_fixed = repair_journal_file(tmp_csv)
    assert backup.exists() and dups == 7 and be_fixed == 7
    assert load_existing_close_tickets(tmp_csv)
    assert append_journal_row({"ticket": "4711387419", "outcome": "WIN", "profit": "453.85"}, path=tmp_csv) is False


def test_closed_loop_adaptive_learner_and_risk_guard(tmp_path: Path):
    tmp_csv = tmp_path / "trade_journal.csv"
    tmp_tel = tmp_path / "trade_telemetry.jsonl"
    tmp_lessons = tmp_path / "lessons_learned.json"
    tmp_report = tmp_path / "learning_report.md"
    shutil.copy2(JOURNAL_PATH, tmp_csv)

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

    # Oversized SL blocked on XAUUSDm / XAUUSD, but NOT falsely blocked on USTEC!
    d_sl = rm.evaluate_entry(strategy="SCALPING", side="SHORT", utc_hour=8, sl_distance_price=14.0, spread_pts=150, active_directions=[], params=base_params, symbol="XAUUSDm")
    assert d_sl.allowed is False and "learned cap" in d_sl.reason.lower()
    d_sl_xau = rm.evaluate_entry(strategy="SCALPING", side="SHORT", utc_hour=8, sl_distance_price=14.0, spread_pts=30, active_directions=[], params=base_params, symbol="XAUUSD")
    assert d_sl_xau.allowed is False and "learned cap" in d_sl_xau.reason.lower()
    d_sl_ustec = rm.evaluate_entry(strategy="BREAKOUT", side="SHORT", utc_hour=8, sl_distance_price=45.0, spread_pts=200, active_directions=[], params=base_params, symbol="USTEC")
    assert d_sl_ustec.allowed is True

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
