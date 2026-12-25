"""Zero-Lookahead Multi-Strategy Backtester (100% Parity with Plugin Strategies).

Supports:
  - All registered plugins automatically (SCALPING, MICRO_SCALP, SWING, BREAKOUT, MEAN_REVERSION, AUTO_REGIME)
  - Spread cost, dynamic risk-% sizing, ATR SL clamps, Spread-Aware BE, ATR Trailing Stop
  - Max-hold Time-Stop (critical for MICRO_SCALP), MFE/MAE tracking, cooldowns & daily max-loss lock
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional

import numpy as np
import pandas as pd

from trading_system.core.models import BacktestResult, BacktestTrade, StrategyConfig
from trading_system.strategies import (
    evaluate_bar_signal,
    get_strategy_presets,
    list_strategies,
)


def _index_to_epoch_seconds(idx: pd.DatetimeIndex) -> np.ndarray:
    """Convert DatetimeIndex to Unix epoch seconds safely across pandas 2.x (ns) and 3.x (us)."""
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    return ((idx - pd.Timestamp("1970-01-01")) // pd.Timedelta("1s")).to_numpy(dtype=np.int64)


def _infer_htf_rule(df: pd.DataFrame) -> tuple[str, int]:
    if len(df) < 3:
        return "1h", 3600
    secs = _index_to_epoch_seconds(df.index)
    diffs = np.diff(secs)
    med_sec = int(np.median(diffs[diffs > 0])) if np.any(diffs > 0) else 300
    if med_sec <= 900:
        return "1h", 3600
    return "4h", 14400


def _build_closed_htf_arrays(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    rule, bar_sec = _infer_htf_rule(df)
    htf = df.resample(rule, label="left", closed="left").agg({"close": "last"}).dropna()
    if htf.empty:
        return np.array([], dtype=np.int64), np.array([], dtype=float)
    end_epochs = _index_to_epoch_seconds(htf.index) + bar_sec
    return end_epochs.astype(np.int64), htf["close"].to_numpy(dtype=float)


def run_backtest(
    df: pd.DataFrame,
    *,
    strategy: str = "SCALPING",
    initial_balance: float = 10_000.0,
    risk_percent: float = 1.0,
    spread_price: float = 0.20,
    broker_utc_offset: int = 0,
    direction: str = "BOTH",
    override_params: Optional[dict[str, Any]] = None,
    max_bars: int = 4000,
) -> BacktestResult:
    """Run a realistic zero-lookahead backtest for any registered strategy plugin."""
    if df.empty or len(df) < 120:
        return BacktestResult(strategy=strategy, final_balance=initial_balance)

    work = df.iloc[-max_bars:].copy() if len(df) > max_bars else df.copy()
    presets = get_strategy_presets()
    preset = dict(presets.get(strategy.upper(), presets["SCALPING"]))
    if override_params:
        preset.update(override_params)

    med_close = float(work["close"].median())
    if med_close > 500:
        digits, point = 3, 0.001
        eff_spread = spread_price if spread_price > 0 else 0.20
    elif med_close > 50:
        digits, point = 3, 0.001
        eff_spread = spread_price if spread_price > 0 else 0.02
    else:
        digits, point = 5, 0.00001
        eff_spread = spread_price if spread_price > 0 else 0.00015

    cfg = StrategyConfig(
        style=strategy,
        timeframe=str(preset.get("timeframe", "M5")),
        direction=direction,
        sl_mode=str(preset.get("sl_mode", "SWING_ATR")),
        swing_lookback=int(preset.get("swing_lookback", 6)),
        atr_buffer=float(preset.get("atr_buffer", 0.35)),
        min_sl_atr=float(preset.get("min_sl_atr", 0.8)),
        max_sl_atr=float(preset.get("max_sl_atr", 2.2)),
        tp_mode=str(preset.get("tp_mode", "RR")),
        rr_ratio=float(preset.get("rr_ratio", 2.0)),
        max_hold_bars=int(preset.get("max_hold_bars", 0)),
        session_filter=bool(preset.get("session_filter", True)),
        skip_ny_open_spike=bool(preset.get("skip_ny_open_spike", True)),
        avoid_rollover=True,
        require_htf_bias=True,
        point=point,
        digits=digits,
    )

    be_enabled = bool(preset.get("be_enabled", True))
    be_trigger_r = float(preset.get("be_trigger_r", 1.15))
    be_lock_r = float(preset.get("be_lock_r", 0.15))
    trail_enabled = bool(preset.get("trail_enabled", True))
    trail_start_r = float(preset.get("trail_start_r", 1.5))
    trail_atr_mult = float(preset.get("trail_atr_mult", 1.0))
    cooldown_bars = int(preset.get("cooldown_bars", 3))
    loss_cooldown_bars = int(preset.get("loss_cooldown_bars", 6))
    max_daily_trades = int(preset.get("max_daily_trades", 6))
    daily_max_loss_pct = float(preset.get("daily_max_loss_pct", 3.0))

    opens = work["open"].to_numpy(dtype=float)
    highs = work["high"].to_numpy(dtype=float)
    lows = work["low"].to_numpy(dtype=float)
    closes = work["close"].to_numpy(dtype=float)
    vols = work["volume"].to_numpy(dtype=float)
    raw_epochs = _index_to_epoch_seconds(work.index)
    utc_epochs = raw_epochs - int(broker_utc_offset) * 3600
    htf_end_epochs, htf_closes = _build_closed_htf_arrays(work)

    balance = initial_balance
    peak_balance = initial_balance
    max_dd_pct = 0.0
    equity_times: list[str] = [str(work.index[0])[:16]]
    equity_values: list[float] = [round(balance, 2)]
    trades: list[BacktestTrade] = []

    open_pos: Optional[dict[str, Any]] = None
    next_allowed_bar = 0
    cur_day: Optional[int] = None
    day_start_balance = initial_balance
    day_trades = 0
    day_locked = False
    consec_losses = 0
    max_consec_losses = 0

    n = len(work)
    warmup = max(80, min(210, n // 4))
    window_len = 260

    for i in range(warmup, n):
        bar_utc_sec = int(utc_epochs[i])
        day_id = bar_utc_sec // 86400
        if cur_day != day_id:
            cur_day = day_id
            day_start_balance = balance
            day_trades = 0
            day_locked = False

        if open_pos is not None:
            open_pos["bars_held"] += 1
            is_long = open_pos["direction"] == "LONG"
            entry = open_pos["entry"]
            sl = open_pos["sl"]
            tp = open_pos["tp"]
            init_risk = open_pos["init_risk"]
            risk_usd = open_pos["risk_usd"]
            bar_h, bar_l, bar_c = highs[i], lows[i], closes[i]

            # Update MFE / MAE on bar extremes
            fav_px = (bar_h - entry) if is_long else (entry - (bar_l + eff_spread))
            adv_px = (entry - bar_l) if is_long else ((bar_h + eff_spread) - entry)
            if init_risk > 0:
                open_pos["mfe_r"] = max(open_pos["mfe_r"], fav_px / init_risk)
                open_pos["mae_r"] = max(open_pos["mae_r"], max(0.0, adv_px / init_risk))

            exit_p: Optional[float] = None
            exit_reason = ""
            if is_long:
                if bar_l <= sl:
                    exit_p = sl
                    exit_reason = "TRAIL_HIT" if open_pos["trailed"] else ("BE_HIT" if open_pos["be_done"] else "SL_HIT")
                elif bar_h >= tp:
                    exit_p, exit_reason = tp, "TP_HIT"
            else:
                if bar_h + eff_spread >= sl:
                    exit_p = sl
                    exit_reason = "TRAIL_HIT" if open_pos["trailed"] else ("BE_HIT" if open_pos["be_done"] else "SL_HIT")
                elif bar_l + eff_spread <= tp:
                    exit_p, exit_reason = tp, "TP_HIT"

            if exit_p is None and open_pos["max_hold_bars"] > 0 and open_pos["bars_held"] >= open_pos["max_hold_bars"]:
                exit_p = bar_c if is_long else (bar_c + eff_spread)
                exit_reason = "TIME_STOP"

            if exit_p is not None:
                pnl_price = (exit_p - entry) if is_long else (entry - exit_p)
                r_mult = pnl_price / init_risk if init_risk > 0 else 0.0
                pnl_usd = r_mult * risk_usd
                balance += pnl_usd

                if abs(r_mult) <= 0.22 and pnl_usd >= -0.25 * risk_usd:
                    outcome = "BE"
                elif pnl_usd > 0:
                    outcome = "WIN"
                    consec_losses = 0
                else:
                    outcome = "LOSS"
                    consec_losses += 1
                    if consec_losses > max_consec_losses:
                        max_consec_losses = consec_losses

                trades.append(BacktestTrade(
                    open_time=open_pos["open_time"],
                    close_time=str(work.index[i])[:16],
                    strategy=open_pos["strategy"],
                    direction=open_pos["direction"],
                    entry=round(entry, digits),
                    sl=round(open_pos["init_sl"], digits),
                    tp=round(tp, digits),
                    exit_price=round(exit_p, digits),
                    risk_usd=round(risk_usd, 2),
                    pnl_usd=round(pnl_usd, 2),
                    r_mult=round(r_mult, 2),
                    outcome=outcome,
                    reason_context=open_pos["reason"],
                    mfe_r=round(open_pos["mfe_r"], 2),
                    mae_r=round(open_pos["mae_r"], 2),
                    hold_bars=open_pos["bars_held"],
                    exit_reason=exit_reason,
                ))
                equity_times.append(str(work.index[i])[:16])
                equity_values.append(round(balance, 2))

                if balance > peak_balance:
                    peak_balance = balance
                dd_pct = ((peak_balance - balance) / peak_balance * 100.0) if peak_balance > 0 else 0.0
                if dd_pct > max_dd_pct:
                    max_dd_pct = dd_pct

                cd = loss_cooldown_bars if outcome == "LOSS" else cooldown_bars
                next_allowed_bar = i + cd
                day_pnl_pct = ((balance - day_start_balance) / day_start_balance * 100.0) if day_start_balance > 0 else 0.0
                if day_pnl_pct <= -daily_max_loss_pct:
                    day_locked = True
                open_pos = None
                continue

            fav_r = fav_px / init_risk if init_risk > 0 else 0.0
            if be_enabled and not open_pos["be_done"] and fav_r >= be_trigger_r:
                lock_dist = max(be_lock_r * init_risk, 1.5 * eff_spread)
                new_sl = (entry + lock_dist) if is_long else (entry - lock_dist)
                if (is_long and new_sl > open_pos["sl"]) or ((not is_long) and new_sl < open_pos["sl"]):
                    open_pos["sl"] = new_sl
                    open_pos["be_done"] = True

            if trail_enabled and fav_r >= trail_start_r:
                tr_dist = trail_atr_mult * open_pos["atr"]
                cand_sl = (bar_c - tr_dist) if is_long else (bar_c + eff_spread + tr_dist)
                if is_long and cand_sl > open_pos["sl"] and cand_sl < bar_c:
                    open_pos["sl"] = cand_sl
                    open_pos["trailed"] = True
                elif (not is_long) and cand_sl < open_pos["sl"] and cand_sl > bar_c + eff_spread:
                    open_pos["sl"] = cand_sl
                    open_pos["trailed"] = True
            continue

        if day_locked or i < next_allowed_bar or day_trades >= max_daily_trades:
            continue

        s_idx = max(0, i - window_len)
        bar_dt = datetime.fromtimestamp(bar_utc_sec, tz=timezone.utc)
        htf_slice: Optional[np.ndarray] = None
        if len(htf_end_epochs) > 0:
            htf_k = int(np.searchsorted(htf_end_epochs, raw_epochs[i], side="right"))
            if htf_k >= 25:
                htf_slice = htf_closes[max(0, htf_k - 90) : htf_k]

        entry_bid = float(opens[i])
        entry_ask = entry_bid + eff_spread
        sig = evaluate_bar_signal(
            opens[s_idx:i], highs[s_idx:i], lows[s_idx:i], closes[s_idx:i], vols[s_idx:i],
            bar_utc_dt=bar_dt,
            entry_ask=entry_ask,
            entry_bid=entry_bid,
            cfg=cfg,
            htf_closes=htf_slice,
            utc_timestamps=utc_epochs[s_idx:i],
            fast_skip=True,
        )
        if sig.signal is None:
            continue

        entry_price = entry_ask if sig.signal == "LONG" else entry_bid
        risk_usd = balance * (risk_percent / 100.0)
        if risk_usd <= 0 or sig.risk_price <= 0:
            continue

        day_trades += 1
        open_pos = {
            "open_time": str(work.index[i])[:16],
            "strategy": sig.strategy_used,
            "direction": sig.signal,
            "entry": entry_price,
            "sl": sig.sl_price,
            "init_sl": sig.sl_price,
            "tp": sig.tp_price,
            "init_risk": sig.risk_price,
            "risk_usd": risk_usd,
            "atr": sig.atr,
            "max_hold_bars": sig.max_hold_bars,
            "bars_held": 0,
            "mfe_r": 0.0,
            "mae_r": 0.0,
            "be_done": False,
            "trailed": False,
            "reason": sig.reason_context,
        }

    res = BacktestResult(
        strategy=strategy,
        total_trades=len(trades),
        final_balance=round(balance, 2),
        net_pnl_usd=round(balance - initial_balance, 2),
        net_return_pct=round(((balance - initial_balance) / initial_balance) * 100.0, 2),
        max_drawdown_pct=round(max_dd_pct, 2),
        max_consec_losses=max_consec_losses,
        equity_times=equity_times,
        equity_values=equity_values,
        trades=trades,
    )

    if trades:
        res.wins = sum(1 for t in trades if t.outcome == "WIN")
        res.be_trades = sum(1 for t in trades if t.outcome == "BE")
        res.losses = sum(1 for t in trades if t.outcome == "LOSS")
        res.win_rate = round((res.wins / len(trades)) * 100.0, 1)
        decisive = res.wins + res.losses
        res.win_rate_excl_be = round((res.wins / decisive) * 100.0, 1) if decisive > 0 else 0.0
        gp = sum(t.pnl_usd for t in trades if t.pnl_usd > 0)
        gl = sum(abs(t.pnl_usd) for t in trades if t.pnl_usd < 0)
        res.profit_factor = round(gp / gl, 2) if gl > 0 else (99.0 if gp > 0 else 0.0)
        rs = [t.r_mult for t in trades]
        res.expectancy_r = round(float(np.mean(rs)), 3)
        r_std = float(np.std(rs))
        res.sharpe_like = round((float(np.mean(rs)) / r_std) * np.sqrt(len(rs)), 2) if r_std > 1e-9 else 0.0
        res.avg_mfe_r = round(float(np.mean([t.mfe_r for t in trades])), 2)
        res.avg_mae_r = round(float(np.mean([t.mae_r for t in trades])), 2)

    return res


def run_all_strategies_benchmark(
    df: pd.DataFrame,
    *,
    initial_balance: float = 10_000.0,
    risk_percent: float = 1.0,
    spread_price: float = 0.20,
    broker_utc_offset: int = 0,
    direction: str = "BOTH",
    max_bars: int = 4000,
) -> list[BacktestResult]:
    """Benchmark every registered strategy plugin on the exact same dataset."""
    results = [
        run_backtest(
            df,
            strategy=name,
            initial_balance=initial_balance,
            risk_percent=risk_percent,
            spread_price=spread_price,
            broker_utc_offset=broker_utc_offset,
            direction=direction,
            max_bars=max_bars,
        )
        for name in list_strategies()
    ]
    results.sort(key=lambda x: (x.total_trades >= 5, x.profit_factor, x.net_return_pct), reverse=True)
    return results
