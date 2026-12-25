"""Bidirectional Outcome Labeler with Strict Zero-Lookahead Bar-Open Alignment."""

from __future__ import annotations

import numpy as np
import pandas as pd


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()


def label_outcomes(
    df: pd.DataFrame,
    *,
    swing_lookback: int = 6,
    atr_period: int = 14,
    atr_buffer: float = 0.35,
    min_sl_atr: float = 0.8,
    max_sl_atr: float = 2.5,
    rr_ratio: float = 2.0,
    lookforward: int = 36,
    be_trigger_r: float = 0.0,
    be_lock_r: float = 0.10,
) -> pd.DataFrame:
    n = len(df)
    opens = df["open"].to_numpy(dtype=float)
    highs = df["high"].to_numpy(dtype=float)
    lows = df["low"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)

    atr = compute_atr(df, period=atr_period).shift(1).to_numpy(dtype=float)
    swing_low = df["low"].shift(1).rolling(window=swing_lookback, min_periods=swing_lookback).min().to_numpy(dtype=float)
    swing_high = df["high"].shift(1).rolling(window=swing_lookback, min_periods=swing_lookback).max().to_numpy(dtype=float)

    long_target = np.zeros(n, dtype=np.int8)
    short_target = np.zeros(n, dtype=np.int8)
    long_r = np.zeros(n, dtype=float)
    short_r = np.zeros(n, dtype=float)
    long_valid = np.zeros(n, dtype=bool)
    short_valid = np.zeros(n, dtype=bool)

    start_idx = max(swing_lookback, atr_period) + 1
    end_idx = n - lookforward

    for i in range(start_idx, max(start_idx, end_idx)):
        atr_val = atr[i]
        if not np.isfinite(atr_val) or atr_val <= 0:
            continue

        entry = opens[i]
        fut_h = highs[i : i + lookforward]
        fut_l = lows[i : i + lookforward]
        fut_c = closes[i : i + lookforward]

        raw_l_sl = swing_low[i] - atr_buffer * atr_val
        l_risk = entry - raw_l_sl
        if l_risk > 0 and (l_risk / atr_val) <= max_sl_atr:
            if (l_risk / atr_val) < min_sl_atr:
                l_sl = entry - min_sl_atr * atr_val
                l_risk = min_sl_atr * atr_val
            else:
                l_sl = raw_l_sl
            long_valid[i] = True
            l_tp = entry + rr_ratio * l_risk
            cur_sl, be_done, resolved = l_sl, False, False
            for j in range(lookforward):
                if fut_l[j] <= cur_sl:
                    long_target[i] = 0
                    long_r[i] = be_lock_r if be_done else -1.0
                    resolved = True
                    break
                if fut_h[j] >= l_tp:
                    long_target[i] = 1
                    long_r[i] = rr_ratio
                    resolved = True
                    break
                if be_trigger_r > 0 and not be_done and fut_h[j] >= entry + be_trigger_r * l_risk:
                    cur_sl = entry + be_lock_r * l_risk
                    be_done = True
            if not resolved:
                long_r[i] = float(np.clip((fut_c[-1] - entry) / l_risk, -1.0, rr_ratio))

        raw_s_sl = swing_high[i] + atr_buffer * atr_val
        s_risk = raw_s_sl - entry
        if s_risk > 0 and (s_risk / atr_val) <= max_sl_atr:
            if (s_risk / atr_val) < min_sl_atr:
                s_sl = entry + min_sl_atr * atr_val
                s_risk = min_sl_atr * atr_val
            else:
                s_sl = raw_s_sl
            short_valid[i] = True
            s_tp = entry - rr_ratio * s_risk
            cur_sl, be_done, resolved = s_sl, False, False
            for j in range(lookforward):
                if fut_h[j] >= cur_sl:
                    short_target[i] = 0
                    short_r[i] = be_lock_r if be_done else -1.0
                    resolved = True
                    break
                if fut_l[j] <= s_tp:
                    short_target[i] = 1
                    short_r[i] = rr_ratio
                    resolved = True
                    break
                if be_trigger_r > 0 and not be_done and fut_l[j] <= entry - be_trigger_r * s_risk:
                    cur_sl = entry - be_lock_r * s_risk
                    be_done = True
            if not resolved:
                short_r[i] = float(np.clip((entry - fut_c[-1]) / s_risk, -1.0, rr_ratio))

    return pd.DataFrame(
        {
            "target_long": long_target,
            "target_short": short_target,
            "r_long": long_r,
            "r_short": short_r,
            "valid_long": long_valid,
            "valid_short": short_valid,
        },
        index=df.index,
    )
