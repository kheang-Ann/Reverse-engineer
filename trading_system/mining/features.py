"""Zero-Lookahead Feature Engineering Engine for Reverse-Engineering Rule Mining."""

from __future__ import annotations

import numpy as np
import pandas as pd

from trading_system.core.indicators import adx_series, atr_series, ema_series, rsi_series


def _compute_session_volume_profile(
    df: pd.DataFrame,
    *,
    broker_utc_offset: int = 0,
    n_bins: int = 24,
) -> pd.DataFrame:
    utc_index = df.index - pd.Timedelta(hours=broker_utc_offset)
    session_dates = utc_index.date

    n = len(df)
    poc_arr = np.full(n, np.nan, dtype=float)
    vah_arr = np.full(n, np.nan, dtype=float)
    val_arr = np.full(n, np.nan, dtype=float)

    typical_price = ((df["high"] + df["low"] + df["close"]) / 3.0).to_numpy(dtype=float)
    volumes = np.maximum(df["volume"].to_numpy(dtype=float), 0.0)

    boundaries = np.flatnonzero(session_dates[1:] != session_dates[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n]))

    for s, e in zip(starts, ends):
        if e - s < 2:
            poc_arr[s:e] = typical_price[s:e]
            vah_arr[s:e] = typical_price[s:e]
            val_arr[s:e] = typical_price[s:e]
            continue

        sess_tp = typical_price[s:e]
        sess_vol = volumes[s:e]
        p_min = sess_tp[0]
        p_max = sess_tp[0]
        hist = np.zeros(n_bins, dtype=float)
        edges = np.linspace(p_min, p_max, n_bins + 1)

        for k in range(e - s):
            price = sess_tp[k]
            range_changed = False
            if price < p_min:
                p_min = price
                range_changed = True
            if price > p_max:
                p_max = price
                range_changed = True

            if p_max - p_min <= 1e-12:
                poc_arr[s + k] = vah_arr[s + k] = val_arr[s + k] = price
                continue

            if range_changed or k <= 1:
                hist, edges = np.histogram(sess_tp[: k + 1], bins=n_bins, range=(p_min, p_max), weights=sess_vol[: k + 1])
            else:
                b_idx = min(n_bins - 1, int((price - p_min) / (p_max - p_min) * n_bins))
                hist[b_idx] += sess_vol[k]

            poc_idx = int(np.argmax(hist))
            poc_arr[s + k] = 0.5 * (edges[poc_idx] + edges[poc_idx + 1])

            total_vol = hist.sum()
            if total_vol <= 0:
                vah_arr[s + k], val_arr[s + k] = p_max, p_min
                continue

            target_vol = 0.70 * total_vol
            lo_idx = hi_idx = poc_idx
            cum_vol = hist[poc_idx]
            while cum_vol < target_vol and (lo_idx > 0 or hi_idx < n_bins - 1):
                next_lo = hist[lo_idx - 1] if lo_idx > 0 else -1.0
                next_hi = hist[hi_idx + 1] if hi_idx < n_bins - 1 else -1.0
                if next_hi >= next_lo:
                    hi_idx += 1
                    cum_vol += hist[hi_idx]
                else:
                    lo_idx -= 1
                    cum_vol += hist[lo_idx]

            val_arr[s + k] = edges[lo_idx]
            vah_arr[s + k] = edges[hi_idx + 1]

    return pd.DataFrame({"vp_poc": poc_arr, "vp_vah": vah_arr, "vp_val": val_arr}, index=df.index)


def _compute_htf_1h_features(df: pd.DataFrame) -> pd.DataFrame:
    df_1h = (
        df.resample("1h", label="left", closed="left")
        .agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum"))
        .dropna()
    )
    ema20_1h = df_1h["close"].ewm(span=20, adjust=False).mean()
    ema50_1h = df_1h["close"].ewm(span=50, adjust=False).mean()
    htf_feats = pd.DataFrame(
        {
            "htf_trend_bull": (ema20_1h > ema50_1h).astype(float),
            "htf_trend_bear": (ema20_1h < ema50_1h).astype(float),
            "htf_swing_high": df_1h["high"].rolling(window=10, min_periods=5).max(),
            "htf_swing_low": df_1h["low"].rolling(window=10, min_periods=5).min(),
            "htf_close": df_1h["close"],
        },
        index=df_1h.index,
    ).shift(1)
    return htf_feats.reindex(df.index, method="ffill")


def build_features(
    df: pd.DataFrame,
    *,
    broker_utc_offset: int = 0,
    sweep_lookback: int = 20,
    mss_swing_lookback: int = 10,
    mss_displacement_mult: float = 1.2,
    body_avg_period: int = 20,
    fvg_recent_bars: int = 3,
    rvol_period: int = 20,
    rvol_threshold: float = 1.5,
    vp_bins: int = 24,
) -> pd.DataFrame:
    o = df["open"].shift(1)
    h = df["high"].shift(1)
    l = df["low"].shift(1)
    c = df["close"].shift(1)
    v = df["volume"].shift(1)

    feats = pd.DataFrame(index=df.index)
    utc_hour = (df.index - pd.Timedelta(hours=broker_utc_offset)).hour
    feats["sess_london_open"] = ((utc_hour >= 7) & (utc_hour < 11)).astype(float)
    feats["sess_ny_open"] = ((utc_hour >= 13) & (utc_hour < 17)).astype(float)
    feats["sess_overlap"] = ((utc_hour >= 13) & (utc_hour < 16)).astype(float)

    prev_sh = h.shift(1).rolling(window=sweep_lookback, min_periods=sweep_lookback).max()
    prev_sl = l.shift(1).rolling(window=sweep_lookback, min_periods=sweep_lookback).min()
    feats["smc_bull_sweep"] = ((l < prev_sl) & (c > prev_sl)).astype(float)
    feats["smc_bear_sweep"] = ((h > prev_sh) & (c < prev_sh)).astype(float)

    body = (c - o).abs()
    avg_body = body.rolling(window=body_avg_period, min_periods=body_avg_period).mean()
    is_disp = body > (mss_displacement_mult * avg_body)
    mss_high = h.shift(1).rolling(window=mss_swing_lookback, min_periods=mss_swing_lookback).max()
    mss_low = l.shift(1).rolling(window=mss_swing_lookback, min_periods=mss_swing_lookback).min()
    feats["smc_bull_mss"] = ((c > mss_high) & (c > o) & is_disp).astype(float)
    feats["smc_bear_mss"] = ((c < mss_low) & (c < o) & is_disp).astype(float)

    feats["smc_bull_fvg_recent"] = (l > h.shift(2)).astype(float).rolling(window=fvg_recent_bars, min_periods=1).max()
    feats["smc_bear_fvg_recent"] = (h < l.shift(2)).astype(float).rolling(window=fvg_recent_bars, min_periods=1).max()

    vol_sma = v.rolling(window=rvol_period, min_periods=rvol_period).mean()
    feats["rel_volume"] = v / vol_sma.replace(0, np.nan)
    feats["rvol_spike"] = (feats["rel_volume"] > rvol_threshold).astype(float)

    vp = _compute_session_volume_profile(df, broker_utc_offset=broker_utc_offset, n_bins=vp_bins).shift(1)
    safe_close = c.replace(0, np.nan)
    feats["vp_dist_poc_pct"] = (c - vp["vp_poc"]) / safe_close * 100.0
    feats["vp_above_vah"] = (c > vp["vp_vah"]).astype(float)
    feats["vp_below_val"] = (c < vp["vp_val"]).astype(float)
    feats["vp_inside_va"] = ((c >= vp["vp_val"]) & (c <= vp["vp_vah"])).astype(float)

    htf = _compute_htf_1h_features(df)
    feats["htf_trend_bull"] = htf["htf_trend_bull"]
    feats["htf_trend_bear"] = htf["htf_trend_bear"]
    feats["htf_dist_high_pct"] = (htf["htf_swing_high"] - c) / safe_close * 100.0
    feats["htf_dist_low_pct"] = (c - htf["htf_swing_low"]) / safe_close * 100.0

    raw_h = df["high"].to_numpy(dtype=float)
    raw_l = df["low"].to_numpy(dtype=float)
    raw_c = df["close"].to_numpy(dtype=float)

    ema21 = pd.Series(ema_series(raw_c, 21), index=df.index).shift(1)
    ema50 = pd.Series(ema_series(raw_c, 50), index=df.index).shift(1)
    atr14 = pd.Series(atr_series(raw_h, raw_l, raw_c, 14), index=df.index).shift(1).replace(0, np.nan)
    rsi14 = pd.Series(rsi_series(raw_c, 14), index=df.index).shift(1)
    adx14_raw, _, _ = adx_series(raw_h, raw_l, raw_c, 14)
    adx14 = pd.Series(adx14_raw, index=df.index).shift(1)

    bb_mid = c.rolling(window=20, min_periods=20).mean()
    bb_std = c.rolling(window=20, min_periods=20).std(ddof=0).replace(0, np.nan)

    feats["ema_trend_bull"] = ((ema21 > ema50) & (c > ema50)).astype(float)
    feats["ema_trend_bear"] = ((ema21 < ema50) & (c < ema50)).astype(float)
    feats["dist_ema21_atr"] = (c - ema21) / atr14
    feats["rsi_14"] = rsi14
    feats["adx_14"] = adx14
    feats["bb_zscore"] = (c - bb_mid) / bb_std
    feats["pullback_near_ema"] = ((c - ema21).abs() <= 0.85 * atr14).astype(float)

    candle_range = (h - l).replace(0, np.nan)
    feats["candle_body_ratio"] = body / candle_range
    feats["candle_is_bull"] = (c > o).astype(float)
    return feats
