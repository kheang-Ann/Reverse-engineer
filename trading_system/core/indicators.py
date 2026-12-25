"""Pure, Zero-Lookahead Technical Indicators & Market Structure Primitives."""

from __future__ import annotations

from datetime import datetime
from typing import Optional

import numpy as np


def ema_series(values: np.ndarray, period: int) -> np.ndarray:
    n = len(values)
    out = np.full(n, np.nan, dtype=float)
    if n == 0 or period <= 0:
        return out
    alpha = 2.0 / (period + 1.0)
    one_minus = 1.0 - alpha
    if n >= period:
        val = float(np.mean(values[:period]))
        out[:period] = val
        for i in range(period, n):
            val = alpha * values[i] + one_minus * val
            out[i] = val
    else:
        val = float(values[0])
        out[0] = val
        for i in range(1, n):
            val = alpha * values[i] + one_minus * val
            out[i] = val
    return out


def atr_series(highs: np.ndarray, lows: np.ndarray, closes: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(closes)
    if n == 0:
        return np.zeros(0, dtype=float)
    tr = np.empty(n, dtype=float)
    tr[0] = highs[0] - lows[0]
    if n > 1:
        tr[1:] = np.maximum.reduce([
            highs[1:] - lows[1:],
            np.abs(highs[1:] - closes[:-1]),
            np.abs(lows[1:] - closes[:-1]),
        ])
    atr = np.full(n, np.nan, dtype=float)
    if n < period:
        atr[:] = float(np.mean(tr))
        return atr
    val = float(np.mean(tr[:period]))
    atr[period - 1] = val
    alpha = 1.0 / period
    one_minus = 1.0 - alpha
    for i in range(period, n):
        val = one_minus * val + alpha * tr[i]
        atr[i] = val
    return atr


def rsi_series(closes: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(closes)
    rsi = np.full(n, 50.0, dtype=float)
    if n <= period:
        return rsi
    delta = np.diff(closes)
    gains = np.where(delta > 0, delta, 0.0)
    losses = np.where(delta < 0, -delta, 0.0)

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))
    rsi[period] = 100.0 if avg_loss <= 1e-12 else 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))
    alpha = 1.0 / period
    one_minus = 1.0 - alpha
    for i in range(period + 1, n):
        avg_gain = one_minus * avg_gain + alpha * gains[i - 1]
        avg_loss = one_minus * avg_loss + alpha * losses[i - 1]
        if avg_loss <= 1e-12:
            rsi[i] = 100.0 if avg_gain > 0 else 50.0
        else:
            rsi[i] = 100.0 - (100.0 / (1.0 + avg_gain / avg_loss))
    return rsi


def adx_series(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    period: int = 14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Wilder ADX, +DI, -DI."""
    n = len(closes)
    adx = np.full(n, 20.0, dtype=float)
    plus_di = np.full(n, 20.0, dtype=float)
    minus_di = np.full(n, 20.0, dtype=float)
    if n < 2 * period + 2:
        return adx, plus_di, minus_di

    up_move = np.zeros(n, dtype=float)
    dn_move = np.zeros(n, dtype=float)
    tr = np.empty(n, dtype=float)
    tr[0] = highs[0] - lows[0]
    up_move[1:] = highs[1:] - highs[:-1]
    dn_move[1:] = lows[:-1] - lows[1:]
    tr[1:] = np.maximum.reduce([
        highs[1:] - lows[1:],
        np.abs(highs[1:] - closes[:-1]),
        np.abs(lows[1:] - closes[:-1]),
    ])

    plus_dm = np.where((up_move > dn_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((dn_move > up_move) & (dn_move > 0), dn_move, 0.0)

    tr_s = float(np.sum(tr[1 : period + 1]))
    pdm_s = float(np.sum(plus_dm[1 : period + 1]))
    mdm_s = float(np.sum(minus_dm[1 : period + 1]))
    inv_p = 1.0 / period

    dx = np.zeros(n, dtype=float)
    for i in range(period, n):
        if i > period:
            tr_s = tr_s - tr_s * inv_p + tr[i]
            pdm_s = pdm_s - pdm_s * inv_p + plus_dm[i]
            mdm_s = mdm_s - mdm_s * inv_p + minus_dm[i]
        if tr_s > 1e-12:
            pdi = 100.0 * pdm_s / tr_s
            mdi = 100.0 * mdm_s / tr_s
        else:
            pdi = mdi = 0.0
        plus_di[i] = pdi
        minus_di[i] = mdi
        denom = pdi + mdi
        dx[i] = (100.0 * abs(pdi - mdi) / denom) if denom > 1e-12 else 0.0

    start = 2 * period
    val = float(np.mean(dx[period:start]))
    adx[start - 1] = val
    pm1 = period - 1
    for i in range(start, n):
        val = (val * pm1 + dx[i]) * inv_p
        adx[i] = val
    return adx, plus_di, minus_di


def compute_session_vwap(
    highs: np.ndarray,
    lows: np.ndarray,
    closes: np.ndarray,
    volumes: np.ndarray,
    utc_timestamps: Optional[np.ndarray] = None,
) -> float:
    """Compute developing intraday session VWAP strictly up to the last closed candle."""
    n = len(closes)
    if n == 0:
        return 0.0
    start_idx = max(0, n - 48)
    if utc_timestamps is not None and len(utc_timestamps) == n:
        last_day = int(utc_timestamps[-1] // 86400)
        for i in range(n - 1, -1, -1):
            if int(utc_timestamps[i] // 86400) != last_day:
                start_idx = i + 1
                break
        else:
            start_idx = 0

    tp = (highs[start_idx:] + lows[start_idx:] + closes[start_idx:]) / 3.0
    vols = np.where(volumes[start_idx:] > 0, volumes[start_idx:], 1.0)
    v = float(np.sum(vols))
    return float(np.sum(tp * vols)) / v if v > 0 else float(closes[-1])


def compute_htf_bias(htf_closes: Optional[np.ndarray]) -> tuple[int, str]:
    """Compute Higher-Timeframe trend bias from closed HTF candles."""
    if htf_closes is None or len(htf_closes) < 25:
        return 0, "NEUTRAL"
    e20 = ema_series(htf_closes, 20)
    e50 = ema_series(htf_closes, min(50, len(htf_closes) - 1))
    c = float(htf_closes[-1])
    slope_up = e20[-1] > e20[-3] if len(e20) >= 4 else True
    slope_dn = e20[-1] < e20[-3] if len(e20) >= 4 else True

    if e20[-1] > e50[-1] and c >= e50[-1] and slope_up:
        return 1, "BULL"
    if e20[-1] < e50[-1] and c <= e50[-1] and slope_dn:
        return -1, "BEAR"
    return 0, "NEUTRAL"


def classify_session_utc(utc_dt: datetime) -> tuple[str, bool, bool, bool]:
    """Return (session_name, is_prime_liquid, is_ny_open_spike, is_rollover)."""
    hr = utc_dt.hour
    minute = utc_dt.minute
    is_rollover = (hr >= 21) or (hr == 0 and minute < 30)
    is_ny_spike = (hr == 13 and minute < 15) or (hr == 12 and minute >= 55)
    is_london = (7 <= hr < 11) or (hr == 11 and minute < 30)
    is_ny = (13 <= hr < 17)
    is_prime = is_london or is_ny

    if is_rollover:
        name = "ROLLOVER"
    elif 13 <= hr < 16:
        name = "OVERLAP"
    elif is_london:
        name = "LONDON"
    elif is_ny:
        name = "NEW_YORK"
    elif 1 <= hr < 7:
        name = "ASIAN"
    else:
        name = "OFF_PEAK"
    return name, is_prime, is_ny_spike, is_rollover


def find_recent_fvg_zones(
    highs: np.ndarray,
    lows: np.ndarray,
    lookback: int = 8,
) -> tuple[Optional[tuple[float, float]], Optional[tuple[float, float]]]:
    """Find the most recent bullish or bearish FVG zone within [2 .. lookback] bars ago."""
    n = len(highs)
    bull_zone: Optional[tuple[float, float]] = None
    bear_zone: Optional[tuple[float, float]] = None
    max_s = min(lookback, n - 3)
    for s in range(2, max_s + 1):
        idx = n - s
        if bull_zone is None and lows[idx] > highs[idx - 2]:
            bull_zone = (float(highs[idx - 2]), float(lows[idx]))
        if bear_zone is None and highs[idx] < lows[idx - 2]:
            bear_zone = (float(highs[idx]), float(lows[idx - 2]))
        if bull_zone and bear_zone:
            break
    return bull_zone, bear_zone
