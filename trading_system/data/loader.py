"""Smart Data Loader supporting local OHLCV CSV/TXT, MetaTrader 5, and synthetic demo data."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from trading_system.core.config import PROJECT_ROOT
from trading_system.core.symbols import resolve_mt5_symbol


REQUIRED_COLS = ("open", "high", "low", "close", "volume")
EXCLUDED_FILENAMES = {"requirements.txt", "trade_journal.csv"}


def _detect_delimiter(file_path: Path) -> str:
    with file_path.open("r", encoding="utf-8-sig", errors="replace") as f:
        sample = "".join(f.readline() for _ in range(5))
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters="\t;,")
        return dialect.delimiter
    except csv.Error:
        if "\t" in sample:
            return "\t"
        if ";" in sample:
            return ";"
        return ","


def _looks_like_ohlcv_csv(file_path: Path) -> bool:
    name = file_path.name.lower()
    if name in EXCLUDED_FILENAMES or "journal" in name or "backup" in name:
        return False
    try:
        delim = _detect_delimiter(file_path)
        with file_path.open("r", encoding="utf-8-sig", errors="replace") as f:
            header = f.readline()
        cols = {c.strip().strip("<>").strip().lower() for c in header.split(delim)}
        return {"open", "high", "low", "close"}.issubset(cols)
    except OSError:
        return False


def _normalize_mt5_columns(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = {col: col.strip().strip("<>").strip().lower() for col in df.columns}
    df = df.rename(columns=cleaned)

    if "date" in df.columns and "time" in df.columns:
        dt_series = pd.to_datetime(
            df["date"].astype(str).str.strip() + " " + df["time"].astype(str).str.strip(),
            errors="coerce",
        )
    elif "timestamp" in df.columns:
        if pd.api.types.is_numeric_dtype(df["timestamp"]):
            dt_series = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")
        else:
            dt_series = pd.to_datetime(df["timestamp"], errors="coerce")
    elif "datetime" in df.columns:
        dt_series = pd.to_datetime(df["datetime"], errors="coerce")
    elif "time" in df.columns:
        if pd.api.types.is_numeric_dtype(df["time"]):
            dt_series = pd.to_datetime(df["time"], unit="s", errors="coerce")
        else:
            dt_series = pd.to_datetime(df["time"], errors="coerce")
    elif "date" in df.columns:
        dt_series = pd.to_datetime(df["date"], errors="coerce")
    else:
        raise ValueError(f"Could not find timestamp column(s). Found columns: {list(df.columns)}")

    if "volume" not in df.columns:
        for alias in ("tickvol", "tick_volume", "vol", "real_volume"):
            if alias in df.columns:
                df["volume"] = df[alias]
                break
        else:
            df["volume"] = 1.0

    for col in REQUIRED_COLS:
        if col not in df.columns:
            raise ValueError(f"Missing required OHLCV column '{col}'. Found columns: {list(df.columns)}")
        df[col] = pd.to_numeric(df[col], errors="coerce")

    out = df[list(REQUIRED_COLS)].copy()
    out.index = pd.DatetimeIndex(dt_series, name="timestamp")
    out = out.dropna(subset=["open", "high", "low", "close"])
    out = out[~out.index.isna()]
    out = out[~out.index.duplicated(keep="last")].sort_index()
    return out


def load_csv(file_path: Path) -> pd.DataFrame:
    delimiter = _detect_delimiter(file_path)
    df = pd.read_csv(file_path, sep=delimiter, encoding="utf-8-sig")
    if df.empty:
        raise ValueError(f"Data file is empty: {file_path}")
    return _normalize_mt5_columns(df)


def find_local_data_file(search_dir: Optional[Path] = None) -> Optional[Path]:
    directory = search_dir or PROJECT_ROOT
    candidates = sorted(
        p for p in directory.iterdir()
        if p.is_file() and p.suffix.lower() in {".csv", ".txt"} and _looks_like_ohlcv_csv(p)
    )
    return candidates[0] if candidates else None


def _load_from_mt5_with_symbol(
    symbol: str,
    n_bars: int = 10_000,
    timeframe: str = "M5",
    account_mode: str = "AUTO",
) -> tuple[pd.DataFrame, str]:
    try:
        import MetaTrader5 as mt5  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "MetaTrader5 package is not installed. Run `pip install MetaTrader5` or use CSV/Demo."
        ) from exc

    if not mt5.initialize():
        raise RuntimeError(
            f"MT5 initialize() failed: {mt5.last_error()}. "
            "Ensure MetaTrader 5 is running, logged in, and Algo Trading is enabled."
        )

    tf_map = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
    }
    mt5_tf = tf_map.get(timeframe.upper(), mt5.TIMEFRAME_M5)

    try:
        resolved, _meta = resolve_mt5_symbol(
            mt5,
            symbol,
            account_mode=account_mode,
            require_tradeable=False,
        )

        rates = None
        last_err = None
        for count in (n_bars, 5_000, 2_000, 1_000):
            if count > n_bars:
                continue
            rates = mt5.copy_rates_from_pos(resolved, mt5_tf, 0, count)
            if rates is not None and len(rates) > 0:
                break
            last_err = mt5.last_error()

        if rates is None or len(rates) == 0:
            raise RuntimeError(f"No MT5 {timeframe} rates returned for '{resolved}' ({last_err}).")
        return _normalize_mt5_columns(pd.DataFrame(rates)), resolved
    finally:
        mt5.shutdown()


def load_from_mt5(
    symbol: str,
    n_bars: int = 10_000,
    timeframe: str = "M5",
    account_mode: str = "AUTO",
) -> pd.DataFrame:
    df, _resolved = _load_from_mt5_with_symbol(
        symbol=symbol,
        n_bars=n_bars,
        timeframe=timeframe,
        account_mode=account_mode,
    )
    return df


def generate_demo_data(
    n_bars: int = 8_000,
    seed: int = 42,
    start_price: float = 3600.0,
    timeframe: str = "M5",
) -> pd.DataFrame:
    """Generate realistic multi-regime synthetic OHLCV data (trends + ranges + session vol)."""
    freq_map = {"M1": "1min", "M5": "5min", "M15": "15min", "M30": "30min", "H1": "1h", "H4": "4h"}
    freq = freq_map.get(timeframe.upper(), "5min")
    tf_scale = {"M1": 0.55, "M5": 1.0, "M15": 1.6, "M30": 2.2, "H1": 3.0, "H4": 5.2}.get(timeframe.upper(), 1.0)

    rng = np.random.default_rng(seed)
    idx = pd.date_range("2026-10-01 00:00:00", periods=n_bars, freq=freq, name="timestamp")

    hours = idx.hour.to_numpy()
    is_london_ny = ((hours >= 7) & (hours <= 11)) | ((hours >= 13) & (hours <= 17))
    vol_mult = np.where(is_london_ny, 1.55, 0.72)
    base_vol = 0.00052 * tf_scale * vol_mult

    regime_len = max(300, n_bars // 10)
    regime_cycle = [0.00014, 0.0, -0.00014, 0.0, 0.00012, -0.00011]
    drift = np.zeros(n_bars, dtype=float)
    for idx_start in range(0, n_bars, regime_len):
        reg_i = (idx_start // regime_len) % len(regime_cycle)
        drift[idx_start : idx_start + regime_len] = regime_cycle[reg_i] * tf_scale

    close = np.empty(n_bars, dtype=float)
    price = float(start_price)
    ema_ref = price
    mom = 0.0
    for i in range(n_bars):
        is_range = drift[i] == 0.0
        mr_strength = 0.045 if is_range else 0.012
        mr = -mr_strength * (price - ema_ref) / max(ema_ref, 1e-9)
        shock = rng.normal(0.0, 1.0)
        if rng.random() < 0.03:
            shock *= rng.uniform(1.8, 2.7)
        mom = 0.15 * mom + drift[i]
        ret = mom + mr + base_vol[i] * shock
        price *= float(np.exp(ret))
        ema_ref = 0.965 * ema_ref + 0.035 * price
        close[i] = price

    open_ = np.roll(close, 1)
    open_[0] = start_price

    wick_up = np.abs(rng.normal(0.0, base_vol * 0.58, size=n_bars)) * close
    wick_dn = np.abs(rng.normal(0.0, base_vol * 0.58, size=n_bars)) * close
    high = np.maximum(open_, close) + wick_up
    low = np.minimum(open_, close) - wick_dn

    bar_range = (high - low) / np.maximum(close, 1e-9)
    volume = np.round(
        (rng.lognormal(mean=4.5, sigma=0.45, size=n_bars) * vol_mult)
        * (1.0 + 260.0 * bar_range)
    ).astype(float)

    return pd.DataFrame(
        {"open": open_, "high": high, "low": low, "close": close, "volume": volume},
        index=idx,
    )


def load_data(
    *,
    demo: bool = False,
    symbol: str = "XAUUSD",
    timeframe: str = "M5",
    mt5_bars: int = 10_000,
    demo_bars: int = 8_000,
    demo_seed: int = 42,
    csv_path: Optional[Path] = None,
    source: str = "auto",
    account_mode: str = "AUTO",
) -> tuple[pd.DataFrame, str]:
    src = source.lower()
    if demo or src == "demo":
        return generate_demo_data(n_bars=demo_bars, seed=demo_seed, timeframe=timeframe), f"synthetic demo ({timeframe})"

    if src == "csv" or csv_path is not None:
        if csv_path is None:
            raise ValueError("CSV source selected, but no CSV file path was provided.")
        return load_csv(csv_path), f"CSV file ({csv_path.name})"

    if src == "mt5":
        df, resolved = _load_from_mt5_with_symbol(
            symbol=symbol, n_bars=mt5_bars, timeframe=timeframe, account_mode=account_mode
        )
        return df, f"MetaTrader 5 ({resolved}, {timeframe})"

    local_file = find_local_data_file()
    if local_file is not None:
        return load_csv(local_file), f"auto-detected file ({local_file.name})"

    df, resolved = _load_from_mt5_with_symbol(
        symbol=symbol, n_bars=mt5_bars, timeframe=timeframe, account_mode=account_mode
    )
    return df, f"MetaTrader 5 ({resolved}, {timeframe})"
