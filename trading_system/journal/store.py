"""Thread-Safe Trade Journal CSV Store + Rich JSONL Telemetry Store."""

from __future__ import annotations

import csv
import json
import shutil
import threading
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from trading_system.core.config import JOURNAL_PATH, TELEMETRY_PATH
from trading_system.core.models import TradeTelemetry


JOURNAL_HEADERS = [
    "timestamp",
    "ticket",
    "symbol",
    "timeframe",
    "style",
    "direction",
    "lots",
    "entry_price",
    "sl",
    "tp",
    "exit_price",
    "profit",
    "outcome",
    "mode",
    "reason_context",
]

_JOURNAL_LOCK = threading.Lock()
_TELEMETRY_LOCK = threading.Lock()


def safe_float(val: Any) -> Optional[float]:
    if val is None:
        return None
    s = str(val).strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_timestamp(val: str) -> Optional[datetime]:
    s = (val or "").strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y/%m/%d %H:%M:%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def ensure_journal_file(path: Path = JOURNAL_PATH) -> None:
    with _JOURNAL_LOCK:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(JOURNAL_HEADERS)


def load_existing_close_tickets(path: Path = JOURNAL_PATH) -> set[str]:
    """Return set of already-logged closed deal tickets to prevent restart duplicates."""
    tickets: set[str] = set()
    if not path.exists():
        return tickets
    with _JOURNAL_LOCK:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for row in csv.DictReader(f):
                out = (row.get("outcome") or "").strip().upper()
                tkt = (row.get("ticket") or "").strip()
                if out and out != "OPEN" and tkt:
                    tickets.add(tkt)
    return tickets


def classify_outcome(
    net_profit: float,
    *,
    risk_usd: Optional[float] = None,
    be_abs_threshold: float = 2.0,
) -> str:
    """Classify a closed trade honestly into WIN, BE, or LOSS."""
    if risk_usd is not None and risk_usd > 0:
        be_band = max(0.05, 0.12 * risk_usd)
    else:
        be_band = be_abs_threshold
    if abs(net_profit) <= be_band:
        return "BE"
    return "WIN" if net_profit > 0 else "LOSS"


def append_journal_row(
    row: dict[str, Any],
    path: Path = JOURNAL_PATH,
    deduplicate_close: bool = True,
) -> bool:
    """Thread-safe append to trade_journal.csv with closed-ticket deduplication."""
    ensure_journal_file(path)
    out = str(row.get("outcome", "")).strip().upper()
    tkt = str(row.get("ticket", "")).strip()

    with _JOURNAL_LOCK:
        if deduplicate_close and out and out != "OPEN" and tkt and tkt != "DRY":
            with path.open("r", encoding="utf-8", errors="replace") as f:
                for existing in csv.DictReader(f):
                    if (existing.get("outcome") or "").strip().upper() != "OPEN" and (existing.get("ticket") or "").strip() == tkt:
                        return False

        with path.open("a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=JOURNAL_HEADERS)
            writer.writerow({k: row.get(k, "") for k in JOURNAL_HEADERS})
    return True


def read_journal_rows(path: Path = JOURNAL_PATH) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with _JOURNAL_LOCK:
        with path.open("r", encoding="utf-8", errors="replace") as f:
            return list(csv.DictReader(f))


def repair_journal_file(path: Path = JOURNAL_PATH) -> tuple[Path, int, int]:
    """Create a timestamped backup, remove duplicate closed rows, and fix mislabeled BE rows."""
    if not path.exists():
        raise FileNotFoundError(f"Journal file not found: {path}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = path.with_name(f"{path.stem}.backup_{stamp}{path.suffix}")

    with _JOURNAL_LOCK:
        shutil.copy2(path, backup_path)
        with path.open("r", encoding="utf-8", errors="replace") as f:
            rows = list(csv.DictReader(f))

        cleaned: list[dict[str, str]] = []
        seen_close_tickets: set[str] = set()
        dups_removed = 0
        be_fixed = 0

        for row in rows:
            out = (row.get("outcome") or "").strip().upper()
            tkt = (row.get("ticket") or "").strip()
            if out == "OPEN":
                cleaned.append(row)
                continue

            key = tkt if (tkt and tkt != "DRY") else f"{row.get('timestamp')}|{row.get('direction')}|{row.get('exit_price')}|{row.get('profit')}"
            if key in seen_close_tickets:
                dups_removed += 1
                continue
            seen_close_tickets.add(key)

            p = safe_float(row.get("profit"))
            if p is not None:
                honest = classify_outcome(p)
                if honest == "BE" and out != "BE":
                    row["outcome"] = "BE"
                    be_fixed += 1
            cleaned.append(row)

        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=JOURNAL_HEADERS)
            writer.writeheader()
            for r in cleaned:
                writer.writerow({k: r.get(k, "") for k in JOURNAL_HEADERS})

    return backup_path, dups_removed, be_fixed


# ---------------------------------------------------------------------------
# Rich JSONL Telemetry Store (MFE / MAE / Entry Indicators / Trader Notes)
# ---------------------------------------------------------------------------
def append_telemetry(record: TradeTelemetry, path: Path = TELEMETRY_PATH) -> None:
    """Append a structured closed-trade telemetry event to trade_telemetry.jsonl."""
    with _TELEMETRY_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def load_telemetry(path: Path = TELEMETRY_PATH) -> list[TradeTelemetry]:
    """Load all structured trade telemetry records safely."""
    if not path.exists():
        return []
    records: list[TradeTelemetry] = []
    with _TELEMETRY_LOCK:
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
                records.append(TradeTelemetry(**data))
            except Exception:
                continue
    return records


def save_trader_note(ticket: str, note: str, path: Path = TELEMETRY_PATH) -> bool:
    """Attach or update a trader reflection note on a telemetry trade record."""
    if not path.exists():
        return False
    updated = False
    with _TELEMETRY_LOCK:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        out_lines: list[str] = []
        for line in lines:
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
                if str(obj.get("ticket", "")) == str(ticket):
                    obj["trader_note"] = note.strip()
                    updated = True
                out_lines.append(json.dumps(obj, ensure_ascii=False))
            except Exception:
                out_lines.append(line)
        if updated:
            path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return updated
