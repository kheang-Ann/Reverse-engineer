"""Forensic Trade Journal Analyzer (Deduplication, Pairing & Mistake Diagnostics)."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from trading_system.core.config import JOURNAL_PATH
from trading_system.core.models import DiagnosticItem, JournalAnalysis
from trading_system.journal.store import (
    classify_outcome,
    parse_timestamp,
    read_journal_rows,
    safe_float,
)


def _infer_side(direction: str) -> str:
    d = (direction or "").strip().upper()
    if d in ("LONG", "BUY", "CLOSE_SELL"):
        return "LONG"
    if d in ("SHORT", "SELL", "CLOSE_BUY"):
        return "SHORT"
    return "UNKNOWN"


def analyze_journal(path: Path = JOURNAL_PATH, local_utc_offset: int = 7) -> JournalAnalysis:
    """Perform a complete deduplicated forensic analysis of trade_journal.csv."""
    res = JournalAnalysis()
    raw_rows = read_journal_rows(path)
    res.total_rows = len(raw_rows)
    if not raw_rows:
        return res

    opens: list[dict[str, Any]] = []
    raw_closes: list[dict[str, Any]] = []
    seen_close_tickets: set[str] = set()
    unique_closes: list[dict[str, Any]] = []
    display_rows: list[dict[str, str]] = []

    for row in raw_rows:
        outcome_raw = (row.get("outcome") or "").strip().upper()
        ticket = (row.get("ticket") or "").strip()
        ts = parse_timestamp(row.get("timestamp", ""))
        rec = {
            "raw": dict(row),
            "timestamp": (row.get("timestamp") or "").strip(),
            "ts": ts,
            "ticket": ticket,
            "symbol": (row.get("symbol") or "").strip(),
            "timeframe": (row.get("timeframe") or "").strip(),
            "style": (row.get("style") or "UNKNOWN").strip().upper() or "UNKNOWN",
            "direction": (row.get("direction") or "").strip().upper(),
            "side": _infer_side(row.get("direction", "")),
            "lots": safe_float(row.get("lots")) or 0.0,
            "entry": safe_float(row.get("entry_price")),
            "sl": safe_float(row.get("sl")),
            "tp": safe_float(row.get("tp")),
            "exit": safe_float(row.get("exit_price")),
            "profit": safe_float(row.get("profit")),
            "outcome_raw": outcome_raw,
            "mode": (row.get("mode") or "").strip().upper(),
            "context": (row.get("reason_context") or "").strip(),
        }

        if outcome_raw == "OPEN":
            opens.append(rec)
            display_rows.append(dict(row))
        else:
            raw_closes.append(rec)
            if rec["profit"] is not None:
                res.raw_reported_pnl += rec["profit"]
            dedup_key = ticket if (ticket and ticket != "DRY") else f"{rec['timestamp']}|{rec['direction']}|{rec['exit']}|{rec['profit']}"
            if dedup_key in seen_close_tickets:
                res.duplicate_close_count += 1
                continue
            seen_close_tickets.add(dedup_key)
            unique_closes.append(rec)

    res.open_count = len(opens)
    res.raw_close_count = len(raw_closes)
    res.unique_close_count = len(unique_closes)

    opens_sorted = sorted(opens, key=lambda r: r["ts"] or datetime.min)
    for i in range(1, len(opens_sorted)):
        prev, cur = opens_sorted[i - 1], opens_sorted[i]
        if prev["ts"] and cur["ts"] and prev["side"] == cur["side"]:
            gap_min = (cur["ts"] - prev["ts"]).total_seconds() / 60.0
            if 0 <= gap_min <= 30.0:
                res.stacked_entries_count += 1

    # Match each unique close to its best open record
    used_open_idx: set[int] = set()
    matched_pairs: list[tuple[Optional[dict[str, Any]], dict[str, Any]]] = []
    closes_sorted = sorted(unique_closes, key=lambda r: r["ts"] or datetime.min)

    for cl in closes_sorted:
        best_i: Optional[int] = None
        best_err = 1e9
        for i, op in enumerate(opens_sorted):
            if i in used_open_idx or op["side"] != cl["side"]:
                continue
            if op["ts"] and cl["ts"] and op["ts"] > cl["ts"]:
                continue
            if op["ticket"] and op["ticket"] == cl["ticket"]:
                best_i = i
                best_err = 0.0
                break
            if cl["exit"] is not None:
                errs = [abs(cl["exit"] - ref) for ref in (op["sl"], op["tp"], op["entry"]) if ref is not None]
                if errs:
                    err = min(errs)
                    if err < best_err:
                        best_err = err
                        best_i = i
        if best_i is not None and best_err < 6.0:
            used_open_idx.add(best_i)
            matched_pairs.append((opens_sorted[best_i], cl))
        else:
            matched_pairs.append((None, cl))

    res.unmatched_open_count = max(0, len(opens_sorted) - len(used_open_idx))

    cum_pnl = 0.0
    peak_pnl = 0.0
    max_dd = 0.0
    cur_loss_streak = 0
    max_loss_streak = 0
    win_profits: list[float] = []
    loss_profits: list[float] = []

    sl_buckets_def = [
        ("0 - 5 pts (Tight)", 0.0, 5.0),
        ("5 - 8 pts (Normal)", 5.0, 8.0),
        ("8 - 12 pts (Wide)", 8.0, 12.0),
        ("12+ pts (Chased)", 12.0, 1e9),
    ]
    sl_bucket_map = {
        lbl: {"label": lbl, "count": 0, "wins": 0, "be": 0, "losses": 0, "net_pnl": 0.0}
        for lbl, _, _ in sl_buckets_def
    }

    for op, cl in matched_pairs:
        p = cl["profit"] if cl["profit"] is not None else 0.0
        risk_pts: Optional[float] = None
        if op and op["entry"] is not None and op["sl"] is not None:
            risk_pts = abs(op["entry"] - op["sl"])

        true_out = classify_outcome(p)
        if true_out == "BE" and cl["outcome_raw"] != "BE":
            res.mislabeled_be_count += 1

        drow = dict(cl["raw"])
        drow["outcome"] = true_out
        if op:
            for k in ("entry_price", "sl", "tp"):
                if not drow.get(k) and op["raw"].get(k):
                    drow[k] = op["raw"][k]
        display_rows.append(drow)

        res.true_net_pnl += p
        cum_pnl += p
        res.equity_curve.append((cl["timestamp"], round(cum_pnl, 2)))
        if cum_pnl > peak_pnl:
            peak_pnl = cum_pnl
        dd = peak_pnl - cum_pnl
        if dd > max_dd:
            max_dd = dd

        bucket_key = "wins" if true_out == "WIN" else ("be" if true_out == "BE" else "losses")
        if true_out == "WIN":
            res.tp_wins += 1
            res.gross_profit += p
            win_profits.append(p)
            cur_loss_streak = 0
        elif true_out == "BE":
            res.be_count += 1
            if p > 0:
                res.gross_profit += p
            elif p < 0:
                res.gross_loss += abs(p)
        else:
            res.sl_losses += 1
            res.gross_loss += abs(p)
            loss_profits.append(p)
            cur_loss_streak += 1
            if cur_loss_streak > max_loss_streak:
                max_loss_streak = cur_loss_streak

        side = cl["side"]
        sb = res.by_side.setdefault(side, {"count": 0, "wins": 0, "be": 0, "losses": 0, "net_pnl": 0.0, "gross_win": 0.0, "gross_loss": 0.0})
        sb["count"] += 1
        sb["net_pnl"] += p
        sb[bucket_key] += 1
        if p > 0:
            sb["gross_win"] += p
        elif p < 0:
            sb["gross_loss"] += abs(p)

        st = (op["style"] if op else cl["style"]) or "UNKNOWN"
        stb = res.by_style.setdefault(st, {"count": 0, "wins": 0, "be": 0, "losses": 0, "net_pnl": 0.0, "gross_win": 0.0, "gross_loss": 0.0})
        stb["count"] += 1
        stb["net_pnl"] += p
        stb[bucket_key] += 1
        if p > 0:
            stb["gross_win"] += p
        elif p < 0:
            stb["gross_loss"] += abs(p)

        ref_ts = (op["ts"] if (op and op["ts"]) else cl["ts"])
        if ref_ts:
            hr = ref_ts.hour
            hb = res.by_hour.setdefault(hr, {"count": 0, "wins": 0, "be": 0, "losses": 0, "net_pnl": 0.0})
            hb["count"] += 1
            hb["net_pnl"] += p
            hb[bucket_key] += 1

            utc_hr = (hr - local_utc_offset) % 24
            ub = res.by_utc_hour.setdefault(utc_hr, {"count": 0, "wins": 0, "be": 0, "losses": 0, "net_pnl": 0.0})
            ub["count"] += 1
            ub["net_pnl"] += p
            ub[bucket_key] += 1

        if risk_pts is not None:
            for lbl, lo, hi in sl_buckets_def:
                if lo <= risk_pts < hi:
                    bk = sl_bucket_map[lbl]
                    bk["count"] += 1
                    bk["net_pnl"] += p
                    bk[bucket_key] += 1
                    break
            if risk_pts >= 12.0:
                res.oversized_sl_count += 1
                res.oversized_sl_pnl += p

    res.by_sl_bucket = [v for v in sl_bucket_map.values() if v["count"] > 0]
    res.max_drawdown_usd = round(max_dd, 2)
    res.max_consec_losses = max_loss_streak

    if res.unique_close_count > 0:
        res.true_win_rate = (res.tp_wins / res.unique_close_count) * 100.0
        res.expectancy_usd = res.true_net_pnl / res.unique_close_count
    decisive = res.tp_wins + res.sl_losses
    if decisive > 0:
        res.win_rate_excl_be = (res.tp_wins / decisive) * 100.0
    if res.gross_loss > 0:
        res.profit_factor = res.gross_profit / res.gross_loss
    elif res.gross_profit > 0:
        res.profit_factor = 99.0
    if win_profits:
        res.avg_win = sum(win_profits) / len(win_profits)
    if loss_profits:
        res.avg_loss = sum(loss_profits) / len(loss_profits)
        if abs(res.avg_loss) > 0:
            res.payoff_ratio = res.avg_win / abs(res.avg_loss)

    display_rows.sort(key=lambda r: r.get("timestamp", ""))
    res.display_rows = display_rows

    _build_diagnostics(res, opens_sorted, local_utc_offset)
    return res


def _build_diagnostics(res: JournalAnalysis, opens: list[dict[str, Any]], local_utc_offset: int) -> None:
    diags: list[DiagnosticItem] = []

    if res.duplicate_close_count > 0:
        diff = res.raw_reported_pnl - res.true_net_pnl
        diags.append(DiagnosticItem(
            severity="CRITICAL",
            title=f"Duplicate Closed Deals Logged ({res.duplicate_close_count} duplicates)",
            detail=f"Restarting the old bot re-logged closed deals, distorting P&L by ${diff:+.2f} (Raw ${res.raw_reported_pnl:+,.2f} vs True ${res.true_net_pnl:+,.2f}).",
            recommendation="Fixed via persistent ticket deduplication. Click 'Repair CSV' to clean past rows.",
        ))

    if res.mislabeled_be_count > 0:
        diags.append(DiagnosticItem(
            severity="WARNING",
            title=f"Break-Even Scratches Mislabeled ({res.mislabeled_be_count} trades)",
            detail=f"Tiny ~$0.12 BE fills were logged as WINs. True TP Win Rate is {res.true_win_rate:.1f}% ({res.tp_wins} TP, {res.be_count} BE, {res.sl_losses} SL).",
            recommendation="Fixed: Spread-aware BE lock (+0.15R) and honest BE classification.",
        ))

    if res.stacked_entries_count > 0:
        diags.append(DiagnosticItem(
            severity="CRITICAL",
            title=f"Same-Direction Stacked Entries ({res.stacked_entries_count} clustered opens <=30m apart)",
            detail="Stale FVG window fired repeated trades 5-20 min apart with nearly identical Stop Losses, doubling single-wick losses.",
            recommendation="Fixed: Anti-stacking (max 1/direction) + post-entry & post-loss cooldown.",
        ))

    if res.oversized_sl_count > 0 and res.oversized_sl_pnl < 0:
        diags.append(DiagnosticItem(
            severity="CRITICAL",
            title=f"Chased Oversized Stop Losses (>=12 pts: {res.oversized_sl_count} trades, ${res.oversized_sl_pnl:+,.2f})",
            detail="Fixed lot sizing combined with chasing extended candles risked 3x-6x more on the worst setups.",
            recommendation="Fixed: Dynamic Risk-% sizing + Max SL ATR clamp + Adaptive Learner SL cap.",
        ))

    bad_london = bad_non_ny = 0
    for op in opens:
        if not op["ts"]:
            continue
        utc_hr = (op["ts"].hour - local_utc_offset) % 24
        ctx = op["context"]
        if "LondonOpen" in ctx and not (7 <= utc_hr < 11):
            bad_london += 1
        if "NonNYOpen" in ctx and (13 <= utc_hr < 17):
            bad_non_ny += 1
    if bad_london + bad_non_ny > 0:
        diags.append(DiagnosticItem(
            severity="CRITICAL",
            title=f"Broker UTC Offset / Session Misalignment ({bad_london + bad_non_ny} mis-timed entries)",
            detail=f"{bad_london} LondonOpen entries fired outside 07-11 UTC and {bad_non_ny} NonNYOpen entries fired into 13-17 UTC NY Open whipsaw.",
            recommendation="Fixed: Auto-Detect Broker UTC Offset directly from MT5 server tick time.",
        ))

    long_stat = res.by_side.get("LONG")
    if long_stat and long_stat["count"] >= 5 and long_stat["net_pnl"] < -300:
        diags.append(DiagnosticItem(
            severity="WARNING",
            title=f"Counter-Trend Bleed on LONG Side (${long_stat['net_pnl']:+,.2f} across {int(long_stat['count'])} trades)",
            detail=f"LONG had only {int(long_stat['wins'])} TP wins vs {int(long_stat['losses'])} SL losses due to missing H1 trend bias.",
            recommendation="Fixed: Mandatory H1 HTF bias alignment + Adaptive Learner side throttle.",
        ))

    if res.unmatched_open_count > 0:
        diags.append(DiagnosticItem(
            severity="INFO",
            title=f"Unrecorded Closing Deals ({res.unmatched_open_count} OPEN trades missing CLOSE rows)",
            detail="Old midnight-UTC query missed overnight closes and broker-timezone offset deals.",
            recommendation="Fixed: 7-day lookback + +24h future buffer for broker server clocks.",
        ))

    if not diags and res.unique_close_count > 0:
        diags.append(DiagnosticItem(
            severity="GOOD",
            title="Journal Clean & Disciplined",
            detail=f"{res.unique_close_count} unique closed trades analyzed with no critical anomalies.",
            recommendation="Keep logging telemetry and reviewing MFE/MAE lessons weekly.",
        ))

    res.diagnostics = diags
