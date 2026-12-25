"""Closed-Loop Adaptive Learning & Self-Improvement Engine.

Learns directly from past mistakes recorded in `trade_journal.csv` and
`trade_telemetry.jsonl` (including MFE, MAE, UTC hour, side, strategy, and SL size),
persists structured guardrails into `lessons_learned.json`, feeds those guardrails
back into `RiskManager` in real time, and generates `learning_report.md`.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Optional

from trading_system.core.config import (
    JOURNAL_PATH,
    LEARNING_REPORT_PATH,
    LESSONS_PATH,
    TELEMETRY_PATH,
)
from trading_system.core.models import JournalAnalysis, TradeTelemetry
from trading_system.journal.analyzer import analyze_journal
from trading_system.journal.store import load_telemetry


def _detect_local_utc_offset() -> int:
    try:
        offset = datetime.now().astimezone().utcoffset() or timedelta(0)
        return int(round(offset.total_seconds() / 3600.0))
    except Exception:
        return 0


def _symbol_matches_cap(symbol: str, cap_symbols: list[str]) -> bool:
    """Return True if `symbol` belongs to the instrument family that learned the price SL cap."""
    if not symbol or not cap_symbols:
        return True
    s = "".join(ch for ch in symbol.upper() if ch.isalnum())
    for raw in cap_symbols:
        c = "".join(ch for ch in raw.upper() if ch.isalnum())
        if not c:
            continue
        if s == c:
            return True
        if len(s) >= 6 and len(c) >= 6 and s[:6] == c[:6]:
            return True
    return False


@dataclass
class LessonRecord:
    lesson_id: str
    category: str  # TIME_FILTER, SL_CAP, SIDE_THROTTLE, STRATEGY_HEALTH, BE_TUNING, MFE_MAE
    severity: str  # CRITICAL, WARNING, INFO, GOOD
    title: str
    evidence: str
    action: str
    auto_applied: bool = False


@dataclass
class LearnedGuardrails:
    """Persisted adaptive rules derived empirically from past trade performance."""

    updated_at: str = ""
    total_trades_analyzed: int = 0
    telemetry_trades_analyzed: int = 0
    blocked_utc_hours: list[int] = field(default_factory=list)
    side_risk_multipliers: dict[str, float] = field(default_factory=lambda: {"LONG": 1.0, "SHORT": 1.0})
    strategy_risk_multipliers: dict[str, float] = field(default_factory=dict)
    max_sl_price_cap: Optional[float] = None
    max_sl_cap_symbols: list[str] = field(default_factory=list)
    recommended_be_trigger_r: Optional[float] = None
    avg_mfe_r_winners: float = 0.0
    avg_mfe_r_losers: float = 0.0
    avg_mae_r_winners: float = 0.0
    lessons: list[LessonRecord] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LearnedGuardrails":
        lessons = [LessonRecord(**l) for l in data.get("lessons", []) if isinstance(l, dict)]
        return cls(
            updated_at=str(data.get("updated_at", "")),
            total_trades_analyzed=int(data.get("total_trades_analyzed", 0)),
            telemetry_trades_analyzed=int(data.get("telemetry_trades_analyzed", 0)),
            blocked_utc_hours=[int(h) for h in data.get("blocked_utc_hours", [])],
            side_risk_multipliers={k: float(v) for k, v in data.get("side_risk_multipliers", {"LONG": 1.0, "SHORT": 1.0}).items()},
            strategy_risk_multipliers={k: float(v) for k, v in data.get("strategy_risk_multipliers", {}).items()},
            max_sl_price_cap=float(data["max_sl_price_cap"]) if data.get("max_sl_price_cap") is not None else None,
            max_sl_cap_symbols=[str(s) for s in data.get("max_sl_cap_symbols", []) if str(s).strip()],
            recommended_be_trigger_r=float(data["recommended_be_trigger_r"]) if data.get("recommended_be_trigger_r") is not None else None,
            avg_mfe_r_winners=float(data.get("avg_mfe_r_winners", 0.0)),
            avg_mfe_r_losers=float(data.get("avg_mfe_r_losers", 0.0)),
            avg_mae_r_winners=float(data.get("avg_mae_r_winners", 0.0)),
            lessons=lessons,
        )


class AdaptiveLearner:
    """Learns empirical guardrails from journal + telemetry and enforces them on future trades."""

    def __init__(
        self,
        journal_path: Path = JOURNAL_PATH,
        telemetry_path: Path = TELEMETRY_PATH,
        lessons_path: Path = LESSONS_PATH,
        local_utc_offset: Optional[int] = None,
    ) -> None:
        self.journal_path = journal_path
        self.telemetry_path = telemetry_path
        self.lessons_path = lessons_path
        self.local_utc_offset = _detect_local_utc_offset() if local_utc_offset is None else int(local_utc_offset)
        self.guardrails: LearnedGuardrails = self.load_guardrails()

    def load_guardrails(self) -> LearnedGuardrails:
        if not self.lessons_path.exists():
            return LearnedGuardrails()
        try:
            data = json.loads(self.lessons_path.read_text(encoding="utf-8"))
            return LearnedGuardrails.from_dict(data)
        except Exception:
            return LearnedGuardrails()

    def save_guardrails(self) -> None:
        self.lessons_path.parent.mkdir(parents=True, exist_ok=True)
        self.lessons_path.write_text(json.dumps(self.guardrails.to_dict(), indent=2), encoding="utf-8")

    def learn_from_history(self, save: bool = True) -> tuple[LearnedGuardrails, JournalAnalysis]:
        """Re-analyze full trade history + telemetry and update adaptive guardrails."""
        analysis = analyze_journal(self.journal_path, local_utc_offset=self.local_utc_offset)
        telemetry = load_telemetry(self.telemetry_path)

        g = LearnedGuardrails(
            updated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            total_trades_analyzed=analysis.unique_close_count,
            telemetry_trades_analyzed=len(telemetry),
        )
        lessons: list[LessonRecord] = []

        # 1) Toxic UTC Hour Detection (min 4 trades, WR <= 20%, Net < -$150)
        toxic_hours: list[int] = []
        for utc_hr, stat in sorted(analysis.by_utc_hour.items()):
            cnt = int(stat["count"])
            wr = (stat["wins"] / cnt) if cnt > 0 else 0.0
            if cnt >= 4 and wr <= 0.22 and stat["net_pnl"] <= -150.0:
                toxic_hours.append(utc_hr)
                lessons.append(LessonRecord(
                    lesson_id=f"TOXIC_HOUR_UTC_{utc_hr:02d}",
                    category="TIME_FILTER",
                    severity="CRITICAL",
                    title=f"Toxic Trading Hour: {utc_hr:02d}:00 UTC ({(utc_hr + self.local_utc_offset) % 24:02d}:00 Local)",
                    evidence=f"{cnt} trades -> {int(stat['wins'])} TP win, {int(stat['losses'])} SL losses, Net ${stat['net_pnl']:+,.2f}.",
                    action=f"Auto-block new entries during {utc_hr:02d}:00-{utc_hr:02d}:59 UTC when Adaptive Guard is ON.",
                    auto_applied=True,
                ))
        g.blocked_utc_hours = toxic_hours

        # 2) Oversized Chased SL Cap Learning (symbol-scoped so Gold cap never blocks USTEC/US30)
        if analysis.oversized_sl_count >= 3 and analysis.oversized_sl_pnl < -250.0:
            chased_bk = next((b for b in analysis.by_sl_bucket if "12+" in b["label"]), None)
            if chased_bk and chased_bk["wins"] == 0:
                g.max_sl_price_cap = 12.0
                g.max_sl_cap_symbols = sorted({
                    (r.get("symbol") or "").strip()
                    for r in analysis.display_rows
                    if (r.get("outcome") or "").upper() != "OPEN" and (r.get("symbol") or "").strip()
                })
                sym_tag = ", ".join(g.max_sl_cap_symbols) if g.max_sl_cap_symbols else "journal symbols"
                lessons.append(LessonRecord(
                    lesson_id="CHASED_SL_CAP_12",
                    category="SL_CAP",
                    severity="CRITICAL",
                    title=f"Oversized Chased SL Ceiling Learned (SL >= 12.0 pts on {sym_tag})",
                    evidence=f"0 wins out of {chased_bk['count']} trades when SL >= 12 pts (Net ${chased_bk['net_pnl']:+,.2f}).",
                    action=f"Enforce strict SL <= 12.0 pts on {sym_tag} (and <= Max SL xATR on all symbols) + dynamic Risk-% sizing.",
                    auto_applied=True,
                ))

        # 3) Side Asymmetry / Counter-Trend Risk Throttle
        for side in ("LONG", "SHORT"):
            st = analysis.by_side.get(side)
            if st and st["count"] >= 8:
                gl = st.get("gross_loss", 0.0)
                gw = st.get("gross_win", 0.0)
                pf = (gw / gl) if gl > 0 else 99.0
                if pf < 0.65 and st["net_pnl"] < -300.0:
                    g.side_risk_multipliers[side] = 0.5
                    lessons.append(LessonRecord(
                        lesson_id=f"SIDE_THROTTLE_{side}",
                        category="SIDE_THROTTLE",
                        severity="WARNING",
                        title=f"Underperforming {side} Side Detected (PF {pf:.2f})",
                        evidence=f"{int(st['count'])} {side} trades: {int(st['wins'])} TP, {int(st['be'])} BE, {int(st['losses'])} SL, Net ${st['net_pnl']:+,.2f}.",
                        action=f"Automatically throttle {side} risk to 0.50x until PF recovers >= 1.0.",
                        auto_applied=True,
                    ))

        # 4) Strategy-Level Health & Throttle
        for strat_name, st in analysis.by_style.items():
            if st["count"] >= 6:
                gl = st.get("gross_loss", 0.0)
                gw = st.get("gross_win", 0.0)
                pf = (gw / gl) if gl > 0 else 99.0
                if pf < 0.60 and st["net_pnl"] < -300.0:
                    g.strategy_risk_multipliers[strat_name] = 0.5
                    lessons.append(LessonRecord(
                        lesson_id=f"STRAT_THROTTLE_{strat_name}",
                        category="STRATEGY_HEALTH",
                        severity="WARNING",
                        title=f"Strategy '{strat_name}' Negative Expectancy (PF {pf:.2f})",
                        evidence=f"{int(st['count'])} closed trades, Net ${st['net_pnl']:+,.2f}.",
                        action=f"Cut '{strat_name}' position risk to 0.50x and validate upgrades in Paper/Backtester first.",
                        auto_applied=True,
                    ))
                elif pf >= 1.35 and st["net_pnl"] > 0:
                    g.strategy_risk_multipliers[strat_name] = 1.0
                    lessons.append(LessonRecord(
                        lesson_id=f"STRAT_STRONG_{strat_name}",
                        category="STRATEGY_HEALTH",
                        severity="GOOD",
                        title=f"Strategy '{strat_name}' Outperforming (PF {pf:.2f})",
                        evidence=f"{int(st['count'])} trades, Net ${st['net_pnl']:+,.2f}.",
                        action="Maintain full disciplined risk allocation.",
                        auto_applied=False,
                    ))

        # 5) Break-Even Rate Diagnostic
        if analysis.unique_close_count >= 10:
            be_rate = (analysis.be_count / analysis.unique_close_count) * 100.0
            if be_rate >= 20.0:
                g.recommended_be_trigger_r = 1.25
                lessons.append(LessonRecord(
                    lesson_id="BE_RATE_HIGH",
                    category="BE_TUNING",
                    severity="WARNING",
                    title=f"High Break-Even Scratch Rate ({be_rate:.1f}% of trades)",
                    evidence=f"{analysis.be_count} of {analysis.unique_close_count} trades exited at BE before reaching TP.",
                    action="Raise BE Trigger to >= 1.20R-1.25R and use spread-aware +0.15R lock buffer.",
                    auto_applied=False,
                ))

        # 6) MFE / MAE Telemetry Self-Learning (from trade_telemetry.jsonl)
        if telemetry:
            self._analyze_mfe_mae(telemetry, g, lessons)

        # 7) Structural hygiene lessons from journal diagnostics
        if analysis.stacked_entries_count > 0:
            lessons.append(LessonRecord(
                lesson_id="ANTI_STACKING_RULE",
                category="EXECUTION_HYGIENE",
                severity="CRITICAL",
                title=f"Eliminate Same-Direction Stacking ({analysis.stacked_entries_count} historical clusters)",
                evidence="Entries 5-20m apart with identical SL multiplied drawdown during single wicks.",
                action="Hard-enforced in RiskManager: max_per_direction=1 + entry/loss cooldown bars.",
                auto_applied=True,
            ))

        if not lessons:
            lessons.append(LessonRecord(
                lesson_id="CLEAN_BASELINE",
                category="STRATEGY_HEALTH",
                severity="GOOD",
                title="No Critical Mistakes Detected",
                evidence="Keep trading in Paper/Live mode to accumulate rich MFE/MAE telemetry.",
                action="Review weekly and export learning reports after every 20 closed trades.",
                auto_applied=False,
            ))

        g.lessons = lessons
        self.guardrails = g
        if save:
            self.save_guardrails()
        return g, analysis

    @staticmethod
    def _analyze_mfe_mae(telemetry: list[TradeTelemetry], g: LearnedGuardrails, lessons: list[LessonRecord]) -> None:
        winners = [t for t in telemetry if t.outcome == "WIN"]
        losers = [t for t in telemetry if t.outcome == "LOSS"]
        if winners:
            g.avg_mfe_r_winners = round(sum(t.mfe_r for t in winners) / len(winners), 2)
            g.avg_mae_r_winners = round(sum(t.mae_r for t in winners) / len(winners), 2)
        if losers:
            g.avg_mfe_r_losers = round(sum(t.mfe_r for t in losers) / len(losers), 2)

        # Detect losers that went nicely in profit before reversing into full SL!
        reversals = [t for t in losers if t.mfe_r >= 0.85]
        if len(losers) >= 3 and len(reversals) / len(losers) >= 0.35:
            g.recommended_be_trigger_r = 0.95
            lessons.append(LessonRecord(
                lesson_id="MFE_REVERSAL_LEAK",
                category="MFE_MAE",
                severity="WARNING",
                title=f"Profitable Trades Reversing to SL ({len(reversals)}/{len(losers)} losers hit >=0.85R MFE)",
                evidence=f"Losers averaged +{g.avg_mfe_r_losers:.2f}R MFE before stopping out at -1.0R.",
                action="Consider lowering BE Trigger to ~0.95R or taking partial profit at 1.0R.",
                auto_applied=False,
            ))

        # Detect winners with very shallow MAE (sharp entries!)
        if len(winners) >= 4 and g.avg_mae_r_winners <= 0.45:
            lessons.append(LessonRecord(
                lesson_id="SHARP_ENTRY_MAE",
                category="MFE_MAE",
                severity="GOOD",
                title=f"High-Precision Entries (Winner Avg MAE only {g.avg_mae_r_winners:.2f}R)",
                evidence=f"Across {len(winners)} winning trades, drawdown rarely exceeded 45% of SL distance.",
                action="Entry timing is strong; you can maintain disciplined stops or scale R:R gently.",
                auto_applied=False,
            ))

    def evaluate_trade_guardrail(
        self,
        *,
        strategy: str,
        side: str,
        utc_hour: int,
        sl_distance_price: float,
        symbol: str = "",
        enabled: bool = True,
    ) -> tuple[bool, float, str]:
        """Real-time pre-trade check called by RiskManager when Adaptive Guard is ON.

        Returns (allowed, risk_scale_multiplier, message).
        """
        if not enabled:
            return True, 1.0, ""

        g = self.guardrails
        if utc_hour in g.blocked_utc_hours:
            return False, 0.0, f"Adaptive Learner blocked toxic hour {utc_hour:02d}:00 UTC"

        if (
            g.max_sl_price_cap is not None
            and sl_distance_price >= g.max_sl_price_cap
            and _symbol_matches_cap(symbol, g.max_sl_cap_symbols)
        ):
            return False, 0.0, f"Adaptive Learner rejected SL {sl_distance_price:.2f} >= learned cap {g.max_sl_price_cap:.1f}"

        mult = 1.0
        reasons: list[str] = []
        side_mult = g.side_risk_multipliers.get(side.upper(), 1.0)
        if side_mult < 1.0:
            mult = min(mult, side_mult)
            reasons.append(f"{side} throttled to {side_mult:.2f}x")

        strat_mult = g.strategy_risk_multipliers.get(strategy.upper(), 1.0)
        if strat_mult <= 0.0:
            return False, 0.0, f"Adaptive Learner paused underperforming strategy '{strategy}'"
        if strat_mult < 1.0:
            mult = min(mult, strat_mult)
            reasons.append(f"{strategy} throttled to {strat_mult:.2f}x")

        return True, mult, "; ".join(reasons)

    def export_markdown_report(self, output_path: Path = LEARNING_REPORT_PATH) -> Path:
        """Export a clean Markdown Post-Mortem & Self-Improvement Report."""
        g, a = self.learn_from_history(save=True)
        telemetry = load_telemetry(self.telemetry_path)

        lines = [
            "# Automated Trading Mistake & Self-Learning Report",
            f"**Generated:** {g.updated_at}  ",
            f"**Trades Analyzed:** {a.unique_close_count} deduplicated closes (+{len(telemetry)} rich telemetry logs)  ",
            "",
            "## 1. Honest Performance Snapshot",
            f"- **True Net P&L:** `${a.true_net_pnl:+,.2f}` (Raw CSV: `${a.raw_reported_pnl:+,.2f}`, {a.duplicate_close_count} duplicates removed)",
            f"- **Outcomes:** `{a.tp_wins}` TP Wins | `{a.be_count}` Break-Even | `{a.sl_losses}` Full SL Losses",
            f"- **True TP Win Rate:** `{a.true_win_rate:.1f}%` (`{a.win_rate_excl_be:.1f}%` excl. BE)",
            f"- **Profit Factor:** `{a.profit_factor:.2f}` | **Payoff Ratio:** `{a.payoff_ratio:.2f}x` | **Max DD:** `-${a.max_drawdown_usd:,.2f}`",
            "",
            "## 2. Active Adaptive Guardrails (`lessons_learned.json`)",
            f"- **Blocked Toxic UTC Hours:** `{g.blocked_utc_hours or 'None'}`",
            f"- **Side Risk Multipliers:** `{g.side_risk_multipliers}`",
            f"- **Strategy Risk Multipliers:** `{g.strategy_risk_multipliers or 'All 1.0x'}`",
            f"- **Learned Max SL Cap:** `{g.max_sl_price_cap if g.max_sl_price_cap else 'ATR-clamped only'}`",
            f"- **Telemetry MFE/MAE:** Winners avg MFE `{g.avg_mfe_r_winners:.2f}R` / MAE `{g.avg_mae_r_winners:.2f}R` | Losers avg MFE `{g.avg_mfe_r_losers:.2f}R`",
            "",
            "## 3. Learned Lessons & Action Plan",
            "| Level | Category | Lesson | Evidence | Action |",
            "|---|---|---|---|---|",
        ]
        for l in g.lessons:
            lines.append(f"| **{l.severity}** | `{l.category}` | {l.title} | {l.evidence} | {l.action} |")

        if telemetry:
            notes = [t for t in telemetry if t.trader_note]
            if notes:
                lines.extend(["", "## 4. Trader Reflections & Notes"])
                for t in notes[-20:]:
                    lines.append(f"- **#{t.ticket} ({t.strategy} {t.side}, {t.outcome} ${t.net_pnl_usd:+.2f}, MFE {t.mfe_r:.2f}R / MAE {t.mae_r:.2f}R):** {t.trader_note}")

        output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return output_path
