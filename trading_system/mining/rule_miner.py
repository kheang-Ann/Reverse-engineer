"""Rule Discovery & Non-Overlapping Out-of-Sample Validation Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, _tree


BINARY_PREFIXES = (
    "sess_", "smc_", "rvol_spike", "vp_above", "vp_below",
    "vp_inside", "htf_trend", "ema_trend", "pullback_near", "candle_is_",
)


@dataclass
class DiscoveredRule:
    direction: str
    depth: int
    raw_conditions: list[tuple[str, str, float]]
    conditions: list[str]
    train_samples: int
    train_wins: int
    train_win_rate: float
    val_samples: int
    val_wins: int
    val_win_rate: float
    val_max_consec_losses: int
    rr_ratio: float
    cost_per_trade_r: float = 0.05
    val_expectancy_override: Optional[float] = None
    val_profit_factor: float = 0.0
    val_max_dd_r: float = 0.0
    val_equity_r: list[float] = field(default_factory=list)

    @property
    def breakeven_wr(self) -> float:
        return 1.0 / (1.0 + self.rr_ratio)

    @property
    def train_expectancy_r(self) -> float:
        return (self.train_win_rate * self.rr_ratio - (1.0 - self.train_win_rate)) - self.cost_per_trade_r

    @property
    def val_expectancy_r(self) -> float:
        if self.val_expectancy_override is not None:
            return self.val_expectancy_override
        return (self.val_win_rate * self.rr_ratio - (1.0 - self.val_win_rate)) - self.cost_per_trade_r

    def format_english(self) -> str:
        joined = " AND ".join(self.conditions) if self.conditions else "(ALL BARS)"
        return f"IF {joined} THEN {self.direction}"


def simplify_conditions(conds: list[tuple[str, str, float]]) -> list[tuple[str, str, float]]:
    upper_bounds: dict[str, float] = {}
    lower_bounds: dict[str, float] = {}
    order: list[str] = []
    for fname, op, th in conds:
        if fname not in order:
            order.append(fname)
        if op == "<=":
            if fname not in upper_bounds or th < upper_bounds[fname]:
                upper_bounds[fname] = th
        else:
            if fname not in lower_bounds or th > lower_bounds[fname]:
                lower_bounds[fname] = th

    out: list[tuple[str, str, float]] = []
    for fname in order:
        if fname in lower_bounds:
            out.append((fname, ">", lower_bounds[fname]))
        if fname in upper_bounds:
            out.append((fname, "<=", upper_bounds[fname]))
    return out


def _max_consecutive_losses(r_outcomes: np.ndarray) -> int:
    max_streak = cur = 0
    for val in r_outcomes:
        if val < 0:
            cur += 1
            if cur > max_streak:
                max_streak = cur
        else:
            cur = 0
    return max_streak


def _extract_leaf_paths(tree: DecisionTreeClassifier, feature_names: list[str]) -> list[tuple[list[tuple[str, str, float]], int]]:
    t = tree.tree_
    paths: list[tuple[list[tuple[str, str, float]], int]] = []

    def recurse(node_id: int, current_conds: list[tuple[str, str, float]]) -> None:
        if t.feature[node_id] != _tree.TREE_UNDEFINED:
            fname = feature_names[t.feature[node_id]]
            th = float(t.threshold[node_id])
            recurse(t.children_left[node_id], current_conds + [(fname, "<=", th)])
            recurse(t.children_right[node_id], current_conds + [(fname, ">", th)])
        else:
            paths.append((simplify_conditions(current_conds), node_id))

    recurse(0, [])
    return paths


def _apply_conditions(df: pd.DataFrame, conds: list[tuple[str, str, float]]) -> pd.Series:
    mask = pd.Series(True, index=df.index)
    for fname, op, th in conds:
        mask &= (df[fname] <= th) if op == "<=" else (df[fname] > th)
    return mask


def _format_condition(fname: str, op: str, th: float) -> str:
    if 0.0 <= th <= 1.0 and fname.startswith(BINARY_PREFIXES):
        return f"{fname} == 1" if op == ">" else f"{fname} == 0"
    return f"{fname} {op} {th:.4f}"


def _simulate_non_overlapping(
    signal_mask: np.ndarray,
    outcomes_bin: np.ndarray,
    outcomes_r: Optional[np.ndarray],
    *,
    rr_ratio: float,
    cost_per_trade_r: float,
    cooldown_bars: int,
) -> tuple[int, int, float, float, float, int, list[float], float]:
    idx_list = np.flatnonzero(signal_mask)
    if len(idx_list) == 0:
        return 0, 0, 0.0, 0.0, 0.0, 0, [0.0], 0.0

    selected_r: list[float] = []
    wins = 0
    next_allowed = -1
    step = max(1, int(cooldown_bars))

    for pos in idx_list:
        if pos < next_allowed:
            continue
        r_net = (float(outcomes_r[pos]) if outcomes_r is not None else (rr_ratio if outcomes_bin[pos] == 1 else -1.0)) - cost_per_trade_r
        selected_r.append(r_net)
        if outcomes_bin[pos] == 1:
            wins += 1
        next_allowed = pos + step

    arr = np.array(selected_r, dtype=float)
    n_trades = len(arr)
    wr = wins / n_trades if n_trades > 0 else 0.0
    exp_r = float(np.mean(arr)) if n_trades > 0 else 0.0
    gw = float(np.sum(arr[arr > 0]))
    gl = float(np.sum(np.abs(arr[arr < 0])))
    pf = (gw / gl) if gl > 1e-9 else (99.0 if gw > 0 else 0.0)
    eq = np.concatenate(([0.0], np.cumsum(arr)))
    peaks = np.maximum.accumulate(eq)
    max_dd_r = float(np.max(peaks - eq)) if len(eq) > 0 else 0.0
    max_cl = _max_consecutive_losses(arr)
    return n_trades, wins, wr, exp_r, pf, max_cl, [round(float(x), 2) for x in eq], max_dd_r


def mine_rules_for_direction(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    direction: str,
    r_outcomes: Optional[pd.Series] = None,
    train_ratio: float = 0.70,
    tree_depths: Iterable[int] = (3, 4),
    min_samples_leaf: int = 25,
    min_rule_samples: int = 25,
    min_win_rate: float = 0.28,
    rr_ratio: float = 2.0,
    cost_per_trade_r: float = 0.05,
    cooldown_bars: int = 4,
    top_n: int = 10,
) -> tuple[list[DiscoveredRule], dict[str, float]]:
    split_idx = int(len(X) * train_ratio)
    X_train, X_val = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_val = y.iloc[:split_idx], y.iloc[split_idx:]
    r_val = r_outcomes.iloc[split_idx:].to_numpy(dtype=float) if r_outcomes is not None else None

    stats = {
        "train_bars": float(len(X_train)),
        "train_base_wr": float(y_train.mean()) if len(y_train) else 0.0,
        "val_bars": float(len(X_val)),
        "val_base_wr": float(y_val.mean()) if len(y_val) else 0.0,
    }
    if len(X_train) < min_samples_leaf * 2 or len(X_val) < 10:
        return [], stats

    eff_min_wr = max(min_win_rate, (1.0 / (1.0 + rr_ratio)) + 0.01)
    feature_names = list(X.columns)
    seen: set[tuple[str, ...]] = set()
    discovered: list[DiscoveredRule] = []
    y_val_arr = y_val.to_numpy(dtype=np.int8)

    for depth in tree_depths:
        clf = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=min_samples_leaf, class_weight="balanced", random_state=42)
        clf.fit(X_train, y_train)
        for raw_conds, _ in _extract_leaf_paths(clf, feature_names):
            tr_mask = _apply_conditions(X_train, raw_conds)
            tr_n = int(tr_mask.sum())
            if tr_n < min_rule_samples:
                continue
            tr_wins = int(y_train[tr_mask].sum())
            tr_wr = tr_wins / tr_n
            if tr_wr < eff_min_wr:
                continue

            readable = [_format_condition(f, op, th) for f, op, th in raw_conds]
            key = tuple(sorted(readable))
            if key in seen:
                continue
            seen.add(key)

            val_mask_arr = _apply_conditions(X_val, raw_conds).to_numpy(dtype=bool)
            val_n, val_wins, val_wr, val_exp, val_pf, val_cl, val_eq, val_dd = _simulate_non_overlapping(
                val_mask_arr, y_val_arr, r_val,
                rr_ratio=rr_ratio, cost_per_trade_r=cost_per_trade_r, cooldown_bars=cooldown_bars,
            )
            discovered.append(DiscoveredRule(
                direction=direction, depth=depth, raw_conditions=raw_conds, conditions=readable,
                train_samples=tr_n, train_wins=tr_wins, train_win_rate=tr_wr,
                val_samples=val_n, val_wins=val_wins, val_win_rate=val_wr,
                val_max_consec_losses=val_cl, rr_ratio=rr_ratio, cost_per_trade_r=cost_per_trade_r,
                val_expectancy_override=val_exp, val_profit_factor=round(val_pf, 2),
                val_max_dd_r=round(val_dd, 2), val_equity_r=val_eq,
            ))

    discovered.sort(key=lambda r: (r.val_samples >= 10, r.val_expectancy_r, r.val_profit_factor, r.train_expectancy_r), reverse=True)
    return discovered[:top_n], stats
