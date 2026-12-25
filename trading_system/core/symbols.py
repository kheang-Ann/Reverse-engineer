"""Centralized Exness Cent & USD Account Detection, Money Formatting & Smart MT5 Symbol Resolution.

Supports seamless dual-account operation across:
  - Exness Standard Cent accounts (currency `USC`/`EUC`/`GBC`..., symbols with `-c` suffix: `XAUUSDc`, `EURUSDc`, ...)
  - Exness Standard USD accounts  (currency `USD`, symbols with `-m` suffix: `XAUUSDm`, `EURUSDm`, `USTECm`, ...)
  - Exness Pro / Raw / Zero & Other USD brokers (currency `USD`, unsuffixed or `-r`/`-z`: `XAUUSD`, `EURUSD`, ...)
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Optional

ACCOUNT_MODES: tuple[str, ...] = ("AUTO", "EXNESS_CENT", "EXNESS_STD", "USD_RAW")

CORE_CENT_BASES: tuple[str, ...] = (
    "XAUUSD",
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "XAGUSD",
    "AUDUSD",
    "USDCAD",
    "GBPJPY",
)

CORE_USD_BASES: tuple[str, ...] = (
    "XAUUSD",
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "USTEC",
    "US30",
)

CENT_SYMBOLS: tuple[str, ...] = tuple(f"{p}c" for p in CORE_CENT_BASES)
EXNESS_STD_SYMBOLS: tuple[str, ...] = tuple(f"{p}m" for p in CORE_USD_BASES)
RAW_USD_SYMBOLS: tuple[str, ...] = CORE_USD_BASES

# Combined dropdown list (Exness Cent + Exness Standard USD + Raw/Pro USD)
DEFAULT_SYMBOLS: tuple[str, ...] = (
    "XAUUSDc",
    "EURUSDc",
    "GBPUSDc",
    "USDJPYc",
    "XAGUSDc",
    "AUDUSDc",
    "USDCADc",
    "GBPJPYc",
    "XAUUSDm",
    "EURUSDm",
    "GBPUSDm",
    "USDJPYm",
    "USTECm",
    "US30m",
    "XAUUSD",
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "USTEC",
    "US30",
)

# Exness & MT5 cent account currency codes -> (major currency code, units per 1 major unit)
CENT_TO_MAJOR: dict[str, tuple[str, float]] = {
    "USC": ("USD", 100.0),
    "USCENT": ("USD", 100.0),
    "USDC": ("USD", 100.0),
    "EUC": ("EUR", 100.0),
    "EURCENT": ("EUR", 100.0),
    "EURC": ("EUR", 100.0),
    "GBC": ("GBP", 100.0),
    "GBPCENT": ("GBP", 100.0),
    "GBPC": ("GBP", 100.0),
    "AUC": ("AUD", 100.0),
    "AUDC": ("AUD", 100.0),
    "CAC": ("CAD", 100.0),
    "CADC": ("CAD", 100.0),
    "CHC": ("CHF", 100.0),
    "CHFC": ("CHF", 100.0),
    "NZC": ("NZD", 100.0),
    "NZDC": ("NZD", 100.0),
    "JPC": ("JPY", 100.0),
    "ZAC": ("ZAR", 100.0),
    "CNT": ("USD", 100.0),
    "CEN": ("USD", 100.0),
    "CENT": ("USD", 100.0),
    "CENTS": ("USD", 100.0),
}

_CURRENCY_SYMBOLS: dict[str, str] = {
    "USD": "$",
    "EUR": "€",
    "GBP": "£",
    "JPY": "¥",
}

_KNOWN_3CHAR_CODES: frozenset[str] = frozenset({
    "USD", "EUR", "GBP", "JPY", "CHF", "CAD", "AUD", "NZD",
    "XAU", "XAG", "XPT", "XPD",
    "BTC", "ETH", "LTC", "XRP", "SOL", "BNB", "BCH",
    "SGD", "HKD", "CNH", "NOK", "SEK", "ZAR", "MXN", "TRY", "PLN", "DKK", "HUF", "CZK",
})

KNOWN_INDEX_BASES: frozenset[str] = frozenset({
    "USTEC", "US30", "US500", "NAS100", "NDX100", "SPX500", "DJ30",
    "DE40", "GER40", "UK100", "JP225", "HK50", "AUS200", "FR40", "STOXX50", "DXY",
})

_DELIM_SUFFIX_RE = re.compile(
    r"^([A-Za-z0-9]{3,})([._\-+#](?:cent|micro|mini|pro|raw|std|ecn|sc|[a-z])?|[#+])$",
    re.IGNORECASE,
)
_LOWER_SUFFIX_RE = re.compile(
    r"^([A-Z0-9]{4,})(cent|micro|mini|pro|raw|std|ecn|[cmrz])$"
)
_CENT_SERVER_RE = re.compile(r"(?:^|[^A-Z])CENT(?:[^A-Z]|$|\d)", re.IGNORECASE)


def is_cent_currency(currency: str) -> bool:
    """Return True if an MT5 account currency represents a Cent account (e.g., USC, EUC, GBC)."""
    cur = (currency or "").strip().upper().replace(" ", "")
    if not cur:
        return False
    if cur in CENT_TO_MAJOR:
        return True
    return "CENT" in cur


def is_cent_account(currency: str = "", server: str = "", symbol: str = "") -> bool:
    """Detect whether an account is a Cent account from MT5 currency, server name, or symbol."""
    if is_cent_currency(currency):
        return True
    if server and _CENT_SERVER_RE.search(server):
        return True
    if not currency and symbol and is_cent_symbol(symbol):
        return True
    return False


def cent_to_major_amount(amount: float, currency: str) -> Optional[tuple[float, str]]:
    """Convert a Cent account amount (e.g., 10,000 USC) into (100.0, 'USD'), or None if not cent."""
    cur = (currency or "").strip().upper().replace(" ", "")
    if cur in CENT_TO_MAJOR:
        major_cur, divisor = CENT_TO_MAJOR[cur]
        return amount / divisor, major_cur
    if "CENT" in cur:
        return amount / 100.0, "USD"
    return None


def format_money(amount: float, currency: str = "USD", signed: bool = False) -> str:
    """Format a monetary value in either major (USD/EUR/GBP/JPY) or cent (USC/EUC/GBC) currency."""
    cur = (currency or "USD").strip().upper()
    sym = _CURRENCY_SYMBOLS.get(cur)
    if sym:
        if signed:
            sign = "+" if amount >= 0 else "-"
            return f"{sign}{sym}{abs(amount):,.2f}"
        if amount < 0:
            return f"-{sym}{abs(amount):,.2f}"
        return f"{sym}{amount:,.2f}"
    num = f"{amount:+,.2f}" if signed else f"{amount:,.2f}"
    return f"{num} {cur}"


def extract_base_symbol(symbol: str) -> tuple[str, str]:
    """Split a broker symbol into `(canonical_base, suffix)` without mangling indices like `USTEC`.

    Examples:
      'XAUUSDc'  -> ('XAUUSD', 'c')
      'XAUUSDm'  -> ('XAUUSD', 'm')
      'XAUUSD.c' -> ('XAUUSD', '.c')
      'XAUUSDC'  -> ('XAUUSD', 'c')
      'USTEC'    -> ('USTEC', '')
      'USTECm'   -> ('USTEC', 'm')
      'US30m'    -> ('US30', 'm')
      'EURUSD'   -> ('EURUSD', '')
    """
    raw = (symbol or "").strip()
    if not raw:
        return "", ""

    # 1) Explicit delimiter suffixes: XAUUSD.c, EURUSD_m, XAUUSD#
    m_delim = _DELIM_SUFFIX_RE.match(raw)
    if m_delim:
        return m_delim.group(1).upper(), m_delim.group(2)

    # 2) Case-sensitive lowercase broker suffix on uppercase base (preserves USTEC!)
    m_lower = _LOWER_SUFFIX_RE.match(raw)
    if m_lower:
        return m_lower.group(1), m_lower.group(2)

    upper = raw.upper()

    # 3) Exact known index base (never strip trailing 'C' from 'USTEC')
    if upper in KNOWN_INDEX_BASES:
        return upper, ""

    # 4) Known index base + single-letter suffix (case-insensitive, e.g. ustecm, US30M, USTECc)
    for idx_base in KNOWN_INDEX_BASES:
        if upper.startswith(idx_base):
            rest = raw[len(idx_base):]
            if rest.lower() in ("c", "m", "r", "z", "cent", "micro", "pro", "raw"):
                return idx_base, rest.lower()

    # 5) Known 6-character FX/Metal/Crypto pair + suffix (handles XAUUSDC, xauusdc, eurusdm)
    if len(upper) >= 7:
        head6 = upper[:6]
        if head6[:3] in _KNOWN_3CHAR_CODES and head6[3:6] in _KNOWN_3CHAR_CODES:
            rest = raw[6:]
            if rest.lower() in ("c", "m", "r", "z", "cent", "micro", "mini", "pro", "raw", "std", "ecn"):
                return head6, rest.lower()

    return upper, ""


def is_cent_symbol(symbol: str) -> bool:
    """Return True if the symbol carries a Cent suffix (`c`, `.c`, `_c`, `cent`)."""
    _, suffix = extract_base_symbol(symbol)
    norm = suffix.lstrip("._-+").lower()
    return norm in ("c", "cent")


def is_index_symbol(symbol: str) -> bool:
    """Return True if the symbol belongs to a stock index family (e.g. USTEC, US30)."""
    base, _ = extract_base_symbol(symbol)
    return base in KNOWN_INDEX_BASES


def symbols_same_instrument(sym_a: str, sym_b: str) -> bool:
    """Return True if two broker symbols represent the same underlying instrument."""
    base_a, _ = extract_base_symbol(sym_a)
    base_b, _ = extract_base_symbol(sym_b)
    return bool(base_a) and base_a == base_b


def adapt_symbol_for_mode(
    symbol: str,
    account_mode: str = "AUTO",
    *,
    is_cent: Optional[bool] = None,
    broker_suffix: Optional[str] = None,
) -> str:
    """Convert a symbol to match the target Exness/USD account mode."""
    base, cur_suf = extract_base_symbol(symbol)
    if not base:
        return symbol

    mode = (account_mode or "AUTO").strip().upper()
    if mode == "EXNESS_CENT":
        return f"{base}c"
    if mode == "EXNESS_STD":
        return f"{base}m"
    if mode == "USD_RAW":
        return base

    # AUTO mode
    if broker_suffix is not None:
        return f"{base}{broker_suffix}"
    if is_cent is True:
        return f"{base}c"
    if is_cent is False:
        if cur_suf.lstrip("._-+").lower() in ("c", "cent"):
            return f"{base}m"
        return symbol.strip()
    return symbol.strip()


def symbols_for_mode(
    account_mode: str = "AUTO",
    *,
    is_cent: Optional[bool] = None,
    broker_symbols: Optional[Iterable[str]] = None,
) -> tuple[str, ...]:
    """Return the ordered symbol list appropriate for the current account mode or connected broker."""
    mode = (account_mode or "AUTO").strip().upper()
    if mode == "EXNESS_CENT":
        return CENT_SYMBOLS
    if mode == "EXNESS_STD":
        return EXNESS_STD_SYMBOLS
    if mode == "USD_RAW":
        return RAW_USD_SYMBOLS

    # AUTO mode: prefer live broker-discovered symbols if present
    discovered = tuple(dict.fromkeys(s for s in (broker_symbols or ()) if s))
    if discovered:
        return discovered
    if is_cent is True:
        return CENT_SYMBOLS
    if is_cent is False:
        return EXNESS_STD_SYMBOLS + tuple(s for s in RAW_USD_SYMBOLS if s not in EXNESS_STD_SYMBOLS)
    return DEFAULT_SYMBOLS


def _is_info_tradeable(mt5: Any, info: Any) -> bool:
    disabled_mode = getattr(mt5, "SYMBOL_TRADE_MODE_DISABLED", 0)
    closeonly_mode = getattr(mt5, "SYMBOL_TRADE_MODE_CLOSEONLY", 3)
    full_mode = getattr(mt5, "SYMBOL_TRADE_MODE_FULL", 4)
    tmode = getattr(info, "trade_mode", full_mode)
    return tmode not in (disabled_mode, closeonly_mode)


def _suffix_rank(
    name: str,
    requested: str,
    req_suf_norm: str,
    mode: str,
    want_cent: bool,
) -> int:
    _, cand_suf = extract_base_symbol(name)
    norm = cand_suf.lstrip("._-+").lower()
    cand_is_cent = norm in ("c", "cent")

    if want_cent:
        if norm == "c":
            return 0
        if norm == "cent":
            return 1
        if norm == "":
            return 2
        return 4

    if mode == "EXNESS_STD":
        if norm == "m":
            return 0
        if norm == "":
            return 1
        if norm in ("r", "z", "raw", "pro"):
            return 2
        return 5 if cand_is_cent else 3

    if mode == "USD_RAW":
        if norm == "":
            return 0
        if norm in ("r", "z", "raw", "pro", "ecn"):
            return 1
        if norm == "m":
            return 2
        return 5 if cand_is_cent else 3

    # AUTO on a non-cent (USD/major) account
    if name == requested and not cand_is_cent:
        return 0
    if req_suf_norm and req_suf_norm not in ("c", "cent") and norm == req_suf_norm:
        return 1
    if norm == "m":
        return 2
    if norm == "":
        return 2
    if norm in ("r", "z", "raw", "pro", "ecn", "std"):
        return 3
    if not cand_is_cent:
        return 4
    return 6


def resolve_mt5_symbol(
    mt5: Any,
    symbol: str,
    *,
    account_mode: str = "AUTO",
    require_tradeable: bool = True,
    select: bool = True,
) -> tuple[str, dict[str, Any]]:
    """Resolve `symbol` on an initialized MT5 session for both Exness Cent and USD accounts.

    Automatically strips incompatible suffixes (e.g. `XAUUSDm` -> `XAUUSDc` on a Cent account,
    or `XAUUSDc` -> `XAUUSDm`/`XAUUSD` on a USD account) and avoids disabled/view-only symbols.
    """
    requested = (symbol or "").strip()
    if not requested:
        raise RuntimeError("Symbol cannot be empty.")

    acct = None
    try:
        acct = mt5.account_info()
    except Exception:
        acct = None

    currency = str(getattr(acct, "currency", "") or "")
    server = str(getattr(acct, "server", "") or "")
    mode = (account_mode or "AUTO").strip().upper()
    if mode not in ACCOUNT_MODES:
        mode = "AUTO"

    acct_is_cent = is_cent_account(currency=currency, server=server)
    if mode == "EXNESS_CENT":
        want_cent = True
    elif mode in ("EXNESS_STD", "USD_RAW"):
        want_cent = False
    else:
        want_cent = acct_is_cent

    base, req_suf = extract_base_symbol(requested)
    req_suf_norm = req_suf.lstrip("._-+").lower()

    if want_cent:
        probe_suffixes = ("c", ".c", "_c", "cent", "", "m", "r", "z")
    elif mode == "EXNESS_STD":
        probe_suffixes = ("m", ".m", "_m", "", "r", "z", "c")
    elif mode == "USD_RAW":
        probe_suffixes = ("", "r", "z", ".raw", ".pro", "m", "c")
    else:
        probe_suffixes = tuple(dict.fromkeys((req_suf, "m", "", "r", "z", ".m", ".raw", ".pro", "c")))

    candidates: dict[str, Any] = {}

    def _try_add(cand_name: str) -> None:
        if not cand_name or cand_name in candidates:
            return
        info = mt5.symbol_info(cand_name)
        if info is not None:
            actual_name = str(getattr(info, "name", cand_name) or cand_name)
            candidates[actual_name] = info

    _try_add(requested)
    for suf in probe_suffixes:
        _try_add(f"{base}{suf}")

    # Wildcard broker search catches any custom suffix/prefix (e.g. XAUUSD.sc, EURUSD+)
    symbols_get_fn = getattr(mt5, "symbols_get", None)
    if callable(symbols_get_fn):
        for pat in dict.fromkeys((f"*{base}*", f"*{requested}*")):
            try:
                matches = symbols_get_fn(group=pat) or ()
            except Exception:
                matches = ()
            for m in matches:
                m_name = str(getattr(m, "name", "") or "")
                if not m_name or m_name in candidates:
                    continue
                m_base, _ = extract_base_symbol(m_name)
                if m_base == base or requested.upper() in m_name.upper():
                    info = mt5.symbol_info(m_name)
                    candidates[m_name] = info if info is not None else m

    if not candidates:
        if want_cent and is_index_symbol(base):
            raise RuntimeError(
                f"Symbol '{requested}' ({base}) is not available on this Exness Cent ({currency or 'USC'}) account. "
                f"Exness Standard Cent supports Forex & Metals with 'c' suffix (e.g. XAUUSDc, EURUSDc, GBPUSDc, USDJPYc), "
                f"not stock indices like USTEC/US30."
            )
        raise RuntimeError(f"Symbol '{requested}' not found on MT5 broker.")

    # Prefer exact underlying instrument matches over loose substring matches
    exact_base_cands = {
        name: info for name, info in candidates.items() if extract_base_symbol(name)[0] == base
    }
    pool = exact_base_cands or candidates

    ranked = sorted(
        pool.items(),
        key=lambda kv: (
            0 if _is_info_tradeable(mt5, kv[1]) else 1,
            _suffix_rank(kv[0], requested, req_suf_norm, mode, want_cent),
            0 if getattr(kv[1], "visible", False) else 1,
            len(kv[0]),
            kv[0],
        ),
    )

    best_name, best_info = ranked[0]
    best_tradeable = _is_info_tradeable(mt5, best_info)

    if require_tradeable and not best_tradeable:
        if want_cent and is_index_symbol(base):
            raise RuntimeError(
                f"Symbol '{best_name}' is disabled on this Exness Cent ({currency or 'USC'}) account. "
                f"Stock indices like USTEC/US30 require a USD account; use Forex/Metals with 'c' suffix on Cent (e.g. XAUUSDc, EURUSDc)."
            )
        tmode = getattr(best_info, "trade_mode", 0)
        hint = "Cent ('c' suffix, e.g. XAUUSDc)" if want_cent else "USD ('m' suffix or raw, e.g. XAUUSDm / XAUUSD)"
        raise RuntimeError(
            f"Symbol '{best_name}' is disabled/close-only on MT5 (trade_mode={tmode}). "
            f"Ensure you are using a tradeable symbol for your {hint} account."
        )

    if select and not mt5.symbol_select(best_name, True):
        raise RuntimeError(f"Could not select '{best_name}' in Market Watch: {mt5.last_error()}")

    resolved_is_cent = want_cent or is_cent_symbol(best_name)
    meta = {
        "requested": requested,
        "resolved": best_name,
        "base": base,
        "is_cent": resolved_is_cent,
        "currency": currency or ("USC" if resolved_is_cent else "USD"),
        "adapted": best_name != requested,
        "account_mode": mode,
        "tradeable": best_tradeable,
    }
    return best_name, meta


def discover_broker_symbols(
    mt5: Any,
    *,
    is_cent: bool = False,
    account_mode: str = "AUTO",
) -> tuple[str, ...]:
    """Probe the connected MT5 broker for available tradeable core pairs matching the account type."""
    mode = (account_mode or "AUTO").strip().upper()
    want_cent = True if mode == "EXNESS_CENT" else (False if mode in ("EXNESS_STD", "USD_RAW") else is_cent)
    bases = CORE_CENT_BASES if want_cent else (CORE_USD_BASES + ("XAGUSD", "AUDUSD", "USDCAD", "GBPJPY"))

    found: list[str] = []
    for base in bases:
        try:
            resolved, meta = resolve_mt5_symbol(
                mt5,
                base,
                account_mode=mode,
                require_tradeable=True,
                select=False,
            )
            if resolved and resolved not in found:
                # Avoid returning a non-cent symbol on a cent account unless genuinely tradeable
                if want_cent and not meta.get("tradeable", True):
                    continue
                found.append(resolved)
        except Exception:
            continue
    return tuple(found)
