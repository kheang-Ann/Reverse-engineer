# MT5 Auto-Trader Pro & Strategy Reverse-Engineer (v3.0) (v2.10) 

A modular, zero-lookahead quantitative trading, multi-strategy backtesting, closed-loop self-learning trade journal, and ML rule reverse-engineering platform built for **MetaTrader 5** (Gold `XAUUSD`, Indices `USTEC`/`US30`, and Forex pairs).

---

## Table of Contents
1. [Technology Stack & Engineering Architecture](#1-technology-stack--engineering-architecture)
2. [Project Structure](#2-project-structure)
3. [Installation & Prerequisites](#3-installation--prerequisites)
4. [How to Run (All Modes)](#4-how-to-run-all-modes)
5. [Built-in Trading Strategies & Complete Recommended Settings Playbook](#5-built-in-trading-strategies--complete-recommended-settings-playbook)
6. [Recommended Settings for Every System Feature, Symbol & Mode](#6-recommended-settings-for-every-system-feature-symbol--mode)
7. [Closed-Loop Self-Learning Journal](#7-closed-loop-self-learning-journal)
8. [How to Extend & Add New Strategies](#8-how-to-extend--add-new-strategies)
9. [Verification & Safety Checklist](#9-verification--safety-checklist)

---

## 1. Technology Stack & Engineering Architecture

### Core Technologies Used
| Layer | Technology / Library | Role in System |
|---|---|---|
| **Runtime** | **Python 3.10+** (verified on Python 3.14) | Core orchestration, strategy engine, analytics, and desktop apps |
| **Numerical & Data** | **NumPy**, **Pandas** | Vectorized OHLCV normalization, multi-timeframe resampling, zero-lookahead feature matrices, Wilder smoothing |
| **Machine Learning** | **scikit-learn** (`DecisionTreeClassifier`) | Interpretable shallow rule mining with chronological 70/30 out-of-sample non-overlapping validation |
| **Desktop UI / UX** | **Tkinter (`ttk` `clam` theme)** + **Matplotlib (`TkAgg`)** | Institutional dark-mode 6-tab Command Center with live KPI cards, semantic color-coded tables, and embedded equity/hourly charts |
| **Broker Connectivity** | **MetaTrader 5 Python API (`MetaTrader5`)** | Live tick streaming, multi-timeframe OHLCV retrieval, auto broker-UTC detection, auto filling-mode detection, order & SL/TP execution, closed-deal history sync |
| **Native MT5 EA** | **MQL5 (`ReverseEngineer_EA.mq5`)** | Standalone native MT5 Expert Advisor using `CTrade` and built-in `TimeGMT()` |
| **Charting Export** | **TradingView Pine Script v5** | Auto-generated ready-to-paste TradingView indicators with anti-stacking signal cooldowns |
| **Persistence** | **CSV**, **JSONL**, **JSON**, **Markdown** | `trade_journal.csv` (trades), `trade_telemetry.jsonl` (MFE/MAE & notes), `lessons_learned.json` (adaptive guardrails), `live_trader_settings.json` (UI config), `learning_report.md` (post-mortem) |
| **Testing** | **pytest** | Automated unit, strategy, zero-lookahead, learning-loop, and GUI smoke tests |

### Key Quantitative & Software Engineering Patterns
- **Zero-Lookahead Shift-1 Execution:** Every indicator, feature, and label strictly uses completed candles (`[0 .. i-1]`) evaluated at the open of bar `i`, guaranteeing 100% parity between backtesting, paper trading, and live MT5 execution.
- **Plugin Strategy Registry Pattern (`BaseStrategy` + `@register_strategy`):** Each strategy is an isolated plugin class. The Live GUI, Backtester, Paper Simulator, and Adaptive Learner discover strategies dynamically from the registry.
- **Multi-Timeframe (MTF) Confluence:** Pulls 300 LTF candles (for fully converged `EMA200`) plus 120 HTF candles (`H1` for M1/M5/M15; `H4` for M30/H1) to eliminate counter-trend bleed.
- **Dynamic Risk-% Sizing & ATR-Clamped Stop Losses:** Automatically sizes lots to risk an exact `%` of account balance per trade and rejects overextended/chased setups whose structural SL exceeds `max_sl_atr * ATR`.
- **Spread-Aware Break-Even, ATR Trailing Stop & Time-Stop:** Locks genuine positive profit above broker spread/commission (`max(be_lock_r * risk, 1.5 * spread)`), trails runaway winners via ATR, and exits stalled scalps after `max_hold_bars`.
- **Closed-Loop Mistake Prevention:** Tracks live **MFE / MAE (R-multiples)**, analyzes past mistakes in `trade_journal.csv` + `trade_telemetry.jsonl`, writes rules into `lessons_learned.json`, and feeds them directly back into `RiskManager` to block toxic hours/oversized SL and throttle losing sides.

---

## 2. Project Structure

```text
D:\Reverse engineer\
├── live_trader_gui.py          # Entrypoint -> 6-Tab Live Auto-Trader Pro GUI
├── gui.py                      # Entrypoint -> Strategy Reverse-Engineer GUI
├── main.py                     # Entrypoint -> CLI Rule Miner & Pine v5 Exporter
├── ReverseEngineer_EA.mq5      # Standalone native MT5 Expert Advisor (v2.10)
├── trade_journal.csv           # Deduplicated trade log (compatible 15-col CSV)
├── lessons_learned.json        # Auto-learned guardrails enforced by RiskManager
├── learning_report.md          # Generated Markdown post-mortem learning report
├── requirements.txt            # Python package requirements
├── README.md                   # Documentation
├── tests/
│   └── test_system.py          # Automated pytest verification suite
└── trading_system/
    ├── core/
    │   ├── config.py           # Centralized file paths, constants & MinerConfig
    │   ├── models.py           # Typed dataclasses (MarketSnapshot, SignalResult, TradeTelemetry, ...)
    │   └── indicators.py       # Pure Wilder EMA, ATR, RSI, ADX/DMI, VWAP, FVG, HTF bias
    ├── data/
    │   └── loader.py           # MT5, CSV/TXT (ignores journals), and Multi-Regime Demo generator
    ├── strategies/             # Pluggable Strategy Registry (1 file = 1 strategy)
    │   ├── base.py             # BaseStrategy ABC, @register_strategy, SL/TP & lot sizer
    │   ├── scalping.py         # SCALPING (M5 Trend-Pullback + H1 Bias + FVG)
    │   ├── micro_scalp.py      # MICRO_SCALP (Fast M1/M5 VWAP + EMA5/13 + Time-Stop)
    │   ├── swing.py            # SWING (M15/H1 MTF Structure)
    │   ├── breakout.py         # BREAKOUT (SMC MSS Box Breakout + Trend Sweep)
    │   ├── mean_reversion.py   # MEAN_REVERSION (Flat-Range BB + VWAP Reversal)
    │   └── auto_regime.py      # AUTO_REGIME (Adaptive ADX/Slope Meta-Router)
    ├── execution/
    │   ├── risk_manager.py     # Anti-stacking, cooldowns, daily drawdown lock, adaptive guard
    │   ├── paper_broker.py     # Dry-run simulator with live tick BE/Trail/Time-Stop & MFE/MAE
    │   ├── mt5_broker.py       # Isolated MT5 IPC adapter (auto-UTC, filling modes, deal sync)
    │   └── backtester.py       # Zero-lookahead multi-strategy parity backtester
    ├── journal/
    │   ├── store.py            # Thread-safe CSV + JSONL telemetry store & safe backup repair
    │   ├── analyzer.py         # Forensic mistake detector & performance analytics
    │   └── learner.py          # Closed-loop AdaptiveLearner & Markdown report exporter
    ├── mining/
    │   ├── features.py         # 28 zero-lookahead features (Sessions, SMC, VP, HTF, ADX/RSI/BB)
    │   ├── labeler.py          # Bar-open aligned bidirectional R:R outcome labeler
    │   ├── rule_miner.py       # Decision Tree extraction + non-overlapping OOS validation
    │   ├── pine_exporter.py    # TradingView Pine Script v5 generator
    │   └── cli.py              # Command-line interface for rule mining
    └── ui/
        ├── theme.py            # Dark-mode ttk & Matplotlib styling + KPI card builder
        ├── live_trader_app.py  # Lean 6-tab Live Trader coordinator
        ├── miner_app.py        # Dark-mode Strategy Reverse-Engineer GUI
        └── tabs/               # console_tab, risk_tab, backtester_tab, journal_tab, learning_tab, log_tab
```

---

## 3. Installation & Prerequisites

1. **Install Python dependencies** (PowerShell inside `D:\Reverse engineer`):
   ```powershell
   pip install -r requirements.txt
   ```
2. **Optional — Install MetaTrader 5 API** (Windows only, required for Live/Paper MT5 connection):
   ```powershell
   pip install MetaTrader5
   ```
3. **Prepare MetaTrader 5 Terminal (for live/paper execution):**
   - Open MetaTrader 5 and log into a **Demo** or Live account.
   - Enable **Algo Trading** on the MT5 toolbar (`Tools -> Options -> Expert Advisors -> Allow algorithmic trading`).
   - Add your target symbol (e.g., `XAUUSDc`, `EURUSDc` on **Exness Standard Cent**; `XAUUSDm`, `EURUSDm`, `USTECm` on **Exness Standard USD**; `XAUUSD`, `EURUSD`, `USTEC` on **Pro/Raw/Zero**) to **Market Watch**. The app's `AUTO` account mode also auto-detects Cent (`USC`) vs USD accounts and resolves the matching tradeable symbol automatically.

---

## 4. How to Run (All Modes)

### Mode A: Live Auto-Trader Pro GUI (Primary App)
```powershell
python live_trader_gui.py
```
**Recommended workflow inside the 6-tab interface:**
1. **`Strategy Backtester` tab:** Choose `mt5`, `csv`, or `demo` -> pick timeframe (`M1`, `M5`, `M15`) -> click **Run All Strategies** to benchmark all 6 strategies side-by-side -> click **Apply Winner to Bot**.
2. **`Trade Journal` tab:** Review true deduplicated stats and mistake diagnostics. If your old CSV still has duplicate rows from v1, click **Repair & Deduplicate CSV (Backup First)** (creates a timestamped backup automatically before cleaning).
3. **`AI Mistake Learner` tab:** Inspect active learned guardrails (`blocked_utc_hours`, `learned SL ceiling`, `risk throttles`, `MFE/MAE`), toggle **Auto-Enforce Learned Guardrails**, attach reflection notes to trades, or export `learning_report.md`.
4. **`Risk & Protection` tab:** Verify `Risk % / Trade` (recommended `0.5%`), `Daily Max Loss (%)` (`3.0%`), `Max Open Trades` (`1`), and `Auto-Detect Broker UTC Offset` (`ON`).
5. **`Trading Console` tab:** Keep **Dry-Run / Paper Simulator ON** first to forward-test live ticks safely (writes real-time MFE/MAE telemetry to `trade_telemetry.jsonl`), then uncheck Dry-Run only after confirming live Demo consistency.

---

### Mode B: Strategy Reverse-Engineer GUI (ML Rule Discovery & Pine v5)
```powershell
python gui.py
```
- Choose **MetaTrader 5**, **CSV / TXT**, or **Demo (Multi-Regime)**, set your symbol, timeframe, R:R ratio, SL lookback, ATR buffer, and cooldown bars, then click **RUN ANALYSIS**.
- Click any discovered rule row to visualize its **Out-of-Sample Non-Overlapping R-Equity Curve**.
- Copy or save the generated **TradingView Pine Script v5** indicator from the second tab.

---

### Mode C: Command-Line Rule Miner (`main.py`)
```powershell
# Quick offline test on multi-regime synthetic data
python main.py --demo

# Mine rules directly from live MetaTrader 5 terminal (XAUUSD M5, 1:2 R:R)
python main.py --symbol XAUUSD --timeframe M5 --rr-ratio 2.0 --lookforward 36 --cooldown 4

# Mine rules from a local OHLCV CSV file
python main.py --csv "D:\data\XAUUSD_M5.csv" --rr-ratio 2.0 --be-trigger-r 1.15 --pine-out my_rules.pine
```

**Available CLI Flags:**
| Flag | Default | Description |
|---|---:|---|
| `--demo` | `False` | Run using synthetic multi-regime OHLCV data |
| `--csv PATH` | `None` | Explicit path to an OHLCV CSV/TXT file |
| `--symbol SYM` | `XAUUSD` | MT5 symbol (auto-resolves Cent `-c`, Standard `-m`, and raw/unsuffixed symbols) |
| `--account-mode MODE` | `AUTO` | `AUTO`, `EXNESS_CENT`, `EXNESS_STD`, or `USD_RAW` |
| `--timeframe TF` | `M5` | `M1`, `M5`, `M15`, `M30`, `H1`, `H4` |
| `--broker-utc-offset N` | `0` | Broker server offset from UTC in hours (Exness=`0`, IC/FTMO=`2`/`3`) |
| `--rr-ratio R` | `2.0` | Target Reward-to-Risk ratio |
| `--lookforward BARS` | `36` | Max forward bars to resolve TP/SL |
| `--swing-lookback BARS` | `6` | Swing High/Low lookback for SL placement |
| `--atr-buffer MULT` | `0.35` | ATR multiplier buffer beyond swing SL |
| `--min-samples N` | `25` | Minimum samples required per mined rule leaf |
| `--cooldown BARS` | `4` | Non-overlapping validation cooldown bars |
| `--be-trigger-r R` | `0.0` | Optional Break-Even simulation trigger in R (`0` = off) |
| `--cost-r R` | `0.05` | Spread + commission cost deducted per trade in R |
| `--pine-out PATH` | `best_strategy_rules.pine` | Output path for Pine Script v5 indicator |

---

### Mode D: Standalone MT5 Expert Advisor (`ReverseEngineer_EA.mq5`)
1. Copy `ReverseEngineer_EA.mq5` into your MT5 `MQL5\Experts\` folder.
2. Open it in **MetaEditor** and press **F7 (Compile)** to generate a fresh `ReverseEngineer_EA.ex5` (v2.10).
3. Attach to an `M5` or `M15` chart on a **Demo** account first, choose `STRAT_SCALPING`, `STRAT_SWING`, or `STRAT_BREAKOUT`, and apply the matching input preset from [Section 6.5](#65-standalone-native-mt5-expert-advisor-reverseengineer_eamq5-v210).

---

## 5. Built-in Trading Strategies & Complete Recommended Settings Playbook

> **Live-Account Reality Notice:** Every strategy rule, indicator, risk calculation, and recommended setting below is engineered for **real MetaTrader 5 live execution** (zero lookahead, real broker tick-loss sizing, margin & min-lot over-risk checks, stop/freeze-level guards, and actual broker fill-price tracking). **Never use `demo` synthetic data to decide live profitability** — `demo` mode exists strictly for offline code testing. Always backtest on **real MT5 broker history (`mt5`)** and forward-test on Paper/Demo before enabling live orders.

> **Tip:** In `live_trader_gui.py`, clicking any **One-Click Preset button** on the **Trading Console** tab automatically loads that strategy's core parameters (timeframe, SL/TP geometry, Break-Even, Trailing, Cooldowns, Max Daily Trades, and Session switches). Use the tables and strategy cards below to configure **every single setting** — including sizing, daily circuit breakers, spread limits, HTF bias, polling interval, and risk tiers.

### 5.1 Quick Strategy Comparison Matrix (All 6 Strategies)

| UI Tab & Setting | `SCALPING` | `MICRO_SCALP` | `SWING` | `BREAKOUT` | `MEAN_REVERSION` | `AUTO_REGIME` |
|---|---|---|---|---|---|---|
| **Preset Default TF** | `M5` | `M5` *(or `M1` low-spread)* | `M15` *(or `H1`)* | `M5` *(or `M15`)* | `M5` *(or `M15`)* | `M5` *(or `M15`)* |
| **Direction** | `BOTH` | `BOTH` | `BOTH` | `BOTH` | `BOTH` | `BOTH` |
| **Sizing Mode** | `RISK_PCT` | `RISK_PCT` | `RISK_PCT` | `RISK_PCT` | `RISK_PCT` | `RISK_PCT` |
| **Risk % / Trade** | `0.5%` | `0.25% – 0.5%` | `0.5% – 1.0%` | `0.5%` | `0.5%` | `0.5%` |
| **Fixed Lot *(fallback)*** | `0.01 – 0.05` | `0.01 – 0.03` | `0.01 – 0.05` | `0.01 – 0.05` | `0.01 – 0.05` | `0.01 – 0.05` |
| **SL Mode** | `SWING_ATR` | `SWING_ATR` | `SWING_ATR` | `SWING_ATR` | `SWING_ATR` | `SWING_ATR` |
| **Swing Bars** | `6` | `5` | `10` | `4` | `5` | `7` |
| **ATR Buffer** | `0.35` | `0.40` | `0.50` | `0.45` | `0.50` | `0.40` |
| **Min / Max SL (`xATR`)** | `0.9` / `2.2` | `1.0` / `2.0` | `1.0` / `3.0` | `1.0` / `2.6` | `1.1` / `2.3` | `0.9` / `2.5` |
| **TP Mode & R:R Ratio** | `RR` `2.0` | `RR` `1.6` *(capped ≤`1.7`)* | `RR` `2.5` | `RR` `2.2` | `RR` `1.5` *(targets BB mid ≤`1.6R`)* | `RR` `2.2` |
| **Max Hold Bars (Time-Stop)** | `28` *(editable; `0`=Off)* | `20` *(editable; `0`=Off)* | `0` (Off) | `0` (Off) | `24` *(editable; `0`=Off)* | `0` (Off — sub-strats use own) |
| **Spread-Aware Break-Even** | **ON** (`1.20R` / `0.15R`) | **ON** (`1.05R` / `0.15R`) | **ON** (`1.25R` / `0.15R`) | **ON** (`1.25R` / `0.20R`) | **ON** (`0.95R` / `0.12R`) | **ON** (`1.20R` / `0.15R`) |
| **ATR Trailing Stop** | **ON** (`1.5R` / `1.0x`) | **OFF** | **ON** (`1.6R` / `1.2x`) | **ON** (`1.75R` / `0.85x`) | **OFF** | **ON** (`1.5R` / `1.1x`) |
| **Max Open / Max Per Dir** | `1` / `1` | `1` / `1` | `1` / `1` | `1` / `1` | `1` / `1` | `1` / `1` |
| **Block Hedging** | **ON** | **ON** | **ON** | **ON** | **ON** | **ON** |
| **Cooldown (Entry / Loss)** | `3` / `6` bars | `2` / `5` bars | `4` / `8` bars | `4` / `7` bars | `4` / `8` bars | `3` / `6` bars |
| **Max Daily Trades** | `6` | `8` | `3` | `5` | `5` | `5` |
| **Daily Max Loss (%)** | `3.0%` | `2.5%` | `3.0%` | `3.0%` | `2.5%` | `3.0%` |
| **Pause Consec Losses** | `3` | `3` | `2` | `3` | `3` | `3` |
| **Require H1 HTF Bias** | **ON** | **ON** | **ON** | **ON** | **ON** *(auto-guards opposing HTF)* | **ON** |
| **Adaptive Learning Guard** | **ON** | **ON** | **ON** | **ON** | **ON** | **ON** |
| **Prime Session Filter** | **ON** | **ON** | **OFF** *(ignored by SWING)* | **OFF** *(ON for M5)* | **OFF** *(ignored by MR)* | **OFF** *(auto-enforced on sub-strats)* |
| **Skip NY Open Spike** | **ON** | **ON** | **OFF** | **ON** | **ON** | **ON** |
| **Avoid Rollover** | **ON** | **ON** | **ON** | **ON** | **ON** | **ON** |
| **Auto-Detect Broker UTC** | **ON** | **ON** | **ON** | **ON** | **ON** | **ON** |
| **Poll (`s`)** | `1.5` | `1.0` (`M1`) / `1.5` (`M5`) | `2.0 – 3.0` | `1.5` (`M5`) / `2.0` (`M15`) | `1.5 – 2.0` | `1.5` |

---

### 5.2 Detailed Per-Strategy Recommendations

#### 1. `SCALPING` — Smart M5 Trend-Pullback + H1 Bias + FVG
- **Best For:** Active trending **London (`07:00–11:30 UTC`)** and **New York (`13:15–17:00 UTC`)** sessions on `XAUUSD` / `EURUSD` / `GBPUSD`. Enters only on disciplined pullbacks into `EMA21` or a recent Fair Value Gap (FVG) aligned with `H1` trend and `EMA9/21/50` stack.
- **Trading Console Settings:**
  - `Strategy`: `SCALPING` | `Timeframe`: `M5` | `Direction`: `BOTH`
  - `Sizing`: `RISK_PCT` | `Risk % / Trade`: `0.5` | `Fixed Lot`: `0.01`–`0.05` *(fallback only)* | `Dry-Run`: **ON** until forward-tested
- **Risk & Protection Settings:**
  - `Stop Loss`: `SL Mode=SWING_ATR`, `Swing Bars=6`, `ATR Buffer=0.35`, `Min SL=0.9`, `Max SL=2.2`
  - `Take Profit & Time-Stop`: `TP Mode=RR`, `R:R Ratio=2.0`, `Max Hold Bars=28` *(~2h 20m on M5; change or set `0` to customize)*
  - `Break-Even & Trailing`: `Break-Even=ON` (`Trigger=1.20R`, `Lock-In=0.15R`), `ATR Trailing=ON` (`Start=1.5R`, `Dist=1.0 ATR`)
  - `Anti-Stacking & Circuit Breakers`: `Max Open Trades=1`, `Max Per Direction=1`, `Block Hedging=ON`, `Entry Cooldown=3`, `Loss Cooldown=6`, `Max Daily Trades=6`, `Daily Max Loss=3.0%`, `Pause Consec Losses=3`, `Max Spread`: broker-matched (see [Section 6.1](#61-broker-symbol--execution-engine-settings))
  - `Filters & Engine`: `Require H1 HTF Bias=ON`, `Adaptive Learning Guard=ON`, `Prime Session Filter=ON`, `Skip NY Open Spike=ON`, `Avoid Rollover=ON`, `Auto-Detect Broker UTC=ON`, `Poll=1.5s`
- **Avoid When:** Spread exceeds `350 pts` (3-digit Gold), during Asian dead hours, or choppy markets (`ADX < 20`, filtered automatically).

#### 2. `MICRO_SCALP` — Fast M1/M5 VWAP + EMA5/13 Momentum Scalp
- **Best For:** Higher-frequency intraday momentum scalping using `EMA5 > EMA13 > EMA50` ribbon, Session VWAP alignment, and relative volume (`>= 0.85x`) for quick snap entries.
- **Trading Console Settings:**
  - `Strategy`: `MICRO_SCALP` | `Timeframe`: `M5` *(preset default, lowest noise)* or `M1` *(highest frequency — use ONLY on raw/low-spread brokers)* or `M15` *(calmer)* | `Direction`: `BOTH`
  - `Sizing`: `RISK_PCT` | `Risk % / Trade`: `0.25`–`0.5` *(smaller per-trade risk due to higher trade count)* | `Dry-Run`: **ON** first
- **Risk & Protection Settings:**
  - `Stop Loss`: `SL Mode=SWING_ATR`, `Swing Bars=5`, `ATR Buffer=0.40`, `Min SL=1.0`, `Max SL=2.0`
  - `Take Profit & Time-Stop`: `TP Mode=RR`, `R:R Ratio=1.6`, `Max Hold Bars=20` *(strict Time-Stop cuts stalled scalps quickly)*
  - `Break-Even & Trailing`: `Break-Even=ON` (`Trigger=1.05R`, `Lock-In=0.15R`), `ATR Trailing=OFF` *(lets quick `1.6R` targets fill cleanly instead of getting wicked out early)*
  - `Anti-Stacking & Circuit Breakers`: `Max Open Trades=1`, `Max Per Direction=1`, `Block Hedging=ON`, `Entry Cooldown=2`, `Loss Cooldown=5`, `Max Daily Trades=8`, `Daily Max Loss=2.5%`, `Pause Consec Losses=3`, `Max Spread`: keep tight (`<= 250 pts` on 3-digit `XAUUSDm`, `<= 15 pts` on 5-digit `EURUSD`)
  - `Filters & Engine`: `Require H1 HTF Bias=ON`, `Adaptive Learning Guard=ON`, `Prime Session Filter=ON`, `Skip NY Open Spike=ON`, `Avoid Rollover=ON`, `Auto-Detect Broker UTC=ON`, `Poll=1.0s` (`M1`) or `1.5s` (`M5`)
- **Engine Note:** `MICRO_SCALP` internally caps R:R at `<= 1.7` (`override_rr=min(rr_ratio, 1.7)`) to keep micro-scalp targets realistic, while `Max Hold Bars` respects your UI setting (preset `20` bars).
- **Avoid When:** Broker spread is wide (micro-scalping loses edge fastest to high spread/commission) or outside London/NY peak liquidity.

#### 3. `SWING` — M15/H1 Multi-Timeframe Structure Continuation
- **Best For:** Lower spread/commission drag, higher Reward-to-Risk potential, and lower screen stress on live accounts. Uses converged `EMA21/50/200` + HTF (`H1` on M15, `H4` on H1) trend bias + relative volume confirmation to ride full intraday/multi-session trend legs without getting shaken out by M1/M5 noise.
- **Trading Console Settings:**
  - `Strategy`: `SWING` | `Timeframe`: `M15` *(recommended default)* or `H1` *(uses `H4` HTF bias)* | `Direction`: `BOTH`
  - `Sizing`: `RISK_PCT` | `Risk % / Trade`: `0.5`–`1.0` | `Dry-Run`: **ON** first
- **Risk & Protection Settings:**
  - `Stop Loss`: `SL Mode=SWING_ATR`, `Swing Bars=10`, `ATR Buffer=0.50`, `Min SL=1.0`, `Max SL=3.0`
  - `Take Profit & Time-Stop`: `TP Mode=RR`, `R:R Ratio=2.5` *(or up to `3.0` on `H1`)*, `Max Hold Bars=0` *(Off — let trend runners play out)*
  - `Break-Even & Trailing`: `Break-Even=ON` (`Trigger=1.25R`, `Lock-In=0.15R`), `ATR Trailing=ON` (`Start=1.6R`, `Dist=1.2 ATR`)
  - `Anti-Stacking & Circuit Breakers`: `Max Open Trades=1`, `Max Per Direction=1`, `Block Hedging=ON`, `Entry Cooldown=4`, `Loss Cooldown=8`, `Max Daily Trades=3`, `Daily Max Loss=3.0%`, `Pause Consec Losses=2`
  - `Filters & Engine`: `Require H1 HTF Bias=ON`, `Adaptive Learning Guard=ON`, `Prime Session Filter=OFF` *(ignored by `SWING` so clean structure setups trigger across all liquid hours)*, `Skip NY Open Spike=OFF`, `Avoid Rollover=ON`, `Auto-Detect Broker UTC=ON`, `Poll=2.0s`–`3.0s`
- **Avoid When:** Holding right into major high-impact news (FOMC / CPI / NFP) if you want to avoid slippage on wider structural stops.

#### 4. `BREAKOUT` — SMC Structure Breakout (MSS) & Trend Sweep
- **Best For:** Explosive expansion sessions on volatile instruments like Gold (`XAUUSD`) and Nasdaq (`USTEC`). Captures HTF-aligned 10-bar Market Structure Shift (MSS) breakouts with volume (`>= 0.90x`) plus trend-continuation liquidity sweeps that reclaim `EMA21`.
- **Trading Console Settings:**
  - `Strategy`: `BREAKOUT` | `Timeframe`: `M5` *(active)* or `M15` *(fewer fakeouts)* | `Direction`: `BOTH`
  - `Sizing`: `RISK_PCT` | `Risk % / Trade`: `0.5` | `Dry-Run`: **ON** first
- **Risk & Protection Settings:**
  - `Stop Loss`: `SL Mode=SWING_ATR`, `Swing Bars=4` *(tight breakout shelf)*, `ATR Buffer=0.45`, `Min SL=1.0`, `Max SL=2.6`
  - `Take Profit & Time-Stop`: `TP Mode=RR`, `R:R Ratio=2.2`, `Max Hold Bars=0` *(Off)*
  - `Break-Even & Trailing`: `Break-Even=ON` (`Trigger=1.25R`, `Lock-In=0.20R`), `ATR Trailing=ON` (`Start=1.75R`, `Dist=0.85 ATR` — gives breakout room before tightening)
  - `Anti-Stacking & Circuit Breakers`: `Max Open Trades=1`, `Max Per Direction=1`, `Block Hedging=ON`, `Entry Cooldown=4`, `Loss Cooldown=7`, `Max Daily Trades=5`, `Daily Max Loss=3.0%`, `Pause Consec Losses=3`
  - `Filters & Engine`: `Require H1 HTF Bias=ON`, `Adaptive Learning Guard=ON`, `Prime Session Filter`: **ON** on `M5` (avoids Asian false breakouts) or **OFF** on `M15`, `Skip NY Open Spike=ON`, `Avoid Rollover=ON`, `Auto-Detect Broker UTC=ON`, `Poll=1.5s`
- **Avoid When:** Bank holidays or dead pre-news chop where range breakouts repeatedly snap back (`ADX < 20` is filtered automatically).

#### 5. `MEAN_REVERSION` — Flat-Range Bollinger + VWAP Reversal
- **Best For:** Sideways / consolidating markets (Asian range, mid-week ranges before CPI/FOMC) where trend strategies stay flat. Strictly requires flat market geometry (`ADX < 22` and `EMA50 slope < 0.85 ATR`), price stretched past Bollinger 2.0-std & VWAP with extreme RSI (`<= 37` / `>= 63`), and a rejection snapback candle.
- **Trading Console Settings:**
  - `Strategy`: `MEAN_REVERSION` | `Timeframe`: `M5` or `M15` | `Direction`: `BOTH`
  - `Sizing`: `RISK_PCT` | `Risk % / Trade`: `0.5` | `Dry-Run`: **ON** first
- **Risk & Protection Settings:**
  - `Stop Loss`: `SL Mode=SWING_ATR`, `Swing Bars=5`, `ATR Buffer=0.50`, `Min SL=1.1`, `Max SL=2.3`
  - `Take Profit & Time-Stop`: `TP Mode=RR`, `R:R Ratio=1.5`, `Max Hold Bars=24` *(exits range trades that fail to mean-revert)*
  - `Break-Even & Trailing`: `Break-Even=ON` (`Trigger=0.95R`, `Lock-In=0.12R`), `ATR Trailing=OFF` *(mean reversion should book fixed profit cleanly at the Bollinger mid-band)*
  - `Anti-Stacking & Circuit Breakers`: `Max Open Trades=1`, `Max Per Direction=1`, `Block Hedging=ON`, `Entry Cooldown=4`, `Loss Cooldown=8`, `Max Daily Trades=5`, `Daily Max Loss=2.5%`, `Pause Consec Losses=3`
  - `Filters & Engine`: `Require H1 HTF Bias=ON`, `Adaptive Learning Guard=ON`, `Prime Session Filter=OFF` *(ignored by `MEAN_REVERSION` so it catches quiet ranges)*, `Skip NY Open Spike=ON`, `Avoid Rollover=ON`, `Auto-Detect Broker UTC=ON`, `Poll=1.5s`–`2.0s`
- **Engine Note:** Automatically sets TP to the Bollinger mid-band (`bb_mid`, capped at `1.6R` / `override_rr <= 1.5`), uses your `Max Hold Bars` setting (preset `24` bars), and always blocks fading a strong opposing HTF trend (`htf_bias == -1` blocks LONG; `+1` blocks SHORT) while allowing `NEUTRAL` or aligned HTF bias.
- **Avoid When:** High-impact directional trend days (NFP, CPI, rate surprises).

#### 6. `AUTO_REGIME` — Adaptive ADX/Slope Meta-Router
- **Best For:** Hands-off "all-weather" monitoring when you don't know whether the day will trend or range. Dynamically routes every closed bar based on live regime math:
  - **Strong Trend (`ADX >= 24` & aligned HTF):** tries `SWING` → `SCALPING` → `BREAKOUT`
  - **Active Intraday Trend (`ADX 20–24` & Prime London/NY):** tries `SCALPING` → `MICRO_SCALP` → `BREAKOUT`
  - **Flat Range (`ADX < 20` & `EMA50 slope < 0.70 ATR`):** deploys `MEAN_REVERSION`
  - **Transitional Chop (everything else):** stands aside cleanly
- **Trading Console Settings:**
  - `Strategy`: `AUTO_REGIME` | `Timeframe`: `M5` *(more active)* or `M15` *(higher signal quality)* | `Direction`: `BOTH`
  - `Sizing`: `RISK_PCT` | `Risk % / Trade`: `0.5` | `Dry-Run`: **ON** first
- **Risk & Protection Settings:**
  - `Stop Loss`: `SL Mode=SWING_ATR`, `Swing Bars=7`, `ATR Buffer=0.40`, `Min SL=0.9`, `Max SL=2.5`
  - `Take Profit & Time-Stop`: `TP Mode=RR`, `R:R Ratio=2.2`, `Max Hold Bars=0` *(sub-strategies automatically apply their own Time-Stop when routed: `SCALPING=28`, `MICRO_SCALP=20`, `MEAN_REVERSION=24`)*
  - `Break-Even & Trailing`: `Break-Even=ON` (`Trigger=1.20R`, `Lock-In=0.15R`), `ATR Trailing=ON` (`Start=1.5R`, `Dist=1.1 ATR`)
  - `Anti-Stacking & Circuit Breakers`: `Max Open Trades=1`, `Max Per Direction=1`, `Block Hedging=ON`, `Entry Cooldown=3`, `Loss Cooldown=6`, `Max Daily Trades=5`, `Daily Max Loss=3.0%`, `Pause Consec Losses=3`
  - `Filters & Engine`: `Require H1 HTF Bias=ON`, `Adaptive Learning Guard=ON`, `Prime Session Filter=OFF` *(`AUTO_REGIME` automatically enforces prime session on `SCALPING`, `MICRO_SCALP`, and `BREAKOUT` while allowing `SWING` and `MEAN_REVERSION` outside prime hours)*, `Skip NY Open Spike=ON`, `Avoid Rollover=ON`, `Auto-Detect Broker UTC=ON`, `Poll=1.5s`
- **Avoid When:** You specifically want to isolate and tune one single strategy's performance telemetry first (test individual strategies first, then graduate to `AUTO_REGIME`).

---

### 5.3 Account Risk Profile Tiers (Scale Settings to Your Account)

| Risk Tier | Ideal Use Case | `Sizing Mode` | `Risk % / Trade` | `Daily Max Loss (%)` | `Pause Consec Losses` | `Max Open Trades` |
|---|---|---|---:|---:|---:|---:|
| **Conservative / Prop-Firm** | Funded challenges (4–5% daily DD rules) or new Live accounts | `RISK_PCT` | `0.25% – 0.35%` | `1.5% – 2.0%` | `2` | `1` |
| **Balanced (Recommended)** | Standard Demo / Live accounts | `RISK_PCT` | `0.50%` | `2.5% – 3.0%` | `3` | `1` |
| **Active / Experienced** | Verified edge after 50+ positive trades on your broker | `RISK_PCT` | `0.75% – 1.00%` | `3.0% – 4.0%` | `3` | `1` |

---

## 6. Recommended Settings for Every System Feature, Symbol & Mode

### 6.1 Broker, Symbol & Execution Engine Settings

#### Exness Cent (`USC` / `-c`) & USD (`USD` / `-m` / Raw) Dual-Account Support
The **Trading Console** includes an **`Account`** selector (`AUTO`, `EXNESS_CENT`, `EXNESS_STD`, `USD_RAW`):
- **`AUTO` (Recommended):** Automatically detects whether your connected MT5 terminal is an **Exness Standard Cent** account (`USC` / `EUC` / `GBC`, `-c` suffix) or a **USD** account (`-m` suffix on Exness Standard, no suffix on Exness Pro/Raw/Zero & other brokers), refreshes the Symbol dropdown with tradeable broker pairs, auto-adapts symbols (`XAUUSDm` ↔ `XAUUSDc` ↔ `XAUUSD`), and formats balances/P&L in `USC` (with `≈ $USD` equivalent) or `$`.
- **`EXNESS_CENT`:** Forces Exness Standard Cent pairs (`XAUUSDc`, `EURUSDc`, `GBPUSDc`, `USDJPYc`, `XAGUSDc`, `AUDUSDc`, `USDCADc`, `GBPJPYc`). *Note: Stock indices (`USTEC`, `US30`) are not offered on Exness Standard Cent accounts — use a USD account for indices.*
- **`EXNESS_STD`:** Forces Exness Standard USD pairs (`XAUUSDm`, `EURUSDm`, `GBPUSDm`, `USDJPYm`, `USTECm`, `US30m`).
- **`USD_RAW`:** Forces unsuffixed USD pairs (`XAUUSD`, `EURUSD`, `GBPUSD`, `USDJPY`, `USTEC`, `US30`) for Exness Pro/Raw/Zero and other brokers.
- **Lot Sizing on Cent vs USD:** `RISK_PCT` reads `ACCOUNT_BALANCE` and `SYMBOL_TRADE_TICK_VALUE_LOSS` directly in the account's native currency (`USC` on Cent, `USD` on USD), so percentage risk sizing is mathematically exact on both account types (1 cent lot = 0.01 standard lot).

#### Symbol-Specific Adjustments
| Symbol Family | Typical Precision | Live `Max Spread (pts)` | Backtester `Spread` (price units) | `Auto-UTC` / Manual Fallback | Best Strategies |
|---|---:|---:|---:|---|---|
| **Gold Cent (`XAUUSDc`, Exness Cent)** | `0.001` (`3` dig) or `0.01` (`2` dig) | `300 – 400` *(3-dig)* / `30 – 45` *(2-dig)* | `0.25 – 0.35` | **ON** (detects `0`) | `SWING`, `BREAKOUT`, `SCALPING`, `AUTO_REGIME` |
| **Gold Standard (`XAUUSDm`, 3-dig Exness USD)** | `0.001` (`3` digits) | `300 – 350` (`250` for `MICRO_SCALP`) | `0.20 – 0.30` | **ON** (detects `0`) | `SWING`, `BREAKOUT`, `SCALPING`, `AUTO_REGIME` |
| **Gold Raw (`XAUUSD`, 2-dig Pro/IC/FTMO)** | `0.01` (`2` digits) | `30 – 40` (`25` for `MICRO_SCALP`) | `0.25 – 0.35` | **ON** (detects `0` / `+2` / `+3`) | `SWING`, `BREAKOUT`, `SCALPING`, `AUTO_REGIME` |
| **Forex Majors (`EURUSDc`/`m`, `GBPUSDc`/`m`)** | `0.00001` (`5` digits) | `20 – 35` (`15` for `MICRO_SCALP`) | `0.00015` | **ON** | `SCALPING`, `MICRO_SCALP`, `SWING`, `MEAN_REVERSION` |
| **JPY Pairs (`USDJPYc`/`m`, `GBPJPYc`/`m`)** | `0.001` (`3` digits) | `25 – 40` (`20` for `MICRO_SCALP`) | `0.020` | **ON** | `SWING`, `SCALPING`, `BREAKOUT` |
| **Nasdaq / Dow (`USTECm`/`USTEC`, `US30m`/`US30` — USD only)** | `0.01` / `0.1` | `250 – 400` *(check broker)* | `1.50 – 2.50` | **ON** | `BREAKOUT`, `SWING` *(focus NY `13:15–17:00 UTC`)* |

> **Rule of Thumb for `Max Spread (pts)`:** Watch the live `Spread: XX pts` KPI card on the Trading Console during normal London/NY trading and set `Max Spread (pts)` to **~1.5× normal spread**. This blocks sudden news/rollover spread spikes without choking normal fills.

#### Core Mode & Engine Controls (Console & Risk Tabs)
| Feature / Setting | Options | Recommended Setting | When to Change |
|---|---|---|---|
| **`Direction`** | `BOTH`, `LONG_ONLY`, `SHORT_ONLY` | **`BOTH`** | Switch to `LONG_ONLY` or `SHORT_ONLY` only if a strong macro trend or your `Trade Journal` / `AI Mistake Learner` proves one side consistently bleeds on your instrument. |
| **`Sizing Mode`** | `RISK_PCT`, `FIXED_LOT` | **`RISK_PCT`** | Always prefer `RISK_PCT` so wider structural stops automatically take smaller lots. Only use `FIXED_LOT` (`0.01`) for tiny micro-accounts where broker min-lot (`0.01`) already exceeds `0.5%` risk. |
| **`Fixed Lot`** | numeric (e.g. `0.01`) | **`0.01 – 0.05`** | Acts as fallback lot if `FIXED_LOT` is active or if broker tick-value metadata is unavailable. Keep small (`0.01`) for safety. |
| **`SL Mode`** | `SWING_ATR`, `ATR`, `POINTS` | **`SWING_ATR`** | `SWING_ATR` respects real market structure AND rejects chased entries exceeding `Max SL (xATR)` regardless of broker digit precision. Use `ATR` for pure volatility stops (`max(1.2, Min SL) × ATR`). Avoid `POINTS` on live accounts unless fixed-point stops are required; if used, scale `Fixed SL (pts)` to your broker's exact `_Point` size (e.g., on 3-digit `XAUUSDm` where `1000 pts = $1.00`, real M5 SL is `5,000–9,000 pts` = `$5–$9`; on 2-digit `XAUUSD`, `500–900 pts`; on 5-digit `EURUSD`, `150–250 pts` = `15–25 pips`). |
| **`TP Mode`** | `RR`, `POINTS` | **`RR`** | Keeps reward proportional to actual SL risk. Only use `POINTS` (`Fixed TP (pts)`) for fixed-target setups scaled to broker points (e.g., `10,000–18,000 pts` = `$10–$18` on 3-digit `XAUUSDm`, `300–500 pts` = `30–50 pips` on 5-digit `EURUSD`). |
| **`Dry-Run / Paper Simulator`** | ON / OFF | **ON first** | Keep **ON** for your first 30–50 live-tick trades per strategy/symbol to collect real `trade_telemetry.jsonl` MFE/MAE data with zero financial risk before switching to MT5 Demo/Live. |
| **`Auto-Detect Broker UTC`** | ON / OFF | **ON** | Auto-reads broker server clock directly from MT5 ticks (`detect_broker_utc_offset`). Only turn OFF if offline; set `Manual UTC` to `0` (Exness), `+2` (IC/FTMO winter), or `+3` (IC/FTMO summer). |
| **`Magic #`** | integer (e.g. `20261225`) | **Unique per instance** | Default `20261225` is fine for one bot. If running multiple instances simultaneously (e.g., `XAUUSDm` + `EURUSD`), assign distinct Magic Numbers (`20261225`, `20261226`, …) so positions, `Close All`, and closed-deal sync stay 100% isolated. |
| **`Poll (s)`** | `>= 0.5` sec | **`1.5` (`M5`)** | Use `1.0` for `M1` `MICRO_SCALP` (tighter tick BE/trail responsiveness), `1.5` for `M5`, and `2.0 – 3.0` for `M15`/`H1` to minimize CPU/IPC overhead. |

---

### 6.2 Live Auto-Trader Pro — Feature-by-Feature Settings (All 6 Tabs)

#### Tab 1: Trading Console
- **One-Click Strategy Presets:** Click your target strategy button (`Scalping`, `Micro Scalp`, `Swing`, `Breakout`, `Mean Reversion`, `Auto Regime`) first, then adjust `Symbol`, `Risk % / Trade`, and `Max Spread (pts)` for your broker, and click **`Save`** to persist into `live_trader_settings.json`.
- **`Close All`:** Emergency kill-switch for all positions carrying your bot's `Magic #` (safe to click while running — queues thread-safely inside the active MT5 worker loop; also clears active Paper positions in Dry-Run mode).

#### Tab 2: Risk & Protection (Recommended Baseline for Every Live Run)
| Protection Feature | Recommended Setting | Why It Matters |
|---|---|---|
| **Spread-Aware Break-Even** | **ON** (`1.05R–1.25R` trigger, `0.12R–0.20R` lock) | Locks genuine profit above `max(be_lock_r * risk, 1.5 * spread)` so BE exits don't turn into negative commission scratches. Don't set trigger `< 0.90R` or normal pullbacks will choke winners. |
| **ATR Trailing Stop** | **ON** for trend strats (`SCALPING`, `SWING`, `BREAKOUT`, `AUTO_REGIME`); **OFF** for quick/range strats (`MICRO_SCALP`, `MEAN_REVERSION`) | Lets trend runners capture outsized moves while letting fixed-target scalps/reversals fill TP cleanly. |
| **Max Hold Bars (Time-Stop)** | `20` (`MICRO_SCALP`), `24` (`MEAN_REVERSION`), `28` (`SCALPING`), `0` (`SWING` / `BREAKOUT`) | Exits dead sideways scalps before momentum decays into reversals. |
| **Max Open Trades & Max Per Direction** | **`1`** and **`1`** | Hard anti-stacking protection — eliminates multiple correlated entries getting wiped out by one wick. |
| **Block Simultaneous Hedging** | **ON** | Prevents simultaneous LONG + SHORT spread/commission bleed on the same symbol. |
| **Entry / Loss Cooldown (bars)** | `2–4` entry / `5–8` loss | Stops rapid re-entry into choppy whipsaws immediately after a stop-out. |
| **Daily Max Loss (%) & Pause Consec Losses** | `2.5%–3.0%` & `2–3` | Hard daily equity circuit breaker — locks new entries automatically until the next UTC day (`00:00 UTC`). |
| **Require H1 HTF Trend Bias** | **ON** | Aligns `M1`/`M5`/`M15` entries with `H1` `EMA20/EMA50` trend (and `M30`/`H1` with `H4`). |
| **Skip NY Open Spike & Avoid Rollover** | **ON** & **ON** (`Skip NY Spike` optional OFF for `SWING`) | Avoids `12:55–13:15 UTC` NY Open whipsaws and `21:00–00:30 UTC` illiquid rollover spread explosions. |

#### Tab 3: Strategy Backtester (`Strategy Backtester` Tab)
- **`Data`:** Defaults to **`mt5`** (real historical OHLCV bars from your live broker symbol) — **always use `mt5` or real broker `csv` history before trading live.** (`demo` is synthetic data for offline software verification only, never for judging real-money profitability.)
- **`TF`:** Match the timeframe you plan to trade (`M5` for `SCALPING`/`MICRO_SCALP`/`BREAKOUT`/`AUTO_REGIME`, `M15` or `H1` for `SWING`).
- **`Bars`:** **`3500 – 5000`** (fast ~5–8s run covering multiple market regimes; raise to `8000+` on `M1`).
- **`Bal` & `Risk%`:** Match your real planned risk (`10000`, `0.5` or `1.0`).
- **`Spread`:** Set realistic price-unit spread from [Section 6.1](#61-broker-symbol--execution-engine-settings) (e.g., `0.25` for Gold, `0.00015` for EURUSD, `1.5` for USTEC).
- **Note on Inherited Settings:** The backtester uses `Direction` from Tab 1 and `Manual UTC` offset from Tab 2 (ignored in `demo` mode).
- **Pass Criteria before clicking `Apply Winner to Bot`:**
  - `Trades >= 15` (ideally `>= 30` for statistical confidence)
  - `Profit Factor >= 1.35` and `Expectancy (R) >= +0.15R`
  - `Max DD% <= 6.0%` (at `1.0%` risk) or `<= 3.5%` (at `0.5%` risk)
  - Healthy `MFE / MAE` ratio (`avg MFE > avg MAE`, ideally `>= 1.5×`)

#### Tab 4: Trade Journal (`Trade Journal` Tab)
- **`Filter`:** Use **`CLOSED`** for clean P&L review, **`LOSS`** when auditing losing setups, and **`BE`** to check whether Break-Even is choking winners (`BE Rate >= 20%` suggests raising `BE Trigger (R)` to `1.20R–1.25R`).
- **`Repair & Deduplicate CSV (Backup First)`:** Click **once** if `Dups > 0` or `Bad BE > 0` appears on the Mistakes KPI card (creates a timestamped backup automatically before cleaning duplicate closed deals or mislabeled BE rows).
- **Forensic Mistake Diagnostics:** Double-click any **`CRITICAL`** or **`WARNING`** row to view exact root-cause evidence and the recommended fix. Audit the **Hourly P&L** bar chart weekly to spot recurring losing hours.

#### Tab 5: AI Mistake Learner (`AI Mistake Learner` Tab)
- **`Auto-Enforce Learned Guardrails`:** Keep **ON** during Live trading. `AdaptiveLearner` automatically updates `lessons_learned.json` on every trade close and feeds rules directly into `RiskManager`:
  - **Toxic UTC Hours (auto-blocked):** triggers when an hour has `>= 4` trades, `WR <= 22%`, and `Net <= -$150`.
  - **Oversized SL Ceiling (auto-blocked, symbol-scoped):** triggers when `SL >= 12.0` price units has `0` wins across `>= 3` trades and `Net < -$250`, and applies strictly to the symbol family it was learned on (e.g., `XAUUSD` / `XAUUSDm`) so a Gold cap never interferes with indices like `USTEC`/`US30`.
  - **Side Risk Throttle (`0.50x`):** triggers when `LONG` or `SHORT` has `>= 8` trades, `PF < 0.65`, and `Net < -$300`.
  - **Strategy Risk Throttle (`0.50x`):** triggers when a strategy has `>= 6` trades, `PF < 0.60`, and `Net < -$300`.
  - **MFE Reversal Alert (`advice`):** flags when `>= 35%` of losers reached `>= 0.85R` MFE before stopping out (recommends lowering `BE Trigger` toward `0.95R`).
- **Switching to a Fresh Strategy / Paper Phase:** If historical v1 `SCALPING` losses in `trade_journal.csv` are throttling a newly upgraded v3 strategy during Paper testing, archive/rename old `trade_journal.csv` (or temporarily uncheck **Auto-Enforce** during Paper calibration) so the learner builds clean MFE/MAE telemetry on the new strategy.
- **Weekly Routine:** Select losing trades tagged `MFE_REVERSAL`, `STALLED_SCALP`, or `BE_CHOKED_WINNER`, add a short **Trader Reflection Note** → click **`Save Note`** → click **`Re-Learn from Journal & Telemetry`** → click **`Export Learning Report (.md)`**.

#### Tab 6: Execution Log (`Execution Log` Tab)
- Watch color-coded tags during live/paper runs: **`INFO`** (grey/white status), **`SIGNAL`** (blue — setups, BE moves, adaptive risk scaling), **`ORDER`** (green — fills & profitable closes), **`WARN`** (amber — risk-manager blocks, spread/session filters, losing closes), **`ERROR`** (red — daily loss lock, order/IPC errors).
- Click **`Export Log...`** at the end of any troubleshooting or paper-testing session to archive full timestamped execution traces.

---

### 6.3 Strategy Reverse-Engineer (`gui.py` & `main.py`) — Recommended Rule-Mining Settings

Use these parameter presets in the **Strategy Reverse-Engineer GUI** (`gui.py`) or **CLI** (`main.py`):

| Mining Goal / Style | `Timeframe` | `R:R Ratio` | `Lookforward` | `Swing Lookback` | `ATR Buffer` | `Min Samples` | `Cost (R)` | `Cooldown` | `BE Trigger (R)` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **M1 Fast Scalp Mining** | `M1` | `1.6` | `30` *(30m)* | `5` | `0.40` | `35` | `0.08` | `3` | `0.0` or `1.05` |
| **M5 Intraday / Scalp *(Default)*** | `M5` | `2.0` | `36` *(3h)* | `6` | `0.35` | `25` | `0.05` | `4` | `0.0` or `1.15` |
| **M15 Swing Mining** | `M15` | `2.5` | `32` *(8h)* | `10` | `0.50` | `25` | `0.05` | `4` | `0.0` or `1.25` |
| **H1 Structure Mining** | `H1` | `2.5 – 3.0` | `24` *(1d)* | `10` | `0.50` | `20` | `0.04` | `3` | `0.0` or `1.25` |
| **Conservative High-WR Mining** | `M5` / `M15` | `1.5` | `24` | `6` | `0.40` | `30` | `0.05` | `3` | `0.95` |

- **`Source`:** Prefer **`MetaTrader 5`** (`10,000` bars pulled automatically) or a multi-month **`CSV / TXT`** export (`>= 5,000` bars). Use **`Demo (Multi-Regime)`** only to test the pipeline offline.
- **`UTC Offset` (CRITICAL for Session Features):** Must match your broker's server clock:
  - **Exness / UTC Brokers:** `0`
  - **IC Markets / FTMO / Pepperstone / Eightcap:** `2` (Northern winter) or `3` (Northern summer / DST)
- **Out-of-Sample Pass Criteria (30% Unseen Validation Tab):**
  - `Trades >= 30` (non-overlapping after `Cooldown`)
  - `Win %` clearly above `Break-Even Win Rate` (`> +5%` buffer)
  - `Net Exp >= +0.10R` after spread/commission `Cost (R)` and `PF >= 1.30`
  - Smooth upward `Selected Rule Out-of-Sample R-Equity Curve` with acceptable `Max DD` (`<= 8R`) and `CL` (`<= 6`). **Never deploy negative-expectancy rules live.**

---

### 6.4 TradingView Pine Script v5 Exporter (`best_strategy_rules.pine`)
- **Chart Matching:** Apply the exported indicator to the **exact same symbol and timeframe** you mined (e.g., `XAUUSD` on `5m`). Session logic uses built-in `hour(time, "UTC")`, so no timezone shift is needed on TradingView.
- **`Signal Cooldown (bars)` input:** Keep matched to the miner's `Cooldown` setting (`3` for M1, `4` for M5/M15) to prevent stacked alert spam on consecutive bars.
- **Alerts:** Create TradingView alerts on `Reverse-Engineered LONG` and `Reverse-Engineered SHORT` set to **Once Per Bar Close** (matches the indicator's zero-lookahead shift-1 design).

---

### 6.5 Standalone Native MT5 Expert Advisor (`ReverseEngineer_EA.mq5` v2.10)

> **Important:** In MetaTrader 5, switching `InpStrategy` does **not** automatically change the remaining numeric inputs. Copy the matching column below when attaching `ReverseEngineer_EA` to a chart:

| MQL5 Input Parameter | `STRAT_SCALPING` *(Attach to `M5`)* | `STRAT_SWING` *(Attach to `M15` or `H1`)* | `STRAT_BREAKOUT` *(Attach to `M5` or `M15`)* |
|---|---:|---:|---:|
| **`InpStrategy`** | `STRAT_SCALPING` | `STRAT_SWING` | `STRAT_BREAKOUT` |
| **`InpMagicNumber`** | `20261225` *(unique per chart)* | `20261226` | `20261227` |
| **`InpRiskPercent`** | `0.5` | `0.5 – 1.0` | `0.5` |
| **`InpMaxSpreadPts`** | `350.0` *(3-dig Gold)* / `30.0` *(FX)* | `350.0` *(3-dig Gold)* / `35.0` *(FX)* | `350.0` *(3-dig Gold)* / `30.0` *(FX)* |
| **`InpMaxOpenTrades`** | `1` | `1` | `1` |
| **`InpBlockHedging`** | `true` | `true` | `true` |
| **`InpSwingLookback`** | `6` | `10` | `4` |
| **`InpATRPeriod`** | `14` | `14` | `14` |
| **`InpATRBuffer`** | `0.35` | `0.50` | `0.45` |
| **`InpMinSL_ATR`** | `0.9` | `1.0` | `1.0` |
| **`InpMaxSL_ATR`** | `2.2` | `3.0` | `2.6` |
| **`InpRRRatio`** | `2.0` | `2.5` | `2.2` |
| **`InpMaxHoldBars`** | `28` | `0` *(Off)* | `0` *(Off)* |
| **`InpEnableBE`** | `true` | `true` | `true` |
| **`InpBETriggerR`** | `1.20` | `1.25` | `1.25` |
| **`InpBELockR`** | `0.15` | `0.15` | `0.20` |
| **`InpEnableTrail`** | `true` | `true` | `true` |
| **`InpTrailStartR`** | `1.50` | `1.60` | `1.75` |
| **`InpTrailATRMult`** | `1.00` | `1.20` | `0.85` |
| **`InpSessionFilter`** | `true` | `false` *(auto-bypassed)* | `true` (`M5`) / `false` (`M15`) |
| **`InpSkipNYOpenSpike`** | `true` | `false` | `true` |
| **`InpAvoidRollover`** | `true` | `true` | `true` |
| **`InpCooldownBars`** | `3` | `4` | `4` |
| **`InpLossCooldownBars`** | `6` | `8` | `7` |
| **`InpMaxDailyTrades`** | `6` | `3` | `5` |
| **`InpMaxConsecLosses`** | `3` | `2` | `3` |
| **`InpDailyMaxLossPct`** | `3.0` | `3.0` | `3.0` |

> **Built-in Live Safeguards (`v2.10` & Python Engine):** Both the Python Live Trader (`mt5_broker.py`) and native EA (`ReverseEngineer_EA.mq5`) automatically enforce: real `SYMBOL_TRADE_TICK_VALUE_LOSS` risk sizing, pre-trade free-margin & `order_check` validation, min-lot over-risk protection (blocks orders if broker min-lot forces risk above safety cap), `TRADE_STOPS_LEVEL` + `TRADE_FREEZE_LEVEL` guards, real fill-price recording after slippage, and restart-safe Break-Even recovery if the app or MT5 restarts while a trade is already open. Always compile cleanly (`F7` in MetaEditor) and verify on an MT5 **Demo** account first.

---

## 7. Closed-Loop Self-Learning Journal

Every closed trade updates two synchronized stores:
1. **`trade_journal.csv`**: Deduplicated human-readable ledger (`timestamp, ticket, symbol, timeframe, style, direction, lots, entry_price, sl, tp, exit_price, profit, outcome, mode, reason_context`) with honest `WIN` / `BE` / `LOSS` classification.
2. **`trade_telemetry.jsonl`**: Rich machine-readable JSONL log capturing `mfe_r`, `mae_r`, `hold_minutes`, `exit_reason`, `utc_hour`, `session`, `htf_bias`, `adx`, `rsi`, `atr`, `sl_atr_ratio`, `spread_pts`, `mistake_tags`, and your custom `trader_note`.

On every trade close (or clicking **Re-Learn** in the `AI Mistake Learner` tab), `AdaptiveLearner` recomputes `lessons_learned.json`:
- **Toxic UTC Hours:** Auto-blocks hours with repeated high-loss, low-win-rate trades.
- **Learned SL Ceiling:** Caps SL distance if oversized chased stops consistently fail.
- **Side / Strategy Risk Throttles:** Automatically scales risk to `0.50x` on underperforming sides/strategies until Profit Factor recovers.
- **MFE/MAE Diagnostics:** Alerts when profitable trades reverse into full SL (`MFE_REVERSAL`) or BE cuts winners prematurely.

---

## 8. How to Extend & Add New Strategies

Create a new file `trading_system/strategies/my_strategy.py`:

```python
from typing import Optional
from trading_system.core.models import MarketSnapshot, StrategyConfig
from trading_system.strategies.base import BaseStrategy, StrategyDraft, register_strategy

@register_strategy
class MyCustomStrategy(BaseStrategy):
    name = "MY_CUSTOM"
    label = "MY CUSTOM (Custom Setup)"
    uses_session_filter = True
    description = "Describe entry logic and ideal market regime."
    preset = {
        "timeframe": "M5", "sl_mode": "SWING_ATR", "swing_lookback": 6,
        "atr_buffer": 0.35, "min_sl_atr": 0.9, "max_sl_atr": 2.2,
        "tp_mode": "RR", "rr_ratio": 2.0, "max_hold_bars": 24,
        "be_enabled": True, "be_trigger_r": 1.2, "be_lock_r": 0.15,
        "trail_enabled": True, "trail_start_r": 1.5, "trail_atr_mult": 1.0,
        "cooldown_bars": 3, "loss_cooldown_bars": 6, "max_daily_trades": 5,
        "session_filter": True, "skip_ny_open_spike": True,
    }

    def evaluate(self, snap: MarketSnapshot, cfg: StrategyConfig, *, enforce_session: bool = False):
        # Inspect snap.ema9, snap.ema21, snap.adx, snap.rsi, snap.htf_bias, snap.vwap, etc.
        return None, "Waiting for custom setup"
```

Then add `my_strategy` to the import list in `trading_system/strategies/__init__.py`. It will immediately appear everywhere in the app and backtester.

---

## 9. Verification & Safety Checklist

Run the full automated test suite anytime after making edits:
```powershell
python -m pytest -v tests/test_system.py
```

**Before trading real money:**
- Always verify your strategy on **actual MT5 historical data** for your specific broker symbol inside the **Strategy Backtester** tab.
- Forward-test in **Dry-Run / Paper Mode** (ON by default) or an **MT5 Demo Account** for at least 30–50 trades so `trade_telemetry.jsonl` and `lessons_learned.json` calibrate to your broker's spread and volatility.
- Keep `Risk % / Trade <= 0.5%–1.0%` and `Daily Max Loss <= 3.0%`.
