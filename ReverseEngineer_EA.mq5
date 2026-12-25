//+------------------------------------------------------------------+
//|                                          ReverseEngineer_EA.mq5  |
//|   MT5 Multi-Strategy Pro EA v2.10 (Live-Account Hardened Parity) |
//|                                                                  |
//|  Live-account engineering safeguards:                            |
//|   1. Uses TimeGMT() directly (zero manual UTC offset mistakes)   |
//|   2. Mandatory H1/H4 EMA20/EMA50 Higher-Timeframe bias alignment |
//|   3. True strategy parity: SCALPING, SWING (EMA200+Vol), BREAKOUT|
//|   4. ATR-clamped SL + Risk-% sizing (TICK_VALUE_LOSS + Margin +  |
//|      min-lot over-risk guard)                                    |
//|   5. Spread-aware BE + ATR Trail + Time-Stop + Freeze-Level guard|
//|   6. Restart-safe BE recovery, Loss Cooldown, Consec-Loss Pause  |
//|      & Daily Max-Loss Circuit Breaker                            |
//+------------------------------------------------------------------+
#property copyright "Reverse Engineer Project v3"
#property version   "2.10"
#property strict

#include <Trade\Trade.mqh>

enum ENUM_STRATEGY_MODE
{
   STRAT_SCALPING = 0,     // Smart Trend-Pullback Scalp (M5 + H1)
   STRAT_SWING    = 1,     // MTF Structure Swing (M15/H1 + EMA200 + H1/H4)
   STRAT_BREAKOUT = 2      // SMC First-Bar MSS Breakout & Trend Sweep
};

//--- Input Parameters
input group "=== Strategy & General ==="
input ENUM_STRATEGY_MODE InpStrategy      = STRAT_SCALPING;
input ulong              InpMagicNumber   = 20261225;   // Unique EA Magic Number
input double             InpRiskPercent   = 0.5;        // Dynamic Risk per trade (% balance)
input double             InpMaxSpreadPts  = 350.0;      // Max spread in points (0 = disabled)
input int                InpMaxOpenTrades = 1;          // Max concurrent bot trades (anti-stacking)
input bool               InpBlockHedging  = true;       // Block opposite direction while open

input group "=== Stop Loss, ATR Clamps, TP & Time-Stop ==="
input int    InpSwingLookback = 6;      // Swing High/Low lookback bars
input int    InpATRPeriod     = 14;     // ATR period
input double InpATRBuffer     = 0.35;   // ATR buffer beyond swing
input double InpMinSL_ATR     = 0.9;    // Minimum SL distance in ATR
input double InpMaxSL_ATR     = 2.2;    // Maximum SL distance in ATR (rejects chased stops)
input double InpRRRatio       = 2.0;    // Reward-to-Risk target
input int    InpMaxHoldBars   = 28;     // Time-Stop max bars held (0 = disabled)

input group "=== Spread-Aware Break-Even & ATR Trailing ==="
input bool   InpEnableBE      = true;   // Enable Break-Even protection
input double InpBETriggerR    = 1.20;   // Trigger BE at +R multiple
input double InpBELockR       = 0.15;   // Lock-in profit (+R, min 1.5x spread)
input bool   InpEnableTrail   = true;   // Enable ATR Trailing Stop
input double InpTrailStartR   = 1.50;   // Start trailing at +R multiple
input double InpTrailATRMult  = 1.00;   // Trailing distance in ATR

input group "=== Sessions, Cooldown & Daily Circuit Breakers ==="
input bool   InpSessionFilter    = true; // Trade London (07-11:30) & NY (13-17) UTC only
input bool   InpSkipNYOpenSpike  = true; // Skip 12:55-13:15 UTC NY Open whipsaw
input bool   InpAvoidRollover    = true; // Skip 21:00-00:30 UTC rollover dead-zone
input int    InpCooldownBars     = 3;    // Cooldown bars after entry / win
input int    InpLossCooldownBars = 6;    // Cooldown bars after a losing trade
input int    InpMaxDailyTrades   = 6;    // Max trades per UTC day
input int    InpMaxConsecLosses  = 3;    // Pause entries after N consecutive losses (resets UTC day)
input double InpDailyMaxLossPct  = 3.0;  // Daily max loss circuit breaker (%)

//--- Global Handles & State
CTrade   trade;
datetime lastBarTime      = 0;
int      hATR             = INVALID_HANDLE;
int      hEMA9            = INVALID_HANDLE;
int      hEMA21           = INVALID_HANDLE;
int      hEMA50           = INVALID_HANDLE;
int      hEMA200          = INVALID_HANDLE;
int      hRSI             = INVALID_HANDLE;
int      hADX             = INVALID_HANDLE;
int      hHTF_EMA20       = INVALID_HANDLE;
int      hHTF_EMA50       = INVALID_HANDLE;

int      curUtcDay        = -1;
double   dayStartBalance  = 0.0;
int      dayTradesCount   = 0;
int      consecLosses     = 0;
bool     dayLocked        = false;
int      cooldownLeft     = 0;

// Track initial risk & hold duration per open position ticket
struct PosMeta
{
   ulong  ticket;
   double initRisk;
   double atr;
   int    barsHeld;
   bool   beDone;
};
PosMeta posMetas[];

//+------------------------------------------------------------------+
//| Helper: detect Cent account currency (Exness USC/EUC/GBC/etc.)   |
//+------------------------------------------------------------------+
bool IsCentAccountCurrency(string cur)
{
   string c = cur;
   StringToUpper(c);
   if(c == "USC" || c == "EUC" || c == "GBC" || c == "AUC" ||
      c == "CAC" || c == "CHC" || c == "NZC" || c == "JPC" ||
      c == "ZAC" || c == "CNT" || c == "CEN" || StringFind(c, "CENT") >= 0)
      return true;
   return false;
}

//+------------------------------------------------------------------+
//| Expert initialization                                            |
//+------------------------------------------------------------------+
int OnInit()
{
   trade.SetExpertMagicNumber(InpMagicNumber);
   trade.SetDeviationInPoints(20);
   trade.SetTypeFillingBySymbol(_Symbol);

   if(!TerminalInfoInteger(TERMINAL_TRADE_ALLOWED) || !MQLInfoInteger(MQL_TRADE_ALLOWED))
      Print("WARNING: Algo Trading is currently disabled in MetaTrader 5 toolbar / EA properties.");
   if(!AccountInfoInteger(ACCOUNT_TRADE_ALLOWED) || !AccountInfoInteger(ACCOUNT_TRADE_EXPERT))
      Print("WARNING: Automated trading is not enabled on this MT5 account.");

   string acctCur = AccountInfoString(ACCOUNT_CURRENCY);
   bool isCentAcct = IsCentAccountCurrency(acctCur);
   long symTradeMode = SymbolInfoInteger(_Symbol, SYMBOL_TRADE_MODE);
   if(symTradeMode != SYMBOL_TRADE_MODE_FULL)
      Print("WARNING: Symbol ", _Symbol, " is not full-tradeable (mode=", symTradeMode,
            "). Attach EA to a tradeable chart (", (isCentAcct ? "e.g. XAUUSDc / EURUSDc" : "e.g. XAUUSDm / XAUUSD"), ").");
   else if(isCentAcct && StringLen(_Symbol) > 0 && StringSubstr(_Symbol, StringLen(_Symbol) - 1, 1) != "c")
      Print("NOTE: Cent account (", acctCur, ") detected on chart '", _Symbol,
            "'. On Exness Standard Cent, pairs normally end with 'c' (e.g. XAUUSDc, EURUSDc, GBPUSDc, USDJPYc).");

   ENUM_TIMEFRAMES ltf = Period();
   ENUM_TIMEFRAMES htf = (PeriodSeconds(ltf) <= 900) ? PERIOD_H1 : PERIOD_H4;

   hATR       = iATR(_Symbol, ltf, InpATRPeriod);
   hEMA9      = iMA(_Symbol, ltf, 9,   0, MODE_EMA, PRICE_CLOSE);
   hEMA21     = iMA(_Symbol, ltf, 21,  0, MODE_EMA, PRICE_CLOSE);
   hEMA50     = iMA(_Symbol, ltf, 50,  0, MODE_EMA, PRICE_CLOSE);
   hEMA200    = iMA(_Symbol, ltf, 200, 0, MODE_EMA, PRICE_CLOSE);
   hRSI       = iRSI(_Symbol, ltf, 14, PRICE_CLOSE);
   hADX       = iADX(_Symbol, ltf, 14);
   hHTF_EMA20 = iMA(_Symbol, htf, 20,  0, MODE_EMA, PRICE_CLOSE);
   hHTF_EMA50 = iMA(_Symbol, htf, 50,  0, MODE_EMA, PRICE_CLOSE);

   if(hATR == INVALID_HANDLE || hEMA9 == INVALID_HANDLE || hEMA21 == INVALID_HANDLE ||
      hEMA50 == INVALID_HANDLE || hEMA200 == INVALID_HANDLE || hRSI == INVALID_HANDLE ||
      hADX == INVALID_HANDLE || hHTF_EMA20 == INVALID_HANDLE || hHTF_EMA50 == INVALID_HANDLE)
   {
      Print("ERROR: Failed to initialize one or more indicator handles.");
      return(INIT_FAILED);
   }

   dayStartBalance = AccountInfoDouble(ACCOUNT_BALANCE);
   Print("ReverseEngineer_EA v2.10 initialized on ", _Symbol,
         " | Acct=", (isCentAcct ? "CENT (" : "STANDARD ("), acctCur, ")",
         " | Strat=", EnumToString(InpStrategy),
         " | Risk=", DoubleToString(InpRiskPercent, 2), "% | DailyLock=-", DoubleToString(InpDailyMaxLossPct, 1), "%");
   return(INIT_SUCCEEDED);
}

//+------------------------------------------------------------------+
//| Expert deinitialization                                          |
//+------------------------------------------------------------------+
void OnDeinit(const int reason)
{
   if(hATR       != INVALID_HANDLE) IndicatorRelease(hATR);
   if(hEMA9      != INVALID_HANDLE) IndicatorRelease(hEMA9);
   if(hEMA21     != INVALID_HANDLE) IndicatorRelease(hEMA21);
   if(hEMA50     != INVALID_HANDLE) IndicatorRelease(hEMA50);
   if(hEMA200    != INVALID_HANDLE) IndicatorRelease(hEMA200);
   if(hRSI       != INVALID_HANDLE) IndicatorRelease(hRSI);
   if(hADX       != INVALID_HANDLE) IndicatorRelease(hADX);
   if(hHTF_EMA20 != INVALID_HANDLE) IndicatorRelease(hHTF_EMA20);
   if(hHTF_EMA50 != INVALID_HANDLE) IndicatorRelease(hHTF_EMA50);
}

//+------------------------------------------------------------------+
//| Track closed deals for real Loss Cooldown & Consecutive Losses   |
//+------------------------------------------------------------------+
void OnTradeTransaction(const MqlTradeTransaction &trans,
                        const MqlTradeRequest &request,
                        const MqlTradeResult &result)
{
   if(trans.type != TRADE_TRANSACTION_DEAL_ADD || trans.deal == 0)
      return;
   if(!HistoryDealSelect(trans.deal))
      return;
   if(HistoryDealGetString(trans.deal, DEAL_SYMBOL) != _Symbol)
      return;
   if(HistoryDealGetInteger(trans.deal, DEAL_MAGIC) != (long)InpMagicNumber)
      return;
   if(HistoryDealGetInteger(trans.deal, DEAL_ENTRY) != DEAL_ENTRY_OUT)
      return;

   double netPnl = HistoryDealGetDouble(trans.deal, DEAL_PROFIT)
                 + HistoryDealGetDouble(trans.deal, DEAL_COMMISSION)
                 + HistoryDealGetDouble(trans.deal, DEAL_SWAP);
   double bal = AccountInfoDouble(ACCOUNT_BALANCE);
   double beBand = MathMax(0.05, bal * (InpRiskPercent / 100.0) * 0.12);

   if(netPnl < -beBand)
   {
      consecLosses++;
      cooldownLeft = MathMax(cooldownLeft, InpLossCooldownBars);
      Print("Closed LOSS (", DoubleToString(netPnl, 2), ") | ConsecLosses=", consecLosses,
            "/", InpMaxConsecLosses, " | Cooldown=", cooldownLeft, " bars");
   }
   else if(netPnl > beBand)
   {
      consecLosses = 0;
      cooldownLeft = MathMax(cooldownLeft, InpCooldownBars);
   }
   else
   {
      cooldownLeft = MathMax(cooldownLeft, InpCooldownBars);
   }
}

//+------------------------------------------------------------------+
//| Helper: fetch single closed indicator value                      |
//+------------------------------------------------------------------+
bool GetBufVal(int handle, int bufferNum, int shift, double &val)
{
   double buf[];
   if(CopyBuffer(handle, bufferNum, shift, 1, buf) != 1)
      return false;
   val = buf[0];
   return MathIsValidNumber(val);
}

//+------------------------------------------------------------------+
//| Helper: dynamic volume precision from SYMBOL_VOLUME_STEP         |
//+------------------------------------------------------------------+
int GetLotDigits(double lotStep)
{
   int digits = 0;
   double v = lotStep;
   while(v < 1.0 && digits < 8)
   {
      v *= 10.0;
      digits++;
   }
   return digits;
}

//+------------------------------------------------------------------+
//| Position Meta Storage                                            |
//+------------------------------------------------------------------+
int FindPosMeta(ulong ticket)
{
   for(int i = 0; i < ArraySize(posMetas); i++)
      if(posMetas[i].ticket == ticket)
         return i;
   return -1;
}

void RegisterPosMeta(ulong ticket, double initRisk, double atrVal, bool beDone = false)
{
   int sz = ArraySize(posMetas);
   ArrayResize(posMetas, sz + 1);
   posMetas[sz].ticket   = ticket;
   posMetas[sz].initRisk = initRisk;
   posMetas[sz].atr      = atrVal;
   posMetas[sz].barsHeld = 0;
   posMetas[sz].beDone   = beDone;
}

void IncrementHeldBars()
{
   for(int i = 0; i < ArraySize(posMetas); i++)
      posMetas[i].barsHeld++;
}

//+------------------------------------------------------------------+
//| Count open positions by this EA on current symbol                |
//+------------------------------------------------------------------+
int CountOpenPositions(int &buyCnt, int &sellCnt)
{
   buyCnt = 0; sellCnt = 0;
   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket > 0 && PositionGetString(POSITION_SYMBOL) == _Symbol &&
         PositionGetInteger(POSITION_MAGIC) == (long)InpMagicNumber)
      {
         if(PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY) buyCnt++;
         else sellCnt++;
      }
   }
   return buyCnt + sellCnt;
}

//+------------------------------------------------------------------+
//| Dynamic Risk-% Lot Calculation (TICK_VALUE_LOSS + Over-Risk Cap) |
//+------------------------------------------------------------------+
double CalculateLotSize(double slDistancePrice, ENUM_ORDER_TYPE orderType, double entryPrice)
{
   if(slDistancePrice <= 0.0) return 0.0;
   double balance   = AccountInfoDouble(ACCOUNT_BALANCE);
   double riskMoney = balance * (InpRiskPercent / 100.0);
   double tickVal   = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE_LOSS);
   if(tickVal <= 0.0) tickVal = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_VALUE);
   double tickSize  = SymbolInfoDouble(_Symbol, SYMBOL_TRADE_TICK_SIZE);
   double minLot    = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MIN);
   double maxLot    = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_MAX);
   double lotStep   = SymbolInfoDouble(_Symbol, SYMBOL_VOLUME_STEP);

   if(balance <= 0.0 || tickVal <= 0.0 || tickSize <= 0.0 || lotStep <= 0.0)
      return 0.0;

   double lossPerLot = (slDistancePrice / tickSize) * tickVal;
   if(lossPerLot <= 0.0)
      return 0.0;

   double rawLots = riskMoney / lossPerLot;
   double lots    = MathFloor(rawLots / lotStep) * lotStep;
   lots = MathMax(minLot, MathMin(maxLot, lots));
   lots = NormalizeDouble(lots, GetLotDigits(lotStep));

   // Safety guard: block if broker min-lot forces risk above safety ceiling
   double actualRiskPct = ((lots * lossPerLot) / balance) * 100.0;
   double maxSafePct    = MathMax(InpDailyMaxLossPct, InpRiskPercent * 2.5);
   if(actualRiskPct > maxSafePct)
   {
      Print("LIVE SAFETY BLOCK: Min-lot ", DoubleToString(lots, GetLotDigits(lotStep)),
            " forces ", DoubleToString(actualRiskPct, 2), "% risk > safety cap ", DoubleToString(maxSafePct, 2), "%.");
      return 0.0;
   }

   // Pre-trade free margin verification
   double reqMargin = 0.0;
   double freeMargin = AccountInfoDouble(ACCOUNT_MARGIN_FREE);
   if(OrderCalcMargin(orderType, _Symbol, lots, entryPrice, reqMargin))
   {
      if(reqMargin > 0.0 && freeMargin > 0.0 && reqMargin > freeMargin * 0.95)
      {
         Print("LIVE SAFETY BLOCK: Insufficient free margin (need ", DoubleToString(reqMargin, 2),
               ", free ", DoubleToString(freeMargin, 2), ").");
         return 0.0;
      }
   }
   return lots;
}

//+------------------------------------------------------------------+
//| Manage Break-Even, ATR Trailing Stop & Time-Stop on every tick   |
//+------------------------------------------------------------------+
void ManageOpenPositions()
{
   double bid = SymbolInfoDouble(_Symbol, SYMBOL_BID);
   double ask = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
   double spreadPrice = MathMax(0.0, ask - bid);
   double stopLvl   = SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL) * _Point;
   double freezeLvl = SymbolInfoInteger(_Symbol, SYMBOL_TRADE_FREEZE_LEVEL) * _Point;
   double minDist   = MathMax(MathMax(stopLvl, freezeLvl), spreadPrice);

   double liveATR = 0.0;
   GetBufVal(hATR, 0, 1, liveATR);

   for(int i = PositionsTotal() - 1; i >= 0; i--)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) != _Symbol ||
         PositionGetInteger(POSITION_MAGIC) != (long)InpMagicNumber)
         continue;

      bool   isBuy = (PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY);
      double openP = PositionGetDouble(POSITION_PRICE_OPEN);
      double curSL = PositionGetDouble(POSITION_SL);
      double curTP = PositionGetDouble(POSITION_TP);
      if(curSL == 0.0) continue;

      int idx = FindPosMeta(ticket);
      if(idx < 0)
      {
         // Restart-safe recovery: handle positions already moved to Break-Even!
         bool alreadyBE = isBuy ? (curSL >= openP) : (curSL <= openP);
         double recRisk = 0.0;
         if(alreadyBE)
            recRisk = (curTP > 0.0) ? (MathAbs(curTP - openP) / MathMax(InpRRRatio, 1.0)) : 0.0;
         else
            recRisk = MathAbs(openP - curSL);
         double recATR = (liveATR > 0.0) ? liveATR : (recRisk * 0.7);
         RegisterPosMeta(ticket, recRisk, recATR, alreadyBE);
         idx = ArraySize(posMetas) - 1;
      }

      double initRisk = posMetas[idx].initRisk;
      double atrVal   = (posMetas[idx].atr > 0.0) ? posMetas[idx].atr : liveATR;
      if(initRisk <= 0.0) continue;

      double curPrice = isBuy ? bid : ask;
      double favMove  = isBuy ? (curPrice - openP) : (openP - curPrice);
      double favR     = favMove / initRisk;

      // Respect broker freeze level before modifying or closing
      if(freezeLvl > 0.0)
      {
         bool nearSL = MathAbs(curPrice - curSL) <= freezeLvl;
         bool nearTP = (curTP > 0.0) && (MathAbs(curTP - curPrice) <= freezeLvl);
         if(nearSL || nearTP)
            continue;
      }

      // Time-Stop exit
      if(InpMaxHoldBars > 0 && posMetas[idx].barsHeld >= InpMaxHoldBars)
      {
         if(trade.PositionClose(ticket))
            Print("Closed #", ticket, " via Time-Stop (", posMetas[idx].barsHeld, " bars held).");
         continue;
      }

      // Spread-aware Break-Even
      if(InpEnableBE && !posMetas[idx].beDone && favR >= InpBETriggerR)
      {
         double lockDist = MathMax(InpBELockR * initRisk, 1.5 * spreadPrice);
         double newSL = NormalizeDouble(isBuy ? (openP + lockDist) : (openP - lockDist), _Digits);
         bool okDist = isBuy ? ((curPrice - newSL) >= minDist) : ((newSL - curPrice) >= minDist);
         bool better = isBuy ? (newSL > curSL) : (newSL < curSL);
         if(okDist && better)
         {
            if(trade.PositionModify(ticket, newSL, curTP))
            {
               posMetas[idx].beDone = true;
               Print("Moved SL to Spread-Aware BE on #", ticket, " -> ", DoubleToString(newSL, _Digits));
            }
         }
      }

      // ATR Trailing Stop
      if(InpEnableTrail && favR >= InpTrailStartR && atrVal > 0.0)
      {
         double trDist = MathMax(InpTrailATRMult * atrVal, minDist * 1.2);
         double candSL = NormalizeDouble(isBuy ? (curPrice - trDist) : (curPrice + trDist), _Digits);
         double stepMin = MathMax(0.15 * atrVal, 5 * _Point);
         if(isBuy && candSL > curSL + stepMin && candSL < curPrice - minDist)
            trade.PositionModify(ticket, candSL, curTP);
         else if(!isBuy && candSL < curSL - stepMin && candSL > curPrice + minDist)
            trade.PositionModify(ticket, candSL, curTP);
      }
   }
}

//+------------------------------------------------------------------+
//| Main Tick Function                                               |
//+------------------------------------------------------------------+
void OnTick()
{
   // 1) Manage BE / Trailing Stop / Time-Stop & Daily Loss Lock on every tick
   ManageOpenPositions();

   // Daily UTC reset using built-in TimeGMT() (zero manual offset bugs)
   datetime gmtNow = TimeGMT();
   MqlDateTime gmtDt;
   TimeToStruct(gmtNow, gmtDt);
   int dayKey = gmtDt.year * 1000 + gmtDt.day_of_year;
   if(curUtcDay != dayKey)
   {
      curUtcDay       = dayKey;
      dayStartBalance = AccountInfoDouble(ACCOUNT_BALANCE);
      dayTradesCount  = 0;
      consecLosses    = 0;
      dayLocked       = false;
   }

   double eq = AccountInfoDouble(ACCOUNT_EQUITY);
   if(!dayLocked && dayStartBalance > 0.0)
   {
      double dayPct = ((eq - dayStartBalance) / dayStartBalance) * 100.0;
      if(dayPct <= -InpDailyMaxLossPct)
      {
         dayLocked = true;
         Print("CIRCUIT BREAKER: Daily Max Loss reached (", DoubleToString(dayPct, 2), "%). Locked until next UTC day.");
      }
   }

   // 2) Evaluate entries strictly once per new bar (closed candle = shift 1)
   datetime currentBarTime = iTime(_Symbol, Period(), 0);
   if(currentBarTime == lastBarTime || currentBarTime == 0)
      return;
   lastBarTime = currentBarTime;

   IncrementHeldBars();
   if(cooldownLeft > 0) cooldownLeft--;
   if(dayLocked || cooldownLeft > 0 || dayTradesCount >= InpMaxDailyTrades || consecLosses >= InpMaxConsecLosses)
      return;

   if(!TerminalInfoInteger(TERMINAL_TRADE_ALLOWED) || !MQLInfoInteger(MQL_TRADE_ALLOWED))
      return;
   if(SymbolInfoInteger(_Symbol, SYMBOL_TRADE_MODE) != SYMBOL_TRADE_MODE_FULL)
      return;

   int buyCnt = 0, sellCnt = 0;
   if(CountOpenPositions(buyCnt, sellCnt) >= InpMaxOpenTrades)
      return;

   double spreadPts = (double)SymbolInfoInteger(_Symbol, SYMBOL_SPREAD);
   if(InpMaxSpreadPts > 0.0 && spreadPts > InpMaxSpreadPts)
      return;

   // True UTC session checks
   int hr = gmtDt.hour;
   int mn = gmtDt.min;
   bool isRollover = (hr >= 21) || (hr == 0 && mn < 30);
   bool isNYSpike  = (hr == 13 && mn < 15) || (hr == 12 && mn >= 55);
   bool isPrime    = (hr >= 7 && hr < 11) || (hr == 11 && mn < 30) || (hr >= 13 && hr < 17);

   if(InpAvoidRollover && isRollover) return;
   if(InpSkipNYOpenSpike && isNYSpike) return;
   if(InpSessionFilter && InpStrategy != STRAT_SWING && !isPrime) return;

   if(Bars(_Symbol, Period()) < 220)
      return;

   // Fetch closed indicator values (shift 1)
   double atr, e9, e21, e21_prev, e50, e200, rsi, adx, pdi, mdi, htfE20, htfE20_prev, htfE50;
   if(!GetBufVal(hATR, 0, 1, atr) || atr <= 0.0) return;
   if(!GetBufVal(hEMA9, 0, 1, e9) || !GetBufVal(hEMA21, 0, 1, e21) || !GetBufVal(hEMA21, 0, 4, e21_prev)) return;
   if(!GetBufVal(hEMA50, 0, 1, e50) || !GetBufVal(hEMA200, 0, 1, e200) || !GetBufVal(hRSI, 0, 1, rsi)) return;
   if(!GetBufVal(hADX, 0, 1, adx) || !GetBufVal(hADX, 1, 1, pdi) || !GetBufVal(hADX, 2, 1, mdi)) return;
   if(!GetBufVal(hHTF_EMA20, 0, 1, htfE20) || !GetBufVal(hHTF_EMA20, 0, 3, htfE20_prev) || !GetBufVal(hHTF_EMA50, 0, 1, htfE50)) return;

   double o1 = iOpen(_Symbol, Period(), 1), h1 = iHigh(_Symbol, Period(), 1);
   double l1 = iLow(_Symbol, Period(), 1),  c1 = iClose(_Symbol, Period(), 1);
   double o2 = iOpen(_Symbol, Period(), 2), h2 = iHigh(_Symbol, Period(), 2);
   double l2 = iLow(_Symbol, Period(), 2),  c2 = iClose(_Symbol, Period(), 2);
   double rng1 = MathMax(h1 - l1, _Point);
   if(rng1 > 3.2 * atr) return; // Reject news spike candle

   double bodyRatio      = MathAbs(c1 - o1) / rng1;
   double closePos       = (c1 - l1) / rng1;
   double lowerWickRatio = (MathMin(o1, c1) - l1) / rng1;
   double upperWickRatio = (h1 - MathMax(o1, c1)) / rng1;
   double distEMA        = (c1 - e21) / atr;

   // Relative tick volume (last closed bar vs 20-bar mean)
   double volSum = 0.0;
   for(int k = 2; k <= 21; k++)
      volSum += (double)iVolume(_Symbol, Period(), k);
   double avgVol = volSum / 20.0;
   double relVol = (avgVol > 0.0) ? ((double)iVolume(_Symbol, Period(), 1) / avgVol) : 1.0;

   // HTF bias (matches Python compute_htf_bias)
   ENUM_TIMEFRAMES htfTf = (PeriodSeconds(Period()) <= 900) ? PERIOD_H1 : PERIOD_H4;
   double htfC1 = iClose(_Symbol, htfTf, 1);
   int htfBias = 0;
   if(htfE20 > htfE50 && htfC1 >= htfE50 && htfE20 > htfE20_prev) htfBias = 1;
   else if(htfE20 < htfE50 && htfC1 <= htfE50 && htfE20 < htfE20_prev) htfBias = -1;

   if(adx < 20.0) return;

   bool sigLong = false, sigShort = false;

   if(InpStrategy == STRAT_SCALPING)
   {
      double recentLow3  = MathMin(l1, MathMin(l2, iLow(_Symbol, Period(), 3)));
      double recentHigh3 = MathMax(h1, MathMax(h2, iHigh(_Symbol, Period(), 3)));

      bool lTrend = (htfBias == 1) && (e9 > e21) && (e21 > e50) && (e21 > e21_prev) && (c1 > e50) && (pdi > mdi);
      bool sTrend = (htfBias == -1) && (e9 < e21) && (e21 < e50) && (e21 < e21_prev) && (c1 < e50) && (mdi > pdi);

      bool lPullback = (recentLow3 <= e21 + 0.35 * atr) && (distEMA <= 1.15);
      bool sPullback = (recentHigh3 >= e21 - 0.35 * atr) && (distEMA >= -1.15);

      bool lTrig = (c1 > o1) && (c1 > e9) && (bodyRatio >= 0.40) && (closePos >= 0.62) && ((c1 > h2) || (lowerWickRatio >= 0.22));
      bool sTrig = (c1 < o1) && (c1 < e9) && (bodyRatio >= 0.40) && (closePos <= 0.38) && ((c1 < l2) || (upperWickRatio >= 0.22));

      sigLong  = lTrend && lPullback && (rsi >= 44.0 && rsi <= 66.0) && lTrig;
      sigShort = sTrend && sPullback && (rsi >= 34.0 && rsi <= 56.0) && sTrig;
   }
   else if(InpStrategy == STRAT_SWING)
   {
      int lo4Idx = iLowest(_Symbol, Period(), MODE_LOW, 4, 1);
      int hi4Idx = iHighest(_Symbol, Period(), MODE_HIGH, 4, 1);
      double recentLow4  = iLow(_Symbol, Period(), lo4Idx);
      double recentHigh4 = iHigh(_Symbol, Period(), hi4Idx);

      bool lStruct = (htfBias == 1) && (e21 > e50) && (c1 > e50) && (e21 > e21_prev) && (c1 >= e200 * 0.998);
      bool sStruct = (htfBias == -1) && (e21 < e50) && (c1 < e50) && (e21 < e21_prev) && (c1 <= e200 * 1.002);

      bool lPullback = (recentLow4 <= e21 + 0.30 * atr) && (distEMA <= 1.35);
      bool sPullback = (recentHigh4 >= e21 - 0.30 * atr) && (distEMA >= -1.35);

      bool lTrig = (c1 > o1) && (bodyRatio >= 0.42) && (c1 > MathMax(o2, c2)) && (relVol >= 0.80);
      bool sTrig = (c1 < o1) && (bodyRatio >= 0.42) && (c1 < MathMin(o2, c2)) && (relVol >= 0.80);

      sigLong  = lStruct && lPullback && (rsi >= 44.0 && rsi <= 66.0) && lTrig;
      sigShort = sStruct && sPullback && (rsi >= 34.0 && rsi <= 56.0) && sTrig;
   }
   else // STRAT_BREAKOUT (First-Bar MSS Breakout + Trend Sweep)
   {
      int sh10Idx = iHighest(_Symbol, Period(), MODE_HIGH, 10, 2);
      int sl10Idx = iLowest(_Symbol, Period(), MODE_LOW, 10, 2);
      double prevSH10 = iHigh(_Symbol, Period(), sh10Idx);
      double prevSL10 = iLow(_Symbol, Period(), sl10Idx);

      bool bullMSS = (c1 > prevSH10) && (c2 <= prevSH10) && (c1 > o1)
                  && (bodyRatio >= 0.42) && (closePos >= 0.62) && (relVol >= 0.90)
                  && (e21 > e50) && (e21 > e21_prev) && (pdi > mdi)
                  && (rsi >= 48.0 && rsi <= 76.0) && (distEMA <= 2.40);
      bool bearMSS = (c1 < prevSL10) && (c2 >= prevSL10) && (c1 < o1)
                  && (bodyRatio >= 0.42) && (closePos <= 0.38) && (relVol >= 0.90)
                  && (e21 < e50) && (e21 < e21_prev) && (mdi > pdi)
                  && (rsi >= 24.0 && rsi <= 52.0) && (distEMA >= -2.40);

      int sl8Idx = iLowest(_Symbol, Period(), MODE_LOW, 9, 2);
      int sh8Idx = iHighest(_Symbol, Period(), MODE_HIGH, 9, 2);
      double prevSL8 = iLow(_Symbol, Period(), sl8Idx);
      double prevSH8 = iHigh(_Symbol, Period(), sh8Idx);

      bool bullSweep = (l1 < prevSL8) && (c1 > prevSL8) && (c1 > e21) && (c1 > o1)
                    && (lowerWickRatio >= 0.26) && (closePos >= 0.60)
                    && (e21 > e50) && (e21 > e21_prev) && (rsi >= 45.0 && rsi <= 68.0);
      bool bearSweep = (h1 > prevSH8) && (c1 < prevSH8) && (c1 < e21) && (c1 < o1)
                    && (upperWickRatio >= 0.26) && (closePos <= 0.40)
                    && (e21 < e50) && (e21 < e21_prev) && (rsi >= 32.0 && rsi <= 55.0);

      sigLong  = (htfBias == 1) && (bullMSS || bullSweep);
      sigShort = (htfBias == -1) && (bearMSS || bearSweep);
   }

   double minStop = MathMax(SymbolInfoInteger(_Symbol, SYMBOL_TRADE_STOPS_LEVEL),
                            SymbolInfoInteger(_Symbol, SYMBOL_TRADE_FREEZE_LEVEL)) * _Point;

   if(sigLong && !(InpBlockHedging && sellCnt > 0))
   {
      int loIdx = iLowest(_Symbol, Period(), MODE_LOW, InpSwingLookback, 1);
      double rawSL = iLow(_Symbol, Period(), loIdx) - InpATRBuffer * atr;
      double ask   = SymbolInfoDouble(_Symbol, SYMBOL_ASK);
      double risk  = ask - rawSL;
      double slAtr = risk / atr;
      if(risk > 0.0 && slAtr <= InpMaxSL_ATR)
      {
         if(slAtr < InpMinSL_ATR) { rawSL = ask - InpMinSL_ATR * atr; risk = ask - rawSL; }
         double sl   = NormalizeDouble(rawSL, _Digits);
         double tp   = NormalizeDouble(ask + InpRRRatio * risk, _Digits);
         if((ask - sl) >= minStop && (tp - ask) >= minStop)
         {
            double lots = CalculateLotSize(risk, ORDER_TYPE_BUY, ask);
            if(lots > 0.0 && trade.Buy(lots, _Symbol, ask, sl, tp, "RE3_LONG"))
            {
               double fillP = (trade.ResultPrice() > 0.0) ? trade.ResultPrice() : ask;
               double actRisk = MathAbs(fillP - sl);
               RegisterPosMeta(trade.ResultOrder(), (actRisk > 0.0 ? actRisk : risk), atr, false);
               dayTradesCount++;
               cooldownLeft = InpCooldownBars;
            }
         }
      }
   }
   else if(sigShort && !(InpBlockHedging && buyCnt > 0))
   {
      int hiIdx = iHighest(_Symbol, Period(), MODE_HIGH, InpSwingLookback, 1);
      double rawSL = iHigh(_Symbol, Period(), hiIdx) + InpATRBuffer * atr;
      double bid   = SymbolInfoDouble(_Symbol, SYMBOL_BID);
      double risk  = rawSL - bid;
      double slAtr = risk / atr;
      if(risk > 0.0 && slAtr <= InpMaxSL_ATR)
      {
         if(slAtr < InpMinSL_ATR) { rawSL = bid + InpMinSL_ATR * atr; risk = rawSL - bid; }
         double sl   = NormalizeDouble(rawSL, _Digits);
         double tp   = NormalizeDouble(bid - InpRRRatio * risk, _Digits);
         if((sl - bid) >= minStop && (bid - tp) >= minStop)
         {
            double lots = CalculateLotSize(risk, ORDER_TYPE_SELL, bid);
            if(lots > 0.0 && trade.Sell(lots, _Symbol, bid, sl, tp, "RE3_SHORT"))
            {
               double fillP = (trade.ResultPrice() > 0.0) ? trade.ResultPrice() : bid;
               double actRisk = MathAbs(sl - fillP);
               RegisterPosMeta(trade.ResultOrder(), (actRisk > 0.0 ? actRisk : risk), atr, false);
               dayTradesCount++;
               cooldownLeft = InpCooldownBars;
            }
         }
      }
   }
}
//+------------------------------------------------------------------+
