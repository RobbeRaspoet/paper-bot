#!/usr/bin/env python3
"""
tradebot_v2.py - trend-following trade bot met backtest, variant-vergelijking en paper trading.

=== INSTALLATIE (VS Code) ===
1. Installeer Python 3.10+ en de VS Code-extensie "Python".
2. Open een nieuwe map in VS Code, plak deze code in een bestand `tradebot_v2.py`.
3. Open de terminal in VS Code (Ctrl+`) en typ:
       pip install pandas numpy ccxt

=== GEBRUIK ===
   python tradebot_v2.py compare               # vergelijkt 5 varianten, in-sample vs out-of-sample  <-- START HIER
   python tradebot_v2.py compare --synthetic   # zonder internet, met nepdata (enkel om de code te testen)
   python tradebot_v2.py backtest              # 1 variant, volledige rapportage
   python tradebot_v2.py paper                 # paper trading (nepgeld, echte prijzen)
   python tradebot_v2.py paper --once          # één ronde (voor GitHub Actions / geplande taken)

Opties:  --symbol BTC/USDT  --timeframe 4h  --exchange binance  --candles 5000
         --trend 200 (trendfilter-SMA, 0 = uit)   --tp 0 (take-profit in R, 0 = uit)

Bestanden die de bot aanmaakt: data_*.csv (cache), backtest_trades.csv, trades_log.csv, paper_state.json

BELANGRIJK: dit is een leer- en testtool, geen winstgarantie en geen financieel advies.
Er zit bewust GEEN live order-uitvoering in. Eerst bewijzen op papier.
"""
import argparse
import csv
import json
import os
import time
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd


# ====================================================================== config
@dataclass
class Config:
    exchange: str = "binance"
    symbol: str = "BTC/USDT"
    timeframe: str = "4h"
    candles: int = 5000
    fast: int = 20               # snelle SMA
    slow: int = 50               # trage SMA
    trend_period: int = 200      # enkel kopen boven deze SMA (0 = filter uit)
    atr_period: int = 14
    atr_mult: float = 2.0        # stop = entry - atr_mult * ATR
    tp_r: float = 0.0            # take-profit als veelvoud van het risico (0 = uit)
    start_equity: float = 1000.0
    risk_per_trade: float = 0.01  # 1% van je kapitaal riskeren per trade
    fee: float = 0.001           # 0.1% per kant
    slippage: float = 0.0005     # 0.05% per kant
    max_daily_loss: float = 0.03  # na -3% op een dag: geen nieuwe trades


# Varianten voor het 'compare'-commando. Elke variant overschrijft stukken van de basisconfig.
VARIANTS = [
    ("1. Basis 20/50, 1u, geen filter", dict(timeframe="1h", candles=5000, trend_period=0)),
    ("2. 1u + trendfilter 200", dict(timeframe="1h", candles=5000, trend_period=200)),
    ("3. 4u + trendfilter 200", dict(timeframe="4h", candles=5000, trend_period=200)),
    ("4. 1d + trendfilter 200", dict(timeframe="1d", candles=3000, trend_period=200)),
    ("5. 'Hoge winrate' 4u (TP 0.3R, stop 4 ATR)", dict(timeframe="4h", candles=5000, trend_period=200, tp_r=0.3, atr_mult=4.0)),
]


# ======================================================================== data
_TF = {"m": 60, "h": 3600, "d": 86400, "w": 604800}
_PD = {"m": "min", "h": "h", "d": "D", "w": "W"}


def tf_seconds(tf):
    return int(tf[:-1]) * _TF[tf[-1]]


def tf_pandas(tf):
    return f"{int(tf[:-1])}{_PD[tf[-1]]}"


def fetch_history(cfg):
    """Haalt tot cfg.candles candles op (meerdere requests) en cachet ze 1 uur in een CSV."""
    cache = f"data_{cfg.exchange}_{cfg.symbol.replace('/', '-')}_{cfg.timeframe}_{cfg.candles}.csv"
    if os.path.exists(cache) and time.time() - os.path.getmtime(cache) < 3600:
        return pd.read_csv(cache, parse_dates=["ts"])

    import ccxt  # pas hier geladen zodat --synthetic zonder ccxt werkt
    ex = getattr(ccxt, cfg.exchange)({"enableRateLimit": True})
    step = tf_seconds(cfg.timeframe) * 1000
    since = ex.milliseconds() - cfg.candles * step
    rows = []
    while len(rows) < cfg.candles:
        batch = ex.fetch_ohlcv(cfg.symbol, cfg.timeframe, since=since, limit=1000)
        if not batch:
            break
        rows += batch
        nxt = batch[-1][0] + step
        if nxt <= since or nxt > ex.milliseconds():
            break
        since = nxt
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates("ts").sort_values("ts").tail(cfg.candles).reset_index(drop=True)
    df["ts"] = pd.to_datetime(df["ts"], unit="ms")
    df.to_csv(cache, index=False)
    return df


def fetch_recent(cfg, limit):
    import ccxt
    ex = getattr(ccxt, cfg.exchange)({"enableRateLimit": True})
    raw = ex.fetch_ohlcv(cfg.symbol, cfg.timeframe, limit=limit)
    df = pd.DataFrame(raw, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms")
    return df


def synthetic(cfg, seed=7):
    """Willekeurige nepdata: enkel om te controleren dat de code draait. Zegt NIETS over echte markten."""
    rng = np.random.default_rng(seed)
    n = cfg.candles
    close = 30000 * np.exp(np.cumsum(rng.normal(0.0002, 0.01, n)))
    open_ = np.r_[close[0], close[:-1]]
    spread = np.abs(rng.normal(0, 0.004, n))
    return pd.DataFrame({
        "ts": pd.date_range("2020-01-01", periods=n, freq=tf_pandas(cfg.timeframe)),
        "open": open_,
        "high": np.maximum(open_, close) * (1 + spread),
        "low": np.minimum(open_, close) * (1 - spread),
        "close": close,
        "volume": 1.0,
    })


def load_data(cfg, use_synthetic):
    return synthetic(cfg) if use_synthetic else fetch_history(cfg)


# ================================================================== strategie
def add_indicators(df, cfg):
    """Alle indicatoren op de volledige dataset berekenen (zo is er geen 'koude start' bij het splitsen)."""
    df = df.copy()
    df["fast"] = df.close.rolling(cfg.fast).mean()
    df["slow"] = df.close.rolling(cfg.slow).mean()
    pc = df.close.shift()
    tr = pd.concat([df.high - df.low, (df.high - pc).abs(), (df.low - pc).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(cfg.atr_period).mean()
    bull = df.fast > df.slow
    was_bull = bull.shift(fill_value=False)
    df["cross_up"] = bull & ~was_bull
    df["cross_dn"] = ~bull & was_bull & df.slow.notna()
    if cfg.trend_period > 0:
        df["trend_ok"] = df.close > df.close.rolling(cfg.trend_period).mean()
    else:
        df["trend_ok"] = True
    return df


# ============================================================ positie / risico
def open_pos(cash, px, atr, cfg):
    """Positiegrootte via risico: qty = (kapitaal * risico%) / (entry - stop). Geen leverage."""
    entry = float(px) * (1 + cfg.slippage)
    stop = entry - cfg.atr_mult * float(atr)
    risk_per_unit = entry - stop
    if risk_per_unit <= 0 or cash <= 0:
        return None
    qty = cash * cfg.risk_per_trade / risk_per_unit
    qty = min(qty, cash / (entry * (1 + cfg.fee)))  # nooit meer dan je cash
    if qty <= 0:
        return None
    return {
        "qty": qty, "entry": entry, "stop": stop,
        "tp": entry + cfg.tp_r * risk_per_unit if cfg.tp_r > 0 else None,
        "risk_amt": qty * risk_per_unit,
        "cost": qty * entry * (1 + cfg.fee),
    }


def _record_close(pos, px, ts, reason, cash, trades, cfg):
    sell_px = float(px) * (1 - cfg.slippage)
    proceeds = pos["qty"] * sell_px * (1 - cfg.fee)
    pnl = proceeds - pos["cost"]
    trades.append({
        "entry_ts": pos.get("ts"), "exit_ts": ts, "entry": round(pos["entry"], 2),
        "exit": round(sell_px, 2), "qty": pos["qty"], "pnl": round(pnl, 2),
        "r": round(pnl / pos["risk_amt"], 3) if pos["risk_amt"] else 0.0, "reason": reason,
    })
    return cash + proceeds


# ================================================================== backtest
def backtest(df, cfg):
    """df moet al indicatoren bevatten (add_indicators). Geeft (trades, equity-curve)."""
    cash, pos, trades, curve = cfg.start_equity, None, [], []
    equity, day, day_start = cash, None, cash
    for i in range(1, len(df)):
        row, prev = df.iloc[i], df.iloc[i - 1]
        if row.ts.date() != day:
            day, day_start = row.ts.date(), equity
        halted = equity / day_start - 1 <= -cfg.max_daily_loss

        # 1) uitstappen bij trendomkeer, op de open van deze candle
        if pos and prev.cross_dn:
            cash = _record_close(pos, row.open, row.ts, "signal", cash, trades, cfg)
            pos = None
        # 2) instappen op de open (signaal komt van de vorige, afgesloten candle: geen lookahead)
        if not pos and prev.cross_up and prev.trend_ok and not halted and pd.notna(prev.atr):
            pos = open_pos(cash, row.open, prev.atr, cfg)
            if pos:
                cash -= pos["cost"]
                pos["ts"] = row.ts
        # 3) stop of take-profit tijdens de candle. Raken beide: we nemen de stop (conservatief).
        if pos:
            if row.low <= pos["stop"]:
                cash = _record_close(pos, min(row.open, pos["stop"]), row.ts, "stop", cash, trades, cfg)
                pos = None
            elif pos["tp"] and row.high >= pos["tp"]:
                cash = _record_close(pos, max(row.open, pos["tp"]), row.ts, "tp", cash, trades, cfg)
                pos = None

        equity = cash + (pos["qty"] * row.close if pos else 0.0)
        curve.append(equity)
    return trades, curve


def stats(trades, curve, df, cfg):
    n = len(trades)
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    gross_win = sum(t["pnl"] for t in wins)
    gross_loss = -sum(t["pnl"] for t in losses)
    eq = pd.Series(curve if curve else [cfg.start_equity])
    return {
        "n": n,
        "win": len(wins) / n if n else 0.0,
        "avg_win_r": float(np.mean([t["r"] for t in wins])) if wins else 0.0,
        "avg_loss_r": float(np.mean([t["r"] for t in losses])) if losses else 0.0,
        "exp_r": float(np.mean([t["r"] for t in trades])) if n else 0.0,
        "pf": gross_win / gross_loss if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0),
        "ret": float(eq.iloc[-1] / cfg.start_equity - 1),
        "dd": float((eq / eq.cummax() - 1).min()),
        "bh": float(df.close.iloc[-1] / df.close.iloc[0] - 1) if len(df) > 1 else 0.0,
    }


def split(df, frac=0.7):
    k = int(len(df) * frac)
    return df.iloc[:k].reset_index(drop=True), df.iloc[k:].reset_index(drop=True)


def print_report(title, s, cfg):
    print(f"\n--- {title} ---")
    print(f"Rendement        : {s['ret']:+.1%}   (buy & hold: {s['bh']:+.1%})")
    print(f"Max drawdown     : {s['dd']:.1%}")
    print(f"Aantal trades    : {s['n']}")
    if s["n"]:
        print(f"Winrate          : {s['win']:.0%}")
        print(f"Gem. winst/verlies: {s['avg_win_r']:+.2f}R / {s['avg_loss_r']:+.2f}R")
        print(f"Expectancy       : {s['exp_r']:+.3f}R per trade  (>0 nodig om winstgevend te zijn)")
        print(f"Profit factor    : {s['pf']:.2f}  (>1 = winst, >1.3 = interessant)")


# =================================================================== compare
def compare(base, use_synthetic):
    print("\nVarianten vergelijken. In-sample = eerste 70% van de data, out-of-sample (OOS) = laatste 30%.")
    print("Enkel OOS telt: zo zie je of de strategie ook werkt op data die niet gebruikt is om te kiezen.\n")
    head = f"{'Variant':<44}{'Trades':>7}{'Win%':>6}{'ExpR':>7}{'PF':>6}{'OOS ret':>9}{'OOS DD':>8}{'IS ret':>8}{'B&H OOS':>9}"
    print(head)
    print("-" * len(head))
    for name, ov in VARIANTS:
        cfg = replace(base, **ov)
        try:
            df = add_indicators(load_data(cfg, use_synthetic), cfg)
        except Exception as e:
            print(f"{name:<44} fout bij data ophalen: {e}")
            continue
        is_df, oos_df = split(df)
        t1, c1 = backtest(is_df, cfg)
        t2, c2 = backtest(oos_df, cfg)
        s1, s2 = stats(t1, c1, is_df, cfg), stats(t2, c2, oos_df, cfg)
        flag = "  <- weinig trades" if s2["n"] < 10 else ""
        print(f"{name:<44}{s2['n']:>7}{s2['win']:>6.0%}{s2['exp_r']:>7.2f}{s2['pf']:>6.2f}"
              f"{s2['ret']:>9.1%}{s2['dd']:>8.1%}{s1['ret']:>8.1%}{s2['bh']:>9.1%}{flag}")
    print("\nLezen:  ExpR = gemiddelde winst per trade in R (1R = wat je riskeert). PF = profit factor.")
    print("Een variant is pas interessant als ExpR > 0 EN PF > 1.3 out-of-sample, met minstens ~30 trades.")
    print("Let op: hoe meer varianten je test, hoe groter de kans dat er toevallig één 'wint' (overfitting).\n")


# ============================================================= paper trading
FIELDS = ["entry_ts", "exit_ts", "entry", "exit", "qty", "pnl", "r", "reason"]


def new_state(cfg):
    return {"cash": cfg.start_equity, "pos": None, "last_candle": None,
            "day": None, "day_start_eq": cfg.start_equity}


def paper_step(state, df, cfg):
    """Verwerkt de laatste afgesloten candle. df = add_indicators(...); de laatste rij is de lopende candle."""
    events = []
    last_closed, now = df.iloc[-2], df.iloc[-1]
    price = float(now.close)
    pos = state["pos"]
    equity = state["cash"] + (pos["qty"] * price if pos else 0.0)
    today = str(now.ts.date())
    if state["day"] != today:
        state["day"], state["day_start_eq"] = today, equity
    halted = equity / state["day_start_eq"] - 1 <= -cfg.max_daily_loss
    new_candle = str(last_closed.ts) != state["last_candle"]

    if pos and price <= pos["stop"]:
        state["cash"] = _record_close(pos, price, str(now.ts), "stop", state["cash"], events, cfg)
        state["pos"] = None
    elif pos and pos["tp"] and price >= pos["tp"]:
        state["cash"] = _record_close(pos, price, str(now.ts), "tp", state["cash"], events, cfg)
        state["pos"] = None
    elif new_candle and pos and last_closed.cross_dn:
        state["cash"] = _record_close(pos, price, str(now.ts), "signal", state["cash"], events, cfg)
        state["pos"] = None
    elif (new_candle and not pos and last_closed.cross_up and last_closed.trend_ok
          and not halted and pd.notna(last_closed.atr)):
        p = open_pos(state["cash"], price, last_closed.atr, cfg)
        if p:
            state["cash"] -= p["cost"]
            p["ts"] = str(now.ts)
            state["pos"] = p
            print(f"[{now.ts}] KOOP {p['qty']:.6f} {cfg.symbol} @ {p['entry']:.2f}  stop {p['stop']:.2f}"
                  + (f"  tp {p['tp']:.2f}" if p["tp"] else ""))
    if new_candle:
        state["last_candle"] = str(last_closed.ts)
    return events


def log_trades(events, path="trades_log.csv"):
    if not events:
        return
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore", restval="")
        if new:
            w.writeheader()
        w.writerows(events)


def paper(cfg, poll=30, state_file="paper_state.json", once=False):
    """once=True: eén ronde en stoppen (voor geplande runs, bv. GitHub Actions). Anders: blijven draaien."""
    state = json.load(open(state_file)) if os.path.exists(state_file) else new_state(cfg)
    need = max(cfg.slow, cfg.trend_period) + cfg.atr_period + 10
    print(f"Paper trading {cfg.symbol} {cfg.timeframe} (nepgeld, start {cfg.start_equity:.0f}). Ctrl+C om te stoppen.")
    while True:
        try:
            df = add_indicators(fetch_recent(cfg, limit=need), cfg)
            events = paper_step(state, df, cfg)
            for e in events:
                print(f"[{e['exit_ts']}] VERKOOP ({e['reason']}) @ {e['exit']}  pnl {e['pnl']:+.2f}  ({e['r']:+.2f}R)")
            log_trades(events)
            json.dump(state, open(state_file, "w"), indent=2)
        except KeyboardInterrupt:
            raise
        except Exception as e:  # netwerkfouten mogen de bot niet laten crashen
            print("fout:", e)
            if once:
                raise SystemExit(1)  # bij een geplande run: laat de run als mislukt zien
        if once:
            print("Run klaar.")
            break
        time.sleep(poll)


# ======================================================================== cli
def main():
    ap = argparse.ArgumentParser(description="Trend-following trade bot (backtest / compare / paper)")
    ap.add_argument("mode", choices=["compare", "backtest", "paper"])
    ap.add_argument("--synthetic", action="store_true", help="nepdata, geen internet nodig")
    ap.add_argument("--symbol", default=Config.symbol)
    ap.add_argument("--timeframe", default=Config.timeframe)
    ap.add_argument("--exchange", default=Config.exchange)
    ap.add_argument("--candles", type=int, default=Config.candles)
    ap.add_argument("--trend", type=int, default=Config.trend_period, help="trendfilter SMA (0 = uit)")
    ap.add_argument("--tp", type=float, default=Config.tp_r, help="take-profit in R (0 = uit)")
    ap.add_argument("--once", action="store_true", help="paper: één ronde en stoppen (voor geplande runs)")
    a = ap.parse_args()
    cfg = Config(exchange=a.exchange, symbol=a.symbol, timeframe=a.timeframe,
                 candles=a.candles, trend_period=a.trend, tp_r=a.tp)

    if a.mode == "compare":
        compare(cfg, a.synthetic)
    elif a.mode == "backtest":
        df = add_indicators(load_data(cfg, a.synthetic), cfg)
        print(f"\nBacktest {cfg.symbol} {cfg.timeframe}, {len(df)} candles, trendfilter {cfg.trend_period}, TP {cfg.tp_r}R")
        trades, curve = backtest(df, cfg)
        print_report("Volledige periode", stats(trades, curve, df, cfg), cfg)
        _, oos = split(df)
        t2, c2 = backtest(oos, cfg)
        print_report("Out-of-sample (laatste 30%)", stats(t2, c2, oos, cfg), cfg)
        if trades:
            pd.DataFrame(trades).to_csv("backtest_trades.csv", index=False)
            print("\nTrades opgeslagen in backtest_trades.csv")
    else:
        paper(cfg, once=a.once)


if __name__ == "__main__":
    main()