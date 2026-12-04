import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
import yfinance as yf


UNIVERSE_FILE = "data/hk_connect_universe.json"
SIGNALS_FILE = "data/signals.json"
BATCH_SIZE = 50


def load_universe(path: str = UNIVERSE_FILE):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def calc_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def analyze_symbol(symbol: str, name: str):
    try:
        df_1d = yf.download(symbol, period="6mo", interval="1d", progress=False, auto_adjust=True)
        df_15m = yf.download(symbol, period="1mo", interval="15m", progress=False, auto_adjust=True)
        df_1m = yf.download(symbol, period="5d", interval="1m", progress=False, auto_adjust=True)

        if df_1d is None or df_15m is None or df_1m is None:
            return None, False

        if isinstance(df_1d.columns, pd.MultiIndex):
            df_1d.columns = df_1d.columns.get_level_values(0)
        if isinstance(df_15m.columns, pd.MultiIndex):
            df_15m.columns = df_15m.columns.get_level_values(0)
        if isinstance(df_1m.columns, pd.MultiIndex):
            df_1m.columns = df_1m.columns.get_level_values(0)

        if len(df_1d) < 30 or len(df_15m) < 50 or len(df_1m) < 170:
            return None, False

        c_1d = df_1d["Close"].dropna()
        c_15m = df_15m["Close"].dropna()
        c_1m = df_1m["Close"].dropna()

        if len(c_1d) < 30 or len(c_15m) < 50 or len(c_1m) < 170:
            return None, False

        # 宏觀趨勢：1d 與 15m 均線方向向上
        ema20_1d = calc_ema(c_1d, 20)
        ema20_15m = calc_ema(c_15m, 20)
        ema60_15m = calc_ema(c_15m, 60)

        macro_ok = (
            float(c_1d.iloc[-1]) > float(ema20_1d.iloc[-1])
            and float(ema20_1d.iloc[-1]) >= float(ema20_1d.iloc[-2])
            and float(c_15m.iloc[-1]) > float(ema60_15m.iloc[-1])
            and float(ema20_15m.iloc[-1]) >= float(ema20_15m.iloc[-2])
        )

        if not macro_ok:
            return None, False

        # 微觀結構（1m）：EMA5/10/20、EMA60、Vegas Tunnel EMA144/169
        ema5 = calc_ema(c_1m, 5)
        ema10 = calc_ema(c_1m, 10)
        ema20 = calc_ema(c_1m, 20)
        ema60 = calc_ema(c_1m, 60)
        ema144 = calc_ema(c_1m, 144)
        ema169 = calc_ema(c_1m, 169)

        last_price = float(c_1m.iloc[-1])
        prev_price = float(c_1m.iloc[-2])
        vegas_low = min(float(ema144.iloc[-1]), float(ema169.iloc[-1]))
        vegas_high = max(float(ema144.iloc[-1]), float(ema169.iloc[-1]))

        near_vegas_or_ema60 = (
            abs(last_price - vegas_low) / max(last_price, 1e-9) <= 0.015
            or abs(last_price - float(ema60.iloc[-1])) / max(last_price, 1e-9) <= 0.01
            or (last_price >= vegas_low and prev_price <= vegas_high)
        )

        short_breakout = (
            float(ema5.iloc[-1]) > float(ema10.iloc[-1])
            and float(ema10.iloc[-1]) > float(ema20.iloc[-1])
            and last_price > float(ema5.iloc[-1])
        )

        if near_vegas_or_ema60 and short_breakout:
            signal = {
                "symbol": symbol,
                "name": name,
                "price": round(last_price, 3),
                "ema5_1m": round(float(ema5.iloc[-1]), 3),
                "ema10_1m": round(float(ema10.iloc[-1]), 3),
                "ema20_1m": round(float(ema20.iloc[-1]), 3),
                "ema60_1m": round(float(ema60.iloc[-1]), 3),
                "ema144_1m": round(float(ema144.iloc[-1]), 3),
                "ema169_1m": round(float(ema169.iloc[-1]), 3),
                "setup": "15m/1d Trend + 1m Vegas/EMA60 Rebound & EMA5>10>20",
            }
            return signal, True

        return None, True
    except Exception:
        return None, False


def main():
    universe = load_universe(UNIVERSE_FILE)
    total_scanned = len(universe)
    macro_passed = 0
    signals = []

    print(f"開始掃描名單，共 {total_scanned} 檔...")

    for item in universe:
        sym = str(item.get("symbol", "")).strip().upper()
        name = str(item.get("name", sym)).strip()
        if not sym:
            continue
        sig, passed_macro = analyze_symbol(sym, name)
        if passed_macro:
            macro_passed += 1
        if sig is not None:
            signals.append(sig)

    now_hkt = datetime.now(ZoneInfo("Asia/Hong_Kong")).strftime("%Y-%m-%d %H:%M:%S HKT")
    output = {
        "updated_at": now_hkt,
        "total_scanned": total_scanned,
        "macro_passed": macro_passed,
        "matched_count": len(signals),
        "signals": signals,
    }

    os.makedirs(os.path.dirname(SIGNALS_FILE), exist_ok=True)
    with open(SIGNALS_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(f"完成掃描：共 {total_scanned} 檔，宏觀通過 {macro_passed} 檔，命中 {len(signals)} 檔。")


if __name__ == "__main__":
    main()
