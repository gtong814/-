import json
import os
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd
import yfinance as yf


UNIVERSE_FILE = "data/hk_connect_universe.json"
SIGNALS_FILE = "data/signals.json"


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
        df_1d = yf.download(symbol, period="3mo", interval="1d", progress=False, auto_adjust=True)
        df_15m = yf.download(symbol, period="10d", interval="15m", progress=False, auto_adjust=True)
        df_1m = yf.download(symbol, period="2d", interval="1m", progress=False, auto_adjust=True)

        if df_1d is None or df_15m is None or df_1m is None:
            return None, False

        for df in (df_1d, df_15m, df_1m):
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

        c_1d = df_1d["Close"].dropna()
        c_15m = df_15m["Close"].dropna()
        c_1m = df_1m["Close"].dropna()

        if len(c_1d) < 10 or len(c_15m) < 15 or len(c_1m) < 25:
            return None, False

        # 1. 放寬宏觀門檻：日線或 15 分鐘有基本均線支撐即算通過
        ema10_1d = calc_ema(c_1d, min(10, len(c_1d)))
        ema20_15m = calc_ema(c_15m, min(20, len(c_15m)))

        last_1d = float(c_1d.iloc[-1])
        last_15m = float(c_15m.iloc[-1])
        e20_15m_val = float(ema20_15m.iloc[-1])

        macro_ok = (
            last_1d >= float(ema10_1d.iloc[-1]) * 0.95
            or last_15m >= e20_15m_val * 0.97
        )

        if not macro_ok:
            return None, False

        # 2. 微觀結構（1m）：用現有可用長度計算均線，避免因 K 線不足直接放棄
        n1m = len(c_1m)
        ema5 = calc_ema(c_1m, min(5, n1m))
        ema10 = calc_ema(c_1m, min(10, n1m))
        ema20 = calc_ema(c_1m, min(20, n1m))
        ema60 = calc_ema(c_1m, min(60, n1m))
        ema144 = calc_ema(c_1m, min(144, n1m))
        ema169 = calc_ema(c_1m, min(169, n1m))

        last_price = float(c_1m.iloc[-1])
        e5 = float(ema5.iloc[-1])
        e10 = float(ema10.iloc[-1])
        e20 = float(ema20.iloc[-1])
        e60 = float(ema60.iloc[-1])
        vegas_low = min(float(ema144.iloc[-1]), float(ema169.iloc[-1]))

        dist_ema60_pct = abs(last_price - e60) / max(last_price, 1e-9) * 100
        dist_vegas_pct = abs(last_price - vegas_low) / max(last_price, 1e-9) * 100

        if e5 > e10 > e20 and last_price >= e5 * 0.995:
            stage = "階段二：放量起爆"
        elif dist_ema60_pct <= 3.0 or dist_vegas_pct <= 4.0:
            stage = "階段三：回踩亮燈線"
        else:
            stage = "階段一：均線黏合蓄勢"

        signal = {
            "symbol": symbol,
            "name": name,
            "stage": stage,
            "price": round(last_price, 3),
            "ema5_1m": round(e5, 3),
            "ema10_1m": round(e10, 3),
            "ema20_1m": round(e20, 3),
            "ema60_1m": round(e60, 3),
            "ema144_1m": round(float(ema144.iloc[-1]), 3),
            "ema169_1m": round(float(ema169.iloc[-1]), 3),
            "dist_ema60_pct": round(dist_ema60_pct, 2),
            "dist_vegas_pct": round(dist_vegas_pct, 2),
            "setup": f"{stage}｜15m/1d 趨勢 + 1m 均線結構",
        }
        return signal, True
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
