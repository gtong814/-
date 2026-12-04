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
        df_1d = yf.download(symbol, period="6mo", interval="1d", progress=False, auto_adjust=True)
        df_15m = yf.download(symbol, period="1mo", interval="15m", progress=False, auto_adjust=True)
        df_1m = yf.download(symbol, period="5d", interval="1m", progress=False, auto_adjust=True)

        if df_1d is None or df_15m is None or df_1m is None:
            return None, False

        for df in (df_1d, df_15m, df_1m):
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

        c_1d = df_1d["Close"].dropna()
        c_15m = df_15m["Close"].dropna()
        c_1m = df_1m["Close"].dropna()

        if len(c_1d) < 25 or len(c_15m) < 60 or len(c_1m) < 170:
            return None, False

        # 1. 宏觀趨勢（1d + 15m）：放寬為主要均線多頭方向，減少過度剔除
        ema20_1d = calc_ema(c_1d, 20)
        ema20_15m = calc_ema(c_15m, 20)
        ema60_15m = calc_ema(c_15m, 60)

        macro_ok = (
            float(c_1d.iloc[-1]) >= float(ema20_1d.iloc[-1]) * 0.985
            and float(c_15m.iloc[-1]) >= float(ema60_15m.iloc[-1]) * 0.99
            and float(ema20_15m.iloc[-1]) >= float(ema20_15m.iloc[-3]) * 0.995
        )

        if not macro_ok:
            return None, False

        # 2. 微觀結構（1m）：EMA5/10/20、EMA60、Vegas Tunnel EMA144/169
        ema5 = calc_ema(c_1m, 5)
        ema10 = calc_ema(c_1m, 10)
        ema20 = calc_ema(c_1m, 20)
        ema60 = calc_ema(c_1m, 60)
        ema144 = calc_ema(c_1m, 144)
        ema169 = calc_ema(c_1m, 169)

        last_price = float(c_1m.iloc[-1])
        prev_price = float(c_1m.iloc[-2])

        e5 = float(ema5.iloc[-1])
        e10 = float(ema10.iloc[-1])
        e20 = float(ema20.iloc[-1])
        e60 = float(ema60.iloc[-1])
        vegas_low = min(float(ema144.iloc[-1]), float(ema169.iloc[-1]))
        vegas_high = max(float(ema144.iloc[-1]), float(ema169.iloc[-1]))

        dist_ema60_pct = abs(last_price - e60) / max(last_price, 1e-9) * 100
        dist_vegas_pct = abs(last_price - vegas_low) / max(last_price, 1e-9) * 100

        # 靠近 EMA60（2.5% 內）或靠近／剛穿過 Vegas 隧道（3.0% 內）
        near_structure = (
            dist_ema60_pct <= 2.5
            or dist_vegas_pct <= 3.0
            or (last_price >= vegas_low and prev_price <= vegas_high * 1.01)
        )

        # 短線動能：站穩 EMA20 附近，且 EMA5 唔弱於 EMA10
        short_momentum = (
            last_price >= e20 * 0.995
            and e5 >= e10 * 0.998
        )

        if near_structure and short_momentum:
            if e5 > e10 > e20 and last_price > e5:
                stage = "階段二：放量起爆"
            elif dist_ema60_pct <= 1.5 or dist_vegas_pct <= 1.5:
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
