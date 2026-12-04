import json
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import akshare as ak
import pandas as pd

SIGNALS_FILE = os.path.join("data", "signals.json")
SLEEP_BETWEEN_STOCKS = 0.2
CANDLE_LOOKBACK = 60

DEFAULT_UNIVERSE = [
    ("00700.HK", "騰訊控股"),
    ("09988.HK", "阿里巴巴-W"),
    ("03690.HK", "美團-W"),
    ("01810.HK", "小米集團-W"),
    ("01211.HK", "比亞迪股份"),
    ("01177.HK", "中國生物製藥"),
    ("06693.HK", "赤峰黃金"),
    ("02015.HK", "理想汽車-W"),
    ("09868.HK", "小鵬汽車-W"),
    ("09866.HK", "蔚來-SW"),
    ("00175.HK", "吉利汽車"),
    ("00442.HK", "港股 00442"),
]


def normalize_hk_symbol(raw: str) -> str:
    s = str(raw or "").strip().upper()
    if not s:
        return ""
    if s.startswith("HK"):
        s = s[2:]
    if s.endswith(".HK"):
        code = s[:-3].strip()
    else:
        code = s
    if code.isdigit():
        return f"{int(code):05d}.HK"
    return f"{code}.HK"


def load_universe() -> list[tuple[str, str]]:
    candidates = [
        "universe.txt",
        "hk.txt",
        os.path.join("data", "universe.txt"),
        os.path.join("data", "hk.txt"),
    ]
    for path in candidates:
        if os.path.exists(path):
            items: list[tuple[str, str]] = []
            with open(path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    parts = [p.strip() for p in line.replace(",", "\t").split("\t") if p.strip()]
                    sym = normalize_hk_symbol(parts[0])
                    name = parts[1] if len(parts) > 1 else f"港股 {sym.replace('.HK', '')}"
                    if sym:
                        items.append((sym, name))
            if items:
                return items
    return DEFAULT_UNIVERSE


def fetch_hk_daily(symbol: str) -> pd.DataFrame:
    code5 = symbol.replace(".HK", "").zfill(5)
    df = ak.stock_hk_daily(symbol=code5, adjust="qfq")
    if df is None or df.empty:
        return pd.DataFrame()

    rename_map = {}
    for col in df.columns:
        low = str(col).strip().lower()
        if low in ("date", "日期"):
            rename_map[col] = "date"
        elif low in ("open", "開盤", "開盤價"):
            rename_map[col] = "open"
        elif low in ("high", "最高", "最高價"):
            rename_map[col] = "high"
        elif low in ("low", "最低", "最低價"):
            rename_map[col] = "low"
        elif low in ("close", "收盤", "收盤價"):
            rename_map[col] = "close"
        elif low in ("volume", "成交量"):
            rename_map[col] = "volume"

    df = df.rename(columns=rename_map)
    for col in ("open", "high", "low", "close"):
        if col not in df.columns:
            return pd.DataFrame()
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    return df


def analyze_symbol(symbol: str, name: str):
    try:
        df = fetch_hk_daily(symbol)
    except Exception:
        return None, False, "no data"

    if df.empty or len(df) < 30:
        return None, False, "no data"

    close = df["close"]
    e5_s = close.ewm(span=5, adjust=False).mean()
    e10_s = close.ewm(span=10, adjust=False).mean()
    e20_s = close.ewm(span=20, adjust=False).mean()
    e60_s = close.ewm(span=60, adjust=False).mean()
    e144_s = close.ewm(span=144, adjust=False).mean()
    e169_s = close.ewm(span=169, adjust=False).mean()

    price = float(close.iloc[-1])
    e5 = float(e5_s.iloc[-1])
    e10 = float(e10_s.iloc[-1])
    e20 = float(e20_s.iloc[-1])
    e60 = float(e60_s.iloc[-1])
    e144 = float(e144_s.iloc[-1])
    e169 = float(e169_s.iloc[-1])

    macro_passed = price >= e10 * 0.90
    if not macro_passed:
        return None, False, "macro filtered"

    vegas_low = min(e144, e169)
    dist_ema60_pct = round(abs(price - e60) / max(price, 1e-9) * 100.0, 2)
    dist_vegas_pct = round(abs(price - vegas_low) / max(price, 1e-9) * 100.0, 2)

    is_stage2 = (e5 >= e10) and (e10 >= e20) and (price >= e5 * 0.985)
    is_stage3 = (not is_stage2) and (dist_ema60_pct <= 5.0 or dist_vegas_pct <= 6.0)

    if is_stage2:
        stage = "階段二：放量起爆"
        setup = "階段二：放量起爆（日線短均線多頭排列）"
    elif is_stage3:
        stage = "階段三：回踩亮燈線"
        setup = "階段三：回踩亮燈線（日線均線結構）"
    else:
        stage = "階段一：均線黏合蓄勢"
        setup = "階段一：均線黏合蓄勢（日線均線結構）"

    tail_df = df.tail(CANDLE_LOOKBACK)
    candles = [
        {
            "open": round(float(row["open"]), 3),
            "high": round(float(row["high"]), 3),
            "low": round(float(row["low"]), 3),
            "close": round(float(row["close"]), 3),
        }
        for _, row in tail_df.iterrows()
    ]

    signal = {
        "symbol": symbol,
        "name": name,
        "stage": stage,
        "price": round(price, 3),
        "ema5_1m": round(e5, 3),
        "ema10_1m": round(e10, 3),
        "ema20_1m": round(e20, 3),
        "ema60_1m": round(e60, 3),
        "ema144_1m": round(e144, 3),
        "ema169_1m": round(e169, 3),
        "dist_ema60_pct": dist_ema60_pct,
        "dist_vegas_pct": dist_vegas_pct,
        "setup": setup,
        "candles": candles,
    }
    return signal, True, "ok"


def main():
    universe = load_universe()
    total_scanned = len(universe)
    macro_passed = 0
    no_data_count = 0
    signals = []

    for idx, (sym, name) in enumerate(universe, start=1):
        if not sym:
            continue
        sig, passed_macro, reason = analyze_symbol(sym, name)
        if reason == "no data":
            no_data_count += 1
        if passed_macro:
            macro_passed += 1
        if sig is not None:
            signals.append(sig)

        if idx % 25 == 0 or idx == total_scanned:
            print(f"進度 {idx}/{total_scanned} | 宏觀通過：{macro_passed} | 命中：{len(signals)} | 無資料：{no_data_count}")

        time.sleep(SLEEP_BETWEEN_STOCKS)

    if len(signals) == 0 and os.path.exists(SIGNALS_FILE):
        print("本次命中 0 檔，為避免覆蓋現有有效 signals.json，已保留原有檔案。")
        return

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
