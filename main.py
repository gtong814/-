import json
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo
import pandas as pd

try:
    import akshare as ak
except Exception:
    ak = None


UNIVERSE_FILE = "data/hk_connect_universe.json"
SIGNALS_FILE = "data/signals.json"
SLEEP_BETWEEN_STOCKS = 0.2


def load_universe(path: str = UNIVERSE_FILE):
    if not os.path.exists(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data if isinstance(data, list) else []


def calc_ema(series: pd.Series, period: int) -> pd.Series:
    return series.ewm(span=period, adjust=False).mean()


def to_5digit_hk(symbol: str) -> str:
    digits = "".join(ch for ch in symbol.upper() if ch.isdigit())
    if not digits:
        return ""
    return digits.zfill(5)


def fetch_sina_hk_daily(code5: str, lookback_bars: int = 160) -> pd.Series:
    if ak is None or not code5:
        return pd.Series(dtype=float)
    try:
        df = ak.stock_hk_daily(symbol=code5, adjust="qfq")
        if df is not None and not df.empty:
            col = "close" if "close" in df.columns else ("收市" if "收市" in df.columns else df.columns[-1])
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            if not s.empty:
                return s.tail(lookback_bars).reset_index(drop=True)
    except Exception:
        pass
    return pd.Series(dtype=float)


def analyze_symbol(symbol: str, name: str):
    code5 = to_5digit_hk(symbol)
    if not code5:
        return None, False, "no_data"

    c_1d = fetch_sina_hk_daily(code5, lookback_bars=180)
    if len(c_1d) < 5:
        return None, False, "no_data"

    n = len(c_1d)
    ema10_1d = calc_ema(c_1d, min(10, n))
    last_price = float(c_1d.iloc[-1])

    macro_ok = last_price >= float(ema10_1d.iloc[-1]) * 0.90
    if not macro_ok:
        return None, False, "macro_fail"

    ema5 = calc_ema(c_1d, min(5, n))
    ema10 = calc_ema(c_1d, min(10, n))
    ema20 = calc_ema(c_1d, min(20, n))
    ema60 = calc_ema(c_1d, min(60, n))
    ema144 = calc_ema(c_1d, min(144, n))
    ema169 = calc_ema(c_1d, min(169, n))

    e5 = float(ema5.iloc[-1])
    e10 = float(ema10.iloc[-1])
    e20 = float(ema20.iloc[-1])
    e60 = float(ema60.iloc[-1])
    e144 = float(ema144.iloc[-1])
    e169 = float(ema169.iloc[-1])
    vegas_low = min(e144, e169)

    dist_ema60_pct = abs(last_price - e60) / max(last_price, 1e-9) * 100
    dist_vegas_pct = abs(last_price - vegas_low) / max(last_price, 1e-9) * 100

    if e5 >= e10 >= e20 and last_price >= e5 * 0.985:
        stage = "階段二：放量起爆"
    elif dist_ema60_pct <= 5.0 or dist_vegas_pct <= 6.0:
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
        "ema144_1m": round(e144, 3),
        "ema169_1m": round(e169, 3),
        "dist_ema60_pct": round(dist_ema60_pct, 2),
        "dist_vegas_pct": round(dist_vegas_pct, 2),
        "setup": f"{stage}（日線均線結構）",
    }
    return signal, True, "ok"


def main():
    if ak is None:
        print("錯誤：未安裝 akshare，請先執行 pip install akshare")
        return

    universe = load_universe(UNIVERSE_FILE)
    total_scanned = len(universe)
    macro_passed = 0
    no_data_count = 0
    signals = []

    print(f"開始使用 AkShare 新浪港股日線掃描名單，共 {total_scanned} 檔...")

    for idx, item in enumerate(universe, start=1):
        sym = str(item.get("symbol", "")).strip().upper()
        name = str(item.get("name", sym)).strip()
        if not sym:
            continue

        sig, passed_macro, reason = analyze_symbol(sym, name)
        if reason == "no_data":
            no_data_count += 1
        if passed_macro:
            macro_passed += 1
        if sig is not None:
            signals.append(sig)

        if idx % 25 == 0 or idx == total_scanned:
            print(f"進度 {idx}/{total_scanned}｜宏觀通過：{macro_passed}｜命中：{len(signals)}｜無數據：{no_data_count}")

        time.sleep(SLEEP_BETWEEN_STOCKS)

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

    print(f"完成掃描：共 {total_scanned} 檔，宏觀通過 {macro_passed} 檔，命中 {len(signals)} 檔，無數據 {no_data_count} 檔。")


if __name__ == "__main__":
    main()
