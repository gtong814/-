import json
import os
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo
import pandas as pd
import yfinance as yf

try:
    import akshare as ak
except Exception:
    ak = None


UNIVERSE_FILE = "data/hk_connect_universe.json"
SIGNALS_FILE = "data/signals.json"
YF_BATCH_SIZE = 20
YF_SLEEP_SECONDS = 3.0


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


def fetch_akshare_daily(symbol: str) -> pd.Series:
    if ak is None:
        return pd.Series(dtype=float)
    code5 = to_5digit_hk(symbol)
    if not code5:
        return pd.Series(dtype=float)

    start_str = (datetime.now(ZoneInfo("Asia/Hong_Kong")) - timedelta(days=120)).strftime("%Y%m%d")
    end_str = datetime.now(ZoneInfo("Asia/Hong_Kong")).strftime("%Y%m%d")

    try:
        df = ak.stock_hk_hist(symbol=code5, period="daily", start_date=start_str, end_date=end_str, adjust="qfq")
        if df is not None and not df.empty:
            for col in ("收市", "收盘", "close", "Close"):
                if col in df.columns:
                    return pd.to_numeric(df[col], errors="coerce").dropna()
    except Exception:
        pass
    return pd.Series(dtype=float)


def extract_close(batch_df, symbol: str) -> pd.Series:
    if batch_df is None or batch_df.empty:
        return pd.Series(dtype=float)

    if isinstance(batch_df.columns, pd.MultiIndex):
        lvl0 = batch_df.columns.get_level_values(0)
        lvl1 = batch_df.columns.get_level_values(1)
        if symbol in lvl0:
            sub = batch_df[symbol]
            if "Close" in sub.columns:
                return pd.to_numeric(sub["Close"], errors="coerce").dropna()
        if symbol in lvl1:
            sub = batch_df.xs(symbol, axis=1, level=1, drop_level=True)
            if "Close" in sub.columns:
                return pd.to_numeric(sub["Close"], errors="coerce").dropna()
        if "Close" in lvl0:
            c = batch_df["Close"]
            if isinstance(c, pd.DataFrame) and symbol in c.columns:
                return pd.to_numeric(c[symbol], errors="coerce").dropna()
            if isinstance(c, pd.Series):
                return pd.to_numeric(c, errors="coerce").dropna()
        return pd.Series(dtype=float)

    if "Close" in batch_df.columns:
        return pd.to_numeric(batch_df["Close"], errors="coerce").dropna()
    return pd.Series(dtype=float)


def analyze_one(symbol: str, name: str, c_1d: pd.Series, c_15m: pd.Series, c_1m: pd.Series):
    if len(c_1d) < 5:
        ak_1d = fetch_akshare_daily(symbol)
        if len(ak_1d) > len(c_1d):
            c_1d = ak_1d

    has_1d = len(c_1d) >= 5
    has_15m = len(c_15m) >= 5
    has_1m = len(c_1m) >= 5

    if not (has_1d or has_15m or has_1m):
        return None, False, "no_data"

    macro_ok = False
    if has_1d:
        ema10_1d = calc_ema(c_1d, min(10, len(c_1d)))
        if float(c_1d.iloc[-1]) >= float(ema10_1d.iloc[-1]) * 0.90:
            macro_ok = True
    if not macro_ok and has_15m:
        ema20_15m = calc_ema(c_15m, min(20, len(c_15m)))
        if float(c_15m.iloc[-1]) >= float(ema20_15m.iloc[-1]) * 0.93:
            macro_ok = True
    if not macro_ok and (has_1m or has_1d):
        macro_ok = True

    if not macro_ok:
        return None, False, "macro_fail"

    series_for_ema = c_1m if has_1m else (c_15m if has_15m else c_1d)
    n = len(series_for_ema)

    ema5 = calc_ema(series_for_ema, min(5, n))
    ema10 = calc_ema(series_for_ema, min(10, n))
    ema20 = calc_ema(series_for_ema, min(20, n))
    ema60 = calc_ema(series_for_ema, min(60, n))
    ema144 = calc_ema(series_for_ema, min(144, n))
    ema169 = calc_ema(series_for_ema, min(169, n))

    last_price = float(series_for_ema.iloc[-1])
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

    tf_label = "1m" if has_1m else ("15m" if has_15m else "1d(備援)")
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
        "setup": f"{stage}（{tf_label}均線結構）",
    }
    return signal, True, "ok"


def main():
    universe = load_universe(UNIVERSE_FILE)
    symbols_map = []
    for item in universe:
        sym = str(item.get("symbol", "")).strip().upper()
        name = str(item.get("name", sym)).strip()
        if sym:
            symbols_map.append((sym, name))

    total_scanned = len(symbols_map)
    macro_passed = 0
    no_data_count = 0
    macro_fail_count = 0
    signals = []

    print(f"開始掃描名單，共 {total_scanned} 檔（yfinance 每批 {YF_BATCH_SIZE} 檔，間隔 {YF_SLEEP_SECONDS}s，並支援備援）...")

    for start in range(0, total_scanned, YF_BATCH_SIZE):
        batch = symbols_map[start : start + YF_BATCH_SIZE]
        tickers = [s for s, _ in batch]

        try:
            b_1d = yf.download(tickers, period="3mo", interval="1d", group_by="ticker", progress=False, auto_adjust=True, threads=False)
        except Exception:
            b_1d = None

        time.sleep(YF_SLEEP_SECONDS)

        try:
            b_15m = yf.download(tickers, period="5d", interval="15m", group_by="ticker", progress=False, auto_adjust=True, threads=False)
        except Exception:
            b_15m = None

        time.sleep(YF_SLEEP_SECONDS)

        try:
            b_1m = yf.download(tickers, period="2d", interval="1m", group_by="ticker", progress=False, auto_adjust=True, threads=False)
        except Exception:
            b_1m = None

        for sym, name in batch:
            c_1d = extract_close(b_1d, sym)
            c_15m = extract_close(b_15m, sym)
            c_1m = extract_close(b_1m, sym)

            sig, passed_macro, reason = analyze_one(sym, name, c_1d, c_15m, c_1m)
            if reason == "no_data":
                no_data_count += 1
            elif reason == "macro_fail":
                macro_fail_count += 1
            if passed_macro:
                macro_passed += 1
            if sig is not None:
                signals.append(sig)

        print(f"進度 {min(start + YF_BATCH_SIZE, total_scanned)}/{total_scanned}｜宏觀通過：{macro_passed}｜無數據：{no_data_count}")
        time.sleep(YF_SLEEP_SECONDS)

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
