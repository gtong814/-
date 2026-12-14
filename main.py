import json
import math
import os
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import akshare as ak
import pandas as pd
import yfinance as yf

SIGNALS_FILE = os.path.join("data", "signals.json")
SLEEP_BETWEEN_STOCKS = 0.05
CANDLE_LOOKBACK = 65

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
]


def safe_num(val, digits: int = 3, default=None):
    """安全轉換數值，過濾 NaN / Inf，確保輸出為合法 JSON 數字或 null"""
    try:
        f = float(val)
        if not math.isfinite(f):
            return default
        return round(f, digits)
    except Exception:
        return default


def normalize_hk_symbol(raw: str) -> str:
    s = str(raw or "").strip().upper()
    if not s:
        return ""
    if s.startswith("HKEX:"):
        s = s.split(":", 1)[1].strip()
    elif s.startswith("HK"):
        s = s[2:].strip()
    if s.endswith(".HK"):
        s = s[:-3].strip()
    if s.isdigit():
        return f"{int(s):05d}.HK"
    return f"{s}.HK"


def to_yf_symbol(symbol: str) -> str:
    """將 00700.HK 轉為 Yahoo Finance 格式 0700.HK"""
    code = symbol.replace(".HK", "").strip().lstrip("0") or "0"
    return f"{code.zfill(4)}.HK"


def fetch_ggt_universe() -> list[tuple[str, str]]:
    """從 AkShare 獲取最新港股通成分股名單及名稱"""
    try:
        df = ak.stock_hk_ggt_components_em()
        if df is None or df.empty:
            return []

        code_col = None
        name_col = None
        for col in df.columns:
            c = str(col).strip()
            if c in ("代码", "代碼", "symbol", "股票代码"):
                code_col = col
            elif c in ("名称", "名稱", "name", "股票名称"):
                name_col = col

        if code_col is None:
            return []

        items: list[tuple[str, str]] = []
        seen: set[str] = set()
        for _, row in df.iterrows():
            sym = normalize_hk_symbol(row[code_col])
            if not sym or sym in seen:
                continue
            seen.add(sym)
            raw_name = str(row[name_col]).strip() if name_col is not None else ""
            name = (
                raw_name
                if raw_name and raw_name.lower() != "nan"
                else f"港股 {sym.replace('.HK', '')}"
            )
            items.append((sym, name))

        return items
    except Exception as e:
        print(f"自動獲取港股通成分股失敗（{e}），改用本地名單檔...")
        return []


def load_excel_universe() -> list[tuple[str, str]]:
    """優先從本地 Excel（ggt_list.xlsx）讀取港股通名單及簡稱"""
    excel_candidates = [
        os.path.join("data", "ggt_list.xlsx"),
        "ggt_list.xlsx",
    ]
    for path in excel_candidates:
        if not os.path.exists(path):
            continue
        try:
            df = pd.read_excel(path, dtype=str)
            if df is None or df.empty:
                continue

            code_col = None
            name_col = None
            for col in df.columns:
                c = str(col).strip()
                if any(k in c for k in ("代码", "代碼", "code", "Code", "symbol", "Symbol")):
                    code_col = col
                elif any(k in c for k in ("简称", "簡稱", "名称", "名稱", "name", "Name")):
                    name_col = col

            if code_col is None:
                code_col = df.columns[0]
            if name_col is None and len(df.columns) > 1:
                name_col = df.columns[1]

            items: list[tuple[str, str]] = []
            seen: set[str] = set()
            for _, row in df.iterrows():
                sym = normalize_hk_symbol(row[code_col])
                if not sym or sym in seen:
                    continue
                seen.add(sym)
                raw_name = str(row[name_col]).strip() if name_col is not None else ""
                name = (
                    raw_name
                    if raw_name and raw_name.lower() != "nan"
                    else f"港股 {sym.replace('.HK', '')}"
                )
                items.append((sym, name))

            if items:
                print(f"已載入 Excel 港股通名單 {path}：共 {len(items)} 檔")
                return items
        except Exception as e:
            print(f"讀取 {path} 失敗（{e}），改用其他名單...")

    return []


def load_existing_signals_universe() -> list[tuple[str, str]]:
    """若抓名單被限流，從現有 signals.json 讀取完整名單作備援"""
    if not os.path.exists(SIGNALS_FILE):
        return []
    try:
        with open(SIGNALS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        items: list[tuple[str, str]] = []
        seen: set[str] = set()
        for row in data.get("signals", []):
            sym = normalize_hk_symbol(row.get("symbol", ""))
            if not sym or sym in seen:
                continue
            seen.add(sym)
            name = str(row.get("name") or f"港股 {sym.replace('.HK', '')}").strip()
            items.append((sym, name))
        if items:
            print(f"已從現有 {SIGNALS_FILE} 載入名單備援：共 {len(items)} 檔")
            return items
    except Exception as e:
        print(f"讀取現有 {SIGNALS_FILE} 名單失敗（{e}）")
    return []


def load_universe() -> list[tuple[str, str]]:
    excel_items = load_excel_universe()
    if excel_items:
        return excel_items

    ggt_items = fetch_ggt_universe()
    if ggt_items:
        print(f"已成功載入完整港股通名單：共 {len(ggt_items)} 檔")
        return ggt_items

    candidates = [
        "hk.txt",
        "universe.txt",
        os.path.join("data", "hk.txt"),
        os.path.join("data", "universe.txt"),
    ]
    for path in candidates:
        if os.path.exists(path):
            items: list[tuple[str, str]] = []
            seen: set[str] = set()
            with open(path, "r", encoding="utf-8-sig") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    tokens = [
                        t.strip()
                        for t in line.replace("\t", ",").replace("\n", ",").split(",")
                        if t.strip()
                    ]
                    for tok in tokens:
                        sym = normalize_hk_symbol(tok)
                        if sym and sym not in seen:
                            seen.add(sym)
                            code_num = sym.replace(".HK", "").lstrip("0") or "0"
                            items.append((sym, f"港股 {code_num}"))
            if items:
                print(f"已載入本地名單檔 {path}：共 {len(items)} 檔")
                return items

    existing_items = load_existing_signals_universe()
    if existing_items:
        return existing_items

    return DEFAULT_UNIVERSE


def fetch_hk_daily(symbol: str) -> pd.DataFrame:
    """優先使用 yfinance 抓取日線資料，失敗時才退回 AkShare"""
    yf_sym = to_yf_symbol(symbol)
    try:
        df = yf.Ticker(yf_sym).history(period="3y", interval="1d", auto_adjust=True)
        if df is not None and not df.empty:
            df = df.reset_index()
            rename_map = {}
            for col in df.columns:
                low = str(col).strip().lower()
                if low in ("date", "datetime"):
                    rename_map[col] = "date"
                elif low == "open":
                    rename_map[col] = "open"
                elif low == "high":
                    rename_map[col] = "high"
                elif low == "low":
                    rename_map[col] = "low"
                elif low == "close":
                    rename_map[col] = "close"
                elif low == "volume":
                    rename_map[col] = "volume"
            df = df.rename(columns=rename_map)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            for col in ("open", "high", "low", "close"):
                if col not in df.columns:
                    return pd.DataFrame()
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
            if not df.empty:
                return df
    except Exception:
        pass

    # 備援：AkShare
    try:
        code5 = symbol.replace(".HK", "").zfill(5)
        df = ak.stock_hk_daily(symbol=code5, adjust="qfq")
        if df is None or df.empty:
            return pd.DataFrame()

        rename_map = {}
        for col in df.columns:
            low = str(col).strip().lower()
            if low in ("date", "日期"):
                rename_map[col] = "date"
            elif low in ("open", "開盤", "開盤價", "开盘"):
                rename_map[col] = "open"
            elif low in ("high", "最高", "最高價"):
                rename_map[col] = "high"
            elif low in ("low", "最低", "最低價"):
                rename_map[col] = "low"
            elif low in ("close", "收盤", "收盤價", "收盘"):
                rename_map[col] = "close"
            elif low in ("volume", "成交量"):
                rename_map[col] = "volume"

        df = df.rename(columns=rename_map)
        for col in ("open", "high", "low", "close"):
            if col not in df.columns:
                return pd.DataFrame()
            df[col] = pd.to_numeric(df[col], errors="coerce")

        return df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def build_trade_plan(
    stage: str,
    price: float,
    e10: float,
    e20: float,
    e60: float,
    vegas_low: float,
    vegas_high: float,
    boll_mid: float,
    boll_upper: float,
    boll_lower: float,
):
    low_buy = safe_num(
        min(price, max(e60, boll_mid)) * 0.992, 3, round(price * 0.99, 3)
    )
    high_buy = safe_num(
        max(price, e20, boll_upper * 0.995) * 1.005, 3, round(price * 1.005, 3)
    )
    if low_buy > high_buy:
        low_buy, high_buy = (
            safe_num(high_buy * 0.985, 3, low_buy),
            safe_num(low_buy * 1.005, 3, high_buy),
        )

    stop_ref = safe_num(
        min(e60, boll_mid, vegas_low if vegas_low > 0 else e60) * 0.975,
        3,
        round(price * 0.97, 3),
    )

    if "準備爆升" in stage:
        headline = (
            f"蓄勢待發：貼近或站穩亮燈線 EMA60（{safe_num(e60, 3)}）與 EMA20（{safe_num(e20, 3)}），"
            f"布林通道蓄勢待張"
        )
        entry_text = (
            f"建議買入區間：{low_buy} – {high_buy}"
            f"（突破布林上軌 {safe_num(boll_upper, 3)} 或回踩 EMA20 企穩確認）"
        )
        risk_text = (
            f"若跌穿布林中軌（{safe_num(boll_mid, 3)}）或亮燈線（{safe_num(e60, 3)}）轉弱，"
            f"止損參考 {stop_ref}。"
        )
    elif "階段二" in stage:
        headline = (
            f"短均線多頭推升，沿亮燈線（EMA60 {safe_num(e60, 3)}）"
            f"與中軌（{safe_num(boll_mid, 3)}）順勢跟進"
        )
        entry_text = (
            f"建議買入區間：{low_buy} – {high_buy}"
            f"（回踩 EMA10 / EMA20 不破或突破布林上軌 {safe_num(boll_upper, 3)} 確認）"
        )
        risk_text = (
            f"跌穿中期亮燈線（{safe_num(e60, 3)}）或長期帶下緣（{safe_num(vegas_low, 3)}）轉弱；"
            f"止損參考 {stop_ref}，嚴控倉位。"
        )
    elif "階段三" in stage:
        headline = (
            f"回踩中期亮燈線（EMA60 {safe_num(e60, 3)}）"
            f"及長期雙色帶（EMA576/676），留意承接買點"
        )
        entry_text = (
            f"建議買入區間：{low_buy} – {high_buy}"
            f"（回踩不破亮燈線或長期帶 {safe_num(vegas_low, 3)}–{safe_num(vegas_high, 3)} 出現企穩陽線）"
        )
        risk_text = (
            f"若有效跌穿長期帶下沿（{safe_num(vegas_low, 3)}）且未能重返布林下軌（{safe_num(boll_lower, 3)}）之上，"
            f"需防範跌勢延續，止損參考 {stop_ref}。"
        )
    else:
        headline = (
            f"均線黏合蓄勢，關注布林中軌（{safe_num(boll_mid, 3)}）"
            f"與長期雙色帶（{safe_num(vegas_low, 3)}–{safe_num(vegas_high, 3)}）方向選擇"
        )
        entry_text = (
            f"建議買入區間：{low_buy} – {high_buy}"
            f"（等待放量站穩 EMA20 / 布林中軌後再分批介入）"
        )
        risk_text = f"黏合區間破位向下（參考 {stop_ref}）宜觀望，避免在均線糾結期重倉追高。"

    return {
        "headline": headline,
        "buy_zone": f"{low_buy} – {high_buy}",
        "entry_rule": entry_text,
        "risk_rule": risk_text,
        "stop_ref": stop_ref,
        "boll_mid": safe_num(boll_mid, 3),
        "boll_upper": safe_num(boll_upper, 3),
        "boll_lower": safe_num(boll_lower, 3),
    }


def classify_stage(
    price: float,
    e5: float,
    e10: float,
    e20: float,
    e20_prev: float,
    e60: float,
    bw_now: float,
    bw_prev3: float,
    chg_pct: float,
    dist_ema60_pct: float,
    dist_vegas_pct: float,
) -> tuple[str, str]:
    is_pre_breakout = (
        (price >= e60 * 0.985 or price >= e20 * 0.99)
        and e20 >= e20_prev * 0.998
        and bw_now >= bw_prev3 * 0.98
        and chg_pct >= -1.5
        and dist_ema60_pct <= 15.0
    )
    is_stage2 = (e5 >= e10) and (e10 >= e20) and (price >= e5 * 0.985)
    is_stage3 = dist_ema60_pct <= 5.0 or dist_vegas_pct <= 6.0

    if is_pre_breakout:
        return "準備爆升", "準備爆升（站穩／貼近亮燈線或 EMA20 且布林通道蓄勢）"
    if is_stage2:
        return "階段二：放量起爆", "階段二：放量起爆（日線短均線多頭排列）"
    if is_stage3:
        return "階段三：回踩亮燈線", "階段三：回踩亮燈線（日線均線結構）"
    return "階段一：均線黏合蓄勢", "階段一：均線黏合蓄勢（日線均線結構）"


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
    e576_s = close.ewm(span=576, adjust=False).mean()
    e676_s = close.ewm(span=676, adjust=False).mean()

    boll_mid_s = close.rolling(window=20, min_periods=1).mean()
    boll_std_s = close.rolling(window=20, min_periods=1).std(ddof=0).fillna(0.0)
    boll_upper_s = boll_mid_s + 2.0 * boll_std_s
    boll_lower_s = boll_mid_s - 2.0 * boll_std_s
    boll_width_s = (boll_upper_s - boll_lower_s) / boll_mid_s.replace(0, float("nan"))

    price = safe_num(close.iloc[-1], 6, None)
    if price is None:
        return None, False, "no data"

    prev_close = safe_num(close.iloc[-2], 6, price) if len(close) > 1 else price
    chg_pct = safe_num(((price - prev_close) / max(prev_close, 1e-9)) * 100.0, 2, 0.0)

    e5 = safe_num(e5_s.iloc[-1], 6, price)
    e10 = safe_num(e10_s.iloc[-1], 6, price)
    e20 = safe_num(e20_s.iloc[-1], 6, price)
    e20_prev = safe_num(e20_s.iloc[-2], 6, e20) if len(e20_s) > 1 else e20
    e60 = safe_num(e60_s.iloc[-1], 6, price)
    e576 = safe_num(e576_s.iloc[-1], 6, price)
    e676 = safe_num(e676_s.iloc[-1], 6, price)

    boll_mid = safe_num(boll_mid_s.iloc[-1], 6, price)
    boll_upper = safe_num(boll_upper_s.iloc[-1], 6, price)
    boll_lower = safe_num(boll_lower_s.iloc[-1], 6, price)
    bw_now = safe_num(boll_width_s.iloc[-1], 6, 0.0)
    bw_prev3 = safe_num(boll_width_s.iloc[-4], 6, bw_now) if len(boll_width_s) >= 4 else bw_now

    macro_passed = price >= e10 * 0.90
    if not macro_passed:
        return None, False, "macro filtered"

    vegas_low = min(e576, e676)
    vegas_high = max(e576, e676)
    dist_ema60_pct = safe_num(abs(price - e60) / max(price, 1e-9) * 100.0, 2, 0.0)
    dist_vegas_pct = safe_num(abs(price - vegas_low) / max(price, 1e-9) * 100.0, 2, 0.0)

    stage, setup = classify_stage(
        price=price,
        e5=e5,
        e10=e10,
        e20=e20,
        e20_prev=e20_prev,
        e60=e60,
        bw_now=bw_now,
        bw_prev3=bw_prev3,
        chg_pct=chg_pct,
        dist_ema60_pct=dist_ema60_pct,
        dist_vegas_pct=dist_vegas_pct,
    )

    trade_plan = build_trade_plan(
        stage, price, e10, e20, e60, vegas_low, vegas_high, boll_mid, boll_upper, boll_lower
    )

    tail_df = df.tail(CANDLE_LOOKBACK)
    candles = []
    for idx_i, (_, row) in enumerate(tail_df.iterrows()):
        orig_idx = len(df) - len(tail_df) + idx_i
        o_v = safe_num(row["open"], 3, None)
        h_v = safe_num(row["high"], 3, None)
        l_v = safe_num(row["low"], 3, None)
        c_v = safe_num(row["close"], 3, None)
        if None in (o_v, h_v, l_v, c_v):
            continue
        d_val = str(row["date"])[:10] if "date" in df.columns else ""
        candles.append({
            "date": d_val,
            "open": o_v,
            "high": h_v,
            "low": l_v,
            "close": c_v,
            "ema60": safe_num(e60_s.iloc[orig_idx], 3, c_v),
            "ema576": safe_num(e576_s.iloc[orig_idx], 3, c_v),
            "ema676": safe_num(e676_s.iloc[orig_idx], 3, c_v),
            "boll_upper": safe_num(boll_upper_s.iloc[orig_idx], 3, h_v),
            "boll_mid": safe_num(boll_mid_s.iloc[orig_idx], 3, c_v),
            "boll_lower": safe_num(boll_lower_s.iloc[orig_idx], 3, l_v),
        })

    if not candles:
        return None, False, "no data"

    last_date_str = str(df["date"].iloc[-1])[:10] if "date" in df.columns else "最新交易日"

    signal = {
        "symbol": symbol,
        "name": name,
        "stage": stage,
        "price": safe_num(price, 3),
        "chg_pct": chg_pct,
        "ema5_1m": safe_num(e5, 3),
        "ema10_1m": safe_num(e10, 3),
        "ema20_1m": safe_num(e20, 3),
        "ema60_1m": safe_num(e60, 3),
        "ema576_1m": safe_num(e576, 3),
        "ema676_1m": safe_num(e676, 3),
        "boll_upper": safe_num(boll_upper, 3),
        "boll_mid": safe_num(boll_mid, 3),
        "boll_lower": safe_num(boll_lower, 3),
        "dist_ema60_pct": dist_ema60_pct,
        "dist_vegas_pct": dist_vegas_pct,
        "setup": setup,
        "headline": trade_plan["headline"],
        "trade_plan": trade_plan,
        "panel_stats": {
            "time": last_date_str,
            "close": safe_num(price, 3),
            "lifeline": safe_num(e60, 3),
            "long_band": f"{safe_num(e576, 3)} / {safe_num(e676, 3)}",
        },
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

        if idx % 50 == 0 or idx == total_scanned:
            print(
                f"進度 {idx}/{total_scanned} | 宏觀通過：{macro_passed} | "
                f"命中：{len(signals)} | 無資料：{no_data_count}"
            )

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
        json.dump(output, f, ensure_ascii=False, indent=2, allow_nan=False)

    print(
        f"完成掃描：共 {total_scanned} 檔，宏觀通過 {macro_passed} 檔，命中 {len(signals)} 檔。"
    )


if __name__ == "__main__":
    main()
