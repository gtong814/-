import json
import os
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import yfinance as yf

HK_CONNECT_WATCHLIST = [
    {"symbol": "01177.HK", "name": "中國生物製藥"},
    {"symbol": "06693.HK", "name": "赤峰黃金"},
    {"symbol": "00700.HK", "name": "騰訊控股"},
    {"symbol": "09988.HK", "name": "阿里巴巴-W"},
    {"symbol": "03690.HK", "name": "美團-W"},
    {"symbol": "01810.HK", "name": "小米集團-W"},
    {"symbol": "01211.HK", "name": "比亞迪股份"},
    {"symbol": "02015.HK", "name": "理想汽車-W"},
    {"symbol": "09868.HK", "name": "小鵬汽車-W"},
    {"symbol": "00981.HK", "name": "中芯國際"},
    {"symbol": "02269.HK", "name": "藥明生物"},
    {"symbol": "06160.HK", "name": "百濟神州"},
    {"symbol": "01024.HK", "name": "快手-W"},
    {"symbol": "09618.HK", "name": "京東集團-SW"},
    {"symbol": "02318.HK", "name": "中國平安"},
    {"symbol": "00388.HK", "name": "香港交易所"},
    {"symbol": "00883.HK", "name": "中國海洋石油"},
    {"symbol": "02899.HK", "name": "紫金礦業"},
]

HKT = timezone(timedelta(hours=8))


def _normalize_df(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = out.columns.get_level_values(0)
    out = out.dropna(subset=["Close"])
    if "Volume" not in out.columns:
        out["Volume"] = 0
    return out


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    close = df["Close"].astype(float)
    volume = df["Volume"].astype(float)

    df = df.copy()
    df["BB_MID"] = close.rolling(window=20).mean()
    bb_std = close.rolling(window=20).std()
    df["BB_UPPER"] = df["BB_MID"] + (bb_std * 2)
    df["BB_LOWER"] = df["BB_MID"] - (bb_std * 2)
    df["BB_WIDTH"] = np.where(
        df["BB_MID"] > 0,
        (df["BB_UPPER"] - df["BB_LOWER"]) / df["BB_MID"],
        np.nan,
    )

    df["EMA_5"] = close.ewm(span=5, adjust=False).mean()
    df["EMA_10"] = close.ewm(span=10, adjust=False).mean()
    df["EMA_20"] = close.ewm(span=20, adjust=False).mean()
    df["EMA_60"] = close.ewm(span=60, adjust=False).mean()
    df["EMA_144"] = close.ewm(span=144, adjust=False).mean()
    df["EMA_169"] = close.ewm(span=169, adjust=False).mean()
    df["VOL_MA20"] = volume.rolling(window=20).mean()
    return df


def check_macro_trend(symbol: str) -> dict:
    try:
        raw_15m = yf.download(symbol, period="5d", interval="15m", progress=False, auto_adjust=False)
        df_15m = _normalize_df(raw_15m)
        if len(df_15m) < 60:
            return {"passed": False}

        df_15m = calculate_indicators(df_15m).dropna(subset=["EMA_60", "EMA_144"])
        if df_15m.empty:
            return {"passed": False}
        last_15m = df_15m.iloc[-1]

        is_15m_bullish = bool(
            last_15m["Close"] >= last_15m["EMA_60"] * 0.995
            and last_15m["EMA_60"] >= last_15m["EMA_144"] * 0.99
        )

        raw_1d = yf.download(symbol, period="3mo", interval="1d", progress=False, auto_adjust=False)
        df_1d = _normalize_df(raw_1d)
        if len(df_1d) < 20:
            return {"passed": False}

        ma20_1d = float(df_1d["Close"].rolling(20).mean().iloc[-1])
        last_close_1d = float(df_1d["Close"].iloc[-1])
        if np.isnan(ma20_1d) or ma20_1d <= 0:
            return {"passed": False}

        is_1d_support = bool(last_close_1d >= ma20_1d * 0.98)

        return {
            "passed": bool(is_15m_bullish and is_1d_support),
            "15m_trend": "15m多頭排列" if last_15m["EMA_60"] > last_15m["EMA_144"] else "15m支撐企穩",
            "1d_status": "日線MA20之上" if last_close_1d >= ma20_1d else "日線回踩支撐",
        }
    except Exception as e:
        print(f"[Macro Error] {symbol}: {e}")
        return {"passed": False}


def analyze_1m_signal(symbol: str, name: str, macro_info: dict) -> dict | None:
    try:
        raw_1m = yf.download(symbol, period="2d", interval="1m", progress=False, auto_adjust=False)
        df_1m = _normalize_df(raw_1m)
        if len(df_1m) < 180:
            return None

        df_1m = calculate_indicators(df_1m).dropna(subset=["EMA_60", "EMA_144", "EMA_169", "BB_UPPER"])
        if len(df_1m) < 35:
            return None

        curr = df_1m.iloc[-1]
        prev = df_1m.iloc[-2]
        recent_30 = df_1m.iloc[-30:]

        price = float(curr["Close"])
        if price <= 0 or np.isnan(price):
            return None

        ema5 = float(curr["EMA_5"])
        ema20 = float(curr["EMA_20"])
        ema60 = float(curr["EMA_60"])
        ema144 = float(curr["EMA_144"])
        ema169 = float(curr["EMA_169"])
        bb_upper = float(curr["BB_UPPER"])
        bb_width = float(curr["BB_WIDTH"]) if not np.isnan(curr["BB_WIDTH"]) else 999.0

        vol_ma = float(curr["VOL_MA20"]) if not np.isnan(curr["VOL_MA20"]) else 0.0
        vol_ratio = float(curr["Volume"] / vol_ma) if vol_ma > 0 else 1.0

        ma_values = [ema5, ema20, ema60, ema144, ema169]
        ma_spread_pct = (max(ma_values) - min(ma_values)) / price * 100
        min_recent_bb_width = float(recent_30["BB_WIDTH"].dropna().min()) if not recent_30["BB_WIDTH"].dropna().empty else 999.0

        signal_stage = None
        signal_label = ""
        score = 0

        if (
            price > ema60
            and price > ema144
            and ema5 > ema20 > ema60
            and price >= bb_upper * 0.998
            and vol_ratio >= 1.8
            and min_recent_bb_width < 0.015
        ):
            signal_stage = "STAGE_2_BREAKOUT"
            signal_label = "放量起爆亮綠線 (第一買點)"
            score = min(99, int(80 + vol_ratio * 4))
        elif (
            ema60 > ema144 > ema169
            and ema60 > 0
            and abs(price - ema60) / ema60 <= 0.004
            and price >= float(prev["Close"])
            and vol_ratio < 1.2
        ):
            signal_stage = "STAGE_3_PULLBACK"
            signal_label = "回踩亮綠線低吸 (第二買點)"
            score = 88
        elif ma_spread_pct <= 0.8 and bb_width <= 0.012:
            signal_stage = "STAGE_1_SQUEEZE"
            signal_label = "均線極度黏合蓄勢 (重點盯盤)"
            score = 82

        if not signal_stage:
            return None

        # 確保多頭止損參考價嚴格低於現價（防錯價/倒掛）
        tunnel_floor = min(ema144, ema169) * 0.997
        recent_low = float(recent_30["Close"].min()) * 0.995
        raw_stop = min(tunnel_floor, recent_low)
        stop_loss = raw_stop if raw_stop < price else price * 0.985

        entry_low = min(ema60, price)
        entry_high = max(ema60, price * 1.002)

        chart_series = []
        for idx, row in df_1m.tail(80).iterrows():
            ts_str = idx.strftime("%H:%M") if hasattr(idx, "strftime") else str(idx)
            chart_series.append({
                "time": ts_str,
                "close": round(float(row["Close"]), 3),
                "ema5": round(float(row["EMA_5"]), 3) if not np.isnan(row["EMA_5"]) else None,
                "ema20": round(float(row["EMA_20"]), 3) if not np.isnan(row["EMA_20"]) else None,
                "ema60": round(float(row["EMA_60"]), 3) if not np.isnan(row["EMA_60"]) else None,
                "ema144": round(float(row["EMA_144"]), 3) if not np.isnan(row["EMA_144"]) else None,
                "ema169": round(float(row["EMA_169"]), 3) if not np.isnan(row["EMA_169"]) else None,
                "bb_upper": round(float(row["BB_UPPER"]), 3) if not np.isnan(row["BB_UPPER"]) else None,
                "bb_lower": round(float(row["BB_LOWER"]), 3) if not np.isnan(row["BB_LOWER"]) else None,
            })

        return {
            "symbol": symbol.replace(".HK", ""),
            "name": name,
            "price": round(price, 3),
            "stage": signal_stage,
            "stage_label": signal_label,
            "score": score,
            "macro": f"{macro_info['15m_trend']} · {macro_info['1d_status']}",
            "ma_spread_pct": round(ma_spread_pct, 2),
            "vol_ratio": round(vol_ratio, 2),
            "ema60_support": round(ema60, 3),
            "entry_zone": f"{round(entry_low, 3)} - {round(entry_high, 3)}",
            "stop_loss": round(stop_loss, 3),
            "chart_data": chart_series,
        }
    except Exception as e:
        print(f"[1m Error] {symbol}: {e}")
        return None


def main():
    now_hkt = datetime.now(HKT).strftime("%Y-%m-%d %H:%M:%S HKT")
    print(f"=== 開始掃描港股通「看大做小」信號 ({now_hkt}) ===")

    results = []
    for item in HK_CONNECT_WATCHLIST:
        symbol = item["symbol"]
        name = item["name"]
        macro_info = check_macro_trend(symbol)
        if not macro_info.get("passed"):
            continue
        signal = analyze_1m_signal(symbol, name, macro_info)
        if signal:
            results.append(signal)
            print(f"[命中] {symbol} {name} -> {signal['stage_label']} (評分: {signal['score']})")

    results.sort(key=lambda x: x["score"], reverse=True)

    output_payload = {
        "updated_at": now_hkt,
        "total_scanned": len(HK_CONNECT_WATCHLIST),
        "matched_count": len(results),
        "signals": results,
    }

    os.makedirs("data", exist_ok=True)
    with open("data/signals.json", "w", encoding="utf-8") as f:
        json.dump(output_payload, f, ensure_ascii=False, indent=2)

    print(f"=== 掃描完成，共篩出 {len(results)} 隻符合法則的港股通標的 ===")


if __name__ == "__main__":
    main()
