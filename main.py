import json
import os
from datetime import datetime, timezone, timedelta
import pandas as pd
import numpy as np
import yfinance as yf

# 港股通重點觀察池（可自行擴充或改為從港交所/AkShare動態抓取全量港股通名單）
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


def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """計算布林通道、短線均線組、中期亮綠線(EMA60)及長期雙色均線帶(EMA144/169)"""
    close = df["Close"]

    # 1. 布林通道 (20, 2)
    df["BB_MID"] = close.rolling(window=20).mean()
    bb_std = close.rolling(window=20).std()
    df["BB_UPPER"] = df["BB_MID"] + (bb_std * 2)
    df["BB_LOWER"] = df["BB_MID"] - (bb_std * 2)
    df["BB_WIDTH"] = (df["BB_UPPER"] - df["BB_LOWER"]) / df["BB_MID"]

    # 2. 短期均線組 (EMA 5, 10, 20)
    df["EMA_5"] = close.ewm(span=5, adjust=False).mean()
    df["EMA_10"] = close.ewm(span=10, adjust=False).mean()
    df["EMA_20"] = close.ewm(span=20, adjust=False).mean()

    # 3. 中期亮綠生命線 (EMA 60)
    df["EMA_60"] = close.ewm(span=60, adjust=False).mean()

    # 4. 長期雙色均線帶 (Vegas Tunnel: EMA 144 & EMA 169)
    df["EMA_144"] = close.ewm(span=144, adjust=False).mean()
    df["EMA_169"] = close.ewm(span=169, adjust=False).mean()

    # 5. 成交量均線
    df["VOL_MA20"] = df["Volume"].rolling(window=20).mean()

    return df


def check_macro_trend(symbol: str) -> dict:
    """
    【看大】：檢查 15分鐘圖 與 日線圖 是否處於多頭趨勢或強支撐上方
    """
    try:
        # 抓取 15 分鐘 K 線（近 5 天）
        df_15m = yf.download(symbol, period="5d", interval="15m", progress=False)
        if df_15m.empty or len(df_15m) < 60:
            return {"passed": False}

        if isinstance(df_15m.columns, pd.MultiIndex):
            df_15m.columns = df_15m.columns.get_level_values(0)

        df_15m = calculate_indicators(df_15m)
        last_15m = df_15m.iloc[-1]

        # 條件：15m 收盤價站穩在 15m EMA60 之上，且長期雙色帶向上發散或走平
        is_15m_bullish = (
            last_15m["Close"] >= last_15m["EMA_60"] * 0.995
            and last_15m["EMA_60"] >= last_15m["EMA_144"] * 0.99
        )

        # 抓取日線（近 3 個月）確認無大級別破位
        df_1d = yf.download(symbol, period="3mo", interval="1d", progress=False)
        if df_1d.empty or len(df_1d) < 20:
            return {"passed": False}

        if isinstance(df_1d.columns, pd.MultiIndex):
            df_1d.columns = df_1d.columns.get_level_values(0)

        ma20_1d = df_1d["Close"].rolling(20).mean().iloc[-1]
        last_close_1d = df_1d["Close"].iloc[-1]
        is_1d_support = last_close_1d >= ma20_1d * 0.98

        return {
            "passed": bool(is_15m_bullish and is_1d_support),
            "15m_trend": "15m多頭排列" if last_15m["EMA_60"] > last_15m["EMA_144"] else "15m支撐企穩",
            "1d_status": "日線MA20之上" if last_close_1d >= ma20_1d else "日線回踩支撐",
        }
    except Exception as e:
        print(f"[Macro Error] {symbol}: {e}")
        return {"passed": False}


def analyze_1m_signal(symbol: str, name: str, macro_info: dict) -> dict | None:
    """
    【做小】：在 1 分鐘圖上識別均線黏合蓄勢、放量突破或回踩亮綠線買點
    """
    try:
        df_1m = yf.download(symbol, period="2d", interval="1m", progress=False)
        if df_1m.empty or len(df_1m) < 180:
            return None

        if isinstance(df_1m.columns, pd.MultiIndex):
            df_1m.columns = df_1m.columns.get_level_values(0)

        df_1m = calculate_indicators(df_1m)
        curr = df_1m.iloc[-1]
        prev = df_1m.iloc[-2]
        recent_30 = df_1m.iloc[-30:]

        price = float(curr["Close"])
        ema5 = float(curr["EMA_5"])
        ema20 = float(curr["EMA_20"])
        ema60 = float(curr["EMA_60"])      # 中期亮綠線
        ema144 = float(curr["EMA_144"])    # 長期雙色帶上沿
        ema169 = float(curr["EMA_169"])    # 長期雙色帶下沿
        bb_upper = float(curr["BB_UPPER"])
        bb_width = float(curr["BB_WIDTH"])
        vol_ratio = float(curr["Volume"] / curr["VOL_MA20"]) if curr["VOL_MA20"] > 0 else 1.0

        # 計算所有均線的離散度（判斷是否處於高度黏合）
        ma_values = [ema5, ema20, ema60, ema144, ema169]
        ma_spread_pct = (max(ma_values) - min(ma_values)) / price * 100

        # 過去 30 分鐘的最低布林帶寬度（確認剛經歷過壓縮蓄勢）
        min_recent_bb_width = float(recent_30["BB_WIDTH"].min())

        signal_stage = None
        signal_label = ""
        score = 0

        # ---------------------------------------------------------
        # 買點 1：放量起爆（均線剛從黏合發散 + 放量突破布林上軌與亮綠線）
        # ---------------------------------------------------------
        if (
            price > ema60
            and price > ema144
            and ema5 > ema20 > ema60
            and price >= bb_upper * 0.998
            and vol_ratio >= 1.8
            and min_recent_bb_width < 0.015  # 啟動前布林帶寬度小於 1.5%
        ):
            signal_stage = "STAGE_2_BREAKOUT"
            signal_label = "放量起爆亮綠線 (第一買點)"
            score = min(99, int(80 + vol_ratio * 4))

        # ---------------------------------------------------------
        # 買點 2：回踩亮綠生命線（主升浪中多頭排列 + 回踩 EMA60 不破並轉強）
        # ---------------------------------------------------------
        elif (
            ema60 > ema144 > ema169  # 長期與中期保持多頭排列
            and abs(price - ema60) / ema60 <= 0.004  # 價格精準回踩亮綠線 ±0.4% 內
            and price >= prev["Close"]  # 當前 1m K線止跌回升
            and vol_ratio < 1.2  # 縮量回踩
        ):
            signal_stage = "STAGE_3_PULLBACK"
            signal_label = "回踩亮綠線低吸 (第二買點)"
            score = 88

        # ---------------------------------------------------------
        # 觀察池：高度黏合蓄勢（所有均線糾纏 < 0.8%，布林極度收口）
        # ---------------------------------------------------------
        elif ma_spread_pct <= 0.8 and bb_width <= 0.012:
            signal_stage = "STAGE_1_SQUEEZE"
            signal_label = "均線極度黏合蓄勢 (重點盯盤)"
            score = 82

        if not signal_stage:
            return None

        # 提取最近 80 根 1 分鐘 K 線供前端 Canvas 繪圖使用
        chart_df = df_1m.tail(80)
        chart_series = []
        for idx, row in chart_df.iterrows():
            chart_series.append({
                "time": idx.strftime("%H:%M"),
                "close": round(float(row["Close"]), 3),
                "ema5": round(float(row["EMA_5"]), 3),
                "ema20": round(float(row["EMA_20"]), 3),
                "ema60": round(float(row["EMA_60"]), 3),
                "ema144": round(float(row["EMA_144"]), 3),
                "ema169": round(float(row["EMA_169"]), 3),
                "bb_upper": round(float(row["BB_UPPER"]), 3),
                "bb_lower": round(float(row["BB_LOWER"]), 3),
            })

        # 計算建議入場區間與硬止損價（長期雙色帶下沿下方 0.3%）
        stop_loss = round(min(ema144, ema169) * 0.997, 3)
        entry_low = round(ema60, 3)
        entry_high = round(price * 1.002, 3)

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
            "entry_zone": f"{entry_low} - {entry_high}",
            "stop_loss": stop_loss,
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

        # 第一步：看大（15m + 日線過濾）
        macro_info = check_macro_trend(symbol)
        if not macro_info.get("passed"):
            continue

        # 第二步：做小（1m 均線系統精準捕捉）
        signal = analyze_1m_signal(symbol, name, macro_info)
        if signal:
            results.append(signal)
            print(f"[命中] {symbol} {name} -> {signal['stage_label']} (評分: {signal['score']})")

    # 按信號評分由高至低排序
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
