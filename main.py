import json
import os
import time
from datetime import datetime, timedelta, timezone
import numpy as np
import pandas as pd
import yfinance as yf

HKT = timezone(timedelta(hours=8))
CACHE_LIST_PATH = "data/hk_connect_list.json"

# 備援名單：若動態抓取港股通名單超時，自動使用此擴充版熱門港股通池（約 65 檔）
FALLBACK_WATCHLIST = [
    {"symbol": "01177.HK", "name": "中國生物製藥"},
    {"symbol": "06693.HK", "name": "赤峰黃金"},
    {"symbol": "00700.HK", "name": "騰訊控股"},
    {"symbol": "09988.HK", "name": "阿里巴巴-W"},
    {"symbol": "03690.HK", "name": "美團-W"},
    {"symbol": "01810.HK", "name": "小米集團-W"},
    {"symbol": "01211.HK", "name": "比亞迪股份"},
    {"symbol": "02015.HK", "name": "理想汽車-W"},
    {"symbol": "09868.HK", "name": "小鵬汽車-W"},
    {"symbol": "09866.HK", "name": "蔚來-SW"},
    {"symbol": "00175.HK", "name": "吉利汽車"},
    {"symbol": "02333.HK", "name": "長城汽車"},
    {"symbol": "00981.HK", "name": "中芯國際"},
    {"symbol": "01347.HK", "name": "華虹半導體"},
    {"symbol": "02269.HK", "name": "藥明生物"},
    {"symbol": "02359.HK", "name": "藥明康德"},
    {"symbol": "06160.HK", "name": "百濟神州"},
    {"symbol": "01801.HK", "name": "信達生物"},
    {"symbol": "09926.HK", "name": "康方生物"},
    {"symbol": "01093.HK", "name": "石藥集團"},
    {"symbol": "03692.HK", "name": "翰森製藥"},
    {"symbol": "01024.HK", "name": "快手-W"},
    {"symbol": "09618.HK", "name": "京東集團-SW"},
    {"symbol": "09999.HK", "name": "網易-S"},
    {"symbol": "09888.HK", "name": "百度集團-SW"},
    {"symbol": "09626.HK", "name": "嗶哩嗶哩-W"},
    {"symbol": "09961.HK", "name": "攜程集團-S"},
    {"symbol": "09992.HK", "name": "泡泡瑪特"},
    {"symbol": "02318.HK", "name": "中國平安"},
    {"symbol": "02628.HK", "name": "中國人壽"},
    {"symbol": "01299.HK", "name": "友邦保險"},
    {"symbol": "00388.HK", "name": "香港交易所"},
    {"symbol": "00005.HK", "name": "匯豐控股"},
    {"symbol": "03968.HK", "name": "招商銀行"},
    {"symbol": "00939.HK", "name": "建設銀行"},
    {"symbol": "01398.HK", "name": "工商銀行"},
    {"symbol": "00883.HK", "name": "中國海洋石油"},
    {"symbol": "00857.HK", "name": "中國石油股份"},
    {"symbol": "00386.HK", "name": "中國石油化工股份"},
    {"symbol": "01088.HK", "name": "中國神華"},
    {"symbol": "02899.HK", "name": "紫金礦業"},
    {"symbol": "01818.HK", "name": "招金礦業"},
    {"symbol": "01787.HK", "name": "山東黃金"},
    {"symbol": "03993.HK", "name": "洛陽鉬業"},
    {"symbol": "02600.HK", "name": "中國鋁業"},
    {"symbol": "01378.HK", "name": "中國宏橋"},
    {"symbol": "00941.HK", "name": "中國移動"},
    {"symbol": "00728.HK", "name": "中國電信"},
    {"symbol": "00762.HK", "name": "中國聯通"},
    {"symbol": "00992.HK", "name": "聯想集團"},
    {"symbol": "02382.HK", "name": "舜宇光學科技"},
    {"symbol": "02018.HK", "name": "瑞聲科技"},
    {"symbol": "00285.HK", "name": "比亞迪電子"},
    {"symbol": "02020.HK", "name": "安踏體育"},
    {"symbol": "02331.HK", "name": "李寧"},
    {"symbol": "01929.HK", "name": "周大福"},
    {"symbol": "09633.HK", "name": "農夫山泉"},
    {"symbol": "00291.HK", "name": "華潤啤酒"},
    {"symbol": "02319.HK", "name": "蒙牛乳業"},
    {"symbol": "06862.HK", "name": "海底撈"},
    {"symbol": "01109.HK", "name": "華潤置地"},
    {"symbol": "00688.HK", "name": "中國海外發展"},
    {"symbol": "01997.HK", "name": "九龍倉置業"},
    {"symbol": "00016.HK", "name": "新鴻基地產"},
    {"symbol": "01919.HK", "name": "中遠海控"},
]


def get_hk_connect_watchlist(max_stocks: int = 180) -> list[dict]:
    """
    動態獲取最新港股通成分股名單（按成交額排序取前 max_stocks 檔活躍股，兼顧速度與覆蓋面）。
    每日快取於 data/hk_connect_list.json；若抓不到則自動退回 FALLBACK_WATCHLIST。
    """
    today_str = datetime.now(HKT).strftime("%Y-%m-%d")

    if os.path.exists(CACHE_LIST_PATH):
        try:
            with open(CACHE_LIST_PATH, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if cached.get("date") == today_str and len(cached.get("stocks", [])) > 0:
                print(f"[名單] 使用今日快取港股通名單：{len(cached['stocks'])} 檔")
                return cached["stocks"][:max_stocks]
        except Exception:
            pass

    try:
        import akshare as ak

        print("[名單] 正在透過 AkShare 獲取最新港股通即時行情與名單...")
        df_ggt = ak.stock_hk_ggt_components_em()
        if df_ggt is not None and not df_ggt.empty:
            code_col = next((c for c in df_ggt.columns if "代碼" in c or "代码" in c), None)
            name_col = next((c for c in df_ggt.columns if "名稱" in c or "名称" in c), None)
            amt_col = next((c for c in df_ggt.columns if "成交額" in c or "成交额" in c), None)

            if code_col and name_col:
                if amt_col:
                    df_ggt[amt_col] = pd.to_numeric(df_ggt[amt_col], errors="coerce").fillna(0)
                    # 過濾掉成交過冷清的股票，按成交額由高到低排序
                    df_ggt = df_ggt.sort_values(by=amt_col, ascending=False)

                stocks = []
                seen = set()
                for _, row in df_ggt.iterrows():
                    raw_code = str(row[code_col]).strip().zfill(5)
                    if not raw_code.isdigit() or raw_code in seen:
                        continue
                    seen.add(raw_code)
                    stocks.append({
                        "symbol": f"{raw_code}.HK",
                        "name": str(row[name_col]).strip(),
                    })

                if len(stocks) >= 50:
                    os.makedirs("data", exist_ok=True)
                    with open(CACHE_LIST_PATH, "w", encoding="utf-8") as f:
                        json.dump({"date": today_str, "stocks": stocks}, f, ensure_ascii=False, indent=2)
                    print(f"[名單] 成功更新全量港股通名單（共 {len(stocks)} 檔，本次掃描前 {max_stocks} 檔活躍股）")
                    return stocks[:max_stocks]
    except Exception as e:
        print(f"[名單警告] 動態獲取港股通名單失敗 ({e})，改用擴充備援觀察池。")

    return FALLBACK_WATCHLIST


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
    """
    【看大 - 寬鬆版】：15m 站穩中期線 或 日線站穩 20 日線上方即視為大週期有支撐
    """
    try:
        raw_15m = yf.download(symbol, period="5d", interval="15m", progress=False, auto_adjust=False)
        df_15m = _normalize_df(raw_15m)
        if len(df_15m) < 60:
            return {"passed": False}

        df_15m = calculate_indicators(df_15m).dropna(subset=["EMA_60", "EMA_144"])
        if df_15m.empty:
            return {"passed": False}
        last_15m = df_15m.iloc[-1]

        # 放寬：15m 收盤價在 EMA60 的 98.5% 以上，且 EMA60 未深度跌破長期帶
        is_15m_ok = bool(
            last_15m["Close"] >= last_15m["EMA_60"] * 0.985
            and last_15m["EMA_60"] >= last_15m["EMA_144"] * 0.98
        )

        raw_1d = yf.download(symbol, period="3mo", interval="1d", progress=False, auto_adjust=False)
        df_1d = _normalize_df(raw_1d)
        if len(df_1d) < 20:
            return {"passed": False}

        ma20_1d = float(df_1d["Close"].rolling(20).mean().iloc[-1])
        last_close_1d = float(df_1d["Close"].iloc[-1])
        if np.isnan(ma20_1d) or ma20_1d <= 0:
            return {"passed": False}

        is_1d_ok = bool(last_close_1d >= ma20_1d * 0.96)

        # 只要兩者都無大破位（且至少一個處於強勢多頭）即通過
        passed = bool((is_15m_ok and is_1d_ok) or (last_15m["Close"] > last_15m["EMA_60"] and last_15m["EMA_60"] > last_15m["EMA_144"]))

        return {
            "passed": passed,
            "15m_trend": "15m多頭排列" if last_15m["EMA_60"] > last_15m["EMA_144"] else "15m支撐企穩",
            "1d_status": "日線MA20之上" if last_close_1d >= ma20_1d else "日線支撐區",
        }
    except Exception:
        return {"passed": False}


def analyze_1m_signal(symbol: str, name: str, macro_info: dict) -> dict | None:
    """
    【做小 - 寬鬆版】：在 1 分鐘圖上識別起爆、回踩亮綠線或均線黏合蓄勢
    """
    try:
        raw_1m = yf.download(symbol, period="2d", interval="1m", progress=False, auto_adjust=False)
        df_1m = _normalize_df(raw_1m)
        if len(df_1m) < 175:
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

        # 1. 階段二：放量起爆（寬鬆版：站上亮綠線與長期帶 + 短期多頭 + 量比 >= 1.3 + 近期布林曾收口 < 2.5%）
        if (
            price > ema60
            and price > ema144
            and ema5 > ema20
            and ema20 >= ema60 * 0.998
            and price >= bb_upper * 0.994
            and vol_ratio >= 1.3
            and min_recent_bb_width < 0.025
        ):
            signal_stage = "STAGE_2_BREAKOUT"
            signal_label = "放量起爆亮綠線 (第一買點)"
            score = min(99, int(82 + vol_ratio * 4))

        # 2. 階段三：回踩亮綠生命線（寬鬆版：中期多頭 + 回踩 EMA60 ±0.8% 內且止跌）
        elif (
            ema60 >= ema144 * 0.998
            and ema60 > 0
            and abs(price - ema60) / ema60 <= 0.008
            and price >= float(prev["Close"]) * 0.999
            and vol_ratio <= 1.6
        ):
            signal_stage = "STAGE_3_PULLBACK"
            signal_label = "回踩亮綠線低吸 (第二買點)"
            score = 87

        # 3. 階段一：均線黏合蓄勢（寬鬆版：均線離散度 <= 1.6%，布林帶寬度 <= 2.2%）
        elif ma_spread_pct <= 1.6 and bb_width <= 0.022:
            signal_stage = "STAGE_1_SQUEEZE"
            signal_label = "均線黏合蓄勢 (重點盯盤)"
            score = 81

        if not signal_stage:
            return None

        # 多頭硬止損校準：確保嚴格低於現價
        tunnel_floor = min(ema144, ema169) * 0.996
        recent_low = float(recent_30["Close"].min()) * 0.995
        raw_stop = min(tunnel_floor, recent_low)
        stop_loss = raw_stop if raw_stop < price else price * 0.985

        entry_low = min(ema60, price)
        entry_high = max(ema60, price * 1.003)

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
    except Exception:
        return None


def main():
    now_hkt = datetime.now(HKT).strftime("%Y-%m-%d %H:%M:%S HKT")
    # 預設掃描成交最活躍的前 150 檔港股通標的（約需 1.5 ~ 2.5 分鐘，避免超過 Actions 時限）
    watchlist = get_hk_connect_watchlist(max_stocks=150)
    print(f"=== 開始掃描港股通「看大做小」信號 ({now_hkt})，共 {len(watchlist)} 檔 ===")

    macro_passed_count = 0
    results = []

    for i, item in enumerate(watchlist, start=1):
        symbol = item["symbol"]
        name = item["name"]

        macro_info = check_macro_trend(symbol)
        if not macro_info.get("passed"):
            continue

        macro_passed_count += 1
        signal = analyze_1m_signal(symbol, name, macro_info)
        if signal:
            results.append(signal)
            print(f"[命中] {symbol} {name} -> {signal['stage_label']} (評分: {signal['score']})")

        # 輕微節流，避免對免費行情源請求過快
        if i % 25 == 0:
            time.sleep(0.5)

    results.sort(key=lambda x: x["score"], reverse=True)

    output_payload = {
        "updated_at": now_hkt,
        "total_scanned": len(watchlist),
        "macro_passed": macro_passed_count,
        "matched_count": len(results),
        "signals": results,
    }

    os.makedirs("data", exist_ok=True)
    with open("data/signals.json", "w", encoding="utf-8") as f:
        json.dump(output_payload, f, ensure_ascii=False, indent=2)

    print(
        f"=== 掃描完成：總掃描 {len(watchlist)} 檔 | 大週期通過 {macro_passed_count} 檔 | 最終命中 {len(results)} 檔 ==="
    )


if __name__ == "__main__":
    main()
