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
MIN_TURNOVER_20D = 20_000_000  # 2,000 萬港元

DEFAULT_UNIVERSE = [
    ("00700.HK", "騰訊控股", "軟件服務"),
    ("09988.HK", "阿里巴巴-W", "軟件服務"),
    ("03690.HK", "美團-W", "軟件服務"),
    ("01810.HK", "小米集團-W", "資訊科技器材"),
    ("01211.HK", "比亞迪股份", "汽車"),
    ("01177.HK", "中國生物製藥", "醫療保健"),
    ("06693.HK", "赤峰黃金", "黃金及貴金屬"),
    ("02015.HK", "理想汽車-W", "汽車"),
    ("09868.HK", "小鵬汽車-W", "汽車"),
    ("09866.HK", "蔚來-SW", "汽車"),
    ("00175.HK", "吉利汽車", "汽車"),
]

SECTOR_KEYWORDS = [
    ("黃金及貴金屬", ["黃金", "金礦", "紫金", "招金", "山東黃金", "赤峰", "靈寶", "GOLD"]),
    ("石油及天然氣", ["石油", "中海油", "中石油", "中石化", "燃氣", "昆侖能源", "OIL", "GAS"]),
    ("煤炭", ["煤", "神華", "兗礦", "中煤", "COAL"]),
    ("一般金屬及礦石", ["礦業", "銅業", "鋁業", "洛陽鉬業", "五礦", "贛鋒", "天齊", "鋼鐵", "MINING"]),
    ("半導體", ["半導體", "中芯", "華虹", "ASMPT", "晶片", "芯片", "SEMI"]),
    ("軟件服務", ["騰訊", "阿里", "美團", "京東", "網易", "百度", "快手", "嗶哩", "商湯", "金蝶", "金山", "攜程", "SOFTWARE", "CLOUD"]),
    ("資訊科技器材", ["小米", "聯想", "舜宇", "瑞聲", "比亞迪電子", "中興", "丘鈦", "高偉", "硬件"]),
    ("汽車", ["汽車", "比亞迪", "吉利", "理想", "小鵬", "蔚來", "長城", "零跑", "賽力斯", "AUTO", "MOTOR"]),
    ("醫療保健", ["醫", "藥", "生物", "康方", "信達", "百濟", "藥明", "石藥", "翰森", "金斯瑞", "BIO", "PHARM", "HEALTH"]),
    ("銀行", ["銀行", "匯豐", "恒生", "中銀", "建行", "工行", "農行", "招行", "郵儲", "BANK"]),
    ("保險", ["保險", "友邦", "平安", "人壽", "太保", "財險", "保誠", "INSURANCE", "AIA"]),
    ("其他金融", ["證券", "港交所", "中金", "中信", "華泰", "廣發", "銀河", "金融", "SECURITIES", "FIN"]),
    ("地產", ["地產", "置地", "物業", "長實", "新鴻基", "恒基", "華潤置地", "海外發展", "龍湖", "越秀", "PROPERTY", "LAND"]),
    ("公用事業", ["電力", "水務", "煤氣", "電能", "中電", "華潤電力", "中廣核", "龍源", "新奧", "BEIJING ENT", "POWER", "WATER", "ENERGY"]),
    ("交通設施", ["港口", "招商局港口", "中遠海運港口", "公路", "機場", "港鐵", "CHINA MER PORT", "PORT", "EXPRESSWAY"]),
    ("運輸", ["海運", "航運", "航空", "國泰", "東方海外", "中遠海控", "物流", "京東物流", "順豐", "OOIL", "SHIPPING", "AIR"]),
    ("食物及飲料", ["農夫山泉", "蒙牛", "華潤啤酒", "青島啤酒", "百威", "康師傅", "統一", "頤海", "海天", "NONGFU", "FOOD", "BEVERAGE"]),
    ("酒店、餐飲及休閒", ["海底撈", "百勝", "九毛九", "蜜雪", "古茗", "茶百道", "銀河娛樂", "金沙", "美高梅", "永利", "澳博", "新濠", "酒店"]),
    ("紡織、服裝及配飾", ["安踏", "李寧", "特步", "波司登", "申洲", "滔搏", "普拉達", "服裝"]),
    ("電訊服務", ["移動", "電信", "聯通", "鐵塔", "電訊", "TELECOM"]),
    ("建築", ["建築", "中鐵", "中交", "鐵建", "水泥", "海螺", "建材", "BLDG MAT", "CEMENT", "CONSTR"]),
    ("工業", ["重工", "機械", "機器人", "優必選", "地平線", "中車", "濰柴", "海爾", "美的", "創科", "工業", "環境", "EB ENVIRONMENT"]),
    ("零售", ["泡泡瑪特", "名創優品", "高鑫", "阿里健康", "京東健康", "老鋪黃金", "周大福", "零售"]),
    ("綜合企業", ["長和", "太古", "中信股份", "復星", "北控", "粵海"]),
]


def safe_num(val, digits: int = 3, default=None):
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
    code = symbol.replace(".HK", "").strip().lstrip("0") or "0"
    return f"{code.zfill(4)}.HK"


def infer_sector(name: str, existing_sector: str = "") -> str:
    if existing_sector and existing_sector.strip() and existing_sector.strip() != "其他":
        return existing_sector.strip()
    upper_name = str(name or "").upper()
    for sector, kws in SECTOR_KEYWORDS:
        for kw in kws:
            if kw.upper() in upper_name:
                return sector
    return "其他"


def load_existing_sector_map() -> dict[str, str]:
    if not os.path.exists(SIGNALS_FILE):
        return {}
    try:
        with open(SIGNALS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        out = {}
        for row in data.get("signals", []):
            sym = normalize_hk_symbol(row.get("symbol", ""))
            sec = str(row.get("sector") or "").strip()
            if sym and sec and sec != "其他":
                out[sym] = sec
        return out
    except Exception:
        return {}


def fetch_ggt_universe() -> list[tuple[str, str, str]]:
    try:
        df = ak.stock_hk_ggt_components_em()
        if df is None or df.empty:
            return []
        code_col = next((c for c in df.columns if str(c).strip() in ("代码", "代碼", "symbol", "股票代码")), None)
        name_col = next((c for c in df.columns if str(c).strip() in ("名称", "名稱", "name", "股票名称")), None)
        if code_col is None:
            return []
        items, seen = [], set()
        for _, row in df.iterrows():
            sym = normalize_hk_symbol(row[code_col])
            if not sym or sym in seen:
                continue
            seen.add(sym)
            raw_name = str(row[name_col]).strip() if name_col is not None else ""
            name = raw_name if raw_name and raw_name.lower() != "nan" else f"港股 {sym.replace('.HK', '')}"
            items.append((sym, name, ""))
        return items
    except Exception as e:
        print(f"自動獲取港股通成分股失敗（{e}），改用本地名單檔...")
        return []


def load_excel_universe() -> list[tuple[str, str, str]]:
    for path in (os.path.join("data", "ggt_list.xlsx"), "ggt_list.xlsx"):
        if not os.path.exists(path):
            continue
        try:
            df = pd.read_excel(path, dtype=str)
            if df is None or df.empty:
                continue
            code_col = next((c for c in df.columns if any(k in str(c) for k in ("代码", "代碼", "code", "Code", "symbol", "Symbol"))), df.columns[0])
            name_col = next((c for c in df.columns if any(k in str(c) for k in ("简称", "簡稱", "名称", "名稱", "name", "Name"))), df.columns[1] if len(df.columns) > 1 else None)
            sec_col = next((c for c in df.columns if any(k in str(c) for k in ("板塊", "板块", "行業", "行业", "sector", "Sector"))), None)

            items, seen = [], set()
            for _, row in df.iterrows():
                sym = normalize_hk_symbol(row[code_col])
                if not sym or sym in seen:
                    continue
                seen.add(sym)
                raw_name = str(row[name_col]).strip() if name_col is not None else ""
                name = raw_name if raw_name and raw_name.lower() != "nan" else f"港股 {sym.replace('.HK', '')}"
                raw_sec = str(row[sec_col]).strip() if sec_col is not None else ""
                sec = raw_sec if raw_sec and raw_sec.lower() != "nan" else ""
                items.append((sym, name, sec))
            if items:
                print(f"已載入 Excel 港股通名單 {path}：共 {len(items)} 檔")
                return items
        except Exception as e:
            print(f"讀取 {path} 失敗（{e}），改用其他名單...")
    return []


def load_existing_signals_universe() -> list[tuple[str, str, str]]:
    if not os.path.exists(SIGNALS_FILE):
        return []
    try:
        with open(SIGNALS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        items, seen = [], set()
        for row in data.get("signals", []):
            sym = normalize_hk_symbol(row.get("symbol", ""))
            if not sym or sym in seen:
                continue
            seen.add(sym)
            name = str(row.get("name") or f"港股 {sym.replace('.HK', '')}").strip()
            sec = str(row.get("sector") or "").strip()
            items.append((sym, name, sec))
        if items:
            print(f"已從現有 {SIGNALS_FILE} 載入名單備援：共 {len(items)} 檔")
            return items
    except Exception as e:
        print(f"讀取現有 {SIGNALS_FILE} 名單失敗（{e}）")
    return []


def load_universe() -> list[tuple[str, str, str]]:
    for loader in (load_excel_universe, fetch_ggt_universe):
        items = loader()
        if items:
            return items

    for path in ("hk.txt", "universe.txt", os.path.join("data", "hk.txt"), os.path.join("data", "universe.txt")):
        if os.path.exists(path):
            items, seen = [], set()
            with open(path, "r", encoding="utf-8-sig") as f:
                for line in f:
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    for tok in line.replace("\t", ",").split(","):
                        sym = normalize_hk_symbol(tok)
                        if sym and sym not in seen:
                            seen.add(sym)
                            items.append((sym, f"港股 {sym.replace('.HK', '').lstrip('0') or '0'}", ""))
            if items:
                print(f"已載入本地名單檔 {path}：共 {len(items)} 檔")
                return items

    existing = load_existing_signals_universe()
    return existing if existing else DEFAULT_UNIVERSE


def fetch_hsi_benchmark() -> dict:
    try:
        df = yf.Ticker("^HSI").history(period="6mo", interval="1d", auto_adjust=True)
        if df is not None and len(df) >= 21:
            close = pd.to_numeric(df["Close"], errors="coerce").dropna()
            ret20 = safe_num((close.iloc[-1] / close.iloc[-21] - 1.0) * 100.0, 2, 0.0) if len(close) >= 21 else 0.0
            ret60 = safe_num((close.iloc[-1] / close.iloc[-61] - 1.0) * 100.0, 2, 0.0) if len(close) >= 61 else ret20
            return {"ret20": ret20, "ret60": ret60}
    except Exception as e:
        print(f"抓取恒指基準失敗（{e}）")
    return {"ret20": None, "ret60": None}


def fetch_hk_daily(symbol: str) -> pd.DataFrame:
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
                elif low in ("open", "high", "low", "close", "volume"):
                    rename_map[col] = low
            df = df.rename(columns=rename_map)
            if "date" in df.columns:
                df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
            for col in ("open", "high", "low", "close"):
                if col not in df.columns:
                    return pd.DataFrame()
                df[col] = pd.to_numeric(df[col], errors="coerce")
            df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0) if "volume" in df.columns else 0.0
            df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
            if not df.empty:
                return df
    except Exception:
        pass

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
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0) if "volume" in df.columns else 0.0
        return df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    except Exception:
        return pd.DataFrame()


def calc_window_pullback_pct(df_slice: pd.DataFrame) -> float | None:
    if df_slice is None or df_slice.empty:
        return None
    hi = safe_num(df_slice["high"].max(), 6, None)
    lo = safe_num(df_slice["low"].min(), 6, None)
    if not hi or not lo or hi <= 0:
        return None
    return safe_num((hi - lo) / hi * 100.0, 2, None)


def analyze_symbol(symbol: str, name: str, sector_hint: str, hsi_bench: dict):
    try:
        df = fetch_hk_daily(symbol)
    except Exception:
        return None, False, "no data"

    if df.empty or len(df) < 30:
        return None, False, "no data"

    close = df["close"]
    vol = df["volume"]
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

    price = safe_num(close.iloc[-1], 3, None)
    if price is None:
        return None, False, "no data"

    prev_close = safe_num(close.iloc[-2], 6, price) if len(close) > 1 else price
    chg_pct = safe_num(((price - prev_close) / max(prev_close, 1e-9)) * 100.0, 2, 0.0)

    e5 = safe_num(e5_s.iloc[-1], 3, price)
    e10 = safe_num(e10_s.iloc[-1], 3, price)
    e20 = safe_num(e20_s.iloc[-1], 3, price)
    e20_prev = safe_num(e20_s.iloc[-2], 3, e20) if len(e20_s) > 1 else e20
    e60 = safe_num(e60_s.iloc[-1], 3, price)
    e60_20ago = safe_num(e60_s.iloc[-21], 3, e60) if len(e60_s) >= 21 else e60
    e576 = safe_num(e576_s.iloc[-1], 3, price)
    e676 = safe_num(e676_s.iloc[-1], 3, price)

    bw_now = safe_num(boll_width_s.iloc[-1], 6, 0.0)
    bw_prev3 = safe_num(boll_width_s.iloc[-4], 6, bw_now) if len(boll_width_s) >= 4 else bw_now

    macro_passed = price >= e10 * 0.90
    if not macro_passed:
        return None, False, "macro filtered"

    vegas_low = min(e576, e676)
    dist_ema60_pct = safe_num(abs(price - e60) / max(price, 1e-9) * 100.0, 2, 0.0)
    dist_vegas_pct = safe_num(abs(price - vegas_low) / max(price, 1e-9) * 100.0, 2, 0.0)

    # 1. 資金流與成交額
    vol_today = safe_num(vol.iloc[-1], 2, 0.0)
    vol_avg20 = safe_num(vol.tail(20).mean(), 2, 0.0)
    vol_avg50 = safe_num(vol.tail(50).mean(), 2, 0.0)
    vol_avg3 = safe_num(vol.tail(3).mean(), 2, 0.0)

    vol_ratio = safe_num(vol_today / vol_avg20, 2, None) if vol_avg20 > 0 else None
    vol_dry_ratio = safe_num(vol_avg3 / vol_avg50, 2, None) if vol_avg50 > 0 else None
    avg_turnover_20d = safe_num((close.tail(20) * vol.tail(20)).mean(), 0, 0.0)
    liquid_ok = bool(avg_turnover_20d >= MIN_TURNOVER_20D)

    if vol_ratio is not None and vol_ratio >= 1.8 and chg_pct > 0:
        flow_tag = "放量突破"
    elif vol_ratio is not None and vol_ratio >= 1.3:
        flow_tag = "量能放大"
    elif vol_dry_ratio is not None and vol_dry_ratio <= 0.75:
        flow_tag = "極致縮量"
    else:
        flow_tag = "量能平穩/觀望"

    # 2. RS 與趨勢模板
    ret20 = safe_num((price / close.iloc[-21] - 1.0) * 100.0, 2, None) if len(close) >= 21 else None
    ret60 = safe_num((price / close.iloc[-61] - 1.0) * 100.0, 2, None) if len(close) >= 61 else None
    rs_20d = safe_num(ret20 - hsi_bench["ret20"], 2, None) if (ret20 is not None and hsi_bench.get("ret20") is not None) else ret20
    rs_60d = safe_num(ret60 - hsi_bench["ret60"], 2, None) if (ret60 is not None and hsi_bench.get("ret60") is not None) else ret60
    trend_template_ok = bool(price >= e60 and e20 >= e60 * 0.99 and e60 >= e60_20ago * 0.995)

    # 3. 三段式 VCP (T1 -> T2 -> T3)
    n = len(df)
    t1_pct = calc_window_pullback_pct(df.iloc[max(0, n - 60):max(1, n - 30)]) if n >= 45 else None
    t2_pct = calc_window_pullback_pct(df.iloc[max(0, n - 30):max(1, n - 12)]) if n >= 25 else None
    t3_pct = calc_window_pullback_pct(df.iloc[max(0, n - 12):n]) if n >= 12 else None

    pivot_25 = safe_num(df["high"].tail(25).max(), 3, price)
    dist_pivot_pct = safe_num((pivot_25 - price) / max(pivot_25, 1e-9) * 100.0, 2, 0.0)

    is_vcp = bool(
        t1_pct is not None and t2_pct is not None and t3_pct is not None
        and t1_pct > t2_pct >= t3_pct
        and t3_pct <= 12.0
        and dist_pivot_pct <= 12.0
        and price >= e60 * 0.97
        and (vol_dry_ratio is None or vol_dry_ratio <= 1.05)
    )

    # 4. 準備爆升與階段判斷
    is_ready_breakout = bool(
        (price >= e60 * 0.985 or price >= e20 * 0.99)
        and e20 >= e20_prev * 0.998
        and bw_now >= bw_prev3 * 0.96
        and chg_pct >= -1.5
        and dist_ema60_pct <= 15.0
    )

    is_stage2 = (e5 >= e10) and (e10 >= e20) and (price >= e5 * 0.985)
    is_stage3 = dist_ema60_pct <= 5.0 or dist_vegas_pct <= 6.0

    if is_stage2:
        stage, stage_code = "階段二：放量起爆", "S2"
    elif is_stage3:
        stage, stage_code = "階段三：回踩亮燈線", "S3"
    elif price >= e60 * 0.97:
        stage, stage_code = "階段一：均線黏合蓄勢", "S1"
    else:
        stage, stage_code = "觀察中", "OBS"

    # 5. Sniper 評分 (0 - 100)
    score = 0
    if trend_template_ok:
        score += 25
    elif price >= e60:
        score += 12
    if is_ready_breakout:
        score += 20
    if is_vcp:
        score += 20
    if rs_20d is not None:
        if rs_20d >= 8:
            score += 15
        elif rs_20d >= 3:
            score += 10
        elif rs_20d > 0:
            score += 5
    if rs_60d is not None and rs_60d > 0:
        score += 8
    if vol_dry_ratio is not None and vol_dry_ratio <= 0.85:
        score += 7
    elif vol_ratio is not None and vol_ratio >= 1.3 and chg_pct > 0:
        score += 7
    if dist_pivot_pct <= 6.0:
        score += 5
    sniper_score = int(min(100, max(0, score)))

    # 6. 支撐位 S1 / S2 / S3
    sup_candidates = sorted(
        {
            safe_num(e20, 3),
            safe_num(e60, 3),
            safe_num(df["low"].tail(20).min(), 3),
            safe_num(df["low"].tail(60).min(), 3),
            safe_num(vegas_low, 3),
        },
        reverse=True,
    )
    below_price = [v for v in sup_candidates if v is not None and v <= price * 1.01]
    while len(below_price) < 3:
        below_price.append(None)
    supports = {"s1": below_price[0], "s2": below_price[1], "s3": below_price[2]}

    # 7. Headline
    tags = []
    if is_vcp:
        tags.append("VCP")
    if is_ready_breakout:
        tags.append("準備爆升")
    tag_prefix = f"【精選 {' · '.join(tags)} · {sniper_score}分】" if tags else f"【{stage_code} · {sniper_score}分】"
    headline = f"{tag_prefix} 處於均線強勢 / EMA60 ({e60}) 附近，觀察量能與均線發散。"

    # 8. K 線資料（補齊 ema20）
    tail_df = df.tail(CANDLE_LOOKBACK)
    candles = []
    for idx_i, (_, row) in enumerate(tail_df.iterrows()):
        orig_idx = len(df) - len(tail_df) + idx_i
        o_v, h_v, l_v, c_v = safe_num(row["open"], 3), safe_num(row["high"], 3), safe_num(row["low"], 3), safe_num(row["close"], 3)
        if None in (o_v, h_v, l_v, c_v):
            continue
        candles.append({
            "date": str(row["date"])[:10] if "date" in df.columns else "",
            "open": o_v,
            "high": h_v,
            "low": l_v,
            "close": c_v,
            "ema20": safe_num(e20_s.iloc[orig_idx], 3, c_v),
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
    sector = infer_sector(name, sector_hint)

    signal = {
        "symbol": symbol,
        "name": name,
        "sector": sector,
        "stage": stage,
        "stage_code": stage_code,
        "setup": "準備爆升" if is_ready_breakout else stage,
        "is_ready_breakout": is_ready_breakout,
        "is_vcp": is_vcp,
        "sniper_score": sniper_score,
        "liquid_ok": liquid_ok,
        "close": price,
        "price": price,
        "chg_pct": chg_pct,
        "ema5_1m": e5,
        "ema10_1m": e10,
        "ema20_1m": e20,
        "ema60_1m": e60,
        "ema576_1m": e576,
        "ema676_1m": e676,
        "headline": headline,
        "supports": supports,
        "vcp_info": {
            "rs_20d": rs_20d,
            "rs_60d": rs_60d,
            "trend_template_ok": trend_template_ok,
            "t1_pct": t1_pct,
            "t2_pct": t2_pct,
            "t3_pct": t3_pct,
            "dist_pivot_pct": dist_pivot_pct,
        },
        "flow": {
            "vol_ratio": vol_ratio,
            "vol_dry_ratio": vol_dry_ratio,
            "avg_turnover_20d": avg_turnover_20d,
            "flow_tag": flow_tag,
        },
        "panel_stats": {
            "time": last_date_str,
            "close": price,
            "lifeline": e60,
            "long_band": f"{e576} / {e676}",
        },
        "candles": candles,
    }
    return signal, True, "ok"


def main():
    existing_sectors = load_existing_sector_map()
    universe = load_universe()
    hsi_bench = fetch_hsi_benchmark()
    print(f"恒指基準：20日 {hsi_bench.get('ret20')}% | 60日 {hsi_bench.get('ret60')}%")

    total_scanned = len(universe)
    macro_passed = 0
    no_data_count = 0
    signals = []

    for idx, (sym, name, sec_hint) in enumerate(universe, start=1):
        if not sym:
            continue
        sec_use = sec_hint or existing_sectors.get(sym, "")
        sig, passed_macro, reason = analyze_symbol(sym, name, sec_use, hsi_bench)
        if reason == "no data":
            no_data_count += 1
        if passed_macro:
            macro_passed += 1
        if sig is not None:
            signals.append(sig)

        if idx % 50 == 0 or idx == total_scanned:
            print(f"進度 {idx}/{total_scanned} | 宏觀通過：{macro_passed} | 命中：{len(signals)} | 無資料：{no_data_count}")

        time.sleep(SLEEP_BETWEEN_STOCKS)

    if len(signals) == 0 and os.path.exists(SIGNALS_FILE):
        print("本次命中 0 檔，為避免覆蓋現有有效 signals.json，已保留原有檔案。")
        return

    signals.sort(key=lambda x: (x.get("sniper_score", 0), x.get("chg_pct", 0)), reverse=True)

    now_hkt = datetime.now(ZoneInfo("Asia/Hong_Kong")).strftime("%Y-%m-%d %H:%M:%S HKT")
    output = {
        "updated_at": now_hkt,
        "total_scanned": total_scanned,
        "macro_passed": macro_passed,
        "matched_count": len(signals),
        "hsi_benchmark": hsi_bench,
        "signals": signals,
    }

    os.makedirs(os.path.dirname(SIGNALS_FILE), exist_ok=True)
    with open(SIGNALS_FILE, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2, allow_nan=False)

    print(f"完成掃描：共 {total_scanned} 檔，宏觀通過 {macro_passed} 檔，命中 {len(signals)} 檔。")


if __name__ == "__main__":
    main()
