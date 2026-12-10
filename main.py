import os
import requests
import pandas as pd
import akshare as ak
import yfinance as yf
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==========================================
# 1. 通用 yfinance 抓取函式（金價、美元、美債息、礦股、期權波動率）
# ==========================================
def fetch_yf_series(ticker, period="1y"):
    df = yf.download(ticker, period=period, interval="1d", auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.reset_index()
    date_col = "Date" if "Date" in df.columns else df.columns[0]

    out = pd.DataFrame()
    out["Date"] = pd.to_datetime(df[date_col]).dt.tz_localize(None)
    out["Close"] = pd.to_numeric(df["Close"], errors="coerce")
    out = out.dropna().sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    out["Pct_Chg"] = out["Close"].pct_change() * 100
    out["MA20"] = out["Close"].rolling(20).mean()
    return out

def fetch_gdx_gld_ratio(period="1y"):
    gdx = fetch_yf_series("GDX", period)[["Date", "Close"]].rename(columns={"Close": "GDX"})
    gld = fetch_yf_series("GLD", period)[["Date", "Close"]].rename(columns={"Close": "GLD"})
    out = pd.merge(gdx, gld, on="Date", how="inner").sort_values("Date").reset_index(drop=True)
    out["Ratio"] = out["GDX"] / out["GLD"]
    out["MA20"] = out["Ratio"].rolling(20).mean()
    return out

# ==========================================
# 2. 抓取 SPDR GLD 每日實物持倉 (akshare)
# ==========================================
def fetch_gld_akshare(days=250):
    df = ak.fund_gold_etf_holding_js()

    date_col = next(c for c in df.columns if "日期" in str(c) or "date" in str(c).lower())
    tonnes_col = next(c for c in df.columns if any(k in str(c) for k in ["总库存", "總庫存", "持仓", "持倉", "吨", "tonnes"]))

    out = pd.DataFrame()
    out["Date"] = pd.to_datetime(df[date_col], errors="coerce")
    out["GLD_Tonnes"] = pd.to_numeric(
        df[tonnes_col].astype(str).str.replace(",", "").str.strip(),
        errors="coerce"
    )
    out = out.dropna().sort_values("Date").drop_duplicates("Date").reset_index(drop=True)
    out["GLD_Daily_Chg"] = out["GLD_Tonnes"].diff().round(2)
    out["GLD_5D_Chg"] = out["GLD_Tonnes"].diff(5).round(2)
    return out.tail(days).reset_index(drop=True)

# ==========================================
# 3. 抓取 CFTC COMEX 黃金「期貨 + 期權合併」COT 報告 (kh3c-gbw2)
# ==========================================
def fetch_cftc_gold_cot_combined(weeks=52):
    # kh3c-gbw2 為 Disaggregated Futures and Options Combined（期貨＋期權合併）
    url = "https://publicreporting.cftc.gov/resource/kh3c-gbw2.json"
    params = {
        "$where": "cftc_contract_market_code='088691'",  # COMEX Gold
        "$order": "report_date_as_yyyy_mm_dd DESC",
        "$limit": weeks
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    df = pd.DataFrame(resp.json())

    out = pd.DataFrame()
    out["Date"] = pd.to_datetime(df["report_date_as_yyyy_mm_dd"])
    out["MM_Long"] = pd.to_numeric(df["m_money_positions_long_all"], errors="coerce")
    out["MM_Short"] = pd.to_numeric(df["m_money_positions_short_all"], errors="coerce")
    out["Open_Interest"] = pd.to_numeric(df["open_interest_all"], errors="coerce")

    out = out.sort_values("Date").reset_index(drop=True)
    out["MM_Net"] = out["MM_Long"] - out["MM_Short"]
    out["MM_WoW_Chg"] = out["MM_Net"].diff()
    out["MM_Long_WoW"] = out["MM_Long"].diff()
    out["MM_Short_WoW"] = out["MM_Short"].diff()
    out["Long_Short_Ratio"] = (out["MM_Long"] / out["MM_Short"].replace(0, pd.NA)).round(2)
    out["OI_WoW_Chg"] = out["Open_Interest"].diff()
    return out

# ==========================================
# 4. 各國央行黃金增減數據（來源：IMF / WGC / 人行）
# ==========================================
CB_LAST_UPDATED = "2026-12（統計至 2026 Q3–11 月）"
CB_GLOBAL_NET_12M = 332.0

CB_DATA = [
    {"country": "波蘭 (Poland)", "change_t": 159.0, "total_t": 700.0, "note": "全球最大買家，已達 700 噸目標"},
    {"country": "中國 (China)", "change_t": 129.0, "total_t": 2455.3, "note": "連續 25 個月增持，躍居全球第三"},
    {"country": "哈薩克 (Kazakhstan)", "change_t": 57.5, "total_t": 382.0, "note": "近一年大買，但 10 月單月微減 6 噸"},
    {"country": "捷克 (Czechia)", "change_t": 20.8, "total_t": 90.0, "note": "穩定推進外匯儲備多元化"},
    {"country": "巴西 (Brazil)", "change_t": 11.3, "total_t": 172.0, "note": "拉美主要增持國"},
    {"country": "印尼 (Indonesia)", "change_t": 6.7, "total_t": 87.1, "note": "東南亞溫和增持"},
    {"country": "新加坡 (Singapore)", "change_t": -1.1, "total_t": 204.0, "note": "小幅調節"},
    {"country": "德國 (Germany)", "change_t": -1.2, "total_t": 3349.1, "note": "鑄幣用途微幅變動（全球第二大）"},
    {"country": "保加利亞 (Bulgaria)", "change_t": -1.9, "total_t": 41.0, "note": "小幅減持"},
    {"country": "土耳其 (Turkiye)", "change_t": -2.9, "total_t": 797.0, "note": "高檔區間小幅調節"},
    {"country": "俄羅斯 (Russia)", "change_t": -71.5, "total_t": 2255.0, "note": "近一年最大減持國"},
]

# ==========================================
# 5. 計算 0–5 分環境評分、空倉與期權波動率評論
# ==========================================
def build_analysis(price_df, dxy_df, tnx_df, gvz_df, ratio_df, gld_df, cot_df):
    px = price_df.iloc[-1]
    dxy = dxy_df.iloc[-1]
    tnx = tnx_df.iloc[-1]
    gvz = gvz_df.iloc[-1]
    rat = ratio_df.iloc[-1]
    gld = gld_df.iloc[-1]
    cot = cot_df.iloc[-1]

    gold_px = px["Close"]
    gold_ma20 = px["MA20"] if pd.notna(px["MA20"]) else gold_px
    gold_pct = px["Pct_Chg"] if pd.notna(px["Pct_Chg"]) else 0.0

    dxy_val = dxy["Close"]
    dxy_ma20 = dxy["MA20"] if pd.notna(dxy["MA20"]) else dxy_val

    tnx_val = tnx["Close"]
    tnx_ma20 = tnx["MA20"] if pd.notna(tnx["MA20"]) else tnx_val

    gvz_val = gvz["Close"]
    gvz_ma20 = gvz["MA20"] if pd.notna(gvz["MA20"]) else gvz_val
    gvz_pct = gvz["Pct_Chg"] if pd.notna(gvz["Pct_Chg"]) else 0.0
    gvz_pct_rank = (gvz_df["Close"] <= gvz_val).mean() * 100

    rat_val = rat["Ratio"]
    rat_ma20 = rat["MA20"] if pd.notna(rat["MA20"]) else rat_val

    gld_tonnes = gld["GLD_Tonnes"]
    gld_1d = gld["GLD_Daily_Chg"] if pd.notna(gld["GLD_Daily_Chg"]) else 0.0
    gld_5d = gld["GLD_5D_Chg"] if pd.notna(gld["GLD_5D_Chg"]) else 0.0

    mm_long = cot["MM_Long"]
    mm_short = cot["MM_Short"]
    mm_net = cot["MM_Net"]
    mm_wow = cot["MM_WoW_Chg"] if pd.notna(cot["MM_WoW_Chg"]) else 0.0
    mm_short_wow = cot["MM_Short_WoW"] if pd.notna(cot["MM_Short_WoW"]) else 0.0
    ls_ratio = cot["Long_Short_Ratio"] if pd.notna(cot["Long_Short_Ratio"]) else 0.0
    oi_total = cot["Open_Interest"]
    oi_wow = cot["OI_WoW_Chg"] if pd.notna(cot["OI_WoW_Chg"]) else 0.0
    short_pct_rank = (cot_df["MM_Short"] <= mm_short).mean() * 100

    # --- 0–5 分環境評分 ---
    checks = [
        {"name": "金價趨勢", "passed": bool(gold_px >= gold_ma20), "desc": f"GC=F ${gold_px:,.1f} {'≥' if gold_px >= gold_ma20 else '<'} 20MA ${gold_ma20:,.1f}"},
        {"name": "美元順風", "passed": bool(dxy_val <= dxy_ma20), "desc": f"DXY {dxy_val:.2f} {'≤' if dxy_val <= dxy_ma20 else '>'} 20MA {dxy_ma20:.2f}"},
        {"name": "美債息順風", "passed": bool(tnx_val <= tnx_ma20), "desc": f"10Y {tnx_val:.2f}% {'≤' if tnx_val <= tnx_ma20 else '>'} 20MA {tnx_ma20:.2f}%"},
        {"name": "實物資金", "passed": bool(gld_5d >= 0), "desc": f"GLD 近 5 日 {gld_5d:+.2f} 噸"},
        {"name": "礦股領先", "passed": bool(rat_val >= rat_ma20), "desc": f"GDX/GLD {rat_val:.4f} {'≥' if rat_val >= rat_ma20 else '<'} 20MA {rat_ma20:.4f}"},
    ]
    score = sum(1 for c in checks if c["passed"])

    if score >= 4:
        signal_label, signal_color = "綠燈：順風偏多", "#26A69A"
    elif score == 3:
        signal_label, signal_color = "黃燈：中性震盪", "#FFB300"
    else:
        signal_label, signal_color = "紅燈：逆風保守", "#EF5350"

    # --- 期現籌碼評論 ---
    if gld_5d >= 0 and mm_wow >= 0:
        regime_tag, tag_color = "期現同步加倉（多頭共振）", "#26A69A"
        summary = f"目前環境評分 {score}/5（{signal_label}）。實物 ETF 與期貨＋期權管理基金同步增倉，資金方向一致，屬於健康推升格局。"
    elif gld_5d >= 0 and mm_wow < 0:
        regime_tag, tag_color = "衍生品減倉、實物低接（籌碼分化）", "#FFB300"
        summary = f"目前環境評分 {score}/5（{signal_label}）。期貨＋期權投機資金主動降溫減倉，但實物 ETF 近 5 日錄得淨流入，顯示回調區間具備承接力道。"
    elif gld_5d < 0 and mm_wow >= 0:
        regime_tag, tag_color = "衍生品獨強、實物未跟進（過熱警戒）", "#FF7043"
        summary = f"目前環境評分 {score}/5（{signal_label}）。近期動能主要由期貨與期權槓桿資金推動，實物 ETF 反呈流出，需留意短線擁擠度過高引發的回吐。"
    else:
        regime_tag, tag_color = "期現同步減倉（資金撤離）", "#EF5350"
        summary = f"目前環境評分 {score}/5（{signal_label}）。實物 ETF 與期貨＋期權管理基金同步縮減多頭部位，短線走勢易受壓制。"

    if mm_wow < 0 and oi_wow < 0:
        cot_detail = f"期貨＋期權管理基金淨多頭單週減少 {abs(mm_wow):,.0f} 口，且總未平倉量同步收縮 {abs(oi_wow):,.0f} 口，偏向「多頭獲利了結／防禦性去槓桿」，而非空頭大舉壓盤。"
    elif mm_wow < 0 and oi_wow >= 0:
        cot_detail = f"期貨＋期權管理基金淨多頭單週減少 {abs(mm_wow):,.0f} 口，但總未平倉量逆勢增加 {oi_wow:,.0f} 口，需留意新空單進場施壓的風險。"
    elif mm_wow >= 0 and oi_wow >= 0:
        cot_detail = f"期貨＋期權管理基金淨多頭單週增加 {mm_wow:,.0f} 口，配合總未平倉量擴張 {oi_wow:,.0f} 口，顯示有實質新多頭資金進場佈局。"
    else:
        cot_detail = f"期貨＋期權管理基金淨多頭單週增加 {mm_wow:,.0f} 口，但總未平倉量縮減 {abs(oi_wow):,.0f} 口，多頭回升主要由「空頭回補」所帶動。"

    # --- 空倉警訊評論 ---
    if short_pct_rank >= 75:
        short_level = f"處於近一年高位（{short_pct_rank:.0f}% 百分位），空頭部位擁擠，若金價轉強易觸發軋空回補"
    elif short_pct_rank <= 25:
        short_level = f"處於近一年低位（{short_pct_rank:.0f}% 百分位），對沖基金做空意願極低"
    else:
        short_level = f"處於近一年中位區間（{short_pct_rank:.0f}% 百分位）"

    short_action = f"單週增加 {mm_short_wow:,.0f} 口（空壓微升）" if mm_short_wow > 0 else f"單週減少 {abs(mm_short_wow):,.0f} 口（空頭回補）"
    short_detail = f"期貨＋期權總空單為 {int(mm_short):,} 口（{short_action}），多空比 {ls_ratio:.2f} 倍；目前空倉水位{short_level}。"

    # --- 期權波動率 (^GVZ) 評論 ---
    if gvz_pct_rank >= 75:
        gvz_state = f"處於近一年高檔（{gvz_pct_rank:.0f}% 百分位），期權市場避險定價升溫，短線振幅易擴大"
    elif gvz_pct_rank <= 25:
        gvz_state = f"處於近一年低檔（{gvz_pct_rank:.0f}% 百分位），期權市場情緒平穩，留意變盤突破"
    else:
        gvz_state = f"處於近一年常態區間（{gvz_pct_rank:.0f}% 百分位）"
    options_detail = f"黃金期權波動率指數 (^GVZ) 報 {gvz_val:.2f}（20MA {gvz_ma20:.2f}），{gvz_state}。"

    gld_date = gld["Date"].strftime("%Y-%m-%d")
    cot_date = cot["Date"].strftime("%Y-%m-%d")
    px_date = px["Date"].strftime("%Y-%m-%d")
    gld_trend = "淨流入" if gld_5d >= 0 else "淨流出"

    return {
        "score": score, "checks": checks,
        "signal_label": signal_label, "signal_color": signal_color,
        "regime_tag": regime_tag, "tag_color": tag_color, "summary": summary,
        "gld_detail": f"截至 {gld_date}，SPDR GLD 總持倉 {gld_tonnes:,.2f} 公噸（單日 {gld_1d:+.2f} 噸，近 5 日累計{gld_trend} {abs(gld_5d):.2f} 噸）。",
        "cot_detail": f"截至 {cot_date}，{cot_detail}",
        "short_detail": short_detail,
        "options_detail": options_detail,
        "cb_detail": f"據 IMF 與世界黃金協會統計，近 12 個月全球央行淨增持 {CB_GLOBAL_NET_12M:+.0f} 公噸；以波蘭（+159 噸）與中國（連增 25 個月）為主力買盤，俄羅斯（-71.5 噸）為主要賣方。",
        "gold_px": gold_px, "gold_pct": gold_pct, "gold_ma20": gold_ma20, "px_date": px_date,
        "dxy_val": dxy_val, "tnx_val": tnx_val, "gvz_val": gvz_val, "gvz_ma20": gvz_ma20, "gvz_pct": gvz_pct, "rat_val": rat_val,
        "gld_tonnes": gld_tonnes, "gld_1d": gld_1d, "gld_5d": gld_5d, "gld_date": gld_date,
        "mm_long": mm_long, "mm_short": mm_short, "mm_short_wow": mm_short_wow, "ls_ratio": ls_ratio,
        "mm_net": mm_net, "mm_wow": mm_wow, "oi_total": oi_total, "oi_wow": oi_wow, "cot_date": cot_date,
    }

# ==========================================
# 6. 抓取所有數據
# ==========================================
price_df = fetch_yf_series("GC=F", period="1y")
dxy_df = fetch_yf_series("DX-Y.NYB", period="1y")
tnx_df = fetch_yf_series("^TNX", period="1y")
gvz_df = fetch_yf_series("^GVZ", period="1y")
ratio_df = fetch_gdx_gld_ratio(period="1y")
gld_df = fetch_gld_akshare(days=250)
cot_df = fetch_cftc_gold_cot_combined(weeks=52)

info = build_analysis(price_df, dxy_df, tnx_df, gvz_df, ratio_df, gld_df, cot_df)

start_date = max(price_df["Date"].min(), gld_df["Date"].min(), cot_df["Date"].min())
px_plot = price_df[price_df["Date"] >= start_date]
dxy_plot = dxy_df[dxy_df["Date"] >= start_date]
tnx_plot = tnx_df[tnx_df["Date"] >= start_date]
gvz_plot = gvz_df[gvz_df["Date"] >= start_date]
rat_plot = ratio_df[ratio_df["Date"] >= start_date]
gld_plot = gld_df[gld_df["Date"] >= start_date]
cot_plot = cot_df[cot_df["Date"] >= start_date]

# ==========================================
# 7. 圖表一：金價 + GLD / CFTC（期貨＋期權合併）四層互動圖
# ==========================================
fig = make_subplots(
    rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.05,
    row_heights=[0.32, 0.34, 0.17, 0.17],
    specs=[[{"secondary_y": False}], [{"secondary_y": True}], [{"secondary_y": False}], [{"secondary_y": False}]],
    subplot_titles=(
        f"COMEX 黃金期貨 (GC=F) 收盤價：${info['gold_px']:,.1f}（20MA：${info['gold_ma20']:,.1f}）",
        f"SPDR GLD 總持倉 ({info['gld_tonnes']:,.2f} 噸) vs CFTC 期貨＋期權淨多頭 ({int(info['mm_net']):,} 口)",
        "SPDR GLD 每日持倉增減（公噸）",
        "CFTC 期貨＋期權管理基金每週淨倉位變化（口）"
    )
)

fig.add_trace(go.Scatter(x=px_plot["Date"], y=px_plot["Close"], name="COMEX 金價 (GC=F)", mode="lines", line=dict(color="#F8FAFC", width=2.2), hovertemplate="GC=F: $%{y:,.1f}<extra></extra>"), row=1, col=1)
fig.add_trace(go.Scatter(x=px_plot["Date"], y=px_plot["MA20"], name="金價 20MA", mode="lines", line=dict(color="#FF9800", width=1.4, dash="dot"), hovertemplate="20MA: $%{y:,.1f}<extra></extra>"), row=1, col=1)
fig.add_trace(go.Scatter(x=gld_plot["Date"], y=gld_plot["GLD_Tonnes"], name="SPDR GLD (噸)", mode="lines", line=dict(color="#D4AF37", width=2.5), hovertemplate="GLD: %{y:.2f} 噸<extra></extra>"), row=2, col=1, secondary_y=False)
fig.add_trace(go.Scatter(x=cot_plot["Date"], y=cot_plot["MM_Net"], name="COT 期貨＋期權淨多頭", mode="lines+markers", line=dict(color="#29B6F6", width=2), marker=dict(size=5), hovertemplate="COT 淨多頭: %{y:,.0f} 口<extra></extra>"), row=2, col=1, secondary_y=True)

gld_colors = ["#26A69A" if x >= 0 else "#EF5350" for x in gld_plot["GLD_Daily_Chg"].fillna(0)]
fig.add_trace(go.Bar(x=gld_plot["Date"], y=gld_plot["GLD_Daily_Chg"], name="GLD 單日增減", marker_color=gld_colors, hovertemplate="GLD 單日: %{y:+.2f} 噸<extra></extra>"), row=3, col=1)

cot_colors = ["#26A69A" if x >= 0 else "#EF5350" for x in cot_plot["MM_WoW_Chg"].fillna(0)]
fig.add_trace(go.Bar(x=cot_plot["Date"], y=cot_plot["MM_WoW_Chg"], name="COT 週變化", marker_color=cot_colors, hovertemplate="COT 週變化: %{y:+,.0f} 口<extra></extra>"), row=4, col=1)

fig.update_layout(
    template="plotly_dark", paper_bgcolor="#121417", plot_bgcolor="#121417",
    height=940, hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=60, r=60, t=55, b=40)
)
fig.update_xaxes(
    rangeselector=dict(
        buttons=[
            dict(count=1, label="1個月", step="month", stepmode="backward"),
            dict(count=3, label="3個月", step="month", stepmode="backward"),
            dict(count=6, label="6個月", step="month", stepmode="backward"),
            dict(step="all", label="全部")
        ],
        bgcolor="#1E2329", activecolor="#D4AF37", font=dict(color="white")
    ),
    row=1, col=1
)
fig.update_yaxes(title_text="金價 (USD)", color="#F8FAFC", row=1, col=1)
fig.update_yaxes(title_text="GLD (公噸)", color="#D4AF37", row=2, col=1, secondary_y=False)
fig.update_yaxes(title_text="COT 淨多頭 (口)", color="#29B6F6", row=2, col=1, secondary_y=True)
fig.update_yaxes(title_text="單日增減 (噸)", row=3, col=1)
fig.update_yaxes(title_text="週變化 (口)", row=4, col=1)

chart_html = fig.to_html(full_html=False, include_plotlyjs="cdn")

# ==========================================
# 8. 圖表二：期貨＋期權多單 vs 空單拆解與空倉週變化
# ==========================================
short_fig = make_subplots(
    rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.10,
    row_heights=[0.62, 0.38],
    specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
    subplot_titles=(
        f"CFTC 期貨＋期權多空拆解：多單 ({int(info['mm_long']):,} 口) vs 空單 ({int(info['mm_short']):,} 口) ｜ 多空比 {info['ls_ratio']:.2f}x",
        "管理基金空單每週增減（紅柱＝空單增加施壓，綠柱＝空單減少回補）"
    )
)

short_fig.add_trace(go.Scatter(x=cot_plot["Date"], y=cot_plot["MM_Long"], name="管理基金多單 (Long)", mode="lines", line=dict(color="#26A69A", width=2.2), hovertemplate="多單: %{y:,.0f} 口<extra></extra>"), row=1, col=1, secondary_y=False)
short_fig.add_trace(go.Scatter(x=cot_plot["Date"], y=cot_plot["MM_Short"], name="管理基金空單 (Short)", mode="lines+markers", line=dict(color="#EF5350", width=2.2), marker=dict(size=4), fill="tozeroy", fillcolor="rgba(239, 83, 80, 0.12)", hovertemplate="空單: %{y:,.0f} 口<extra></extra>"), row=1, col=1, secondary_y=False)
short_fig.add_trace(go.Scatter(x=cot_plot["Date"], y=cot_plot["Long_Short_Ratio"], name="多空比 (L/S)", mode="lines", line=dict(color="#FFB300", width=1.6, dash="dot"), hovertemplate="多空比: %{y:.2f}x<extra></extra>"), row=1, col=1, secondary_y=True)

short_bar_colors = ["#EF5350" if x > 0 else "#26A69A" for x in cot_plot["MM_Short_WoW"].fillna(0)]
short_fig.add_trace(go.Bar(x=cot_plot["Date"], y=cot_plot["MM_Short_WoW"], name="空單週變化 (口)", marker_color=short_bar_colors, hovertemplate="空單週變化: %{y:+,.0f} 口<extra></extra>"), row=2, col=1)

short_fig.update_layout(
    template="plotly_dark", paper_bgcolor="#121417", plot_bgcolor="#121417",
    height=540, hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
    margin=dict(l=60, r=60, t=55, b=40)
)
short_fig.update_yaxes(title_text="合約口數", row=1, col=1, secondary_y=False)
short_fig.update_yaxes(title_text="多空比 (倍)", color="#FFB300", row=1, col=1, secondary_y=True)
short_fig.update_yaxes(title_text="空單週變化 (口)", row=2, col=1)

short_chart_html = short_fig.to_html(full_html=False, include_plotlyjs=False)

# ==========================================
# 9. 圖表三：宏觀定價錨 (DXY/^TNX)、期權波動率 (^GVZ) 與領先比率 (GDX/GLD)
# ==========================================
macro_fig = make_subplots(
    rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.08,
    row_heights=[0.36, 0.32, 0.32],
    specs=[[{"secondary_y": True}], [{"secondary_y": False}], [{"secondary_y": False}]],
    subplot_titles=(
        f"宏觀定價錨：美元指數 DXY ({info['dxy_val']:.2f}) vs 美國 10 年債息 ({info['tnx_val']:.2f}%)",
        f"期權情緒指標：CBOE 黃金波動率指數 ^GVZ ({info['gvz_val']:.2f}) 與 20MA ({info['gvz_ma20']:.2f})",
        f"領先比率：金礦股相對金價 GDX / GLD ({info['rat_val']:.4f}) 與 20MA"
    )
)

macro_fig.add_trace(go.Scatter(x=dxy_plot["Date"], y=dxy_plot["Close"], name="美元指數 (DXY)", mode="lines", line=dict(color="#AB47BC", width=2), hovertemplate="DXY: %{y:.2f}<extra></extra>"), row=1, col=1, secondary_y=False)
macro_fig.add_trace(go.Scatter(x=tnx_plot["Date"], y=tnx_plot["Close"], name="10年美債息 (^TNX)", mode="lines", line=dict(color="#EF5350", width=2), hovertemplate="10Y Yield: %{y:.2f}%<extra></extra>"), row=1, col=1, secondary_y=True)

macro_fig.add_trace(go.Scatter(x=gvz_plot["Date"], y=gvz_plot["Close"], name="黃金期權波動率 (^GVZ)", mode="lines", line=dict(color="#29B6F6", width=2.2), fill="tozeroy", fillcolor="rgba(41, 182, 246, 0.10)", hovertemplate="^GVZ: %{y:.2f}<extra></extra>"), row=2, col=1)
macro_fig.add_trace(go.Scatter(x=gvz_plot["Date"], y=gvz_plot["MA20"], name="GVZ 20MA", mode="lines", line=dict(color="#FF9800", width=1.4, dash="dot"), hovertemplate="GVZ 20MA: %{y:.2f}<extra></extra>"), row=2, col=1)

macro_fig.add_trace(go.Scatter(x=rat_plot["Date"], y=rat_plot["Ratio"], name="GDX / GLD 比率", mode="lines", line=dict(color="#26A69A", width=2.2), hovertemplate="GDX/GLD: %{y:.4f}<extra></extra>"), row=3, col=1)
macro_fig.add_trace(go.Scatter(x=rat_plot["Date"], y=rat_plot["MA20"], name="比率 20MA", mode="lines", line=dict(color="#FF9800", width=1.4, dash="dot"), hovertemplate="20MA: %{y:.4f}<extra></extra>"), row=3, col=1)

macro_fig.update_layout(
    template="plotly_dark", paper_bgcolor="#121417", plot_bgcolor="#121417",
    height=760, hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=60, r=60, t=55, b=40)
)
macro_fig.update_yaxes(title_text="DXY", color="#AB47BC", row=1, col=1, secondary_y=False)
macro_fig.update_yaxes(title_text="10Y 殖利率 (%)", color="#EF5350", row=1, col=1, secondary_y=True)
macro_fig.update_yaxes(title_text="^GVZ", color="#29B6F6", row=2, col=1)
macro_fig.update_yaxes(title_text="GDX / GLD", color="#26A69A", row=3, col=1)

macro_chart_html = macro_fig.to_html(full_html=False, include_plotlyjs=False)

# ==========================================
# 10. 圖表四：各國央行近 12 個月黃金淨增減排行
# ==========================================
cb_df = pd.DataFrame(CB_DATA).sort_values("change_t", ascending=True)
cb_colors = ["#26A69A" if x >= 0 else "#EF5350" for x in cb_df["change_t"]]

cb_fig = go.Figure(
    go.Bar(
        x=cb_df["change_t"], y=cb_df["country"], orientation="h",
        marker_color=cb_colors, text=[f"{x:+.1f} 噸" for x in cb_df["change_t"]],
        textposition="outside", customdata=cb_df[["total_t", "note"]],
        hovertemplate="<b>%{y}</b><br>近 12 個月變動：%{x:+.1f} 噸<br>目前總儲備：%{customdata[0]:,.1f} 噸<br>備註：%{customdata[1]}<extra></extra>"
    )
)
cb_fig.update_layout(
    title=dict(text=f"主要國家央行近 12 個月黃金淨增減（公噸）｜更新：{CB_LAST_UPDATED}", font=dict(size=16, color="#EAECEF")),
    template="plotly_dark", paper_bgcolor="#121417", plot_bgcolor="#121417",
    height=460, xaxis=dict(title="淨增減（公噸）", zeroline=True, zerolinecolor="#848E9C", range=[-100, 195]),
    yaxis=dict(title=""), margin=dict(l=150, r=60, t=55, b=45)
)
cb_chart_html = cb_fig.to_html(full_html=False, include_plotlyjs=False)

# ==========================================
# 11. 組合完整 HTML 網頁
# ==========================================
def val_color(v):
    return "#26A69A" if v >= 0 else "#EF5350"

def short_chg_color(v):
    return "#EF5350" if v > 0 else "#26A69A"

checks_html = ""
for c in info["checks"]:
    c_col = "#26A69A" if c["passed"] else "#EF5350"
    status_txt = "順風 (+1)" if c["passed"] else "逆風 (0)"
    checks_html += f"""
    <div class="check-item">
      <div class="check-top">
        <span style="color:{c_col}; font-weight:700;">● {c['name']}</span>
        <span style="color:{c_col}; font-size:12px;">{status_txt}</span>
      </div>
      <div class="check-desc">{c['desc']}</div>
    </div>
    """

html_content = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>黃金全景監控儀表板（期貨＋期權＋沽空）</title>
  <style>
    body {{
      margin: 0; padding: 20px; background-color: #0B0E11; color: #EAECEF;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans TC", sans-serif;
    }}
    .container {{ max-width: 1280px; margin: 0 auto; }}
    .header {{
      display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap;
      margin-bottom: 18px; border-bottom: 1px solid #2B3139; padding-bottom: 12px;
    }}
    .header h1 {{ margin: 0; font-size: 23px; color: #D4AF37; }}
    .update-time {{ font-size: 13px; color: #848E9C; }}
    .score-panel {{
      background: #161A1E; border: 1px solid {info['signal_color']}66;
      border-radius: 8px; padding: 16px 20px; margin-bottom: 18px;
    }}
    .score-header {{
      display: flex; align-items: center; justify-content: space-between; flex-wrap: wrap; gap: 12px;
      margin-bottom: 14px;
    }}
    .score-title {{ font-size: 18px; font-weight: 700; display: flex; align-items: center; gap: 12px; }}
    .score-num {{ font-size: 28px; color: {info['signal_color']}; }}
    .signal-pill {{
      background: {info['signal_color']}22; color: {info['signal_color']};
      border: 1px solid {info['signal_color']}; padding: 4px 12px;
      border-radius: 999px; font-size: 14px; font-weight: 700;
    }}
    .checks-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 10px;
    }}
    .check-item {{
      background: #0F1317; border: 1px solid #2B3139; border-radius: 6px; padding: 10px 12px;
    }}
    .check-top {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; font-size: 14px; }}
    .check-desc {{ font-size: 12.5px; color: #94A3B8; }}
    .kpi-grid {{
      display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 14px; margin-bottom: 18px;
    }}
    .kpi-card {{ background: #161A1E; border: 1px solid #2B3139; border-radius: 8px; padding: 14px 16px; }}
    .kpi-label {{ font-size: 13px; color: #848E9C; margin-bottom: 6px; }}
    .kpi-value {{ font-size: 21px; font-weight: 700; }}
    .kpi-sub {{ font-size: 13px; margin-top: 4px; }}
    .commentary-box {{
      background: #161A1E; border-left: 4px solid {info['tag_color']};
      border-radius: 6px; padding: 16px 20px; margin-bottom: 20px; line-height: 1.65;
    }}
    .commentary-header {{ display: flex; align-items: center; gap: 10px; margin-bottom: 10px; flex-wrap: wrap; }}
    .commentary-title {{ font-size: 17px; font-weight: 700; margin: 0; }}
    .badge {{
      background: {info['tag_color']}22; color: {info['tag_color']};
      border: 1px solid {info['tag_color']}; padding: 2px 10px;
      border-radius: 999px; font-size: 13px; font-weight: 600;
    }}
    .commentary-box ul {{ margin: 8px 0 0 0; padding-left: 20px; color: #CBD5E1; font-size: 14.5px; }}
    .commentary-box li {{ margin-bottom: 6px; }}
    .chart-card {{ background: #121417; border: 1px solid #2B3139; border-radius: 8px; padding: 12px; margin-bottom: 20px; }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1>黃金全景監控儀表板（期貨＋期權＋沽空＋宏觀＋央行）</h1>
      <div class="update-time">金價：{info['px_date']} ｜ GLD：{info['gld_date']} ｜ COT(期貨+期權)：{info['cot_date']}</div>
    </div>

    <div class="score-panel">
      <div class="score-header">
        <div class="score-title">
          <span>黃金環境綜合評分</span>
          <span class="score-num">{info['score']} / 5</span>
        </div>
        <span class="signal-pill">{info['signal_label']}</span>
      </div>
      <div class="checks-grid">
        {checks_html}
      </div>
    </div>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">COMEX 黃金期貨 (GC=F)</div>
        <div class="kpi-value" style="color: #F8FAFC;">${info['gold_px']:,.1f}</div>
        <div class="kpi-sub" style="color: {val_color(info['gold_pct'])};">單日 {info['gold_pct']:+.2f}% ｜ 20MA ${info['gold_ma20']:,.1f}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">SPDR GLD 總持倉</div>
        <div class="kpi-value" style="color: #D4AF37;">{info['gld_tonnes']:,.2f} 噸</div>
        <div class="kpi-sub" style="color: {val_color(info['gld_1d'])};">單日 {info['gld_1d']:+.2f} 噸 ｜ 5日 {info['gld_5d']:+.2f} 噸</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">COT 期貨＋期權淨多頭</div>
        <div class="kpi-value" style="color: #29B6F6;">{int(info['mm_net']):,} 口</div>
        <div class="kpi-sub" style="color: {val_color(info['mm_wow'])};">單週 {int(info['mm_wow']):+,} 口</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">COT 期貨＋期權總空單</div>
        <div class="kpi-value" style="color: #EF5350;">{int(info['mm_short']):,} 口</div>
        <div class="kpi-sub" style="color: {short_chg_color(info['mm_short_wow'])};">單週 {int(info['mm_short_wow']):+,} 口 ｜ 多空比 {info['ls_ratio']:.2f}x</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">黃金期權波動率 (^GVZ)</div>
        <div class="kpi-value" style="color: #29B6F6;">{info['gvz_val']:.2f}</div>
        <div class="kpi-sub" style="color: #848E9C;">單日 {info['gvz_pct']:+.2f}% ｜ 20MA {info['gvz_ma20']:.2f}</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">全球央行近 12 個月淨購金</div>
        <div class="kpi-value" style="color: #26A69A;">{CB_GLOBAL_NET_12M:+.0f} 噸</div>
        <div class="kpi-sub" style="color: #848E9C;">主力：波蘭 +159t / 中國連增 25 月</div>
      </div>
    </div>

    <div class="commentary-box">
      <div class="commentary-header">
        <h2 class="commentary-title">自動倉位、空倉與期權評論</h2>
        <span class="badge">{info['regime_tag']}</span>
      </div>
      <div style="font-size: 15px; color: #F8FAFC;">{info['summary']}</div>
      <ul>
        <li><strong>實物端（GLD）：</strong>{info['gld_detail']}</li>
        <li><strong>期貨＋期權端（COT）：</strong>{info['cot_detail']}</li>
        <li><strong>空倉端（Short）：</strong>{info['short_detail']}</li>
        <li><strong>期權情緒（^GVZ）：</strong>{info['options_detail']}</li>
        <li><strong>央行端（IMF/WGC）：</strong>{info['cb_detail']}</li>
      </ul>
    </div>

    <div class="chart-card">{chart_html}</div>
    <div class="chart-card">{short_chart_html}</div>
    <div class="chart-card">{macro_chart_html}</div>
    <div class="chart-card">{cb_chart_html}</div>
  </div>
</body>
</html>
"""

os.makedirs("public", exist_ok=True)
output_file = "public/index.html"
with open(output_file, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"已成功匯出完整黃金全景儀表板（含期貨＋期權＋沽空）：{output_file}")
