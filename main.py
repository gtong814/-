import os
import requests
import pandas as pd
import akshare as ak
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ==========================================
# 1. 抓取 SPDR GLD 每日持倉 (akshare)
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
# 2. 抓取 CFTC COMEX 黃金期貨 COT 報告
# ==========================================
def fetch_cftc_gold_cot(weeks=52):
    url = "https://publicreporting.cftc.gov/resource/72hh-3qpy.json"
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
    out["OI_WoW_Chg"] = out["Open_Interest"].diff()
    return out

# ==========================================
# 3. 各國央行黃金增減數據（來源：IMF / WGC / 人行，按月維護）
# ==========================================
CB_LAST_UPDATED = "2026-12（統計至 2026 Q3–11 月）"
CB_GLOBAL_NET_12M = 332.0  # IMF 統計全球 78 國近 12 個月淨增持（公噸）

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
# 4. 自動生成倉位評論邏輯
# ==========================================
def generate_commentary(gld_df, cot_df):
    latest_gld = gld_df.iloc[-1]
    latest_cot = cot_df.iloc[-1]

    gld_tonnes = latest_gld["GLD_Tonnes"]
    gld_1d = latest_gld["GLD_Daily_Chg"] if pd.notna(latest_gld["GLD_Daily_Chg"]) else 0.0
    gld_5d = latest_gld["GLD_5D_Chg"] if pd.notna(latest_gld["GLD_5D_Chg"]) else 0.0
    gld_date = latest_gld["Date"].strftime("%Y-%m-%d")

    mm_net = latest_cot["MM_Net"]
    mm_wow = latest_cot["MM_WoW_Chg"] if pd.notna(latest_cot["MM_WoW_Chg"]) else 0.0
    oi_total = latest_cot["Open_Interest"]
    oi_wow = latest_cot["OI_WoW_Chg"] if pd.notna(latest_cot["OI_WoW_Chg"]) else 0.0
    cot_date = latest_cot["Date"].strftime("%Y-%m-%d")

    if gld_5d >= 0 and mm_wow >= 0:
        regime_tag = "期現同步加倉（多頭共振）"
        tag_color = "#26A69A"
        summary = "中長線實物 ETF 與短中期期貨管理基金同步增倉，配合全球央行中長期買盤支撐，屬於最健康的推升格局。"
    elif gld_5d >= 0 and mm_wow < 0:
        regime_tag = "期貨減倉、實物低接（籌碼分化）"
        tag_color = "#FFB300"
        summary = "期貨投機資金主動降溫減倉，但實物 ETF 近 5 日錄得淨流入，疊加央行結構性買盤，顯示回調區間具備承接力道。"
    elif gld_5d < 0 and mm_wow >= 0:
        regime_tag = "期貨獨強、實物未跟進（過熱警戒）"
        tag_color = "#FF7043"
        summary = "近期多頭動能主要由期貨槓桿資金推動，實物 ETF 持倉反呈流出，需留意短線擁擠度過高引發的獲利回吐。"
    else:
        regime_tag = "期現同步減倉（資金撤離）"
        tag_color = "#EF5350"
        summary = "實物 ETF 與期貨管理基金同步縮減多頭部位，短線走勢易受壓制，需觀察各國央行逢低購金能否穩住下檔。"

    if mm_wow < 0 and oi_wow < 0:
        cot_detail = f"管理基金淨多頭單週減少 {abs(mm_wow):,.0f} 口，且總未平倉量同步收縮 {abs(oi_wow):,.0f} 口，偏向「多頭獲利了結／防禦性去槓桿」，而非空頭大舉進場壓盤。"
    elif mm_wow < 0 and oi_wow >= 0:
        cot_detail = f"管理基金淨多頭單週減少 {abs(mm_wow):,.0f} 口，但總未平倉量逆勢增加 {oi_wow:,.0f} 口，需留意新空單進場施壓的風險。"
    elif mm_wow >= 0 and oi_wow >= 0:
        cot_detail = f"管理基金淨多頭單週增加 {mm_wow:,.0f} 口，配合總未平倉量擴張 {oi_wow:,.0f} 口，顯示有實質新多頭資金進場佈局。"
    else:
        cot_detail = f"管理基金淨多頭單週增加 {mm_wow:,.0f} 口，但總未平倉量縮減 {abs(oi_wow):,.0f} 口，多頭回升主要由「空頭回補」所帶動。"

    gld_trend = "淨流入" if gld_5d >= 0 else "淨流出"
    gld_detail = f"截至 {gld_date}，SPDR GLD 總持倉為 {gld_tonnes:,.2f} 公噸（最新單日 {gld_1d:+.2f} 噸，近 5 個交易日累計{gld_trend} {abs(gld_5d):.2f} 噸）。"
    cb_detail = f"據 IMF 與世界黃金協會最新統計，近 12 個月全球央行淨增持 {CB_GLOBAL_NET_12M:+.0f} 公噸；以波蘭（+159 噸）與中國（連續 25 個月增持，總量躍居全球第三）為主力買盤，俄羅斯（-71.5 噸）為主要賣方，主權資金仍為金價提供中長期底部支撐。"

    return {
        "regime_tag": regime_tag,
        "tag_color": tag_color,
        "summary": summary,
        "gld_detail": gld_detail,
        "cot_detail": f"截至 {cot_date}，{cot_detail}",
        "cb_detail": cb_detail,
        "gld_tonnes": gld_tonnes,
        "gld_1d": gld_1d,
        "gld_5d": gld_5d,
        "gld_date": gld_date,
        "mm_net": mm_net,
        "mm_wow": mm_wow,
        "oi_total": oi_total,
        "oi_wow": oi_wow,
        "cot_date": cot_date,
    }

# ==========================================
# 5. 建立圖表一：GLD 與 CFTC COT 三層互動圖
# ==========================================
gld_df = fetch_gld_akshare(days=250)
cot_df = fetch_cftc_gold_cot(weeks=52)
info = generate_commentary(gld_df, cot_df)

start_date = max(gld_df["Date"].min(), cot_df["Date"].min())
gld_plot = gld_df[gld_df["Date"] >= start_date].copy()
cot_plot = cot_df[cot_df["Date"] >= start_date].copy()

fig = make_subplots(
    rows=3, cols=1,
    shared_xaxes=True,
    vertical_spacing=0.06,
    row_heights=[0.50, 0.25, 0.25],
    specs=[
        [{"secondary_y": True}],
        [{"secondary_y": False}],
        [{"secondary_y": False}]
    ],
    subplot_titles=(
        f"SPDR GLD 總持倉 ({info['gld_tonnes']:,.2f} 噸) vs CFTC 管理基金淨多頭 ({int(info['mm_net']):,} 口)",
        "SPDR GLD 每日持倉增減（公噸）",
        "CFTC 管理基金每週淨倉位變化（口）"
    )
)

fig.add_trace(
    go.Scatter(
        x=gld_plot["Date"], y=gld_plot["GLD_Tonnes"],
        name="SPDR GLD 持倉 (噸)", mode="lines",
        line=dict(color="#D4AF37", width=2.5),
        hovertemplate="GLD 持倉: %{y:.2f} 噸<extra></extra>"
    ),
    row=1, col=1, secondary_y=False
)

fig.add_trace(
    go.Scatter(
        x=cot_plot["Date"], y=cot_plot["MM_Net"],
        name="CFTC 管理基金淨多頭 (口)", mode="lines+markers",
        line=dict(color="#29B6F6", width=2), marker=dict(size=5),
        hovertemplate="COT 淨多頭: %{y:,.0f} 口<extra></extra>"
    ),
    row=1, col=1, secondary_y=True
)

gld_colors = ["#26A69A" if x >= 0 else "#EF5350" for x in gld_plot["GLD_Daily_Chg"].fillna(0)]
fig.add_trace(
    go.Bar(
        x=gld_plot["Date"], y=gld_plot["GLD_Daily_Chg"],
        name="GLD 單日增減 (噸)", marker_color=gld_colors,
        hovertemplate="GLD 單日變化: %{y:+.2f} 噸<extra></extra>"
    ),
    row=2, col=1
)

cot_colors = ["#26A69A" if x >= 0 else "#EF5350" for x in cot_plot["MM_WoW_Chg"].fillna(0)]
fig.add_trace(
    go.Bar(
        x=cot_plot["Date"], y=cot_plot["MM_WoW_Chg"],
        name="COT 週變化 (口)", marker_color=cot_colors,
        hovertemplate="COT 週變化: %{y:+,.0f} 口<extra></extra>"
    ),
    row=3, col=1
)

fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="#121417",
    plot_bgcolor="#121417",
    height=760,
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    margin=dict(l=60, r=60, t=50, b=40)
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

fig.update_yaxes(title_text="GLD (公噸)", color="#D4AF37", row=1, col=1, secondary_y=False)
fig.update_yaxes(title_text="COT 淨多頭 (口)", color="#29B6F6", row=1, col=1, secondary_y=True)
fig.update_yaxes(title_text="單日增減 (噸)", row=2, col=1)
fig.update_yaxes(title_text="週變化 (口)", row=3, col=1)

chart_html = fig.to_html(full_html=False, include_plotlyjs="cdn")

# ==========================================
# 6. 建立圖表二：各國央行近 12 個月黃金淨增減排行（綠增紅減）
# ==========================================
cb_df = pd.DataFrame(CB_DATA).sort_values("change_t", ascending=True)
cb_colors = ["#26A69A" if x >= 0 else "#EF5350" for x in cb_df["change_t"]]

cb_fig = go.Figure(
    go.Bar(
        x=cb_df["change_t"],
        y=cb_df["country"],
        orientation="h",
        marker_color=cb_colors,
        text=[f"{x:+.1f} 噸" for x in cb_df["change_t"]],
        textposition="outside",
        customdata=cb_df[["total_t", "note"]],
        hovertemplate="<b>%{y}</b><br>近 12 個月變動：%{x:+.1f} 噸<br>目前總儲備：%{customdata[0]:,.1f} 噸<br>備註：%{customdata[1]}<extra></extra>"
    )
)

cb_fig.update_layout(
    title=dict(
        text=f"主要國家央行近 12 個月黃金淨增減（公噸）｜更新：{CB_LAST_UPDATED}",
        font=dict(size=16, color="#EAECEF")
    ),
    template="plotly_dark",
    paper_bgcolor="#121417",
    plot_bgcolor="#121417",
    height=460,
    xaxis=dict(title="淨增減（公噸）", zeroline=True, zerolinecolor="#848E9C", range=[-100, 195]),
    yaxis=dict(title=""),
    margin=dict(l=150, r=60, t=55, b=45)
)

cb_chart_html = cb_fig.to_html(full_html=False, include_plotlyjs=False)

# ==========================================
# 7. 組合完整 HTML 網頁
# ==========================================
def val_color(v):
    return "#26A69A" if v >= 0 else "#EF5350"

html_content = f"""<!DOCTYPE html>
<html lang="zh-Hant">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>黃金機構與央行籌碼監控儀表板</title>
  <style>
    body {{
      margin: 0;
      padding: 20px;
      background-color: #0B0E11;
      color: #EAECEF;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Noto Sans TC", sans-serif;
    }}
    .container {{
      max-width: 1280px;
      margin: 0 auto;
    }}
    .header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      margin-bottom: 18px;
      border-bottom: 1px solid #2B3139;
      padding-bottom: 12px;
    }}
    .header h1 {{
      margin: 0;
      font-size: 24px;
      color: #D4AF37;
    }}
    .update-time {{
      font-size: 13px;
      color: #848E9C;
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }}
    .kpi-card {{
      background: #161A1E;
      border: 1px solid #2B3139;
      border-radius: 8px;
      padding: 14px 16px;
    }}
    .kpi-label {{
      font-size: 13px;
      color: #848E9C;
      margin-bottom: 6px;
    }}
    .kpi-value {{
      font-size: 22px;
      font-weight: 700;
    }}
    .kpi-sub {{
      font-size: 13px;
      margin-top: 4px;
    }}
    .commentary-box {{
      background: #161A1E;
      border-left: 4px solid {info['tag_color']};
      border-radius: 6px;
      padding: 16px 20px;
      margin-bottom: 20px;
      line-height: 1.65;
    }}
    .commentary-header {{
      display: flex;
      align-items: center;
      gap: 10px;
      margin-bottom: 10px;
      flex-wrap: wrap;
    }}
    .commentary-title {{
      font-size: 17px;
      font-weight: 700;
      margin: 0;
    }}
    .badge {{
      background: {info['tag_color']}22;
      color: {info['tag_color']};
      border: 1px solid {info['tag_color']};
      padding: 2px 10px;
      border-radius: 999px;
      font-size: 13px;
      font-weight: 600;
    }}
    .commentary-box ul {{
      margin: 8px 0 0 0;
      padding-left: 20px;
      color: #CBD5E1;
      font-size: 14.5px;
    }}
    .commentary-box li {{
      margin-bottom: 6px;
    }}
    .chart-card {{
      background: #121417;
      border: 1px solid #2B3139;
      border-radius: 8px;
      padding: 12px;
      margin-bottom: 20px;
    }}
  </style>
</head>
<body>
  <div class="container">
    <div class="header">
      <h1>黃金機構與央行籌碼監控儀表板 (GLD + COT + 央行)</h1>
      <div class="update-time">GLD：{info['gld_date']} ｜ COT：{info['cot_date']} ｜ 央行：{CB_LAST_UPDATED}</div>
    </div>

    <div class="kpi-grid">
      <div class="kpi-card">
        <div class="kpi-label">SPDR GLD 總持倉</div>
        <div class="kpi-value" style="color: #D4AF37;">{info['gld_tonnes']:,.2f} 噸</div>
        <div class="kpi-sub" style="color: {val_color(info['gld_1d'])};">單日 {info['gld_1d']:+.2f} 噸 ｜ 5日 {info['gld_5d']:+.2f} 噸</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">CFTC 管理基金淨多頭</div>
        <div class="kpi-value" style="color: #29B6F6;">{int(info['mm_net']):,} 口</div>
        <div class="kpi-sub" style="color: {val_color(info['mm_wow'])};">單週 {int(info['mm_wow']):+,} 口</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">COMEX 黃金總未平倉量 (OI)</div>
        <div class="kpi-value">{int(info['oi_total']):,} 口</div>
        <div class="kpi-sub" style="color: {val_color(info['oi_wow'])};">單週 {int(info['oi_wow']):+,} 口</div>
      </div>
      <div class="kpi-card">
        <div class="kpi-label">全球央行近 12 個月淨購金</div>
        <div class="kpi-value" style="color: #26A69A;">{CB_GLOBAL_NET_12M:+.0f} 噸</div>
        <div class="kpi-sub" style="color: #848E9C;">主力：波蘭 +159t / 中國連增 25 月</div>
      </div>
    </div>

    <div class="commentary-box">
      <div class="commentary-header">
        <h2 class="commentary-title">自動倉位評論</h2>
        <span class="badge">{info['regime_tag']}</span>
      </div>
      <div style="font-size: 15px; color: #F8FAFC;">{info['summary']}</div>
      <ul>
        <li><strong>實物端（GLD）：</strong>{info['gld_detail']}</li>
        <li><strong>期貨端（COT）：</strong>{info['cot_detail']}</li>
        <li><strong>央行端（IMF/WGC）：</strong>{info['cb_detail']}</li>
      </ul>
    </div>

    <div class="chart-card">
      {chart_html}
    </div>

    <div class="chart-card">
      {cb_chart_html}
    </div>
  </div>
</body>
</html>
"""

os.makedirs("public", exist_ok=True)
output_file = "public/index.html"
with open(output_file, "w", encoding="utf-8") as f:
    f.write(html_content)

print(f"已成功匯出含央行購金數據的互動式網頁：{output_file}")
