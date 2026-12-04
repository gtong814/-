import json
import os
import yfinance as yf


def build_universe_500(output_path: str = "data/hk_connect_universe.json", target_count: int = 500):
    stocks = []
    seen = set()

    # 1. 優先嘗試用 akshare 抓取港股通名單
    try:
        import akshare as ak
        df = ak.stock_hk_ggt_components_em()
        if df is not None and not df.empty:
            code_col = next((c for c in df.columns if "代碼" in c or "代码" in c), None)
            name_col = next((c for c in df.columns if "名稱" in c or "名称" in c), None)
            if code_col and name_col:
                for _, row in df.iterrows():
                    code = str(row[code_col]).strip().zfill(5)
                    sym = f"{code}.HK"
                    if code.isdigit() and sym not in seen:
                        seen.add(sym)
                        stocks.append({"symbol": sym, "name": str(row[name_col]).strip()})
                        if len(stocks) >= target_count:
                            break
    except Exception as e:
        print(f"AkShare 抓取略過 ({e})，改用候選代碼池補足至 {target_count} 檔...")

    # 2. 若不足 500 檔，從常見港股代號區間補齊（可自行替換為官方港股通名單）
    candidate_codes = [
        *[f"{i:05d}" for i in range(1, 4000)],
        *[f"{i:05d}" for i in range(6000, 7000)],
        *[f"{i:05d}" for i in range(9600, 10000)],
    ]
    for code in candidate_codes:
        if len(stocks) >= target_count:
            break
        sym = f"{code}.HK"
        if sym in seen:
            continue
        seen.add(sym)
        stocks.append({"symbol": sym, "name": f"港股 {code}"})

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(stocks[:target_count], f, ensure_ascii=False, indent=2)

    print(f"已產生 {len(stocks[:target_count])} 檔名單至 {output_path}")


if __name__ == "__main__":
    build_universe_500()
