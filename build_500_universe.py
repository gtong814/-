import json
import os

# 1. 先放入核心高流動性港股（確保前排一定是熱門標的）
CORE_STOCKS = [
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
    ("02333.HK", "長城汽車"),
    ("00981.HK", "中芯國際"),
    ("01347.HK", "華虹半導體"),
    ("02269.HK", "藥明生物"),
    ("02359.HK", "藥明康德"),
    ("06160.HK", "百濟神州"),
    ("01801.HK", "信達生物"),
    ("09926.HK", "康方生物"),
    ("01093.HK", "石藥集團"),
    ("03692.HK", "翰森製藥"),
    ("01024.HK", "快手-W"),
    ("09618.HK", "京東集團-SW"),
    ("09999.HK", "網易-S"),
    ("09888.HK", "百度集團-SW"),
    ("09626.HK", "嗶哩嗶哩-W"),
    ("09961.HK", "攜程集團-S"),
    ("09992.HK", "泡泡瑪特"),
    ("02318.HK", "中國平安"),
    ("02628.HK", "中國人壽"),
    ("01299.HK", "友邦保險"),
    ("00388.HK", "香港交易所"),
    ("00005.HK", "匯豐控股"),
    ("03968.HK", "招商銀行"),
    ("00939.HK", "建設銀行"),
    ("01398.HK", "工商銀行"),
    ("00883.HK", "中國海洋石油"),
    ("00857.HK", "中國石油股份"),
    ("00386.HK", "中國石油化工股份"),
    ("01088.HK", "中國神華"),
    ("02899.HK", "紫金礦業"),
    ("01818.HK", "招金礦業"),
    ("01787.HK", "山東黃金"),
    ("03993.HK", "洛陽鉬業"),
    ("02600.HK", "中國鋁業"),
    ("01378.HK", "中國宏橋"),
    ("00941.HK", "中國移動"),
    ("00728.HK", "中國電信"),
    ("00762.HK", "中國聯通"),
    ("00992.HK", "聯想集團"),
    ("02382.HK", "舜宇光學科技"),
    ("02018.HK", "瑞聲科技"),
    ("00285.HK", "比亞迪電子"),
    ("02020.HK", "安踏體育"),
    ("02331.HK", "李寧"),
    ("01929.HK", "周大福"),
    ("09633.HK", "農夫山泉"),
    ("00291.HK", "華潤啤酒"),
    ("02319.HK", "蒙牛乳業"),
    ("06862.HK", "海底撈"),
    ("01109.HK", "華潤置地"),
    ("00688.HK", "中國海外發展"),
    ("01997.HK", "九龍倉置業"),
    ("00016.HK", "新鴻基地產"),
    ("01919.HK", "中遠海控"),
]


def main(target_count: int = 500, out_file: str = "data/hk_connect_universe.json"):
    items = []
    seen = set()

    for sym, name in CORE_STOCKS:
        s = sym.strip().upper()
        if s not in seen:
            seen.add(s)
            items.append({"symbol": s, "name": name})
        if len(items) >= target_count:
            break

    # 2. 自動補齊港股常見代號區間，直到滿 500 隻
    code_ranges = [
        range(1, 3999),
        range(6000, 6999),
        range(9600, 9999),
    ]
    for r in code_ranges:
        for num in r:
            if len(items) >= target_count:
                break
            code5 = f"{num:05d}"
            sym = f"{code5}.HK"
            if sym in seen:
                continue
            seen.add(sym)
            items.append({"symbol": sym, "name": f"港股 {code5}"})
        if len(items) >= target_count:
            break

    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(items[:target_count], f, ensure_ascii=False, indent=2)

    print(f"完成！共寫入 {len(items[:target_count])} 檔至 {out_file}")


if __name__ == "__main__":
    main()
