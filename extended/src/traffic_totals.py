from pathlib import Path

from traffic import read_csv, write_csv

ROOT = Path(__file__).resolve().parents[1]
p = read_csv(ROOT / "data/traffic/passenger_monthly_2018_2022.csv")

a = {
    2018: [9998645, 4270350, 3568620, 9790009, 13605622, 1885129],
    2019: [10427067, 4253200, 3652099, 9524342, 14158608, 2652151],
    2020: [8363345, 541018, 3025384, 1146446, 10324520, 281478],
    2021: [11158837, 14885, 4422165, 20081, 12771735, 4758],
}
rows = []
for year, vals in a.items():
    for j, (iata, route) in enumerate(
        [(i, r) for i in ["Airport_A", "Airport_C", "Airport_B"] for r in ["국내선", "국제선"]]
    ):
        total = sum(
            int(r["passengers"])
            for r in p
            if r["iata"] == iata and r["route"] == route and int(r["year"]) == year
        )
        issue = "202001" if year <= 2019 else "20220102"
        rows.append(
            {
                "iata": iata,
                "route": route,
                "year": year,
                "monthly_sum": total,
                "independent_annual_total": vals[j],
                "difference": total - vals[j],
                "source_table": ["I-13", "I-16", "I-19"][j // 2],
                "source_url": f"https://www.airportal.go.kr/file/htmlOpen/upload/newAttrends/pax_k{issue}.pdf",
            }
        )
write_csv(ROOT / "results/traffic/annual_validation.csv", rows)
print("Annual checks:", len(rows), "disagreements:", sum(r["difference"] != 0 for r in rows))
for r in rows:
    if r["difference"]:
        print(r)
