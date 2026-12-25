import csv
import json
from pathlib import Path

from source_counts import DATA

ROOT = Path(__file__).resolve().parents[1]
AIRPORTS = [("Airport_A", "Airport_A"), ("Airport_C", "Airport_C"), ("Airport_B", "Airport_B")]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    records = {}
    duplicates = []
    for issue, months in DATA.items():
        for ym, vals in months.items():
            for j, v in enumerate(vals):
                iata, name = AIRPORTS[j % 3]
                route = "국내선" if j < 3 else "국제선"
                key = (iata, route, ym)
                url = (
                    f"https://www.airportal.go.kr/file/htmlOpen/upload/newAttrends/pax_k{issue}.pdf"
                )
                tab = (
                    ("I-5" if j < 3 else "I-3")
                    if not (issue == "20220102" and ym.endswith("-01"))
                    else ("I-58" if j < 3 else "I-56")
                )
                rec = {
                    "airport": name,
                    "iata": iata,
                    "route": route,
                    "year_month": ym,
                    "year": int(ym[:4]),
                    "month": int(ym[5:]),
                    "passengers": 0 if v is None else v,
                    "source_display": "-" if v is None else str(v),
                    "source_dash": v is None,
                    "passenger_basis": "Fare-paying (유임)",
                    "flow_basis": "Departures"
                    if j < 3
                    else "Arrivals + departures; domestic stopover exception",
                    "source_issue": issue,
                    "source_table": tab,
                    "source_url": url,
                    "access_date": "2026-11-15",
                    "verification": "Official PDF parsed-table transcription; page-image retrieval failed; original Excel verification pending",
                }
                if key in records:
                    assert rec["passengers"] == records[key]["passengers"], (key, rec, records[key])
                    duplicates.append(
                        {
                            "iata": iata,
                            "route": route,
                            "year_month": ym,
                            "passengers": rec["passengers"],
                            "first_source": records[key]["source_url"],
                            "second_source": url,
                            "match": True,
                        }
                    )
                else:
                    records[key] = rec

    # February 2020 Airport_A uses the contemporaneous I-3 count.
    correction = records[("Airport_A", "국제선", "2020-02")]
    write(
        ROOT / "results/traffic/source_discrepancy.csv",
        [
            {
                "iata": "Airport_A",
                "route": "국제선",
                "year_month": "2020-02",
                "selected_count": 193121,
                "alternative_count": 193620,
                "selected_source": "https://www.airportal.go.kr/file/htmlOpen/upload/newAttrends/pax_k202003.pdf",
                "alternative_source": correction["source_url"],
                "reason": "Contemporaneous monthly report; agrees with independently published Jan-May cumulative. Official downloadable Excel confirmation recommended.",
            }
        ],
    )
    correction.update(
        passengers=193121,
        source_display="193121",
        source_issue="202003",
        source_url="https://www.airportal.go.kr/file/htmlOpen/upload/newAttrends/pax_k202003.pdf",
    )
    expected = {
        (iata, r, f"{y:04}-{m:02}")
        for iata, _ in AIRPORTS
        for r in ["국내선", "국제선"]
        for y in range(2018, 2023)
        for m in range(1, 13)
        if y < 2022 or m <= 5
    }
    assert set(records) == expected, (expected - set(records), set(records) - expected)
    rows = [records[k] for k in sorted(records)]
    write(ROOT / "data/traffic/passenger_monthly_2018_2022.csv", rows)
    write(ROOT / "results/traffic/source_overlap_check.csv", duplicates)
    prior = ROOT / "data/sources/passengers_jan_may_2018_2022_official_extract.csv"
    checks = []
    with prior.open(encoding="utf-8-sig") as f:
        for old in csv.DictReader(f):
            vals = [
                records[(old["iata"], old["route"], f"{int(old['year']):04}-{m:02}")]["passengers"]
                for m in range(1, 6)
            ]
            checks.append(
                {
                    "iata": old["iata"],
                    "route": old["route"],
                    "year": old["year"],
                    "monthly_sum_jan_may": sum(vals),
                    "independent_cumulative": int(old["passengers"]),
                    "difference": sum(vals) - int(old["passengers"]),
                    "cumulative_source_url": old["source_url"],
                }
            )
    write(ROOT / "results/traffic/cumulative_validation.csv", checks)
    summary = {
        "official_panel_rows": len(rows),
        "unique_months": len({r["year_month"] for r in rows}),
        "source_report_issues": len({r["source_url"] for r in rows}),
        "source_dash_rows": sum(r["source_dash"] for r in rows),
        "duplicate_source_cells_checked": len(duplicates),
        "cumulative_checks": len(checks),
        "nonzero_cumulative_differences": sum(c["difference"] != 0 for c in checks),
    }
    (ROOT / "results/traffic/acquisition_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2)
    )
    print(summary)
    for c in checks:
        if c["difference"]:
            print("CUMULATIVE DIFFERENCE", c)


if __name__ == "__main__":
    main()
