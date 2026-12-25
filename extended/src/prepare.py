import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FILE = DATA / "raw/상업시설.xlsx"
KEY = [
    "공항",
    "고객번호",
    "계약번호",
    "상호명또는사용목적",
    "업종구분",
    "층",
    "국제선국내선구분",
    "일반격리구분",
]
CATEGORIES = ["면세점업", "식음료업", "판매업"]


def export(df, path):
    df.to_csv(DATA / path, index=False, encoding="utf-8-sig", lineterminator="\n")


def aliases(s, prefix, places=4, sort=True):
    codes = pd.factorize(s, sort=sort)[0]
    return [f"{prefix}{i + 1:0{places}d}" if i >= 0 else None for i in codes]


def make_panel(raw):
    dates = pd.to_datetime(
        raw["주간시작일자"].astype("Int64").astype(str), format="%Y%m%d", errors="coerce"
    )
    keep = raw.업종구분.isin(CATEGORIES) & dates.between("2018-01-01", "2022-05-30")
    v = raw.loc[keep].copy()
    v["week_start"] = dates[keep]
    v["ym"] = v.week_start.dt.to_period("M").dt.to_timestamp()
    v["store_id"] = aliases(v[KEY].astype(str).agg("|".join, axis=1), "S")
    by_id = v.groupby("store_id", sort=True)
    base = by_id.first()
    location = [k for k in KEY if k != "상호명또는사용목적"]
    meta = base[[]].copy()
    meta["contract_location_id"] = aliases(base[location].astype(str).agg("|".join, axis=1), "C")
    meta["name_token"] = aliases(base["상호명또는사용목적"], "N", sort=False)
    meta["name_missing"] = base["상호명또는사용목적"].isna()
    meta["lease_start_min"] = by_id.임대시작일자.min().astype("Int64")
    meta["lease_end_max"] = by_id.임대종료일자.max().astype("Int64")
    meta["n_annual_rent_values"] = by_id.년간임대비용.nunique()
    export(meta.reset_index(), "selection/identity_metadata_anonymized.csv")
    values = dict(sales=("SUM(TOT_AMT)", "sum"), transactions=("SUM(건수)", "sum"))
    week = v.groupby(["store_id", "week_start"], as_index=False).agg(
        airport=("공항", "first"),
        industry=("업종구분", "first"),
        route=("국제선국내선구분", "first"),
        zone=("일반격리구분", "first"),
        **values,
    )
    export(week, "weekly/weekly_anonymized.csv")
    panel = v.groupby(["store_id", "ym"], as_index=False).agg(
        airport=("공항", "first"),
        industry=("업종구분", "first"),
        floor=("층", "first"),
        domestic_international=("국제선국내선구분", "first"),
        landside_airside=("일반격리구분", "first"),
        bid_type=("입찰구분", "first"),
        area=("면적", "first"),
        annual_rent=("년간임대비용", "first"),
        **values,
    )
    panel["year"] = panel.ym.dt.year
    panel["month"] = panel.ym.dt.month
    panel["year_month"] = panel.ym.dt.strftime("%Y-%m")
    panel["monthly_rent"] = panel.annual_rent / 12
    panel["avg_ticket"] = panel.sales / panel.transactions.replace(0, np.nan)
    export(panel, "selection/all_store_month_anonymized.csv")
    pos = panel[(panel.sales > 0) & (panel.transactions > 0) & np.isfinite(panel.avg_ticket)]
    kept = set(pos.loc[pos.year < 2020, "store_id"]) & set(pos.loc[pos.year >= 2020, "store_id"])
    reg = pos[pos.store_id.isin(kept)].copy()
    export(reg[["store_id", "year_month"]], "selection/original_regression_keys.csv")
    rent = (
        panel[panel.year < 2020]
        .groupby(["store_id", "industry"], as_index=False)
        .agg(
            normal_monthly_sales=("sales", "mean"),
            annual_rent=("annual_rent", "first"),
            monthly_rent=("monthly_rent", "first"),
        )
    )
    rent = rent[(rent.normal_monthly_sales > 0) & (rent.monthly_rent > 0)].copy()
    rent["rho_monthly"] = rent.monthly_rent / rent.normal_monthly_sales
    export(rent, "selection/original_rent_baseline.csv")
    # A and S use the full panel order. The three-digit key is local to the 113-ID sample.
    for d, name in [(panel, "store_month_panel"), (reg, "regression_sample")]:
        export(d.assign(store_id="A" + d.store_id.str[1:]), f"panel/{name}.csv")
    alias = reg[["store_id"]].drop_duplicates().copy()
    alias["traffic_id"] = aliases(alias.store_id, "S", 3)
    link = meta[[]].reset_index()
    link["panel_id"] = "A" + link.store_id.str[1:]
    link = link.merge(alias, on="store_id", how="left", validate="one_to_one")
    export(link, "id_map.csv")
    f = reg.rename(columns={"domestic_international": "route", "landside_airside": "zone"})
    f["store_id"] = f.store_id.map(alias.set_index("store_id").traffic_id)
    fields = [
        "store_id",
        "airport",
        "industry",
        "route",
        "zone",
        "year_month",
        "year",
        "month",
        "sales",
        "transactions",
        "annual_rent",
    ]
    export(f[fields], "traffic/pos_regression_input_anonymized.csv")
    counts = dict(
        raw_rows=len(raw),
        selected_rows=len(v),
        store_weeks=len(week),
        store_months=len(panel),
        identifiers=len(meta),
        regression_rows=len(reg),
        regression_ids=len(kept),
    )
    assert tuple(counts.values()) == (148305, 93361, 21159, 5012, 248, 3426, 113)
    counts["workbook_sha256"] = hashlib.sha256(FILE.read_bytes()).hexdigest()
    (ROOT / "checks/raw.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(counts)


if __name__ == "__main__":
    make_panel(pd.read_excel(FILE, sheet_name="Data"))
