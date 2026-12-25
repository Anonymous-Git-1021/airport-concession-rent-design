import pandas as pd
from prepare import DATA, export


def match_panel():
    ids = pd.read_csv(DATA / "id_map.csv")
    key = ids.dropna(subset=["traffic_id"]).set_index("traffic_id").store_id
    matched = pd.read_csv(DATA / "traffic/matched_positive_analysis_sample.csv")
    pairs = matched[["store_id"]].drop_duplicates().rename(columns={"store_id": "store_id_r1"})
    pairs["store_id_canonical"] = pairs.store_id_r1.map(key)
    assert len(pairs) == pairs.store_id_canonical.nunique() == 106
    export(pairs, "weekly/id_crosswalk_r1_to_full_panel.csv")
    matched["store_id"] = matched.store_id.map(key)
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
        "passengers",
    ]
    export(matched[fields], "weekly/matched_positive_analysis_sample.csv")
    assert len(matched) == 3285
    d = pd.read_csv(DATA / "selection/all_store_month_anonymized.csv")
    d = d.rename(columns={"domestic_international": "route", "landside_airside": "zone"})
    a = pd.read_csv(DATA / "traffic/passenger_monthly_2018_2022.csv")
    d = d.merge(
        a[["airport", "route", "year_month", "passengers", "source_dash"]],
        on=["airport", "route", "year_month"],
        how="left",
        validate="many_to_one",
    )
    k = ["store_id", "year_month"]
    keys = pd.read_csv(DATA / "selection/original_regression_keys.csv")
    d = d.merge(keys.assign(in_log=1), on=k, how="left", validate="one_to_one")
    d = d.merge(matched[k].assign(in_matched=1), on=k, how="left", validate="one_to_one")
    for col in ["in_log", "in_matched"]:
        d[col] = d[col].fillna(0).astype(int)
    selected = d[d.in_matched == 1]
    assert (selected.passengers > 0).all()
    pd.testing.assert_frame_equal(
        selected[fields].reset_index(drop=True),
        matched[fields].reset_index(drop=True),
        check_dtype=False,
    )
    assert len(d) == 5012 and d.in_log.sum() == 3426
    d["passengers"] = d.passengers.astype("Int64")
    d["source_dash"] = d.source_dash.astype("boolean")
    d["transactions_per_passenger"] = d.transactions / d.passengers.where(d.passengers > 0)
    export(d.drop(columns="ym"), "analysis_panel.csv")


if __name__ == "__main__":
    match_panel()
