import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    pa = argparse.ArgumentParser()
    pa.add_argument("--project", type=Path, default=Path(__file__).resolve().parents[1])
    ar = pa.parse_args()
    root = ar.project.resolve()
    import traffic as m

    p = root / "data/traffic"
    c = pd.read_csv(root / "data/cpi/korea_cpi_monthly_201801_202205_ECOS.csv")
    print("CPI columns", c.columns.tolist())
    ymcol = next(x for x in ["year_month", "month", "TIME"] if x in c)
    vcol = next(
        x
        for x in ["cpi", "cpi_2020_100", "cpi_all_items_2020_100", "value", "DATA_VALUE"]
        if x in c
    )
    cp = {str(r[ymcol])[:7]: float(r[vcol]) for _, r in c.iterrows()}
    rows = []
    for lab, name in [
        ("original", "pos_regression_input_anonymized.csv"),
        ("matched", "matched_positive_analysis_sample.csv"),
    ]:
        a = m.read_csv(p / name)
        for r in a:
            r["sales"] = float(r["sales"])
            r["transactions"] = float(r["transactions"])
            r["year"] = int(r["year"])
            r["month"] = int(r["month"])
        nominal = m.fit(a, lab + "_nominal", include_p=False)
        real = []
        for r in a:
            rr = dict(r)
            rr["sales"] = rr["sales"] * 100 / cp[rr["year_month"]]
            real.append(rr)
        deflated = m.fit(real, lab + "_cpi_adjusted", include_p=False)
        rows.extend(nominal + deflated)
    out = root / "results/prices"
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "cpi_fixed_effects_results.csv", index=False, encoding="utf-8-sig")
    pairs = []
    for lab in ["original", "matched"]:
        for g in m.GROUPS:
            for year in ["2020", "2021", "2022"]:
                for outcome in ["sales", "ticket"]:
                    no = df[
                        (df["sample"] == lab + "_nominal")
                        & (df.industry == g)
                        & (df.period == year)
                        & (df.outcome == outcome)
                    ].iloc[0]
                    re = df[
                        (df["sample"] == lab + "_cpi_adjusted")
                        & (df.industry == g)
                        & (df.period == year)
                        & (df.outcome == outcome)
                    ].iloc[0]
                    pairs.append(
                        {
                            "sample": lab,
                            "industry": g,
                            "period": year,
                            "outcome": outcome,
                            "nominal_index": no["index"],
                            "cpi_adjusted_index": re["index"],
                            "ci95_lower": re.ci95_lower,
                            "ci95_upper": re.ci95_upper,
                            "p_t": re.p_t,
                            "log_deflator_effect": no.coefficient - re.coefficient,
                        }
                    )
    pd.DataFrame(pairs).to_csv(
        out / "cpi_sensitivity_summary.csv", index=False, encoding="utf-8-sig"
    )
    print(
        pd.DataFrame(pairs).query("period == '2022' and outcome == 'ticket'").to_string(index=False)
    )
    (out / "price_method.json").write_text(
        json.dumps(
            {
                "series": "Bank of Korea ECOS 901Y009, item 0, monthly all-items CPI, 2020=100",
                "vintage": "retrieved 2026-11-25",
                "months": len(cp),
                "transformation": "sales_real=sales_nominal*100/CPI_month; transactions unchanged; identical FE samples and seasonal controls",
                "nominal_contract_maps_changed": False,
                "composition_adjusted": False,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
