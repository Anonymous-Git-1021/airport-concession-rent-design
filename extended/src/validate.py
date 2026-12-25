import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CHECKS = ROOT / "checks"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def check_sources():
    pos = ROOT / "data/raw/상업시설.xlsx"
    if pos.exists():
        assert (
            digest(pos)
            == load("checks/raw.json")["workbook_sha256"]
            == load("metadata/sources.json")["pos_sha256"]
        )
    cpi = ROOT / "data/cpi"
    series = {}
    for item in load("data/cpi/cpi_source_manifest.json"):
        file = cpi / item["file"]
        assert digest(file) == item["sha256"]
        for row in json.loads(file.read_bytes())["StatisticSearch"]["row"]:
            series[str(row["TIME"])] = float(row["DATA_VALUE"])
    current = pd.read_csv(cpi / "korea_cpi_monthly_201801_202205_ECOS.csv")
    assert len(current) == len(series) == 53
    np.testing.assert_allclose(
        current.cpi_all_items_2020_100, current.month.str.replace("-", "").map(series)
    )
    for name in ["annual_validation", "cumulative_validation"]:
        tests = pd.read_csv(ROOT / f"results/traffic/{name}.csv")
        assert (tests.difference == 0).all()
    manifest = load("results/fe/analysis_manifest.json")
    assert manifest["bootstrap_repetitions"] == 4999 and manifest["checks_all_passed"]
    for name, expected in manifest["input_sha256"].items():
        assert digest(ROOT / name) == expected


def check_index():
    idx = pd.read_csv(ROOT / "metadata/table_to_code.csv")
    for col in ["scripts", "output_files"]:
        for files in idx[col]:
            for name in files.split("; "):
                if not (ROOT / name).is_file():
                    raise FileNotFoundError(name)
    assert idx.manuscript_item.str.startswith("Table ").sum() == 30
    assert idx.manuscript_item.str.startswith("Figure ").sum() == 5


def compare():
    refs = ROOT / "reference"
    results = []
    for f in sorted(refs.rglob("*.csv")):
        name = f.relative_to(refs)
        saved = pd.read_csv(f, low_memory=False)
        current = pd.read_csv(ROOT / name, low_memory=False)
        pd.testing.assert_frame_equal(
            saved, current, check_dtype=False, atol=1e-10, rtol=1e-8, obj=name.as_posix()
        )
        results.append((name.as_posix(), len(current), True))
    assert len(results) == 49
    pd.DataFrame(results, columns=["file", "rows", "match"]).to_csv(
        CHECKS / "reference_checks.csv", index=False, encoding="utf-8-sig"
    )


if __name__ == "__main__":
    check_sources()
    check_index()
    compare()
    summary = load("checks/summary.json")
    assert (
        summary["table_count"] == 30
        and summary["rows_compared"] == 185
        and summary["discrepancies"] == 0
    )
