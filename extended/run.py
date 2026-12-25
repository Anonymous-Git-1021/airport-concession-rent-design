import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"


def run(script, *args):
    print(script, flush=True)
    command = [sys.executable, str(SRC / f"{script}.py"), *map(str, args)]
    with (ROOT / "checks" / f"{script}.log").open("w", encoding="utf-8") as log:
        subprocess.run(command, cwd=ROOT, stdout=log, check=True)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--prepared", action="store_true", help="Use the saved weekly and monthly POS panels."
    )
    mode.add_argument(
        "--check", action="store_true", help="Check existing results against the paper."
    )
    opts = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable Python assertions.")
    for name in [
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ]:
        os.environ[name] = "1"
    os.environ.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")
    for name in [
        "checks",
        "figures",
        "data/panel",
        "data/weekly",
        "data/selection",
        "data/traffic",
        "data/indices",
        "results/traffic",
        "results/selection",
        "results/holm",
        "results/prices",
    ]:
        (ROOT / name).mkdir(parents=True, exist_ok=True)
    if not opts.check:
        if not opts.prepared:
            run("prepare")
        run("baseline")
        run("traffic_data")
        run("traffic")
        run("traffic_totals")
        run("match")
        run("selection")
        run(
            "sample",
            "--input-root",
            "data",
            "--outdir",
            "results/sample",
            "--passenger-sample",
            "data/traffic/matched_positive_analysis_sample.csv",
        )
        run("estimation", "--bootstrap-reps", 4999)
        run("prices")
        run("frontiers")
        run(
            "uncertainty",
            "--input",
            "results/fe/all_monthly_simultaneous_bands.csv",
            "--outdir",
            "results/uncertainty",
            "--lower-col",
            "plus_bonf_lower",
            "--upper-col",
            "plus_bonf_upper",
        )
        run("figures")
        run("figure_bands")
        run("monthly")
        run("zero_sales", "--input-root", ".", "--output-dir", "results/zero")
        run(
            "holm",
            "--input",
            "results/traffic/year_fixed_effects_results.csv",
            "--out",
            "results/holm",
        )
    run("check_monthly", "--project", ".", "--out", "results/holm")
    run("check_zero", "--project", ".", "--zero-output", "results/zero", "--out", "results/holm")
    run("tables")
    run("validate")
    print((ROOT / "checks/summary.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
