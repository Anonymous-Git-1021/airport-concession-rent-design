# Airport concession rent: contract stress test (v2.0.0)

Replication materials for the revised manuscript.

- `data/`, `src/`, `outputs/`: previous-version base pipeline (its scenario-weighted share is not used in the revision)
- `extended/`: revised analysis code, de-identified inputs, results, data dictionary and table-to-code index

Run from `extended/` (Python 3.12):

    pip install -r requirements.txt
    python run_public.py
    python followup/followup.py
    python followup2/followup2.py
    python followup3/followup3.py
    python followup_g2.py
    python followup4.py
    python followup5.py

The raw POS extract and the manuscript file are not distributed. Stages that compare against the
manuscript are skipped. The raw-field audit in `followup5.py` requires the raw extract.
Airports are labelled Airport_A to Airport_C and identifiers are coded. These labels do not guarantee
anonymity. Please do not attempt to re-identify operators or stores.

Table-to-code index for the revised manuscript: `extended/metadata/table_to_code_revised.csv` (`table_to_code.csv` follows the previous table numbering).
