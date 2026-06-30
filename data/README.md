# Data Access

Raw ACN session exports are intentionally not committed to this repository. The ACN dataset is public for research use, but exported session tables can contain session-level identifiers, station identifiers, user input fields, and timestamps. To keep the public repo clean, this project only includes code, aggregate reports, figures, and reproducibility instructions.

## ACN-Data

1. Request an ACN-Data API token from the official ACN-Data portal.
2. Install the project dependencies, including ACN support.
3. Export the token locally as an environment variable.
4. Recreate the raw session file under `data/raw/`.

Example:

```bash
python -m pip install ".[acn]"
export ACN_API_TOKEN="your_acn_data_token"
PYTHONPATH=src python -m ev_charging_optimizer.cli \
  --acn-site caltech \
  --acn-start 2019-01-01 \
  --acn-end 2019-03-31 \
  --save-sessions data/raw/acn_caltech_2019_q1.csv
```

## EPA eGRID

The eGRID workbook is also excluded from version control. Download the EPA eGRID 2019 summary tables workbook and place it at:

```text
data/raw/egrid2019_summary_tables.xlsx
```

The final public reports in `reports/` were generated from ACN Caltech 2019 Q1 sessions and the CAMX eGRID subregion.
