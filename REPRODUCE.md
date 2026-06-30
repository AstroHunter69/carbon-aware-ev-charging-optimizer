# Reproducing the Main Results

This project evaluates carbon-aware EV charging control using ACN-Data sessions and regional grid-emissions factors.

## 1. Install

```bash
python -m pip install -e ".[acn]"
```

## 2. Prepare data

See `data/README.md` for instructions on obtaining ACN-Data and EPA eGRID inputs. Raw data files are not committed to the public repository.

Expected local files:

```text
data/raw/acn_caltech_2019_q1.csv
data/raw/egrid2019_summary_tables.xlsx
```

## 3. Run the real-data experiment

```bash
PYTHONPATH=src python -m ev_charging_optimizer.cli \
  --sessions data/raw/acn_caltech_2019_q1.csv \
  --egrid-workbook data/raw/egrid2019_summary_tables.xlsx \
  --egrid-subregion CAMX \
  --energy-safety-margin-kwh 20 \
  --departure-safety-margin-min 0 \
  --deadline-weight 25 \
  --service-guard \
  --output-dir reports/acn_phase3_egrid_camx_service_guard
```

## 4. Outputs

The main public outputs are:

- `reports/acn_phase3_egrid_camx_service_guard/results_report.md`
- `reports/acn_phase3_egrid_camx_service_guard/metrics.csv`
- `reports/acn_phase3_egrid_camx_service_guard/model_benchmark.csv`
- `reports/acn_phase3_egrid_camx_service_guard/figures/`
- `paper.md`
- `assets/linkedin_carousel/`
