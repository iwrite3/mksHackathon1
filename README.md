# Celeris Automobili Industrial: Demand Forecasting & Planning Control Tower

Demand forecast for 19 months (2026-11 to 2028-05) for 58,219 SKU × Region × month rows, a three-tier
pipeline (Core, Advanced, Expert), and a nine-tab Streamlit control tower.

## Architecture

| Layer | Scripts | Output |
|---|---|---|
| Core | `src/01`–`05`: EDA, cleaning, anomalies, features, forecast | Core submission, 2,650,305 units |
| Advanced | `src/06`–`09`: reconciliation, unconstrained demand, macro lead/lag and leak-free features, rolling-origin backtest and LightGBM | Advanced forecast, 2,840,422 units |
| Expert | `src/10_expert_bundle.py`: P10/P50/P90 quantile models, hierarchy reconciliation, account and cycle anomalies, lag stability, EV share | `outputs/submission_final.csv` |
| Dashboard | `dashboard/app.py` + `dashboard/data_loader.py` | Nine tabs, all numbers read from outputs |

## Results

- **Advanced backtest:** LightGBM blend mean WAPE 29.2% over three rolling-origin folds, against 37.0% for Seasonal Naive (SN-12).
- **Expert uncertainty:** fold-3 P10–P90 coverage 79.6% (target 80%); P50 WAPE 29.3%.
- **Hierarchy reconciliation:** maximum discrepancy 0.00 across all levels.
- **Advanced cleaning:** 0 remaining revenue mismatches above $0.05.
- **Submission:** `outputs/submission_final.csv`, 58,219 rows aligned to `test.csv`, no nulls or negatives, 156 post-EOL rows set to zero.

## One-command pipeline

```
python run_pipeline.py --stage all        # core + advanced + expert (long: LightGBM fits)
python run_pipeline.py --stage expert     # Expert only
python run_pipeline.py --stage all --dry-run
```
Each step logs elapsed time and exit status. Pass `--raw-dir raw` (default).

## Tests

```
python tests/test_outputs.py      # or: pytest tests/test_outputs.py
```
Checks the submission (rows, nulls, negatives, integers, 156 post-EOL zeros), zero hierarchy discrepancy,
zero revenue mismatches in the Advanced cleaning report, and ordered, non-negative expert quantiles.

## Dashboard

```
pip install -r requirements.txt
streamlit run dashboard/app.py
python dashboard/smoke_test.py     # headless check of all nine tabs, filtered and unfiltered
```

Tabs: 1 Executive overview, 2 Data health, 3 Demand explorer, 4 Anomaly monitor, 5 Forecast & accuracy
(with P10–P90 band), 6 Macro lead/lag, 7 Stockouts & lost sales, 8 What-if & P90 procurement plan,
9 Lifecycle, accounts & downloads. Sidebar filters apply to every tab except the lifecycle and account
panels in Tab 9, which show all SKUs. The stockout tab applies only Product_Family, SKU_ID and Region.

## Data notes

- `raw/` is not shipped. The dashboard reads tracked copies of `test.csv` and `inventory_stockouts.csv`
  in `outputs/dashboard_inputs/`.
- `notebooks/01_eda_no_outputs.ipynb` is the EDA notebook with cell outputs removed to keep the repo small.
  The original (74 MB, with embedded outputs) is kept locally and is not tracked.
- Master-vs-transaction contradictions (PMP-004 Business_Unit, BSS-018 Launch_Date) are documented in
  `outputs/expert/account_cycle_changes.json`. Transactions are authoritative.
- Quantile sums are additive bands, not calibrated intervals for aggregates.

## Deployment

Streamlit Community Cloud: point the app at `dashboard/app.py` with `requirements.txt`. All inputs needed by the app
are tracked in the repository.
