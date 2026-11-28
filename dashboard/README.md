# Celeris Control Tower — Core Dashboard (Streamlit + Plotly)

Local, read-only dashboard over the pipeline outputs. Every number is read from files at startup; nothing is hardcoded.

## Setup (celeris environment)

```bash
pip install streamlit plotly pandas pyarrow
```

Run from the project root (the folder that contains `src/`, `outputs/`, `data/`, `raw/`):

```bash
streamlit run dashboard/app.py
```

Then open the URL Streamlit prints (default http://localhost:8501).

## Files

- `dashboard/app.py`: layout, shared sidebar filters, five tabs.
- `dashboard/data_loader.py`: all data access (`@st.cache_data` loaders and pure helpers). Add Advanced/Expert loaders here.
- `dashboard/smoke_test.py`: loads every data function, checks counts against outputs, recomputes backtest WAPE/Bias against the saved JSON, and renders the full app headless.

Smoke test (from project root):

```bash
python dashboard/smoke_test.py
```

## Inputs read

| Input | Used by |
|---|---|
| `data/processed/train_core_clean.parquet` | Executive, Demand Explorer, Anomaly Monitor, Forecast (actuals) |
| `data/processed/sku_master_clean.parquet` | Filters, Launch/EOL markers, lifecycle badges |
| `data/processed/events_calendar_clean.parquet` | Loaded (events overlay can be added) |
| `outputs/cleaning/data_health_report.json` | Data Health |
| `outputs/anomalies/anomaly_register.parquet` | Anomaly Monitor, Data Error masking in train |
| `outputs/models/core_backtest_metrics.json` | Unfiltered reference for the accuracy table |
| `outputs/models/core_backtest_predictions.parquet` | Backtest accuracy, WAPE/Bias breakdowns |
| `outputs/models/core_test_forecast.parquet` | 19-month forecast, revenue estimate |
| `outputs/features/intermittency_classes.parquet` | Intermittency badge (as of 2026-10) |
| `raw/test.csv` | Joins `Sales_Channel` and `Customer_Name` onto the forecast rows (the forecast file does not carry them) |

## Definitions

- **Clean units**: `Units_Sold` present, row not a Data Error in the anomaly register, Region present. Matches the training mask used in Step 4.
- **Historical revenue**: sum of `Revenue_USD` over clean rows with revenue present.
- **Forecast revenue**: forecast units × estimated unit price. The estimate is the SKU's latest clean 2026 price (median across regions in the latest 2026 month with data). Planned Launch SKUs have no price history, so their revenue is left blank and excluded from the revenue totals.
- **Active SKUs**: distinct SKUs with clean rows in 2025-11 to 2026-10.
- **Backtest WAPE / Bias**: recomputed on the shared filters from the predictions file. With no filters, these match `core_backtest_metrics.json` exactly (the smoke test checks this).
- **Seasonality**: average `Units_Sold` per observed order row, by calendar month.
- **Zero-order share**: share of clean rows with `Units_Sold = 0`.

## Notes

- The Data Health tab reads the cleaning JSON directly, so sidebar filters do not change it.
- Dashboard numbers are only as current as the last pipeline run. Re-run `src/02`, `03`, `04`, `05` to refresh.
