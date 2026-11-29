# Project: Celeris Automobili Industrial — Demand Forecasting & Planning Control Tower

**Current Stage: EXPERT — Final Polish (9-Tab Dashboard, One-Command Pipeline, Tests & Submission Package).**


## Working Style & Guardrails
- **Tiered execution:** We are building strictly step-by-step: **Core → Advanced → Expert**, one module at a time. Do NOT implement future tiers or next steps unless explicitly asked.
- **No guessing or hallucinating:** Never assume column values, date formats, or anomalies without running code on the actual CSVs first. Always print counts and 3–5 sample rows for every issue found.
- **Raw data is immutable:** Never modify or overwrite anything in `data/raw/`. Save all cleaned tables to `data/processed/` and reports/metrics to `outputs/`.
- **Code organization:**
  - Put reproducible pipeline logic in `src/` (numbered scripts: `01_eda_profile.py`, `02_clean.py`, etc.).
  - Put visual exploration in `notebooks/` (`.ipynb` files that read from `data/` and `outputs/`).
  - Save machine-readable summaries (`.json` / `.csv`) alongside charts so the dashboard and review steps can consume them directly.
- **Environment:** Use the `celeris` Conda environment (Python 3.11). Prefer vectorized pandas/numpy over slow Python row loops.

## Authoritative Business Rules (from Problem Statement)
1. **Date is authoritative:** If `Year` or `Month` disagrees with `Date`, trust `Date`.
2. **Duplicate `Record_ID`:** Loaded twice — keep the row with the latest `Load_Timestamp`.
3. **Zeros vs. missing rows:** `Units_Sold = 0` means no order. A missing row is **not** a zero.
4. **Pricing:** Prices are per SKU, in USD, identical across all regions, and change only on Jan 1 (except surcharges listed in `events_calendar.csv`).
5. **Product lifecycle:** No valid sales after an SKU's `EOL_Date` or before a planned launch's `Launch_Date`.
6. **Ordering cycles:** Customers order on their own cadence (monthly, bi-monthly, quarterly, etc.), which can shift over time.
7. **Target definition:** Forecast **unconstrained demand** for every row in `test.csv` (2026-11 to 2028-05, 19 months). Submission `Units_Sold_Forecast` must be non-negative integers with zero blanks and exact row alignment to `test.csv`.
8. **Errors vs. Real Events:** Always separate data errors (fix them) from real business events like disruptions, stockouts, one-off orders, or account switches (model/flag and explain them).

## Verification Requirement
- Before declaring any script done, run it end-to-end and report exact row counts, null checks, and any edge cases encountered.