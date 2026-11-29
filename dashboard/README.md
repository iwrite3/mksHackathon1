# Celeris Control Tower: Advanced Dashboard

Seven-tab Streamlit app over the Advanced pipeline outputs. Every number is read from files in `data/processed/` and `outputs/`; nothing is typed into the code.

## Run

From the project root (`celeris` conda environment):

```
streamlit run dashboard/app.py
```

Smoke test (loaders, backtest recomputed against the saved JSON, forecast checks, full headless render of all seven tabs, filtered and unfiltered):

```
python dashboard/smoke_test.py
```

## Tabs

| # | Tab | What it shows |
|---|-----|---------------|
| 1 | Executive Overview | Shipped (`Units_Clean`) vs unconstrained demand on history, transitioning into the 19-month forecast; KPIs; mix by family, region and channel |
| 2 | Data Health | Core cleaning report and Advanced reconciliation (before/after counts, rule counts) |
| 3 | Demand Explorer | Drill-down Product_Family → SKU → Region → Customer; SKU lifecycle markers; seasonality; zero-order share |
| 4 | Anomaly Monitor | Advanced anomaly register by category and type; per-SKU/Region flagged series |
| 5 | Forecast & Accuracy | Three-fold backtest (SN-12, MA-6, SBA, TSB, LightGBM L1/Tweedie/Blend); fold selector incl. 3-Fold Mean; WAPE and Bias by family, region, intermittency class and horizon; Top-15 feature importance |
| 6 | Macro Lead/Lag (optional) | Pearson heatmap (7 families × 8 indicators) with metric and lag controls; EV vs ICE dual-axis chart; slopes from the summary JSON |
| 7 | Stockouts & Lost Sales (optional) | Stockout months, lost and backordered units, fill rate, estimated lost revenue; requested vs shipped with the lost gap shaded; lost units by reason, family and region |

## Sidebar filters

Product_Family, SKU_ID, Region, Sales_Channel and Customer_Name apply to every tab, with these exceptions:

- **Tab 2 (Data Health)** is pipeline-wide and ignores filters.
- **Tab 6 (Macro)** applies only Product_Family, because macro indicators have no SKU, region or channel.
- **Tab 7 (Stockouts)** applies only Product_Family, SKU_ID and Region, because the inventory file has no Sales_Channel or Customer_Name.

## Inputs

| File | Used by |
|------|---------|
| `data/processed/train_unconstrained_advanced.parquet` | Tabs 1, 3, 4, 6 (EV chart) |
| `data/processed/sku_master_advanced.parquet` | Filters, Tab 3 lifecycle, Tab 6 |
| `data/raw/inventory_stockouts.csv` | Tab 7 |
| `outputs/anomalies/anomaly_register_advanced.parquet` | Tab 4 |
| `outputs/cleaning/data_health_report.json` | Tab 2 (Core) |
| `outputs/cleaning/advanced_cleaning_report.json` | Tab 2 (Advanced) |
| `outputs/models/advanced_test_forecast.parquet` | Tabs 1, 5 |
| `outputs/models/advanced_backtest_predictions.parquet` | Tab 5 |
| `outputs/models/advanced_backtest_metrics.json` | Tab 5 (table, breakdowns, top-25 gain) |
| `outputs/features/macro_lead_lag_matrix.csv` | Tab 6 |
| `outputs/features/macro_lead_lag_summary.json` | Tab 6 (best lead, EV trend slopes) |
| `data/processed/macro_indicators_clean.parquet` | Tab 6 |

## Definitions

- **Shipped vs unconstrained:** `Units_Clean` is what shipped; `Units_Unconstrained` is demand including documented stockout losses.
- **Stockout month (Tab 7):** an inventory row with `Lost_Units > 0`. `Stockout_Days` is positive on every row, so it cannot define a stockout.
- **Lost revenue:** `Lost_Units` × `True_Unit_Price_USD`. Rows with no training match use the SKU price table.
- **Inventory identity:** `Requested + Carried_In = Shipped + Lost + Backordered` on every row.
- **Lost units vs Requested minus sold:** Tab 7 uses inventory-file `Lost_Units`. That total differs from the documented-stockout gap in the training data, which is measured against sales.
- **WAPE** = Σ|y − p| / Σy. **Bias** = Σ(p − y) / Σy.
- **Rule 5:** forecast is zero after an SKU's EOL month and before its launch month.
- **Planned launches** (PMP-020, PTC-029, THM-012) inherit the Replaces_SKU latest clean 2026 price.
- **Macro correlations** are hypotheses: trending series inflate correlation through shared shocks, so treat them as signals, not drivers.
