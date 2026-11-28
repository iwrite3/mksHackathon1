"""Data access for the Celeris Control Tower dashboard.

Every number shown in the app is read from pipeline outputs. Nothing is hardcoded.
Cached loaders use @st.cache_data; pure helpers below them are plain pandas.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROC = PROJECT_ROOT / "data" / "processed"
OUT = PROJECT_ROOT / "outputs"
RAW = PROJECT_ROOT / "raw"

FILTER_COLS = ["Product_Family", "SKU_ID", "Region", "Sales_Channel", "Customer_Name"]
CATEGORIES = ["Data Error", "Real Business Event", "Unexplained Outlier"]
MODEL_COLS = {"Seasonal Naive (SN-12)": "pred_SN12", "Moving Average (MA-6)": "pred_MA6",
              "LightGBM": "pred_LGBM"}
MONTHS = pd.date_range("2019-01-01", "2028-05-01", freq="MS")
HIST_END = pd.Timestamp("2026-10-01")
FCST_START = pd.Timestamp("2026-11-01")
BT_START = pd.Timestamp("2025-04-01")


# ----------------------------------------------------------------------------
# Cached loaders (pipeline outputs)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_register_raw() -> pd.DataFrame:
    return pd.read_parquet(OUT / "anomalies" / "anomaly_register.parquet")


@st.cache_data(show_spinner=False)
def load_train() -> pd.DataFrame:
    """train_core_clean with clean-value columns used by every view.

    is_clean: Units_Sold present, not a Data Error (anomaly register), Region present.
    Units_Core is Units_Sold on clean rows (NaN otherwise); Revenue_Core likewise.
    """
    cols = ["Record_ID", "Date", "SKU_ID", "Region", "Product_Family", "Customer_Name",
            "Sales_Channel", "Units_Sold", "Unit_Price_USD", "Revenue_USD"]
    t = pd.read_parquet(PROC / "train_core_clean.parquet", columns=cols)
    reg = load_register_raw()
    de_ids = set(reg.loc[reg["anomaly_category"].eq("Data Error"), "Record_ID"])
    t["is_data_error"] = t["Record_ID"].isin(de_ids)
    t["Date_dt"] = pd.to_datetime(t["Date"] + "-01")
    t["Units_Sold"] = t["Units_Sold"].astype("float64")
    t["is_clean"] = t["Units_Sold"].notna() & ~t["is_data_error"] & t["Region"].notna()
    t["units_core"] = t["Units_Sold"].where(t["is_clean"])
    t["revenue_core"] = t["Revenue_USD"].astype("float64").where(t["is_clean"] & t["Revenue_USD"].notna())
    t["is_zero_order"] = t["is_clean"] & t["Units_Sold"].eq(0)
    return t


@st.cache_data(show_spinner=False)
def load_register() -> pd.DataFrame:
    reg = load_register_raw()
    sc = load_train()[["Record_ID", "Sales_Channel"]]
    reg = reg.merge(sc, on="Record_ID", how="left")
    reg["Date_dt"] = pd.to_datetime(reg["Date"] + "-01")
    return reg


@st.cache_data(show_spinner=False)
def load_master() -> pd.DataFrame:
    return pd.read_parquet(PROC / "sku_master_clean.parquet")


@st.cache_data(show_spinner=False)
def load_events() -> pd.DataFrame:
    return pd.read_parquet(PROC / "events_calendar_clean.parquet")


@st.cache_data(show_spinner=False)
def load_health() -> dict:
    return json.loads((OUT / "cleaning" / "data_health_report.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_backtest_metrics() -> dict:
    return json.loads((OUT / "models" / "core_backtest_metrics.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_predictions() -> pd.DataFrame:
    p = pd.read_parquet(OUT / "models" / "core_backtest_predictions.parquet")
    t = load_train()[["Record_ID", "Sales_Channel", "Customer_Name"]]
    p = p.merge(t, on="Record_ID", how="left", validate="one_to_one")
    p["Date_dt"] = pd.to_datetime(p["Date"] + "-01")
    return p


@st.cache_data(show_spinner=False)
def load_intermittency() -> pd.DataFrame:
    return pd.read_parquet(OUT / "features" / "intermittency_classes.parquet")


@st.cache_data(show_spinner=False)
def load_price_table() -> pd.DataFrame:
    """Per-SKU unit price for revenue estimates.

    Primary: median of clean (non-Data-Error) positive prices in the latest 2026 month with data.
    Fallback (only when a SKU has no 2026 price): latest clean price in any year. Source is recorded.
    """
    t = load_train()
    ok = (~t["is_data_error"]) & t["Unit_Price_USD"].gt(0)
    p = t.loc[ok, ["SKU_ID", "Date", "Unit_Price_USD"]].copy()
    p["Unit_Price_USD"] = p["Unit_Price_USD"].astype("float64")
    monthly = p.groupby(["SKU_ID", "Date"], as_index=False)["Unit_Price_USD"].median()

    def latest(df: pd.DataFrame) -> pd.DataFrame:
        return df.sort_values("Date").groupby("SKU_ID", as_index=False).tail(1)

    p26 = monthly[monthly["Date"].str.startswith("2026")]
    primary = latest(p26).assign(price_source="latest clean 2026 SKU price")
    fb = latest(monthly[~monthly["SKU_ID"].isin(primary["SKU_ID"])]).assign(
        price_source="fallback: latest clean price (no 2026 price)")
    out = pd.concat([primary, fb], ignore_index=True)
    return out.rename(columns={"Unit_Price_USD": "est_unit_price_usd", "Date": "price_month"})[
        ["SKU_ID", "est_unit_price_usd", "price_month", "price_source"]]


@st.cache_data(show_spinner=False)
def load_forecast() -> pd.DataFrame:
    fc = pd.read_parquet(OUT / "models" / "core_test_forecast.parquet")
    raw = pd.read_csv(RAW / "test.csv", dtype=str, keep_default_na=False, na_values=[""],
                      usecols=["Date", "SKU_ID", "Region", "Sales_Channel", "Customer_Name"])
    keys = raw.drop_duplicates(["Date", "SKU_ID", "Region"])
    fc = fc.merge(keys, on=["Date", "SKU_ID", "Region"], how="left", validate="one_to_one")
    if len(fc) != 58219:
        raise ValueError(f"forecast rows {len(fc)} != 58219 after joining test.csv keys")
    fc = fc.merge(load_price_table(), on="SKU_ID", how="left")
    fc["Date_dt"] = pd.to_datetime(fc["Date"] + "-01")
    fc["est_revenue_usd"] = fc["Units_Sold_Forecast"] * fc["est_unit_price_usd"]
    return fc


# ----------------------------------------------------------------------------
# Pure helpers
# ----------------------------------------------------------------------------
def apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    mask = pd.Series(True, index=df.index)
    for col, vals in filters.items():
        if vals and col in df.columns:
            mask &= df[col].isin(vals)
    return df[mask]


def monthly_sum(df: pd.DataFrame, value_col: str, date_col: str = "Date_dt") -> pd.Series:
    s = df.groupby(date_col)[value_col].sum(min_count=1)
    return s.reindex(MONTHS)


def wape_bias(y: np.ndarray, p: np.ndarray) -> tuple[float | None, float | None]:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    d = y.sum()
    if d == 0 or len(y) == 0:
        return None, None
    return float(np.abs(p - y).sum() / d), float((p - y).sum() / d)


def accuracy_table(pred: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """WAPE and Bias for each model, optionally grouped by a column."""
    rows = []
    groups = [("All", pred)] if by is None else list(pred.groupby(by, observed=True))
    for key, g in groups:
        for name, col in MODEL_COLS.items():
            w, b = wape_bias(g["y"], g[col])
            rows.append({"group": key, "model": name, "WAPE": w, "Bias": b, "rows": len(g),
                         "actual_units": float(g["y"].sum())})
    return pd.DataFrame(rows)
