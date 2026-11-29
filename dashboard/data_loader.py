"""Data access for the Celeris Control Tower dashboard (Advanced pipeline).

Every number shown in the app is read from pipeline outputs. Nothing is hardcoded.
Cached loaders use @st.cache_data; helpers below them are plain pandas.

Clean rows (Advanced): a row is usable when its units are known (row_status is not
blank_units_unrecoverable) and its Region is present. Advanced Step 1 corrected the
Core Data Error rows (remaining revenue mismatch = 0), so Data Error no longer excludes
rows; the register keeps those 3,097 rows for audit.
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
INPUTS = OUT / "dashboard_inputs"          # tracked copies of test.csv and inventory_stockouts.csv (raw/ is not shipped)
FEAT = OUT / "features"
MODELS = OUT / "models"

FILTER_COLS = ["Product_Family", "SKU_ID", "Region", "Sales_Channel", "Customer_Name"]
CATEGORIES = ["Data Error", "Real Business Event", "Unexplained Outlier"]
# display name -> (key in advanced_backtest_metrics.json table, prediction column)
MODEL_COLS = {
    "Seasonal Naive (SN-12)": ("SN12", "p_SN12"),
    "Moving Average (MA-6)": ("MA6", "p_MA6"),
    "SBA": ("SBA", "p_SBA"),
    "TSB": ("TSB", "p_TSB"),
    "LightGBM L1": ("LGBM_L1", "p_LGBM_L1"),
    "LightGBM Tweedie": ("LGBM_TW", "p_LGBM_TW"),
    "LightGBM Blend": ("LGBM_BLEND", "p_LGBM_BLEND"),
}
PRED_COL_BY_KEY = {v[0]: v[1] for v in MODEL_COLS.values()}
FOLD_LABELS = {"Fold 1 (cutoff 2024-03)": "fold1", "Fold 2 (cutoff 2024-09)": "fold2",
               "Fold 3 (cutoff 2025-03)": "fold3"}
INTER_NAMES = {0: "No_History", 1: "No_Demand", 2: "Insufficient_History", 3: "Smooth", 4: "Erratic",
               5: "Intermittent", 6: "Lumpy"}
MONTHS = pd.date_range("2019-01-01", "2028-05-01", freq="MS")
HIST_END = pd.Timestamp("2026-10-01")
FCST_START = pd.Timestamp("2026-11-01")
BT_START = pd.Timestamp("2024-04-01")          # earliest rolling-origin validation month (fold 1)
FORECAST_ROWS = 58219


# ----------------------------------------------------------------------------
# Cached loaders (pipeline outputs)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_register_raw() -> pd.DataFrame:
    return pd.read_parquet(OUT / "anomalies" / "anomaly_register_advanced.parquet")


@st.cache_data(show_spinner=False)
def load_train() -> pd.DataFrame:
    cols = ["Record_ID", "Date", "SKU_ID", "Region", "Product_Family", "Customer_Name", "Sales_Channel",
            "Units_Sold", "Units_Clean", "Units_Unconstrained", "unconstrained_source", "row_status",
            "Unit_Price_USD", "True_Unit_Price_USD", "Revenue_USD", "Lost_Units_Est"]
    t = pd.read_parquet(PROC / "train_unconstrained_advanced.parquet", columns=cols)
    reg = load_register_raw()
    de_ids = set(reg.loc[reg["anomaly_category"].eq("Data Error"), "Record_ID"].dropna())
    t["is_data_error"] = t["Record_ID"].isin(de_ids)
    t["Date_dt"] = pd.to_datetime(t["Date"] + "-01")
    t["is_clean"] = t["row_status"].ne("blank_units_unrecoverable") & t["Region"].notna()
    t["units_actual"] = t["Units_Clean"].astype("float64").where(t["is_clean"])
    t["units_unc"] = t["Units_Unconstrained"].astype("float64").where(t["is_clean"])
    t["revenue_actual"] = t["Revenue_USD"].astype("float64").where(t["is_clean"] & t["Revenue_USD"].notna())
    t["revenue_unc"] = (t["Units_Unconstrained"] * t["True_Unit_Price_USD"]).where(t["is_clean"])
    t["is_zero_order"] = t["is_clean"] & t["row_status"].eq("observed_zero")
    t["is_documented_stockout"] = t["unconstrained_source"].eq("documented_stockout_requested")
    return t


@st.cache_data(show_spinner=False)
def load_register() -> pd.DataFrame:
    reg = load_register_raw()
    sc = load_train()[["Record_ID", "Sales_Channel"]].dropna(subset=["Record_ID"]).drop_duplicates("Record_ID")
    reg = reg.merge(sc, on="Record_ID", how="left")
    reg["Date_dt"] = pd.to_datetime(reg["Date"] + "-01")
    return reg


@st.cache_data(show_spinner=False)
def load_master() -> pd.DataFrame:
    return pd.read_parquet(PROC / "sku_master_advanced.parquet")


@st.cache_data(show_spinner=False)
def load_events() -> pd.DataFrame:
    return pd.read_parquet(PROC / "events_calendar_clean.parquet")


@st.cache_data(show_spinner=False)
def load_health() -> dict:
    return json.loads((OUT / "cleaning" / "data_health_report.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_adv_report() -> dict:
    return json.loads((OUT / "cleaning" / "advanced_cleaning_report.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_backtest_metrics() -> dict:
    return json.loads((MODELS / "advanced_backtest_metrics.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_predictions() -> pd.DataFrame:
    p = pd.read_parquet(MODELS / "advanced_backtest_predictions.parquet")
    t = load_train()[["Date", "SKU_ID", "Region", "Product_Family", "Sales_Channel", "Customer_Name"]]
    p = p.merge(t, on=["Date", "SKU_ID", "Region"], how="left", validate="many_to_one")
    p["horizon"] = p["t"] - p["origin"]
    p["intermittency_class"] = p["intermittency_code"].map(INTER_NAMES)
    p["Date_dt"] = pd.to_datetime(p["Date"] + "-01")
    return p


@st.cache_data(show_spinner=False)
def load_price_table() -> pd.DataFrame:
    """Per-SKU unit price for revenue estimates (True_Unit_Price_USD, reconciled in Advanced Step 1).

    1. latest clean 2026 month for the SKU (median across regions; prices are identical across regions)
    2. fallback: latest clean month in any year (SKU has no 2026 price)
    3. inherited: planned-launch SKU with no history inherits the Replaces_SKU price
    """
    t = load_train()
    ok = t["is_clean"] & t["True_Unit_Price_USD"].gt(0)
    p = t.loc[ok, ["SKU_ID", "Date", "True_Unit_Price_USD"]]
    monthly = p.groupby(["SKU_ID", "Date"], as_index=False)["True_Unit_Price_USD"].median()

    def latest(df: pd.DataFrame) -> pd.DataFrame:
        return df.sort_values("Date").groupby("SKU_ID", as_index=False).tail(1)

    primary = latest(monthly[monthly["Date"].str.startswith("2026")]).assign(
        price_source="latest clean 2026 SKU price")
    fallback = latest(monthly[~monthly["SKU_ID"].isin(primary["SKU_ID"])]).assign(
        price_source="fallback: latest clean price (no 2026 price)")
    out = pd.concat([primary, fallback], ignore_index=True)
    master = load_master().set_index("SKU_ID")
    have = dict(zip(out["SKU_ID"], out["True_Unit_Price_USD"]))
    extra = []
    for sku in master.index:
        if sku in have:
            continue
        rep = master.loc[sku, "Replaces_SKU"]
        if isinstance(rep, str) and rep in have:
            extra.append({"SKU_ID": sku, "Date": out.loc[out["SKU_ID"].eq(rep), "Date"].iloc[0],
                          "True_Unit_Price_USD": have[rep],
                          "price_source": f"inherited from Replaces_SKU {rep} (planned launch)"})
    if extra:
        out = pd.concat([out, pd.DataFrame(extra)], ignore_index=True)
    return out.rename(columns={"True_Unit_Price_USD": "est_unit_price_usd", "Date": "price_month"})[
        ["SKU_ID", "est_unit_price_usd", "price_month", "price_source"]]


@st.cache_data(show_spinner=False)
def load_forecast() -> pd.DataFrame:
    fc = pd.read_parquet(MODELS / "advanced_test_forecast.parquet")
    raw = pd.read_csv(INPUTS / "test.csv", dtype=str, keep_default_na=False, na_values=[""],
                      usecols=["Date", "SKU_ID", "Region", "Sales_Channel", "Customer_Name"])
    keys = raw.drop_duplicates(["Date", "SKU_ID", "Region"])
    fc = fc.merge(keys, on=["Date", "SKU_ID", "Region"], how="left", validate="one_to_one")
    if len(fc) != FORECAST_ROWS:
        raise ValueError(f"forecast rows {len(fc)} != {FORECAST_ROWS}")
    fc = fc.merge(load_price_table(), on="SKU_ID", how="left", validate="many_to_one")
    fc["Date_dt"] = pd.to_datetime(fc["Date"] + "-01")
    fc["est_revenue_usd"] = fc["Units_Sold_Forecast"] * fc["est_unit_price_usd"]
    return fc


@st.cache_data(show_spinner=False)
def load_inventory() -> pd.DataFrame:
    inv = pd.read_csv(INPUTS / "inventory_stockouts.csv")
    fam = load_master().set_index("SKU_ID")["Product_Family"]
    inv["Product_Family"] = inv["SKU_ID"].map(fam)
    inv["Date_dt"] = pd.to_datetime(inv["Date"] + "-01")
    t = load_train()[["Date", "SKU_ID", "Region", "True_Unit_Price_USD"]]
    inv = inv.merge(t, on=["Date", "SKU_ID", "Region"], how="left", validate="many_to_one")
    price = load_price_table().set_index("SKU_ID")
    fallback = inv["SKU_ID"].map(price["est_unit_price_usd"])
    inv["unit_price_used"] = inv["True_Unit_Price_USD"].fillna(fallback)
    inv["price_source"] = np.where(inv["True_Unit_Price_USD"].notna(), "train True_Unit_Price_USD",
                                   "SKU price table fallback")
    inv["lost_revenue_usd"] = inv["Lost_Units"] * inv["unit_price_used"]
    return inv


@st.cache_data(show_spinner=False)
def load_macro_matrix() -> pd.DataFrame:
    return pd.read_csv(FEAT / "macro_lead_lag_matrix.csv")


@st.cache_data(show_spinner=False)
def load_macro_summary() -> dict:
    return json.loads((FEAT / "macro_lead_lag_summary.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_macro_clean() -> pd.DataFrame:
    m = pd.read_parquet(PROC / "macro_indicators_clean.parquet")
    m["Date_dt"] = pd.to_datetime(m["Date_canon"] + "-01")
    return m


@st.cache_data(show_spinner=False)
def load_importance() -> dict:
    return json.loads((MODELS / "advanced_backtest_metrics.json").read_text(encoding="utf-8"))["top25_gain"]


# ----------------------------------------------------------------------------
# Expert loaders
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_expert() -> pd.DataFrame:
    e = pd.read_parquet(MODELS / "expert_test_forecast.parquet")
    e["Date_dt"] = pd.to_datetime(e["Date"] + "-01")
    e["est_revenue_usd"] = e["Units_Sold_Forecast"] * e["True_Unit_Price_USD"]
    return e


@st.cache_data(show_spinner=False)
def load_quantile_metrics() -> dict:
    return json.loads((MODELS / "expert_quantile_metrics.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_hierarchy() -> dict:
    return json.loads((MODELS / "hierarchy_reconciliation.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_account_cycles() -> dict:
    return json.loads((OUT / "expert" / "account_cycle_changes.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def load_customer_switches() -> pd.DataFrame:
    return pd.read_csv(OUT / "expert" / "customer_switches.csv")


@st.cache_data(show_spinner=False)
def load_lag_ev() -> dict:
    return json.loads((OUT / "expert" / "lag_stability_ev_report.json").read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def pmi_elasticity() -> dict:
    """Per-family log-log slope of average unconstrained units per active row on ISM_Manufacturing_PMI (history)."""
    t = load_train()
    d = t[t["units_unc"].notna() & t["units_unc"].gt(0)]
    avg = d.groupby(["Product_Family", "Date_dt"])["units_unc"].mean().reset_index()
    m = load_macro_clean()[["Date_dt", "ISM_Manufacturing_PMI"]].dropna()
    hist = m[m["Date_dt"] <= HIST_END]
    out = {"elasticity": {}, "r": {}, "n": {}}
    for fam, g in avg.groupby("Product_Family"):
        j = g.merge(hist, on="Date_dt")
        j = j[(j["units_unc"] > 0) & (j["ISM_Manufacturing_PMI"] > 0)]
        if len(j) > 2 and j["ISM_Manufacturing_PMI"].std() > 0:
            x = np.log(j["ISM_Manufacturing_PMI"].to_numpy(float))
            y = np.log(j["units_unc"].to_numpy(float))
            out["elasticity"][fam] = float(np.polyfit(x, y, 1)[0])
            out["r"][fam] = float(np.corrcoef(x, y)[0, 1])
        else:
            out["elasticity"][fam], out["r"][fam] = 0.0, float("nan")
        out["n"][fam] = int(len(j))
    fut = m[m["Date_dt"] >= FCST_START]
    out["pmi_forecast_mean"] = float(fut["ISM_Manufacturing_PMI"].mean())
    out["pmi_history_mean"] = float(hist["ISM_Manufacturing_PMI"].mean())
    return out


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


def first_active(*series: pd.Series):
    firsts = [s.first_valid_index() for s in series if s is not None]
    firsts = [f for f in firsts if f is not None]
    return min(firsts) if firsts else None


def wape_bias(y, p) -> tuple[float | None, float | None]:
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    d = y.sum()
    if d == 0 or len(y) == 0:
        return None, None
    return float(np.abs(p - y).sum() / d), float((p - y).sum() / d)


def accuracy_table(pred: pd.DataFrame, by: str | None = None, models: list[str] | None = None) -> pd.DataFrame:
    """WAPE and Bias for each model (rule-5-adjusted predictions), optionally grouped."""
    names = models or list(MODEL_COLS)
    rows = []
    groups = [("All", pred)] if by is None else list(pred.groupby(by, observed=True))
    for key, g in groups:
        for name in names:
            col = MODEL_COLS[name][1]
            w, b = wape_bias(g["y"], g[col])
            rows.append({"group": key, "model": name, "WAPE": w, "Bias": b, "rows": len(g),
                         "actual_units": float(g["y"].sum())})
    return pd.DataFrame(rows)
