#!/usr/bin/env python
"""Core Step 4a: leak-free features and Syntetos-Boylan intermittency classes.

Conventions
- Missing train row = unknown, not zero (business rule 3). "Observed" months = rows present.
- Units_Core masks: NaN Units_Sold, Data Error rows (anomaly register), blank Region row.
- Every feature at origin o reads only months <= o (verified by the leakage test in main()).
- Rule 5: sales are zero after EOL_Month and before Launch_Month (applied in 05).

Writes outputs/features/intermittency_classes.parquet (as_of = backtest cutoff and final origin).
Usage (project root):  python src/04_features_core.py --raw-dir raw
"""
from __future__ import annotations

import argparse
import importlib
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
eda = importlib.import_module("01_eda_profile")

T0 = 2019 * 12                      # month index 0 = 2019-01
N_MONTHS = (2028 - 2019) * 12 + 5    # through 2028-05
HORIZON = 19
WINDOWS = (3, 6, 12, 24)
ADI_CUT, CV2_CUT = 1.32, 0.49
CUT_BACKTEST = "2025-03"
FINAL_ORIGIN = "2026-10"
STATIC_COLS = ["Product_Family", "Business_Unit", "Size_Class", "Powertrain_Application"]
NUM_FEATS = (["last_value", "months_since_last_nonzero"]
             + [f"{s}_{w}m" for w in WINDOWS for s in ("mean", "median", "std", "min", "max")]
             + ["pct_zeros_12m", "trend_ratio", "ADI", "CV2"])
CAT_FEATS = ["SKU_ID", "Region", "Product_Family", "Business_Unit", "Sales_Channel", "Customer_Name",
             "Size_Class", "Powertrain_Application", "intermittency_class"]
CLASS_LABELS = ["Smooth", "Erratic", "Intermittent", "Lumpy", "Insufficient_History", "No_Demand", "No_History"]


def mi(s: str) -> int:
    y, m = s.split("-")
    return int(y) * 12 + int(m) - 1 - T0


def ms(i: int) -> str:
    y, m = divmod(i + T0, 12)
    return f"{y}-{m + 1:02d}"


# ----------------------------------------------------------------------------
# Context: masked target matrix, series table, row tables
# ----------------------------------------------------------------------------
def derive_arrays(Y: np.ndarray) -> dict:
    S, T = Y.shape
    obs = ~np.isnan(Y)
    pos = obs & (Y > 0)
    idx = np.broadcast_to(np.arange(T), (S, T))
    Y0 = np.where(pos, Y, 0.0).astype(np.float64)
    return {"Y": Y,
            "last_obs": np.maximum.accumulate(np.where(obs, idx, -1), axis=1),
            "last_nz": np.maximum.accumulate(np.where(pos, idx, -1), axis=1),
            "cobs": np.cumsum(obs, axis=1), "cnz": np.cumsum(pos, axis=1),
            "csum": np.cumsum(Y0, axis=1), "csq": np.cumsum(Y0 ** 2, axis=1)}


def build_context(raw_dir: Path) -> dict:
    proc = PROJECT_ROOT / "data" / "processed"
    t = pd.read_parquet(proc / "train_core_clean.parquet")
    master = pd.read_parquet(proc / "sku_master_clean.parquet")
    reg = pd.read_parquet(PROJECT_ROOT / "outputs" / "anomalies" / "anomaly_register.parquet")
    te = pd.read_csv(raw_dir / "test.csv", dtype=str, keep_default_na=False, na_values=[""])
    te = te.assign(SKU_ID=eda.canon_sku(te["SKU_ID"]), Region=eda.canon_region(te["Region"]))
    assert te["Region"].notna().all() and len(te) == 58219, "test shape/region problem"

    de_ids = set(reg.loc[reg["anomaly_category"].eq("Data Error"), "Record_ID"])
    blank = t["Region"].isna()
    t = t.assign(is_data_error=t["Record_ID"].isin(de_ids), region_blank=blank)
    t["Units_Core"] = t["Units_Sold"].astype("float64").where(
        t["Units_Sold"].notna() & ~t["is_data_error"] & ~blank)
    mask_report = {
        "train_rows": int(len(t)),
        "units_null_rows": int(t["Units_Sold"].isna().sum()),
        "data_error_rows_with_units_masked": int((t["is_data_error"] & t["Units_Sold"].notna()).sum()),
        "blank_region_rows_excluded": int(blank.sum()),
        "units_core_observed_rows": int(t["Units_Core"].notna().sum()),
    }

    tr = t.loc[~blank].copy()
    series = (pd.concat([tr[["SKU_ID", "Region"]], te[["SKU_ID", "Region"]]])
              .drop_duplicates().sort_values(["SKU_ID", "Region"]).reset_index(drop=True))
    series["sid"] = np.arange(len(series))
    series = series.merge(master[["SKU_ID"] + STATIC_COLS + ["Replaces_SKU", "Launch_Month", "EOL_Month"]],
                          on="SKU_ID", how="left")
    assert series["Product_Family"].notna().all(), "series without master record"
    series["Replaces_SKU"] = series["Replaces_SKU"].fillna("")
    series = series.set_index("sid", drop=False)

    tr = tr.merge(series[["SKU_ID", "Region", "sid"]].reset_index(drop=True), on=["SKU_ID", "Region"], how="left")
    te = te.merge(series[["SKU_ID", "Region", "sid"]].reset_index(drop=True), on=["SKU_ID", "Region"], how="left")
    for df in (tr, te):
        df["m"] = (df["Date"].str[:4].astype(int) * 12 + df["Date"].str[5:7].astype(int) - 1) - T0
    assert te["sid"].notna().all() and len(te) == 58219

    S, T = len(series), N_MONTHS
    Y = np.full((S, T), np.nan)
    m_ok = tr["Units_Core"].notna()
    keys = tr.loc[m_ok, ["sid", "m"]]
    assert not keys.duplicated().any(), "duplicate (series, month) in train"
    Y[keys["sid"].to_numpy(), keys["m"].to_numpy()] = tr.loc[m_ok, "Units_Core"].to_numpy()

    cats = {}
    for c in CAT_FEATS:
        if c == "intermittency_class":
            cats[c] = CLASS_LABELS
        elif c in ("SKU_ID", "Region", "Product_Family", "Business_Unit", "Size_Class", "Powertrain_Application"):
            cats[c] = sorted(set(series[c].astype(str)))
        else:
            cats[c] = sorted(set(tr[c].astype(str)) | set(te[c].astype(str)))

    return {"Y": Y, "A": derive_arrays(Y), "series": series, "tr": tr, "te": te,
            "mask_report": mask_report, "cats": cats, "S": S}


# ----------------------------------------------------------------------------
# Origin-anchored series features (read only months <= o)
# ----------------------------------------------------------------------------
def origin_features(A: dict, o: int, series: pd.DataFrame) -> pd.DataFrame:
    Y = A["Y"]
    S = Y.shape[0]
    ar = np.arange(S)
    out: dict = {}
    lo = A["last_obs"][:, o]
    out["last_value"] = np.where(lo >= 0, Y[ar, np.maximum(lo, 0)], np.nan)
    ln = A["last_nz"][:, o]
    out["months_since_last_nonzero"] = np.where(ln >= 0, o - ln, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for w in WINDOWS:
            sub = Y[:, max(0, o - w + 1): o + 1]
            out[f"mean_{w}m"] = np.nanmean(sub, axis=1)
            out[f"median_{w}m"] = np.nanmedian(sub, axis=1)
            out[f"std_{w}m"] = np.nanstd(sub, axis=1)
            out[f"min_{w}m"] = np.nanmin(sub, axis=1)
            out[f"max_{w}m"] = np.nanmax(sub, axis=1)
        sub12 = Y[:, max(0, o - 11): o + 1]
        cnt12 = np.sum(~np.isnan(sub12), axis=1)
        zeros12 = np.sum(sub12 == 0, axis=1)
        out["pct_zeros_12m"] = np.where(cnt12 > 0, zeros12 / np.maximum(cnt12, 1), np.nan)
        out["trend_ratio"] = out["mean_3m"] / (out["mean_12m"] + 1.0)
        for c in range(12):
            cols = np.arange(c, o + 1, 12)
            out[f"smm_{c}"] = np.nanmean(Y[:, cols], axis=1) if len(cols) else np.full(S, np.nan)

    n_obs = A["cobs"][:, o].astype(float)
    n_nz = A["cnz"][:, o].astype(float)
    adi = np.where(n_nz > 0, n_obs / np.maximum(n_nz, 1.0), np.nan)
    mean_nz = np.where(n_nz > 0, A["csum"][:, o] / np.maximum(n_nz, 1.0), np.nan)
    var_nz = np.maximum(A["csq"][:, o] / np.maximum(n_nz, 1.0) - mean_nz ** 2, 0.0)
    cv2 = np.where(n_nz >= 2, var_nz / mean_nz ** 2, np.nan)
    out["ADI"] = adi
    out["CV2"] = cv2
    out["active_months"] = n_obs
    out["nonzero_months"] = n_nz
    out["intermittency_class"] = np.select(
        [n_obs == 0, n_nz == 0, n_nz < 2,
         (adi < ADI_CUT) & (cv2 < CV2_CUT), (adi < ADI_CUT) & (cv2 >= CV2_CUT),
         (adi >= ADI_CUT) & (cv2 < CV2_CUT)],
        ["No_History", "No_Demand", "Insufficient_History", "Smooth", "Erratic", "Intermittent"],
        default="Lumpy")
    F = pd.DataFrame(out, index=pd.RangeIndex(S))
    F["inherited_from"] = ""

    # Planned launches with no history inherit history features from Replaces_SKU.
    feat_cols = [c for c in F.columns if c not in ("inherited_from", "active_months", "nonzero_months")]
    for sid in np.where(n_obs == 0)[0]:
        row = series.loc[sid]
        rep = row["Replaces_SKU"]
        if not rep:
            continue
        cand = series[series["SKU_ID"] == rep]
        if cand.empty:
            continue
        same = cand[cand["Region"] == row["Region"]]
        if len(same) and n_obs[int(same["sid"].iloc[0])] > 0:
            src = int(same["sid"].iloc[0])
        else:
            best = cand.assign(n=n_obs[cand["sid"].to_numpy()]).sort_values("n", ascending=False)
            if best["n"].iloc[0] <= 0:
                continue
            src = int(best["sid"].iloc[0])
        F.loc[sid, feat_cols] = F.loc[src, feat_cols].values
        F.loc[sid, "inherited_from"] = f"{rep}|{series.loc[src, 'Region']}"
    return add_static(F, series)


def sample_features(A: dict, F: pd.DataFrame, rows: pd.DataFrame, o: int, cats: dict) -> pd.DataFrame:
    """Feature rows for target months in rows (must satisfy 1 <= m - o <= 19)."""
    sid = rows["sid"].to_numpy(dtype=int)
    m = rows["m"].to_numpy(dtype=int)
    h = m - o
    if not ((h >= 1) & (h <= HORIZON)).all():
        raise ValueError("horizon outside 1..19 for origin")
    cal = (m + T0) % 12
    j0 = o - ((o - cal) % 12)          # same calendar month inside the last 12 observed months
    X = pd.DataFrame(index=pd.RangeIndex(len(rows)))
    X["horizon"] = h
    X["Month"] = cal + 1
    X["Quarter"] = cal // 3 + 1
    X["Year"] = (m + T0) // 12
    X["month_sin"] = np.sin(2 * np.pi * cal / 12)
    X["month_cos"] = np.cos(2 * np.pi * cal / 12)
    for c in NUM_FEATS:
        X[c] = F[c].to_numpy()[sid]
    X["snaive_12m"] = A["Y"][sid, j0]
    smm = F[[f"smm_{c}" for c in range(12)]].to_numpy()
    X["seasonal_month_mean"] = smm[sid, cal]
    X["intermittency_class"] = F["intermittency_class"].to_numpy()[sid]
    X["SKU_ID"] = rows["SKU_ID"].to_numpy()
    X["Region"] = rows["Region"].to_numpy()
    for c in ("Product_Family", "Business_Unit", "Size_Class", "Powertrain_Application"):
        X[c] = F[c].to_numpy()[sid]
    X["Sales_Channel"] = rows["Sales_Channel"].to_numpy()
    X["Customer_Name"] = rows["Customer_Name"].to_numpy()
    for c in CAT_FEATS:
        X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
    return X


def add_static(F: pd.DataFrame, series: pd.DataFrame) -> pd.DataFrame:
    F = F.copy()
    for c in STATIC_COLS:
        F[c] = series[c].to_numpy()
    return F


# ----------------------------------------------------------------------------
# main: intermittency output + leakage test
# ----------------------------------------------------------------------------
def intermittency_table(ctx: dict, origins: dict) -> pd.DataFrame:
    parts = []
    for label, o in origins.items():
        F = origin_features(ctx["A"], o, ctx["series"])
        keys = ctx["series"][["SKU_ID", "Region"]].reset_index(drop=True)
        part = pd.concat([keys, F[["active_months", "nonzero_months", "ADI", "CV2",
                                   "intermittency_class", "inherited_from"]]], axis=1)
        part.insert(2, "as_of", label)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def leakage_test(ctx: dict, o: int) -> dict:
    rng = np.random.default_rng(0)
    Y2 = ctx["Y"].copy()
    Y2[:, o + 1:] = rng.integers(0, 10_000, size=Y2[:, o + 1:].shape).astype(float)
    A2 = derive_arrays(Y2)
    F1 = origin_features(ctx["A"], o, ctx["series"])
    F2 = origin_features(A2, o, ctx["series"])
    num_equal = np.allclose(F1[NUM_FEATS + ["smm_0"]].to_numpy(float), F2[NUM_FEATS + ["smm_0"]].to_numpy(float),
                            equal_nan=True)
    cls_equal = bool((F1["intermittency_class"] == F2["intermittency_class"]).all())
    val = ctx["tr"][(ctx["tr"]["m"] > o) & (ctx["tr"]["m"] <= o + HORIZON)].head(20000)
    X1 = sample_features(ctx["A"], F1, val, o, ctx["cats"])
    X2 = sample_features(A2, F2, val, o, ctx["cats"])
    X1n = X1.drop(columns=CAT_FEATS).to_numpy(float)
    X2n = X2.drop(columns=CAT_FEATS).to_numpy(float)
    samp_equal = np.allclose(X1n, X2n, equal_nan=True)
    return {"origin": ms(o), "series_features_unchanged_after_future_perturbation": bool(num_equal and cls_equal),
            "sample_features_unchanged_after_future_perturbation": bool(samp_equal),
            "sample_rows_checked": int(len(val))}


def main() -> None:
    ap = argparse.ArgumentParser(description="Core Step 4a: features and intermittency classes.")
    ap.add_argument("--raw-dir", default="raw")
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir) if Path(args.raw_dir).is_absolute() else PROJECT_ROOT / args.raw_dir
    out_dir = PROJECT_ROOT / "outputs" / "features"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)

    ctx = build_context(raw_dir)
    print("== Target masking (Units_Core) ==")
    for k, v in ctx["mask_report"].items():
        print(f"  {k}: {v:,}")
    print(f"  series (SKU,Region): {ctx['S']:,}  | train series: {ctx['tr'].sid.nunique():,}  "
          f"| test series: {ctx['te'].sid.nunique():,}  | test series with no train history: "
          f"{len(set(ctx['te'].sid) - set(ctx['tr'].sid)):,}")

    origins = {ms(mi(CUT_BACKTEST)): mi(CUT_BACKTEST), ms(mi(FINAL_ORIGIN)): mi(FINAL_ORIGIN)}
    inter = intermittency_table(ctx, {CUT_BACKTEST: mi(CUT_BACKTEST), FINAL_ORIGIN: mi(FINAL_ORIGIN)})
    inter.to_parquet(out_dir / "intermittency_classes.parquet", index=False)
    print("\n== Intermittency classes (per series) ==")
    print(inter.groupby(["as_of", "intermittency_class"]).size().unstack(0).fillna(0).astype(int).to_string())
    inh = inter[inter["inherited_from"] != ""]
    print(f"\n  series with inherited history (Replaces_SKU): {len(inh)} rows")
    print(inh.head(10).to_string(index=False))

    print("\n== Leakage test (features at origin must not change when future actuals change) ==")
    res = leakage_test(ctx, mi(CUT_BACKTEST))
    for k, v in res.items():
        print(f"  {k}: {v}")
    assert res["series_features_unchanged_after_future_perturbation"], "series feature leakage"
    assert res["sample_features_unchanged_after_future_perturbation"], "sample feature leakage"
    print("  LEAKAGE TEST PASSED")
    print(f"\nWrote {out_dir / 'intermittency_classes.parquet'}")


if __name__ == "__main__":
    main()
