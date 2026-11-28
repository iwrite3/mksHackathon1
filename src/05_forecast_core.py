#!/usr/bin/env python
"""Core Step 4b: 2 baselines + global LightGBM, 19-month backtest, full-history refit, Core submission.

Backtest: cutoff 2025-03 (origin), validation 2025-04..2026-10 (19 months), clean rows only.
Final:    origin 2026-10, forecast test.csv 2026-11..2028-05 (19 months).
Rule 5 is applied to every model: zero after EOL_Month and before Launch_Month.
Usage (project root):  python src/05_forecast_core.py --raw-dir raw
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
ft = importlib.import_module("04_features_core")

CUT_BT = ft.mi(ft.CUT_BACKTEST)     # origin 2025-03
FINAL_O = ft.mi(ft.FINAL_ORIGIN)    # origin 2026-10
HORIZON = ft.HORIZON
ORIGIN_START = ft.mi("2019-06")
ORIGIN_STRIDE = 3
ROUNDS = 400
OBJECTIVES = ["tweedie", "regression_l1"]
PLANNED = ["PMP-020", "PTC-029", "THM-012"]


def fit(X: pd.DataFrame, y: np.ndarray, objective: str):
    params = dict(objective=objective, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  verbose=-1, num_threads=2, seed=42)
    if objective == "tweedie":
        params["tweedie_variance_power"] = 1.5
    return lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=ROUNDS)


def training_set(ctx: dict, last_target: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Multi-origin samples. Every target month is <= last_target, so nothing after the origin cutoff is used."""
    tr = ctx["tr"]
    tr = tr[tr["Units_Core"].notna()]
    Xs, ys = [], []
    for o in range(ORIGIN_START, last_target, ORIGIN_STRIDE):
        sel = tr[(tr["m"] > o) & (tr["m"] <= min(o + HORIZON, last_target))]
        if sel.empty:
            continue
        F = ft.origin_features(ctx["A"], o, ctx["series"])
        Xs.append(ft.sample_features(ctx["A"], F, sel, o, ctx["cats"]))
        ys.append(sel["Units_Core"].to_numpy(float))
    return pd.concat(Xs, ignore_index=True), np.concatenate(ys)


def baselines(Xr: pd.DataFrame, F: pd.DataFrame, series: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """SN-12: same calendar month in last 12 observed months, else trailing 6m mean.
       MA-6: trailing 6m mean, else 12m mean, else family-region mean of 12m means (all as of origin)."""
    fam = F["Product_Family"].astype(str).to_numpy()
    reg = series["Region"].astype(str).to_numpy()
    fr = pd.Series(F["mean_12m"].to_numpy(float),
                   index=pd.MultiIndex.from_arrays([fam, reg])).groupby(level=[0, 1]).mean()
    fr_row = fr.reindex(pd.MultiIndex.from_arrays([Xr["Product_Family"].astype(str).to_numpy(),
                                                   Xr["Region"].astype(str).to_numpy()])).to_numpy(float)
    m6 = Xr["mean_6m"].to_numpy(float)
    m12 = Xr["mean_12m"].to_numpy(float)
    ma6 = np.where(np.isnan(m6), np.where(np.isnan(m12), fr_row, m12), m6)
    sn = Xr["snaive_12m"].to_numpy(float)
    snaive = np.where(np.isnan(sn), ma6, sn)
    return snaive, ma6


def apply_rule5(pred: np.ndarray, rows: pd.DataFrame, series: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sid = rows["sid"].to_numpy(dtype=int)
    eol = pd.Series(series["EOL_Month"].to_numpy()[sid]).fillna("").astype(str).to_numpy()
    launch = pd.Series(series["Launch_Month"].to_numpy()[sid]).fillna("").astype(str).to_numpy()
    date = rows["Date"].to_numpy().astype(str)
    post = (eol != "") & (date > eol)
    pre = (launch != "") & (date < launch)
    out = np.where(post | pre, 0.0, np.clip(pred, 0.0, None))
    return np.rint(out).astype("int64"), post, pre


def wape_bias(y: np.ndarray, p: np.ndarray) -> dict:
    d = float(np.sum(y))
    err = float(np.sum(np.abs(p - y)))
    bias = float(np.sum(p - y))
    return {"WAPE": round(err / d, 4) if d else None, "Bias": round(bias / d, 4) if d else None,
            "actual_units": d, "rows": int(len(y))}


def breakdown(ev: pd.DataFrame, model_col: str, group: str | None) -> dict:
    if group is None:
        return {"overall": wape_bias(ev["y"].to_numpy(float), ev[model_col].to_numpy(float))}
    out = {}
    for k, g in ev.groupby(group, observed=True):
        out[str(k)] = wape_bias(g["y"].to_numpy(float), g[model_col].to_numpy(float))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Core Step 4b: forecasting, backtest and submission.")
    ap.add_argument("--raw-dir", default="raw")
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir) if Path(args.raw_dir).is_absolute() else PROJECT_ROOT / args.raw_dir
    out_dir = PROJECT_ROOT / "outputs" / "models"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    t0 = time.time()

    ctx = ft.build_context(raw_dir)
    A, series, cats = ctx["A"], ctx["series"], ctx["cats"]

    # ---------------- Backtest: cutoff 2025-03, validation 2025-04..2026-10 ----------------
    Xb, yb = training_set(ctx, CUT_BT)
    print(f"[backtest] training rows: {len(Xb):,} (targets <= {ft.ms(CUT_BT)}; origins every {ORIGIN_STRIDE} months)"
          f"  [{time.time() - t0:.0f}s]")
    tr = ctx["tr"]
    val = tr[(tr["m"] > CUT_BT) & (tr["m"] <= CUT_BT + HORIZON) & tr["Units_Core"].notna()].copy()
    val_all_sids = val["sid"].nunique()
    print(f"[backtest] validation rows (clean, {ft.ms(CUT_BT + 1)}..{ft.ms(CUT_BT + HORIZON)}): {len(val):,}"
          f" across {val_all_sids:,} series")
    F_bt = ft.origin_features(A, CUT_BT, series)
    Xv = ft.sample_features(A, F_bt, val, CUT_BT, cats)
    sn_raw, ma6_raw = baselines(Xv, F_bt, series)

    lgb_val, lgb_models = {}, {}
    for obj in OBJECTIVES:
        mdl = fit(Xb, yb, obj)
        lgb_models[obj] = mdl
        lgb_val[obj] = mdl.predict(Xv)
        print(f"[backtest] trained {obj} ({ROUNDS} rounds)  [{time.time() - t0:.0f}s]")

    sn, _, _ = apply_rule5(sn_raw, val, series)
    ma6, _, _ = apply_rule5(ma6_raw, val, series)
    lg = {obj: apply_rule5(lgb_val[obj], val, series)[0] for obj in OBJECTIVES}
    y = val["Units_Core"].to_numpy(float)
    obj_wape = {obj: wape_bias(y, lg[obj].astype(float))["WAPE"] for obj in OBJECTIVES}
    best = min(obj_wape, key=obj_wape.get)
    print(f"[backtest] LGBM objective WAPE on validation: {obj_wape}  -> selected: {best}")

    ev = pd.DataFrame({
        "Record_ID": val["Record_ID"].to_numpy(), "Date": val["Date"].to_numpy(),
        "SKU_ID": val["SKU_ID"].to_numpy(), "Region": val["Region"].to_numpy(),
        "Product_Family": Xv["Product_Family"].astype(str).to_numpy(),
        "horizon": Xv["horizon"].to_numpy(), "intermittency_class": Xv["intermittency_class"].astype(str).to_numpy(),
        "y": y, "pred_SN12": sn, "pred_MA6": ma6, "pred_LGBM": lg[best],
        "pred_LGBM_tweedie": lg["tweedie"], "pred_LGBM_regression_l1": lg["regression_l1"]})
    model_cols = {"Baseline_SN12": "pred_SN12", "Baseline_MA6": "pred_MA6", "Model_LGBM": "pred_LGBM"}

    metrics = {"cutoff": ft.ms(CUT_BT), "validation_window": f"{ft.ms(CUT_BT + 1)}..{ft.ms(CUT_BT + HORIZON)}",
               "validation_rows": int(len(ev)), "lgbm_objective_wape": obj_wape, "lgbm_selected": best,
               "lgbm_settings": {"rounds": ROUNDS, "learning_rate": 0.05, "num_leaves": 63,
                                 "min_data_in_leaf": 200, "origin_stride_months": ORIGIN_STRIDE,
                                 "tweedie_variance_power": 1.5},
               "rule5_applied_to_all_models": True, "breakdowns": {}}
    for name, col in model_cols.items():
        metrics["breakdowns"][name] = {
            "overall": breakdown(ev, col, None)["overall"],
            "Product_Family": breakdown(ev, col, "Product_Family"),
            "Region": breakdown(ev, col, "Region"),
            "horizon": breakdown(ev, col, "horizon"),
            "intermittency_class": breakdown(ev, col, "intermittency_class")}
    metrics["breakdowns"]["Model_LGBM_alt_objectives"] = {
        "tweedie_overall": breakdown(ev, "pred_LGBM_tweedie", None)["overall"],
        "regression_l1_overall": breakdown(ev, "pred_LGBM_regression_l1", None)["overall"]}
    (out_dir / "core_backtest_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    ev.to_parquet(out_dir / "core_backtest_predictions.parquet", index=False)

    print("\n== BACKTEST: overall (2025-04..2026-10, clean rows) ==")
    for name in model_cols:
        o = metrics["breakdowns"][name]["overall"]
        print(f"  {name:<14} WAPE={o['WAPE']:.4f}  Bias={o['Bias']:+.4f}  rows={o['rows']:,}")
    for group in ["Product_Family", "Region", "intermittency_class"]:
        print(f"\n== BACKTEST by {group} (WAPE / Bias) ==")
        keys = sorted(metrics["breakdowns"]["Model_LGBM"][group].keys())
        print(f"  {'':<26}" + "".join(f"{n:<30}" for n in model_cols))
        for k in keys:
            line = f"  {k:<26}"
            for name in model_cols:
                b = metrics["breakdowns"][name][group][k]
                line += f"{b['WAPE']:.4f} / {b['Bias']:+.4f}".ljust(30)
            print(line)
    print("\n== BACKTEST by horizon (LGBM WAPE / Bias) ==")
    hz = metrics["breakdowns"]["Model_LGBM"]["horizon"]
    print("  " + "  ".join(f"h{k}:{v['WAPE']:.3f}" for k, v in sorted(hz.items(), key=lambda kv: int(kv[0]))))

    # ---------------- Final refit on full history and test forecast ----------------
    Xf, yf = training_set(ctx, FINAL_O)
    print(f"\n[final] refit rows: {len(Xf):,} (targets <= {ft.ms(FINAL_O)})  [{time.time() - t0:.0f}s]")
    final_model = fit(Xf, yf, best)
    te = ctx["te"]
    F_f = ft.origin_features(A, FINAL_O, series)
    Xt = ft.sample_features(A, F_f, te, FINAL_O, cats)
    adj, post, pre = apply_rule5(final_model.predict(Xt), te, series)
    print(f"[final] predicted {len(adj):,} test rows  [{time.time() - t0:.0f}s]")

    fc = pd.DataFrame({"Date": te["Date"].to_numpy(), "SKU_ID": te["SKU_ID"].to_numpy(),
                       "Region": te["Region"].to_numpy(), "Product_Family": Xt["Product_Family"].astype(str).to_numpy(),
                       "horizon": Xt["horizon"].to_numpy(), "intermittency_class": Xt["intermittency_class"].astype(str).to_numpy(),
                       "inherited_from": F_f["inherited_from"].to_numpy()[te["sid"].to_numpy(dtype=int)],
                       "raw_prediction": final_model.predict(Xt), "Units_Sold_Forecast": adj,
                       "rule5_post_eol": post, "rule5_pre_launch": pre})
    fc.to_parquet(out_dir / "core_test_forecast.parquet", index=False)
    sub = fc[["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]]
    sub.to_csv(PROJECT_ROOT / "outputs" / "submission_core.csv", index=False)

    # ---------------- Submission checks ----------------
    raw = pd.read_csv(raw_dir / "test.csv", dtype=str, keep_default_na=False)
    assert len(sub) == 58219 == len(raw), "row count mismatch"
    assert (sub["Date"].to_numpy() == raw["Date"].to_numpy()).all(), "Date order mismatch"
    assert (sub["SKU_ID"].to_numpy() == raw["SKU_ID"].to_numpy()).all(), "SKU order mismatch"
    assert (sub["Region"].to_numpy() == raw["Region"].to_numpy()).all(), "Region order mismatch"
    assert sub["Units_Sold_Forecast"].notna().all() and (sub["Units_Sold_Forecast"] >= 0).all()
    v = sub["Units_Sold_Forecast"].to_numpy()
    print("\n== SUBMISSION sanity ==")
    print(f"  rows: {len(sub):,}  keys match test.csv order: True  nulls: {int(sub.isna().sum().sum())}  negatives: {int((v < 0).sum())}")
    print(f"  min={v.min()}  median={np.median(v):.0f}  mean={v.mean():.2f}  max={v.max()}  total={v.sum():,}")
    print(f"  % zeros: {100 * np.mean(v == 0):.2f}%")
    print(f"  Rule 5 post-EOL rows: {int(post.sum())} (expected 156), all zero: {bool((v[post] == 0).all())}")
    print(f"  Rule 5 pre-launch rows: {int(pre.sum())}, all zero: {bool((v[pre] == 0).all())}")
    pl = fc[fc["SKU_ID"].isin(PLANNED)]
    print("  Planned Launch SKU totals:")
    print(pl.groupby("SKU_ID")["Units_Sold_Forecast"].agg(["count", "sum"]).rename(columns={"count": "rows", "sum": "units"}).to_string())
    print(f"\nWrote outputs/models/core_backtest_metrics.json, core_backtest_predictions.parquet, "
          f"core_test_forecast.parquet, outputs/submission_core.csv  [{time.time() - t0:.0f}s]")


if __name__ == "__main__":
    main()
