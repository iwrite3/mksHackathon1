#!/usr/bin/env python
"""Expert Step 1 bundle.

Module 1: P10/P50/P90 LightGBM quantile models (Fold 3 evaluation, then refit on full history), LGBM_BLEND kept as
          Units_Sold_Forecast, crossing and interval adjustments, Rule 5, hierarchy reconciliation, final submission.
Module 2: customer switches, lost/dormant accounts, ordering-cycle changes (Rule 6), master-vs-transaction checks.
Module 3: macro lag stability (Early 2019-2022 vs Recent 2023-2026) and EV/ICE/Universal share trajectory.

Stages (one per foreground call, each under the 180 s tool limit):
  q-fold3:<alpha>   alpha in {0.1, 0.5, 0.9}  -> data/processed/exp_q_fold3_<a>.parquet
  q-refit:<alpha>                             -> data/processed/exp_q_test_<a>.parquet
  assemble                                    -> outputs/models/expert_test_forecast.parquet,
                                                 expert_quantile_metrics.json, hierarchy_reconciliation.json,
                                                 outputs/submission_final.csv
  modules23                                   -> outputs/expert/account_cycle_changes.json, customer_switches.csv
  modules3                                    -> outputs/expert/lag_stability_ev_report.json
Usage (project root): python src/10_expert_bundle.py --stage q-fold3:0.1 --raw-dir raw
"""
from __future__ import annotations

import argparse
import gc
import importlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "dashboard"))
core = importlib.import_module("05_forecast_core")      # ROUNDS = 400 (Core settings reused)
adv = importlib.import_module("08_features_advanced")   # features, macro helpers, month index
fs = importlib.import_module("09_forecast_advanced")    # prep(), rule5(), FOLDS, CAT_COLS

PROC = ROOT / "data" / "processed"
MODELS = ROOT / "outputs" / "models"
OUT = ROOT / "outputs"
EXP = OUT / "expert"
C_HIST = adv.C_HIST                                    # 93 = 2026-10
FOLD3 = fs.FOLDS["fold3"]                              # 74 = 2025-03 cutoff
ALPHAS = {"0.1": "P10", "0.5": "P50", "0.9": "P90"}
K = ["origin", "SKU_ID", "Region", "t"]


def fit_quantile(X, y, alpha: float):
    import lightgbm as lgb
    params = dict(objective="quantile", alpha=alpha, learning_rate=0.05, num_leaves=63, min_data_in_leaf=200,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0,
                  verbose=-1, num_threads=2, seed=42)
    return lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=core.ROUNDS)


def feats_and_cats(train_cols_extra):
    feats = json.loads((MODELS / "advanced_feature_list.json").read_text())
    return feats, list(dict.fromkeys(["origin", "SKU_ID", "Region", "Date", "t", "y", "horizon",
                                      "intermittency_code", "Sales_Channel", "Product_Family"] + feats
                                     + train_cols_extra))


def stage_q_fold3(a: str):
    feats, cols = feats_and_cats([])
    train = pd.read_parquet(PROC / "adv_train_features.parquet", columns=cols)
    c = FOLD3
    cats = {k: sorted(train[k].astype(str).unique()) for k in fs.CAT_COLS}
    tr = train[(train["origin"] < c) & (train["t"] <= c) & train["y"].notna()]
    va = train[(train["origin"] == c) & train["y"].notna()][["origin", "SKU_ID", "Region", "Date", "t", "y"]].copy()
    X, y = fs.prep(tr[feats], cats), tr["y"].to_numpy(float)
    print(f"[fold3 q{a}] train rows {len(X):,} | validation rows {len(va):,} (origin {adv.ms(c)})")
    del train, tr
    gc.collect()
    model = fit_quantile(X, y, float(a))
    del X, y
    gc.collect()
    va_feats = pd.read_parquet(PROC / "adv_train_features.parquet", columns=feats + ["origin", "SKU_ID", "Region", "t"])
    va_feats = va_feats[(va_feats["origin"] == c)]
    # align validation rows to va by keys
    va = va.merge(va_feats, on=K, how="left", validate="one_to_one")
    va["q"] = model.predict(fs.prep(va[feats], cats))
    va[["origin", "SKU_ID", "Region", "Date", "t", "y", "q"]].to_parquet(PROC / f"exp_q_fold3_{a}.parquet", index=False)
    print(f"[fold3 q{a}] saved {len(va):,} predictions")


def stage_q_refit(a: str):
    feats, cols = feats_and_cats([])
    train = pd.read_parquet(PROC / "adv_train_features.parquet", columns=cols)
    train = train[train["y"].notna() & (train["t"] <= C_HIST)].reset_index(drop=True)
    cats = {k: sorted(train[k].astype(str).unique()) for k in fs.CAT_COLS}
    X, y = fs.prep(train[feats], cats), train["y"].to_numpy(float)
    print(f"[refit q{a}] full-history rows {len(X):,}")
    del train
    gc.collect()
    model = fit_quantile(X, y, float(a))
    del X, y
    gc.collect()
    test = pd.read_parquet(PROC / "adv_test_features.parquet")
    pred = test[["origin", "Date", "SKU_ID", "Region", "t"]].copy()
    pred["q"] = model.predict(fs.prep(test[feats], cats))
    pred.to_parquet(PROC / f"exp_q_test_{a}.parquet", index=False)
    print(f"[refit q{a}] saved {len(pred):,} test quantile predictions")


def pinball(y, q, a):
    d = y - q
    return float(np.mean(np.maximum(a * d, (a - 1) * d)))


def stage_assemble(raw_dir: Path):
    sku, ev, mac, unc, test = adv.load(raw_dir)
    eol_map = sku.set_index("SKU_ID")["EOL_Month"].dropna().to_dict()
    launch_map = sku.set_index("SKU_ID")["Launch_Month"].dropna().to_dict()
    # ---------------- Fold 3 quantile evaluation
    f3 = None
    for a, name in ALPHAS.items():
        p = pd.read_parquet(PROC / f"exp_q_fold3_{a}.parquet").rename(columns={"q": name})
        f3 = p if f3 is None else f3.merge(p[K + [name]], on=K, validate="one_to_one")
    l1 = pd.read_parquet(PROC / "adv_pred_fold3_L1.parquet")[K + ["pred_L1"]]
    tw = pd.read_parquet(PROC / "adv_pred_fold3_TW.parquet")[K + ["pred_TW"]]
    f3 = f3.merge(l1, on=K, validate="one_to_one").merge(tw, on=K, validate="one_to_one")
    print(f"[assemble] fold3 rows {len(f3):,}")
    blend3 = 0.5 * (f3["pred_L1"] + f3["pred_TW"])
    b3, post3, pre3 = fs.rule5(blend3.to_numpy(), f3["Date"].to_numpy(), f3["SKU_ID"].to_numpy(), eol_map, launch_map)
    yv = f3["y"].to_numpy(float)
    blend_wape3 = float(np.abs(yv - b3).sum() / yv.sum())
    raw3 = f3[["P10", "P50", "P90"]].to_numpy(float)
    cross3 = int(np.any(np.sort(raw3, axis=1) != raw3, axis=1).sum())
    neg3 = int((raw3 < 0).any(axis=1).sum())
    Q3 = np.rint(np.clip(np.sort(raw3, axis=1), 0, None))
    zero3 = post3 | pre3
    Q3[zero3, :] = 0
    live3 = ~zero3
    inside = (yv >= Q3[:, 0]) & (yv <= Q3[:, 2])
    coverage = {"all_rows": float(inside.mean()), "rule5_live_rows": float(inside[live3].mean()),
                "rows": int(len(yv)), "rule5_zeroed_rows": int(zero3.sum())}
    pb = {n: pinball(yv, Q3[:, i], a) for i, (a, n) in enumerate([(0.1, "P10"), (0.5, "P50"), (0.9, "P90")])}
    p50_wape = float(np.abs(yv - Q3[:, 1]).sum() / yv.sum())
    print(f"[assemble] fold3 coverage P10-P90 = {coverage['all_rows']:.3f} (live rows {coverage['rule5_live_rows']:.3f})")
    print(f"[assemble] fold3 P50 WAPE {p50_wape:.4f} | blend WAPE recomputed {blend_wape3:.4f}")

    # ---------------- Test: blend of record + quantile bands
    tl = pd.read_parquet(PROC / "adv_test_pred_L1.parquet")
    tt = pd.read_parquet(PROC / "adv_test_pred_TW.parquet")[K + ["pred_TW"]]
    te = tl.merge(tt, on=K, validate="one_to_one")
    assert len(te) == 58219, len(te)
    te["blend_raw"] = 0.5 * (te["pred_L1"] + te["pred_TW"])
    bu, post, pre = fs.rule5(te["blend_raw"].to_numpy(), te["Date"].to_numpy(), te["SKU_ID"].to_numpy(), eol_map, launch_map)
    saved = pd.read_parquet(MODELS / "advanced_test_forecast.parquet")
    chk = te[["Date", "SKU_ID", "Region"]].assign(u=bu).merge(
        saved[["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]], on=["Date", "SKU_ID", "Region"], how="left")
    blend_mismatch = int((chk["u"] != chk["Units_Sold_Forecast"]).sum())
    print(f"[assemble] blend recomputed vs advanced_test_forecast mismatches: {blend_mismatch}")
    qt = None
    for a, name in ALPHAS.items():
        p = pd.read_parquet(PROC / f"exp_q_test_{a}.parquet").rename(columns={"q": name})
        qt = p if qt is None else qt.merge(p[K + [name]], on=K, validate="one_to_one")
    te = te.merge(qt[K + ["P10", "P50", "P90"]], on=K, validate="one_to_one")
    assert len(te) == 58219
    zero_t = post | pre
    raw_t = te[["P10", "P50", "P90"]].to_numpy(float)
    cross_t = int(np.any(np.sort(raw_t, axis=1) != raw_t, axis=1).sum())
    Qt = np.rint(np.clip(np.sort(raw_t, axis=1), 0, None))
    Qt[zero_t, :] = 0
    U = bu.astype(float)
    below = U < Qt[:, 0]
    above = U > Qt[:, 2]
    Qt[:, 0] = np.minimum(Qt[:, 0], U)
    Qt[:, 2] = np.maximum(Qt[:, 2], U)
    adj_low, adj_high, adj_rows = int(below.sum()), int(above.sum()), int((below | above).sum())
    print(f"[assemble] test crossing-fixed rows {cross_t} | rounded blend outside P10..P90: low {adj_low}, high {adj_high}")

    # ---------------- Expert forecast frame, test.csv attributes, True_Unit_Price_USD
    import data_loader as dl
    price = dl.load_forecast()[["Date", "SKU_ID", "Region", "est_unit_price_usd"]]
    ex = pd.DataFrame({"Date": te["Date"].values, "SKU_ID": te["SKU_ID"].values, "Region": te["Region"].values,
                       "Units_Sold_Forecast": bu.astype("int64"), "P10": Qt[:, 0].astype("int64"),
                       "P50": Qt[:, 1].astype("int64"), "P90": Qt[:, 2].astype("int64")})
    attrs = test[["Date", "SKU_ID", "Region", "Product_Family", "Business_Unit", "Sales_Channel", "Customer_Name"]]
    ex = ex.merge(attrs, on=["Date", "SKU_ID", "Region"], how="left", validate="one_to_one")
    ex = ex.merge(price.rename(columns={"est_unit_price_usd": "True_Unit_Price_USD"}), on=["Date", "SKU_ID", "Region"],
                  how="left", validate="one_to_one")
    assert len(ex) == 58219 and ex["True_Unit_Price_USD"].notna().all() and ex["Customer_Name"].notna().all()
    cols = ["Date", "SKU_ID", "Region", "Units_Sold_Forecast", "P10", "P50", "P90", "Product_Family",
            "Business_Unit", "Sales_Channel", "Customer_Name", "True_Unit_Price_USD"]
    ex = ex[cols]
    (MODELS).mkdir(parents=True, exist_ok=True)
    ex.to_parquet(MODELS / "expert_test_forecast.parquet", index=False)

    # ---------------- Hierarchy reconciliation (bottom-up chains, both directions)
    H = ["Units_Sold_Forecast", "P10", "P50", "P90"]

    levels = {}
    sr = ex.copy()
    l1_ = ex.groupby(["SKU_ID", "Date"]).agg(Product_Family=("Product_Family", "first"),
                                              Business_Unit=("Business_Unit", "first"),
                                              **{h: (h, "sum") for h in H}).reset_index()
    l2_ = l1_.groupby(["Product_Family", "Date"]).agg(Business_Unit=("Business_Unit", "first"),
                                                       **{h: (h, "sum") for h in H}).reset_index()
    l3_ = l2_.groupby(["Business_Unit", "Date"])[H].sum().reset_index()
    l4_ = l3_.groupby(["Date"])[H].sum().reset_index()
    rg = ex.groupby(["Region", "Date"])[H].sum().reset_index()
    rt = rg.groupby(["Date"])[H].sum().reset_index()
    d_sku = sr.groupby(["SKU_ID", "Date"])[H].sum()
    levels["SKU-Region -> SKU"] = float((d_sku - l1_.set_index(["SKU_ID", "Date"])[H]).abs().to_numpy().max())
    d_fam = sr.groupby(["Product_Family", "Date"])[H].sum()
    levels["SKU -> Product_Family"] = float((d_fam - l2_.set_index(["Product_Family", "Date"])[H]).abs().to_numpy().max())
    d_bu = sr.groupby(["Business_Unit", "Date"])[H].sum()
    levels["Product_Family -> Business_Unit"] = float((d_bu - l3_.set_index(["Business_Unit", "Date"])[H]).abs().to_numpy().max())
    d_tot = sr.groupby(["Date"])[H].sum()
    levels["Business_Unit -> Total"] = float((d_tot - l4_.set_index(["Date"])[H]).abs().to_numpy().max())
    levels["SKU-Region -> Region"] = float((sr.groupby(["Region", "Date"])[H].sum() - rg.set_index(["Region", "Date"])[H]).abs().to_numpy().max())
    levels["Region -> Total"] = float((d_tot - rt.set_index(["Date"])[H]).abs().to_numpy().max())
    nodes = {"SKU": int(l1_["SKU_ID"].nunique()), "Product_Family": int(l2_["Product_Family"].nunique()),
             "Business_Unit": int(l3_["Business_Unit"].nunique()), "Region": int(rg["Region"].nunique())}
    # quantile ordering must survive aggregation (sum of ordered bands stays ordered)
    order_viol = {}
    for name, frame in {"SKU": l1_, "Product_Family": l2_, "Business_Unit": l3_, "Total": l4_}.items():
        order_viol[name] = int(((frame["P10"] > frame["P50"]) | (frame["P50"] > frame["P90"])).sum())
    hier_pass = all(v == 0.0 for v in levels.values()) and all(v == 0 for v in order_viol.values())
    hier = {"method": "bottom-up sums from SKU-Region rows; each parent compared to the sum of its children",
            "bottom_rows": len(ex), "max_abs_discrepancy_by_level": levels, "nodes": nodes,
            "grand_total_units": int(ex["Units_Sold_Forecast"].sum()),
            "grand_total_P10_P50_P90": [int(ex["P10"].sum()), int(ex["P50"].sum()), int(ex["P90"].sum())],
            "quantile_order_violations_at_aggregates": order_viol,
            "note": "Sums of quantile bands are additive bands, not exact quantiles of the aggregate; "
                    "they are reported for coherence, not as calibrated aggregate intervals.",
            "pass": bool(hier_pass)}
    (MODELS / "hierarchy_reconciliation.json").write_text(json.dumps(hier, indent=2), encoding="utf-8")
    print(f"[assemble] hierarchy max discrepancy {max(levels.values()):.2f} | pass={hier_pass}")

    # ---------------- Submission (test.csv alignment and sanity checks)
    sub = test[["Date", "SKU_ID", "Region"]].merge(
        ex[["Date", "SKU_ID", "Region", "Units_Sold_Forecast"]], on=["Date", "SKU_ID", "Region"], how="left",
        validate="one_to_one")
    assert len(sub) == 58219, len(sub)
    assert sub["Units_Sold_Forecast"].notna().all()
    assert (sub["Units_Sold_Forecast"] >= 0).all()
    post_mask = post
    assert int(post_mask.sum()) == 156, int(post_mask.sum())
    post_keys = te.loc[post_mask, ["Date", "SKU_ID", "Region"]]
    post_zero = int(sub.merge(post_keys, on=["Date", "SKU_ID", "Region"])["Units_Sold_Forecast"].eq(0).sum())
    assert post_zero == 156
    sub["Units_Sold_Forecast"] = sub["Units_Sold_Forecast"].astype("int64")
    sub.to_csv(OUT / "submission_final.csv", index=False)
    sanity = {"rows": int(len(sub)), "nulls": int(sub.isna().sum().sum()), "negatives": int((sub["Units_Sold_Forecast"] < 0).sum()),
              "post_eol_rows": int(post_mask.sum()), "post_eol_zero": post_zero,
              "pre_launch_rows": int(pre.sum()), "total_units": int(sub["Units_Sold_Forecast"].sum())}
    print(f"[assemble] submission sanity: {sanity}")

    metrics = {
        "fold3": {"cutoff": adv.ms(FOLD3), "validation": "2025-04..2026-10", "rows": int(len(yv)),
                  "coverage_P10_P90": coverage, "target_coverage": 0.80,
                  "P50_WAPE": p50_wape, "pinball": pb, "blend_WAPE_recomputed": blend_wape3,
                  "blend_WAPE_saved": 0.2972,
                  "crossing_fixed_rows": cross3, "negative_raw_quantile_rows": neg3},
        "test": {"rows": int(len(ex)), "crossing_fixed_rows": cross_t,
                 "rounded_blend_outside_band_low": adj_low, "rounded_blend_outside_band_high": adj_high,
                 "rows_with_band_widened": adj_rows, "rule5_post_eol_rows": int(post.sum()),
                 "rule5_pre_launch_rows": int(pre.sum()), "blend_vs_saved_mismatches": blend_mismatch,
                 "total_units": int(ex["Units_Sold_Forecast"].sum()),
                 "total_P10": int(ex["P10"].sum()), "total_P50": int(ex["P50"].sum()), "total_P90": int(ex["P90"].sum())},
        "rounding": "Quantiles and blend rounded to int64 after clipping at 0; sorted before rounding.",
        "crossing_rule": "Per row, quantiles sorted ascending, then clipped at 0, then rounded, then Rule 5 zeroed.",
    }
    (MODELS / "expert_quantile_metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")
    print("[assemble] wrote expert_test_forecast.parquet, expert_quantile_metrics.json, "
          "hierarchy_reconciliation.json, submission_final.csv")


def stage_modules23(raw_dir: Path):
    EXP.mkdir(parents=True, exist_ok=True)
    sku, ev, mac, unc, test = adv.load(raw_dir)
    eol = sku.set_index("SKU_ID")["EOL_Month"]
    ok = unc["row_status"].ne("blank_units_unrecoverable") & unc["Region"].notna() & unc["Units_Clean"].notna()
    d = unc[ok].copy()
    d["t"] = adv.tidx(d["Date"])
    S = d.groupby(["SKU_ID", "Region", "t"])["Units_Clean"].agg(["sum", "count"]).reset_index()
    series = {k: g.set_index("t") for k, g in S.groupby(["SKU_ID", "Region"])}
    print(f"[m2] clean rows {len(d):,} | series {len(series):,} | months {S['t'].min()}..{S['t'].max()}")

    # 2) lost / dormant accounts
    lost = []
    for (s, r), ser in series.items():
        if isinstance(eol.get(s), str):
            continue
        if int((ser.loc[ser.index <= C_HIST, "sum"] > 0).sum()) < 6:
            continue
        run = 0
        for tt in range(C_HIST, -1, -1):
            if tt in ser.index and ser.at[tt, "sum"] == 0 and ser.at[tt, "count"] > 0:
                run += 1
            else:
                break
        if run >= 6:
            last_nz = int(ser.index[ser["sum"] > 0].max())
            lost.append({"SKU_ID": s, "Region": r, "zero_months_through_2026_10": run,
                         "last_nonzero_month": adv.ms(last_nz),
                         "historical_nonzero_months": int((ser["sum"] > 0).sum())})
    lost_df = pd.DataFrame(lost)
    print(f"[m2] lost/dormant series: {len(lost_df)}")

    # 3) ordering cycle changes (Rule 6): median gap between non-zero months, Early vs Recent
    e_max, r_min = adv.mi("2022-12"), adv.mi("2023-01")
    cyc = []
    for (s, r), ser in series.items():
        nzt = ser.index[ser["sum"] > 0].to_numpy()
        e, rc = nzt[nzt <= e_max], nzt[nzt >= r_min]
        if len(e) < 3 or len(rc) < 3:
            continue
        me, mr = float(np.median(np.diff(e))), float(np.median(np.diff(rc)))
        cyc.append({"SKU_ID": s, "Region": r, "early_median_gap": me, "recent_median_gap": mr,
                    "change_months": mr - me, "flag": bool(abs(mr - me) >= 1)})
    cyc_df = pd.DataFrame(cyc)
    flagged = cyc_df[cyc_df["flag"]] if len(cyc_df) else cyc_df
    print(f"[m2] cycle-tested series {len(cyc_df)} | flagged (>=1 month change) {len(flagged)}")

    # 1) customer switches (dominant-customer runs of >= 3 observed months)
    c = d[d["Customer_Name"].notna()].groupby(["SKU_ID", "Region", "t", "Customer_Name"])["Units_Clean"].sum().reset_index()
    dom = c.sort_values(["SKU_ID", "Region", "t", "Units_Clean"], ascending=[True, True, True, False]) \
        .drop_duplicates(["SKU_ID", "Region", "t"])
    sw_rows = []
    test_first = test.sort_values("Date").drop_duplicates(["SKU_ID", "Region"])[["SKU_ID", "Region", "Customer_Name"]]
    test_cust = test.groupby(["SKU_ID", "Region"])["Customer_Name"].agg(lambda x: set(x))
    for (s, r), g in dom.groupby(["SKU_ID", "Region"]):
        g = g.sort_values("t")
        runs = []
        for tt, cust in zip(g["t"].to_numpy(), g["Customer_Name"].to_numpy()):
            if runs and runs[-1]["cust"] == cust:
                runs[-1]["end"] = tt
                runs[-1]["n"] += 1
            else:
                runs.append({"cust": cust, "start": tt, "end": tt, "n": 1})
        stable = [x for x in runs if x["n"] >= 3]
        ser = series[(s, r)]
        for a_, b_ in zip(stable[:-1], stable[1:]):
            if a_["cust"] == b_["cust"]:
                continue
            sw = b_["start"]
            pre = ser.loc[ser.index < sw, "sum"]
            post = ser.loc[ser.index >= sw, "sum"]
            sw_rows.append({"SKU_ID": s, "Region": r, "switch_month": adv.ms(sw), "type": "within_train",
                            "old_customer": a_["cust"], "new_customer": b_["cust"],
                            "pre_mean_monthly_units": float(pre.mean()) if len(pre) else None,
                            "post_mean_monthly_units": float(post.mean()) if len(post) else None,
                            "pre_months": int(len(pre)), "post_months": int(len(post))})
        if stable:
            last = stable[-1]["cust"]
            tcust = test_cust.get((s, r), set())
            tfirst = test_first[(test_first["SKU_ID"] == s) & (test_first["Region"] == r)]["Customer_Name"]
            if len(tfirst) and last not in tcust:
                pre = ser["sum"]
                sw_rows.append({"SKU_ID": s, "Region": r, "switch_month": "2026-11", "type": "train_to_test",
                                "old_customer": last, "new_customer": "; ".join(sorted(tcust)),
                                "pre_mean_monthly_units": float(pre.mean()), "post_mean_monthly_units": None,
                                "pre_months": int(len(pre)), "post_months": 0})
    sw_df = pd.DataFrame(sw_rows)
    sw_df.to_csv(EXP / "customer_switches.csv", index=False)
    n_within = int((sw_df["type"] == "within_train").sum()) if len(sw_df) else 0
    n_tt = int((sw_df["type"] == "train_to_test").sum()) if len(sw_df) else 0
    print(f"[m2] customer switches: within_train {n_within} | train_to_test {n_tt}")

    # 4) master vs transactions
    pmp = sku.loc[sku["SKU_ID"] == "PMP-004", ["SKU_ID", "Business_Unit"]].to_dict("records")
    pmp_tx = d.loc[d["SKU_ID"] == "PMP-004", "Business_Unit"].value_counts().to_dict()
    pmp_test = test.loc[test["SKU_ID"] == "PMP-004", "Business_Unit"].value_counts().to_dict()
    bss = sku.loc[sku["SKU_ID"] == "BSS-018", ["SKU_ID", "Launch_Date", "Launch_Month"]].to_dict("records")
    bss_rows = d[d["SKU_ID"] == "BSS-018"]
    bss_first = bss_rows.loc[bss_rows["Units_Clean"] > 0, "Date"].min() if len(bss_rows) else None
    bss_pre = int(((bss_rows["Units_Clean"] > 0) & (bss_rows["Date"] < str(bss[0]["Launch_Month"]))).sum()) if bss else 0
    raw_master = pd.read_csv(raw_dir / "sku_master.csv", dtype=str, keep_default_na=False)
    rm_pmp = raw_master.loc[raw_master["SKU_ID"] == "PMP-004", "Business_Unit"].tolist()
    rm_bss = raw_master.loc[raw_master["SKU_ID"] == "BSS-018", "Launch_Date"].tolist()
    bss_raw_launch = rm_bss[0] if rm_bss else None
    bss_pre_raw = int(((bss_rows["Units_Clean"] > 0) & (bss_rows["Date"] < bss_raw_launch)).sum()) if bss_raw_launch else 0
    bss_pre_rows = bss_rows.loc[(bss_rows["Units_Clean"] > 0) & (bss_rows["Date"] < bss_raw_launch), ["Date", "Units_Clean"]].head(5).to_dict("records") if bss_raw_launch else []
    master_tx = {
        "PMP-004": {"raw_sku_master_Business_Unit": rm_pmp[0] if rm_pmp else None,
                    "processed_sku_master_Business_Unit": pmp[0]["Business_Unit"] if pmp else None,
                    "contradiction_raw_master_vs_transactions": bool(rm_pmp and any(k != rm_pmp[0] for k in pmp_tx)),
                    "transaction_Business_Unit_counts_train": pmp_tx,
                    "transaction_Business_Unit_counts_test": pmp_test,
                    "transaction_Business_Unit_counts_train_test_note": "transactions say Advanced Manufacturing"},
        "BSS-018": {"raw_sku_master_Launch_Date": bss_raw_launch,
                    "processed_sku_master_Launch_Month": bss[0]["Launch_Month"] if bss else None,
                    "first_positive_sale_month_train": bss_first,
                    "positive_sale_rows_before_raw_master_launch": bss_pre_raw,
                    "examples_before_raw_launch": bss_pre_rows}}

    report = {
        "method": {"clean_rows": "row_status != blank_units_unrecoverable and Region notna and Units_Clean notna",
                   "lost_account_rule": "non-EOL series, >=6 historical non-zero months, trailing run of >=6 "
                                        "consecutive observed-zero months through 2026-10 (missing months break the run)",
                   "cycle_rule": "median gap between non-zero months, Early 2019-2022 vs Recent 2023-2026, flag if |change| >= 1",
                   "switch_rule": "dominant customer by Units_Clean per month; a switch is a change between two runs of "
                                  ">=3 consecutive observed months; train_to_test compares last stable train customer with test customers"},
        "counts": {"clean_series": len(series), "lost_or_dormant": int(len(lost_df)),
                   "cycle_tested": int(len(cyc_df)), "cycle_changed": int(len(flagged)),
                   "customer_switch_within_train": n_within, "customer_switch_train_to_test": n_tt},
        "lost_or_dormant": lost_df.to_dict("records"),
        "cycle_changes": flagged.to_dict("records"),
        "master_vs_transactions": master_tx,
    }
    (EXP / "account_cycle_changes.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"[m2] wrote account_cycle_changes.json and customer_switches.csv | master checks: {master_tx}")


def stage_modules3(raw_dir: Path):
    EXP.mkdir(parents=True, exist_ok=True)
    sku, ev, mac, unc, test = adv.load(raw_dir)
    MACRO, T0 = adv.MACRO, C_HIST + 1
    Mx = adv.macro_array(mac)
    Mxy = np.full(Mx.shape, np.nan)
    for k, ind in enumerate(MACRO):
        if ind in adv.ALREADY_PCT:
            Mxy[k] = Mx[k]
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                Mxy[k, 12:] = Mx[k, 12:] / Mx[k, :-12] - 1
    fam_map = sku.set_index("SKU_ID")["Product_Family"]
    app_map = sku.set_index("SKU_ID")["Powertrain_Application"]
    dd = unc[unc["Units_Unconstrained"].notna() & (unc["Units_Unconstrained"] > 0)].copy()
    dd["t"] = adv.tidx(dd["Date"])
    dd = dd[dd["t"] <= C_HIST]
    dd["fam"] = dd["SKU_ID"].map(fam_map)
    fams = sorted(fam_map.dropna().unique())
    g = dd.groupby(["fam", "t"])["Units_Unconstrained"].agg(["sum", "count"])
    F = np.full((len(fams), T0), np.nan)
    for i, f in enumerate(fams):
        if f in g.index.get_level_values(0):
            sub = g.loc[f]
            F[i, sub.index.to_numpy()] = (sub["sum"] / sub["count"]).to_numpy()
    Fy = np.full(F.shape, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        Fy[:, 12:] = F[:, 12:] / F[:, :-12] - 1

    def corr_cell(k, fi, L, metric, lo, hi):
        X = Mx[k] if metric == "level" else Mxy[k]
        Y = F[fi] if metric == "level" else Fy[fi]
        mm = np.arange(max(lo, L), min(hi, C_HIST) + 1)
        x, y = X[mm - L], Y[mm]
        ok = ~np.isnan(x) & ~np.isnan(y)
        n = int(ok.sum())
        if n >= adv.MIN_OBS_CORR and np.std(x[ok]) > 0 and np.std(y[ok]) > 0:
            r, p = stats.pearsonr(x[ok], y[ok])
            return float(r), float(p), n
        return np.nan, np.nan, n

    # reproduction check against the saved Step 3 matrix (full history)
    saved = pd.read_csv(OUT / "features" / "macro_lead_lag_matrix.csv")
    maxdiff = 0.0
    for fi, f in enumerate(fams):
        for k, ind in enumerate(MACRO):
            for L in range(0, 7):
                for metric in ["level", "yoy_pct"]:
                    r, p, n = corr_cell(k, fi, L, metric, 0, C_HIST)
                    row = saved[(saved.Product_Family == f) & (saved.Indicator == ind) & (saved.lag_months == L) &
                                (saved.metric_type == metric)]
                    if len(row) and not np.isnan(r):
                        maxdiff = max(maxdiff, abs(float(row["pearson_r"].iloc[0]) - r))
    print(f"[m3] reproduction vs macro_lead_lag_matrix.csv: max |r diff| = {maxdiff:.2e}")

    regimes = {"Early_2019_2022": (0, adv.mi("2022-12")), "Recent_2023_2026": (adv.mi("2023-01"), C_HIST)}
    best = {}
    for rname, (lo, hi) in regimes.items():
        best[rname] = {}
        for fi, f in enumerate(fams):
            best[rname][f] = {}
            for metric in ["yoy_pct", "level"]:
                cands = []
                for k, ind in enumerate(MACRO):
                    for L in range(1, 7):
                        r, p, n = corr_cell(k, fi, L, metric, lo, hi)
                        if not np.isnan(r):
                            cands.append({"indicator": ind, "lag_months": L, "pearson_r": r, "p_value": p, "n": n})
                if cands:
                    b = max(cands, key=lambda z: abs(z["pearson_r"]))
                    best[rname][f][metric] = b
    stab = {}
    for f in fams:
        stab[f] = {}
        for metric in ["yoy_pct", "level"]:
            e, rc = best["Early_2019_2022"][f].get(metric), best["Recent_2023_2026"][f].get(metric)
            if e and rc:
                stab[f][metric] = {"same_indicator": e["indicator"] == rc["indicator"],
                                   "same_lag": e["lag_months"] == rc["lag_months"],
                                   "same_sign": np.sign(e["pearson_r"]) == np.sign(rc["pearson_r"]),
                                   "early": e, "recent": rc}
    n_cells = sum(1 for f in stab for m in stab[f])
    n_ind = sum(stab[f][m]["same_indicator"] for f in stab for m in stab[f])
    n_lag = sum(stab[f][m]["same_lag"] for f in stab for m in stab[f])
    n_sgn = sum(stab[f][m]["same_sign"] for f in stab for m in stab[f])
    verdict = ("stable" if n_ind >= 0.75 * n_cells and n_lag >= 0.75 * n_cells else
               "partly stable" if n_lag >= 0.5 * n_cells else "not stable")
    print(f"[m3] lag stability: {n_cells} family-metric pairs | same indicator {n_ind} | same lag {n_lag} | "
          f"same sign {n_sgn} | verdict {verdict}")

    # EV / ICE / Universal share trajectory
    ok = unc["row_status"].ne("blank_units_unrecoverable") & unc["Region"].notna() & unc["Units_Unconstrained"].notna()
    h = unc[ok].copy()
    h["app"] = h["SKU_ID"].map(app_map)
    h["Year"] = h["Date"].str[:4]
    h["rev"] = h["Units_Unconstrained"] * h["True_Unit_Price_USD"]
    hist = h.groupby(["Year", "app"]).agg(units=("Units_Unconstrained", "sum"), revenue=("rev", "sum")).reset_index()
    hist["period"] = hist["Year"].where(hist["Year"] != "2026", "2026 Jan-Oct actual")
    fc = pd.read_parquet(MODELS / "expert_test_forecast.parquet")
    fc["app"] = fc["SKU_ID"].map(app_map)
    fc["rev"] = fc["Units_Sold_Forecast"] * fc["True_Unit_Price_USD"]
    fc["period"] = np.where(fc["Date"].str[:4] == "2026", "2026 Nov-Dec forecast",
                            np.where(fc["Date"].str[:4] == "2027", "2027 forecast", "2028 Jan-May forecast"))
    fg = fc.groupby(["period", "app"]).agg(units=("Units_Sold_Forecast", "sum"), revenue=("rev", "sum")).reset_index()
    allt = pd.concat([hist[["period", "app", "units", "revenue"]], fg], ignore_index=True)
    allt["share_units_pct"] = allt["units"] / allt.groupby("period")["units"].transform("sum") * 100
    allt["share_revenue_pct"] = allt["revenue"] / allt.groupby("period")["revenue"].transform("sum") * 100
    order = [f"{y}" for y in range(2019, 2026)] + ["2026 Jan-Oct actual", "2026 Nov-Dec forecast", "2027 forecast", "2028 Jan-May forecast"]
    allt["order"] = allt["period"].map({p: i for i, p in enumerate(order)})
    allt = allt.sort_values(["order", "app"]).drop(columns="order")
    shares = allt[allt["app"].isin(["EV", "ICE", "Universal"])].round(
        {"units": 0, "revenue": 2, "share_units_pct": 2, "share_revenue_pct": 2})

    report = {
        "method": {"demand": "family average Units_Unconstrained per active row (as Step 3)",
                   "correlation": "Pearson over months in the regime; macro(t-lag) vs family demand(t); lag 1..6",
                   "min_obs": adv.MIN_OBS_CORR,
                   "reproduction_max_abs_r_diff_vs_step3_matrix": maxdiff},
        "regimes": {"Early": "2019-01..2022-12", "Recent": "2023-01..2026-10"},
        "best_by_family_and_regime": best,
        "stability": stab,
        "verdict": {"pairs": n_cells, "same_indicator": int(n_ind), "same_lag": int(n_lag), "same_sign": int(n_sgn),
                    "label": verdict},
        "ev_ice_universal_share": shares.to_dict("records"),
        "notes": ["2026 actual is Jan-Oct only; Nov-Dec 2026 comes from the forecast.",
                  "2028 forecast covers Jan-May only (horizon ends 2028-05)."],
    }
    (EXP / "lag_stability_ev_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("[m3] EV share (units %):")
    print(shares.pivot_table(index="period", columns="app", values="share_units_pct", sort=False).round(2).to_string())
    print("[m3] wrote lag_stability_ev_report.json")


def main():
    ap = argparse.ArgumentParser(description="Expert Step 1 bundle")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--raw-dir", default="raw")
    args = ap.parse_args()
    raw = ROOT / args.raw_dir
    name, _, arg = args.stage.partition(":")
    if name == "q-fold3":
        stage_q_fold3(arg)
    elif name == "q-refit":
        stage_q_refit(arg)
    elif name == "assemble":
        stage_assemble(raw)
    elif name == "modules23":
        stage_modules23(raw)
    elif name == "modules3":
        stage_modules3(raw)
    else:
        raise SystemExit(f"unknown stage {args.stage}")


if __name__ == "__main__":
    main()
