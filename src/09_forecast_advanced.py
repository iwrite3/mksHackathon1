#!/usr/bin/env python
"""Advanced Step 4: rolling-origin 19-month backtest, SN-12 / MA-6 / SBA / TSB, global LightGBM on the advanced
features (regression_l1, tweedie, 50/50 blend, hybrid with SBA/TSB on Intermittent & Lumpy), Rule 5, refit on full
history and test forecast.

Stages are run one per foreground call (each under the 180 s tool limit) and cache to data/processed:
  features              -> adv_train_features.parquet, adv_test_features.parquet
  baselines             -> adv_baselines.parquet
  fit:<fold>:<objective>  (fold1|fold2|fold3, regression_l1|tweedie)
  refit:<objective>     -> adv_test_pred_<objective>.parquet, importance json
  assemble              -> outputs/models/advanced_backtest_metrics.json, predictions, test forecast, submission
Usage (project root): python src/09_forecast_advanced.py --stage features --raw-dir raw
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
core = importlib.import_module("05_forecast_core")   # fit(), wape_bias(), ROUNDS (Core settings reused)
adv = importlib.import_module("08_features_advanced")  # build_advanced_features(), load(), tidx(), mi(), ms()

PROC = PROJECT_ROOT / "data" / "processed"
MODELS = PROJECT_ROOT / "outputs" / "models"
OUT = PROJECT_ROOT / "outputs"
HORIZON = 19
ORIGIN_STRIDE = 3
C_HIST = adv.C_HIST                     # 93 = 2026-10
FOLDS = {"fold1": adv.mi("2024-03"), "fold2": adv.mi("2024-09"), "fold3": adv.mi("2025-03")}   # 62, 68, 74
ORIGINS = sorted(set(range(12, C_HIST, ORIGIN_STRIDE)) | set(FOLDS.values()))
ALPHA = 0.1                             # SBA / TSB smoothing (Syntetos & Boylan; Teunter-Syntetos-Babai)
CAT_COLS = ["Region", "Product_Family", "Sales_Channel"]
CLASS_NAMES = {0: "No_History", 1: "No_Demand", 2: "Insufficient_History", 3: "Smooth", 4: "Erratic",
               5: "Intermittent", 6: "Lumpy"}
MODEL_OBJ = {"regression_l1": "L1", "tweedie": "TW"}


def load_cache(name: str) -> pd.DataFrame:
    return pd.read_parquet(PROC / name)


def feature_list(df: pd.DataFrame) -> list[str]:
    keys = {"origin", "SKU_ID", "Region", "Date", "t", "horizon", "y", "Product_Family", "Sales_Channel"}
    return [c for c in df.columns if c not in keys]


def prep(X: pd.DataFrame, cats: dict) -> pd.DataFrame:
    X = X.copy()
    for c in CAT_COLS:
        if c in X:
            X[c] = pd.Categorical(X[c].astype(str), categories=cats[c])
    return X


def rule5(pred, dates, skus, eol_map, launch_map):
    e = pd.Series(skus).map(eol_map).fillna("").astype(str).to_numpy()
    l = pd.Series(skus).map(launch_map).fillna("").astype(str).to_numpy()
    d = np.asarray(dates).astype(str)
    post = (e != "") & (d > e)
    pre = (l != "") & (d < l)
    out = np.where(post | pre, 0.0, np.clip(np.asarray(pred, float), 0.0, None))
    return np.rint(out).astype("int64"), post, pre


def sba_tsb(Yh: np.ndarray, alpha: float = ALPHA):
    """Vectorised SBA (Croston with (1 - a/2) bias correction) and TSB (demand-probability model) per series.
    Yh: (S, n) history up to the fold cutoff, NaN = missing row (not zero). Returns forecasts per series."""
    S, n = Yh.shape
    started = np.zeros(S, bool)
    z_s = np.zeros(S)
    p_s = np.ones(S)
    gap = np.zeros(S)
    t_started = np.zeros(S, bool)
    t_p = np.zeros(S)
    z_started = np.zeros(S, bool)
    t_z = np.zeros(S)
    for j in range(n):
        y = Yh[:, j]
        o = ~np.isnan(y)
        d = o & (y > 0)
        gap = np.where(o, gap + 1, gap)
        first = d & ~started
        upd = d & started
        z_s = np.where(first, y, np.where(upd, z_s + alpha * (y - z_s), z_s))
        p_s = np.where(first, gap, np.where(upd, p_s + alpha * (gap - p_s), p_s))
        started |= first
        gap = np.where(d, 0.0, gap)
        tf = o & ~t_started
        t_p = np.where(tf, d.astype(float), t_p)
        t_started |= tf
        tu = o & ~tf
        t_p = np.where(tu, t_p + alpha * (d.astype(float) - t_p), t_p)
        zf = d & ~z_started
        zu = d & z_started
        t_z = np.where(zf, y, np.where(zu, t_z + alpha * (y - t_z), t_z))
        z_started |= zf
    sba = np.where(started, (1 - alpha / 2) * z_s / np.maximum(p_s, 1.0), 0.0)
    tsb = np.where(z_started, t_p * t_z, 0.0)
    return sba, tsb


def series_frame(unc, test):
    keys = pd.concat([unc[["SKU_ID", "Region"]], test[["SKU_ID", "Region"]]]).drop_duplicates().reset_index(drop=True)
    keys["sid"] = np.arange(len(keys))
    return keys


def stage_features(raw_dir: Path):
    sku, ev, mac, unc, test = adv.load(raw_dir)
    test_raw = pd.read_csv(raw_dir / "test.csv", dtype=str, keep_default_na=False, na_values=[""])
    hist = unc[["Date", "SKU_ID", "Region", "Units_Unconstrained"]]
    fam = sku.set_index("SKU_ID")["Product_Family"]
    t_unc = adv.tidx(unc["Date"])
    parts = []
    for o in ORIGINS:
        win = (t_unc > o) & (t_unc <= min(o + HORIZON, C_HIST))
        if not win.any():
            continue
        rows = unc[win]
        feat, _ = adv.build_advanced_features(hist, rows, adv.ms(o), sku, mac, ev)
        keys = pd.DataFrame({"origin": o, "SKU_ID": rows["SKU_ID"].to_numpy(), "Region": rows["Region"].to_numpy(),
                             "Date": rows["Date"].to_numpy(), "t": t_unc[win], "horizon": t_unc[win] - o,
                             "y": rows["Units_Unconstrained"].to_numpy(float),
                             "Product_Family": rows["SKU_ID"].map(fam).to_numpy(),
                             "Sales_Channel": rows["Sales_Channel"].to_numpy()}, index=rows.index)
        parts.append(pd.concat([keys, feat.astype("float32")], axis=1))
        print(f"  origin {adv.ms(o)}: {len(rows):,} target rows, {feat.shape[1]} features")
    train = pd.concat(parts, ignore_index=True)
    train.to_parquet(PROC / "adv_train_features.parquet", index=False)
    print(f"Train cache: {len(train):,} rows x {train.shape[1]} columns, origins {len(ORIGINS)}")

    feat_t, cov_t = adv.build_advanced_features(hist, test, adv.HIST_END, sku, mac, ev)
    tt = adv.tidx(test["Date"])
    keys_t = pd.DataFrame({"origin": C_HIST, "Date": test_raw["Date"].to_numpy(),
                           "SKU_ID": test_raw["SKU_ID"].to_numpy(), "Region": test_raw["Region"].to_numpy(),
                           "t": tt, "horizon": tt - C_HIST, "Product_Family": test["SKU_ID"].map(fam).to_numpy(),
                           "Sales_Channel": test["Sales_Channel"].to_numpy()}, index=test.index)
    test_cache = pd.concat([keys_t, feat_t.astype("float32")], axis=1)
    test_cache.to_parquet(PROC / "adv_test_features.parquet", index=False)
    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "advanced_feature_list.json").write_text(json.dumps(feature_list(train) + ["horizon"]), encoding="utf-8")
    print(f"Test cache: {len(test_cache):,} rows x {test_cache.shape[1]} columns; horizons {int(tt.min() - C_HIST)}..{int(tt.max() - C_HIST)}")


def stage_baselines(raw_dir: Path):
    sku, ev, mac, unc, test = adv.load(raw_dir)
    keys = series_frame(unc, test)
    S = len(keys)
    fam_map = sku.set_index("SKU_ID")["Product_Family"]
    key_sid = {(a, b): i for a, b, i in zip(keys["SKU_ID"], keys["Region"], keys["sid"])}
    tu = adv.tidx(unc["Date"])
    un = unc.assign(t=tu)
    un["sid"] = [key_sid[(a, b)] for a, b in zip(un["SKU_ID"], un["Region"])]
    train = load_cache("adv_train_features.parquet")
    test_cache = load_cache("adv_test_features.parquet")
    out = []
    for name, c in list(FOLDS.items()) + [("test", C_HIST)]:
        m = un["t"] <= c
        Yh = np.full((S, c + 1), np.nan)
        Yh[un.loc[m, "sid"].to_numpy(), un.loc[m, "t"].to_numpy()] = un.loc[m, "Units_Unconstrained"].to_numpy(float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            ma6 = np.nanmean(Yh[:, c - 5:c + 1], axis=1)
            m12 = np.nanmean(Yh[:, c - 11:c + 1], axis=1)
        fr = pd.DataFrame({"fam": keys["SKU_ID"].map(fam_map).to_numpy(), "reg": keys["Region"].to_numpy(), "m12": m12})
        frm = fr.groupby(["fam", "reg"])["m12"].mean()
        fr_val = frm.reindex(pd.MultiIndex.from_arrays([fr["fam"], fr["reg"]])).to_numpy()
        ma6_fb = np.where(np.isnan(ma6), np.where(np.isnan(m12), fr_val, m12), ma6)
        sba, tsb = sba_tsb(Yh)
        rows = test_cache if name == "test" else train[train["origin"] == c]
        sid = rows.merge(keys, on=["SKU_ID", "Region"], how="left")["sid"].to_numpy()
        t = rows["t"].to_numpy()
        j = c - ((c - t) % 12)                               # same calendar month inside the last 12 months
        sn_raw = Yh[sid, j]
        sn12 = np.where(np.isnan(sn_raw), ma6_fb[sid], sn_raw)
        out.append(pd.DataFrame({"fold": name, "origin": rows["origin"].to_numpy(), "SKU_ID": rows["SKU_ID"].to_numpy(),
                                 "Region": rows["Region"].to_numpy(), "t": t, "sn12": sn12, "ma6": ma6_fb[sid],
                                 "sba": sba[sid], "tsb": tsb[sid]}))
    base = pd.concat(out, ignore_index=True)
    base.to_parquet(PROC / "adv_baselines.parquet", index=False)
    print(f"Baselines: {len(base):,} rows (folds + test). Columns sn12, ma6, sba, tsb")


def stage_fit(fold: str, obj: str):
    train = load_cache("adv_train_features.parquet")
    feats = json.loads((MODELS / "advanced_feature_list.json").read_text())
    c = FOLDS[fold]
    tr = train[(train["origin"] < c) & (train["t"] <= c) & train["y"].notna()]
    va = train[(train["origin"] == c) & train["y"].notna()]
    cats = {k: sorted(train[k].astype(str).unique()) for k in CAT_COLS}
    print(f"[{fold} {obj}] train rows {len(tr):,} (origins {int(tr['origin'].min())}..{int(tr['origin'].max())}) | "
          f"validation rows {len(va):,} (origin {adv.ms(c)})")
    model = core.fit(prep(tr[feats], cats), tr["y"].to_numpy(float), obj)
    p = model.predict(prep(va[feats], cats))
    pred = va[["origin", "SKU_ID", "Region", "Date", "t", "horizon", "y", "intermittency_code"]].copy()
    pred[f"pred_{MODEL_OBJ[obj]}"] = p
    pred.to_parquet(PROC / f"adv_pred_{fold}_{MODEL_OBJ[obj]}.parquet", index=False)
    print(f"[{fold} {obj}] saved predictions; validation WAPE-ready rows {len(pred):,}")


def stage_refit(obj: str):
    feats = json.loads((MODELS / "advanced_feature_list.json").read_text())
    cols = ["origin", "SKU_ID", "Region", "Date", "t", "y", "Sales_Channel", "Product_Family"] + feats
    train = pd.read_parquet(PROC / "adv_train_features.parquet", columns=list(dict.fromkeys(cols)))
    train = train[train["y"].notna() & (train["t"] <= C_HIST)].reset_index(drop=True)
    cats = {k: sorted(train[k].astype(str).unique()) for k in CAT_COLS}
    y = train["y"].to_numpy(np.float64)
    X = prep(train[feats], cats)
    del train
    test = pd.read_parquet(PROC / "adv_test_features.parquet")
    print(f"[refit {obj}] full-history rows {len(X):,} | test rows {len(test):,}")
    model = core.fit(X, y, obj)
    del X, y
    pred = test[["origin", "Date", "SKU_ID", "Region", "t", "horizon", "intermittency_code"]].copy()
    pred[f"pred_{MODEL_OBJ[obj]}"] = model.predict(prep(test[feats], cats))
    pred.to_parquet(PROC / f"adv_test_pred_{MODEL_OBJ[obj]}.parquet", index=False)
    gain = model.feature_importance("gain")
    imp = pd.DataFrame({"feature": feats, "gain": gain}).sort_values("gain", ascending=False)
    imp["gain_share"] = imp["gain"] / imp["gain"].sum()
    (MODELS / f"advanced_importance_{MODEL_OBJ[obj]}.json").write_text(
        json.dumps(imp.head(25).round(4).to_dict("records"), indent=2), encoding="utf-8")
    print(f"[refit {obj}] saved; top feature: {imp.iloc[0]['feature']} ({imp.iloc[0]['gain_share']:.1%} of gain)")


def assemble(raw_dir: Path):
    sku, ev, mac, unc, test = adv.load(raw_dir)
    test_raw = pd.read_csv(raw_dir / "test.csv", dtype=str, keep_default_na=False, na_values=[""])
    eol_map = sku.set_index("SKU_ID")["EOL_Month"].dropna().to_dict()
    launch_map = sku.set_index("SKU_ID")["Launch_Month"].dropna().to_dict()
    base = load_cache("adv_baselines.parquet")
    K = ["origin", "SKU_ID", "Region", "t"]
    fold_frames = []
    for fold, c in FOLDS.items():
        d = None
        for suf in ["L1", "TW"]:
            p = load_cache(f"adv_pred_{fold}_{suf}.parquet")
            d = p if d is None else d.merge(p[K + [f"pred_{suf}"]], on=K)
        fold_frames.append(d.assign(fold=fold))
    val = pd.concat(fold_frames, ignore_index=True)
    val = val.merge(base.drop(columns=["fold"]), on=K, how="left")
    val = val[val[["sn12", "ma6", "sba", "tsb"]].notna().all(axis=1)]
    val["pred_BLEND"] = 0.5 * val["pred_L1"] + 0.5 * val["pred_TW"]
    cls = val["intermittency_code"].to_numpy()
    intermittent = np.isin(cls, [5, 6])

    cand = {"SN12": "sn12", "MA6": "ma6", "SBA": "sba", "TSB": "tsb", "LGBM_L1": "pred_L1", "LGBM_TW": "pred_TW",
            "LGBM_BLEND": "pred_BLEND"}
    raw_preds = {}
    for name, col in cand.items():
        raw_preds[name] = val[col].to_numpy(float)
    for hyb, src in {"HYB_SBA": "sba", "HYB_TSB": "tsb"}.items():
        raw_preds[hyb] = np.where(intermittent, val[src].to_numpy(float), val["pred_BLEND"].to_numpy(float))

    val_r5 = {}
    for name, p in raw_preds.items():
        pr, post, pre = rule5(p, val["Date"], val["SKU_ID"], eol_map, launch_map)
        val_r5[name] = pr
        val[f"p_{name}"] = pr

    def metrics(mask_fold, name):
        d = val[mask_fold]
        return core.wape_bias(d["y"].to_numpy(float), d[f"p_{name}"].to_numpy(float))

    table = {}
    for name in raw_preds:
        per = {f: metrics(val["fold"] == f, name) for f in FOLDS}
        table[name] = {"folds": per,
                       "mean_WAPE": round(float(np.mean([per[f]["WAPE"] for f in FOLDS])), 4),
                       "mean_Bias": round(float(np.mean([per[f]["Bias"] for f in FOLDS])), 4),
                       "fold3_WAPE": per["fold3"]["WAPE"], "fold3_Bias": per["fold3"]["Bias"]}
    adv_models = ["LGBM_L1", "LGBM_TW", "LGBM_BLEND", "HYB_SBA", "HYB_TSB"]
    best = min(adv_models, key=lambda m: table[m]["mean_WAPE"])
    print("\n== 3-fold rolling-origin backtest (Units_Unconstrained, Rule 5 applied) ==")
    print(f"  {'model':<12} {'fold1 WAPE':>10} {'fold2 WAPE':>10} {'fold3 WAPE':>10} {'mean WAPE':>10} {'mean Bias':>10} {'fold3 Bias':>10}")
    for name, t in table.items():
        f1, f2 = t["folds"]["fold1"], t["folds"]["fold2"]
        print(f"  {name:<12} {f1['WAPE']:>10.4f} {f2['WAPE']:>10.4f} {t['fold3_WAPE']:>10.4f} {t['mean_WAPE']:>10.4f} "
              f"{t['mean_Bias']:>+10.4f} {t['fold3_Bias']:>+10.4f}")
    print(f"  Best advanced model (3-fold mean WAPE): {best}")

    # class-level check for the hybrid choice
    class_tab = {}
    for name in ["SN12", "MA6", "SBA", "TSB", "LGBM_BLEND", "HYB_SBA", "HYB_TSB"]:
        cm = intermittent
        d = val[cm]
        class_tab[name] = core.wape_bias(d["y"].to_numpy(float), d[f"p_{name}"].to_numpy(float))
    print("\n  Intermittent + Lumpy rows (all folds):")
    for name, v in class_tab.items():
        print(f"    {name:<12} WAPE {v['WAPE']:.4f}  Bias {v['Bias']:+.4f}  rows {v['rows']:,}")

    d = val
    bk = {}
    for label, grp in [("Product_Family", "Product_Family"), ("Region", "Region")]:
        pass
    fam = sku.set_index("SKU_ID")["Product_Family"]
    d = d.assign(Product_Family=d["SKU_ID"].map(fam), intermittency_class=d["intermittency_code"].map(CLASS_NAMES),
                 horizon_bucket=pd.cut(d["t"] - d["origin"], [0, 6, 12, 19], labels=["h1-6", "h7-12", "h13-19"]).astype(str))
    best_col = f"p_{best}"
    for group in ["Product_Family", "Region", "intermittency_class", "horizon_bucket"]:
        rows = {}
        for g, sub in d.groupby(group):
            rows[str(g)] = core.wape_bias(sub["y"].to_numpy(float), sub[best_col].to_numpy(float))
        bk[group] = rows
    print(f"\n== Breakdown for {best} (3-fold pooled) ==")
    for group in ["Product_Family", "Region", "intermittency_class"]:
        for g, v in bk[group].items():
            print(f"  {group[:12]:<12} {g:<26} WAPE {v['WAPE']:.4f}  Bias {v['Bias']:+.4f}  units {v['actual_units']:,.0f}")

    imp = {}
    for suf in ["L1", "TW"]:
        f = MODELS / f"advanced_importance_{suf}.json"
        imp[suf] = json.loads(f.read_text()) if f.exists() else []
    print("\n== Top 15 feature importances (gain) ==")
    for suf in ["L1", "TW"]:
        print(f"  objective {suf}:")
        for r in imp[suf][:15]:
            print(f"    {r['feature']:<40} {r['gain_share']:.3f}")

    # ---- test forecast with best model
    test_fc = {}
    for suf in ["L1", "TW"]:
        p = load_cache(f"adv_test_pred_{suf}.parquet")
        test_fc[suf] = p
    tp = test_fc["L1"][["origin", "Date", "SKU_ID", "Region", "t", "horizon", "intermittency_code"]].copy()
    tp["pred_L1"] = test_fc["L1"]["pred_L1"].to_numpy(float)
    tp["pred_TW"] = test_fc["TW"]["pred_TW"].to_numpy(float)
    base_t = base[base["fold"] == "test"].drop(columns=["fold"])
    tp = tp.merge(base_t, on=K, how="left")
    tp["pred_BLEND"] = 0.5 * tp["pred_L1"] + 0.5 * tp["pred_TW"]
    tint = np.isin(tp["intermittency_code"].to_numpy(), [5, 6])
    if best == "LGBM_L1":
        raw = tp["pred_L1"].to_numpy(float)
    elif best == "LGBM_TW":
        raw = tp["pred_TW"].to_numpy(float)
    elif best == "LGBM_BLEND":
        raw = tp["pred_BLEND"].to_numpy(float)
    else:
        src = "sba" if best == "HYB_SBA" else "tsb"
        raw = np.where(tint, tp[src].to_numpy(float), tp["pred_BLEND"].to_numpy(float))
    fc, post, pre = rule5(raw, tp["Date"], tp["SKU_ID"], eol_map, launch_map)
    tp["Units_Sold_Forecast"] = fc
    tp["post_EOL_rule5"] = post
    tp["pre_launch_rule5"] = pre

    raw_keys = test_raw[["Date", "SKU_ID", "Region"]].reset_index(drop=True)
    assert len(tp) == len(test_raw) == 58219, (len(tp), len(test_raw))
    assert (tp["Date"].to_numpy() == raw_keys["Date"].to_numpy()).all()
    assert (tp["SKU_ID"].to_numpy() == raw_keys["SKU_ID"].to_numpy()).all()
    assert (tp["Region"].to_numpy() == raw_keys["Region"].to_numpy()).all()
    assert tp["Units_Sold_Forecast"].notna().all() and (tp["Units_Sold_Forecast"] >= 0).all()
    n_post = int(post.sum())
    print(f"\n== Test forecast ({best}) ==")
    print(f"  rows {len(tp):,} | keys match test.csv order | nulls 0 | negatives 0 | "
          f"post-EOL rows set to 0: {n_post} (spec says 156) | pre-launch rows set to 0: {int(pre.sum())}")
    core_sub = pd.read_csv(OUT / "submission_core.csv")
    total_core = float(core_sub["Units_Sold_Forecast"].sum())
    total_adv = float(fc.sum())
    print(f"  total forecast units: advanced {total_adv:,.0f} vs Core {total_core:,.0f} "
          f"({(total_adv / total_core - 1) * 100:+.1f}%)")

    sub = pd.DataFrame({"Date": test_raw["Date"], "SKU_ID": test_raw["SKU_ID"], "Region": test_raw["Region"],
                        "Units_Sold_Forecast": fc})
    sub.to_csv(OUT / "submission_advanced.csv", index=False)
    tp[["Date", "SKU_ID", "Region", "t", "horizon", "Units_Sold_Forecast"]].to_parquet(
        MODELS / "advanced_test_forecast.parquet", index=False)
    val_out = val[K + ["fold", "Date", "y", "intermittency_code"] + [f"p_{n}" for n in raw_preds]]
    val_out.to_parquet(MODELS / "advanced_backtest_predictions.parquet", index=False)

    metrics_out = {"folds": {f: {"origin": adv.ms(c), "validation": f"{adv.ms(c + 1)}..{adv.ms(c + HORIZON)}"}
                             for f, c in FOLDS.items()},
                   "table": table, "best_model": best,
                   "intermittent_lumpy": class_tab, "breakdowns_best": bk,
                   "top25_gain": imp, "rule5_post_eol_test_rows": n_post,
                   "rule5_pre_launch_test_rows": int(pre.sum()),
                   "test_total_forecast_units": total_adv, "core_total_forecast_units": total_core,
                   "settings": {"rounds": core.ROUNDS, "learning_rate": 0.05, "num_leaves": 63,
                                "min_data_in_leaf": 200, "origin_stride_months": ORIGIN_STRIDE,
                                "sba_tsb_alpha": ALPHA, "horizon": HORIZON,
                                "origins": [adv.ms(o) for o in ORIGINS]}}
    (MODELS / "advanced_backtest_metrics.json").write_text(json.dumps(metrics_out, indent=2, default=str),
                                                          encoding="utf-8")
    print("\nWrote outputs/models/advanced_backtest_metrics.json, advanced_backtest_predictions.parquet, "
          "advanced_test_forecast.parquet, outputs/submission_advanced.csv")


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser(description="Advanced Step 4 forecasting stages.")
    ap.add_argument("--stage", required=True)
    ap.add_argument("--raw-dir", default="raw")
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir) if Path(args.raw_dir).is_absolute() else PROJECT_ROOT / args.raw_dir
    MODELS.mkdir(parents=True, exist_ok=True)
    s = args.stage
    if s == "features":
        stage_features(raw_dir)
    elif s == "baselines":
        stage_baselines(raw_dir)
    elif s.startswith("fit:"):
        _, fold, obj = s.split(":")
        stage_fit(fold, obj)
    elif s.startswith("refit:"):
        stage_refit(s.split(":")[1])
    elif s == "assemble":
        assemble(raw_dir)
    else:
        raise SystemExit(f"unknown stage {s}")


if __name__ == "__main__":
    main()
