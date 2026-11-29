"""Smoke test for the Advanced dashboard: loaders, recomputed backtest vs saved JSON, forecast checks,
and the full seven-tab Streamlit app rendered headless (unfiltered, filtered, and fold-mean mode).

Run from project root:  python dashboard/smoke_test.py
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402
import data_loader as dl  # noqa: E402


def check(cond, msg):
    print(("  PASS " if cond else "  FAIL ") + msg)
    if not cond:
        raise SystemExit(1)


print("== 1. Loaders ==")
train = dl.load_train()
print(f"  train rows {len(train):,} | clean rows {int(train.is_clean.sum()):,} | "
      f"documented stockout rows {int(train.is_documented_stockout.sum()):,}")
check(len(train) == 244566, "train_unconstrained_advanced rows == 244,566")
check(int(train.is_clean.sum()) == int((train.row_status != "blank_units_unrecoverable").sum() - (train.Region.isna() & train.row_status.ne("blank_units_unrecoverable")).sum()),
      "clean rows == known-units rows with a region")
check(int(train.units_actual.notna().sum()) == int(train.is_clean.sum()), "units_actual populated exactly on clean rows")
reg = dl.load_register()
print(f"  advanced register rows {len(reg):,} | channel joined {int(reg['Sales_Channel'].notna().sum()):,}")
check(len(reg) == 21586, "advanced register rows == 21,586")
master = dl.load_master()
check("Replaces_SKU" in master.columns, "sku master exposes Replaces_SKU")
pred = dl.load_predictions()
print(f"  backtest prediction rows {len(pred):,} | folds {sorted(pred['fold'].unique())}")
check(set(pred["fold"].unique()) == {"fold1", "fold2", "fold3"}, "three rolling-origin folds present")
check(pred["Sales_Channel"].notna().all() and pred["Customer_Name"].notna().all(), "backtest rows join channel and customer")
fc = dl.load_forecast()
print(f"  forecast rows {len(fc):,} | price sources {fc['price_source'].value_counts().to_dict()}")
check(len(fc) == 58219, "forecast rows == 58,219")
check(fc["est_unit_price_usd"].notna().all(), "every forecast row has a price (zero blank revenue rows)")
check(fc.loc[fc["SKU_ID"].isin(["PMP-020", "PTC-029", "THM-012"]), "est_unit_price_usd"].notna().all(),
      "planned launches inherit Replaces_SKU price")
check((fc["Units_Sold_Forecast"] >= 0).all(), "forecast non-negative")
check(fc["Units_Sold_Forecast"].notna().all(), "forecast has no nulls")
inv = dl.load_inventory()
ident = (inv["Requested_Units"] + inv["Carried_In_Units"] == inv["Shipped_Units"] + inv["Lost_Units"] + inv["Backordered_Units"]).all()
print(f"  inventory rows {len(inv):,} | Requested + Carried_In = Shipped + Lost + Backordered on every row: {bool(ident)}")
check(bool(ident), "inventory identity holds on every row (with Carried_In)")
check(inv["unit_price_used"].notna().all(), "every inventory row has a unit price for lost revenue")
mat = dl.load_macro_matrix()
check(len(mat) == 784, "macro lead/lag matrix has 784 rows")
check(len(dl.load_importance()["L1"]) == 25 and len(dl.load_importance()["TW"]) == 25, "top-25 importances saved for both objectives")

print("\n== 2. Recomputed backtest vs saved JSON (unfiltered, per fold) ==")
met = dl.load_backtest_metrics()
for name, (key, col) in dl.MODEL_COLS.items():
    for fold in ["fold1", "fold2", "fold3"]:
        sub = pred[pred["fold"] == fold]
        w, b = dl.wape_bias(sub["y"], sub[col])
        ref = met["table"][key]["folds"][fold]
        check(round(w, 4) == ref["WAPE"] and round(b, 4) == ref["Bias"],
              f"{name:<24} {fold}: WAPE {w:.4f} Bias {b:+.4f} (saved {ref['WAPE']:.4f} / {ref['Bias']:+.4f})")

print("\n== 3. Forecast checks against saved outputs ==")
check(abs(float(fc["Units_Sold_Forecast"].sum()) - met["test_total_forecast_units"]) < 1,
      f"forecast total {fc['Units_Sold_Forecast'].sum():,.0f} == saved {met['test_total_forecast_units']:,.0f}")
eol = master.set_index("SKU_ID")["EOL_Month"].reindex(fc["SKU_ID"]).fillna("").to_numpy()
post_rows = (eol != "") & (fc["Date"].to_numpy() > eol)
check(int(post_rows.sum()) == met["rule5_post_eol_test_rows"] == 156,
      f"post-EOL rows recomputed {int(post_rows.sum())} == saved {met['rule5_post_eol_test_rows']} == 156")
check(bool((fc.loc[post_rows, "Units_Sold_Forecast"] == 0).all()), "every post-EOL row forecast is 0")
sub_csv = (dl.OUT / "submission_advanced.csv")
check(sub_csv.exists(), "outputs/submission_advanced.csv exists")

print("\n== 4. Filter helper ==")
fam = master["Product_Family"].iloc[0]
f = dl.apply_filters(train, {"Product_Family": [fam], "Region": []})
check(len(f) > 0 and (f["Product_Family"] == fam).all(), "single-family filter applied")

print("\n== 5. Full app headless (AppTest) ==")
from streamlit.testing.v1 import AppTest  # noqa: E402

at = AppTest.from_file(str(HERE / "app.py"), default_timeout=600).run()
check(len(at.exception) == 0, f"app renders unfiltered (exceptions: {[e.value for e in at.exception]})")
check(len(at.tabs) == 9, f"nine tabs rendered ({len(at.tabs)})")
check(len(at.metric) >= 8, f"KPI cards rendered ({len(at.metric)})")
at.sidebar.multiselect[0].set_value([fam]).run()
check(len(at.exception) == 0, f"app renders with Product_Family filter ({fam})")
at.sidebar.multiselect[2].set_value(["Middle East & Africa"]).run()
check(len(at.exception) == 0, "app renders with Product_Family + Region (MEA) filters (auto-zoom path)")
at.sidebar.multiselect[0].set_value([]).run()
at.sidebar.multiselect[2].set_value([]).run()
at.radio(key="fc_fold").set_value("3-Fold Mean").run()
check(len(at.exception) == 0, "forecast tab renders in 3-Fold Mean mode")
at = AppTest.from_file(str(HERE / "app.py"), default_timeout=600).run()
at.selectbox(key="ex_fam").set_value(fam).run()
sku_opts = [o for o in at.selectbox(key="ex_sku").options if o != "All"]
at.selectbox(key="ex_sku").set_value(sku_opts[0]).run()
check(len(at.exception) == 0, f"demand explorer renders for a drilled SKU ({sku_opts[0]})")
at.selectbox(key="an_sku").set_value(sku_opts[0]).run()
reg_opts = [o for o in at.selectbox(key="an_reg").options if o != "None"]
at.selectbox(key="an_reg").set_value(reg_opts[0]).run()
check(len(at.exception) == 0, "anomaly monitor renders the focus SKU + Region path")
at.selectbox(key="mac_lag").set_value("lag 0").run()
at.radio(key="mac_metric").set_value("Level").run()
check(len(at.exception) == 0, "macro heatmap renders a specific lag on level metric")
at.radio(key="so_dim").set_value("Region").run()
check(len(at.exception) == 0, "stockout tab renders the Region breakdown")
at.radio(key="fc_fold").set_value("Fold 1 (cutoff 2024-03)").run()
check(len(at.exception) == 0, "forecast tab renders for fold 1")
print("\n== 6. Expert checks ==")
qm = dl.load_quantile_metrics(); hr = dl.load_hierarchy()
cov = qm["fold3"]["coverage_P10_P90"]["all_rows"]
check(0.0 < cov <= 1.0, f"fold-3 P10-P90 coverage read from JSON = {cov:.4f}")
disc = max(hr["max_abs_discrepancy_by_level"].values())
check(disc == 0.0, f"hierarchy max discrepancy read from JSON = {disc:.2f}")
ex = dl.load_expert()
check(len(ex) == 58219 and (ex["P10"] <= ex["P50"]).all() and (ex["P50"] <= ex["P90"]).all(), "expert bands ordered on all rows")
check(int((ex["Units_Sold_Forecast"] == 0).sum()) >= 156, "expert forecast has the 156 post-EOL zeros")
at2 = AppTest.from_file(str(HERE / "app.py"), default_timeout=600).run()
at2.slider(key="wi_shift").set_value(5).run()
check(len(at2.exception) == 0, "what-if slider at +5 renders")
at2.slider(key="wi_shift").set_value(-3).run()
check(at2.slider(key="wi_shift").value == -3, "what-if slider default/reset to -3")
at2.sidebar.multiselect[0].set_value(["Brake & Safety Systems"]).run()
check(len(at2.exception) == 0, "all nine tabs render with Product_Family filter")
print("\nSMOKE TEST PASSED")
