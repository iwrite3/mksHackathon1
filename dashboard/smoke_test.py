"""Smoke test for the dashboard: loads every data function, checks numbers against saved outputs,
and runs the full Streamlit app headless (unfiltered and with a sidebar filter applied).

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
print(f"  train rows {len(train):,} | clean units rows {int(train.is_clean.sum()):,} | "
      f"data-error rows {int(train.is_data_error.sum()):,}")
check(len(train) == 244566, "train_core_clean rows == 244,566")
reg = dl.load_register()
print(f"  register rows {len(reg):,} | sales channel joined: {int(reg['Sales_Channel'].notna().sum()):,}")
check(len(reg) == 9926, "anomaly register rows == 9,926")
check(reg["Sales_Channel"].notna().all(), "every register row joins a Sales_Channel")
master = dl.load_master()
ev = dl.load_events()
print(f"  master SKUs {len(master):,} | events {len(ev):,}")
health = dl.load_health()
check(health["rows"]["train_raw"] == 248248 and health["rows"]["train_clean"] == 244566,
      "health JSON raw 248,248 -> clean 244,566")
met = dl.load_backtest_metrics()
pred = dl.load_predictions()
print(f"  predictions {len(pred):,} | Sales_Channel joined {int(pred['Sales_Channel'].notna().sum()):,}")
check(len(pred) == met["validation_rows"], "predictions rows == JSON validation_rows")
check(pred["Sales_Channel"].notna().all() and pred["Customer_Name"].notna().all(),
      "every backtest row joins Sales_Channel and Customer_Name")
fc = dl.load_forecast()
print(f"  forecast rows {len(fc):,} | price source counts: {fc['price_source'].value_counts().to_dict()}")
check(len(fc) == 58219, "forecast rows == 58,219")
check(fc["Sales_Channel"].notna().all() and fc["Customer_Name"].notna().all(), "forecast joins channel and customer")
check(int((fc["Units_Sold_Forecast"] < 0).sum()) == 0, "forecast non-negative")
inter = dl.load_intermittency()
print(f"  intermittency rows {len(inter):,} as_of {sorted(inter['as_of'].unique())}")

print("\n== 2. Recomputed backtest vs saved JSON (unfiltered) ==")
for name, col in dl.MODEL_COLS.items():
    key = {"Seasonal Naive (SN-12)": "Baseline_SN12", "Moving Average (MA-6)": "Baseline_MA6", "LightGBM": "Model_LGBM"}[name]
    w, b = dl.wape_bias(pred["y"], pred[col])
    ref = met["breakdowns"][key]["overall"]
    print(f"  {name:<22} recomputed WAPE {w:.4f} Bias {b:+.4f} | saved WAPE {ref['WAPE']:.4f} Bias {ref['Bias']:+.4f}")
    check(round(w, 4) == ref["WAPE"] and round(b, 4) == ref["Bias"], f"{name} matches saved metrics")

print("\n== 3. Filter helper ==")
f = dl.apply_filters(train, {"Product_Family": [master["Product_Family"].iloc[0]], "Region": []})
check(len(f) > 0 and (f["Product_Family"] == master["Product_Family"].iloc[0]).all(), "single-family filter applied")

print("\n== 4. Full app headless (AppTest) ==")
from streamlit.testing.v1 import AppTest  # noqa: E402

at = AppTest.from_file(str(HERE / "app.py"), default_timeout=300).run()
check(len(at.exception) == 0, f"app renders unfiltered (exceptions: {[e.value for e in at.exception]})")
check(len(at.tabs) == 5, f"five tabs rendered ({len(at.tabs)})")
check(len(at.metric) >= 6, f"KPI cards rendered ({len(at.metric)})")
fam = dl.load_master()["Product_Family"].iloc[0]
at.sidebar.multiselect[0].set_value([fam]).run()
check(len(at.exception) == 0, f"app renders with Product_Family filter ({fam})")
at.sidebar.multiselect[2].set_value(["Europe"]).run()
check(len(at.exception) == 0, "app renders with Product_Family + Region filters")
print("\nSMOKE TEST PASSED")
