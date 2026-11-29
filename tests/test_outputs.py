"""Automated output checks for the Celeris submission.

Run:  python tests/test_outputs.py   (or: pytest tests/test_outputs.py)
Exit code 0 only when every check passes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW_TEST = ROOT / "raw" / "test.csv"
TEST_COPY = ROOT / "outputs" / "dashboard_inputs" / "test.csv"   # tracked copy used when raw/ is not shipped
SKU = ROOT / "data" / "processed" / "sku_master_advanced.parquet"
SUB = ROOT / "outputs" / "submission_final.csv"
HIER = ROOT / "outputs" / "models" / "hierarchy_reconciliation.json"
CLEAN = ROOT / "outputs" / "cleaning" / "advanced_cleaning_report.json"
QM = ROOT / "outputs" / "models" / "expert_quantile_metrics.json"
EXPERT = ROOT / "outputs" / "models" / "expert_test_forecast.parquet"


def _test_keys() -> pd.DataFrame:
    p = RAW_TEST if RAW_TEST.exists() else TEST_COPY
    return pd.read_csv(p, dtype=str, keep_default_na=False, na_values=[""],
                       usecols=["Date", "SKU_ID", "Region"])


def _post_eol_mask(df: pd.DataFrame) -> np.ndarray:
    eol = pd.read_parquet(SKU).set_index("SKU_ID")["EOL_Month"].dropna().to_dict()
    e = df["SKU_ID"].map(eol).fillna("").astype(str).to_numpy()
    return (e != "") & (df["Date"].astype(str).to_numpy() > e)


def test_submission_rows_and_values():
    sub = pd.read_csv(SUB, dtype={"Units_Sold_Forecast": "string"}, keep_default_na=False, na_values=[""])
    keys = _test_keys()
    assert len(sub) == 58219 and len(keys) == 58219, (len(sub), len(keys))
    assert list(sub.columns) == ["Date", "SKU_ID", "Region", "Units_Sold_Forecast"], list(sub.columns)
    assert (sub[["Date", "SKU_ID", "Region"]].to_numpy() == keys.to_numpy()).all(), "row order/keys differ from test.csv"
    u = pd.to_numeric(sub["Units_Sold_Forecast"], errors="coerce")
    assert u.notna().all(), "null or non-numeric units"
    assert (u >= 0).all(), "negative units"
    assert (u == np.floor(u)).all(), "non-integer units"
    post = _post_eol_mask(sub)
    assert int(post.sum()) == 156, f"post-EOL rows {int(post.sum())} != 156"
    assert (u[post] == 0).all(), "post-EOL rows must be 0"


def test_hierarchy_zero_discrepancy():
    h = json.loads(HIER.read_text(encoding="utf-8"))
    bad = {k: v for k, v in h["max_abs_discrepancy_by_level"].items() if v != 0.0}
    assert not bad, f"non-zero discrepancies: {bad}"
    viol = {k: v for k, v in h["quantile_order_violations_at_aggregates"].items() if v}
    assert not viol, f"quantile order violated at aggregates: {viol}"


def test_advanced_revenue_reconciliation():
    c = json.loads(CLEAN.read_text(encoding="utf-8"))
    n = c["remaining_revenue_mismatch_gt_0p05"]["count"]
    assert n == 0, f"remaining revenue mismatches > $0.05: {n}"


def test_expert_quantile_metrics_and_bands():
    qm = json.loads(QM.read_text(encoding="utf-8"))
    cov = qm["fold3"]["coverage_P10_P90"]["all_rows"]
    assert 0.0 <= cov <= 1.0, cov
    e = pd.read_parquet(EXPERT)
    assert len(e) == 58219, len(e)
    assert (e["P10"] <= e["P50"]).all() and (e["P50"] <= e["P90"]).all(), "P10 <= P50 <= P90 violated"
    assert (e["P10"] >= 0).all(), "negative P10"
    assert e[["P10", "P50", "P90"]].notna().all().all(), "null quantiles"


TESTS = [v for k, v in dict(globals()).items() if k.startswith("test_") and callable(v)]


def main() -> int:
    failed = 0
    for fn in TESTS:
        try:
            fn()
            print(f"PASS  {fn.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL  {fn.__name__}: {exc}")
    total = len(TESTS)
    print(f"\n{total - failed}/{total} checks passed ({100.0 * (total - failed) / total:.0f}%)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
