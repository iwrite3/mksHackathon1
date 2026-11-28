#!/usr/bin/env python
"""Core Step 3: anomaly detection and register (Celeris demand dataset).

Every anomaly gets one category:
  Data Error            -> fix in cleaning (values are NOT changed here)
  Real Business Event   -> keep and model/explain; stockouts are unconstrained in Advanced
  Unexplained Outlier   -> investigate in Advanced

Reads the Core outputs in data/processed/ and raw/inventory_stockouts.csv.
Writes:
  outputs/anomalies/anomaly_register.parquet and anomaly_register.csv
  outputs/anomalies/anomaly_summary.json

Usage (from project root):  python src/03_anomalies_core.py --raw-dir raw
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
eda = importlib.import_module("01_eda_profile")

MOD_Z_THRESHOLD = 3.5
MIN_BASELINE = 8          # minimum positive, non-error points per (SKU_ID, Region) to score
PRICE_GROUP_MIN = 3       # minimum regions in a SKU-month to compare prices
PRICE_DEV = 0.01          # price differs from SKU-month median by more than 1%
SURCHARGE_EVENT = "EV-027"

REGISTER_COLS = ["Record_ID", "Date", "SKU_ID", "Region", "Product_Family", "Customer_Name",
                 "Units_Sold", "Unit_Price_USD", "Revenue_USD", "anomaly_category", "anomaly_type",
                 "reason", "recommended_action", "evidence_event_id", "mod_z_score"]
CHANNEL_CANON = {"directoem": "Direct OEM", "oemdirect": "Direct OEM",
                 "tier1distributor": "Tier-1 Distributor", "t1distributor": "Tier-1 Distributor",
                 "aftermarket": "Aftermarket", "export": "Export"}
REV_SUBTYPE = {"~0.01x": "revenue_scale_0.01x", "~0.1x": "revenue_scale_0.1x", "~10x": "revenue_10x",
               "~12x": "revenue_12x", "80-100x": "revenue_80_100x", "~1000x": "revenue_1000x",
               "0.66-0.95x (FX-like)": "revenue_fx_like_0.66_0.95x", "1.05-1.5x (FX-like)": "revenue_fx_like_1.05_1.5x",
               "zero": "revenue_zero_vs_units_price", "other": "revenue_reconciliation_mismatch"}
PRICE_SUBTYPE_BINS = [("price_x100_cents", 80.0, 120.0), ("price_x10_decimal", 8.5, 11.5),
                      ("price_x0.89_eur_like", 0.85, 0.93)]


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------
def load_inputs(raw_dir: Path) -> dict:
    proc = PROJECT_ROOT / "data" / "processed"
    t = pd.read_parquet(proc / "train_core_clean.parquet")
    master = pd.read_parquet(proc / "sku_master_clean.parquet")
    events = pd.read_parquet(proc / "events_calendar_clean.parquet")
    macro = pd.read_parquet(proc / "macro_indicators_raw_checked.parquet")
    inv = pd.read_csv(raw_dir / "inventory_stockouts.csv", dtype=str, keep_default_na=False, na_values=[""])
    inv = inv.assign(Date=eda.canonical_month(inv["Date"]).dt.strftime("%Y-%m"),
                     SKU_ID=eda.canon_sku(inv["SKU_ID"]), Region=eda.canon_region(inv["Region"]))
    for c in ["Lost_Units", "Backordered_Units", "Shipped_Units", "Requested_Units", "Carried_In_Units"]:
        inv[c] = eda.to_num(inv[c])
    assert not inv.duplicated(["Date", "SKU_ID", "Region"]).any(), "duplicate inventory keys"
    return {"train": t, "master": master, "events": events, "macro": macro, "inv": inv}


# ----------------------------------------------------------------------------
# Event matching (month AND scope)
# ----------------------------------------------------------------------------
def match_events(t: pd.DataFrame, events: pd.DataFrame) -> pd.Series:
    """Joined Event_IDs whose month window and scope contain the row."""
    acc = pd.Series("", index=t.index, dtype=object)
    for ev in events.itertuples(index=False):
        start = ev.Start_Month
        end = ev.End_Month if isinstance(ev.End_Month, str) else "9999-12"  # open-ended
        time_ok = (t["Date"] >= start) & (t["Date"] <= end)
        val = ev.Scope_Value
        if ev.Scope_Type == "Global":
            scope_ok = pd.Series(True, index=t.index)
        elif ev.Scope_Type == "Region":
            scope_ok = t["Region"] == eda.canon_region(pd.Series([val])).iloc[0]
        elif ev.Scope_Type == "Product_Family":
            scope_ok = t["Product_Family"] == val
        elif ev.Scope_Type == "Channel":
            key = val.lower().replace(" ", "").replace("-", "")
            scope_ok = t["Sales_Channel"] == CHANNEL_CANON[key]
        elif ev.Scope_Type == "Customer":
            cust, reg = [x.strip() for x in val.split("|")]
            scope_ok = (t["Customer_Name"] == cust) & (t["Region"] == eda.canon_region(pd.Series([reg])).iloc[0])
        else:
            raise ValueError(f"unknown Scope_Type {ev.Scope_Type} in {ev.Event_ID}")
        m = time_ok & scope_ok
        prefix = acc.where(acc == "", acc + ";")
        acc = acc.where(~m, prefix + ev.Event_ID)
    return acc


# ----------------------------------------------------------------------------
# Data Errors
# ----------------------------------------------------------------------------
def classify_data_errors(t: pd.DataFrame, events: pd.DataFrame, master: pd.DataFrame) -> tuple[pd.Series, pd.Series, dict]:
    """Return (primary anomaly_type, reasons, stats). Empty string where the row is not a Data Error."""
    U = t["Units_Sold"].astype("float64")
    P = t["Unit_Price_USD"]
    R = t["Revenue_USD"]
    expected = U * P
    prim = pd.Series("", index=t.index, dtype=object)
    reason = pd.Series("", index=t.index, dtype=object)
    stats: dict = {}

    def add(mask: pd.Series, primary, text: pd.Series) -> None:
        nonlocal prim, reason
        mask = mask.fillna(False).astype(bool)
        prim = prim.where(~(mask & (prim == "")), primary)
        sep = np.where(reason == "", "", reason + " | ")
        reason = reason.where(~mask, pd.Series(sep, index=t.index) + text)

    # 1. Negative units (sign flips)
    neg = U < 0
    add(neg, "negative_units_sign_flip", "Units_Sold=" + U.astype(str) + " is negative (sign flip suspected)")

    # 2. Revenue does not reconcile with Units_Sold x Unit_Price_USD (> 0.01)
    valid = U.notna() & P.notna() & R.notna()
    mism = valid & ((R - expected).abs() > 0.01)
    ratio = R / expected.replace(0, np.nan)
    rbin = eda.bin_ratio(ratio)
    sub = rbin.map(REV_SUBTYPE).fillna("revenue_reconciliation_mismatch").astype(object)
    sub = sub.where(~(valid & (expected == 0) & (R != 0)), "revenue_without_units_or_price")
    add(mism, sub, "Revenue=" + R.astype(str) + " vs Units x Price=" + expected.round(2).astype(str)
        + " (ratio " + ratio.round(4).astype(str) + ")")
    stats["revenue_mismatch_rows"] = int(mism.sum())
    stats["revenue_mismatch_by_subtype"] = {k: int(v) for k, v in sub[mism].value_counts().items()}

    # 3. Unit price differs from the same SKU-month median across regions (price > 0 only)
    pos = P.where(P > 0)
    key = [t["SKU_ID"], t["Date"]]
    med = pos.groupby(key).transform("median")
    cnt = pos.groupby(key).transform("count")
    pr = pos / med
    dev = (pr - 1).abs()
    w = events.loc[events["Event_ID"] == SURCHARGE_EVENT].iloc[0]
    in_surcharge = (t["Date"] >= w["Start_Month"]) & (t["Date"] <= w["End_Month"])
    price_dev = pos.notna() & (cnt >= PRICE_GROUP_MIN) & (dev > PRICE_DEV)
    stats["price_dev_rows_checked_groups"] = int((pos.notna() & (cnt >= PRICE_GROUP_MIN)).sum())
    stats["price_dev_excluded_small_groups"] = int((pos.notna() & (cnt < PRICE_GROUP_MIN) & (dev > PRICE_DEV)).sum())
    stats[f"price_dev_excluded_{SURCHARGE_EVENT}_window"] = int((price_dev & in_surcharge).sum())
    price_mask = price_dev & ~in_surcharge
    ptype = pd.Series("price_cross_region_mismatch", index=t.index, dtype=object)
    for label, lo, hi in PRICE_SUBTYPE_BINS:
        ptype = ptype.where(~pr.between(lo, hi), label)
    add(price_mask, ptype, "Unit_Price=" + P.astype(str) + " vs SKU-month median " + med.round(2).astype(str)
        + " across " + cnt.astype(str) + " regions (ratio " + pr.round(4).astype(str) + ")")
    stats["price_error_rows_by_subtype"] = {k: int(v) for k, v in ptype[price_mask].value_counts().items()}

    # 4. Pre-launch sales (SKU master mismatch)
    launch = t["SKU_ID"].map(master.set_index("SKU_ID")["Launch_Month"])
    add(t["flag_pre_launch"], "pre_launch_sales_master_mismatch",
        "Date " + t["Date"] + " is before master Launch_Month " + launch.astype(str))

    # 5. 2062 typo, already fixed in Core (logged for traceability)
    add(t["flag_date_fixed_2062"], "date_typo_2062_fixed_in_core",
        "Date_raw=" + t["Date_raw"] + " corrected to Date=" + t["Date"])

    return prim, reason, stats


# ----------------------------------------------------------------------------
# Real business events: supply-constrained stockouts
# ----------------------------------------------------------------------------
def stockout_matches(t: pd.DataFrame, inv: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    flag = (inv["Lost_Units"] > 0) | (inv["Backordered_Units"] > 0)
    s = inv.loc[flag, ["Date", "SKU_ID", "Region", "Requested_Units", "Shipped_Units",
                       "Lost_Units", "Backordered_Units", "Stockout_Days", "Reason"]]
    keys = ["Date", "SKU_ID", "Region"]
    m = t[keys].merge(s, on=keys, how="left")
    assert len(m) == len(t), "stockout merge changed row count"
    m.index = t.index
    stats = {
        "inventory_rows_with_lost_or_backorder": int(len(s)),
        "matched_to_train_row": int(m["Lost_Units"].notna().sum()),
        "inventory_rows_without_train_row": int(len(s) - t.merge(s, on=keys).shape[0]),
    }
    return m, stats


# ----------------------------------------------------------------------------
# Unexplained outliers: robust modified z-score per (SKU_ID, Region)
# ----------------------------------------------------------------------------
def score_units(t: pd.DataFrame, is_error: pd.Series) -> tuple[pd.Series, dict]:
    """mod_z = 0.6745 * (x - median) / MAD on positive, non-error rows of each series.
    If MAD == 0, fall back to (x - median) / (IQR / 1.349). Zero-order rows are not scored (Rule 3)."""
    u = t["Units_Sold"].astype("float64")
    keys = ["SKU_ID", "Region"]
    base_mask = (u > 0) & ~is_error
    g = pd.DataFrame({"SKU_ID": t["SKU_ID"], "Region": t["Region"], "u": u.where(base_mask)})
    g["dev"] = (g["u"] - g.groupby(keys)["u"].transform("median")).abs()
    st = g.groupby(keys).agg(med=("u", "median"), mad=("dev", "median"),
                             q1=("u", lambda x: x.quantile(0.25)), q3=("u", lambda x: x.quantile(0.75)),
                             n=("u", "count")).reset_index()
    rows = t[keys].merge(st, on=keys, how="left")
    rows.index = t.index
    mad_ok = rows["mad"] > 0
    sig_iqr = (rows["q3"] - rows["q1"]) / 1.349
    z_mad = 0.6745 * (u - rows["med"]) / rows["mad"]
    z_iqr = (u - rows["med"]) / sig_iqr
    z = z_mad.where(mad_ok, z_iqr)
    z = z.replace([np.inf, -np.inf], np.nan)
    scoreable = (u > 0) & ~is_error & (rows["n"] >= MIN_BASELINE) & z.notna()
    z = z.where(scoreable)
    stats = {
        "series_with_baseline": int((st["n"] >= 1).sum()),
        "series_scored": int((st["n"] >= MIN_BASELINE).sum()),
        "series_too_short_not_scored": int((st["n"] < MIN_BASELINE).sum()),
        "rows_scored": int(scoreable.sum()),
        "rows_zero_units_not_scored": int(((u == 0) & ~is_error).sum()),
        "rows_scored_using_iqr_fallback": int((scoreable & ~mad_ok).sum()),
    }
    return z, stats


# ----------------------------------------------------------------------------
# Macro indicator errors (reported in the summary, not in the row register)
# ----------------------------------------------------------------------------
def macro_anomalies(macro: pd.DataFrame) -> list[dict]:
    out = []
    pmi = macro["ISM_Manufacturing_PMI"]
    others = pmi.dropna()
    lo, hi = others.quantile(0.01), others.quantile(0.99)
    bad = macro[(pmi < 20) | (pmi > 80)]
    for r in bad.itertuples(index=False):
        shifted = r.ISM_Manufacturing_PMI * 10
        out.append({"file": "macro_indicators", "Date": r.Date_canon, "field": "ISM_Manufacturing_PMI",
                    "value": float(r.ISM_Manufacturing_PMI), "anomaly_category": "Data Error",
                    "anomaly_type": "pmi_out_of_band_possible_decimal_shift",
                    "reason": (f"PMI {r.ISM_Manufacturing_PMI} outside 20-80 band; x10 = {shifted:.2f} "
                               f"{'is' if lo <= shifted <= hi else 'is not'} within p1-p99 of other months "
                               f"({lo:.1f}-{hi:.1f})"),
                    "recommended_action": "Fix in cleaning (confirm source value)"})
    for r in macro.loc[macro["flag_duplicate_month"]].sort_values("Date_canon").itertuples(index=False):
        out.append({"file": "macro_indicators", "Date": r.Date_canon, "field": "row",
                    "value": float(r.ISM_Manufacturing_PMI), "anomaly_category": "Data Error",
                    "anomaly_type": "duplicate_month_row",
                    "reason": f"Month {r.Date_canon} appears more than once (PMI={r.ISM_Manufacturing_PMI})",
                    "recommended_action": "Fix in cleaning (keep one row, confirm which)"})
    return out


# ----------------------------------------------------------------------------
# Register assembly
# ----------------------------------------------------------------------------
ACTION_BY_TYPE = {"date_typo_2062_fixed_in_core": "Already fixed in cleaning (log only)",
                  "pre_launch_sales_master_mismatch": "Fix in cleaning (verify master launch vs sales)"}


def build_register(t, events, master, inv):
    de_type, de_reason, de_stats = classify_data_errors(t, events, master)
    is_de = de_type != ""
    stock_m, stock_stats = stockout_matches(t, inv)
    is_stock = stock_m["Lost_Units"].notna()
    z, score_stats = score_units(t, is_de)
    cand = z.abs() > MOD_Z_THRESHOLD
    ev_ids = match_events(t, events)
    has_ev = ev_ids != ""
    spike_ev = cand & has_ev & ~is_de & ~is_stock
    unexp = cand & ~has_ev & ~is_de & ~is_stock

    stock_text = ("Lost_Units=" + stock_m["Lost_Units"].astype("Int64").astype(str)
                  + ", Backordered_Units=" + stock_m["Backordered_Units"].astype("Int64").astype(str)
                  + ", Stockout_Days=" + stock_m["Stockout_Days"].astype(str)
                  + ", Reason=" + stock_m["Reason"].astype(str))
    dir_word = np.where(z > 0, "spike", "dip")
    score_text = ("Units=" + t["Units_Sold"].astype(str) + " mod_z=" + z.round(2).astype(str))

    cat = np.select([is_de, is_stock, spike_ev, unexp],
                    ["Data Error", "Real Business Event", "Real Business Event", "Unexplained Outlier"], "")
    typ = np.select([is_de, is_stock, spike_ev, unexp],
                    [de_type, "supply_constrained_stockout",
                     np.where(z > 0, "demand_spike_during_event", "demand_dip_during_event"),
                     np.where(z > 0, "unexplained_spike", "unexplained_dip")], "")
    reason = np.select([is_de, is_stock, spike_ev, unexp],
                       [de_reason, stock_text, score_text + " | overlaps event " + ev_ids,
                        score_text + " | no matching event or stockout"], "")
    action = np.select([is_de, is_stock, spike_ev, unexp],
                       [de_type.map(lambda x: ACTION_BY_TYPE.get(x, "Fix in cleaning")),
                        "Unconstrain in Advanced", "Keep & Model / Explain", "Investigate in Advanced"], "")
    evid = np.where((is_stock | spike_ev) & has_ev, ev_ids, None)

    reg = pd.DataFrame({
        "Record_ID": t["Record_ID"], "Date": t["Date"], "SKU_ID": t["SKU_ID"], "Region": t["Region"],
        "Product_Family": t["Product_Family"], "Customer_Name": t["Customer_Name"],
        "Units_Sold": t["Units_Sold"], "Unit_Price_USD": t["Unit_Price_USD"], "Revenue_USD": t["Revenue_USD"],
        "anomaly_category": cat, "anomaly_type": typ, "reason": reason,
        "recommended_action": action, "evidence_event_id": evid, "mod_z_score": z.round(4),
    })
    reg = reg.loc[reg["anomaly_category"] != ""].reset_index(drop=True)[REGISTER_COLS]
    return reg, {"data_error": de_stats, "stockout": stock_stats, "scoring": score_stats,
                 "event_matched_rows": int(has_ev.sum()), "candidates_abs_modz_gt_3_5": int(cand.sum()),
                 "candidates_in_event": int(spike_ev.sum()), "candidates_unexplained": int(unexp.sum())}, stock_m


# ----------------------------------------------------------------------------
# Context for the top unexplained outliers
# ----------------------------------------------------------------------------
def context_rows(top: pd.DataFrame, t: pd.DataFrame, stock_m: pd.DataFrame) -> list[dict]:
    pos = t[t["Units_Sold"] > 0]
    sku_region = {k: g.set_index("Date")["Units_Sold"].astype(float).to_dict()
                  for k, g in t.groupby(["SKU_ID", "Region"])}
    price_m = (t.loc[t["Unit_Price_USD"] > 0].groupby(["SKU_ID", "Date"])["Unit_Price_USD"].median())
    stock_keys = set(map(tuple, t.loc[stock_m["Lost_Units"].notna(), ["SKU_ID", "Region", "Date"]].values))
    out = []
    for r in top.itertuples(index=False):
        series = sku_region.get((r.SKU_ID, r.Region), {})
        p = pd.Period(r.Date, freq="M")
        neighbors = {}
        for k in [-3, -2, -1, 1, 2, 3]:
            m = (p + k).strftime("%Y-%m")
            neighbors[f"{k:+d}m {m}"] = series.get(m)
        nxt = []
        sp = price_m.get(r.SKU_ID)
        if sp is not None:
            months = sp.index.tolist()
            for k in [1, 2, 3]:
                m = (p + k).strftime("%Y-%m")
                pm = (p + k - 1).strftime("%Y-%m")
                if m in sp.index and pm in sp.index and abs(sp[m] - sp[pm]) > 0.01:
                    nxt.append(m)
        near_stock = [(p + k).strftime("%Y-%m") for k in range(-2, 3)
                      if (r.SKU_ID, r.Region, (p + k).strftime("%Y-%m")) in stock_keys]
        out.append({"Record_ID": r.Record_ID, "Date": r.Date, "SKU_ID": r.SKU_ID, "Region": r.Region,
                    "Product_Family": r.Product_Family, "Customer_Name": r.Customer_Name,
                    "Units_Sold": int(r.Units_Sold), "Unit_Price_USD": float(r.Unit_Price_USD),
                    "mod_z_score": float(r.mod_z_score), "anomaly_type": r.anomaly_type,
                    "neighbor_units": {k: (None if v is None or pd.isna(v) else float(v)) for k, v in neighbors.items()},
                    "sku_price_change_within_next_3_months": nxt,
                    "stockout_months_within_2_months": near_stock})
    return out


def summary_tables(reg: pd.DataFrame) -> dict:
    return {
        "by_anomaly_category": {k: int(v) for k, v in reg["anomaly_category"].value_counts().items()},
        "by_anomaly_type": {f"{c} | {ty}": int(v) for (c, ty), v in
                            reg.groupby(["anomaly_category", "anomaly_type"]).size().items()},
        "by_Product_Family": {f"{c} | {f}": int(v) for (c, f), v in
                              reg.groupby(["anomaly_category", "Product_Family"]).size().items()},
        "by_Region": {f"{c} | {r}": int(v) for (c, r), v in
                      reg.groupby(["anomaly_category", "Region"]).size().items()},
    }


def print_breakdown(reg: pd.DataFrame, tabs: dict) -> None:
    print(f"\n  register rows: {len(reg):,}")
    print("  by category:", tabs["by_anomaly_category"])
    print("\n  by category | type:")
    for k, v in tabs["by_anomaly_type"].items():
        print(f"    {v:>7,}  {k}")
    print("\n  by category | Product_Family:")
    for k, v in tabs["by_Product_Family"].items():
        print(f"    {v:>7,}  {k}")
    print("\n  by category | Region:")
    for k, v in tabs["by_Region"].items():
        print(f"    {v:>7,}  {k}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Anomaly detection and register for the Celeris dataset.")
    ap.add_argument("--raw-dir", default="raw")
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir) if Path(args.raw_dir).is_absolute() else PROJECT_ROOT / args.raw_dir
    out = PROJECT_ROOT / "outputs" / "anomalies"
    out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 240)
    pd.set_option("display.max_colwidth", 90)

    d = load_inputs(raw_dir)
    t = d["train"]
    print(f"Loaded train_core_clean: {len(t):,} rows; inventory: {len(d['inv']):,} rows")

    reg, stats, stock_m = build_register(t, d["events"], d["master"], d["inv"])
    print("\n== Register ==")
    print_breakdown(reg, summary_tables(reg))
    print("\n  detection stats:", json.dumps(stats, indent=2, default=str))

    reg.to_parquet(out / "anomaly_register.parquet", index=False)
    reg.to_csv(out / "anomaly_register.csv", index=False)

    unexp_rows = reg.loc[reg["anomaly_category"] == "Unexplained Outlier"].copy()
    top = unexp_rows.assign(_abs=unexp_rows["mod_z_score"].abs()).sort_values("_abs", ascending=False).head(15)
    ctx = context_rows(top, t, stock_m)
    macro = macro_anomalies(d["macro"])

    summary = {
        "generated_by": "src/03_anomalies_core.py",
        "rules": {
            "mod_z_threshold": MOD_Z_THRESHOLD, "min_baseline_points": MIN_BASELINE,
            "price_group_min_regions": PRICE_GROUP_MIN, "price_deviation": PRICE_DEV,
            "surcharge_event_excluded_from_price_check": SURCHARGE_EVENT,
        },
        "counts": {"train_rows": int(len(t)), "register_rows": int(len(reg))},
        **summary_tables(reg),
        "detection_stats": stats,
        "macro_anomalies": macro,
        "top15_unexplained_outliers": ctx,
    }
    (out / "anomaly_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print("\n== Macro anomalies ==")
    for m in macro:
        print(f"  {m['Date']} {m['field']}: {m['anomaly_type']} | {m['reason']}")
    print("\n== Top 15 unexplained outliers (by |mod_z|) ==")
    cols = ["Record_ID", "Date", "SKU_ID", "Region", "Units_Sold", "Unit_Price_USD", "mod_z_score", "anomaly_type"]
    print(top[cols].to_string(index=False))
    print("\n  neighbor units (-3..+3 months) and context:")
    for c in ctx:
        nb = ", ".join(f"{k.split()[1]}:{'-' if v is None else int(v)}" for k, v in c["neighbor_units"].items())
        print(f"  {c['SKU_ID']} {c['Region']} {c['Date']} units={c['Units_Sold']} | {nb} | "
              f"price changes next 3m={c['sku_price_change_within_next_3_months']} | "
              f"stockouts +/-2m={c['stockout_months_within_2_months']}")
    print(f"\nWrote {out / 'anomaly_register.parquet'}, {out / 'anomaly_register.csv'}, {out / 'anomaly_summary.json'}")


if __name__ == "__main__":
    main()
