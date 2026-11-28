#!/usr/bin/env python
"""Core Step 2: data cleaning (Celeris demand dataset).

Reads the raw CSVs and never writes to them. Writes:
  data/processed/train_core_clean.parquet
  data/processed/sku_master_clean.parquet
  data/processed/events_calendar_clean.parquet
  data/processed/macro_indicators_raw_checked.parquet
  outputs/cleaning/data_health_report.json
  outputs/cleaning/customer_name_mapping.csv

Advanced issues (negative units, revenue mismatch, cross-region price differences,
pre-launch sales) are FLAGGED as boolean columns only. Their values are not changed here.

Usage (from project root):
  python src/02_clean_core.py --raw-dir raw
"""
from __future__ import annotations

import argparse
import difflib
import importlib
import json
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
eda = importlib.import_module("01_eda_profile")  # reuse canonical SKU / Region / month parsers

FILE_KEYS = ["Date", "SKU_ID", "Region"]
CANON_CHANNELS = ["Direct OEM", "Tier-1 Distributor", "Aftermarket", "Export"]
SALES_CHANNEL_CANON = {
    "directoem": "Direct OEM", "oemdirect": "Direct OEM",
    "tier1distributor": "Tier-1 Distributor", "t1distributor": "Tier-1 Distributor",
    "aftermarket": "Aftermarket",
    "export": "Export",
}
HEALTH: dict = {"steps": [], "issues": [], "mappings": {}}


# ----------------------------------------------------------------------------
# Logging helpers
# ----------------------------------------------------------------------------
def step(name: str, before: int, after: int) -> None:
    HEALTH["steps"].append({"step": name, "rows_before": int(before), "rows_after": int(after)})
    print(f"  [step] {name}: {before:,} -> {after:,}")


def issue(file: str, issue_type: str, before: int, after: int, action: str) -> None:
    HEALTH["issues"].append({"file": file, "issue": issue_type, "before": int(before),
                             "after": int(after), "action": action})
    print(f"  {file} | {issue_type}: before={int(before):,} after={int(after):,} | {action}")


def show(df: pd.DataFrame, cols: list[str], n: int = 5) -> None:
    if len(df):
        print(textwrap.indent(df[cols].head(n).to_string(index=False, max_colwidth=36), "      "))


# ----------------------------------------------------------------------------
# Customer_Name mapping (exact -> case/spacing -> normalized -> fuzzy)
# ----------------------------------------------------------------------------
def _norm_name(x: str) -> str:
    return "".join(ch for ch in x.lower().replace("inc.", "") if ch.isalnum())


def map_customers(raw: pd.Series, canon: list[str]) -> pd.DataFrame:
    """One row per distinct raw name with its canonical match and how it was matched."""
    canon_lower = {c.lower(): c for c in canon}
    canon_norm = {_norm_name(c): c for c in canon}
    rows = []
    for v, n in raw.value_counts().items():
        squeezed = " ".join(v.split())
        sim2 = 0.0
        if v in canon:
            method, target, sim = "exact", v, 1.0
        elif squeezed.lower() in canon_lower:
            method, target, sim = "case/spacing", canon_lower[squeezed.lower()], 1.0
        elif _norm_name(v) in canon_norm:
            method, target, sim = "normalized (Inc./punctuation/missing space)", canon_norm[_norm_name(v)], 1.0
        else:
            scores = sorted(((difflib.SequenceMatcher(None, _norm_name(v), _norm_name(c)).ratio(), c)
                             for c in canon), reverse=True)
            (sim, target), (sim2, _) = scores[0], scores[1]
            method = "fuzzy"
        ambiguous = method == "fuzzy" and (sim - sim2) < 0.05
        mapped = sim >= 0.85 and not ambiguous
        rows.append({
            "raw": v, "rows": int(n), "method": method,
            "canonical": target if mapped else None,
            "closest": target, "similarity": round(sim, 3), "second_similarity": round(sim2, 3),
            "ambiguous": bool(ambiguous),
            "highlight": bool(sim < 0.85 or ambiguous),
        })
    return pd.DataFrame(rows)


def print_mapping_table(tab: pd.DataFrame) -> None:
    print("\n  Customer_Name mapping table (raw -> canonical). '!!' = similarity < 0.85 or tie/ambiguous.")
    print(f"  {'':2} {'raw value':<34}{'rows':>7}  {'method':<42}{'canonical':<26}{'sim':>6}{'2nd':>7}")
    for _, r in tab.sort_values(["highlight", "method", "raw"], ascending=[False, True, True]).iterrows():
        flag = "!!" if r["highlight"] else "  "
        print(f"  {flag} {r['raw']:<34}{r['rows']:>7,}  {r['method']:<42}"
              f"{str(r['canonical']):<26}{r['similarity']:>6.3f}{r['second_similarity']:>7.3f}")


# ----------------------------------------------------------------------------
# Train cleaning steps
# ----------------------------------------------------------------------------
def dedupe_train(train: pd.DataFrame) -> pd.DataFrame:
    """Rule 2: per Record_ID keep the row with the latest Load_Timestamp. Exact ties kept once."""
    t = train.assign(_ts=pd.to_datetime(train["Load_Timestamp"], errors="raise"))
    body = [c for c in train.columns if c != "Load_Timestamp"]
    t = t.sort_values(["Record_ID", "_ts"], kind="mergesort")
    tie = t[t.duplicated(["Record_ID", "_ts"], keep=False)]
    per_group = tie.groupby(["Record_ID", "_ts"])[body].nunique(dropna=False).max(axis=1)
    print(f"  timestamp-tie groups: {len(per_group):,} (identical content {int((per_group <= 1).sum()):,}, "
          f"different content {int((per_group > 1).sum()):,})")
    if (per_group > 1).any():
        print("  tie groups with different content (kept row = last in file order):")
        bad_ids = per_group[per_group > 1].index.get_level_values(0)[:5]
        show(t[t["Record_ID"].isin(bad_ids)], ["Record_ID", "Date", "SKU_ID", "Region", "Units_Sold", "Load_Timestamp"], 10)
    clean = t.drop_duplicates("Record_ID", keep="last").drop(columns="_ts").sort_index()
    issue("train", "Record_ID loaded twice (keep latest Load_Timestamp)", len(train), len(clean),
          "dropped older/duplicate Record_ID rows")
    issue("train", "timestamp ties with different content", int((per_group > 1).sum()), int((per_group > 1).sum()),
          "reported only; kept last row in file order")
    return clean


def standardize_labels(t: pd.DataFrame, cust_map: dict[str, str]) -> pd.DataFrame:
    t = t.copy()
    before = t["SKU_ID"].ne(eda.canon_sku(t["SKU_ID"])).sum()
    t["SKU_ID"] = eda.canon_sku(t["SKU_ID"])
    issue("train", "SKU_ID non-canonical (case/underscore/spacing/zero-pad)", before, 0,
          "canonicalised to AAA-999")

    blank_before = t["Region"].isna().sum()
    canon_regions = ["Asia Pacific", "Europe", "India", "Latin America", "Middle East & Africa", "North America"]
    labelled_before = int((t["Region"].notna() & ~t["Region"].isin(canon_regions)).sum())
    t["Region"] = eda.canon_region(t["Region"].fillna(""))
    t.loc[t["Region"].isna(), "Region"] = np.nan  # blank stays blank
    unmapped = t["Region"].isna().sum() - blank_before
    assert unmapped == 0, f"{unmapped} Region values not mapped"
    issue("train", "Region non-canonical labels (APAC, EU, LATAM, NA, case, spacing)", labelled_before, 0,
          "mapped to 6 canonical regions")

    before = int((~t["Sales_Channel"].isin(CANON_CHANNELS)).sum())  # non-canonical rows, raw
    key = t["Sales_Channel"].str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    t["Sales_Channel"] = key.map(SALES_CHANNEL_CANON)
    assert t["Sales_Channel"].notna().all(), "unmapped Sales_Channel"
    print(f"  Sales_Channel nunique after mapping: {t['Sales_Channel'].nunique()} (must be 4)")
    assert set(t["Sales_Channel"].unique()) == set(CANON_CHANNELS)
    issue("train", "Sales_Channel casing/spacing/alias variants", int(before), 0,
          "mapped to 4 canonical channels")

    before = (t["Customer_Name"] != t["Customer_Name"].map(cust_map)).sum()
    t["Customer_Name"] = t["Customer_Name"].map(cust_map)
    assert t["Customer_Name"].notna().all(), "unmapped Customer_Name after mapping"
    issue("train", "Customer_Name raw variants (220 values)", int(before), 0,
          "mapped to 12 canonical names (see customer_name_mapping.csv)")
    return t


def fill_from_master(t: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    m = master.drop_duplicates("SKU_ID").set_index("SKU_ID")
    for col in ["Product_Family", "SKU_Description"]:
        null = t[col].isna()
        n_null = int(null.sum())
        t.loc[null, col] = t.loc[null, "SKU_ID"].map(m[col])
        left = int(t[col].isna().sum())
        issue("train", f"{col} blank", n_null, left, f"filled from sku_master via SKU_ID")
    mism = t["Business_Unit"].notna() & t["SKU_ID"].map(m["Business_Unit"]).notna() & \
        (t["Business_Unit"] != t["SKU_ID"].map(m["Business_Unit"]))
    issue("train", "Business_Unit differs from sku_master for the same SKU_ID", int(mism.sum()), int(mism.sum()),
          "reported only")
    return t


def standardize_dates(t: pd.DataFrame) -> pd.DataFrame:
    """Rule 1 and Rule 5: canonical YYYY-MM from 7 raw shapes; fix 2062 -> 2026; recompute Year/Month."""
    t = t.copy()
    t["Date_raw"] = t["Date"]
    d = eda.canonical_month(t["Date"])
    unparsed = int(d.isna().sum())
    assert unparsed == 0, f"{unparsed} Date values not parseable"
    shapes = t["Date_raw"].str.replace(r"[0-9]", "9", regex=True).str.replace(r"[A-Za-z]", "A", regex=True)
    print("  raw Date shapes:", {k: int(v) for k, v in shapes.value_counts().items()})

    bad = d.dt.year == 2062
    n_bad = int(bad.sum())
    assert (t.loc[bad, "Year"] == "2026").all(), "2062 rows whose Year is not 2026"
    ts_year = pd.to_datetime(t.loc[bad, "Load_Timestamp"]).dt.year
    assert (ts_year == 2026).all(), "2062 rows whose Load_Timestamp is not in 2026"
    year = np.where(bad, 2026, d.dt.year)
    d = pd.to_datetime({"year": year, "month": d.dt.month, "day": 1})
    t["Date"] = d.dt.strftime("%Y-%m")
    issue("train", "Date non-YYYY-MM shapes (7 raw formats parsed)", int((shapes != "9999-99").sum()), 0,
          "parsed to YYYY-MM")
    issue("train", "year 2062 typo (30)", n_bad, 0,
          "2062-* -> 2026-* (verified Year==2026 and Load_Timestamp in 2026)")
    yr_old = pd.to_numeric(t["Year"], errors="coerce")
    mo_old = pd.to_numeric(t["Month"], errors="coerce")
    mism = (yr_old != d.dt.year) | (mo_old != d.dt.month)
    issue("train", "Year/Month disagree with Date (before recompute)", int(mism.sum()), 0,
          "Year and Month recomputed from Date (Rule 1)")
    t["Year_raw"], t["Month_raw"] = t["Year"], t["Month"]
    t["Year"] = d.dt.year.astype("int64")
    t["Month"] = d.dt.month.astype("int64")
    t["flag_date_fixed_2062"] = bad.to_numpy()
    return t


# ----------------------------------------------------------------------------
# Region recovery (only unambiguous)
# ----------------------------------------------------------------------------
def recover_regions(t: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fill blank Region only when exactly one region is possible.

    Candidates = regions seen for the same (SKU_ID, Customer_Name) on other rows, minus regions
    already occupied at the same (Date, SKU_ID). Unique candidate -> fill. Otherwise stay blank.
    """
    t = t.copy()
    blank_idx = t.index[t["Region"].isna()]
    known = t.loc[t["Region"].notna(), ["SKU_ID", "Customer_Name", "Region"]].drop_duplicates()
    occupied = t.loc[t["Region"].notna(), ["Date", "SKU_ID", "Region"]].drop_duplicates().assign(_occ=1)
    blanks = t.loc[blank_idx, ["Date", "SKU_ID", "Customer_Name"]].reset_index().rename(columns={"index": "_row"})
    cand = blanks.merge(known, on=["SKU_ID", "Customer_Name"], how="left")
    cand = cand.merge(occupied, on=["Date", "SKU_ID", "Region"], how="left")
    cand = cand[cand["Region"].notna() & cand["_occ"].isna()]
    n_cand = cand.groupby("_row")["Region"].nunique()

    unique_rows = n_cand[n_cand == 1].index
    fill = cand[cand["_row"].isin(unique_rows)].drop_duplicates("_row")[["_row", "Date", "SKU_ID", "Region"]]
    # two blank rows of the same Date-SKU must not both take the same region
    clash = fill.duplicated(["Date", "SKU_ID", "Region"], keep=False)
    fill = fill[~clash]

    t.loc[fill["_row"].to_numpy(), "Region"] = fill["Region"].to_numpy()
    stats = {
        "blank_region_rows_before": int(len(blank_idx)),
        "recovered_unique": int(len(fill)),
        "ambiguous_multiple_candidates": int((n_cand > 1).sum()),
        "ambiguous_clash_with_other_fill": int(clash.sum()),
        "no_candidate": int(len(blank_idx) - len(n_cand)),
        "still_blank": int(t["Region"].isna().sum()),
    }
    issue("train", "Region blank (after dedupe)", stats["blank_region_rows_before"], stats["still_blank"],
          f"recovered {stats['recovered_unique']} uniquely via (SKU_ID, Customer_Name); "
          f"ambiguous {stats['ambiguous_multiple_candidates']}; no candidate {stats['no_candidate']}; "
          f"clash {stats['ambiguous_clash_with_other_fill']}")
    return t, stats


# ----------------------------------------------------------------------------
# Numeric parsing and flags
# ----------------------------------------------------------------------------
def parse_numeric(t: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    raw_u = t["Units_Sold"]
    comma = raw_u.str.contains(",", regex=False, na=False)
    stripped = raw_u.str.replace(",", "", regex=False)
    price0 = eda.to_num(t["Unit_Price_USD"]).eq(0)
    rev0 = eda.to_num(t["Revenue_USD"]).eq(0)
    dash = stripped.eq("-")
    dash_fix = dash & price0 & rev0
    units = eda.to_num(stripped)
    units[dash_fix] = 0.0
    assert (units.dropna() % 1 == 0).all(), "non-integer Units_Sold after parsing"

    issue("train", "Units_Sold comma-formatted (e.g. 9,600)", int(comma.sum()), 0,
          "commas stripped")
    issue("train", "Units_Sold '-' with Unit_Price_USD == 0 and Revenue_USD == 0", int(dash_fix.sum()), 0,
          "set to 0")
    left_dash = int((dash & ~dash_fix).sum())
    issue("train", "Units_Sold '-' not meeting price==0 and revenue==0", left_dash, left_dash,
          "left as NaN (not zero)")
    blanks = int(raw_u.isna().sum())
    issue("train", "Units_Sold true blank", blanks, blanks, "kept as NaN (never filled with 0)")
    unparsed = int((units.isna() & raw_u.notna() & ~dash).sum())
    issue("train", "Units_Sold other non-numeric text", unparsed, unparsed, "left as NaN; reported")

    t["Units_Sold"] = units.astype("Int64")
    t["Unit_Price_USD"] = eda.to_num(t["Unit_Price_USD"])
    t["Revenue_USD"] = eda.to_num(t["Revenue_USD"])
    return t


def add_flags(t: pd.DataFrame, master: pd.DataFrame) -> pd.DataFrame:
    t = t.copy()
    units = t["Units_Sold"].astype("float64")
    price = t["Unit_Price_USD"]
    rev = t["Revenue_USD"]

    t["flag_negative_units"] = (units < 0).fillna(False).to_numpy()

    valid = units.notna() & price.notna() & rev.notna()
    mismatch = valid & ((units * price - rev).abs() > 0.01)
    t["flag_revenue_mismatch"] = mismatch.to_numpy()

    pos = price.where(price > 0)
    g = pos.groupby([t["Date"], t["SKU_ID"]])
    spread = g.transform("max") - g.transform("min")
    t["flag_price_cross_region"] = ((spread > 0.005) & pos.notna()).fillna(False).to_numpy()

    launch = t["SKU_ID"].map(master.set_index("SKU_ID")["Launch_Month"])
    launch_dt = pd.to_datetime(launch + "-01", errors="coerce")
    date_dt = pd.to_datetime(t["Date"] + "-01")
    t["flag_pre_launch"] = (launch_dt.notna() & (date_dt < launch_dt)).to_numpy()
    t["flag_missing_region"] = t["Region"].isna().to_numpy()
    for c in ["flag_negative_units", "flag_revenue_mismatch", "flag_price_cross_region",
              "flag_pre_launch", "flag_missing_region"]:
        issue("train", c.replace("flag_", "flag: "), int(t[c].sum()), int(t[c].sum()),
              "flag only; values unchanged (Advanced issue)")
    return t


# ----------------------------------------------------------------------------
# Reference tables
# ----------------------------------------------------------------------------
def clean_master(master: pd.DataFrame) -> pd.DataFrame:
    m = master.copy()
    m["SKU_ID"] = eda.canon_sku(m["SKU_ID"])
    row = m["SKU_ID"].eq("PMP-004")
    assert row.sum() == 1, "PMP-004 not found exactly once in sku_master"
    before = m.loc[row, "Business_Unit"].iloc[0]
    m.loc[row, "Business_Unit"] = "Advanced Manufacturing"
    issue("sku_master", "PMP-004 Business_Unit", 1, 0,
          f"'{before}' -> 'Advanced Manufacturing' (as instructed)")
    m["Launch_Month"] = eda.canonical_month(m["Launch_Date"]).dt.strftime("%Y-%m")
    m["EOL_Month"] = eda.canonical_month(m["EOL_Date"]).dt.strftime("%Y-%m")
    return m


def clean_events(ev: pd.DataFrame) -> pd.DataFrame:
    e = ev.copy()
    e["Start_Date_Exact"] = e["Start_Date"]
    e["End_Date_Exact"] = e["End_Date"]
    e["Start_Month"] = eda.canonical_month(e["Start_Date"]).dt.strftime("%Y-%m")
    e["End_Month"] = eda.canonical_month(e["End_Date"]).dt.strftime("%Y-%m")
    assert e["Start_Month"].notna().all(), "unparseable event Start_Date"
    e = e.drop(columns=["Start_Date", "End_Date"])
    open_ended = int(e["End_Month"].isna().sum())
    issue("events_calendar", "open-ended events (blank End_Date)", open_ended, open_ended,
          "End_Month left as NaN (open-ended)")
    return e


def clean_macro(m: pd.DataFrame) -> pd.DataFrame:
    out = m.copy()
    d = eda.canonical_month(out["Date"])
    out["Date_canon"] = d.dt.strftime("%Y-%m")
    year = eda.to_num(out["Year"]); month = eda.to_num(out["Month"])
    out["date_matches_year_month"] = (d.dt.year == year) & (d.dt.month == month)
    out["flag_duplicate_month"] = out["Date_canon"].duplicated(keep=False)
    for c in out.columns:
        if c not in ("Date", "Date_canon", "date_matches_year_month", "flag_duplicate_month") and c != "Year" and c != "Month":
            out[c] = eda.to_num(out[c])
    out["Year"] = year.astype("Int64")
    out["Month"] = month.astype("Int64")
    issue("macro_indicators", "rows sharing a month", int(out["flag_duplicate_month"].sum()),
          int(out["flag_duplicate_month"].sum()), "flagged; values unchanged")
    return out


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
def null_counts(df: pd.DataFrame) -> dict[str, int]:
    return {c: int(v) for c, v in df.isna().sum().items() if v}


def main() -> None:
    ap = argparse.ArgumentParser(description="Core cleaning for the Celeris dataset.")
    ap.add_argument("--raw-dir", default="raw")
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir) if Path(args.raw_dir).is_absolute() else PROJECT_ROOT / args.raw_dir
    proc = PROJECT_ROOT / "data" / "processed"
    cln = PROJECT_ROOT / "outputs" / "cleaning"
    proc.mkdir(parents=True, exist_ok=True)
    cln.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)

    def rd(name: str) -> pd.DataFrame:
        return pd.read_csv(raw_dir / f"{name}.csv", dtype=str, keep_default_na=False, na_values=[""])

    print(f"Raw dir: {raw_dir}")
    train_raw, test, master_raw, events_raw, macro_raw = (
        rd("train"), rd("test"), rd("sku_master"), rd("events_calendar"), rd("macro_indicators"))
    step("load train.csv", len(train_raw), len(train_raw))

    print("\n== 1. Deduplicate Record_ID ==")
    train = dedupe_train(train_raw)
    step("dedupe Record_ID", len(train_raw), len(train))

    print("\n== 2. Customer_Name mapping ==")
    canon_cust = sorted(test["Customer_Name"].unique())
    cust_tab = map_customers(train["Customer_Name"], canon_cust)
    print_mapping_table(cust_tab)
    unmapped = int(cust_tab["canonical"].isna().sum())
    print(f"\n  distinct raw values: {len(cust_tab)} | mapped: {len(cust_tab) - unmapped} | "
          f"unmapped/ambiguous: {unmapped} | highlighted (sim<0.85 or tie): {int(cust_tab['highlight'].sum())}")
    assert unmapped == 0, "Customer_Name has unmapped or ambiguous raw values; see table above"
    cust_tab.to_csv(cln / "customer_name_mapping.csv", index=False)
    cust_map = dict(zip(cust_tab["raw"], cust_tab["canonical"]))
    HEALTH["mappings"]["customer_name"] = {
        "raw_distinct": int(len(cust_tab)), "canonical": canon_cust,
        "by_method": {k: int(v) for k, v in cust_tab.groupby("method")["rows"].sum().items()},
        "highlighted": int(cust_tab["highlight"].sum()),
    }

    print("\n== 3. Master tables ==")
    master = clean_master(master_raw)

    print("\n== 4. Labels (SKU_ID, Region, Sales_Channel, Customer_Name) ==")
    t = standardize_labels(train, cust_map)
    sku_ok = t["SKU_ID"].isin(set(master["SKU_ID"]))
    assert sku_ok.all(), f"{int((~sku_ok).sum())} train SKU_ID not in sku_master"
    print(f"  SKU_ID in sku_master: {int(sku_ok.sum()):,} / {len(t):,} (100%)")
    t = fill_from_master(t, master)
    step("labels + master fill", len(train), len(t))

    print("\n== 5. Dates ==")
    t = standardize_dates(t)
    bse = t.loc[eda.to_num(t["Units_Sold"].str.replace(",", "", regex=False)) > 0]
    first_sale = bse.groupby("SKU_ID")["Date"].min()
    bss = master.loc[master["SKU_ID"].eq("BSS-018"), ["Launch_Month"]].iloc[0, 0]
    print(f"  BSS-018 launch discrepancy: master Launch_Month={bss}, first Units>0 month={first_sale.get('BSS-018')}")
    HEALTH["mappings"]["BSS-018"] = {"master_launch_month": bss, "first_sale_month_in_train": first_sale.get("BSS-018")}

    print("\n== 6. Recover blank Region ==")
    t, rstats = recover_regions(t)
    HEALTH["region_recovery"] = rstats
    print("  ", rstats)
    step("region recovery (rows still blank)", int(rstats["blank_region_rows_before"]), rstats["still_blank"])

    print("\n== 7. Numeric parsing and flags ==")
    t = parse_numeric(t)
    t = add_flags(t, master)

    print("\n== 8. Uniqueness on (Date, SKU_ID, Region) ==")
    labelled = t[t["Region"].notna()]
    dup = labelled.duplicated(FILE_KEYS, keep=False)
    print(f"  duplicate (Date,SKU_ID,Region) rows with non-null Region: {int(dup.sum())}")
    if dup.any():
        show(labelled[dup].sort_values(FILE_KEYS), ["Record_ID", "Date", "SKU_ID", "Region", "Customer_Name",
                                                   "Units_Sold", "Load_Timestamp"], 10)
    assert int(dup.sum()) == 0, "remaining duplicate (Date,SKU_ID,Region) rows; see above"

    print("\n== 9. Events, macro ==")
    events = clean_events(events_raw)
    macro = clean_macro(macro_raw)

    print("\n== 10. Write outputs ==")
    t = t.sort_values(["Date", "SKU_ID", "Region", "Record_ID"], na_position="last").reset_index(drop=True)
    t["Load_Timestamp"] = pd.to_datetime(t["Load_Timestamp"])
    t.to_parquet(proc / "train_core_clean.parquet", index=False)
    master.to_parquet(proc / "sku_master_clean.parquet", index=False)
    events.to_parquet(proc / "events_calendar_clean.parquet", index=False)
    macro.to_parquet(proc / "macro_indicators_raw_checked.parquet", index=False)
    print(f"  train_core_clean.parquet: {len(t):,} rows x {t.shape[1]} cols")
    print(f"  sku_master_clean.parquet: {len(master):,} | events_calendar_clean.parquet: {len(events):,} | "
          f"macro_indicators_raw_checked.parquet: {len(macro):,}")

    health = {
        "generated_by": "src/02_clean_core.py",
        "rows": {"train_raw": len(train_raw), "train_after_dedupe": len(train),
                 "train_clean": len(t), "test": len(test), "sku_master": len(master_raw),
                 "events_calendar": len(events_raw), "macro_indicators": len(macro_raw)},
        "steps": HEALTH["steps"],
        "issues": HEALTH["issues"],
        "mappings": HEALTH["mappings"],
        "region_recovery": HEALTH["region_recovery"],
        "null_counts_after": {"train_core_clean": null_counts(t), "sku_master_clean": null_counts(master),
                              "events_calendar_clean": null_counts(events)},
    }
    (cln / "data_health_report.json").write_text(json.dumps(health, indent=2, default=str), encoding="utf-8")

    print("\n== Summary ==")
    for s_ in HEALTH["steps"]:
        print(f"  {s_['step']}: {s_['rows_before']:,} -> {s_['rows_after']:,}")
    print(f"  null counts (train_core_clean): {null_counts(t)}")
    print(f"  null counts (sku_master_clean): {null_counts(master)}")
    print(f"  null counts (events_calendar_clean): {null_counts(events)}")
    print(f"  Region recovery: {rstats}")
    print("\nDone. Wrote data/processed/*.parquet and outputs/cleaning/data_health_report.json")


if __name__ == "__main__":
    main()
