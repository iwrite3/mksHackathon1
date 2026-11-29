#!/usr/bin/env python
"""Advanced Step 1: deep cleaning, reconciliation, active-cell panel and macro cleaning.

Reads Core outputs in data/processed/ and raw/inventory_stockouts.csv. Writes:
  data/processed/train_advanced_clean.parquet   all 244,566 observed rows, reconciled, with clean_fix_reason
  data/processed/train_panel_advanced.parquet   active (Date, SKU_ID, Region) cells + observed rows, with row_status
  data/processed/sku_master_advanced.parquet    master with the BSS-018 launch fix
  data/processed/macro_indicators_clean.parquet macro: 113 unique months, PMI decimal fix, 0 nulls
  outputs/cleaning/advanced_cleaning_report.json
  outputs/cleaning/advanced_row_changes.csv     every changed train row with old -> new values and reason

Usage (project root):  python src/06_clean_advanced.py --raw-dir raw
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

PROC = PROJECT_ROOT / "data" / "processed"
CLEAN_DIR = PROJECT_ROOT / "outputs" / "cleaning"
HIST_END = "2026-10"
TOL_PRICE = 0.01          # 1% price tolerance
TOL_REV = 0.01            # 1% revenue reconciliation tolerance
INT_TOL = 0.02            # Revenue / True_Price within 0.02 of an integer
SCALE_TOL = 0.05          # ratio within 5% of 10 / 100 / 0.1
IND = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "Vehicle_Inventory_Days", "Raw_Material_Cost_Index",
       "New_Vehicle_Orders_Index", "Industrial_Util_Rate_Pct", "Fuel_Price_Index", "EV_Adoption_Index"]
KEYS = ["Date", "SKU_ID", "Region"]


class Ledger:
    """Appends a reason label to clean_fix_reason for every row a rule touches, and counts each rule."""

    def __init__(self, index: pd.Index):
        self.reason = pd.Series("", index=index, dtype=object)
        self.counts: dict[str, int] = {}

    def add(self, mask, label: str) -> pd.Series:
        mask = pd.Series(mask, index=self.reason.index).fillna(False).astype(bool)
        n = int(mask.sum())
        self.counts[label] = self.counts.get(label, 0) + n
        if n:
            cur = self.reason[mask]
            self.reason[mask] = np.where(cur.eq(""), label, cur + "|" + label)
        return mask


def neq(a: pd.Series, b: pd.Series) -> pd.Series:
    both_nan = a.isna() & b.isna()
    return ~((a == b) | both_nan)


def sample(df: pd.DataFrame, cols: list[str], n: int = 5) -> list[dict]:
    if df.empty:
        return []
    return df[cols].head(n).astype(object).where(df[cols].head(n).notna(), None).to_dict("records")


# ----------------------------------------------------------------------------
# Load
# ----------------------------------------------------------------------------
def load(raw_dir: Path) -> dict:
    t = pd.read_parquet(PROC / "train_core_clean.parquet")
    master = pd.read_parquet(PROC / "sku_master_clean.parquet")
    ev = pd.read_parquet(PROC / "events_calendar_clean.parquet")
    mac = pd.read_parquet(PROC / "macro_indicators_raw_checked.parquet")
    inv = pd.read_csv(raw_dir / "inventory_stockouts.csv", dtype=str, keep_default_na=False, na_values=[""])
    inv = inv.assign(Date=eda.canonical_month(inv["Date"]).dt.strftime("%Y-%m"), SKU_ID=eda.canon_sku(inv["SKU_ID"]),
                     Region=eda.canon_region(inv["Region"]))
    inv["Shipped_Units"] = pd.to_numeric(inv["Shipped_Units"], errors="coerce")
    assert not inv.duplicated(KEYS).any(), "inventory has duplicate keys"
    return {"t": t, "master": master, "ev": ev, "mac": mac, "inv": inv}


# ----------------------------------------------------------------------------
# Rule 1: authoritative SKU price per (SKU, Year, EV-027 regime)
# ----------------------------------------------------------------------------
def true_prices(t: pd.DataFrame, ev: pd.DataFrame) -> tuple[pd.Series, dict]:
    ev27 = ev.loc[ev["Event_ID"] == "EV-027"].iloc[0]
    year = t["Date"].str[:4]
    surcharge = (t["Date"] >= ev27["Start_Month"]) & (t["Date"] <= ev27["End_Month"])
    pos = pd.DataFrame({"SKU_ID": t["SKU_ID"], "Date": t["Date"], "Year": year, "ev27": surcharge,
                        "p2": t["Unit_Price_USD"].round(2)})
    pos = pos[t["Unit_Price_USD"] > 0]
    mode = lambda s: s.mode().iloc[0]  # noqa: E731
    regime = pos.groupby(["SKU_ID", "Year", "ev27"])["p2"].agg(mode).rename("TP")
    monthly = pos.groupby(["SKU_ID", "Date"])["p2"].agg(mode).rename("month_mode").reset_index()
    monthly["Year"] = monthly["Date"].str[:4]
    monthly["ev27"] = (monthly["Date"] >= ev27["Start_Month"]) & (monthly["Date"] <= ev27["End_Month"])
    monthly = monthly.merge(regime.reset_index(), on=["SKU_ID", "Year", "ev27"], how="left")
    pos_j = pos.join(regime, on=["SKU_ID", "Year", "ev27"])
    stats = {
        "regimes": int(len(regime)),
        "positive_prices": int(len(pos_j)),
        "positive_prices_within_1c_of_regime_TP_pct": round(float(((pos_j["p2"] - pos_j["TP"]).abs() <= 0.01).mean() * 100), 3),
        "sku_months": int(len(monthly)),
        "sku_months_where_month_mode_matches_regime_TP": int(((monthly["month_mode"] - monthly["TP"]).abs() <= 0.01).sum()),
        "sku_months_where_month_mode_differs_from_regime_TP": int(((monthly["month_mode"] - monthly["TP"]).abs() > 0.01).sum()),
    }
    key = pd.MultiIndex.from_arrays([t["SKU_ID"], year, surcharge])
    tp = regime.reindex(key).to_numpy()
    return pd.Series(tp, index=t.index, name="True_Unit_Price_USD"), stats


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Advanced Step 1: deep cleaning and reconciliation.")
    ap.add_argument("--raw-dir", default="raw")
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir) if Path(args.raw_dir).is_absolute() else PROJECT_ROOT / args.raw_dir
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    d = load(raw_dir)
    t = d["t"].copy()
    t0 = t.copy()                                   # keep Core values for the change log
    report: dict = {"generated_by": "src/06_clean_advanced.py", "input_rows": int(len(t))}

    print("== Rule 1: True SKU price per (SKU, Year, EV-027 regime) ==")
    tp, tp_stats = true_prices(t, d["ev"])
    t["True_Unit_Price_USD"] = tp
    report["true_price"] = tp_stats
    for k, v in tp_stats.items():
        print(f"  {k}: {v:,}" if isinstance(v, int) else f"  {k}: {v}")

    U = t["Units_Sold"].astype("float64")
    P = t["Unit_Price_USD"].astype("float64")
    R = t["Revenue_USD"].astype("float64")
    TP = t["True_Unit_Price_USD"]
    led = Ledger(t.index)

    print("\n== Rule 2: sign flips (Units < 0) ==")
    m_sign = led.add(U < 0, "sign_flip_units_and_revenue")
    U = U.where(~m_sign, U.abs())
    R = R.where(~m_sign, R.abs())
    print(f"  fixed rows: {int(m_sign.sum()):,}")
    report["sign_flip_rows"] = int(m_sign.sum())

    print("\n== Rule 3: reconcile Units x Unit_Price = Revenue (rows with units > 0) ==")
    has_u = U.notna() & (U > 0)
    price_ok_now = (P > 0) & TP.notna() & ((P - TP).abs() / TP <= TOL_PRICE)
    price_dev = has_u & TP.notna() & ((P - TP).abs() / TP > TOL_PRICE)
    A = (U * TP - R).abs() / R.abs().clip(lower=1) < TOL_REV
    B = (U * P - R).abs() / R.abs().clip(lower=1) < TOL_REV
    # 3a: price wrong, revenue consistent with true price -> fix price only
    m3a = led.add(price_dev & A, "price_fixed_to_true_price (revenue already right)")
    P = P.where(~m3a, TP)
    # 3b: price and revenue both wrong (consistent with the bad price) -> fix price and recompute revenue
    m3b = led.add(price_dev & ~A & B, "price_and_revenue_fixed_to_true_price (both were wrong)")
    P = P.where(~m3b, TP)
    R = R.where(~m3b, (U * TP).round(2))
    pz = (t["Unit_Price_USD"] == 0) & (m3a | m3b)
    led.counts["  of which price was 0 with units > 0"] = int(pz.sum())
    unresolved_price = price_dev & ~A & ~B
    led.counts["price deviation, not reconcilable (left unchanged)"] = int(unresolved_price.sum())
    print(f"  3a price-only fixes: {int(m3a.sum()):,}   3b price+revenue fixes: {int(m3b.sum()):,}   "
          f"price was 0 among fixes: {int(pz.sum()):,}   unresolved: {int(unresolved_price.sum()):,}")

    # 3c: unit / scale errors. Units too high by 10x or 100x, with revenue and price consistent.
    price_fine = (P > 0) & TP.notna() & ((P - TP).abs() / TP <= TOL_PRICE)
    q = R / TP
    near_int = (q - q.round()).abs() <= INT_TOL
    ratio = U / q
    close_hi = ((ratio / 10 - 1).abs() <= SCALE_TOL) | ((ratio / 100 - 1).abs() <= SCALE_TOL)
    close_lo = (ratio * 10 - 1).abs() <= SCALE_TOL            # Units ~10x too low relative to revenue
    cand = has_u & price_fine & R.notna() & (q.round() > 0) & near_int
    m3c = led.add(cand & close_hi, "units_scale_error_fixed_to_revenue_over_true_price (10x/100x)")
    U = U.where(~m3c, q.round())
    ambiguous_lo = cand & close_lo & ~close_hi
    led.counts["units ~0.1x of revenue-implied (may be a revenue error): left unchanged"] = int(ambiguous_lo.sum())
    print(f"  3c units 10x/100x fixes: {int(m3c.sum()):,}   ambiguous ~0.1x (left unchanged): {int(ambiguous_lo.sum()):,}")

    # 3d: minor price deviation (within 1%, more than half a cent) -> true price (one authoritative price)
    has_u = U.notna() & (U >= 0)
    price_fine = (P > 0) & TP.notna() & ((P - TP).abs() / TP <= TOL_PRICE)
    m3d0 = led.add(has_u & price_fine & ((P - TP).abs() > 0.005), "price_minor_deviation_set_to_true_price")
    P = P.where(~m3d0, TP)
    # 3e: revenue errors (incl. blanks and cent-level residuals above 5 cents): recompute units x true price
    rev_bad = has_u & TP.notna() & (P == TP) & (R.isna() | ((U * P - R).abs() > 0.05))
    m3d = led.add(rev_bad, "revenue_recomputed_as_units_x_true_price")
    R = R.where(~m3d, (U * TP).round(2))
    print(f"  3d revenue recomputed (incl. revenue blanks with units present): {int(m3d.sum()):,}")
    report["rule3"] = {"price_only": int(m3a.sum()), "price_and_revenue": int(m3b.sum()),
                       "price_was_zero": int(pz.sum()), "price_unresolved": int(unresolved_price.sum()),
                       "units_scale_10x_100x": int(m3c.sum()), "units_0p1x_ambiguous_unchanged": int(ambiguous_lo.sum()),
                       "revenue_recomputed": int(m3d.sum())}

    print("\n== Rule 4: recover blank Units_Sold only where provable ==")
    blank = U.isna()
    blank_before = int(blank.sum())
    ship_map = d["inv"].dropna(subset=["Shipped_Units"]).set_index(KEYS)["Shipped_Units"]
    ship = pd.Series(ship_map.reindex(pd.MultiIndex.from_frame(t[KEYS])).to_numpy(), index=t.index)
    p1 = blank & ship.notna()
    p1_agree = int((p1 & R.notna() & TP.notna() & (ship == (R / TP).round())).sum())
    p1_rev_price = int((p1 & R.notna() & TP.notna()).sum())
    U = U.where(~p1, ship)
    led.add(p1, "units_recovered_from_inventory_Shipped_Units")
    qb = R / TP
    p2 = blank & ~p1 & R.notna() & (R > 0) & TP.notna() & (TP > 0) & ((qb - qb.round()).abs() <= INT_TOL) & (qb.round() > 0)
    U = U.where(~p2, qb.round())
    led.add(p2, "units_recovered_as_revenue_over_true_price")
    recovered = p1 | p2
    # reconcile price and revenue on recovered rows
    price_fix_rec = recovered & TP.notna() & ~((P - TP).abs() <= 0.005)
    led.add(price_fix_rec, "recovered_row_price_set_to_true_price")
    P = P.where(~price_fix_rec, TP)
    rev_rec = recovered & TP.notna() & (R.isna() | ((U * P - R).abs() > 0.05))
    led.add(rev_rec, "recovered_row_revenue_reconciled_to_units_x_true_price")
    R = R.where(~rev_rec, (U * TP).round(2))
    blank_after = int(U.isna().sum())
    print(f"  blank Units_Sold before: {blank_before:,}")
    print(f"  Priority 1 (inventory Shipped_Units): {int(p1.sum()):,}  (of these, revenue-implied units agree: "
          f"{p1_agree:,} of {p1_rev_price:,} rows with revenue and true price)")
    print(f"  Priority 2 (Revenue / True_Price integer): {int(p2.sum()):,}")
    print(f"  blank Units_Sold after: {blank_after:,} (kept NaN, Rule 3)")
    report["blank_units"] = {"before": blank_before, "recovered_priority1_inventory": int(p1.sum()),
                             "priority1_revenue_agreement": f"{p1_agree} of {p1_rev_price}",
                             "recovered_priority2_revenue": int(p2.sum()), "after": blank_after,
                             "unrecoverable_revenue_zero": int((U.isna() & (R == 0)).sum()),
                             "unrecoverable_revenue_missing": int((U.isna() & R.isna()).sum())}

    t["Units_Sold"] = U.round().astype("Int64")
    t["Unit_Price_USD"] = P
    t["Revenue_USD"] = R.round(2)
    t["recovered_units"] = recovered.isin([True]).to_numpy(bool)
    t["clean_fix_reason"] = led.reason.to_numpy()

    # Post-check: remaining revenue mismatches
    Uf = t["Units_Sold"].astype("float64")
    mism = Uf.notna() & t["Revenue_USD"].notna() & t["Unit_Price_USD"].notna() & \
        ((Uf * t["Unit_Price_USD"] - t["Revenue_USD"]).abs() > 0.05)
    samples = sample(t.loc[mism], ["Record_ID", "Date", "SKU_ID", "Region", "Units_Sold", "Unit_Price_USD",
                                   "Revenue_USD", "True_Unit_Price_USD", "clean_fix_reason"], 5)
    print(f"\n== Post-check: remaining |Units x Price - Revenue| > 0.05: {int(mism.sum()):,} ==")
    for s in samples:
        print("   ", s)
    report["remaining_revenue_mismatch_gt_0p05"] = {"count": int(mism.sum()), "samples": samples}
    report["rule_counts"] = led.counts

    print("\n== Rule 5: master fix BSS-018 launch 2025-06 -> 2025-02 ==")
    master = d["master"].copy()
    sel = (master["SKU_ID"] == "BSS-018") & (master["Launch_Date"] == "2025-06")
    assert int(sel.sum()) == 1, "BSS-018 launch row not found as expected"
    master.loc[sel, "Launch_Date"] = "2025-02"
    master.loc[sel, "Launch_Month"] = "2025-02"
    master.to_parquet(PROC / "sku_master_advanced.parquet", index=False)
    report["master_fix"] = {"SKU_ID": "BSS-018", "Launch_Date": "2025-06 -> 2025-02", "Launch_Month": "2025-06 -> 2025-02"}
    print("  BSS-018 launch updated in sku_master_advanced.parquet")

    print("\n== Rule 6: active-cell panel with row_status ==")
    ev = d["ev"]
    region_first = t.groupby("Region")["Date"].min()
    mea_open = ev.loc[ev["Event_ID"] == "EV-024", "Start_Month"].iloc[0]
    assert region_first["Middle East & Africa"] == mea_open, "MEA first month differs from EV-024"
    regions = sorted(t["Region"].dropna().unique())
    master = master.set_index("SKU_ID")
    active_missing = master[master["Launch_Month"].isna()]
    assert active_missing.empty, "active-window SKUs need Launch_Month"

    def mi(s: str) -> int:
        return int(s[:4]) * 12 + int(s[5:7]) - 1

    def ms(i: int) -> str:
        y, m = divmod(i, 12)
        return f"{y}-{m + 1:02d}"

    end_idx = mi(HIST_END)
    grid_rows = []
    for sku, row in master.iterrows():
        lo = mi(row["Launch_Month"])
        hi = min(mi(row["EOL_Month"]) if isinstance(row["EOL_Month"], str) else end_idx, end_idx)
        for reg in regions:
            start = max(lo, mi(region_first[reg]))
            for i in range(start, hi + 1):
                grid_rows.append((ms(i), sku, reg))
    grid = pd.DataFrame(grid_rows, columns=KEYS).assign(in_active_window=True)
    obs = t[KEYS + ["Record_ID", "Product_Family", "Units_Sold", "Unit_Price_USD", "Revenue_USD",
                    "True_Unit_Price_USD", "recovered_units", "clean_fix_reason"]]
    panel = grid.merge(obs, on=KEYS, how="outer", indicator=True, validate="one_to_one")
    panel["in_active_window"] = panel["in_active_window"].isin([True])
    obs_np = panel["_merge"].ne("left_only").to_numpy(bool)
    rec_np = panel["recovered_units"].isin([True]).to_numpy(bool)
    u_na = panel["Units_Sold"].isna().to_numpy(bool)
    u_val = panel["Units_Sold"].astype("float64").to_numpy()
    status = np.select([~obs_np, obs_np & rec_np, obs_np & u_na, obs_np & (u_val > 0), obs_np & (u_val == 0)],
                       ["missing_row", "recovered_units", "blank_units_unrecoverable", "observed_positive",
                        "observed_zero"], default="unknown")
    panel["row_status"] = status
    panel["Units_Sold"] = panel["Units_Sold"].astype("Int64")
    observed = pd.Series(obs_np, index=panel.index)
    outside = int((observed & ~panel["in_active_window"]).sum())
    counts = pd.Series(status).value_counts().to_dict()
    print(f"  grid cells (active window x region start): {len(grid):,}")
    print(f"  observed rows outside active window (kept, flagged): {outside:,}")
    print(f"  row_status: {counts}")
    assert "unknown" not in counts, "unclassified panel rows"
    panel = panel.drop(columns=["_merge"]).sort_values(KEYS).reset_index(drop=True)
    panel.to_parquet(PROC / "train_panel_advanced.parquet", index=False)
    report["panel"] = {"grid_cells": int(len(grid)), "observed_outside_active_window": outside,
                       "row_status_counts": {k: int(v) for k, v in counts.items()},
                       "panel_rows": int(len(panel))}

    print("\n== Save train_advanced_clean (observed rows only) ==")
    out = t.copy()
    rec_np = out["recovered_units"].isin([True]).to_numpy(bool)
    u_na = out["Units_Sold"].isna().to_numpy(bool)
    u_val = out["Units_Sold"].astype("float64").to_numpy()
    out["row_status"] = np.select([rec_np, u_na, u_val > 0, u_val == 0],
                                  ["recovered_units", "blank_units_unrecoverable", "observed_positive", "observed_zero"],
                                  default="unknown")
    out = out.drop(columns=["recovered_units"])
    assert len(out) == 244566, f"expected 244,566 observed rows, got {len(out)}"
    out.to_parquet(PROC / "train_advanced_clean.parquet", index=False)
    print(f"  rows: {len(out):,}  row_status: {out['row_status'].value_counts().to_dict()}")

    changed_u = neq(t["Units_Sold"].astype("Int64").astype("float64"), t0["Units_Sold"].astype("float64"))
    changed_p = neq(t["Unit_Price_USD"], t0["Unit_Price_USD"])
    changed_r = neq(t["Revenue_USD"], t0["Revenue_USD"])
    changed = changed_u | changed_p | changed_r
    log = pd.DataFrame({"Record_ID": t["Record_ID"], "Date": t["Date"], "SKU_ID": t["SKU_ID"], "Region": t["Region"],
                        "units_old": t0["Units_Sold"], "units_new": t["Units_Sold"],
                        "price_old": t0["Unit_Price_USD"], "price_new": t["Unit_Price_USD"],
                        "revenue_old": t0["Revenue_USD"], "revenue_new": t["Revenue_USD"],
                        "clean_fix_reason": t["clean_fix_reason"]})[changed]
    log.to_csv(CLEAN_DIR / "advanced_row_changes.csv", index=False)
    report["rows_changed"] = {"total": int(changed.sum()), "units": int(changed_u.sum()),
                              "price": int(changed_p.sum()), "revenue": int(changed_r.sum())}
    print(f"  rows changed vs Core: {int(changed.sum()):,} (units {int(changed_u.sum()):,}, price "
          f"{int(changed_p.sum()):,}, revenue {int(changed_r.sum()):,}) -> outputs/cleaning/advanced_row_changes.csv")

    print("\n== Rule 7: macro indicators ==")
    m = d["mac"].copy()
    m["Date"] = m["Date_canon"].astype(str)
    ym_bad = int(((m["Year"].astype(int) != m["Date"].str[:4].astype(int)) |
                  (m["Month"].astype(int) != m["Date"].str[5:7].astype(int))).sum())
    m_log = []
    fix_mask = (m["Date"] == "2023-05") & (m["ISM_Manufacturing_PMI"] == 4.79)
    assert int(fix_mask.sum()) == 1, "PMI 2023-05 = 4.79 row not found exactly once"
    m.loc[fix_mask, "ISM_Manufacturing_PMI"] = 47.9
    m_log.append({"Date": "2023-05", "fix": "ISM_Manufacturing_PMI 4.79 -> 47.9 (decimal shift)"})
    dup_months = sorted(m.loc[m["Date"].duplicated(keep=False), "Date"].unique())
    dup_detail = []
    keep_rows = []
    for mon in dup_months:
        cands = m[m["Date"] == mon].copy()
        y, mo = map(int, mon.split("-"))
        prev_m = f"{y - 1}-12" if mo == 1 else f"{y}-{mo - 1:02d}"
        next_m = f"{y + 1}-01" if mo == 12 else f"{y}-{mo + 1:02d}"
        nb = m[m["Date"].isin([prev_m, next_m])][IND].mean()
        score = (cands[IND] - nb).abs().sum(axis=1)
        best = score.idxmin()
        dup_detail.append({"Date": mon, "candidates": cands[IND].round(3).to_dict("records"),
                           "neighbour_mean": nb.round(3).to_dict(), "scores": score.round(3).tolist(),
                           "kept_candidate_index": int(cands.index.get_loc(best))})
        keep_rows.append(best)
    dropped = m.loc[m["Date"].isin(dup_months) & ~m.index.isin(keep_rows)].index
    m = m.drop(index=dropped)
    m = m.sort_values("Date").reset_index(drop=True)
    all_months = [ms(i) for i in range(mi("2019-01"), mi("2028-05") + 1)]
    assert m["Date"].is_unique, "macro dates still duplicated"
    assert set(m["Date"]) == set(all_months), "macro months are not 2019-01..2028-05"
    assert len(m) == 113, f"expected 113 unique months, got {len(m)}"
    m = m.set_index("Date").reindex(all_months).rename_axis("Date").reset_index()
    null_before = m[IND].isna().sum().to_dict()
    interp_cells = []
    for col in IND:
        s = m[col]
        filled = s.interpolate(method="linear", limit_area="inside")
        for idx in np.where(s.isna() & filled.notna())[0]:
            interp_cells.append({"Date": m.loc[idx, "Date"], "column": col, "value": round(float(filled[idx]), 4)})
        m[col] = filled
    assert m[IND].isna().sum().sum() == 0, "macro still has nulls after interpolation"
    assert all(c["Date"] < "2025-01" for c in interp_cells), "interpolated outside 2019-2024"
    m["Year"] = m["Date"].str[:4].astype(int)
    m["Month"] = m["Date"].str[5:7].astype(int)
    m.to_parquet(PROC / "macro_indicators_clean.parquet", index=False)
    print(f"  duplicates resolved: {[x['Date'] for x in dup_detail]} "
          f"(kept candidate index {[x['kept_candidate_index'] for x in dup_detail]})")
    print(f"  nulls before interpolation: {({k: v for k, v in null_before.items() if v})}")
    print(f"  interpolated cells: {interp_cells}")
    print(f"  months: {len(m)} (2019-01..2028-05), nulls after: {int(m[IND].isna().sum().sum())}, "
          f"Year/Month vs Date mismatches: {ym_bad}")
    report["macro"] = {"fixes": m_log, "duplicate_months": dup_detail, "months": int(len(m)),
                       "nulls_before_interpolation": {k: int(v) for k, v in null_before.items()},
                       "interpolated_cells": interp_cells, "nulls_after": int(m[IND].isna().sum().sum())}

    (CLEAN_DIR / "advanced_cleaning_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nWrote data/processed/train_advanced_clean.parquet, train_panel_advanced.parquet, sku_master_advanced.parquet, "
          f"macro_indicators_clean.parquet, outputs/cleaning/advanced_cleaning_report.json")


def mi(s: str) -> int:
    return int(s[:4]) * 12 + int(s[5:7]) - 1


def ms(i: int) -> str:
    y, m = divmod(i, 12)
    return f"{y}-{m + 1:02d}"


if __name__ == "__main__":
    main()
