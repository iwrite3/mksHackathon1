#!/usr/bin/env python
"""Advanced Step 2: stockouts & unconstrained demand, hidden stockouts, early buying, holidays, structural breaks.

Inputs : data/processed/train_advanced_clean.parquet, train_panel_advanced.parquet, sku_master_advanced.parquet,
         events_calendar_clean.parquet, macro_indicators_clean.parquet, outputs/features/intermittency_classes.parquet,
         raw/inventory_stockouts.csv, outputs/anomalies/anomaly_register.parquet (Core register)
Outputs: data/processed/train_unconstrained_advanced.parquet, data/processed/train_panel_unconstrained.parquet,
         outputs/anomalies/anomaly_register_advanced.parquet/.csv, outputs/anomalies/advanced_anomalies_report.json
Usage (project root): python src/07_anomalies_advanced.py --raw-dir raw
"""
from __future__ import annotations

import argparse
import importlib
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
eda = importlib.import_module("01_eda_profile")

PROC = PROJECT_ROOT / "data" / "processed"
ANOM = PROJECT_ROOT / "outputs" / "anomalies"
KEYS = ["Date", "SKU_ID", "Region"]
PAD = 6
BASE_MI = 2019 * 12                  # month index 0 = 2019-01 (2019*12 is a multiple of 12)
HALF = 3                             # +/- 3 months for local baselines
MIN_BASE = 5                         # minimum baseline units (guards against tiny-count noise)
DROP = 0.45                          # Units < 0.45 x baseline
REBOUND = 0.75                       # mean(t+1, t+2) >= 0.75 x baseline
EARLY_LIFT = 1.25                    # pull-forward month >= 1.25 x baseline
HOLIDAY_DIP = 0.80                   # holiday month <= 0.80 x baseline = impacted
STRUCT_THR = 0.40                    # |post / pre - 1| >= 40%
STRUCT_WIN = 6
STRUCT_OBS = 4
RAMP = 12
EX_TYPES = {"Holiday", "Disruption", "Supply Constraint", "Logistics", "Price Change"}
CORRO_TYPES = {"Disruption", "Supply Constraint", "Logistics"}
LOW_HIKE_PCT = 4.0                # normal year: next price rise <= 4% (or none within 3 months)
WAVE_MIN_N = 10                      # strong family wave: >= 10 documented rows in family-month ...
WAVE_MIN_SHARE = 0.05               # ... or >= 5% of active series in family-month
BW = 12                             # structural break window (months)
BTHR = 0.50                         # |post/pre - 1| >= 50% on family-normalised series
BMIN_OBS = 8                        # min valid months per window
BVOL = 10                           # min raw pre-window median units/month
BMAX = 2                            # max non-overlapping breaks per series


def mi(s: str) -> int:
    return int(s[:4]) * 12 + int(s[5:7]) - 1


def ms(i: int) -> str:
    y, m = divmod(i + BASE_MI, 12)
    return f"{y}-{m + 1:02d}"


def t_index(dates: pd.Series) -> np.ndarray:
    return (dates.str[:4].astype(int) * 12 + dates.str[5:7].astype(int) - 1 - BASE_MI).to_numpy()


def local_baseline(y: np.ndarray, valid: np.ndarray, half: int = HALF, min_obs: int = 3) -> np.ndarray:
    """Median of the +/-half surrounding valid months (centre excluded). NaN if fewer than min_obs valid."""
    yv = np.where(valid, y, np.nan)
    pad = np.pad(yv, (half, half), constant_values=np.nan)
    w = sliding_window_view(pad, 2 * half + 1).copy()
    w[:, half] = np.nan
    cnt = np.sum(~np.isnan(w), axis=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(w, axis=1)
    med[cnt < min_obs] = np.nan
    return med


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser(description="Advanced Step 2: stockouts, hidden stockouts, early buying, holidays, breaks.")
    ap.add_argument("--raw-dir", default="raw")
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir) if Path(args.raw_dir).is_absolute() else PROJECT_ROOT / args.raw_dir
    ANOM.mkdir(parents=True, exist_ok=True)
    report: dict = {"generated_by": "src/07_anomalies_advanced.py", "parameters": {
        "local_baseline": f"median of +/-{HALF} valid months, centre excluded, min {MIN_BASE} units",
        "hidden": {"drop_below_x_baseline": DROP, "rebound_mean_t1_t2_x_baseline": REBOUND,
                   "classes": ["Smooth", "Erratic"], "min_nonzero_share_of_active": 0.75},
        "early_buying_lift": EARLY_LIFT, "holiday_dip_threshold": HOLIDAY_DIP,
        "structural": {"threshold": STRUCT_THR, "window_months": STRUCT_WIN, "ramp_up_months": RAMP}}}

    # ------------------------------------------------------------------ load
    A = pd.read_parquet(PROC / "train_advanced_clean.parquet")
    P = pd.read_parquet(PROC / "train_panel_advanced.parquet")
    M = pd.read_parquet(PROC / "sku_master_advanced.parquet")
    E = pd.read_parquet(PROC / "events_calendar_clean.parquet")
    INT = pd.read_parquet(PROJECT_ROOT / "outputs" / "features" / "intermittency_classes.parquet")
    inv = pd.read_csv(raw_dir / "inventory_stockouts.csv", dtype=str, keep_default_na=False, na_values=[""])
    inv = inv.assign(Date=eda.canonical_month(inv["Date"]).dt.strftime("%Y-%m"),
                     SKU_ID=eda.canon_sku(inv["SKU_ID"]), Region=eda.canon_region(inv["Region"]))
    for c in ["Requested_Units", "Carried_In_Units", "Shipped_Units", "Backordered_Units", "Lost_Units"]:
        inv[c] = pd.to_numeric(inv[c], errors="coerce")
    print(f"Loaded: train {len(A):,} rows | panel {len(P):,} | inventory {len(inv):,} | events {len(E):,}")

    # ------------------------------------------------------------------ series universe and matrices
    series = A[["SKU_ID", "Region"]].drop_duplicates().sort_values(["SKU_ID", "Region"]).reset_index(drop=True)
    series["sid"] = np.arange(len(series))
    S = len(series)
    T = ms(0) and (mi("2026-10") - BASE_MI + 1)
    Tp = T + PAD
    fam_map = M.set_index("SKU_ID")["Product_Family"]
    series["fam"] = series["SKU_ID"].map(fam_map)
    series["launch"] = series["SKU_ID"].map(M.set_index("SKU_ID")["Launch_Month"]).map(
        lambda x: mi(x) - BASE_MI if isinstance(x, str) else -10**6)
    A = A.merge(series[["SKU_ID", "Region", "sid"]], on=["SKU_ID", "Region"], how="left", validate="many_to_one")
    A["t"] = t_index(A["Date"])
    assert A["sid"].notna().all() and A["t"].between(0, T - 1).all(), "train rows outside series/window"
    A["sid"] = A["sid"].astype(int)
    sid, tt = A["sid"].to_numpy(), A["t"].to_numpy()

    Yc = np.full((S, Tp), np.nan)
    Yc[sid, tt] = A["Units_Sold"].astype("float64").to_numpy()

    # documented stockouts (inventory rows with Lost > 0 or Backordered > 0)
    inv = inv.merge(series[["SKU_ID", "Region", "sid"]], on=["SKU_ID", "Region"], how="left")
    inv["t"] = t_index(inv["Date"])
    inv["doc"] = (inv["Lost_Units"] > 0) | (inv["Backordered_Units"] > 0)
    print(f"Inventory rows with no series (SKU,Region) match: {int(inv['sid'].isna().sum())}")
    inv_m = inv.merge(A[KEYS + ["sid", "t"]], on=KEYS, how="left", suffixes=("", "_a"), indicator=True)
    matched = inv_m["_merge"].eq("both")
    unmatched = inv_m[~matched].copy()
    inv_docs = inv[inv["doc"]]
    Ydoc = np.zeros((S, Tp), bool)
    Yreq = np.full((S, Tp), np.nan)
    d = inv_m[matched & inv_m["doc"]]
    Ydoc[d["sid_a"].astype(int).to_numpy() if "sid_a" in d else d["sid"].astype(int).to_numpy(),
         d["t_a"].astype(int).to_numpy() if "t_a" in d else d["t"].astype(int).to_numpy()] = True
    Yreq[d["sid_a"].astype(int).to_numpy() if "sid_a" in d else d["sid"].astype(int).to_numpy(),
         d["t_a"].astype(int).to_numpy() if "t_a" in d else d["t"].astype(int).to_numpy()] = d["Requested_Units"].to_numpy()
    print(f"Documented stockout rows matched to train: {len(d):,} | unmatched inventory rows: {len(unmatched):,} "
          f"(of which documented: {int(unmatched['doc'].sum()):,})")

    # event-driven exclusions and corroboration (series level)
    fam_arr = series["fam"].to_numpy()
    reg_arr = series["Region"].to_numpy()
    Yex = np.zeros((S, Tp), bool)
    Yhol = np.zeros((S, Tp), bool)
    Yhol_code = np.full((S, Tp), -1, int)
    Ydisr = np.zeros((S, Tp), bool)
    hol_desc: list[str] = []
    price_events = []
    for ev in E.itertuples(index=False):
        if ev.Scope_Type == "Global":
            mask = np.ones(S, bool)
        elif ev.Scope_Type == "Region":
            mask = reg_arr == ev.Scope_Value
        elif ev.Scope_Type == "Product_Family":
            mask = fam_arr == ev.Scope_Value
        else:
            mask = np.zeros(S, bool)            # Channel / Customer events are row-level only
        s0 = mi(ev.Start_Month) - BASE_MI
        e0 = mi(ev.End_Month) - BASE_MI if isinstance(ev.End_Month, str) else s0
        if ev.Event_Type == "Price Change":
            if ev.Scope_Type == "Global":
                pct = re.search(r"(\d+(?:\.\d+)?)%", ev.Description)
                price_events.append({"event": ev.Event_ID, "start": s0, "end": e0, "pct": float(pct.group(1)),
                                     "desc": ev.Description})
            Yex[mask, max(s0 - 2, 0):min(e0 + 2, Tp)] = True   # pull-forward (t-2..t-1) and trough (t..t+1) months
        if ev.Event_Type in EX_TYPES and ev.Event_Type != "Price Change":
            Yex[mask, s0:e0 + 1] = True
        if ev.Event_Type == "Holiday":
            code = len(hol_desc)
            hol_desc.append(ev.Description)
            Yhol[mask, s0:e0 + 1] = True
            Yhol_code[mask, s0:e0 + 1] = code
        if ev.Event_Type in CORRO_TYPES:
            Ydisr[mask, s0:e0 + 1] = True
    print(f"Events: holidays {len(hol_desc)} | price changes {len(price_events)} | "
          f"series-months excluded from baselines: {int(Yex.sum()):,}")

    fam_doc = {f: np.zeros(T, bool) for f in fam_map.dropna().unique()}
    reg_doc = {r: np.zeros(T, bool) for r in series["Region"].unique()}
    for r in inv_docs.itertuples(index=False):
        t_r = t_index(pd.Series([r.Date]))[0]
        if 0 <= t_r < T:
            if r.SKU_ID in fam_map.index:
                fam_doc[fam_map[r.SKU_ID]][t_r] = True
            reg_doc[r.Region][t_r] = True

    # baselines for every series-month
    base_all = np.full((S, Tp), np.nan)
    for s in range(S):
        valid = ~np.isnan(Yc[s]) & ~Ydoc[s] & ~Yex[s]
        base_all[s] = local_baseline(Yc[s], valid)

    # seasonality index per family from valid observed months
    SI = {}
    cal = np.arange(Tp) % 12
    for f in fam_map.dropna().unique():
        rows = (fam_arr == f)[:, None] & ~np.isnan(Yc) & ~Ydoc & ~Yex
        vals = Yc[rows.nonzero()[0], rows.nonzero()[1]] if rows.any() else np.array([])
        cals = cal[rows.nonzero()[1]] if rows.any() else np.array([], int)
        if len(vals) == 0:
            SI[f] = np.ones(12)
            continue
        overall = vals.mean()
        SI[f] = np.array([vals[cals == c].mean() / overall if (cals == c).sum() >= 5 else 1.0 for c in range(12)])

    # ------------------------------------------------------------------ 1. Documented stockouts
    doc_rows = int(Ydoc[:, :T].sum())
    doc_lost_total = float(np.nansum(np.where(Ydoc, Yreq, 0)[:, :T]) - np.nansum(np.where(Ydoc, Yc, 0)[:, :T]))
    print("\n== 1. Documented stockouts & unconstrained demand ==")
    print(f"  documented stockout cells in train: {doc_rows:,} | Requested - Units_Sold on those cells: "
          f"{doc_lost_total:,.0f} units")
    miss_doc = unmatched[unmatched["doc"]].merge(P[KEYS + ["row_status"]], on=KEYS, how="left")
    print(f"  inventory stockouts with no train row: {len(miss_doc)} (panel status: "
          f"{miss_doc['row_status'].value_counts(dropna=False).to_dict()})")
    print(miss_doc[KEYS + ["Requested_Units", "Shipped_Units", "Lost_Units", "Backordered_Units"]].head(5).to_string(index=False))
    report["documented"] = {
        "matched_train_cells": int(len(d)), "unmatched_inventory_rows": int(len(unmatched)),
        "unmatched_documented_rows": int(len(miss_doc)),
        "unmatched_panel_status": {k: int(v) for k, v in miss_doc["row_status"].value_counts(dropna=False).items()},
        "requested_minus_units_sold_on_documented": doc_lost_total,
        "requested_minus_shipped_on_unmatched": float((miss_doc["Requested_Units"] - miss_doc["Shipped_Units"]).sum()),
        "unmatched_samples": miss_doc[KEYS + ["Requested_Units", "Shipped_Units", "Lost_Units", "Backordered_Units"]]
        .head(5).astype(object).to_dict("records")}

    # ------------------------------------------------------------------ 2. Hidden stockouts (strong family-wave gate)
    cls = INT[INT["as_of"] == "2026-10"].set_index(["SKU_ID", "Region"])
    keys = list(zip(series["SKU_ID"], series["Region"]))
    series["cls"] = [cls.loc[k, "intermittency_class"] if k in cls.index else "No_History" for k in keys]
    series["nz_share"] = [(cls.loc[k, "nonzero_months"] / cls.loc[k, "active_months"])
                          if (k in cls.index and cls.loc[k, "active_months"] > 0) else 0.0 for k in keys]
    gate = series["cls"].isin(["Smooth", "Erratic"]) & (series["nz_share"] >= 0.75)
    fam_names = list(pd.unique(fam_arr))
    fam_idx_map = {f: i for i, f in enumerate(fam_names)}
    fam_cnt = np.zeros((len(fam_names), T), int)
    for r in inv_docs.itertuples(index=False):
        if r.SKU_ID in fam_map.index:
            t_r = t_index(pd.Series([r.Date]))[0]
            if 0 <= t_r < T:
                fam_cnt[fam_idx_map[fam_map[r.SKU_ID]], t_r] += 1
    fam_active = np.array([(~np.isnan(Yc[fam_arr == f, :T])).sum(axis=0) for f in fam_names])
    fam_share = fam_cnt / np.maximum(fam_active, 1)
    strong_fam = (fam_cnt >= WAVE_MIN_N) | (fam_share >= WAVE_MIN_SHARE)
    print("\n== 2. Hidden stockouts (strong family-wave gate) ==")
    print(f"  series passing class gate: {int(gate.sum()):,} of {S:,}")
    print(f"  family-months passing strong wave gate (>= {WAVE_MIN_N} documented rows OR >= {WAVE_MIN_SHARE:.0%} "
          f"of active series): {int(strong_fam.sum()):,} of {strong_fam.size:,}")
    Yhid = np.zeros((S, Tp), bool)
    Yest = np.full((S, Tp), np.nan)
    Ytier = np.zeros((S, Tp), int)
    cand_rows = []
    for s in np.where(gate.to_numpy())[0]:
        y = Yc[s]
        b = base_all[s, :T]
        obs = ~np.isnan(y[:T])
        c = obs & ~Ydoc[s, :T] & ~Yex[s, :T] & (b >= MIN_BASE) & (y[:T] < DROP * b)
        r1, r2 = y[1:T + 1], y[2:T + 2]
        reb = (~np.isnan(r1)) & (~np.isnan(r2)) & ((r1 + r2) / 2 >= REBOUND * b)
        f_name, r_name = fam_arr[s], reg_arr[s]
        fi = fam_idx_map[f_name]
        hit = np.where(c & reb & strong_fam[fi, :T])[0]
        for t_h in hit:
            cals = [(t_h + k) % 12 for k in range(-HALF, HALF + 1) if 0 <= t_h + k < T]
            si_win = np.mean(SI[f_name][cals])
            est = b[t_h] * SI[f_name][t_h % 12] / si_win if si_win > 0 else b[t_h]
            Yhid[s, t_h] = True
            Yest[s, t_h] = est
            Ytier[s, t_h] = 1
            cand_rows.append({"sid": s, "SKU_ID": series.loc[s, "SKU_ID"], "Region": r_name,
                              "Product_Family": f_name, "Date": ms(t_h), "t": t_h, "units": float(y[t_h]),
                              "baseline": float(b[t_h]), "rebound_mean": float((r1[t_h] + r2[t_h]) / 2),
                              "estimated_unconstrained": float(est),
                              "family_documented_rows": int(fam_cnt[fi, t_h]),
                              "family_share_active": float(fam_share[fi, t_h]),
                              "hidden_tier": "strong_family_wave"})
    hid = pd.DataFrame(cand_rows)
    hid_lost = float((hid["estimated_unconstrained"] - hid["units"]).sum()) if len(hid) else 0.0
    print(f"  strong-gate hidden stockouts: {len(hid):,} | estimated lost units: {hid_lost:,.0f}")
    if len(hid):
        print(hid[["SKU_ID", "Region", "Date", "units", "baseline", "estimated_unconstrained",
                   "family_documented_rows"]].head(5).to_string(index=False))
    report["hidden"] = {"gated_series": int(gate.sum()), "strong_family_months": int(strong_fam.sum()),
                        "hidden_stockouts": int(len(hid)), "estimated_lost_units": hid_lost,
                        "gate": f">= {WAVE_MIN_N} documented rows OR >= {WAVE_MIN_SHARE} share of active series",
                        "samples": hid.drop(columns=["sid", "t"], errors="ignore").head(5).astype(object).to_dict("records")}

    # ------------------------------------------------------------------ 3. Early buying (seasonally adjusted, by channel)
    print("\n== 3. Early buying (seasonally adjusted, by Sales_Channel) ==")
    # normal-year baseline: same calendar month, using only years with no price rise above LOW_HIKE_PCT
    # within the 3 months after it (every January carries a price change, so Yex cannot be used here)
    nxt_pct = np.zeros(T)
    for pe in price_events:
        for t_p in range(max(0, pe["start"] - 3), min(T, pe["start"])):
            if nxt_pct[t_p] == 0:
                nxt_pct[t_p] = pe["pct"]
    low_ok = nxt_pct <= LOW_HIKE_PCT
    usable = ~np.isnan(Yc[:, :T]) & ~Ydoc[:, :T] & ~Yhid[:, :T]
    Yexp = np.full((S, T), np.nan)
    for t_m in range(T):
        cols = np.array([t2 for t2 in range(T) if t2 % 12 == t_m % 12 and t2 != t_m and low_ok[t2]], dtype=int)
        if len(cols) == 0:
            continue
        block = np.where(usable[:, cols], Yc[:, cols], np.nan)
        e = np.nanmedian(block, axis=1)
        e[np.sum(~np.isnan(block), axis=1) < 2] = np.nan
        Yexp[:, t_m] = e
    print(f"  normal-year baseline months per calendar month (example Dec): "
          f"{[int(t2) for t2 in range(T) if t2 % 12 == 11 and t2 != 47 and low_ok[t2]]} (Dec 2022 excluded)")
    yearly = np.zeros((S, Tp), bool)
    act_all = A["Units_Sold"].astype("float64").to_numpy()
    chan_all = A["Sales_Channel"].to_numpy()
    fam_row_all = A["Product_Family"].to_numpy()
    pre_parts = []
    for pe in price_events:
        S0 = pe["start"]
        for lab, t_m in [("t-2", S0 - 2), ("t-1", S0 - 1)]:
            if t_m < 0 or t_m >= T:
                continue
            ri = np.where(tt == t_m)[0]
            ex = Yexp[sid[ri], t_m]
            ok = ~np.isnan(act_all[ri]) & ~np.isnan(ex) & (ex >= MIN_BASE) & ~Ydoc[sid[ri], t_m]
            ri = ri[ok]
            pre_parts.append(pd.DataFrame({"row": ri, "sid": sid[ri], "t": tt[ri], "event": pe["event"],
                                           "price_pct": pe["pct"], "offset": lab,
                                           "year": ms(t_m)[:4], "Sales_Channel": chan_all[ri],
                                           "Product_Family": fam_row_all[ri],
                                           "actual": act_all[ri], "expected": Yexp[sid[ri], t_m]}))
    ev_rows = []
    if pre_parts:
        pre = pd.concat(pre_parts, ignore_index=True)
        pre["ratio"] = pre["actual"] / pre["expected"]
        pair = pre.groupby(["event", "Sales_Channel"]).agg(actual=("actual", "sum"), expected=("expected", "sum"),
                                                           rows=("actual", "size")).reset_index()
        pair["sa_lift_pct"] = (pair["actual"] / pair["expected"] - 1) * 100
        pair["positive"] = pair["sa_lift_pct"] > 0
        pre = pre.merge(pair[["event", "Sales_Channel", "positive"]], on=["event", "Sales_Channel"], how="left")
        pre["flag"] = (pre["ratio"] >= EARLY_LIFT) & pre["positive"]
        yearly[pre.loc[pre["flag"], "sid"].to_numpy(), pre.loc[pre["flag"], "t"].to_numpy()] = True
        print("  seasonally adjusted pre-hike lift by event x Sales_Channel (t-2 and t-1 pooled):")
        print(pair.round(2).to_string(index=False))
        ch_pool = pre.groupby("Sales_Channel").apply(lambda g: pd.Series({
            "sa_lift_pct": (g["actual"].sum() / g["expected"].sum() - 1) * 100, "rows": len(g)}),
            include_groups=False).round(2)
        fam_pool = pre.groupby("Product_Family").apply(lambda g: pd.Series({
            "sa_lift_pct": (g["actual"].sum() / g["expected"].sum() - 1) * 100, "rows": len(g)}),
            include_groups=False).round(2)
        print("\n  pooled by Sales_Channel:\n" + ch_pool.to_string())
        print("\n  pooled by Product_Family:\n" + fam_pool.to_string())
        n_pos = int(pair["positive"].sum())
        print(f"\n  event x channel pairs: {len(pair)} | positive SA lift: {n_pos}")
        print(f"  early-buying cells (SA ratio >= {EARLY_LIFT} and positive pair lift): {int(pre['flag'].sum()):,} "
              f"of {len(pre):,} pre-hike rows")
        ev_rows = pair.round(2).astype(object).to_dict("records")
        report["early_buying"] = {"method": "same-calendar-month median in other years, excluding event-affected months",
                                  "pre_hike_rows": int(len(pre)), "flagged_cells": int(pre["flag"].sum()),
                                  "pairs": ev_rows,
                                  "pooled_by_channel": ch_pool.reset_index().astype(object).to_dict("records"),
                                  "pooled_by_family": fam_pool.reset_index().astype(object).to_dict("records")}
    else:
        report["early_buying"] = {"flagged_cells": 0}
        print("  no pre-hike rows")

    # ------------------------------------------------------------------ 4. Holiday effects
    print("\n== 4. Holiday effects ==")
    hm = (Yhol_code[:, :T] >= 0) & ~np.isnan(Yc[:, :T]) & ~Ydoc[:, :T] & (base_all[:, :T] >= MIN_BASE)
    hol_imp = np.zeros((S, Tp), bool)
    hol_rows = []
    for code, desc in enumerate(hol_desc):
        m = hm & (Yhol_code[:, :T] == code)
        if not m.any():
            continue
        y = Yc[:, :T][m]
        b = base_all[:, :T][m]
        imp_m = m & (Yc[:, :T] <= HOLIDAY_DIP * base_all[:, :T])
        hol_imp[:, :T] |= imp_m
        reg_name = pd.Series(reg_arr)[np.where(m.any(axis=1))[0]].unique()
        hol_rows.append({"holiday_type": desc, "region": ", ".join(reg_name), "cells": int(m.sum()),
                         "lift_pct": round(float((y.sum() / b.sum() - 1) * 100), 2),
                         "impacted_cells(<=80%)": int(imp_m.sum())})
    hol_tab = pd.DataFrame(hol_rows)
    hol_by_type = hol_tab.groupby("holiday_type", as_index=False).agg(
        cells=("cells", "sum"), impacted=("impacted_cells(<=80%)", "sum")) if len(hol_tab) else pd.DataFrame()
    print(hol_tab.to_string(index=False) if len(hol_tab) else "  none")
    report["holiday"] = {"events": int(len(hol_desc)), "by_event_type": hol_tab.astype(object).to_dict("records")}
    print(f"  holiday-impacted cells (<= 80% of baseline): {int(hol_imp.sum()):,}")

    # ------------------------------------------------------------------ 5. Structural breaks (family-normalised, 12m vs 12m)
    print("\n== 5. Structural breaks (family-normalised, 12-month pre vs post) ==")
    Yu = Yc.copy()
    Yu[Ydoc] = Yreq[Ydoc]
    Yu[Yhid] = Yest[Yhid]
    lo_arr = series["launch"].to_numpy()
    for s in range(S):
        Yu[s, :max(0, min(Tp, lo_arr[s] + RAMP))] = np.nan
    Yt = Yu[:, :T]
    lvl = np.nanmean(np.where(Yt > 0, Yt, np.nan), axis=1)
    fam_row_idx = np.array([fam_idx_map[f] for f in fam_arr])
    fam_index = np.full((len(fam_names), T), np.nan)
    for f in fam_names:
        rows_f = np.where((fam_arr == f) & np.isfinite(lvl) & (lvl > 0))[0]
        fam_index[fam_idx_map[f]] = np.nanmedian(Yt[rows_f] / lvl[rows_f, None], axis=0)
    Z = Yt / fam_index[fam_row_idx]
    ratio_b = np.full((S, T), np.nan)
    for t_b in range(BW, T - BW + 1):
        pre_raw = Yt[:, t_b - BW:t_b]
        pre_z = Z[:, t_b - BW:t_b]
        post_z = Z[:, t_b:t_b + BW]
        pm = np.nanmedian(pre_z, axis=1)
        qm = np.nanmedian(post_z, axis=1)
        ok = (np.sum(~np.isnan(pre_z), 1) >= BMIN_OBS) & (np.sum(~np.isnan(post_z), 1) >= BMIN_OBS)
        ok &= (np.nanmedian(pre_raw, axis=1) >= BVOL) & (pm > 0)
        ok &= (t_b - BW >= lo_arr + RAMP)
        ratio_b[:, t_b] = np.where(ok, qm / pm - 1, np.nan)
    cand = np.abs(ratio_b) >= BTHR
    Ybreak = np.zeros((S, Tp), bool)
    brk = []
    for s in range(S):
        idx = np.where(cand[s])[0]
        if len(idx) == 0:
            continue
        runs = np.split(idx, np.where(np.diff(idx) > 1)[0] + 1)
        peaks = sorted([run[np.argmax(np.abs(ratio_b[s, run]))] for run in runs],
                       key=lambda t_p: -abs(ratio_b[s, t_p]))
        kept = []
        for t_p in peaks:
            if len(kept) < BMAX and all(abs(t_p - k) >= BW for k in kept):
                kept.append(t_p)
        for t_p in kept:
            Ybreak[s, t_p] = True
            brk.append({"SKU_ID": series.loc[s, "SKU_ID"], "Region": series.loc[s, "Region"],
                        "Product_Family": series.loc[s, "fam"], "Date": ms(t_p), "t": int(t_p),
                        "direction": "up" if ratio_b[s, t_p] > 0 else "down",
                        "pre_median_raw": float(np.nanmedian(Yt[s, t_p - BW:t_p])),
                        "post_median_raw": float(np.nanmedian(Yt[s, t_p:t_p + BW])),
                        "change_pct_family_normalised": float(ratio_b[s, t_p] * 100)})
    brk = pd.DataFrame(brk)
    if len(brk):
        top = brk.groupby("Date").agg(series=("SKU_ID", "size"),
                                      up=("direction", lambda x: int((x == "up").sum())),
                                      down=("direction", lambda x: int((x == "down").sum())),
                                      median_change_pct=("change_pct_family_normalised", "median")
                                      ).sort_values("series", ascending=False)
        print(f"  structural breaks: {len(brk):,} | up {int((brk.direction == 'up').sum()):,} | "
              f"down {int((brk.direction == 'down').sum()):,} | series with a break: {brk[['SKU_ID','Region']].drop_duplicates().shape[0]:,}")
        print(top.head(12).round(1).to_string())
        fam_b = brk.groupby(["Product_Family", "direction"]).size().unstack(fill_value=0)
        reg_b = brk.groupby(["Region", "direction"]).size().unstack(fill_value=0)
        print("\n  breaks by Product_Family:\n" + fam_b.to_string())
        print("\n  breaks by Region:\n" + reg_b.to_string())
    else:
        top = pd.DataFrame()
        fam_b = reg_b = pd.DataFrame()
        print("  none detected")
    report["structural"] = {"method": "family-normalised series; 12m pre vs 12m post; >=50% shift; ramp-up excluded; "
                                      "pre-window median >= 10 units; max 2 non-overlapping per series",
                            "breaks": int(len(brk)),
                            "top_months": top.head(15).reset_index().astype(object).to_dict("records") if len(top) else [],
                            "by_family": fam_b.reset_index().astype(object).to_dict("records") if len(fam_b) else [],
                            "by_region": reg_b.reset_index().astype(object).to_dict("records") if len(reg_b) else [],
                            "sample_breaks": brk.head(10).astype(object).to_dict("records") if len(brk) else []}

    # ------------------------------------------------------------------ outputs: row-level train file
    hidden_m = Yhid
    A["is_documented_stockout"] = Ydoc[sid, tt]
    A["is_hidden_stockout"] = hidden_m[sid, tt]
    assert not A.duplicated(["sid", "t"]).any(), "duplicate series-month rows"
    A["is_early_buying"] = yearly[sid, tt]
    A["hidden_tier"] = np.select([Ytier[sid, tt] == 1], ["strong_family_wave"], "")
    A["is_holiday_impacted"] = hol_imp[sid, tt]
    A["has_structural_break"] = Ybreak[sid, tt]
    A["Units_Clean"] = A["Units_Sold"].astype("float64")
    req = Yreq[sid, tt]
    est = Yest[sid, tt]
    A["Units_Unconstrained"] = np.where(A["is_documented_stockout"], req,
                                        np.where(A["is_hidden_stockout"], est, A["Units_Clean"]))
    A["unconstrained_source"] = np.select(
        [A["is_documented_stockout"], A["is_hidden_stockout"], A["Units_Clean"].isna()],
        ["documented_stockout_requested", "inferred_hidden_stockout", "blank_units_unrecoverable"],
        default="observed")
    A["Lost_Units_Est"] = np.where(A["is_documented_stockout"] | A["is_hidden_stockout"],
                                   A["Units_Unconstrained"] - A["Units_Clean"], 0.0)
    A.loc[A["Units_Clean"].isna(), "Lost_Units_Est"] = np.nan
    A = A.drop(columns=["sid", "t"])
    A.to_parquet(PROC / "train_unconstrained_advanced.parquet", index=False)
    print(f"\nWrote data/processed/train_unconstrained_advanced.parquet ({len(A):,} rows)")

    # ------------------------------------------------------------------ outputs: panel with recovered missing documented rows
    Pm = P.copy()
    key_idx = pd.MultiIndex.from_frame(Pm[KEYS])
    Pm["Units_Unconstrained"] = np.nan
    pm_doc = pd.Series(np.nan, index=key_idx)
    tr_u = A.set_index(KEYS)["Units_Unconstrained"]
    tr_u = tr_u[~tr_u.index.duplicated()]
    Pm["Units_Unconstrained"] = tr_u.reindex(key_idx).to_numpy()
    miss = miss_doc[KEYS + ["Requested_Units"]].rename(columns={"Requested_Units": "req"})
    mk = pd.MultiIndex.from_frame(miss[KEYS])
    fill = pd.Series(miss["req"].to_numpy(float), index=mk)
    take = Pm["row_status"].eq("missing_row") & pd.Index(key_idx).isin(mk)
    Pm.loc[take.to_numpy(), "Units_Unconstrained"] = fill.reindex(pd.Index(key_idx[take.to_numpy()])).to_numpy()
    Pm.loc[take.to_numpy(), "row_status"] = "missing_row_documented_stockout"
    Pm.to_parquet(PROC / "train_panel_unconstrained.parquet", index=False)
    print(f"  missing documented rows recovered into panel: {int(take.sum())} "
          f"(Units_Unconstrained = Requested_Units; Units_Sold left NaN, no sales row)")

    # ------------------------------------------------------------------ register
    core = pd.read_parquet(ANOM / "anomaly_register.parquet")
    add_cols = A[["Record_ID", "Units_Unconstrained", "Lost_Units_Est", "unconstrained_source",
                  "is_documented_stockout", "is_hidden_stockout", "is_early_buying", "is_holiday_impacted",
                  "has_structural_break", "Product_Family", "Customer_Name", "Sales_Channel", "Unit_Price_USD",
                  "Revenue_USD", "SKU_ID", "Region", "Date", "Units_Sold"]].rename(
        columns={"Product_Family": "fam_a", "Customer_Name": "cust_a", "Sales_Channel": "chan_a"})
    flagged = add_cols[add_cols[["is_documented_stockout", "is_hidden_stockout", "is_early_buying",
                                 "is_holiday_impacted", "has_structural_break"]].any(axis=1)]
    reg = core.merge(add_cols[["Record_ID", "Units_Unconstrained", "Lost_Units_Est", "unconstrained_source",
                               "is_documented_stockout", "is_hidden_stockout", "is_early_buying",
                               "is_holiday_impacted", "has_structural_break"]], on="Record_ID", how="left")
    reg["advanced_flags"] = ""
    for col, lab in [("is_documented_stockout", "documented_stockout"), ("is_hidden_stockout", "hidden_stockout"),
                     ("is_early_buying", "early_buying"), ("is_holiday_impacted", "holiday_dip"),
                     ("has_structural_break", "structural_break")]:
        m = reg[col].fillna(False).astype(bool)
        reg["advanced_flags"] = np.where(m, np.where(reg["advanced_flags"] == "", lab, reg["advanced_flags"] + "|" + lab),
                                         reg["advanced_flags"])
    new_rows = flagged[~flagged["Record_ID"].isin(core["Record_ID"])].copy()
    new_rows = new_rows.assign(anomaly_category="Real Business Event", anomaly_type="", reason="", recommended_action="",
                               evidence_event_id=None, mod_z_score=np.nan, advanced_flags="")
    base_cols = ["Record_ID", "Date", "SKU_ID", "Region", "Units_Sold", "Unit_Price_USD", "Revenue_USD",
                 "anomaly_category", "anomaly_type", "reason", "recommended_action", "evidence_event_id", "mod_z_score"]
    new_rows = new_rows.assign(Product_Family=new_rows["fam_a"], Customer_Name=new_rows["cust_a"],
                               Sales_Channel=new_rows["chan_a"])
    new_rows["advanced_flags"] = ""
    for col, lab in [("is_documented_stockout", "documented_stockout"), ("is_hidden_stockout", "hidden_stockout"),
                     ("is_early_buying", "early_buying"), ("is_holiday_impacted", "holiday_dip"),
                     ("has_structural_break", "structural_break")]:
        m = new_rows[col].fillna(False).astype(bool)
        new_rows["advanced_flags"] = np.where(m, np.where(new_rows["advanced_flags"] == "", lab,
                                                          new_rows["advanced_flags"] + "|" + lab), new_rows["advanced_flags"])
    reg = pd.concat([reg, new_rows.reindex(columns=reg.columns)], ignore_index=True)
    # classification of advanced findings (Data Error from Core is never reclassified)
    not_de = reg["anomaly_category"] != "Data Error"
    hid_m = reg["is_hidden_stockout"].fillna(False).astype(bool) & not_de
    early_m = reg["is_early_buying"].fillna(False).astype(bool) & not_de
    hol_m = reg["is_holiday_impacted"].fillna(False).astype(bool) & not_de
    brk_m = reg["has_structural_break"].fillna(False).astype(bool) & not_de
    reg.loc[hid_m, ["anomaly_category", "anomaly_type"]] = ["Real Business Event", "inferred_hidden_stockout"]
    reg.loc[early_m & ~hid_m, ["anomaly_category", "anomaly_type"]] = ["Real Business Event", "early_buying_pull_forward"]
    reg.loc[hol_m & ~hid_m & ~early_m, ["anomaly_category", "anomaly_type"]] = ["Real Business Event", "holiday_dip"]
    reg.loc[brk_m & ~hid_m & ~early_m & ~hol_m, ["anomaly_category", "anomaly_type"]] = ["Real Business Event", "structural_break"]
    reg.loc[reg["is_documented_stockout"].fillna(False).astype(bool) & (reg["anomaly_type"] == ""),
            ["anomaly_category", "anomaly_type"]] = ["Real Business Event", "documented_stockout_requested"]
    # missing-sales documented stockouts (no train row)
    if len(miss_doc):
        mrows = pd.DataFrame({"Record_ID": None, "Date": miss_doc["Date"], "SKU_ID": miss_doc["SKU_ID"],
                              "Region": miss_doc["Region"], "Product_Family": miss_doc["SKU_ID"].map(fam_map),
                              "Customer_Name": None, "Units_Sold": np.nan, "Unit_Price_USD": np.nan,
                              "Revenue_USD": np.nan, "anomaly_category": "Real Business Event",
                              "anomaly_type": "documented_stockout_missing_sales_row",
                              "reason": "Inventory stockout with no train row; Requested_Units recovered to panel",
                              "recommended_action": "Confirm whether sales row was dropped in ingestion",
                              "evidence_event_id": None, "mod_z_score": np.nan,
                              "Units_Unconstrained": miss_doc["Requested_Units"].to_numpy(float),
                              "Lost_Units_Est": (miss_doc["Requested_Units"] - miss_doc["Shipped_Units"]).to_numpy(float),
                              "unconstrained_source": "documented_stockout_requested",
                              "is_documented_stockout": True, "is_hidden_stockout": False,
                              "is_early_buying": False, "is_holiday_impacted": False, "has_structural_break": False,
                              "advanced_flags": "documented_stockout", "Sales_Channel": None})
        reg = pd.concat([reg, mrows.reindex(columns=reg.columns)], ignore_index=True)
    reg["reason"] = np.where(reg["advanced_flags"].ne(""), reg["reason"].fillna("") + " [advanced: " + reg["advanced_flags"] + "]",
                             reg["reason"])
    reg.to_parquet(ANOM / "anomaly_register_advanced.parquet", index=False)
    reg.to_csv(ANOM / "anomaly_register_advanced.csv", index=False)
    cat_counts = reg["anomaly_category"].value_counts().to_dict()
    type_counts = reg.groupby(["anomaly_category", "anomaly_type"]).size().rename("rows").reset_index()
    print("\n== Advanced register ==")
    print(f"  rows: {len(reg):,} | categories: {cat_counts}")
    print(type_counts.to_string(index=False))
    report["register"] = {"rows": int(len(reg)), "categories": {k: int(v) for k, v in cat_counts.items()},
                          "by_type": type_counts.astype(object).to_dict("records")}

    # ------------------------------------------------------------------ lost units summary
    lost = A[A["is_documented_stockout"] | A["is_hidden_stockout"]].copy()
    lost["Year"] = lost["Date"].str[:4]
    summ = {}
    for dim in ["Product_Family", "Region", "Year"]:
        g = lost.groupby([dim, "unconstrained_source"])["Lost_Units_Est"].sum().unstack(fill_value=0)
        summ[dim] = g.reset_index().astype(object).to_dict("records")
        print(f"\n  lost units by {dim}:\n{g.round(0).to_string()}")
    print(f"\n  TOTAL lost units — documented: {float(lost.loc[lost['is_documented_stockout'], 'Lost_Units_Est'].sum()):,.0f}"
          f" | inferred hidden: {float(lost.loc[lost['is_hidden_stockout'], 'Lost_Units_Est'].sum()):,.0f}")
    tiers = {}
    for tier_name in ["strong_family_wave"]:
        tv = A.loc[A["hidden_tier"] == tier_name, "Lost_Units_Est"]
        tiers[tier_name] = {"cells": int(len(tv)), "lost_units": float(tv.sum())}
        print(f"  inferred hidden by tier [{tier_name}]: cells {len(tv):,} | lost units {float(tv.sum()):,.0f}")
    print(f"  stockout cells — documented: {int(A['is_documented_stockout'].sum()):,} | inferred hidden: "
          f"{int(A['is_hidden_stockout'].sum()):,}")
    report["hidden_tiers"] = tiers
    report["lost_units"] = {"documented_total": float(lost.loc[lost["is_documented_stockout"], "Lost_Units_Est"].sum()),
                            "hidden_total": float(lost.loc[lost["is_hidden_stockout"], "Lost_Units_Est"].sum()),
                            "documented_cells": int(A["is_documented_stockout"].sum()),
                            "hidden_cells": int(A["is_hidden_stockout"].sum()), "by": summ}
    report["flags_on_train_rows"] = {c: int(A[c].sum()) for c in
                                     ["is_documented_stockout", "is_hidden_stockout", "is_early_buying",
                                      "is_holiday_impacted", "has_structural_break"]}
    (ANOM / "advanced_anomalies_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("\nWrote data/processed/train_unconstrained_advanced.parquet, train_panel_unconstrained.parquet, "
          "outputs/anomalies/anomaly_register_advanced.parquet/.csv, advanced_anomalies_report.json")


if __name__ == "__main__":
    main()
