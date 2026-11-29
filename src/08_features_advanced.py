#!/usr/bin/env python
"""Advanced Step 3: macro lead/lag discovery (Part A) and leak-free advanced feature builder (Part B).

Part A outputs: outputs/features/macro_lead_lag_matrix.csv, macro_lead_lag_summary.json
Part B: build_advanced_features(history_df, target_df, cutoff_date, sku_master, macro_df, events_df)
        + zero-leakage test at cutoffs 2025-03 and 2026-10, written to outputs/features/advanced_features_summary.json
Usage (project root): python src/08_features_advanced.py --raw-dir raw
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
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
eda = importlib.import_module("01_eda_profile")

PROC = PROJECT_ROOT / "data" / "processed"
FEAT = PROJECT_ROOT / "outputs" / "features"
BASE = 2019 * 12                       # month index 0 = 2019-01
N_M = (2028 - 2019) * 12 + 5           # 113 months: 2019-01..2028-05
HIST_END = "2026-10"
MACRO = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "Vehicle_Inventory_Days", "Raw_Material_Cost_Index",
         "New_Vehicle_Orders_Index", "Industrial_Util_Rate_Pct", "Fuel_Price_Index", "EV_Adoption_Index"]
ALREADY_PCT = {"Auto_Production_YoY_Pct"}          # already a YoY %, so its level is used
ADI_CUT, CV2_CUT = 1.32, 0.49
CLASS_LABELS = ["No_History", "No_Demand", "Insufficient_History", "Smooth", "Erratic", "Intermittent", "Lumpy"]
HOL_TYPES = {"holiday_lny": "Lunar New Year", "holiday_ramadan": "Ramadan",
             "holiday_eu_summer": "European summer", "holiday_na_retool": "North American summer"}
DISRUPTION_TYPES = {"Disruption", "Supply Constraint", "Logistics"}
MIN_OBS_CORR = 24
BREAK_WORDS = ("surcharge",)


def mi(s: str) -> int:
    return int(s[:4]) * 12 + int(s[5:7]) - 1 - BASE


def ms(i: int) -> str:
    y, m = divmod(i + BASE, 12)
    return f"{y}-{m + 1:02d}"


def tidx(dates: pd.Series) -> np.ndarray:
    return (dates.str[:4].astype(int) * 12 + dates.str[5:7].astype(int) - 1 - BASE).to_numpy()


C_HIST = mi(HIST_END)                  # 93 = 2026-10


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, float)
    q = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    pv = p[ok]
    n = pv.size
    if n == 0:
        return q
    order = np.argsort(pv)
    ranked = pv[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(ranked, 1.0)
    q[ok] = out
    return q


def load(raw_dir: Path):
    sku = pd.read_parquet(PROC / "sku_master_advanced.parquet")
    ev = pd.read_parquet(PROC / "events_calendar_clean.parquet")
    mac = pd.read_parquet(PROC / "macro_indicators_clean.parquet")
    unc = pd.read_parquet(PROC / "train_unconstrained_advanced.parquet")
    test = pd.read_csv(raw_dir / "test.csv", dtype=str, keep_default_na=False, na_values=[""])
    test = test.assign(Date=eda.canonical_month(test["Date"]).dt.strftime("%Y-%m"),
                       SKU_ID=eda.canon_sku(test["SKU_ID"]), Region=eda.canon_region(test["Region"]))
    return sku, ev, mac, unc, test


def macro_array(mac: pd.DataFrame) -> np.ndarray:
    j = tidx(mac["Date_canon"] if "Date_canon" in mac else mac["Date"])
    Mx = np.full((len(MACRO), N_M), np.nan)
    Mx[:, j] = mac[MACRO].to_numpy(float).T
    return Mx


def sku_maps(sku: pd.DataFrame):
    s = sku.set_index("SKU_ID")
    return {
        "fam": s["Product_Family"], "app": s["Powertrain_Application"],
        "launch": s["Launch_Month"].map(lambda x: mi(x) if isinstance(x, str) else np.nan),
        "eol": s["EOL_Month"].map(lambda x: mi(x) if isinstance(x, str) else np.nan),
        "replaces": s["Replaces_SKU"],
    }


# ---------------------------------------------------------------- Part A
def part_a(unc: pd.DataFrame, maps: dict, Mx: np.ndarray):
    d = unc[unc["Units_Unconstrained"].notna() & (unc["Units_Unconstrained"] > 0)].copy()
    d["t"] = tidx(d["Date"])
    d = d[d["t"] <= C_HIST]
    d["fam"] = d["SKU_ID"].map(maps["fam"])
    d["app"] = d["SKU_ID"].map(maps["app"])
    T0 = C_HIST + 1
    fams = sorted(maps["fam"].dropna().unique())
    apps = ["EV", "ICE", "Universal"]

    def avg(col, keys):
        g = d.groupby([col, "t"])["Units_Unconstrained"].agg(["sum", "count"])
        out = np.full((len(keys), T0), np.nan)
        for i, k in enumerate(keys):
            if k in g.index.get_level_values(0):
                sub = g.loc[k]
                out[i, sub.index.to_numpy()] = (sub["sum"] / sub["count"]).to_numpy()
        return out

    F = avg("fam", fams)
    P = avg("app", apps)

    def yoy(X):
        Y = np.full(X.shape, np.nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            Y[:, 12:] = X[:, 12:] / X[:, :-12] - 1
        return Y

    Fy, Py = yoy(F), yoy(P)
    Mxy = np.full(Mx.shape, np.nan)
    for k, ind in enumerate(MACRO):
        if ind in ALREADY_PCT:
            Mxy[k] = Mx[k]
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                Mxy[k, 12:] = Mx[k, 12:] / Mx[k, :-12] - 1

    rows = []
    for fi, f in enumerate(fams):
        for k, ind in enumerate(MACRO):
            for L in range(0, 7):
                for metric, (X, Yd) in {"level": (Mx[k], F[fi]), "yoy_pct": (Mxy[k], Fy[fi])}.items():
                    mm = np.arange(L, T0)
                    x, y = X[mm - L], Yd[mm]
                    ok = ~np.isnan(x) & ~np.isnan(y)
                    n = int(ok.sum())
                    pr = pp = sr = sp = np.nan
                    if n >= MIN_OBS_CORR and np.std(x[ok]) > 0 and np.std(y[ok]) > 0:
                        pr, pp = stats.pearsonr(x[ok], y[ok])
                        sr, sp = stats.spearmanr(x[ok], y[ok])
                    rows.append({"Product_Family": f, "Indicator": ind, "lag_months": L, "metric_type": metric,
                                 "n": n, "pearson_r": pr, "pearson_p": pp, "spearman_r": sr, "spearman_p": sp})
    mat = pd.DataFrame(rows)
    mat["bh_q_pearson"] = bh(mat["pearson_p"].to_numpy())

    lead = mat[(mat["lag_months"] >= 1) & mat["pearson_r"].notna()]
    best = {}
    for f in fams:
        best[f] = {}
        for metric in ["level", "yoy_pct"]:
            sub = lead[(lead["Product_Family"] == f) & (lead["metric_type"] == metric)]
            if len(sub):
                r = sub.loc[sub["pearson_r"].abs().idxmax()]
                best[f][metric] = {"indicator": r["Indicator"], "lag_months": int(r["lag_months"]),
                                   "pearson_r": round(float(r["pearson_r"]), 3),
                                   "p_value": float(r["pearson_p"]), "bh_q": float(r["bh_q_pearson"]),
                                   "spearman_r": round(float(r["spearman_r"]), 3), "n": int(r["n"])}
        sub = lead[lead["Product_Family"] == f]
        if len(sub):
            r = sub.loc[sub["pearson_r"].abs().idxmax()]
            best[f]["overall"] = {"indicator": r["Indicator"], "lag_months": int(r["lag_months"]),
                                  "metric_type": r["metric_type"], "pearson_r": round(float(r["pearson_r"]), 3),
                                  "p_value": float(r["pearson_p"]), "bh_q": float(r["bh_q_pearson"])}

    ev_idx = MACRO.index("EV_Adoption_Index")
    ev_block = {}
    for ai, app in enumerate(apps):
        out = {}
        for metric, (x, y) in {"level": (Mx[ev_idx, :T0], P[ai]), "yoy_pct": (Mxy[ev_idx, :T0], Py[ai])}.items():
            ok = ~np.isnan(x) & ~np.isnan(y)
            n = int(ok.sum())
            if n >= MIN_OBS_CORR and np.std(x[ok]) > 0 and np.std(y[ok]) > 0:
                pr, pp = stats.pearsonr(x[ok], y[ok])
                sr, sp = stats.spearmanr(x[ok], y[ok])
                out[metric] = {"n": n, "pearson_r": round(float(pr), 3), "p_value": float(pp),
                               "spearman_r": round(float(sr), 3), "spearman_p": float(sp)}
        yy = ~np.isnan(P[ai])
        slope = float(np.polyfit(np.arange(T0)[yy] / 12.0, P[ai][yy], 1)[0]) if yy.sum() > 2 else np.nan
        out["avg_units_trend_per_year"] = round(slope, 2)
        out["mean_units_per_active_row"] = round(float(np.nanmean(P[ai])), 2)
        ev_block[app] = out

    summary = {"method": {"demand": "average units per active SKU-Region (units > 0) per family-month, 2019-01..2026-10",
                          "macro": "lags 0..6 on macro(t-lag) vs demand(t); level and YoY % (Auto_Production_YoY_Pct "
                                   "uses its own level)",
                          "significance": "Pearson/Spearman p-values are unadjusted; bh_q is Benjamini-Hochberg over all "
                                          "rows; monthly series are autocorrelated so p-values overstate evidence"},
               "best_lead_by_family": best, "ev_adoption_vs_demand": ev_block,
               "n_tests": int(len(mat)), "n_p_below_0_05_raw": int((mat["pearson_p"] < 0.05).sum()),
               "n_bh_q_below_0_05": int((mat["bh_q_pearson"] < 0.05).sum())}
    return mat, summary


# ---------------------------------------------------------------- Part B
def event_masks(events_df: pd.DataFrame, t: np.ndarray, region: np.ndarray, family: np.ndarray,
                channel: np.ndarray, customer: np.ndarray) -> dict:
    out = {}
    for ev in events_df.itertuples(index=False):
        s0 = mi(ev.Start_Month)
        e0 = mi(ev.End_Month) if isinstance(ev.End_Month, str) else N_M - 1
        active = (t >= s0) & (t <= e0)
        if ev.Scope_Type == "Global":
            scope = np.ones(len(t), bool)
        elif ev.Scope_Type == "Region":
            scope = region == ev.Scope_Value
        elif ev.Scope_Type == "Product_Family":
            scope = family == ev.Scope_Value
        elif ev.Scope_Type == "Channel":
            scope = channel == ev.Scope_Value
        elif ev.Scope_Type == "Customer":
            name, reg = [x.strip() for x in ev.Scope_Value.split("|")]
            scope = (customer == name) & (region == reg)
        else:
            scope = np.zeros(len(t), bool)
        out[ev.Event_ID] = (active & scope, ev)
    return out


def build_advanced_features(history_df, target_df, cutoff_date, sku_master, macro_df, events_df):
    """Leak-free features for target rows strictly after cutoff_date.

    Uses history rows with Date <= cutoff_date only; any history or target actuals after the cutoff are ignored.
    Missing history rows are NaN (not zero). Returns (features DataFrame aligned to target_df, event coverage dict).
    """
    c = mi(cutoff_date)
    maps = sku_maps(sku_master)
    Mx = macro_array(macro_df)

    H = history_df.assign(t=tidx(history_df["Date"]))
    H = H[H["t"] <= c]
    tg = target_df.assign(t=tidx(target_df["Date"]))
    if not (tg["t"] > c).all():
        raise ValueError("target rows must be after the cutoff")
    keys = pd.concat([H[["SKU_ID", "Region"]], tg[["SKU_ID", "Region"]]]).drop_duplicates().reset_index(drop=True)
    keys["sid"] = np.arange(len(keys))
    S = len(keys)
    H = H.merge(keys, on=["SKU_ID", "Region"], how="left")
    if H.duplicated(["sid", "t"]).any():
        raise ValueError("duplicate series-month rows in history")
    Yh = np.full((S, c + 1), np.nan)
    Yh[H["sid"].to_numpy(), H["t"].to_numpy()] = H["Units_Unconstrained"].astype(float).to_numpy()
    tg = tg.merge(keys, on=["SKU_ID", "Region"], how="left")
    tt = tg["t"].to_numpy()
    sid = tg["sid"].to_numpy()

    obs = ~np.isnan(Yh)
    nz = np.nan_to_num(Yh) > 0
    cols_idx = np.arange(c + 1)
    feats = {}
    last = np.where(obs, cols_idx, -1).max(1)
    feats["last_value"] = np.nan_to_num(np.where(last >= 0, Yh[np.arange(S), np.maximum(last, 0)], np.nan))
    for w in (3, 6, 12, 24):
        lo = max(0, c - w + 1)
        sub, sobs = Yh[:, lo:], obs[:, lo:]
        nobs = sobs.sum(1)
        feats[f"roll_mean_{w}m"] = np.nan_to_num(np.nanmean(sub, 1))
        feats[f"roll_std_{w}m"] = np.nan_to_num(np.nanstd(sub, 1))
        feats[f"zero_rate_{w}m"] = np.nan_to_num(np.where(nobs > 0, ((sub == 0) & sobs).sum(1) / np.maximum(nobs, 1),
                                                          np.nan))
        feats[f"has_hist_{w}m"] = (nobs > 0).astype(int)
    n_nz = nz.sum(1)
    first = np.where(obs.any(1), obs.argmax(1), c + 1)
    span = np.maximum(c - first + 1, 0)
    adi = np.where(n_nz > 0, span / np.maximum(n_nz, 1), np.nan)
    nzvals = np.where(nz, Yh, np.nan)
    nzm = np.nanmean(nzvals, 1)
    cv2 = np.where(nzm > 0, (np.nanstd(nzvals, 1) / np.where(nzm > 0, nzm, 1)) ** 2, np.nan)
    cls = np.select([obs.sum(1) == 0, n_nz == 0, n_nz < 2, (adi < ADI_CUT) & (cv2 < CV2_CUT),
                     (adi < ADI_CUT) & (cv2 >= CV2_CUT), (adi >= ADI_CUT) & (cv2 < CV2_CUT)],
                    [0, 1, 2, 3, 4, 5], default=6)
    feats["adi"] = np.nan_to_num(adi, nan=0.0)
    feats["cv2"] = np.nan_to_num(cv2, nan=0.0)
    feats["intermittency_code"] = cls
    feats["active_months"] = obs.sum(1)
    feats["nonzero_months"] = n_nz

    sm = np.full((S, 12), np.nan)
    for q in range(12):
        cols = cols_idx[cols_idx % 12 == q]
        sm[:, q] = np.nanmean(Yh[:, cols], 1) if cols.size else np.nan
    overall = np.nanmean(Yh, 1)
    sm_fb = np.isnan(sm)
    sm = np.where(sm_fb, overall[:, None], sm)

    last_nz = np.full(S, -1)
    gap_med = np.full(S, np.nan)
    for s in range(S):
        ix = np.flatnonzero(nz[s])
        if ix.size:
            last_nz[s] = ix[-1]
        if ix.size >= 2:
            gap_med[s] = np.median(np.diff(ix))
    gap_known = ~np.isnan(gap_med)
    gap_r = np.clip(np.round(np.where(gap_known, gap_med, 1.0)), 1, 12).astype(int)

    # SKU lifecycle and Replaces_SKU inheritance per series
    sk = keys["SKU_ID"]
    launch_k = sk.map(maps["launch"]).to_numpy(float)
    eol_k = sk.map(maps["eol"]).to_numpy(float)
    app_k = sk.map(maps["app"]).to_numpy()
    fam_k = sk.map(maps["fam"]).to_numpy()
    rep_k = sk.map(maps["replaces"]).to_numpy()
    sid_of = {(a, b): i for a, b, i in zip(keys["SKU_ID"], keys["Region"], keys["sid"])}
    inh = np.full(S, np.nan)
    rep_sid = np.full(S, -1)
    for s in range(S):
        r = rep_k[s]
        if isinstance(r, str):
            rep_sid[s] = sid_of.get((r, keys.loc[s, "Region"]), -1)
            if rep_sid[s] >= 0:
                inh[s] = feats["roll_mean_12m"][rep_sid[s]]
    own12 = feats["has_hist_12m"] > 0
    level12 = np.where(own12, feats["roll_mean_12m"], np.where(np.isnan(inh), 0.0, inh))
    level_src = np.where(own12, 0, np.where(rep_sid >= 0, 1, 2))
    feats["level_12m_effective"] = level12
    feats["level_source_code"] = level_src

    # target-row features
    out = {}
    for k, v in feats.items():
        out[k] = v[sid]
    out["seasonal_month_mean"] = sm[sid, tt % 12]
    out["seasonal_fallback"] = sm_fb[sid, tt % 12].astype(int)
    out["order_gap_months"] = gap_r[sid]
    out["order_gap_known"] = gap_known[sid].astype(int)
    lnz = last_nz[sid]
    out["months_since_last_nonzero"] = np.where(lnz >= 0, tt - lnz, 120)
    out["no_order_history"] = (lnz < 0).astype(int)
    out["is_expected_order_month"] = ((lnz >= 0) & ((tt - lnz) % gap_r[sid] == 0)).astype(int)

    launch = launch_k[sid]
    launch_known = ~np.isnan(launch)
    launch_eff = np.where(launch_known, launch, 0)
    out["months_since_launch"] = tt - launch_eff
    out["is_pre_launch"] = (launch_known & (tt < launch)).astype(int)
    out["is_planned_launch"] = (launch_known & (launch > c)).astype(int)
    eol = eol_k[sid]
    eol_known = ~np.isnan(eol)
    out["months_to_eol"] = np.where(eol_known, np.clip(np.where(eol_known, eol, 0) - tt, -60, 120), 120)
    out["is_post_eol"] = (eol_known & (tt > np.where(eol_known, eol, N_M))).astype(int)
    out["is_open_ended_eol"] = (~eol_known).astype(int)

    is_ev = (app_k[sid] == "EV").astype(int)
    is_ice = (app_k[sid] == "ICE").astype(int)
    out["is_EV_SKU"] = is_ev
    out["is_ICE_SKU"] = is_ice
    for k, ind in enumerate(MACRO):
        for L in range(4):
            out[f"{ind}_lag{L}"] = Mx[k, np.clip(tt - L, 0, N_M - 1)]
        out[f"{ind}_mom_3m"] = Mx[k, np.clip(tt - 1, 0, N_M - 1)] - Mx[k, np.clip(tt - 4, 0, N_M - 1)]
    ev_idx = MACRO.index("EV_Adoption_Index")
    ev_lag0 = Mx[ev_idx, np.clip(tt, 0, N_M - 1)]
    out["EV_x_is_EV_SKU"] = ev_lag0 * is_ev
    out["EV_x_is_ICE_SKU"] = ev_lag0 * is_ice

    t_all = tt
    masks = event_masks(events_df, t_all, tg["Region"].to_numpy(), fam_k[sid], tg["Sales_Channel"].to_numpy(),
                        tg["Customer_Name"].to_numpy())
    coverage = {eid: int(m.sum()) for eid, (m, _) in masks.items()}
    n = len(tg)
    hol_any = np.zeros(n, bool)
    for name, kw in HOL_TYPES.items():
        flag = np.zeros(n, bool)
        for eid, (m, ev) in masks.items():
            if ev.Event_Type == "Holiday" and kw in ev.Description:
                flag |= m
        out[name] = flag.astype(int)
        hol_any |= flag
    out["is_holiday_month"] = hol_any.astype(int)
    surch = np.zeros(n, bool)
    cust = np.zeros(n, bool)
    disr = np.zeros(n, bool)
    for eid, (m, ev) in masks.items():
        if any(w in ev.Description.lower() for w in BREAK_WORDS):
            surch |= m
        if ev.Scope_Type == "Customer":
            cust |= m
        if ev.Event_Type in DISRUPTION_TYPES:
            disr |= m
    out["is_surcharge_active"] = surch.astype(int)
    out["is_customer_event"] = cust.astype(int)
    out["is_disruption_event"] = disr.astype(int)

    P_start = np.zeros(N_M + 1)
    for ev in events_df.itertuples(index=False):
        if ev.Event_Type == "Price Change":
            pct = re.search(r"(\d+(?:\.\d+)?)%", ev.Description)
            if pct:
                P_start[mi(ev.Start_Month)] = float(pct.group(1))
    out["next_month_price_hike_pct"] = P_start[np.clip(tt + 1, 0, N_M)]
    out["prev_month_price_hike_pct"] = np.where(tt >= 1, P_start[np.clip(tt - 1, 0, N_M)], 0.0)

    feat = pd.DataFrame(out, index=target_df.index)
    return feat, coverage


MACRO_COLS = ([f"{ind}_lag{L}" for ind in MACRO for L in range(4)] + [f"{ind}_mom_3m" for ind in MACRO]
              + ["EV_x_is_EV_SKU", "EV_x_is_ICE_SKU"])
EVENT_COLS = (["is_holiday_month"] + list(HOL_TYPES) + ["next_month_price_hike_pct", "prev_month_price_hike_pct",
                                                      "is_surcharge_active", "is_customer_event",
                                                      "is_disruption_event"])
LIFECYCLE_COLS = ["months_since_launch", "is_pre_launch", "is_planned_launch", "months_to_eol", "is_post_eol",
                  "is_open_ended_eol", "is_EV_SKU", "is_ICE_SKU"]
ORDER_COLS = ["order_gap_months", "order_gap_known", "months_since_last_nonzero", "no_order_history",
              "is_expected_order_month"]


def leakage_test(history_df, target_df, cutoff_date, sku, mac, ev):
    base, _ = build_advanced_features(history_df, target_df, cutoff_date, sku, mac, ev)
    rng = np.random.default_rng(42)
    after = tidx(history_df["Date"]) > mi(cutoff_date)
    h2 = history_df.copy()
    h2.loc[after, "Units_Unconstrained"] = rng.uniform(0, 500, int(after.sum()))
    t2 = target_df.copy()
    if "Units_Unconstrained" in t2:
        t2["Units_Unconstrained"] = rng.uniform(0, 500, len(t2))
    mut, _ = build_advanced_features(h2, t2, cutoff_date, sku, mac, ev)
    diff = int((base.fillna(-9999.0) != mut.fillna(-9999.0)).to_numpy().sum())
    return {"cutoff": cutoff_date, "history_rows_after_cutoff_mutated": int(after.sum()),
            "target_actual_rows_mutated": int("Units_Unconstrained" in t2), "cells_different": diff,
            "pass": diff == 0}


def main() -> None:
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    ap = argparse.ArgumentParser(description="Advanced Step 3: macro lead/lag and leak-free features.")
    ap.add_argument("--raw-dir", default="raw")
    args = ap.parse_args()
    raw_dir = Path(args.raw_dir) if Path(args.raw_dir).is_absolute() else PROJECT_ROOT / args.raw_dir
    FEAT.mkdir(parents=True, exist_ok=True)

    sku, ev, mac, unc, test = load(raw_dir)
    maps = sku_maps(sku)
    Mx = macro_array(mac)
    print(f"Loaded: unconstrained {len(unc):,} rows | SKU master {len(sku)} | events {len(ev)} | "
          f"macro {len(mac)} months | test {len(test):,} rows")

    # ---------------- Part A
    mat, summ = part_a(unc, maps, Mx)
    mat.to_csv(FEAT / "macro_lead_lag_matrix.csv", index=False)
    (FEAT / "macro_lead_lag_summary.json").write_text(json.dumps(summ, indent=2, default=str), encoding="utf-8")
    print(f"\n== Part A: macro lead/lag matrix: {len(mat)} rows (7 families x 8 indicators x 7 lags x 2 metrics) ==")
    print(f"  tests: {summ['n_tests']} | raw p<0.05: {summ['n_p_below_0_05_raw']} | BH q<0.05: {summ['n_bh_q_below_0_05']}")
    print("\n1. Best leading indicator (lag >= 1) per Product Family (overall, by |Pearson r|):")
    for f, b in summ["best_lead_by_family"].items():
        o = b.get("overall", {})
        if o:
            print(f"  {f:<26} {o['indicator']:<26} lag {o['lag_months']}  {o['metric_type']:<8} r={o['pearson_r']:+.3f} "
                  f"p={o['p_value']:.3g} BH q={o['bh_q']:.3g}")
    print("\n2. EV_Adoption_Index vs average demand by Powertrain_Application (lag 0):")
    for app, blk in summ["ev_adoption_vs_demand"].items():
        lv = blk.get("level", {})
        yy = blk.get("yoy_pct", {})
        print(f"  {app:<10} level r={lv.get('pearson_r', float('nan')):+.3f} (p={lv.get('p_value', float('nan')):.3g}) | "
              f"YoY r={yy.get('pearson_r', float('nan')):+.3f} (p={yy.get('p_value', float('nan')):.3g}) | "
              f"trend {blk['avg_units_trend_per_year']:+.2f} units/yr per active row")

    # ---------------- Part B
    hist = unc[["Date", "SKU_ID", "Region", "Units_Unconstrained"]]
    tidx_unc = tidx(unc["Date"])
    tgt_bt = unc[(tidx_unc > mi("2025-03")) & (tidx_unc <= mi(HIST_END))]
    feat_bt, cov_bt = build_advanced_features(hist, tgt_bt, "2025-03", sku, mac, ev)
    feat_test, cov_test = build_advanced_features(hist, test, HIST_END, sku, mac, ev)

    def nan_groups(F):
        return {"macro": int(F[MACRO_COLS].isna().sum().sum()), "event": int(F[EVENT_COLS].isna().sum().sum()),
                "lifecycle": int(F[LIFECYCLE_COLS].isna().sum().sum()), "ordering": int(F[ORDER_COLS].isna().sum().sum())}

    nan_bt, nan_test = nan_groups(feat_bt), nan_groups(feat_test)
    print(f"\n== Part B: feature builder ==")
    print(f"  feature columns: {feat_test.shape[1]} | cutoff 2025-03 rows: {len(feat_bt):,} | cutoff 2026-10 rows: {len(feat_test):,}")
    print(f"  NaN in macro/event/lifecycle/ordering (cutoff 2025-03): {nan_bt}")
    print(f"  NaN in macro/event/lifecycle/ordering (cutoff 2026-10): {nan_test}")
    assert all(v == 0 for k, v in nan_test.items() if k != "ordering") and all(v == 0 for k, v in nan_bt.items() if k != "ordering")

    print("\n3. Event coverage in test.csv (rows matched per event, test window):")
    test_events = ev[(ev["Start_Month"] <= "2028-05") & (ev["End_Month"].isna() | (ev["End_Month"] >= "2026-11"))]
    cov_rows = []
    for e in test_events.itertuples(index=False):
        n_rows = cov_test.get(e.Event_ID, 0)
        cov_rows.append({"Event_ID": e.Event_ID, "Event_Type": e.Event_Type, "Start_Month": e.Start_Month,
                         "Scope": e.Scope_Value, "test_rows_matched": n_rows})
        print(f"  {e.Event_ID}  {e.Event_Type:<14} {e.Start_Month}  {e.Scope_Value[:34]:<34} rows: {n_rows:,}")
    zero = [r["Event_ID"] for r in cov_rows if r["test_rows_matched"] == 0]
    print(f"  events with zero test rows: {zero if zero else 'none'}")

    leak_bt = leakage_test(hist, tgt_bt, "2025-03", sku, mac, ev)
    leak_test = leakage_test(hist, test, HIST_END, sku, mac, ev)
    print("\n4. Zero-leakage test:")
    for L in (leak_bt, leak_test):
        print(f"  cutoff {L['cutoff']}: history rows after cutoff mutated {L['history_rows_after_cutoff_mutated']:,} | "
              f"target actuals mutated: {bool(L['target_actual_rows_mutated'])} | cells different {L['cells_different']} "
              f"-> {'PASS' if L['pass'] else 'FAIL'}")
    summary = {"feature_columns": int(feat_test.shape[1]), "feature_names": list(feat_test.columns),
               "test_rows": int(len(feat_test)), "backtest_rows_2025_03": int(len(feat_bt)),
               "nan_checks": {"cutoff_2025_03": nan_bt, "cutoff_2026_10": nan_test},
               "event_coverage_test": cov_rows, "leakage": [leak_bt, leak_test],
               "order_gap_known_share": float(feat_test["order_gap_known"].mean())}
    (FEAT / "advanced_features_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("\nWrote outputs/features/macro_lead_lag_matrix.csv, macro_lead_lag_summary.json, advanced_features_summary.json")


if __name__ == "__main__":
    main()
