"""Celeris Automobili Industrial: Demand Forecasting & Planning Control Tower (Advanced dashboard).

Run from the project root:  streamlit run dashboard/app.py
All numbers come from pipeline outputs via dashboard/data_loader.py. Seven tabs share one set of sidebar filters.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_loader as dl  # noqa: E402

CATEGORIES = dl.CATEGORIES
OUT = dl.OUT
COLORS = {"Data Error": "#c0392b", "Real Business Event": "#2e86c1", "Unexplained Outlier": "#d68910"}
HIST_COLOR, FCST_COLOR, BT_COLOR, UNC_COLOR = "#1f4e79", "#c0392b", "#7d3c98", "#7f8c8d"
MODEL_COLORS = {"Seasonal Naive (SN-12)": "#95a5a6", "Moving Average (MA-6)": "#f5b041", "SBA": "#c39bd3",
                "TSB": "#a569bd", "LightGBM L1": "#5dade2", "LightGBM Tweedie": "#2e86c1",
                "LightGBM Blend": "#1f4e79"}
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
TAB_NAMES = ["Executive Overview (both)", "Data Health (training)", "Demand Explorer (training)",
             "Anomaly Monitor (training)", "Forecast & Accuracy (prediction)", "Macro Lead/Lag (optional)",
             "Stockouts & Lost Sales (optional)", "What-If & P90 Procurement (expert)",
             "Lifecycle, Accounts & Downloads (expert)"]


def show(fig: go.Figure, key: str, height: int = 420) -> None:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10), template="plotly_white",
                      legend=dict(orientation="h", y=-0.15))
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_df(df: pd.DataFrame, height: int = 420) -> None:
    try:
        st.dataframe(df, width="stretch", height=height, hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True, height=height, hide_index=True)


def markers(fig: go.Figure, when: pd.Timestamp, label: str) -> None:
    fig.add_vline(x=when, line_dash="dash", line_color="grey")
    fig.add_annotation(x=when, y=1.0, yref="paper", text=label, showarrow=False, xanchor="left",
                       font=dict(size=11, color="grey"))


def zoom(fig: go.Figure, *series: pd.Series) -> None:
    """Auto-zoom the x-axis to the first active month of the filtered slice."""
    first = dl.first_active(*series)
    if first is not None:
        fig.update_xaxes(range=[first, dl.MONTHS[-1]])


def pct(x) -> str:
    return "n/a" if x is None or pd.isna(x) else f"{x * 100:.1f}%"


# ----------------------------------------------------------------------------
# Sidebar: shared filters
# ----------------------------------------------------------------------------
def sidebar_filters() -> dict:
    master = dl.load_master()
    train = dl.load_train()
    options = {
        "Product_Family": sorted(master["Product_Family"].dropna().unique()),
        "SKU_ID": sorted(master["SKU_ID"].dropna().unique()),
        "Region": sorted(train["Region"].dropna().unique()),
        "Sales_Channel": sorted(train["Sales_Channel"].dropna().unique()),
        "Customer_Name": sorted(train["Customer_Name"].dropna().unique()),
    }
    st.sidebar.header("Shared filters")
    st.sidebar.caption("Empty = all. Filters apply to every tab. The inventory file has no Sales_Channel or "
                       "Customer_Name, so Tab 7 applies only Product_Family, SKU_ID and Region.")
    return {col: st.sidebar.multiselect(col, options[col], key=f"flt_{col}") for col in dl.FILTER_COLS}


# ----------------------------------------------------------------------------
# Tab 1: Executive overview
# ----------------------------------------------------------------------------
def tab_executive(clean: pd.DataFrame, fc: pd.DataFrame, pred: pd.DataFrame) -> None:
    st.subheader("Executive overview: shipped vs unconstrained demand, and the 19-month forecast")
    act_units = float(clean["units_actual"].sum())
    unc_units = float(clean["units_unc"].sum())
    gap_pct = (unc_units - act_units) / unc_units * 100 if unc_units else 0.0
    trailing = clean[(clean["Date_dt"] >= pd.Timestamp("2025-11-01")) & (clean["Date_dt"] <= dl.HIST_END)]
    fc_units = float(fc["Units_Sold_Forecast"].sum())
    fc_rev = float(fc["est_revenue_usd"].sum())
    priced = fc["est_unit_price_usd"].notna().mean() * 100 if len(fc) else 0.0
    w, b = dl.wape_bias(pred.loc[pred["fold"].eq("fold3"), "y"],
                        pred.loc[pred["fold"].eq("fold3"), dl.MODEL_COLS["LightGBM Blend"][1]]) \
        if len(pred) else (None, None)

    c = st.columns(4)
    c[0].metric("Historical shipped units", f"{act_units:,.0f}")
    c[1].metric("Historical unconstrained demand", f"{unc_units:,.0f}",
                help="Units_Unconstrained: requested units on documented stockout rows")
    c[2].metric("Unconstrained gap (lost demand)", f"{gap_pct:.2f}%")
    c[3].metric("Active SKUs (trailing 12 months)", f"{int(trailing['SKU_ID'].nunique()):,}")
    c = st.columns(4)
    c[0].metric("19-month forecast units", f"{fc_units:,.0f}")
    c[1].metric("19-month forecast revenue (USD)", f"{fc_rev:,.0f}",
                help="Forecast units x latest clean 2026 SKU price (planned launches inherit Replaces_SKU price)")
    c[2].metric("Forecast rows with a price", f"{priced:.1f}%")
    c[3].metric("Blend WAPE / Bias, fold 3 (filtered)", "n/a" if w is None else f"{w:.3f} / {b:+.3f}")

    st.markdown("#### Monthly timeline, 2019-01 to 2028-05")
    metric = st.radio("Show", ["Units", "Revenue (USD)"], horizontal=True, key="exec_metric")
    if metric == "Units":
        act, unc = dl.monthly_sum(clean, "units_actual"), dl.monthly_sum(clean, "units_unc")
        fcs, ylab = dl.monthly_sum(fc, "Units_Sold_Forecast"), "Units"
    else:
        act, unc = dl.monthly_sum(clean, "revenue_actual"), dl.monthly_sum(clean, "revenue_unc")
        fcs, ylab = dl.monthly_sum(fc, "est_revenue_usd"), "USD"
    hist_mask = act.index <= dl.HIST_END
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=act.index[hist_mask], y=act[hist_mask], name="Actual shipped (Units_Clean)",
                             line=dict(color=HIST_COLOR)))
    fig.add_trace(go.Scatter(x=unc.index[hist_mask], y=unc[hist_mask], name="Unconstrained demand",
                             line=dict(color=UNC_COLOR, dash="dot")))
    fig.add_trace(go.Scatter(x=fcs.index[fcs.index >= dl.FCST_START], y=fcs[fcs.index >= dl.FCST_START],
                             name="Forecast (LightGBM blend, 19 months)", line=dict(color=FCST_COLOR)))
    fig.add_vrect(x0=dl.FCST_START, x1=dl.MONTHS[-1], fillcolor="rgba(192,57,43,0.08)", line_width=0, layer="below")
    markers(fig, dl.FCST_START, "forecast starts 2026-11")
    zoom(fig, act, unc)
    fig.update_yaxes(title=ylab)
    show(fig, key="exec_timeline")
    st.caption("Shaded to the right: forecast months. The grey dotted line is above the actual line wherever stockouts "
               "depressed shipments. Months without any rows are left blank, not zero.")

    st.markdown("#### Mix: volume and revenue")
    view = st.radio("Mix basis", ["History", "19-month forecast"], horizontal=True, key="exec_mix")
    cols = st.columns(3)
    for col, dim, key in zip(cols, ["Product_Family", "Region", "Sales_Channel"],
                             ["mix_family", "mix_region", "mix_channel"]):
        if view == "History":
            g = clean.groupby(dim).agg(units=("units_actual", "sum"), revenue=("revenue_actual", "sum"))
        else:
            g = fc.groupby(dim).agg(units=("Units_Sold_Forecast", "sum"), revenue=("est_revenue_usd", "sum"))
        g = g.dropna(how="all")
        if g.empty:
            col.info(f"No data for {dim} under the current filters.")
            continue
        share = (g / g.sum() * 100).reset_index()
        m = share.melt(id_vars=dim, value_vars=["units", "revenue"], var_name="measure", value_name="share_pct")
        m["measure"] = m["measure"].map({"units": "Units share %", "revenue": "Revenue share %"})
        f = px.bar(m, x="share_pct", y=dim, color="measure", orientation="h", barmode="group",
                   color_discrete_sequence=["#1f4e79", "#f5b041"])
        f.update_layout(title=f"By {dim} ({view.lower()})", xaxis_title="% of total", yaxis_title="")
        with col:
            show(f, key=key, height=460)


# ----------------------------------------------------------------------------
# Tab 2: Data health (training)
# ----------------------------------------------------------------------------
def tab_health() -> None:
    st.subheader("Data health: Core cleaning report and Advanced reconciliation")
    st.caption("Read from outputs/cleaning/data_health_report.json (Core) and "
               "outputs/cleaning/advanced_cleaning_report.json (Advanced). Pipeline-wide, so sidebar filters do not apply.")
    h = dl.load_health()
    rows = h["rows"]
    issues = pd.DataFrame(h["issues"])
    fixed = issues[issues["before"] > issues["after"]]
    c = st.columns(4)
    c[0].metric("Raw train rows", f"{rows['train_raw']:,}")
    c[1].metric("Clean train rows (Core)", f"{rows['train_clean']:,}")
    c[2].metric("Duplicate Record_IDs removed", f"{rows['train_raw'] - rows['train_after_dedupe']:,}")
    c[3].metric("Issue checks reduced", f"{len(fixed):,}")

    st.markdown("#### Advanced reconciliation (Advanced Step 1)")
    adv = dl.load_adv_report()
    rc = adv["rows_changed"]
    c = st.columns(4)
    c[0].metric("Rows changed by reconciliation", f"{rc['total']:,}")
    c[1].metric("Units changed", f"{rc['units']:,}")
    c[2].metric("Price changed", f"{rc['price']:,}")
    c[3].metric("Revenue changed", f"{rc['revenue']:,}")
    c = st.columns(2)
    c[0].metric("Remaining revenue mismatch (>0.05)", f"{adv['remaining_revenue_mismatch_gt_0p05']['count']:,}")
    c[1].metric("Blank Units rows: before → after", f"{adv['blank_units']['before']:,} → {adv['blank_units']['after']:,}",
                help="Blank Units are not zero. Recovered rows came from inventory or revenue; the rest stay blank.")
    rule = pd.Series(adv["rule_counts"], dtype="float64").rename("rows").reset_index().rename(columns={"index": "rule"})
    show_df(rule, height=300)

    st.markdown("#### Before vs after, by issue (Core checks)")
    files = sorted(issues["file"].unique())
    pick = st.selectbox("File", ["All"] + files, key="health_file")
    sub = issues if pick == "All" else issues[issues["file"] == pick]
    chart = sub[(sub["before"] > 0) | (sub["after"] > 0)].copy()
    chart["issue_short"] = chart["issue"].str.slice(0, 70)
    if chart.empty:
        st.info("No issue counts for this file.")
    else:
        long = chart.melt(id_vars=["issue_short"], value_vars=["before", "after"], var_name="stage", value_name="rows")
        f = px.bar(long, x="rows", y="issue_short", color="stage", barmode="group", orientation="h",
                   color_discrete_map={"before": "#95a5a6", "after": "#1f4e79"})
        f.update_layout(yaxis_title="", xaxis_title="rows", title=f"Issue checks ({pick})")
        f.update_yaxes(autorange="reversed")
        show(f, key="health_bars", height=max(380, 38 * len(chart) + 120))
    show_df(sub[["file", "issue", "before", "after", "action"]], height=380)


# ----------------------------------------------------------------------------
# Tab 3: Demand explorer (training)
# ----------------------------------------------------------------------------
def tab_explorer(tr: pd.DataFrame, clean: pd.DataFrame) -> None:
    st.subheader("Demand explorer: drill-down from Product_Family to Customer_Name")
    master = dl.load_master().set_index("SKU_ID")
    c1, c2, c3, c4 = st.columns(4)
    fam = c1.selectbox("Product_Family", ["All"] + sorted(clean["Product_Family"].dropna().unique()), key="ex_fam")
    d = clean if fam == "All" else clean[clean["Product_Family"] == fam]
    sku = c2.selectbox("SKU_ID", ["All"] + sorted(d["SKU_ID"].dropna().unique()), key="ex_sku")
    d = d if sku == "All" else d[d["SKU_ID"] == sku]
    reg = c3.selectbox("Region", ["All"] + sorted(d["Region"].dropna().unique()), key="ex_reg")
    d = d if reg == "All" else d[d["Region"] == reg]
    cust = c4.selectbox("Customer_Name", ["All"] + sorted(d["Customer_Name"].dropna().unique()), key="ex_cust")
    d = d if cust == "All" else d[d["Customer_Name"] == cust]
    if d.empty:
        st.info("No clean rows for this selection.")
        return

    if sku != "All":
        m = master.loc[sku]
        b = st.columns(4)
        b[0].metric("Lifecycle_Status", str(m["Lifecycle_Status"]))
        b[1].metric("Powertrain_Application", str(m["Powertrain_Application"]))
        b[2].metric("Launch month", str(m["Launch_Month"]))
        b[3].metric("EOL month", str(m["EOL_Month"]) if m["EOL_Month"] else "open-ended")

    act = dl.monthly_sum(d, "units_actual")
    unc = dl.monthly_sum(d, "units_unc")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=act.index, y=act.values, name="Actual shipped (Units_Clean)",
                             line=dict(color=HIST_COLOR)))
    fig.add_trace(go.Scatter(x=unc.index, y=unc.values, name="Unconstrained demand",
                             line=dict(color=UNC_COLOR, dash="dot")))
    if sku != "All":
        for col, label in [("Launch_Month", "Launch"), ("EOL_Month", "EOL")]:
            val = master.loc[sku, col]
            if isinstance(val, str) and val:
                x = pd.Timestamp(val + "-01")
                if dl.MONTHS[0] <= x <= dl.MONTHS[-1]:
                    fig.add_vline(x=x, line_dash="dot", line_color="#c0392b" if label == "EOL" else "#1e8449")
                    fig.add_annotation(x=x, y=1.0, yref="paper", text=label, showarrow=False, xanchor="left")
    zoom(fig, act, unc)
    fig.update_layout(title="Monthly demand: actual shipped vs unconstrained")
    fig.update_yaxes(title="Units")
    show(fig, key="ex_ts")

    left, right = st.columns(2)
    season = d.groupby(d["Date_dt"].dt.month)["units_actual"].mean().reindex(range(1, 13))
    f1 = go.Figure(go.Bar(x=MONTH_NAMES, y=season.values, marker_color=HIST_COLOR))
    f1.update_layout(title="Seasonality: average Units per row, by calendar month", yaxis_title="units")
    with left:
        show(f1, key="ex_season", height=360)
    with right:
        by = st.radio("Zero-order share by", ["Product_Family", "SKU_ID", "Region"], horizontal=True, key="ex_zero_by")
        base = clean.assign(zero=clean["is_zero_order"].astype(int))
        z = base.groupby(by).agg(rows=("zero", "size"), zero_rows=("zero", "sum"))
        z = z[z["rows"] >= 50].assign(zero_share_pct=lambda x: x["zero_rows"] / x["rows"] * 100)
        z = z.sort_values("zero_share_pct", ascending=False).head(30).reset_index()
        f2 = px.bar(z, x="zero_share_pct", y=by, orientation="h", color_discrete_sequence=[HIST_COLOR])
        f2.update_layout(title="% zero orders (top 30, min 50 rows)", xaxis_title="% zero orders", yaxis_title="")
        f2.update_yaxes(autorange="reversed")
        show(f2, key="ex_zero", height=360)


# ----------------------------------------------------------------------------
# Tab 4: Anomaly monitor (training)
# ----------------------------------------------------------------------------
def tab_anomalies(tr: pd.DataFrame, reg: pd.DataFrame) -> None:
    st.subheader("Anomaly monitor: flagged points on training data (Advanced register)")
    c1, c2 = st.columns(2)
    sku_f = c1.selectbox("Focus SKU_ID (optional, for per-row view)", ["None"] + sorted(tr["SKU_ID"].unique()),
                         key="an_sku")
    reg_f = c2.selectbox("Focus Region (optional)", ["None"] + sorted(tr["Region"].dropna().unique()), key="an_reg")
    if sku_f != "None" and reg_f != "None":
        rows = tr[(tr["SKU_ID"] == sku_f) & (tr["Region"] == reg_f)].sort_values("Date_dt")
        r = reg[(reg["SKU_ID"] == sku_f) & (reg["Region"] == reg_f)]
        fig = go.Figure(go.Scatter(x=rows["Date_dt"], y=rows["units_actual"], mode="lines+markers",
                                   name="Units (clean rows)", line=dict(color="#aab7b8"), marker=dict(size=4)))
        for cat, g in r.groupby("anomaly_category"):
            fig.add_trace(go.Scatter(x=g["Date_dt"], y=g["Units_Sold"].fillna(0), mode="markers", name=cat,
                                     marker=dict(color=COLORS.get(cat, "#555"), size=9), text=g["anomaly_type"],
                                     hovertemplate="%{text}<br>%{x|%Y-%m}: %{y}<extra></extra>"))
        fig.update_layout(title=f"{sku_f} · {reg_f}: units with flagged points (blank units plotted at 0)")
        fig.update_yaxes(title="Units")
        show(fig, key="an_series", height=420)
    else:
        ts = dl.monthly_sum(tr[tr["is_clean"]], "units_actual")
        counts = (reg.groupby(["Date_dt", "anomaly_category"]).size().unstack(fill_value=0)
                  .reindex(dl.MONTHS, fill_value=0))
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.06,
                            subplot_titles=("Monthly shipped units (clean rows)", "Flagged rows per month, by category"))
        fig.add_trace(go.Scatter(x=ts.index, y=ts.values, name="Monthly units", line=dict(color=HIST_COLOR)), row=1, col=1)
        for cat in CATEGORIES:
            if cat in counts.columns:
                fig.add_trace(go.Bar(x=counts.index, y=counts[cat], name=cat, marker_color=COLORS[cat]), row=2, col=1)
        fig.update_layout(barmode="stack")
        show(fig, key="an_agg", height=560)
        st.caption("Pick a focus SKU_ID and Region above to see individual flagged rows.")

    st.markdown("#### Flagged anomalies")
    cats = st.multiselect("Categories", CATEGORIES, default=CATEGORIES, key="an_cats")
    table = reg[reg["anomaly_category"].isin(cats)]
    st.caption(f"{len(table):,} flagged rows match the filters (showing up to 5,000). Register rows added in Advanced "
               f"Step 2 cover holiday, structural break, early-buying and stockout flags.")
    cols = ["Date", "SKU_ID", "Region", "Units_Sold", "anomaly_category", "anomaly_type", "reason",
            "recommended_action", "evidence_event_id"]
    show_df(table[cols].head(5000), height=420)
    summ = table.groupby(["anomaly_category", "anomaly_type"]).size().reset_index(name="rows")
    if summ.empty:
        st.info("No anomalies for these filters.")
    else:
        f = px.bar(summ.sort_values("rows"), x="rows", y="anomaly_type", color="anomaly_category",
                   orientation="h", color_discrete_map=COLORS)
        f.update_layout(yaxis_title="", xaxis_title="rows", title="Counts by category and type")
        show(f, key="an_summary", height=max(360, 30 * len(summ) + 120))


# ----------------------------------------------------------------------------
# Tab 5: Forecast & accuracy (prediction)
# ----------------------------------------------------------------------------
def tab_forecast(clean: pd.DataFrame, fc: pd.DataFrame, pred: pd.DataFrame, filters: dict) -> None:
    st.subheader("Forecast & accuracy: rolling-origin backtest and 19-month forecast")
    qm, hr = dl.load_quantile_metrics(), dl.load_hierarchy()
    k = st.columns(3)
    k[0].metric("Fold-3 P10–P90 coverage", pct(qm["fold3"]["coverage_P10_P90"]["all_rows"]),
                help="Share of fold-3 actuals inside the P10–P90 band (expert_quantile_metrics.json)")
    k[1].metric("Hierarchy reconciliation discrepancy", f"{max(hr['max_abs_discrepancy_by_level'].values()):.2f}",
                help="Largest bottom-up discrepancy across all levels (hierarchy_reconciliation.json)")
    k[2].metric("Fold-3 P50 WAPE", pct(qm["fold3"]["P50_WAPE"]))
    met = dl.load_backtest_metrics()
    fold_choice = st.radio("Backtest fold", list(dl.FOLD_LABELS) + ["3-Fold Mean"], horizontal=True, key="fc_fold")
    mean_mode = fold_choice == "3-Fold Mean"
    fold_key = None if mean_mode else dl.FOLD_LABELS[fold_choice]
    pred_sel = pred if mean_mode else pred[pred["fold"] == fold_key]
    if pred_sel.empty:
      st.info("No backtest rows for these filters. Try a broader selection.")
      return
    # ---- saved backtest table (unfiltered, from the metrics JSON)
    rows = []
    for name, (key, _) in dl.MODEL_COLS.items():
        t = met["table"][key]
        f = t["folds"]
        if mean_mode:
            rows.append({"model": name, "WAPE %": round(t["mean_WAPE"] * 100, 2), "Bias %": round(t["mean_Bias"] * 100, 2),
                         "Fold 1 WAPE %": round(f["fold1"]["WAPE"] * 100, 2), "Fold 2 WAPE %": round(f["fold2"]["WAPE"] * 100, 2),
                         "Fold 3 WAPE %": round(f["fold3"]["WAPE"] * 100, 2)})
        else:
            rows.append({"model": name, "WAPE %": round(f[fold_key]["WAPE"] * 100, 2),
                         "Bias %": round(f[fold_key]["Bias"] * 100, 2),
                         "Fold 1 WAPE %": round(f["fold1"]["WAPE"] * 100, 2), "Fold 2 WAPE %": round(f["fold2"]["WAPE"] * 100, 2),
                         "Fold 3 WAPE %": round(f["fold3"]["WAPE"] * 100, 2)})
    st.markdown("#### 3-fold rolling-origin comparison (saved, unfiltered)")
    st.caption("Target: Units_Unconstrained, Rule 5 applied. Source: outputs/models/advanced_backtest_metrics.json. "
               "Compare against the Core baseline in outputs/models/core_backtest_metrics.json.")
    show_df(pd.DataFrame(rows), height=300)

    # ---- recomputed on current filters
    st.markdown("#### Recomputed on the current filters")
    tbl = dl.accuracy_table(pred_sel)
    show_df(tbl.assign(WAPE=lambda x: (x["WAPE"] * 100).round(2), Bias=lambda x: (x["Bias"] * 100).round(2))
            .rename(columns={"WAPE": "WAPE %", "Bias": "Bias %"})[["model", "WAPE %", "Bias %", "rows", "actual_units"]],
            height=300)
    if pred_sel.empty:
        st.info("No backtest rows for the current filters.")

    sel_model = st.selectbox("Model for breakdowns and timeline", list(dl.MODEL_COLS), index=6, key="fc_model")
    col = dl.MODEL_COLS[sel_model][1]
    st.markdown(f"#### Breakdowns: {sel_model} ({'3-fold pooled' if mean_mode else fold_choice})")
    dims = [("Product_Family", "fam"), ("Region", "reg"), ("intermittency_class", "cls"), ("horizon", "hor")]
    for i in range(0, len(dims), 2):
        cc = st.columns(2)
        for k, (dim, key) in enumerate(dims[i:i + 2]):
            g = pred_sel.groupby(dim, observed=True).apply(
                lambda x: pd.Series({"WAPE": dl.wape_bias(x["y"], x[col])[0],
                                     "Bias": dl.wape_bias(x["y"], x[col])[1]}), include_groups=False).reset_index()
            if dim == "horizon":
                g = g.sort_values("horizon")
                g["horizon"] = g["horizon"].astype(int)
                f = px.line(g, x="horizon", y=["WAPE", "Bias"], markers=True, title="WAPE and Bias by horizon (months ahead)")
                f.update_xaxes(dtick=1)
            else:
                f = px.bar(g, x=dim, y=["WAPE", "Bias"], barmode="group", title=f"WAPE and Bias by {dim}")
            with cc[k]:
                show(f, key=f"fc_bd_{key}", height=380)

    st.markdown("#### Top 15 feature importances (LightGBM gain)")
    obj = st.radio("Objective", ["regression_l1 (L1)", "tweedie (TW)"], horizontal=True, key="fc_imp")
    imp = pd.DataFrame(met["top25_gain"]["L1" if obj.startswith("regression") else "TW"]).head(15)
    f = px.bar(imp.sort_values("gain_share"), x="gain_share", y="feature", orientation="h",
               title=f"Top 15 features by gain share ({obj})", color_discrete_sequence=[HIST_COLOR])
    f.update_layout(xaxis_title="share of total gain", yaxis_title="")
    show(f, key="fc_imp_chart", height=460)

    # ---- timeline
    st.markdown("#### Timeline: actual, backtest and forecast")
    act = dl.monthly_sum(clean, "units_actual")
    if mean_mode:
        per = pred.groupby(["Date_dt", "fold"])[col].sum().unstack("fold")
        bt = per.mean(axis=1).reindex(dl.MONTHS)
    else:
        bt = pred_sel.groupby("Date_dt")[col].sum().reindex(dl.MONTHS)
    fcs = dl.monthly_sum(fc, "Units_Sold_Forecast")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=act.index[act.index <= dl.HIST_END], y=act[act.index <= dl.HIST_END],
                             name="Actual shipped (clean)", line=dict(color=HIST_COLOR)))
    bt_s = bt[(bt.index >= dl.BT_START) & (bt.index <= dl.HIST_END)]
    fig.add_trace(go.Scatter(x=bt_s.index, y=bt_s.values, name=f"Backtest ({sel_model})",
                             line=dict(color=BT_COLOR, dash="dot")))
    fig.add_trace(go.Scatter(x=fcs.index[fcs.index >= dl.FCST_START], y=fcs[fcs.index >= dl.FCST_START],
                             name="Forecast (19 months)", line=dict(color=FCST_COLOR)))
    ex = dl.apply_filters(dl.load_expert(), filters)
    if len(ex):
        bands = ex.groupby("Date_dt")[["P10", "P50", "P90"]].sum().reindex(dl.MONTHS)
        bands = bands[bands.index >= dl.FCST_START]
        fig.add_trace(go.Scatter(x=bands.index, y=bands["P90"], line=dict(width=0), showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=bands.index, y=bands["P10"], fill="tonexty", fillcolor="rgba(192,57,43,0.15)",
                                 line=dict(width=0), name="P10–P90 band (Expert)"))
        fig.add_trace(go.Scatter(x=bands.index, y=bands["P50"], line=dict(color="#e67e22", dash="dash"),
                                 name="P50 (Expert)"))
    fig.add_vrect(x0=dl.BT_START, x1=dl.HIST_END, fillcolor="rgba(125,60,152,0.07)", line_width=0, layer="below")
    fig.add_vrect(x0=dl.FCST_START, x1=dl.MONTHS[-1], fillcolor="rgba(192,57,43,0.08)", line_width=0, layer="below")
    markers(fig, dl.BT_START, "backtest 2024-04..2026-10")
    markers(fig, dl.FCST_START, "forecast 2026-11..2028-05")
    zoom(fig, act, bt, fcs)
    fig.update_yaxes(title="Units")
    show(fig, key="fc_timeline", height=460)


# ----------------------------------------------------------------------------
# Tab 6: Macro lead/lag heatmap (optional view)
# ----------------------------------------------------------------------------
def tab_macro(filters: dict) -> None:
    st.subheader("Macro lead/lag: which indicators lead demand, and by how many months")
    mat = dl.load_macro_matrix()
    summ = dl.load_macro_summary()
    mat = mat.copy()
    mat["q"] = np.nan
    ok = mat["bh_q_pearson"].notna()
    mat.loc[ok, "q"] = mat.loc[ok, "bh_q_pearson"]

    c1, c2 = st.columns(2)
    metric = c1.radio("Metric", ["yoy_pct", "level"], horizontal=True, key="mac_metric",
                      format_func=lambda x: "YoY % change" if x == "yoy_pct" else "Level")
    lag_choice = c2.selectbox("Lag", ["Best leading lag (>= 1)"] + [f"lag {i}" for i in range(7)], key="mac_lag")
    fams = filters.get("Product_Family") or sorted(mat["Product_Family"].unique())
    sub = mat[(mat["metric_type"] == metric) & mat["Product_Family"].isin(fams)]
    inds = list(dict.fromkeys(sub["Indicator"]))
    fams_order = [f for f in sorted(mat["Product_Family"].unique()) if f in fams]

    z, text = [], []
    for f in fams_order:
        zr, tr_ = [], []
        for ind in inds:
            cell = sub[(sub["Product_Family"] == f) & (sub["Indicator"] == ind)]
            if lag_choice.startswith("Best"):
                cand = cell[(cell["lag_months"] >= 1) & cell["pearson_r"].notna()]
                if cand.empty:
                    zr.append(np.nan); tr_.append(""); continue
                best = cand.loc[cand["pearson_r"].abs().idxmax()]
                r, lag = float(best["pearson_r"]), int(best["lag_months"])
                star = "*" if best["bh_q_pearson"] < 0.05 else ""
                zr.append(r); tr_.append(f"{r:+.2f}{star}<br>lag {lag}")
            else:
                L = int(lag_choice.split()[1])
                one = cell[cell["lag_months"] == L]
                if one.empty or pd.isna(one["pearson_r"].iloc[0]):
                    zr.append(np.nan); tr_.append(""); continue
                r = float(one["pearson_r"].iloc[0])
                star = "*" if one["bh_q_pearson"].iloc[0] < 0.05 else ""
                zr.append(r); tr_.append(f"{r:+.2f}{star}")
        z.append(zr); text.append(tr_)
    fig = go.Figure(go.Heatmap(z=z, x=inds, y=fams_order, zmin=-1, zmax=1, colorscale="RdBu", reversescale=True,
                               text=text, texttemplate="%{text}", textfont=dict(size=11),
                               colorbar=dict(title="Pearson r")))
    fig.update_layout(title=f"Pearson r of macro(t - lag) vs family demand(t), {('YoY %' if metric == 'yoy_pct' else 'level')}")
    fig.update_yaxes(autorange="reversed")
    show(fig, key="mac_heat", height=460)
    st.caption(f"* = Benjamini-Hochberg q < 0.05 across all {len(mat):,} tests in the matrix. Levels and YoY changes are computed on "
               "trending series, so both can be inflated by shared shocks (2020-2022) and autocorrelation. "
               "Treat them as hypotheses, not drivers. Grid family filter follows the sidebar.")
    pv = summ["best_lead_by_family"]
    st.markdown("**Best leading indicator per family (lag >= 1, by |r|, overall):**")
    best_rows = [{"Product_Family": f, "Indicator": v["overall"]["indicator"], "lag": v["overall"]["lag_months"],
                  "metric": v["overall"]["metric_type"], "r": v["overall"]["pearson_r"], "p": v["overall"]["p_value"]}
                 for f, v in pv.items() if "overall" in v and f in fams_order]
    show_df(pd.DataFrame(best_rows), height=280)

    st.markdown("#### EV vs ICE demand shift")
    trains = dl.load_train()
    clean = trains[trains["is_clean"] & trains["units_unc"].notna() & trains["units_unc"].gt(0)]
    clean = dl.apply_filters(clean, filters)
    master = dl.load_master().set_index("SKU_ID")
    clean = clean.assign(app=clean["SKU_ID"].map(master["Powertrain_Application"]))
    avg = clean.groupby(["app", "Date_dt"])["units_unc"].mean().unstack("app").reindex(dl.MONTHS)
    macro = dl.load_macro_clean().set_index("Date_dt")["EV_Adoption_Index"].reindex(dl.MONTHS)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    for app, colr in [("EV", "#1e8449"), ("ICE", "#7d3c98"), ("Universal", "#7f8c8d")]:
        if app in avg.columns:
            fig.add_trace(go.Scatter(x=avg.index, y=avg[app], name=f"{app} avg units per active row",
                                     line=dict(color=colr)), secondary_y=False)
    fig.add_trace(go.Scatter(x=macro.index, y=macro.values, name="EV_Adoption_Index",
                             line=dict(color="#c0392b", dash="dot")), secondary_y=True)
    markers(fig, dl.HIST_END, "history ends 2026-10")
    fig.update_yaxes(title_text="Avg units per active row", secondary_y=False)
    fig.update_yaxes(title_text="EV_Adoption_Index", secondary_y=True)
    fig.update_layout(title="Average demand by Powertrain_Application vs EV adoption (history)")
    show(fig, key="mac_ev", height=440)
    evs = summ["ev_adoption_vs_demand"]
    cols = st.columns(3)
    for col, app in zip(cols, ["EV", "ICE", "Universal"]):
        b = evs[app]
        col.metric(f"{app}: trend vs EV index", f"{b['avg_units_trend_per_year']:+.2f} units/yr",
                   help=f"Level r = {b.get('level', {}).get('pearson_r', float('nan')):+.3f}; "
                        f"YoY r = {b.get('yoy_pct', {}).get('pearson_r', float('nan')):+.3f}")
    st.caption("Level correlations between two trending series are not evidence of causation. Use the YoY r "
               "and the trend slopes as the more careful signals.")


# ----------------------------------------------------------------------------
# Tab 7: Stockouts & lost sales (optional view)
# ----------------------------------------------------------------------------
def tab_stockouts(filters: dict) -> None:
    st.subheader("Stockouts & lost sales: requested vs shipped, and where the gap comes from")
    inv_f = {k: filters[k] for k in ["Product_Family", "SKU_ID", "Region"]}
    inv = dl.apply_filters(dl.load_inventory(), inv_f)
    if inv.empty:
        st.info("No inventory records for these filters.")
        return
    req, shp = float(inv["Requested_Units"].sum()), float(inv["Shipped_Units"].sum())
    lost, back = float(inv["Lost_Units"].sum()), float(inv["Backordered_Units"].sum())
    stock_months = int((inv["Lost_Units"] > 0).sum())
    fill = shp / req * 100 if req else float("nan")
    lost_rev = float(inv["lost_revenue_usd"].sum())

    c = st.columns(5)
    c[0].metric("Total stockout months", f"{stock_months:,}",
                help="Inventory rows with Lost_Units > 0 (one row per SKU, Region and month)")
    c[1].metric("Total lost units", f"{lost:,.0f}")
    c[2].metric("Total backordered units", f"{back:,.0f}")
    c[3].metric("Average fill rate", f"{fill:.1f}%", help="Weighted: sum(Shipped) / sum(Requested)")
    c[4].metric("Estimated lost revenue (USD)", f"{lost_rev:,.0f}",
                help="Lost_Units x True_Unit_Price_USD (SKU price table fallback where the row has no train match)")
    st.caption(f"Requested + Carried_In = Shipped + Lost + Backordered on every row. Price source: "
               f"{inv['price_source'].value_counts().to_dict()}. Lost_Units here are inventory-file values and "
               f"differ from the Requested-minus-Units_Sold gap on documented stockouts in the training data.")

    st.markdown("#### Monthly requested vs shipped, with lost-demand gap")
    t = inv.groupby("Date_dt")[["Requested_Units", "Shipped_Units"]].sum().reindex(dl.MONTHS)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=t.index, y=t["Requested_Units"], name="Requested (unconstrained)",
                             line=dict(color=UNC_COLOR, dash="dot")))
    fig.add_trace(go.Scatter(x=t.index, y=t["Shipped_Units"], name="Shipped", line=dict(color=HIST_COLOR),
                             fill="tonexty", fillcolor="rgba(192,57,43,0.18)"))
    zoom(fig, t["Requested_Units"], t["Shipped_Units"])
    fig.update_layout(title="Shaded area = requested units not shipped (lost + backordered)")
    fig.update_yaxes(title="Units")
    show(fig, key="so_timeline", height=420)

    left, right = st.columns(2)
    by_reason = inv.groupby("Reason")["Lost_Units"].sum().sort_values().reset_index()
    with left:
        f = px.bar(by_reason, x="Lost_Units", y="Reason", orientation="h", title="Lost units by reason",
                   color_discrete_sequence=[FCST_COLOR])
        f.update_layout(yaxis_title="", xaxis_title="lost units")
        show(f, key="so_reason", height=360)
    with right:
        by_dim = st.radio("Break down by", ["Product_Family", "Region"], horizontal=True, key="so_dim")
        g = inv.groupby(by_dim)["Lost_Units"].sum().sort_values().reset_index()
        f = px.bar(g, x="Lost_Units", y=by_dim, orientation="h", title=f"Lost units by {by_dim}",
                   color_discrete_sequence=[HIST_COLOR])
        f.update_layout(yaxis_title="", xaxis_title="lost units")
        show(f, key="so_dim_chart", height=360)


# ----------------------------------------------------------------------------
# Tab 8: What-if simulator and P90 procurement plan (expert)
# ----------------------------------------------------------------------------
def procurement_by_sku(e: pd.DataFrame) -> pd.DataFrame:
    g = e.groupby(["Product_Family", "SKU_ID"], as_index=False).agg(
        P50_base_units=("P50", "sum"), P90_high_service_units=("P90", "sum"))
    g["safety_stock_buffer_units"] = g["P90_high_service_units"] - g["P50_base_units"]
    return g.sort_values("safety_stock_buffer_units", ascending=False).reset_index(drop=True)


def tab_whatif(filters: dict) -> None:
    st.subheader("What-if simulator and P90 procurement plan (Expert forecast)")
    el = dl.pmi_elasticity()
    e = dl.apply_filters(dl.load_expert(), filters)
    if e.empty:
        st.info("No expert forecast rows for these filters.")
        return
    shift = st.slider("PMI what-if shift (index points)", min_value=-5, max_value=5, value=-3, step=1, key="wi_shift")
    base_pmi = el["pmi_forecast_mean"]
    e = e.assign(elasticity=e["Product_Family"].map(el["elasticity"]).fillna(0.0))
    mult = np.clip(1 + shift / base_pmi, 0, None) ** e["elasticity"]
    e = e.assign(scen_units=np.rint(e["Units_Sold_Forecast"] * mult))
    e = e.assign(scen_revenue=e["scen_units"] * e["True_Unit_Price_USD"])
    bu, su = float(e["Units_Sold_Forecast"].sum()), float(e["scen_units"].sum())
    br, sr = float(e["est_revenue_usd"].sum()), float(e["scen_revenue"].sum())
    c = st.columns(4)
    c[0].metric("Baseline units (19 months)", f"{bu:,.0f}")
    c[1].metric("Scenario units", f"{su:,.0f}", delta=f"{(su - bu) / bu * 100:+.2f}%" if bu else None)
    c[2].metric("Baseline revenue (USD)", f"{br:,.0f}")
    c[3].metric("Scenario revenue (USD)", f"{sr:,.0f}", delta=f"{(sr - br) / br * 100:+.2f}%" if br else None)
    st.caption(f"Scenario demand = baseline × (1 + shift ÷ mean forecast PMI)^elasticity. Mean forecast PMI "
               f"{base_pmi:.2f}; elasticities are per-family log-log slopes on history (see the table below). "
               "Trending series inflate these slopes, so read the scenario as directional.")
    m = e.groupby("Date_dt")[["Units_Sold_Forecast", "scen_units"]].sum()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=m.index, y=m["Units_Sold_Forecast"], name="Baseline (Expert blend)",
                             line=dict(color=HIST_COLOR)))
    fig.add_trace(go.Scatter(x=m.index, y=m["scen_units"], name=f"Scenario (PMI {shift:+d})",
                             line=dict(color=FCST_COLOR, dash="dot")))
    fig.update_yaxes(title="Units")
    show(fig, key="wi_monthly", height=360)
    fam = e.groupby("Product_Family").agg(baseline_units=("Units_Sold_Forecast", "sum"),
                                          scenario_units=("scen_units", "sum"),
                                          elasticity=("elasticity", "first")).reset_index()
    fam["delta_pct"] = (fam["scenario_units"] - fam["baseline_units"]) / fam["baseline_units"] * 100
    show_df(fam.round({"elasticity": 3, "delta_pct": 2}), height=260)

    st.markdown("#### P90 procurement plan (P50 base, P90 high-service, safety buffer = P90 − P50)")
    f_tab = procurement_by_sku(e).groupby("Product_Family", as_index=False)[
        ["P50_base_units", "P90_high_service_units", "safety_stock_buffer_units"]].sum()
    f_tab = f_tab.sort_values("safety_stock_buffer_units", ascending=False)
    show_df(f_tab.round(0), height=260)
    fbar = go.Figure()
    fbar.add_trace(go.Bar(x=f_tab["Product_Family"], y=f_tab["P50_base_units"], name="P50 (Base)", marker_color=HIST_COLOR))
    fbar.add_trace(go.Bar(x=f_tab["Product_Family"], y=f_tab["safety_stock_buffer_units"],
                          name="Safety buffer (P90 − P50)", marker_color="#f5b041"))
    fbar.update_layout(barmode="stack", title="Base units and safety buffer by Product_Family (19-month horizon)")
    show(fbar, key="wi_fam_bar", height=380)
    top = procurement_by_sku(e).head(15)
    tbar = px.bar(top.sort_values("safety_stock_buffer_units"), x="safety_stock_buffer_units", y="SKU_ID",
                  orientation="h", title="Top 15 SKUs by safety buffer (P90 − P50)", color_discrete_sequence=["#f5b041"])
    tbar.update_layout(yaxis_title="", xaxis_title="units")
    show(tbar, key="wi_sku_bar", height=420)
    st.caption("Quantile sums are additive bands, not calibrated aggregate intervals (see hierarchy_reconciliation.json).")
    el_df = pd.DataFrame({"Product_Family": list(el["elasticity"]), "PMI elasticity": list(el["elasticity"].values()),
                          "correlation r": [el["r"][f] for f in el["elasticity"]],
                          "history months": [el["n"][f] for f in el["elasticity"]]})
    st.markdown("**PMI elasticity by family (from history)**")
    show_df(el_df.round(3), height=260)


# ----------------------------------------------------------------------------
# Tab 9: Lifecycle, accounts and downloads (expert)
# ----------------------------------------------------------------------------
def tab_lifecycle(filters: dict) -> None:
    st.subheader("Lifecycle, account changes and data downloads")
    st.caption("Lifecycle and account panels show all SKUs and ignore the sidebar. Downloads respect the sidebar filters.")
    master = dl.load_master().set_index("SKU_ID")
    tr, ex = dl.load_train(), dl.load_expert()

    st.markdown("#### Planned launches vs the SKUs they replace")
    cols = st.columns(3)
    for col, new in zip(cols, ["PMP-020", "PTC-029", "THM-012"]):
        old = master.loc[new, "Replaces_SKU"]
        h_old = dl.monthly_sum(tr[tr["SKU_ID"] == old], "units_unc")
        f_old = dl.monthly_sum(ex[ex["SKU_ID"] == old], "Units_Sold_Forecast")
        f_new = dl.monthly_sum(ex[ex["SKU_ID"] == new], "Units_Sold_Forecast")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=h_old.index, y=h_old.values, name=f"{old} history", line=dict(color=HIST_COLOR)))
        fig.add_trace(go.Scatter(x=f_old.index, y=f_old.values, name=f"{old} forecast", line=dict(color=HIST_COLOR, dash="dot")))
        fig.add_trace(go.Scatter(x=f_new.index, y=f_new.values, name=f"{new} forecast (planned)", line=dict(color="#1e8449")))
        eol = master.loc[old, "EOL_Month"]
        launch = master.loc[new, "Launch_Month"]
        if isinstance(launch, str):
            fig.add_vline(x=pd.Timestamp(launch + "-01"), line_dash="dot", line_color="#1e8449")
        if isinstance(eol, str):
            fig.add_vline(x=pd.Timestamp(eol + "-01"), line_dash="dot", line_color=FCST_COLOR)
        fig.update_layout(title=f"{new} (launch) vs {old} (replaced)", height=340)
        fig.update_yaxes(title="Units")
        with col:
            show(fig, key=f"lc_{new}", height=340)

    st.markdown("#### EOL-announced SKUs dropping to zero")
    eol_skus = master.index[master["Lifecycle_Status"].eq("EOL Announced")].tolist()
    fe = go.Figure()
    for s in eol_skus:
        series = dl.monthly_sum(ex[ex["SKU_ID"] == s], "Units_Sold_Forecast")
        fe.add_trace(go.Scatter(x=series.index, y=series.values, name=s))
    fe.update_layout(title="Expert forecast units for EOL-announced SKUs (zero after EOL)")
    fe.update_yaxes(title="Units")
    show(fe, key="lc_eol", height=340)

    st.markdown("#### EV / ICE / Universal share trajectory (2019–2028)")
    shares = pd.DataFrame(dl.load_lag_ev()["ev_ice_universal_share"])
    order = shares["period"].drop_duplicates().tolist()
    fs_ = go.Figure()
    for app in ["EV", "ICE", "Universal"]:
        s = shares[shares["app"] == app].set_index("period").reindex(order)
        fs_.add_trace(go.Scatter(x=order, y=s["share_units_pct"], name=f"{app} share of units (%)", mode="lines+markers"))
    fs_.update_layout(title="Share of total units by Powertrain_Application")
    fs_.update_yaxes(title="% of units")
    show(fs_, key="lc_ev", height=380)

    st.markdown("#### Expert account and cycle changes")
    ac = dl.load_account_cycles()
    c = st.columns(4)
    cnt = ac["counts"]
    c[0].metric("Lost / dormant series", f"{cnt['lost_or_dormant']:,}")
    c[1].metric("Ordering-cycle changes", f"{cnt['cycle_changed']:,}", help=f"of {cnt['cycle_tested']:,} tested series")
    c[2].metric("Customer switches (within train)", f"{cnt['customer_switch_within_train']:,}")
    c[3].metric("Customer switches (train → test)", f"{cnt['customer_switch_train_to_test']:,}")
    st.markdown("**Lost / dormant accounts**")
    show_df(pd.DataFrame(ac["lost_or_dormant"]), height=260)
    st.markdown("**Ordering-cycle changes (Rule 6)**")
    show_df(pd.DataFrame(ac["cycle_changes"]).round(2), height=300)
    st.markdown("**Customer switches**")
    show_df(dl.load_customer_switches(), height=300)
    st.markdown("**Master vs transactions**")
    st.json(ac["master_vs_transactions"])

    st.markdown("#### Lag stability (Early vs Recent)")
    lag = dl.load_lag_ev()
    v = lag["verdict"]
    st.metric("Lag-stability verdict", v["label"],
              help=f"{v['same_indicator']} / {v['pairs']} same indicator; {v['same_lag']} same lag; {v['same_sign']} same sign")
    rows = []
    for f, vals in lag["best_by_family_and_regime"]["Early_2019_2022"].items():
        for metric in ["yoy_pct", "level"]:
            e_ = vals.get(metric)
            r_ = lag["best_by_family_and_regime"]["Recent_2023_2026"][f].get(metric)
            if e_ and r_:
                rows.append({"Product_Family": f, "metric": metric,
                             "Early best": f"{e_['indicator']} L{e_['lag_months']} r={e_['pearson_r']:+.2f}",
                             "Recent best": f"{r_['indicator']} L{r_['lag_months']} r={r_['pearson_r']:+.2f}"})
    show_df(pd.DataFrame(rows), height=340)

    st.markdown("#### Data downloads")
    filt = dl.apply_filters(ex, filters)
    d1, d2, d3, d4 = st.columns(4)
    with open(OUT / "submission_final.csv", "rb") as fh:
        d1.download_button("submission_final.csv", fh.read(), file_name="submission_final.csv", mime="text/csv",
                           key="dl_sub")
    plan = procurement_by_sku(filt)
    d2.download_button("P90 procurement plan (filtered)", plan.to_csv(index=False).encode(),
                       file_name="p90_procurement_plan.csv", mime="text/csv", key="dl_plan")
    with open(OUT / "anomalies" / "anomaly_register_advanced.csv", "rb") as fh:
        d3.download_button("anomaly_register_advanced.csv", fh.read(), file_name="anomaly_register_advanced.csv",
                           mime="text/csv", key="dl_anom")
    with open(OUT / "cleaning" / "advanced_cleaning_report.json", "rb") as fh:
        d4.download_button("advanced_cleaning_report.json", fh.read(), file_name="advanced_cleaning_report.json",
                           mime="application/json", key="dl_clean")


# ----------------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="Celeris Control Tower: Advanced", layout="wide")
    st.title("Celeris Automobili Industrial: Demand Control Tower (Advanced)")
    filters = sidebar_filters()

    tr = dl.apply_filters(dl.load_train(), filters)
    clean = tr[tr["is_clean"]]
    fc = dl.apply_filters(dl.load_forecast(), filters)
    pred = dl.apply_filters(dl.load_predictions(), filters)
    reg = dl.apply_filters(dl.load_register(), filters)

    tabs = st.tabs(TAB_NAMES)
    with tabs[0]:
        tab_executive(clean, fc, pred)
    with tabs[1]:
        tab_health()
    with tabs[2]:
        tab_explorer(tr, clean)
    with tabs[3]:
        tab_anomalies(tr, reg)
    with tabs[4]:
        tab_forecast(clean, fc, pred, filters)
    with tabs[5]:
        tab_macro(filters)
    with tabs[6]:
        tab_stockouts(filters)
    with tabs[7]:
        tab_whatif(filters)
    with tabs[8]:
        tab_lifecycle(filters)


main()
