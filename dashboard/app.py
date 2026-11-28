"""Celeris Automobili Industrial — Demand Forecasting & Planning Control Tower (Core dashboard).

Run from the project root:  streamlit run dashboard/app.py
All numbers come from pipeline outputs via dashboard/data_loader.py.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data_loader as dl  # noqa: E402

CATEGORIES = dl.CATEGORIES
COLORS = {"Data Error": "#c0392b", "Real Business Event": "#2e86c1", "Unexplained Outlier": "#d68910"}
HIST_COLOR, FCST_COLOR, BT_COLOR = "#1f4e79", "#c0392b", "#7d3c98"
MODEL_COLORS = {"Seasonal Naive (SN-12)": "#95a5a6", "Moving Average (MA-6)": "#f5b041", "LightGBM": "#1f4e79"}
MONTH_NAMES = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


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


def add_timeline_markers(fig: go.Figure, divider: pd.Timestamp, label: str) -> None:
    fig.add_vline(x=divider, line_dash="dash", line_color="grey")
    fig.add_annotation(x=divider, y=1.0, yref="paper", text=label, showarrow=False,
                       xanchor="left", font=dict(size=11, color="grey"))


# ----------------------------------------------------------------------------
# Sidebar: shared filters (apply to every tab)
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
    st.sidebar.caption("Empty = all. Filters apply to every tab.")
    filters = {col: st.sidebar.multiselect(col, options[col], key=f"flt_{col}") for col in dl.FILTER_COLS}
    st.sidebar.divider()
    st.sidebar.markdown("**Training-data views:** tabs 2, 3, 4  \n**Prediction views:** tab 5  \n"
                        "**Both:** tab 1")
    return filters


# ----------------------------------------------------------------------------
# Tab 1: Executive overview (both)
# ----------------------------------------------------------------------------
def tab_executive(tr: pd.DataFrame, fc: pd.DataFrame, pred: pd.DataFrame) -> None:
    st.subheader("Executive overview — training history and 19-month forecast")
    clean = tr[tr["is_clean"]]
    hist_units = float(clean["units_core"].sum())
    hist_rev = float(clean["revenue_core"].sum())
    fc_units = float(fc["Units_Sold_Forecast"].sum())
    priced = fc["est_revenue_usd"].notna()
    fc_rev = float(fc.loc[priced, "est_revenue_usd"].sum())
    coverage = (fc.loc[priced, "Units_Sold_Forecast"].sum() / fc_units * 100) if fc_units else 0.0
    trailing = clean[(clean["Date_dt"] >= pd.Timestamp("2025-11-01")) & (clean["Date_dt"] <= dl.HIST_END)]
    active_skus = int(trailing["SKU_ID"].nunique())
    w, b = dl.wape_bias(pred["y"], pred["pred_LGBM"]) if len(pred) else (None, None)

    c = st.columns(3)
    c[0].metric("Total historical units", f"{hist_units:,.0f}")
    c[1].metric("Total historical revenue (USD)", f"{hist_rev:,.0f}")
    c[2].metric("Active SKUs (observed in trailing 12 months)", f"{active_skus:,}")
    c = st.columns(3)
    c[0].metric("19-month forecast units", f"{fc_units:,.0f}")
    c[1].metric("19-month forecast revenue (USD)", f"{fc_rev:,.0f}",
                help="Estimated Revenue using latest clean 2026 SKU price")
    c[2].metric("Core backtest WAPE / Bias (LightGBM)",
                "n/a" if w is None else f"{w:.3f} / {b:+.3f}",
                help="Recomputed on the shared filters from core_backtest_predictions.parquet")
    st.caption(f"Forecast revenue = forecast units × estimated price. Units covered by a price: {coverage:.1f}%. "
               f"Revenue estimate uses: Estimated Revenue using latest clean 2026 SKU price "
               f"(fallback to latest clean price where a SKU has no 2026 price; see the price table in the data loader).")

    st.markdown("#### Monthly timeline, 2019-01 to 2028-05")
    metric = st.radio("Show", ["Units", "Revenue (USD)"], horizontal=True, key="exec_metric")
    if metric == "Units":
        hist = dl.monthly_sum(clean, "units_core")
        fcs = dl.monthly_sum(fc, "Units_Sold_Forecast")
        ylab = "Units"
    else:
        hist = dl.monthly_sum(clean, "revenue_core")
        fcs = dl.monthly_sum(fc, "est_revenue_usd")
        ylab = "USD (forecast = Estimated Revenue using latest clean 2026 SKU price)"
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index[hist.index <= dl.HIST_END], y=hist[hist.index <= dl.HIST_END],
                             name="Historical (clean actuals)", line=dict(color=HIST_COLOR)))
    fig.add_trace(go.Scatter(x=fcs.index[fcs.index >= dl.FCST_START], y=fcs[fcs.index >= dl.FCST_START],
                             name="Forecast (LightGBM, 19 months)", line=dict(color=FCST_COLOR)))
    fig.add_vrect(x0=dl.FCST_START, x1=dl.MONTHS[-1], fillcolor="rgba(192,57,43,0.08)", line_width=0,
                  layer="below")
    add_timeline_markers(fig, dl.FCST_START, "forecast starts 2026-11")
    fig.update_yaxes(title=ylab)
    show(fig, key="exec_timeline")

    st.markdown("#### Mix: volume and revenue")
    view = st.radio("Mix basis", ["History", "19-month forecast"], horizontal=True, key="exec_mix")
    cols = st.columns(3)
    for col, dim, key in zip(cols, ["Product_Family", "Region", "Sales_Channel"],
                             ["mix_family", "mix_region", "mix_channel"]):
        if view == "History":
            g = clean.groupby(dim).agg(units=("units_core", "sum"), revenue=("revenue_core", "sum"))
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
    st.subheader("Data health — cleaning report (training data)")
    st.caption("Read directly from outputs/cleaning/data_health_report.json. Cleaning counts are pipeline-wide, "
               "so the shared sidebar filters do not change this tab.")
    h = dl.load_health()
    rows = h["rows"]
    issues = pd.DataFrame(h["issues"])
    nulls = pd.Series(h["null_counts_after"]["train_core_clean"])
    nulls = nulls[nulls > 0]
    fixed = issues[issues["before"] > issues["after"]]
    c = st.columns(4)
    c[0].metric("Raw train rows", f"{rows['train_raw']:,}")
    c[1].metric("Clean train rows", f"{rows['train_clean']:,}")
    c[2].metric("Duplicate Record_IDs removed", f"{rows['train_raw'] - rows['train_after_dedupe']:,}")
    c[3].metric("Issue checks reduced to fewer rows", f"{len(fixed):,}")
    st.markdown("**Remaining nulls in train_core_clean** (not filled by design: blank Units are not zero)")
    show_df(nulls.rename("null rows").reset_index().rename(columns={"index": "column"}), height=180)

    st.markdown("#### Before vs after, by issue")
    files = sorted(issues["file"].unique())
    pick = st.selectbox("File", ["All"] + files, key="health_file")
    sub = issues if pick == "All" else issues[issues["file"] == pick]
    chart = sub[(sub["before"] > 0) | (sub["after"] > 0)].copy()
    chart["issue_short"] = chart["issue"].str.slice(0, 70)
    if chart.empty:
        st.info("No issue counts for this file.")
    else:
        long = chart.melt(id_vars=["issue_short"], value_vars=["before", "after"], var_name="stage",
                          value_name="rows")
        f = px.bar(long, x="rows", y="issue_short", color="stage", barmode="group", orientation="h",
                   color_discrete_map={"before": "#95a5a6", "after": "#1f4e79"})
        f.update_layout(yaxis_title="", xaxis_title="rows", title=f"Issue checks ({pick})")
        f.update_yaxes(autorange="reversed")
        show(f, key="health_bars", height=max(380, 38 * len(chart) + 120))
    st.markdown("#### Issues table")
    show_df(sub[["file", "issue", "before", "after", "action"]], height=380)
    st.markdown("#### Region recovery")
    rr = pd.Series(h["region_recovery"]).rename("rows").reset_index().rename(columns={"index": "step"})
    show_df(rr, height=260)


# ----------------------------------------------------------------------------
# Tab 3: Demand explorer (training)
# ----------------------------------------------------------------------------
def tab_explorer(clean: pd.DataFrame) -> None:
    st.subheader("Demand explorer — drill-down from Product_Family to Customer_Name")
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
        inter = dl.load_intermittency()
        ii = inter[(inter["as_of"] == "2026-10") & (inter["SKU_ID"] == sku)]
        if reg != "All":
            ii = ii[ii["Region"] == reg]
        cls = ", ".join(f"{k} ×{v}" for k, v in ii["intermittency_class"].value_counts().items()) or "n/a"
        b = st.columns(5)
        b[0].metric("Lifecycle_Status", str(m["Lifecycle_Status"]))
        b[1].metric("Powertrain_Application", str(m["Powertrain_Application"]))
        b[2].metric("Size_Class", str(m["Size_Class"]))
        b[3].metric("Intermittency_Class (as of 2026-10)", cls if len(cls) < 40 else "see table")
        b[4].metric("Launch / EOL", f"{m['Launch_Month']} / {m['EOL_Month'] if m['EOL_Month'] else '—'}")

    ts = dl.monthly_sum(d, "units_core")
    fig = go.Figure(go.Scatter(x=ts.index, y=ts.values, name="Monthly units (clean)",
                               line=dict(color=HIST_COLOR)))
    if sku != "All":
        for col, label in [("Launch_Month", "Launch"), ("EOL_Month", "EOL")]:
            val = master.loc[sku, col]
            if isinstance(val, str) and val:
                x = pd.Timestamp(val + "-01")
                if dl.MONTHS[0] <= x <= dl.MONTHS[-1]:
                    fig.add_vline(x=x, line_dash="dot", line_color="#c0392b" if label == "EOL" else "#1e8449")
                    fig.add_annotation(x=x, y=1.0, yref="paper", text=label, showarrow=False, xanchor="left")
    fig.update_layout(title="Monthly demand (clean actuals)")
    fig.update_yaxes(title="Units")
    show(fig, key="ex_ts")

    left, right = st.columns(2)
    season = d.groupby(d["Date_dt"].dt.month)["units_core"].mean().reindex(range(1, 13))
    f1 = go.Figure(go.Bar(x=MONTH_NAMES, y=season.values, marker_color=HIST_COLOR))
    f1.update_layout(title="Seasonality: average Units per order row, by calendar month", yaxis_title="units")
    with left:
        show(f1, key="ex_season", height=360)

    with right:
        by = st.radio("Zero-order share by", ["Product_Family", "SKU_ID", "Region"], horizontal=True, key="ex_zero_by")
        base = clean.assign(zero=clean["is_zero_order"].astype(int))  # sidebar-filtered, ignores drill-down
        z = base.groupby(by).agg(rows=("zero", "size"), zero_rows=("zero", "sum"))
        z = z[z["rows"] >= 50].assign(zero_share_pct=lambda x: x["zero_rows"] / x["rows"] * 100)
        z = z.sort_values("zero_share_pct", ascending=False).head(30).reset_index()
        f2 = px.bar(z, x="zero_share_pct", y=by, orientation="h", color_discrete_sequence=[HIST_COLOR])
        f2.update_layout(title="% zero orders (top 30, min 50 observed rows)", xaxis_title="% zero orders",
                         yaxis_title="")
        f2.update_yaxes(autorange="reversed")
        show(f2, key="ex_zero", height=360)


# ----------------------------------------------------------------------------
# Tab 4: Anomaly monitor (training)
# ----------------------------------------------------------------------------
def tab_anomalies(tr: pd.DataFrame, reg: pd.DataFrame) -> None:
    st.subheader("Anomaly monitor — flagged points on training data")
    c1, c2 = st.columns(2)
    sku_f = c1.selectbox("Focus SKU_ID (optional, for per-row view)", ["None"] + sorted(tr["SKU_ID"].unique()),
                         key="an_sku")
    reg_f = c2.selectbox("Focus Region (optional)", ["None"] + sorted(tr["Region"].dropna().unique()), key="an_reg")

    if sku_f != "None" and reg_f != "None":
        rows = tr[(tr["SKU_ID"] == sku_f) & (tr["Region"] == reg_f)].sort_values("Date_dt")
        r = reg[(reg["SKU_ID"] == sku_f) & (reg["Region"] == reg_f)]
        fig = go.Figure(go.Scatter(x=rows["Date_dt"], y=rows["units_core"], mode="lines+markers",
                                   name="Units (clean rows)", line=dict(color="#aab7b8"), marker=dict(size=4)))
        for cat, g in r.groupby("anomaly_category"):
            fig.add_trace(go.Scatter(x=g["Date_dt"], y=g["Units_Sold"].fillna(0), mode="markers", name=cat,
                                     marker=dict(color=COLORS[cat], size=9),
                                     text=g["anomaly_type"], hovertemplate="%{text}<br>%{x|%Y-%m}: %{y}<extra></extra>"))
        fig.update_layout(title=f"{sku_f} · {reg_f}: units with flagged points (blank-unit flags plotted at 0)")
        fig.update_yaxes(title="Units")
        show(fig, key="an_series", height=420)
    else:
        ts = dl.monthly_sum(tr[tr["is_clean"]], "units_core")
        counts = (reg.groupby(["Date_dt", "anomaly_category"]).size().unstack(fill_value=0)
                  .reindex(dl.MONTHS, fill_value=0))
        fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.55, 0.45], vertical_spacing=0.06,
                            subplot_titles=("Monthly units (clean rows)", "Flagged rows per month, by category"))
        fig.add_trace(go.Scatter(x=ts.index, y=ts.values, name="Monthly units", line=dict(color=HIST_COLOR)),
                      row=1, col=1)
        for cat in CATEGORIES:
            if cat in counts.columns:
                fig.add_trace(go.Bar(x=counts.index, y=counts[cat], name=cat, marker_color=COLORS[cat]), row=2, col=1)
        fig.update_layout(barmode="stack")
        show(fig, key="an_agg", height=560)
        st.caption("Pick a focus SKU_ID and Region above to see individual rows with flagged points.")

    st.markdown("#### Flagged anomalies")
    cats = st.multiselect("Categories", CATEGORIES, default=CATEGORIES, key="an_cats")
    table = reg[reg["anomaly_category"].isin(cats)]
    st.caption(f"{len(table):,} flagged rows match the filters (showing up to 5,000).")
    cols = ["Date", "SKU_ID", "Region", "Units_Sold", "anomaly_category", "anomaly_type", "reason",
            "recommended_action", "evidence_event_id"]
    show_df(table[cols].head(5000), height=420)

    st.markdown("#### Counts by category and type")
    summ = table.groupby(["anomaly_category", "anomaly_type"]).size().reset_index(name="rows")
    if summ.empty:
        st.info("No anomalies for these filters.")
    else:
        f = px.bar(summ.sort_values("rows"), x="rows", y="anomaly_type", color="anomaly_category",
                   orientation="h", color_discrete_map=COLORS)
        f.update_layout(yaxis_title="", xaxis_title="rows")
        show(f, key="an_summary", height=max(360, 30 * len(summ) + 120))


# ----------------------------------------------------------------------------
# Tab 5: Forecast & accuracy (prediction)
# ----------------------------------------------------------------------------
def tab_forecast(clean: pd.DataFrame, fc: pd.DataFrame, pred: pd.DataFrame) -> None:
    st.subheader("Forecast & accuracy — history, 19-month backtest, and 19-month forecast")
    hist = dl.monthly_sum(clean, "units_core")
    bt_pred = pred.groupby("Date_dt")["pred_LGBM"].sum().reindex(dl.MONTHS)
    fcs = dl.monthly_sum(fc, "Units_Sold_Forecast")
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hist.index[hist.index <= dl.HIST_END], y=hist[hist.index <= dl.HIST_END],
                             name="Actual (clean history)", line=dict(color=HIST_COLOR)))
    bt = bt_pred[(bt_pred.index >= dl.BT_START) & (bt_pred.index <= dl.HIST_END)]
    fig.add_trace(go.Scatter(x=bt.index, y=bt.values, name="Backtest prediction (LightGBM)",
                             line=dict(color=BT_COLOR, dash="dot")))
    fig.add_trace(go.Scatter(x=fcs.index[fcs.index >= dl.FCST_START], y=fcs[fcs.index >= dl.FCST_START],
                             name="Future forecast (19 months)", line=dict(color=FCST_COLOR)))
    fig.add_vrect(x0=dl.BT_START, x1=dl.HIST_END, fillcolor="rgba(125,60,152,0.07)", line_width=0, layer="below")
    fig.add_vrect(x0=dl.FCST_START, x1=dl.MONTHS[-1], fillcolor="rgba(192,57,43,0.08)", line_width=0, layer="below")
    add_timeline_markers(fig, dl.BT_START, "backtest 2025-04..2026-10")
    add_timeline_markers(fig, dl.FCST_START, "forecast 2026-11..2028-05")
    fig.update_yaxes(title="Units")
    show(fig, key="fc_timeline", height=460)

    if pred.empty:
        st.info("No backtest rows for the current filters.")
        return

    st.markdown("#### Model comparison (backtest, 2025-04 to 2026-10, clean rows)")
    tbl = dl.accuracy_table(pred)
    show_df(tbl.assign(WAPE=lambda x: (x["WAPE"] * 100).round(2), Bias=lambda x: (x["Bias"] * 100).round(2))
            .rename(columns={"WAPE": "WAPE %", "Bias": "Bias %"})[["model", "WAPE %", "Bias %", "rows", "actual_units"]],
            height=180)
    ref = dl.load_backtest_metrics()["breakdowns"]
    st.caption("Saved unfiltered reference (core_backtest_metrics.json), LightGBM overall WAPE "
               f"{ref['Model_LGBM']['overall']['WAPE']:.4f}, Bias {ref['Model_LGBM']['overall']['Bias']:+.4f}. "
               "With no filters selected, the table above should match it.")
    c1, c2 = st.columns(2)
    with c1:
        f = px.bar(tbl, x="model", y="WAPE", color="model", color_discrete_map=MODEL_COLORS, title="WAPE (overall)")
        f.update_layout(showlegend=False)
        show(f, key="fc_wape_overall", height=340)
    with c2:
        f = px.bar(tbl, x="model", y="Bias", color="model", color_discrete_map=MODEL_COLORS, title="Bias (overall)")
        f.update_layout(showlegend=False)
        show(f, key="fc_bias_overall", height=340)

    for dim, key in [("Product_Family", "fam"), ("Region", "reg")]:
        t = dl.accuracy_table(pred, dim)
        c1, c2 = st.columns(2)
        with c1:
            f = px.bar(t, x="group", y="WAPE", color="model", barmode="group", color_discrete_map=MODEL_COLORS,
                       title=f"WAPE by {dim}")
            show(f, key=f"fc_wape_{key}", height=420)
        with c2:
            f = px.bar(t, x="group", y="Bias", color="model", barmode="group", color_discrete_map=MODEL_COLORS,
                       title=f"Bias by {dim}")
            show(f, key=f"fc_bias_{key}", height=420)

    t = dl.accuracy_table(pred, "horizon")
    t["horizon"] = t["group"].astype(int)
    t = t.sort_values(["model", "horizon"])
    c1, c2 = st.columns(2)
    with c1:
        f = px.line(t, x="horizon", y="WAPE", color="model", markers=True, color_discrete_map=MODEL_COLORS,
                    title="WAPE by horizon (months ahead)")
        f.update_xaxes(dtick=1)
        show(f, key="fc_wape_h", height=380)
    with c2:
        f = px.line(t, x="horizon", y="Bias", color="model", markers=True, color_discrete_map=MODEL_COLORS,
                    title="Bias by horizon (months ahead)")
        f.update_xaxes(dtick=1)
        show(f, key="fc_bias_h", height=380)


# ----------------------------------------------------------------------------
# Layout
# ----------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(page_title="Celeris Control Tower — Core", layout="wide")
    st.title("Celeris Automobili Industrial — Demand Control Tower (Core)")
    filters = sidebar_filters()

    tr = dl.apply_filters(dl.load_train(), filters)
    clean = tr[tr["is_clean"]]
    fc = dl.apply_filters(dl.load_forecast(), filters)
    pred = dl.apply_filters(dl.load_predictions(), filters)
    reg = dl.apply_filters(dl.load_register(), filters)

    tabs = st.tabs(["Executive Overview (both)", "Data Health (training)", "Demand Explorer (training)",
                    "Anomaly Monitor (training)", "Forecast & Accuracy (prediction)"])
    with tabs[0]:
        tab_executive(tr, fc, pred)
    with tabs[1]:
        tab_health()
    with tabs[2]:
        tab_explorer(clean)
    with tabs[3]:
        tab_anomalies(tr, reg)
    with tabs[4]:
        tab_forecast(clean, fc, pred)


main()
