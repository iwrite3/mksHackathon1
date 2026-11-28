#!/usr/bin/env python
"""Core Step 1: read-only EDA and data profiling for the Celeris demand dataset.

Reads the raw CSVs and writes only:
  outputs/eda/eda_summary.json     every check: count, note, up to 5 sample rows
  outputs/eda/column_profiles.csv  one row per column of all 7 raw files

Nothing in the raw folder is modified.

Usage (from project root):
  python src/01_eda_profile.py                  # raw dir = data/raw
  python src/01_eda_profile.py --raw-dir raw    # if the CSVs sit in ./raw
"""
from __future__ import annotations

import argparse
import difflib
import itertools
import json
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FILES = [
    "train", "test", "macro_indicators", "sku_master",
    "events_calendar", "inventory_stockouts", "sample_submission",
]
FILE_KEYS = ["Date", "SKU_ID", "Region"]
N_SAMPLE = 5
TRAIN_MONTHS = pd.date_range("2019-01-01", "2026-10-01", freq="MS")
TEST_MONTHS = pd.date_range("2026-11-01", "2028-05-01", freq="MS")
MACRO_MONTHS = pd.date_range("2019-01-01", "2028-05-01", freq="MS")

CAT_COLS = {
    "Region": ["train", "test", "inventory_stockouts"],
    "Product_Family": ["train", "test", "sku_master"],
    "Business_Unit": ["train", "test", "sku_master"],
    "Sales_Channel": ["train", "test"],
    "Lifecycle_Status": ["sku_master"],
    "Powertrain_Application": ["sku_master"],
    "Scope_Type": ["events_calendar"],
    "Event_Type": ["events_calendar"],
}
DATE_COLS = {
    "train": ["Date"],
    "test": ["Date"],
    "macro_indicators": ["Date"],
    "inventory_stockouts": ["Date"],
    "sku_master": ["Launch_Date", "EOL_Date"],
    "events_calendar": ["Start_Date", "End_Date"],
}
# Ratio bins used for unit / currency error detection (ratio = observed / expected).
RATIO_BINS = [
    ("~0.01x", 0.0095, 0.0105),
    ("~0.1x", 0.095, 0.105),
    ("~10x", 9.5, 10.5),
    ("~12x", 11.5, 12.5),
    ("80-100x", 80.0, 100.0),
    ("~1000x", 950.0, 1050.0),
    ("0.66-0.95x (FX-like)", 0.66, 0.95),
    ("1.05-1.5x (FX-like)", 1.05, 1.5),
]


# ----------------------------------------------------------------------------
# Reporting
# ----------------------------------------------------------------------------
def _clean(o):
    """Make values JSON-safe: NaN -> None, numpy scalars -> python."""
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and np.isnan(o):
        return None
    if isinstance(o, np.generic):
        return o.item()
    return o


class Report:
    """Collects every check for the JSON file and prints a compact terminal view."""

    def __init__(self) -> None:
        self.checks: list[dict] = []
        self.info_: dict[str, dict] = {}

    def header(self, title: str) -> None:
        print("\n" + "=" * 100)
        print(title)
        print("=" * 100)

    def info(self, section: str, key: str, value) -> None:
        value = _clean(value)
        self.info_.setdefault(section, {})[key] = value
        print(f"  {key}: {value}")

    def issue(self, section, check, count, note="", sample=None, cols=None, all_rows=None) -> None:
        """Record one check. Prints the count and up to N_SAMPLE offending rows."""
        count = int(count)
        shown = None
        samples: list[dict] = []
        if sample is not None and len(sample):
            shown = sample.head(N_SAMPLE)
            if cols is not None:
                shown = shown.reindex(columns=cols)
            samples = json.loads(shown.to_json(orient="records", date_format="iso", default_handler=str))
        rec = {"section": section, "check": check, "count": count, "note": note, "samples": samples}
        if all_rows is not None:
            rec["all_rows"] = [str(x) for x in all_rows]
        self.checks.append(rec)
        status = "OK  " if count == 0 else "FLAG"
        suffix = f"  [{note}]" if note else ""
        print(f"  {status} {check}: {count:,}{suffix}")
        if count and shown is not None:
            print(textwrap.indent(shown.to_string(index=False, max_colwidth=36), "        "))


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def ctx(df: pd.DataFrame, col: str) -> list[str]:
    """Identifying columns plus the column under test, for readable sample rows."""
    keys = [c for c in ("Record_ID", "Event_ID", "Date", "SKU_ID", "Region") if c in df.columns]
    return list(dict.fromkeys(keys + [col]))


def fmt_ts(x) -> str | None:
    return None if pd.isna(x) else pd.Timestamp(x).strftime("%Y-%m-%d")


def classify_dates(s: pd.Series) -> pd.Series:
    """Label each date string as blank, YYYY-MM, YYYY-MM-DD, or other_invalid."""
    st = s.str.strip()
    fmt = pd.Series("other_invalid", index=s.index, dtype=object)
    fmt[s.isna()] = "blank"
    fmt[st.str.fullmatch(r"\d{4}-\d{2}", na=False)] = "YYYY-MM"
    fmt[st.str.fullmatch(r"\d{4}-\d{2}-\d{2}", na=False)] = "YYYY-MM-DD"
    return fmt


def parse_month_start(s: pd.Series) -> pd.Series:
    """Parse YYYY-MM or YYYY-MM-DD to a Timestamp (month start). NaT if invalid or blank."""
    st = s.str.strip()
    is_ym = st.str.fullmatch(r"\d{4}-\d{2}", na=False)
    full = st.copy()
    full[is_ym] = st[is_ym] + "-01"
    return pd.to_datetime(full, format="%Y-%m-%d", errors="coerce")


def bin_ratio(r: pd.Series) -> pd.Series:
    """Label ratios with the named RATIO_BINS, 'zero' for exact 0, else 'other'."""
    out = pd.Series("other", index=r.index, dtype=object)
    out[r == 0] = "zero"
    for label, lo, hi in RATIO_BINS:
        out[r.between(lo, hi) & (out == "other")] = label
    return out


def load_raw(raw_dir: Path) -> dict[str, pd.DataFrame]:
    dfs = {}
    for name in FILES:
        path = raw_dir / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"missing raw file: {path}")
        # Only "" counts as null. Default NA parsing would turn Region "NA" (North America) into NaN.
        dfs[name] = pd.read_csv(path, dtype=str, keep_default_na=False, na_values=[""])
    return dfs


def profile_columns(dfs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = []
    for name, df in dfs.items():
        n = len(df)
        for col in df.columns:
            s = df[col]
            nonnull = s.dropna()
            n_null = int(s.isna().sum())
            n_ws = int(nonnull.str.fullmatch(r"\s+").sum()) if len(nonnull) else 0
            num = to_num(nonnull)
            num_share = float(num.notna().mean()) if len(nonnull) else np.nan
            vc = nonnull.value_counts()
            rows.append({
                "file": name,
                "column": col,
                "n_rows": n,
                "n_null": n_null,
                "null_pct": round(100 * n_null / n, 4) if n else np.nan,
                "n_whitespace_only": n_ws,
                "n_unique": int(nonnull.nunique()),
                "numeric_share_of_nonnull": round(num_share, 4) if pd.notna(num_share) else np.nan,
                "inferred_type": "numeric" if (pd.notna(num_share) and num_share >= 0.999) else "text",
                "top_values": " | ".join(f"{k}({v})" for k, v in vc.head(5).items()),
                "bottom_values": " | ".join(f"{k}({v})" for k, v in vc.tail(3).items()),
            })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# A. Basic schema & health
# ----------------------------------------------------------------------------
def schema_checks(rep: Report, dfs: dict[str, pd.DataFrame]) -> None:
    for name, df in dfs.items():
        rep.info("A", f"{name}.rows", len(df))
        rep.info("A", f"{name}.columns", list(df.columns))
        nulls = {c: int(v) for c, v in df.isna().sum().items() if v}
        rep.info("A", f"{name}.null_counts", nulls if nulls else "none")
        dup_any = df.duplicated(keep=False)
        rep.issue("A", f"{name}: exact duplicate rows (excess copies)", int(df.duplicated().sum()),
                  note=f"{int(dup_any.sum())} rows involved",
                  sample=df[dup_any].sort_values(list(df.columns)))


def date_checks(rep: Report, dfs: dict[str, pd.DataFrame]) -> None:
    for name, cols in DATE_COLS.items():
        df = dfs[name]
        for col in cols:
            s = df[col]
            fmt = classify_dates(s)
            parsed = parse_month_start(s)
            rep.info("A", f"{name}.{col}.formats", {k: int(v) for k, v in fmt.value_counts().items()})
            invalid = (fmt == "other_invalid") | (fmt.isin(["YYYY-MM", "YYYY-MM-DD"]) & parsed.isna())
            rep.issue("A", f"{name}.{col}: invalid date strings", int(invalid.sum()),
                      sample=df[invalid], cols=ctx(df, col))
            valid_fmt = fmt.isin(["YYYY-MM", "YYYY-MM-DD"])
            present = [k for k in ["YYYY-MM", "YYYY-MM-DD"] if (fmt == k).any()]
            if len(present) > 1:
                dominant = fmt[valid_fmt].value_counts().idxmax()
                minority = valid_fmt & (fmt != dominant)
                rep.issue("A", f"{name}.{col}: mixed formats (rows not in {dominant})", int(minority.sum()),
                          sample=df[minority], cols=ctx(df, col))
            else:
                rep.issue("A", f"{name}.{col}: mixed formats", 0, note="single format")
            if parsed.notna().any():
                rep.info("A", f"{name}.{col}.range", f"{fmt_ts(parsed.min())} .. {fmt_ts(parsed.max())}")


def categorical_checks(rep: Report, dfs: dict[str, pd.DataFrame]) -> None:
    for col, names in CAT_COLS.items():
        for name in names:
            df = dfs[name]
            if col not in df.columns:
                continue
            tag = f"{name}.{col}"
            s = df[col].fillna("")
            ws = s != s.str.strip()
            rep.issue("A", f"{tag}: leading/trailing whitespace", int(ws.sum()),
                      sample=df[ws], cols=ctx(df, col))
            dbl = s.str.contains(r"\s{2,}", regex=True)
            rep.issue("A", f"{tag}: internal repeated spaces", int(dbl.sum()),
                      sample=df[dbl], cols=ctx(df, col))

            key = s.str.strip().str.replace(r"\s+", " ", regex=True).str.lower()
            work = pd.DataFrame({"raw": s, "key": key})
            work = work[work["raw"] != ""]
            forms = work.groupby("key")["raw"].nunique()
            variant_keys = forms[forms > 1].index
            is_variant = work["key"].isin(variant_keys)
            groups = work[is_variant].groupby(["key", "raw"]).size()
            note_txt = "; ".join(
                f"{k}: " + ", ".join(f"'{r}'={n}" for r, n in groups.loc[k].items())
                for k in variant_keys[:4]
            )
            canon_form = work.groupby("key")["raw"].agg(lambda x: x.value_counts().idxmax())
            noncanon = work["raw"] != work["key"].map(canon_form)
            rep.issue("A", f"{tag}: non-canonical spellings (case/spacing) of a label", int(noncanon.sum()),
                      note=f"{len(variant_keys)} groups {note_txt}",
                      sample=df.loc[work.index[noncanon]], cols=ctx(df, col))

            vc = work["raw"].value_counts()
            rep.info("A", f"{tag}.distinct", len(vc))
            if len(vc) <= 25:
                rep.info("A", f"{tag}.value_counts", {k: int(v) for k, v in vc.items()})
            else:
                rep.info("A", f"{tag}.top5", {k: int(v) for k, v in vc.head(5).items()})
                rep.info("A", f"{tag}.bottom5", {k: int(v) for k, v in vc.tail(5).items()})

            pairs = []
            for a, b in itertools.combinations(sorted(work["key"].unique()), 2):
                ratio = difflib.SequenceMatcher(None, a, b).ratio()
                if ratio >= 0.85:
                    pairs.append({"value_a": a, "value_b": b, "similarity": round(ratio, 3),
                                  "count_a": int((work["key"] == a).sum()),
                                  "count_b": int((work["key"] == b).sum())})
            rep.issue("A", f"{tag}: near-duplicate labels (similarity >= 0.85 after case/space normalisation)",
                      len(pairs), sample=pd.DataFrame(pairs),
                      cols=["value_a", "value_b", "similarity", "count_a", "count_b"])


def customer_checks(rep: Report, dfs: dict[str, pd.DataFrame]) -> None:
    """Profile train Customer_Name against the canonical names in test.csv."""
    sec = "A"
    canon = sorted(dfs["test"]["Customer_Name"].dropna().unique())
    raw = dfs["train"]["Customer_Name"].dropna()
    rep.info(sec, "Customer_Name canonical names (test.csv)", canon)
    rep.info(sec, "Customer_Name distinct raw values in train", int(raw.nunique()))

    def norm(x: str) -> str:
        return "".join(ch for ch in x.lower().replace("inc.", "") if ch.isalnum())

    canon_norm = {norm(c): c for c in canon}
    rows = []
    for v in raw.unique():
        n_rows = int((raw == v).sum())
        if v in canon:
            cat, target = "exact canonical", v
        elif v.lower() in {c.lower() for c in canon}:
            cat, target = "case variant", next(c for c in canon if c.lower() == v.lower())
        elif " ".join(v.split()) in canon:
            cat, target = "spacing variant", " ".join(v.split())
        elif norm(v) in canon_norm:
            cat, target = "suffix/spacing/punctuation variant", canon_norm[norm(v)]
        else:
            best = max(canon, key=lambda c: difflib.SequenceMatcher(None, norm(v), norm(c)).ratio())
            sim = difflib.SequenceMatcher(None, norm(v), norm(best)).ratio()
            cat, target = (f"typo variant (sim {sim:.2f})", best) if sim >= 0.85 else ("unmatched", best)
        rows.append({"raw": v, "rows": n_rows, "category": cat.split(" (")[0], "closest_canonical": target})
    tab = pd.DataFrame(rows)
    cat_counts = tab.groupby("category")["rows"].agg(["count", "sum"])
    rep.info(sec, "Customer_Name categories (distinct raw values / rows)",
             {c: f"{int(r['count'])} values / {int(r['sum']):,} rows" for c, r in cat_counts.iterrows()})
    dirty = tab[tab["category"] != "exact canonical"]
    rep.issue(sec, "Customer_Name: non-canonical raw values", len(dirty),
              note=f"{int(dirty['rows'].sum()):,} rows", sample=dirty.sort_values("rows", ascending=False),
              cols=["raw", "rows", "category", "closest_canonical"])
    unmatched = tab[tab["category"] == "unmatched"]
    rep.issue(sec, "Customer_Name: raw values with no canonical match (sim < 0.85)", len(unmatched),
              sample=unmatched, cols=["raw", "rows", "closest_canonical"])

# ----------------------------------------------------------------------------
# B. Grain, keys & duplicates
# ----------------------------------------------------------------------------
def record_id_checks(rep: Report, train: pd.DataFrame) -> None:
    sec = "B"
    rid = train["Record_ID"]
    bad_fmt = rid.isna() | ~rid.fillna("").str.fullmatch(r"CEL-\d{7}")
    rep.issue(sec, "train: blank or malformed Record_ID (expected CEL-#######)", int(bad_fmt.sum()),
              sample=train[bad_fmt], cols=["Record_ID", "Date", "SKU_ID", "Region"])

    ts = pd.to_datetime(train["Load_Timestamp"], errors="coerce")
    unparsed = train["Load_Timestamp"].notna() & ts.isna()
    rep.issue(sec, "train: Load_Timestamp unparseable", int(unparsed.sum()),
              sample=train[unparsed], cols=["Record_ID", "Load_Timestamp"])

    dup = rid.notna() & rid.duplicated(keep=False)
    cols = ["Record_ID", "Date", "SKU_ID", "Region", "Units_Sold", "Load_Timestamp"]
    rep.issue(sec, "train: rows whose Record_ID repeats", int(dup.sum()),
              note=f"{rid[dup].nunique():,} distinct repeated IDs",
              sample=train[dup].sort_values(["Record_ID", "Load_Timestamp"]), cols=cols)

    t = train.assign(_ts=ts)
    g = t[dup].groupby("Record_ID")
    ts_var_ids = g["_ts"].nunique(dropna=False)
    ts_var_ids = ts_var_ids[ts_var_ids > 1].index
    other = [c for c in train.columns if c not in ("Record_ID", "Load_Timestamp")]
    content_var = g[other].nunique(dropna=False).max(axis=1)
    same_content_ids = content_var[content_var <= 1].index
    diff_content_ids = content_var[content_var > 1].index

    rep.issue(sec, "repeated Record_ID: Load_Timestamp differs (IDs)", len(ts_var_ids),
              sample=t[t["Record_ID"].isin(ts_var_ids)].sort_values(["Record_ID", "Load_Timestamp"]), cols=cols)
    rep.issue(sec, "repeated Record_ID: identical content except Load_Timestamp (IDs)", len(same_content_ids),
              note="loaded twice", sample=t[t["Record_ID"].isin(same_content_ids)].sort_values(["Record_ID", "Load_Timestamp"]),
              cols=cols)
    rep.issue(sec, "repeated Record_ID: business content differs (IDs)", len(diff_content_ids),
              sample=t[t["Record_ID"].isin(diff_content_ids)].sort_values(["Record_ID", "Load_Timestamp"]),
              cols=cols)


def dedupe_record_id(rep: Report, train: pd.DataFrame) -> pd.DataFrame:
    """Keep the row with the latest Load_Timestamp per Record_ID (CLAUDE.md rule 2)."""
    sec = "B"
    t = train.assign(_ts=pd.to_datetime(train["Load_Timestamp"], errors="coerce"))
    has_id = t["Record_ID"].notna()
    keyed = t[has_id].sort_values(["Record_ID", "_ts"], na_position="first", kind="mergesort")
    latest = keyed.groupby("Record_ID")["_ts"].transform("max")
    at_max = keyed[keyed["_ts"].notna() & (keyed["_ts"] == latest)]
    tie_sizes = at_max.groupby("Record_ID").size()
    tie_ids = tie_sizes[tie_sizes > 1].index
    rep.issue(sec, "repeated Record_ID: tie at latest Load_Timestamp (keep rule ambiguous)", len(tie_ids),
              sample=keyed[keyed["Record_ID"].isin(tie_ids)],
              cols=["Record_ID", "Date", "SKU_ID", "Region", "Units_Sold", "Load_Timestamp"])
    clean_keyed = keyed.drop_duplicates("Record_ID", keep="last")
    no_id = t[~has_id]
    rep.issue(sec, "train: blank Record_ID (kept, cannot be deduplicated)", len(no_id),
              sample=no_id, cols=["Record_ID", "Date", "SKU_ID", "Region", "Units_Sold"])
    clean = pd.concat([clean_keyed, no_id]).drop(columns="_ts").sort_index()
    rep.info(sec, "train rows before -> after Record_ID dedupe", f"{len(train):,} -> {len(clean):,}")
    return clean


def key_duplicate_checks(rep: Report, train_raw: pd.DataFrame, train_clean: pd.DataFrame, test: pd.DataFrame) -> None:
    sec = "B"
    for label, df in [("train raw", train_raw),
                      ("train after Record_ID dedupe", train_clean),
                      ("test", test)]:
        m = df.duplicated(FILE_KEYS, keep=False)
        excess = int(df.duplicated(FILE_KEYS).sum())
        n_keys = int(df.loc[m].groupby(FILE_KEYS).ngroups) if m.any() else 0
        rep.issue(sec, f"{label}: rows sharing (Date,SKU_ID,Region)", int(m.sum()),
                  note=f"{n_keys} keys; {excess} excess rows",
                  sample=df[m].sort_values(FILE_KEYS))
        if "Units_Sold" in df.columns and m.any():
            sub = df.loc[m]
            vary = sub.groupby(FILE_KEYS)["Units_Sold"].nunique(dropna=False)
            bad_keys = vary[vary > 1].index
            sel = sub.set_index(FILE_KEYS).index.isin(bad_keys)
            rep.issue(sec, f"{label}: duplicate keys whose Units_Sold differs (keys)", len(bad_keys),
                      sample=sub[sel].sort_values(FILE_KEYS))
    if "Record_ID" not in test.columns:
        rep.info(sec, "test Record_ID", "column absent in test.csv (dedupe not applicable)")


def year_month_checks(rep: Report, train: pd.DataFrame, test: pd.DataFrame, macro: pd.DataFrame) -> None:
    sec = "B"
    for name, df in [("train", train), ("test", test), ("macro_indicators", macro)]:
        d = canonical_month(df["Date"])
        y = to_num(df["Year"])
        m = to_num(df["Month"])
        valid = d.notna()
        bad_year = valid & (d.dt.year != y)
        bad_month = valid & (d.dt.month != m)
        bad = bad_year | bad_month
        keys = [c for c in ("Record_ID", "SKU_ID", "Region") if c in df.columns] + ["Date", "Year", "Month"]
        rep.issue(sec, f"{name}: Date vs Year/Month mismatch (trust Date)", int(bad.sum()),
                  note=f"year mismatch={int(bad_year.sum())}, month mismatch={int(bad_month.sum())}, "
                       f"Date unparseable={int((~valid).sum())}",
                  sample=df[bad], cols=keys)
        nonnum = (df["Year"].notna() & y.isna()) | (df["Month"].notna() & m.isna())
        rep.issue(sec, f"{name}: non-numeric Year or Month", int(nonnum.sum()),
                  sample=df[nonnum], cols=keys)


def panel_checks(rep: Report, train: pd.DataFrame, test: pd.DataFrame, master: pd.DataFrame) -> None:
    """Compare the SKU x Region x month grid with observed rows, inside each SKU's lifecycle window."""
    sec = "B"
    regions = sorted(train["Region"].dropna().unique())
    skus = sorted(master["SKU_ID"].dropna().unique())
    rep.info(sec, "panel universe: sku_master SKUs x train regions", f"{len(skus)} x {len(regions)}")
    rep.info(sec, "regions_in_train", regions)
    life = (master.assign(_launch=parse_month_start(master["Launch_Date"]),
                          _eol=parse_month_start(master["EOL_Date"]))
            [["SKU_ID", "_launch", "_eol"]].drop_duplicates("SKU_ID"))

    def in_window(df: pd.DataFrame) -> pd.Series:
        ok_start = df["_launch"].isna() | (df["_m"] >= df["_launch"])
        ok_end = df["_eol"].isna() | (df["_m"] <= df["_eol"])
        return ok_start & ok_end

    def grid(months: pd.DatetimeIndex) -> pd.DataFrame:
        g = pd.MultiIndex.from_product([skus, regions, months], names=["SKU_ID", "Region", "_m"]).to_frame(index=False)
        return g.merge(life, on="SKU_ID", how="left")

    for label, df, months in [("train", train, TRAIN_MONTHS), ("test", test, TEST_MONTHS)]:
        present = df.assign(_m=parse_month_start(df["Date"]))[["SKU_ID", "Region", "_m"]].drop_duplicates()
        g = grid(months).merge(present, on=["SKU_ID", "Region", "_m"], how="left", indicator=True)
        missing = g[g["_merge"] == "left_only"].copy()
        missing["_in_window"] = in_window(missing)
        missing["Date"] = missing["_m"].dt.strftime("%Y-%m")
        inside = missing[missing["_in_window"]]
        outside_n = int((~missing["_in_window"]).sum())
        rep.issue(sec, f"{label}: missing (SKU,Region,month) cells inside launch/EOL window", len(inside),
                  note=f"grid {len(g):,} cells; {outside_n:,} missing cells fall outside the window",
                  sample=inside, cols=["Date", "SKU_ID", "Region", "_launch", "_eol"])

    sku_no_master = set(train["SKU_ID"].dropna().str.strip()) - set(skus)
    rep.info(sec, "train SKUs absent from sku_master (excluded from grid)", len(sku_no_master))

    zeros = train[to_num(train["Units_Sold"]) == 0]
    rep.issue(sec, "train: explicit Units_Sold == 0 rows (true zero orders)", len(zeros),
              sample=zeros, cols=["Date", "SKU_ID", "Region", "Units_Sold", "Unit_Price_USD"])
    zm = zeros.assign(_m=parse_month_start(zeros["Date"])).merge(life, on="SKU_ID", how="left")
    zero_outside = zm[~in_window(zm)]
    rep.issue(sec, "train: zero-order rows outside launch/EOL window", len(zero_outside),
              sample=zero_outside, cols=["Date", "SKU_ID", "Region", "Units_Sold", "_launch", "_eol"])


# ----------------------------------------------------------------------------
# C. Numeric, price & reconciliation (train after Record_ID dedupe)
# ----------------------------------------------------------------------------
def numeric_checks(rep: Report, df: pd.DataFrame) -> None:
    sec = "C"
    for col in ["Units_Sold", "Unit_Price_USD", "Revenue_USD"]:
        raw = df[col]
        num = to_num(raw)
        bad = raw.notna() & num.isna()
        rep.issue(sec, f"{col}: non-numeric tokens", int(bad.sum()), sample=df[bad], cols=ctx(df, col))
        rep.issue(sec, f"{col}: blank", int(raw.isna().sum()), sample=df[raw.isna()], cols=ctx(df, col))
        q = num.quantile([0.01, 0.5, 0.99])
        stats = {"min": num.min(), "p1": q[0.01], "median": q[0.5], "p99": q[0.99], "max": num.max(),
                 "negatives": int((num < 0).sum()), "zeros": int((num == 0).sum())}
        rep.info(sec, f"{col} distribution", {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                                               for k, v in stats.items()})
        neg = num < 0
        rep.issue(sec, f"{col}: negative values", int(neg.sum()), sample=df[neg], cols=ctx(df, col))
        q1, q3 = num.quantile([0.25, 0.75])
        hi = q3 + 3 * (q3 - q1)
        ext = num > hi
        order = num[ext].sort_values(ascending=False).index
        rep.issue(sec, f"{col}: extreme high outliers (> Q3+3*IQR = {hi:,.2f})", int(ext.sum()),
                  sample=df.loc[order], cols=ctx(df, col))
    reconciliation_checks(rep, df)


def reconciliation_checks(rep: Report, df: pd.DataFrame) -> None:
    sec = "C"
    U = to_num(df["Units_Sold"])
    P = to_num(df["Unit_Price_USD"])
    R = to_num(df["Revenue_USD"])
    expected = U * P
    diff = R - expected
    valid = U.notna() & P.notna() & R.notna()
    mism = valid & (diff.abs() > 0.01)
    rel = diff.abs() / expected.abs().replace(0, np.nan)
    rel_flag = valid & (rel > 0.01)
    cols = ["Record_ID", "Date", "SKU_ID", "Region", "Units_Sold", "Unit_Price_USD", "Revenue_USD", "_expected", "_diff"]
    rep.issue(sec, "Units*Price vs Revenue: |diff| > 0.01", int(mism.sum()),
              note=f"of {int(valid.sum()):,} checkable rows",
              sample=df[mism].assign(_expected=expected[mism].round(2), _diff=diff[mism].round(2)), cols=cols)
    rep.issue(sec, "Units*Price vs Revenue: relative diff > 1%", int(rel_flag.sum()),
              sample=df[rel_flag].assign(_expected=expected[rel_flag].round(2), _diff=diff[rel_flag].round(2)),
              cols=cols)

    ratio = R / expected.replace(0, np.nan)
    rbin = bin_ratio(ratio)
    rep.issue(sec, "Units*Price == 0 but Revenue != 0", int((valid & (expected == 0) & (R != 0)).sum()),
              sample=df[valid & (expected == 0) & (R != 0)].assign(_expected=expected[valid & (expected == 0) & (R != 0)]),
              cols=cols)
    for label in [lab for lab, _, _ in RATIO_BINS] + ["zero"]:
        sel = mism & (rbin == label)
        rep.issue(sec, f"mismatch with Revenue/(Units*Price) in {label}", int(sel.sum()),
                  sample=df[sel].assign(_ratio=ratio[sel].round(4)), cols=cols + ["_ratio"])
    other = mism & (rbin == "other")
    rep.issue(sec, "mismatch with Revenue/(Units*Price) outside all named bins", int(other.sum()),
              sample=df[other].assign(_ratio=ratio[other].round(4)), cols=cols + ["_ratio"])
    top = ratio[mism].round(3).value_counts().head(8)
    rep.info(sec, "mismatch ratio top values (Revenue/(Units*Price))", {str(k): int(v) for k, v in top.items()})


def price_checks(rep: Report, df: pd.DataFrame) -> None:
    sec = "C"
    t = df[["Record_ID", "Date", "SKU_ID", "Region", "Units_Sold", "Unit_Price_USD"]].copy()
    t["_d"] = parse_month_start(t["Date"])
    t["_p"] = to_num(t["Unit_Price_USD"]).where(lambda x: x > 0)  # price 0 is excluded
    t["_y"] = t["_d"].dt.year

    # Row price vs the SKU's median price across all rows: catches unit / currency scale errors.
    med = t.groupby("SKU_ID")["_p"].transform("median")
    t["_ratio"] = (t["_p"] / med).round(4)
    rbin = bin_ratio(t["_ratio"])
    cols = ["Record_ID", "Date", "SKU_ID", "Region", "Unit_Price_USD", "_ratio"]
    for label, _, _ in RATIO_BINS:
        sel = rbin == label
        rep.issue(sec, f"row price / SKU median price in {label}", int(sel.sum()), sample=t[sel], cols=cols)
    odd = (rbin == "other") & t["_ratio"].notna() & ((t["_ratio"] > 1.5) | (t["_ratio"] < 0.66))
    rep.issue(sec, "row price / SKU median outside 0.66-1.5 and not in named bins", int(odd.sum()),
              sample=t[odd], cols=cols)

    # Same SKU-month priced differently across regions (prices should be identical across regions).
    g = t.groupby(["SKU_ID", "_d"])["_p"]
    gspread = g.transform("max") - g.transform("min")
    varies = gspread > 0.005
    n_groups = int(t[varies].groupby(["SKU_ID", "_d"]).ngroups)
    rep.issue(sec, "SKU-month rows with different prices across regions", int(varies.sum()),
              note=f"{n_groups} SKU-month groups",
              sample=t[varies].sort_values(["SKU_ID", "_d", "Region"]),
              cols=["Record_ID", "Date", "SKU_ID", "Region", "Unit_Price_USD"])
    gratio = g.transform("max") / g.transform("min")
    for label, _, _ in RATIO_BINS:
        sel = varies & (bin_ratio(gratio).where(varies) == label)
        rep.issue(sec, f"cross-region price ratio (max/min per SKU-month) in {label}", int(sel.sum()),
                  sample=t[sel].sort_values(["SKU_ID", "_d"]), cols=["Record_ID", "Date", "SKU_ID", "Region", "Unit_Price_USD"])

    sy = t.dropna(subset=["_y"]).groupby(["SKU_ID", "_y"])["_p"].nunique()
    rep.issue(sec, "SKU-Year groups with more than one price (any region, any month)", int((sy > 1).sum()),
              sample=pd.DataFrame({"SKU_ID": [i[0] for i in sy[sy > 1].index[:N_SAMPLE]],
                                   "Year": [int(i[1]) for i in sy[sy > 1].index[:N_SAMPLE]],
                                   "distinct_prices": sy[sy > 1].values[:N_SAMPLE]}))

    sm = (t.dropna(subset=["_d"]).groupby(["SKU_ID", "_d"])["_p"].median()
          .reset_index().sort_values(["SKU_ID", "_d"]))
    sm["_prev"] = sm.groupby("SKU_ID")["_p"].shift()
    sm["_chg"] = sm["_prev"].notna() & ((sm["_p"] - sm["_prev"]).abs() > 0.01)
    sm["_mo"] = sm["_d"].dt.month
    off = sm["_chg"] & (sm["_mo"] != 1)
    rep.issue(sec, "SKU price changes in a month other than January", int(off.sum()),
              note=f"{int(sm['_chg'].sum()):,} price changes in total; {int((sm['_chg'] & (sm['_mo'] == 1)).sum()):,} in January",
              sample=sm[off], cols=["SKU_ID", "_d", "_prev", "_p", "_mo"])


# ----------------------------------------------------------------------------
# D. Cross-file integrity & business rules
# ----------------------------------------------------------------------------
def sku_checks(rep: Report, dfs: dict[str, pd.DataFrame]) -> None:
    sec = "D"
    train, test, master, inv = dfs["train"], dfs["test"], dfs["sku_master"], dfs["inventory_stockouts"]
    tr_ids = set(train["SKU_ID"].dropna().str.strip())
    te_ids = set(test["SKU_ID"].dropna().str.strip())
    ma_ids = set(master["SKU_ID"].dropna().str.strip())
    iv_ids = set(inv["SKU_ID"].dropna().str.strip())
    rep.info(sec, "distinct SKUs train/test/master/inventory", f"{len(tr_ids)}/{len(te_ids)}/{len(ma_ids)}/{len(iv_ids)}")

    te_zero = te_ids - tr_ids
    te_zero_rows = test[test["SKU_ID"].str.strip().isin(te_zero)]
    rep.issue(sec, "test rows whose SKU has zero history in train", len(te_zero_rows),
              note=f"{len(te_zero)} distinct SKUs",
              sample=te_zero_rows, cols=["Date", "SKU_ID", "Region", "Product_Family", "Customer_Name"])
    zm = master[master["SKU_ID"].str.strip().isin(te_zero)]
    rep_id = zm["Replaces_SKU"].fillna("").str.strip()
    has_rep = rep_id != ""
    rep.issue(sec, "zero-history test SKUs with Replaces_SKU filled", int(has_rep.sum()),
              note=f"of {len(zm)} zero-history SKUs in sku_master",
              sample=zm[has_rep], cols=["SKU_ID", "Launch_Date", "Replaces_SKU", "Lifecycle_Status", "SKU_Description"])
    rep.issue(sec, "zero-history test SKUs with NO Replaces_SKU", int((~has_rep).sum()),
              sample=zm[~has_rep], cols=["SKU_ID", "Launch_Date", "Replaces_SKU", "Lifecycle_Status", "SKU_Description"])
    rep_in_train = rep_id.isin(tr_ids) & has_rep
    rep.issue(sec, "zero-history test SKUs whose Replaces_SKU has train history", int(rep_in_train.sum()),
              sample=zm[rep_in_train], cols=["SKU_ID", "Replaces_SKU", "Launch_Date"])

    for label, ids in [
        ("test raw SKU_ID labels not in sku_master (before canonicalisation)", te_ids - ma_ids),
        ("train raw SKU_ID labels not in sku_master (before canonicalisation)", tr_ids - ma_ids),
        ("inventory SKUs not in sku_master", iv_ids - ma_ids),
        ("inventory SKUs not in train", iv_ids - tr_ids),
        ("sku_master SKUs with no train rows", ma_ids - tr_ids),
        ("sku_master SKUs with no train or test rows", ma_ids - tr_ids - te_ids),
    ]:
        rep.issue(sec, label, len(ids), sample=pd.DataFrame({"SKU_ID": sorted(ids)}))
    replaced = master["Replaces_SKU"].fillna("").str.strip()
    dangling = (replaced != "") & ~replaced.isin(ma_ids)
    rep.issue(sec, "sku_master: Replaces_SKU not found in sku_master", int(dangling.sum()),
              sample=master[dangling], cols=["SKU_ID", "Replaces_SKU", "Lifecycle_Status"])


def hierarchy_checks(rep: Report, dfs: dict[str, pd.DataFrame]) -> None:
    sec = "D"
    frames = []
    for name in ["train", "test", "sku_master"]:
        d = dfs[name][["SKU_ID", "Product_Family", "Business_Unit"]].copy()
        for c in ["SKU_ID", "Product_Family", "Business_Unit"]:
            d[c] = d[c].str.strip()
        d["source"] = name
        frames.append(d)
    allh = pd.concat(frames, ignore_index=True)
    for col in ["Product_Family", "Business_Unit"]:
        nun = allh.groupby("SKU_ID")[col].nunique(dropna=True)
        bad = nun[nun > 1].index
        rep.issue(sec, f"SKU_ID maps to more than one {col} (train/test/master)", len(bad),
                  sample=allh[allh["SKU_ID"].isin(bad)].sort_values(["SKU_ID", "source"]),
                  cols=["SKU_ID", "source", "Product_Family", "Business_Unit"])
    fam = allh.groupby("Product_Family")["Business_Unit"].nunique(dropna=True)
    bad_f = fam[fam > 1].index
    rep.issue(sec, "Product_Family maps to more than one Business_Unit", len(bad_f),
              sample=allh[allh["Product_Family"].isin(bad_f)].sort_values(["Product_Family", "source"]),
              cols=["Product_Family", "Business_Unit", "source", "SKU_ID"])


def lifecycle_checks(rep: Report, train: pd.DataFrame, test: pd.DataFrame, master: pd.DataFrame) -> None:
    sec = "D"
    m = (master.assign(_launch=parse_month_start(master["Launch_Date"]),
                       _eol=parse_month_start(master["EOL_Date"]))
         [["SKU_ID", "Lifecycle_Status", "Launch_Date", "EOL_Date", "_launch", "_eol"]]
         .drop_duplicates("SKU_ID"))
    cols = ["Date", "SKU_ID", "Region", "Units_Sold", "Launch_Date", "EOL_Date", "Lifecycle_Status"]

    sales = train[to_num(train["Units_Sold"]) > 0]
    tr_m = sales.assign(_m=parse_month_start(sales["Date"])).merge(m, on="SKU_ID", how="left")
    before = tr_m["_launch"].notna() & (tr_m["_m"] < tr_m["_launch"])
    after = tr_m["_eol"].notna() & (tr_m["_m"] > tr_m["_eol"])
    rep.issue(sec, "train sales (Units_Sold>0) before Launch_Date", int(before.sum()),
              sample=tr_m[before], cols=cols)
    rep.issue(sec, "train sales (Units_Sold>0) after EOL_Date", int(after.sum()),
              sample=tr_m[after], cols=cols)

    te_m = test.assign(_m=parse_month_start(test["Date"])).merge(m, on="SKU_ID", how="left")
    te_before = te_m["_launch"].notna() & (te_m["_m"] < te_m["_launch"])
    te_after = te_m["_eol"].notna() & (te_m["_m"] > te_m["_eol"])
    rep.issue(sec, "test rows before Launch_Date", int(te_before.sum()),
              sample=te_m[te_before], cols=["Date", "SKU_ID", "Region", "Launch_Date", "Lifecycle_Status"])
    rep.issue(sec, "test rows after EOL_Date", int(te_after.sum()),
              sample=te_m[te_after], cols=["Date", "SKU_ID", "Region", "EOL_Date", "Lifecycle_Status"])

    ct = pd.crosstab(master["Lifecycle_Status"].fillna("<blank>"),
                     master["EOL_Date"].fillna("").str.strip().ne("").map({True: "EOL set", False: "EOL blank"}))
    rep.info(sec, "sku_master Lifecycle_Status x EOL_Date presence", ct.to_dict())
    no_eol = m["Lifecycle_Status"].isin(["Discontinued", "EOL Announced"]) & m["_eol"].isna()
    rep.issue(sec, "Discontinued / EOL Announced SKUs with no EOL_Date", int(no_eol.sum()),
              sample=m[no_eol], cols=["SKU_ID", "Lifecycle_Status", "Launch_Date", "EOL_Date"])
    plan_past = m["Lifecycle_Status"].eq("Planned Launch") & (m["_launch"] <= TRAIN_MONTHS[-1])
    rep.issue(sec, "Planned Launch SKUs whose Launch_Date is on/before 2026-10", int(plan_past.sum()),
              sample=m[plan_past], cols=["SKU_ID", "Lifecycle_Status", "Launch_Date", "EOL_Date"])
    active_eol = m["Lifecycle_Status"].eq("Active") & m["_eol"].notna() & (m["_eol"] <= TRAIN_MONTHS[-1])
    rep.issue(sec, "Active SKUs whose EOL_Date is on/before 2026-10", int(active_eol.sum()),
              sample=m[active_eol], cols=["SKU_ID", "Lifecycle_Status", "Launch_Date", "EOL_Date"])


def inventory_checks(rep: Report, inv: pd.DataFrame, train: pd.DataFrame) -> None:
    sec = "D"
    cols = ["Requested_Units", "Carried_In_Units", "Shipped_Units", "Backordered_Units", "Lost_Units"]
    n = {c: to_num(inv[c]) for c in cols}
    for c in cols:
        bad = inv[c].notna() & n[c].isna()
        rep.issue(sec, f"inventory {c}: non-numeric", int(bad.sum()), sample=inv[bad], cols=ctx(inv, c))

    # Identity from the task: Requested + Carried_In - Shipped - Backordered == Lost.
    resid = n["Requested_Units"] + n["Carried_In_Units"] - n["Shipped_Units"] - n["Backordered_Units"] - n["Lost_Units"]
    checkable = resid.notna()
    mis = checkable & (resid != 0)
    rep.issue(sec, "inventory: Requested+Carried_In-Shipped-Backordered != Lost_Units", int(mis.sum()),
              note=f"of {int(checkable.sum()):,} checkable rows",
              sample=inv[mis].assign(_residual=resid[mis]), cols=FILE_KEYS + cols + ["_residual"])

    inv_dup = inv.duplicated(FILE_KEYS, keep=False)
    rep.issue(sec, "inventory: duplicate (Date,SKU_ID,Region) rows", int(inv_dup.sum()),
              sample=inv[inv_dup].sort_values(FILE_KEYS), cols=FILE_KEYS + ["Requested_Units", "Shipped_Units", "Lost_Units"])

    tr = train[FILE_KEYS + ["Units_Sold"]].assign(_units=lambda x: to_num(x["Units_Sold"]))[FILE_KEYS + ["_units"]]
    n_tr_dup = int(tr.duplicated(FILE_KEYS).sum())
    tr = tr.drop_duplicates(FILE_KEYS, keep="last")
    inv_k = inv[FILE_KEYS].assign(_shipped=n["Shipped_Units"])
    j = inv_k.merge(tr, on=FILE_KEYS, how="left", indicator=True)
    matched = j["_merge"].eq("both")
    rep.issue(sec, "inventory rows with no train row for (Date,SKU_ID,Region)", int((~matched).sum()),
              sample=j[~matched], cols=FILE_KEYS + ["_shipped"])
    eq = matched & (j["_shipped"] == j["_units"])
    mism = matched & ~eq
    rep.issue(sec, "matched rows: Shipped_Units != train Units_Sold", int(mism.sum()),
              note=f"{int(eq.sum()):,} equal of {int(matched.sum()):,} matched; train key duplicates dropped={n_tr_dup}",
              sample=j[mism], cols=FILE_KEYS + ["_shipped", "_units"])


def macro_checks(rep: Report, macro: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame) -> None:
    sec = "D"
    macro = macro.assign(_d=parse_month_start(macro["Date"])).sort_values("_d")
    val_cols = ["ISM_Manufacturing_PMI", "Auto_Production_YoY_Pct", "Vehicle_Inventory_Days",
                "Raw_Material_Cost_Index", "New_Vehicle_Orders_Index", "Industrial_Util_Rate_Pct",
                "Fuel_Price_Index", "EV_Adoption_Index"]
    num = {c: to_num(macro[c]) for c in val_cols}
    for c in val_cols:
        nn = num[c].isna()
        rep.issue(sec, f"macro {c}: null or non-numeric", int(nn.sum()), sample=macro[nn], cols=["Date", c])

    # Plausibility rules: PMI and utilisation are percentages/scores in 0-100; indices and day counts are >= 0.
    rules = {
        "ISM_Manufacturing_PMI": (lambda x: (x < 0) | (x > 100), "outside 0-100"),
        "Industrial_Util_Rate_Pct": (lambda x: (x < 0) | (x > 100), "outside 0-100"),
        "Vehicle_Inventory_Days": (lambda x: x < 0, "negative"),
        "Raw_Material_Cost_Index": (lambda x: x <= 0, "zero or negative"),
        "New_Vehicle_Orders_Index": (lambda x: x < 0, "negative"),
        "Fuel_Price_Index": (lambda x: x <= 0, "zero or negative"),
        "EV_Adoption_Index": (lambda x: x < 0, "negative"),
    }
    for c, (rule, text) in rules.items():
        bad = rule(num[c]) & num[c].notna()
        rep.issue(sec, f"macro {c}: impossible value ({text})", int(bad.sum()),
                  sample=macro[bad], cols=["Date", c])
    rep.info(sec, "Auto_Production_YoY_Pct range (no plausibility rule applied)",
             {"min": num["Auto_Production_YoY_Pct"].min(), "max": num["Auto_Production_YoY_Pct"].max()})

    for c in val_cols:
        d = num[c].diff()
        med = d.median()
        mad = (d - med).abs().median()
        if pd.notna(mad) and mad > 0:
            z = 0.6745 * (d - med) / mad
        else:
            z = pd.Series(0.0, index=d.index)
        spike = z.abs() > 5
        zz = z[spike].round(2)
        ordered = zz.abs().sort_values(ascending=False).index
        rep.issue(sec, f"macro {c}: month-over-month spike (|robust z| > 5)", int(spike.sum()),
                  sample=macro.loc[ordered].assign(_z=zz.loc[ordered]), cols=["Date", c, "_z"])

    present = set(macro["_d"].dropna())
    missing = [m for m in MACRO_MONTHS if m not in present]
    rep.issue(sec, "macro: months missing from 2019-01..2028-05", len(missing),
              sample=pd.DataFrame({"missing_month": [m.strftime("%Y-%m") for m in missing]}))
    dup = macro["_d"].notna() & macro["_d"].duplicated(keep=False)
    rep.issue(sec, "macro: rows sharing a month", int(dup.sum()),
              sample=macro[dup], cols=["Date", "Year", "Month", "ISM_Manufacturing_PMI"])
    out_rng = macro["_d"].notna() & ((macro["_d"] < MACRO_MONTHS[0]) | (macro["_d"] > MACRO_MONTHS[-1]))
    rep.issue(sec, "macro: rows outside 2019-01..2028-05", int(out_rng.sum()),
              sample=macro[out_rng], cols=["Date", "Year", "Month"])
    rep.info(sec, "macro rows vs expected months", f"{len(macro)} rows vs {len(MACRO_MONTHS)} expected months")
    tr_d = parse_month_start(train["Date"])
    te_d = parse_month_start(test["Date"])
    rep.info(sec, "train date span vs macro span",
             f"train {fmt_ts(tr_d.min())}..{fmt_ts(tr_d.max())}; test {fmt_ts(te_d.min())}..{fmt_ts(te_d.max())}; "
             f"macro {fmt_ts(macro['_d'].min())}..{fmt_ts(macro['_d'].max())}")


def events_checks(rep: Report, ev: pd.DataFrame) -> None:
    sec = "D"
    s = parse_month_start(ev["Start_Date"])
    e = parse_month_start(ev["End_Date"])
    open_ended = ev["End_Date"].isna() | (ev["End_Date"].str.strip() == "")
    cols = ["Event_ID", "Start_Date", "End_Date", "Scope_Type", "Scope_Value", "Event_Type"]
    rep.issue(sec, "events: open-ended (blank End_Date)", int(open_ended.sum()),
              sample=ev[open_ended], cols=cols)
    bad_order = s.notna() & e.notna() & (e < s)
    rep.issue(sec, "events: End_Date before Start_Date", int(bad_order.sum()),
              sample=ev[bad_order], cols=cols)
    win_s, win_e = TEST_MONTHS[0], TEST_MONTHS[-1]
    active = s.notna() & (s <= win_e) & (open_ended | (e >= win_s))
    rep.issue(sec, "events overlapping the test window 2026-11..2028-05", int(active.sum()),
              note="all IDs in JSON all_rows", sample=ev[active], cols=cols,
              all_rows=ev.loc[active, "Event_ID"].tolist())
    rep.info(sec, "events Scope_Value counts", {k: int(v) for k, v in ev["Scope_Value"].fillna("<blank>").value_counts().head(12).items()})


def submission_checks(rep: Report, dfs: dict[str, pd.DataFrame]) -> None:
    sec = "D"
    ss = dfs["sample_submission"]
    test_keys = dfs["test"][FILE_KEYS].drop_duplicates()
    m = ss[FILE_KEYS].merge(test_keys, on=FILE_KEYS, how="left", indicator=True)
    rep.issue(sec, "sample_submission keys not found in test.csv", int((m["_merge"] == "left_only").sum()),
              sample=ss[m["_merge"].values == "left_only"], cols=FILE_KEYS + ["Units_Sold_Forecast"])
    rep.info(sec, "sample_submission rows vs test rows", f"{len(ss)} vs {len(dfs['test'])}")


# ----------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------
# ----------------------------------------------------------------------------
# Canonicalisation (analysis only: panel, join and lifecycle checks use these)
# Raw files are never written. Every mapping is printed so it can be verified.
# ----------------------------------------------------------------------------
REGION_CANON = {
    "asiapacific": "Asia Pacific", "apac": "Asia Pacific",
    "europe": "Europe", "eu": "Europe",
    "india": "India",
    "latinamerica": "Latin America", "latam": "Latin America",
    "northamerica": "North America", "namerica": "North America",
    "na": "North America",
    "middleeastandafrica": "Middle East & Africa",
    "middleeastafrica": "Middle East & Africa",
    "mea": "Middle East & Africa",
}


def canon_region(s: pd.Series) -> pd.Series:
    key = s.str.lower().str.replace(r"[^a-z]", "", regex=True)
    return key.map(REGION_CANON)


def canon_sku(s: pd.Series) -> pd.Series:
    st = s.str.strip().str.upper().str.replace("_", "-", regex=False)
    return st.str.replace(r"^([A-Z]{3})-?(\d{1,3})$",
                          lambda m: f"{m.group(1)}-{int(m.group(2)):03d}", regex=True)


def canonical_month(s: pd.Series) -> pd.Series:
    """Parse YYYY-MM, YYYY-MM-DD, YYYY/MM, MM/YYYY, MM-YYYY, 'Mon YYYY', 'Mon-YYYY' to month start."""
    st = s.str.strip()
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    a = st.str.extract(r"^(\d{4})[-/](\d{2})(?:-\d{2})?$")
    ok = a[0].notna()
    out[ok] = pd.to_datetime(a.loc[ok, 0] + "-" + a.loc[ok, 1] + "-01", format="%Y-%m-%d", errors="coerce")
    b = st.str.extract(r"^(\d{2})[-/](\d{4})$")
    ok = b[0].notna()
    out[ok] = pd.to_datetime(b.loc[ok, 1] + "-" + b.loc[ok, 0] + "-01", format="%Y-%m-%d", errors="coerce")
    c = st.str.extract(r"^([A-Za-z]{3})[ -](\d{4})$")
    ok = c[0].notna()
    out[ok] = pd.to_datetime("01 " + c.loc[ok, 0] + " " + c.loc[ok, 1], format="%d %b %Y", errors="coerce")
    return out


def canonicalize(df: pd.DataFrame) -> pd.DataFrame:
    """Copy with canonical SKU_ID, Region and Date ('YYYY-MM'). Analysis only."""
    out = df.copy()
    out["SKU_ID"] = canon_sku(out["SKU_ID"])
    out["Region"] = canon_region(out["Region"])
    out["Date"] = canonical_month(out["Date"]).dt.strftime("%Y-%m")
    return out


def shape_checks(rep: Report, dfs: dict[str, pd.DataFrame]) -> None:
    """Pattern shapes (digits -> 9, letters -> A) for SKU_ID and Date columns."""
    sec = "A"

    def shape(s: pd.Series) -> pd.Series:
        return (s.fillna("<NA>").str.replace(r"[0-9]", "9", regex=True)
                 .str.replace(r"[A-Za-z]", "A", regex=True))

    for name in ["train", "test", "inventory_stockouts", "sku_master"]:
        df = dfs[name]
        s = df["SKU_ID"]
        bad = ~s.fillna("").str.fullmatch(r"[A-Z]{3}-\d{3}")
        rep.info(sec, f"{name}.SKU_ID shapes", {k: int(v) for k, v in shape(s).value_counts().head(8).items()})
        rep.issue(sec, f"{name}: SKU_ID not in canonical form AAA-999", int(bad.sum()),
                  sample=df[bad], cols=ctx(df, "SKU_ID"))
    for name, cols in DATE_COLS.items():
        for col in cols:
            rep.info(sec, f"{name}.{col} shapes",
                     {k: int(v) for k, v in shape(dfs[name][col]).value_counts().head(8).items()})


def canonical_key_checks(rep: Report, dfs: dict[str, pd.DataFrame], train_c: pd.DataFrame, test_c: pd.DataFrame) -> None:
    sec = "B"
    reg_raw = dfs["train"]["Region"].dropna()
    cw = pd.DataFrame({"raw": reg_raw, "canon": canon_region(reg_raw)})
    unmapped = cw["canon"].isna()
    rep.issue(sec, "train: Region labels with no canonical match", int(unmapped.sum()),
              sample=dfs["train"].loc[cw.index[unmapped]], cols=["Record_ID", "Date", "SKU_ID", "Region"])
    counts = cw.groupby(["raw", "canon"], dropna=False).size()
    rep.info(sec, "Region crosswalk raw -> canonical (row counts)",
             {f"{r} -> {c}": int(n) for (r, c), n in counts.items()})
    ma = set(dfs["sku_master"]["SKU_ID"].dropna().str.strip())
    for name, df in [("train", train_c), ("test", test_c)]:
        ids = set(df["SKU_ID"].dropna())
        rep.issue(sec, f"{name}: canonical SKU_ID not in sku_master", len(ids - ma),
                  sample=pd.DataFrame({"SKU_ID": sorted(ids - ma)}))
        dup = df.duplicated(FILE_KEYS, keep=False)
        rep.issue(sec, f"{name}: (Date,SKU_ID,Region) duplicates after canonicalising labels", int(dup.sum()),
                  note=f"{int(df.duplicated(FILE_KEYS).sum())} excess rows",
                  sample=df[dup].sort_values(FILE_KEYS))
        bad_d = df["Date"].isna()
        rep.issue(sec, f"{name}: Date unparseable even after canonicalising", int(bad_d.sum()),
                  sample=df[bad_d], cols=ctx(df, "Date"))
        window = TRAIN_MONTHS if name == "train" else TEST_MONTHS
        d = pd.to_datetime(df["Date"] + "-01", format="%Y-%m-%d", errors="coerce")
        outside = d.notna() & ((d < window[0]) | (d > window[-1]))
        rep.issue(sec, f"{name}: Date outside expected window {window[0]:%Y-%m}..{window[-1]:%Y-%m}", int(outside.sum()),
                  note=f"min {df['Date'].min()} max {df['Date'].max()}",
                  sample=df[outside].sort_values("Date"), cols=ctx(df, "Date"))


def resolve(p: str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Read-only EDA profiling for the Celeris dataset.")
    p.add_argument("--raw-dir", default="data/raw")
    p.add_argument("--out-dir", default="outputs/eda")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    raw_dir = resolve(args.raw_dir)
    out_dir = resolve(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)

    rep = Report()
    print(f"Raw dir: {raw_dir}")
    dfs = load_raw(raw_dir)

    rep.header("A. BASIC SCHEMA & HEALTH")
    profiles = profile_columns(dfs)
    profiles.to_csv(out_dir / "column_profiles.csv", index=False)
    schema_checks(rep, dfs)
    shape_checks(rep, dfs)
    date_checks(rep, dfs)
    categorical_checks(rep, dfs)
    customer_checks(rep, dfs)

    rep.header("B. GRAIN, KEYS & DUPLICATES")
    record_id_checks(rep, dfs["train"])
    train_clean = dedupe_record_id(rep, dfs["train"])
    train_c = canonicalize(train_clean)
    test_c = canonicalize(dfs["test"])
    inv_c = canonicalize(dfs["inventory_stockouts"])
    canonical_key_checks(rep, dfs, train_c, test_c)
    key_duplicate_checks(rep, dfs["train"], train_clean, dfs["test"])
    year_month_checks(rep, dfs["train"], dfs["test"], dfs["macro_indicators"])
    panel_checks(rep, train_c, test_c, dfs["sku_master"])

    rep.header(f"C. NUMERIC, PRICE & RECONCILIATION (train after dedupe: {len(train_clean):,} rows)")
    numeric_checks(rep, train_clean)
    price_checks(rep, train_c)

    rep.header("D. CROSS-FILE INTEGRITY & BUSINESS RULES")
    sku_checks(rep, dfs)
    hierarchy_checks(rep, dfs)
    lifecycle_checks(rep, train_c, test_c, dfs["sku_master"])
    inventory_checks(rep, inv_c, train_c)
    macro_checks(rep, dfs["macro_indicators"], train_clean, dfs["test"])
    events_checks(rep, dfs["events_calendar"])
    submission_checks(rep, dfs)

    n_flag = sum(1 for c in rep.checks if c["count"] > 0)
    print(f"\nDone: {len(rep.checks)} checks, {n_flag} with count > 0.")
    summary = {
        "generated_by": "src/01_eda_profile.py",
        "raw_dir": str(raw_dir),
        "row_counts": {name: len(df) for name, df in dfs.items()},
        "info": rep.info_,
        "checks": rep.checks,
    }
    with open(out_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(_clean(summary), f, indent=2, default=str)
    print(f"Wrote {out_dir / 'eda_summary.json'}")
    print(f"Wrote {out_dir / 'column_profiles.csv'}")


if __name__ == "__main__":
    main()
