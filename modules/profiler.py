"""Dataset profiling: column roles, missing values, duplicates, outliers, unusual values."""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
from pandas.api.types import (is_bool_dtype, is_datetime64_any_dtype, is_integer_dtype,
                              is_numeric_dtype)

from .utils import coerce_numeric_series, try_parse_datetime

_ID_EXACT = {"id", "uuid", "guid", "index", "idx", "key", "rowid", "row_id", "sr no", "sr.no",
             "s.no", "sno", "serial no"}


def looks_like_id_name(name) -> bool:
    n = str(name).strip()
    low = n.lower()
    if low in _ID_EXACT:
        return True
    if re.search(r"(_|\s|-|\.)id$", low) or low.startswith("id_") or low.endswith(("_uuid", "_guid")):
        return True
    if re.search(r"[a-z0-9]ID$", n):  # CustomerID, OrderID
        return True
    return False


def analyze_columns(df: pd.DataFrame):
    """Return (roles, notes). roles: dict of lists for numeric/categorical/datetime/boolean/text/id."""
    roles = {k: [] for k in ("numeric", "categorical", "datetime", "boolean", "text", "id")}
    notes = {}
    for c in df.columns:
        s = df[c]
        if is_datetime64_any_dtype(s):
            roles["datetime"].append(c)
            continue
        if is_bool_dtype(s):
            roles["boolean"].append(c)
            continue
        nn = int(s.notna().sum())
        nun = int(s.nunique(dropna=True))
        ratio = nun / nn if nn else 0.0
        if is_numeric_dtype(s):
            if nn >= 20 and ratio > 0.98 and is_integer_dtype(s) and looks_like_id_name(c):
                roles["id"].append(c)
            else:
                roles["numeric"].append(c)
            continue
        if coerce_numeric_series(s) is not None:
            roles["numeric"].append(c)
            notes[c] = "numbers stored as text"
            continue
        if try_parse_datetime(s) is not None:
            roles["datetime"].append(c)
            notes[c] = "dates stored as text"
            continue
        avg_len = s.dropna().astype(str).str.len().mean() if nn else 0
        if nn >= 20 and ratio > 0.9 and avg_len > 40:
            roles["text"].append(c)
        elif nn >= 20 and ratio > 0.98:
            roles["id"].append(c)
        elif nn >= 20 and looks_like_id_name(c) and ratio > 0.9:
            roles["id"].append(c)
        else:
            roles["categorical"].append(c)
    return roles, notes


def column_roles(df: pd.DataFrame) -> dict:
    return analyze_columns(df)[0]


def outlier_table(df: pd.DataFrame, cols) -> pd.DataFrame:
    rows = []
    for c in cols:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if s.nunique() <= 5 or len(s) < 8:
            continue
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((s < lo) | (s > hi)).sum())
        rows.append({"Column": c, "Outliers": n_out, "Outlier %": round(100 * n_out / len(s), 2),
                     "Lower bound": round(float(lo), 3), "Upper bound": round(float(hi), 3),
                     "Min": round(float(s.min()), 3), "Max": round(float(s.max()), 3)})
    out = pd.DataFrame(rows, columns=["Column", "Outliers", "Outlier %", "Lower bound", "Upper bound", "Min", "Max"])
    if not out.empty:
        out = out.sort_values("Outliers", ascending=False).reset_index(drop=True)
    return out


def _unusual_values(df: pd.DataFrame, roles: dict) -> list:
    issues = []
    n = len(df)
    for c in df.columns:
        s = df[c]
        nun = s.nunique(dropna=True)
        miss = s.isna().mean()
        if nun <= 1 and n > 1:
            issues.append({"Column": c, "Issue": "Constant column",
                           "Detail": "Only one distinct value - carries no information.", "Severity": "warn"})
        if miss > 0.5:
            issues.append({"Column": c, "Issue": "Mostly missing",
                           "Detail": f"{miss:.0%} of values are missing.", "Severity": "high"})
    for c in roles["numeric"]:
        s = pd.to_numeric(df[c], errors="coerce")
        nn = s.dropna()
        if nn.empty:
            continue
        neg = int((nn < 0).sum())
        if 0 < neg and neg / len(nn) < 0.05:
            issues.append({"Column": c, "Issue": "Unexpected negatives",
                           "Detail": f"{neg} negative value(s) in a column that is otherwise non-negative.",
                           "Severity": "warn"})
        inf = int(np.isinf(nn).sum())
        if inf:
            issues.append({"Column": c, "Issue": "Infinite values", "Detail": f"{inf} infinite value(s).",
                           "Severity": "high"})
        zeros = (nn == 0).mean()
        if zeros > 0.5 and nn.nunique() > 2:
            issues.append({"Column": c, "Issue": "Zero-heavy",
                           "Detail": f"{zeros:.0%} of values are exactly 0.", "Severity": "info"})
    for c in roles["categorical"] + roles["id"] + roles["text"]:
        s = df[c].dropna().astype(str)
        if s.empty:
            continue
        padded = int((s != s.str.strip()).sum())
        if padded:
            issues.append({"Column": c, "Issue": "Extra whitespace",
                           "Detail": f"{padded} value(s) have leading/trailing spaces.", "Severity": "info"})
        if c in roles["categorical"]:
            norm = s.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
            if norm.nunique() < s.nunique():
                issues.append({"Column": c, "Issue": "Inconsistent spelling/case",
                               "Detail": f"{s.nunique()} distinct labels collapse to {norm.nunique()} "
                                         f"after normalising case/spaces.", "Severity": "warn"})
            if s.nunique() > 50:
                issues.append({"Column": c, "Issue": "High cardinality",
                               "Detail": f"{s.nunique()} distinct categories.", "Severity": "info"})
        ph = int(s.str.strip().str.lower().isin({"na", "n/a", "null", "none", "nil", "-", "--", "?",
                                                   "missing", "nan"}).sum())
        if ph:
            issues.append({"Column": c, "Issue": "Placeholder missing values",
                           "Detail": f"{ph} cell(s) contain tokens like 'N/A' or '-'.", "Severity": "warn"})
    return issues


def profile_dataset(df: pd.DataFrame) -> dict:
    roles, notes = analyze_columns(df)
    n_rows, n_cols = df.shape
    miss_cells = int(df.isna().sum().sum())
    dup = int(df.duplicated().sum())

    label = {}
    for k, nice in (("numeric", "Numeric"), ("categorical", "Categorical"), ("datetime", "Datetime"),
                    ("boolean", "Boolean"), ("text", "Free text"), ("id", "Identifier")):
        for c in roles[k]:
            label[c] = nice + (" (stored as text)" if c in notes else "")

    rows = []
    for c in df.columns:
        s = df[c]
        nn = s.dropna()
        ex = str(nn.iloc[0])[:30] if len(nn) else ""
        rows.append({"Column": c, "Detected type": label.get(c, "?"), "Pandas dtype": str(s.dtype),
                     "Non-null": int(s.notna().sum()), "Missing": int(s.isna().sum()),
                     "Missing %": round(100 * s.isna().mean(), 2), "Unique": int(s.nunique(dropna=True)),
                     "Example": ex})
    columns = pd.DataFrame(rows)
    missing = (columns[columns["Missing"] > 0][["Column", "Missing", "Missing %"]]
               .sort_values("Missing", ascending=False).reset_index(drop=True))

    numeric_cols = [c for c in roles["numeric"] if is_numeric_dtype(df[c])]
    return {
        "rows": n_rows, "cols": n_cols,
        "memory_mb": float(df.memory_usage(deep=True).sum() / 1e6),
        "missing_cells": miss_cells,
        "missing_pct": 100 * miss_cells / max(n_rows * n_cols, 1),
        "duplicates": dup, "duplicate_pct": 100 * dup / max(n_rows, 1),
        "roles": roles, "notes": notes,
        "columns": columns, "missing": missing,
        "outliers": outlier_table(df, numeric_cols),
        "unusual": _unusual_values(df, roles),
    }


def describe_dataset(df: pd.DataFrame, prof: dict) -> str:
    r = prof["roles"]
    parts = [f"This dataset has **{prof['rows']:,} rows** and **{prof['cols']} columns**: "
             f"{len(r['numeric'])} numeric, {len(r['categorical']) + len(r['boolean'])} categorical, "
             f"{len(r['datetime'])} date/time, {len(r['id'])} identifier and {len(r['text'])} free-text column(s)."]
    if r["id"]:
        parts.append("Identifier-like columns (" + ", ".join(f"`{c}`" for c in r["id"][:5]) +
                     ") are kept in the data but excluded from modelling.")
    if r["datetime"]:
        parts.append("Date columns (" + ", ".join(f"`{c}`" for c in r["datetime"][:3]) +
                     ") enable trend / seasonality analysis.")
    if prof["missing_cells"]:
        worst = prof["missing"].head(3)
        parts.append(f"**{prof['missing_pct']:.2f}%** of cells are missing, most in " +
                     ", ".join(f"`{a}` ({b:.1f}%)" for a, b in zip(worst["Column"], worst["Missing %"])) + ".")
    else:
        parts.append("No missing values were found.")
    if prof["duplicates"]:
        parts.append(f"**{prof['duplicates']:,} duplicate rows** ({prof['duplicate_pct']:.2f}%) were detected.")
    if not prof["outliers"].empty:
        top = prof["outliers"].head(3)
        parts.append("Most outliers (IQR rule): " +
                     ", ".join(f"`{a}` ({b})" for a, b in zip(top["Column"], top["Outliers"])) + ".")
    if prof["unusual"]:
        parts.append(f"**{len(prof['unusual'])} data-quality flag(s)** were raised - see the "
                     f"*Outliers & unusual values* tab.")
    return "\n\n".join(parts)
