"""Smart data cleaning + ML-ready dataset preparation."""
from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Optional

import numpy as np
import pandas as pd
from pandas.api.types import is_datetime64_any_dtype, is_numeric_dtype, is_bool_dtype

from .profiler import analyze_columns
from .utils import PLACEHOLDER_TOKENS, coerce_numeric_series, is_text_like, try_parse_datetime


@dataclass
class CleanOptions:
    placeholders_to_nan: bool = True      # 'N/A', '-', 'null' ... -> missing
    standardize_text: bool = True         # trim spaces, unify upper/lower-case variants
    fix_types: bool = True                # '$1,200' -> 1200 ; '2024-01-05' text -> datetime
    drop_duplicates: bool = True
    missing_col_threshold: float = 0.6    # drop columns with more than this share missing
    numeric_impute: str = "median"        # median | mean | zero | drop_rows
    categorical_impute: str = "mode"      # mode | unknown | drop_rows
    outlier_method: str = "none"          # none | cap | remove
    drop_id_columns: bool = False
    target: Optional[str] = None

    def to_dict(self):
        return asdict(self)


def clean_dataset(df: pd.DataFrame, opts: Optional[CleanOptions] = None):
    """Return (clean_df, log, stats). Never mutates the input."""
    opts = opts or CleanOptions()
    out = df.copy()
    log: list[str] = []
    rows_before, cols_before = out.shape
    missing_before = int(out.isna().sum().sum())
    target = opts.target if opts.target in out.columns else None

    # 1) placeholder tokens -> NaN
    if opts.placeholders_to_nan:
        for c in out.columns:
            if is_text_like(out[c]):
                s = out[c]
                mask = s.notna() & s.astype(str).str.strip().str.lower().isin(PLACEHOLDER_TOKENS)
                n = int(mask.sum())
                if n:
                    out[c] = s.where(~mask, np.nan)
                    log.append(f"Converted {n} placeholder value(s) (e.g. 'N/A', '-') in '{c}' to missing.")

    # 2) text standardisation
    if opts.standardize_text:
        for c in out.columns:
            if not is_text_like(out[c]):
                continue
            s = out[c]
            mask = s.notna()
            if not mask.any():
                continue
            orig = s[mask].astype(str)
            st = orig.str.strip().str.replace(r"\s+", " ", regex=True)
            new = st
            if st.nunique() <= 1000:
                key = st.str.lower()
                canon = st.groupby(key).agg(lambda x: x.value_counts().idxmax())
                new = key.map(canon)
            changed = int((new != orig).sum())
            if changed:
                col = s.astype(object).copy()
                col[mask] = new.to_numpy()
                out[c] = col
                log.append(f"Standardised spacing/capitalisation in '{c}' ({changed} value(s) changed).")

    # 3) type repair
    if opts.fix_types:
        for c in list(out.columns):
            if not is_text_like(out[c]):
                continue
            num = coerce_numeric_series(out[c])
            if num is not None:
                out[c] = num
                log.append(f"Converted '{c}' from text to numeric.")
                continue
            dt = try_parse_datetime(out[c])
            if dt is not None:
                out[c] = dt
                log.append(f"Converted '{c}' from text to datetime.")

    # 4) infinities -> NaN
    num_cols_now = [c for c in out.columns if is_numeric_dtype(out[c]) and not is_bool_dtype(out[c])]
    for c in num_cols_now:
        inf = int(np.isinf(pd.to_numeric(out[c], errors="coerce")).sum())
        if inf:
            out[c] = out[c].replace([np.inf, -np.inf], np.nan)
            log.append(f"Replaced {inf} infinite value(s) in '{c}' with missing.")

    # 5) duplicates
    dups = 0
    if opts.drop_duplicates:
        dups = int(out.duplicated().sum())
        if dups:
            out = out.drop_duplicates().reset_index(drop=True)
            log.append(f"Removed {dups} duplicate row(s).")

    # 6) rows with missing target are unusable for supervised learning
    if target is not None:
        n_tmiss = int(out[target].isna().sum())
        if n_tmiss:
            out = out[out[target].notna()].reset_index(drop=True)
            log.append(f"Dropped {n_tmiss} row(s) with a missing target ('{target}').")

    # 7) drop mostly-empty columns
    for c in list(out.columns):
        if c == target:
            continue
        share = out[c].isna().mean()
        if share > opts.missing_col_threshold:
            out = out.drop(columns=[c])
            log.append(f"Dropped column '{c}' ({share:.0%} missing, above the {opts.missing_col_threshold:.0%} limit).")

    # 8) optional ID columns
    roles, _ = analyze_columns(out)
    if opts.drop_id_columns:
        for c in roles["id"]:
            if c != target:
                out = out.drop(columns=[c])
                log.append(f"Dropped identifier-like column '{c}'.")
        roles, _ = analyze_columns(out)

    # 9) missing-value treatment
    num_cols = [c for c in roles["numeric"] if c != target]
    cat_cols = [c for c in roles["categorical"] + roles["boolean"] + roles["id"] + roles["text"] if c != target]
    if opts.numeric_impute == "drop_rows":
        cols = [c for c in num_cols if out[c].isna().any()]
        if cols:
            n0 = len(out)
            out = out.dropna(subset=cols).reset_index(drop=True)
            log.append(f"Dropped {n0 - len(out)} row(s) with missing numeric values.")
    else:
        for c in num_cols:
            n = int(out[c].isna().sum())
            if not n:
                continue
            if opts.numeric_impute == "mean":
                val, nm = out[c].mean(), "mean"
            elif opts.numeric_impute == "zero":
                val, nm = 0, "0"
            else:
                val, nm = out[c].median(), "median"
            out[c] = out[c].fillna(val)
            log.append(f"Filled {n} missing value(s) in '{c}' with the {nm}.")
    if opts.categorical_impute == "drop_rows":
        cols = [c for c in cat_cols if out[c].isna().any()]
        if cols:
            n0 = len(out)
            out = out.dropna(subset=cols).reset_index(drop=True)
            log.append(f"Dropped {n0 - len(out)} row(s) with missing categorical values.")
    else:
        for c in cat_cols:
            n = int(out[c].isna().sum())
            if not n:
                continue
            if opts.categorical_impute == "unknown" or out[c].mode(dropna=True).empty:
                val, nm = "Unknown", "'Unknown'"
            else:
                val = out[c].mode(dropna=True).iloc[0]
                nm = f"the most frequent value ('{val}')"
            out[c] = out[c].fillna(val)
            log.append(f"Filled {n} missing value(s) in '{c}' with {nm}.")
    for c in roles["datetime"]:
        n = int(out[c].isna().sum())
        if n:
            log.append(f"{n} missing date(s) in '{c}' were left empty (dates are never guessed).")

    # 10) outliers (IQR)
    if opts.outlier_method in ("cap", "remove"):
        keep = pd.Series(True, index=out.index)
        for c in num_cols:
            s = out[c]
            if s.nunique() <= 10:
                continue
            q1, q3 = s.quantile(0.25), s.quantile(0.75)
            iqr = q3 - q1
            if iqr == 0:
                continue
            lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            bad = (s < lo) | (s > hi)
            n = int(bad.sum())
            if not n:
                continue
            if opts.outlier_method == "cap":
                out[c] = s.clip(lo, hi)
                log.append(f"Capped {n} outlier(s) in '{c}' to [{lo:.2f}, {hi:.2f}].")
            else:
                keep &= ~bad
        if opts.outlier_method == "remove":
            removed = int((~keep).sum())
            if removed:
                out = out[keep].reset_index(drop=True)
                log.append(f"Removed {removed} row(s) containing outliers.")

    out = out.reset_index(drop=True)
    if not log:
        log.append("The dataset was already clean - nothing needed to be changed.")
    stats = {
        "rows_before": rows_before, "rows_after": len(out),
        "cols_before": cols_before, "cols_after": out.shape[1],
        "missing_before": missing_before, "missing_after": int(out.isna().sum().sum()),
        "duplicates_removed": dups,
    }
    return out, log, stats


def make_ml_ready(df: pd.DataFrame, target: Optional[str] = None, encoding: str = "onehot",
                  scaling: str = "standard", max_onehot: int = 30) -> pd.DataFrame:
    """Numeric-only table: dates expanded, categoricals encoded, numerics scaled."""
    from sklearn.preprocessing import MinMaxScaler, StandardScaler

    roles, _ = analyze_columns(df)
    X = pd.DataFrame(index=df.index)
    for c in roles["numeric"]:
        if c != target:
            X[c] = pd.to_numeric(df[c], errors="coerce")
    for c in roles["datetime"]:
        d = pd.to_datetime(df[c], errors="coerce")
        X[f"{c}_year"] = d.dt.year
        X[f"{c}_month"] = d.dt.month
        X[f"{c}_dayofweek"] = d.dt.dayofweek
    X = X.astype(float)
    X = X.fillna(X.median(numeric_only=True))

    if scaling in ("standard", "minmax"):
        scaler = StandardScaler() if scaling == "standard" else MinMaxScaler()
        cols = [c for c in X.columns if X[c].nunique() > 2]
        if cols:
            X[cols] = scaler.fit_transform(X[cols])

    cats = [c for c in roles["categorical"] + roles["boolean"] if c != target]
    frames = [X]
    for c in cats:
        s = df[c].astype(object).where(df[c].notna(), "Unknown").astype(str)
        if encoding == "onehot" and s.nunique() <= max_onehot:
            frames.append(pd.get_dummies(s, prefix=c, dtype=int))
        else:
            frames.append(pd.Series(pd.factorize(s)[0], index=df.index, name=c).to_frame())
    out = pd.concat(frames, axis=1)

    if target and target in df.columns:
        t = df[target]
        if is_numeric_dtype(t) and not is_bool_dtype(t):
            out[target] = t.to_numpy()
        else:
            out[target] = pd.factorize(t.astype(str))[0]
    return out
