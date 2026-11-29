"""Shared helpers: robust CSV reading and type-sniffing."""
from __future__ import annotations

import io
import warnings

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_datetime64_any_dtype, is_numeric_dtype

PRIMARY = "#6C5CE7"
ACCENT = "#00B8A9"
WARN = "#F59E0B"
DANGER = "#EF4444"
PALETTE = ["#6C5CE7", "#00B8A9", "#F59E0B", "#EF4444", "#3B82F6", "#EC4899", "#10B981", "#8B5CF6"]

PLACEHOLDER_TOKENS = {"", "na", "n/a", "#n/a", "nan", "null", "none", "nil", "-", "--", "?", "missing"}
_NUM_STRIP = r"[,\s$\u20ac\u00a3\u20b9%]"


def read_csv_smart(source) -> pd.DataFrame:
    """Read a CSV from a path / file-like / Streamlit UploadedFile with encoding + delimiter fallbacks."""
    if hasattr(source, "getvalue"):
        raw = source.getvalue()
    elif hasattr(source, "read"):
        raw = source.read()
    else:
        with open(source, "rb") as fh:
            raw = fh.read()
    if isinstance(raw, str):
        raw = raw.encode("utf-8")

    best = None
    for enc in ("utf-8-sig", "latin-1"):
        df = None
        try:
            df = pd.read_csv(io.BytesIO(raw), encoding=enc)
        except UnicodeDecodeError:
            continue
        except Exception:
            df = None
        if df is None or df.shape[1] <= 1:
            try:
                alt = pd.read_csv(io.BytesIO(raw), encoding=enc, sep=None, engine="python")
                if df is None or alt.shape[1] > df.shape[1]:
                    df = alt
            except UnicodeDecodeError:
                continue
            except Exception:
                pass
        if df is not None:
            best = df
            break

    if best is None:
        raise ValueError("Could not read this file as a CSV. Please check that it is a valid "
                         "comma / semicolon / tab separated file.")

    best.columns = [str(c).strip() for c in best.columns]
    empty_cols = [c for c in best.columns if best[c].isna().all()]
    if empty_cols:
        best = best.drop(columns=empty_cols)
    best = best.dropna(how="all").reset_index(drop=True)
    if best.empty or best.shape[1] == 0:
        raise ValueError("The file appears to be empty.")
    return best


def is_text_like(s: pd.Series) -> bool:
    return not (is_numeric_dtype(s) or is_bool_dtype(s) or is_datetime64_any_dtype(s))


def coerce_numeric_series(s: pd.Series, thresh: float = 0.9):
    """If a text column is really numbers ('$1,200', '45%', '3 000'), return the numeric Series, else None."""
    if not is_text_like(s):
        return None
    nn = s.dropna()
    if nn.empty:
        return None
    probe = nn.iloc[:1000].astype(str).str.strip().str.replace(_NUM_STRIP, "", regex=True)
    if pd.to_numeric(probe, errors="coerce").notna().mean() < thresh:
        return None
    cleaned = s.astype(str).str.strip().str.replace(_NUM_STRIP, "", regex=True)
    out = pd.to_numeric(cleaned, errors="coerce").astype(float)
    out[s.isna().to_numpy()] = np.nan
    return out


def _to_datetime(x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return pd.to_datetime(x, errors="coerce", format="mixed")
        except (TypeError, ValueError):
            return pd.to_datetime(x, errors="coerce")


_DATE_HINT = r"[-/:.]|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)"


def try_parse_datetime(s: pd.Series, thresh: float = 0.9):
    """If a text column holds dates, return it parsed to datetime64, else None."""
    if not is_text_like(s):
        return None
    nn = s.dropna()
    if len(nn) == 0:
        return None
    sample = nn.astype(str).str.strip()
    if len(sample) > 300:
        sample = sample.sample(300, random_state=0)
    if sample.str.len().mean() > 32:
        return None
    if sample.str.contains(_DATE_HINT, case=False, regex=True).mean() < 0.9:
        return None
    if _to_datetime(sample).notna().mean() < thresh:
        return None
    txt = s.astype(str).str.strip()
    out = _to_datetime(txt.where(s.notna(), None))
    return out


def human(n) -> str:
    try:
        n = float(n)
    except (TypeError, ValueError):
        return str(n)
    a = abs(n)
    if a >= 1e9:
        return f"{n / 1e9:.2f}B"
    if a >= 1e6:
        return f"{n / 1e6:.2f}M"
    if a >= 1e4:
        return f"{n / 1e3:.1f}K"
    if a >= 100:
        return f"{n:,.0f}"
    return f"{n:,.2f}"
