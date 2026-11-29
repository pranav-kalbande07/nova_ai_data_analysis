"""Automated EDA: data helpers + static (matplotlib) figures used for the PDF report and PNG export."""
from __future__ import annotations

import io
import math
import zipfile
from typing import Optional

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.figure import Figure

from .utils import ACCENT, DANGER, PALETTE, PRIMARY

ADDITIVE_HINTS = ("sales", "revenue", "profit", "amount", "quantity", "qty", "units", "cost", "spend",
                  "orders", "income", "total", "charges")
MEASURE_HINTS = ["revenue", "sales", "profit", "amount", "income", "price", "quantity", "value", "cost", "charges"]


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", alpha=0.25)


def pick_measure(df: pd.DataFrame, roles: dict, target: Optional[str] = None) -> Optional[str]:
    nums = [c for c in roles["numeric"] if df[c].nunique() > 2]
    if target in nums:
        return target
    for h in MEASURE_HINTS:
        for c in nums:
            if h in str(c).lower():
                return c
    return nums[0] if nums else None


def default_agg(measure: str) -> str:
    return "sum" if any(h in str(measure).lower() for h in ADDITIVE_HINTS) else "mean"


def trend_table(df: pd.DataFrame, date_col: str, measure: Optional[str], agg: str = "sum",
                freq: str = "auto") -> pd.DataFrame:
    """Aggregate `measure` over time. freq: auto | D | W | M | Q | Y. measure None -> row count."""
    d = pd.DataFrame({"d": pd.to_datetime(df[date_col], errors="coerce")})
    d["v"] = 1.0 if measure is None else pd.to_numeric(df[measure], errors="coerce")
    d = d.dropna(subset=["d"]).set_index("d").sort_index()
    if d.empty:
        return pd.DataFrame(columns=["period", "value"])
    if freq == "auto":
        span = (d.index.max() - d.index.min()).days
        freq = "M" if span >= 150 else ("W" if span >= 45 else "D")
    rule = {"D": "D", "W": "W", "M": "MS", "Q": "QS", "Y": "YS"}[freq]
    if measure is None:
        agg = "sum"
    res = d["v"].resample(rule).agg(agg)
    out = res.reset_index()
    out.columns = ["period", "value"]
    return out.dropna()


def top_correlations(df: pd.DataFrame, cols: list, n: int = 10) -> pd.DataFrame:
    cols = [c for c in cols if df[c].nunique() > 2]
    if len(cols) < 2:
        return pd.DataFrame(columns=["Feature A", "Feature B", "Correlation"])
    corr = df[cols].apply(pd.to_numeric, errors="coerce").corr()
    rows = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            v = corr.loc[a, b]
            if pd.notna(v):
                rows.append((a, b, round(float(v), 3)))
    out = pd.DataFrame(rows, columns=["Feature A", "Feature B", "Correlation"])
    out["abs"] = out["Correlation"].abs()
    return out.sort_values("abs", ascending=False).drop(columns="abs").head(n).reset_index(drop=True)


# ---------------------------------------------------------------- static figures (matplotlib)
def fig_to_png(fig: Figure, dpi: int = 140) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight", facecolor="white")
    return buf.getvalue()


def charts_zip(figures: dict) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for i, (name, fig) in enumerate(figures.items(), 1):
            safe = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in name).strip().replace(" ", "_")
            zf.writestr(f"{i:02d}_{safe}.png", fig_to_png(fig))
    return buf.getvalue()


def fig_missing(df: pd.DataFrame) -> Optional[Figure]:
    miss = (df.isna().mean() * 100)
    miss = miss[miss > 0].sort_values()
    if miss.empty:
        return None
    fig = Figure(figsize=(7, max(2.5, 0.4 * len(miss) + 1)))
    ax = fig.subplots()
    ax.barh(miss.index.astype(str), miss.values, color=PRIMARY)
    ax.set_xlabel("Missing values (%)")
    ax.set_title("Missing values by column", loc="left", fontweight="bold")
    style_axes(ax)
    fig.tight_layout()
    return fig


def fig_target_distribution(df: pd.DataFrame, target: str, task: str) -> Figure:
    fig = Figure(figsize=(7, 3.8))
    ax = fig.subplots()
    if task == "classification":
        vc = df[target].astype(str).value_counts().head(15)
        ax.bar(vc.index, vc.values, color=PALETTE[: len(vc)] if len(vc) <= len(PALETTE) else PRIMARY)
        ax.set_ylabel("Rows")
        for lbl in ax.get_xticklabels():
            lbl.set_rotation(30)
            lbl.set_ha("right")
        ax.set_title(f"Class balance of '{target}'", loc="left", fontweight="bold")
    else:
        s = pd.to_numeric(df[target], errors="coerce").dropna()
        sns.histplot(s, bins=30, kde=s.nunique() > 1 and len(s) < 50000, color=PRIMARY, ax=ax)
        ax.set_xlabel(target)
        ax.set_title(f"Distribution of '{target}'", loc="left", fontweight="bold")
    style_axes(ax)
    fig.tight_layout()
    return fig


def fig_distributions(df: pd.DataFrame, cols: list, ncols: int = 3, max_cols: int = 9) -> Optional[Figure]:
    cols = cols[:max_cols]
    if not cols:
        return None
    nrows = math.ceil(len(cols) / ncols)
    fig = Figure(figsize=(4.0 * ncols, 3.0 * nrows))
    axes = np.atleast_2d(fig.subplots(nrows, ncols, squeeze=False))
    for ax, c in zip(axes.ravel(), cols):
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        sns.histplot(s, bins=30, kde=s.nunique() > 1 and len(s) < 20000, color=PRIMARY, ax=ax)
        ax.set_title(str(c), fontsize=10, fontweight="bold")
        ax.set_xlabel("")
        ax.set_ylabel("")
        style_axes(ax)
    for ax in axes.ravel()[len(cols):]:
        ax.set_visible(False)
    fig.suptitle("Distributions of numeric features", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def fig_corr(df: pd.DataFrame, cols: list, max_cols: int = 15) -> Optional[Figure]:
    cols = [c for c in cols if df[c].nunique() > 2][:max_cols]
    if len(cols) < 2:
        return None
    corr = df[cols].apply(pd.to_numeric, errors="coerce").corr()
    size = max(5.0, 0.6 * len(cols) + 2)
    fig = Figure(figsize=(size, size * 0.85))
    ax = fig.subplots()
    sns.heatmap(corr, annot=len(cols) <= 12, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
                linewidths=0.5, ax=ax, annot_kws={"size": 8}, cbar_kws={"shrink": 0.8})
    ax.set_title("Correlation heatmap", loc="left", fontweight="bold")
    fig.tight_layout()
    return fig


def fig_outliers(df: pd.DataFrame, cols: list, max_cols: int = 8) -> Optional[Figure]:
    cols = [c for c in cols if df[c].nunique() > 5][:max_cols]
    if not cols:
        return None
    ncols = min(4, len(cols))
    nrows = math.ceil(len(cols) / ncols)
    fig = Figure(figsize=(3.2 * ncols, 3.2 * nrows))
    axes = np.atleast_2d(fig.subplots(nrows, ncols, squeeze=False))
    for ax, c in zip(axes.ravel(), cols):
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        ax.boxplot(s, patch_artist=True, boxprops=dict(facecolor="#E9E6FF", color=PRIMARY),
                   medianprops=dict(color=DANGER), flierprops=dict(marker="o", markersize=3, markerfacecolor=ACCENT,
                                                                   markeredgecolor=ACCENT, alpha=0.6))
        ax.set_title(str(c), fontsize=10, fontweight="bold")
        ax.set_xticks([])
        style_axes(ax)
    for ax in axes.ravel()[len(cols):]:
        ax.set_visible(False)
    fig.suptitle("Outlier analysis (box plots)", x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return fig


def fig_category_bar(df: pd.DataFrame, cat: str, measure: Optional[str], agg: str = "mean", top: int = 12) -> Figure:
    if measure is None:
        g = df[cat].astype(str).value_counts().head(top)
        label = "Rows"
    else:
        g = df.groupby(df[cat].astype(str))[measure].agg(agg).sort_values(ascending=False).head(top)
        label = f"{agg.capitalize()} of {measure}"
    g = g.iloc[::-1]
    fig = Figure(figsize=(7, max(2.8, 0.38 * len(g) + 1.2)))
    ax = fig.subplots()
    ax.barh(g.index.astype(str), g.values, color=PRIMARY)
    ax.set_xlabel(label)
    ax.set_title(f"{label} by {cat}", loc="left", fontweight="bold")
    style_axes(ax)
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", alpha=0)
    fig.tight_layout()
    return fig


def fig_trend(tt: pd.DataFrame, measure: Optional[str], date_col: str, agg: str) -> Optional[Figure]:
    if tt is None or len(tt) < 3:
        return None
    fig = Figure(figsize=(8, 3.8))
    ax = fig.subplots()
    ax.plot(tt["period"], tt["value"], color=PRIMARY, linewidth=2, marker="o", markersize=3)
    ax.fill_between(tt["period"], tt["value"], alpha=0.12, color=PRIMARY)
    ax.set_title(f"{(agg.capitalize() + ' of ' + measure) if measure else 'Rows'} over time ({date_col})",
                 loc="left", fontweight="bold")
    style_axes(ax)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def fig_model_comparison(lb: pd.DataFrame, task: str) -> Figure:
    if task == "classification":
        metrics = [m for m in ("Accuracy", "Precision", "Recall", "F1-score") if m in lb.columns]
        fig = Figure(figsize=(8, 4))
        ax = fig.subplots()
        w = 0.8 / len(metrics)
        x = np.arange(len(lb))
        for i, m in enumerate(metrics):
            ax.bar(x + i * w - 0.4 + w / 2, lb[m], w, label=m, color=PALETTE[i])
        ax.set_xticks(x)
        ax.set_xticklabels(lb["Model"], rotation=15, ha="right")
        ax.set_ylim(0, 1.05)
        ax.legend(ncol=len(metrics), loc="upper center", bbox_to_anchor=(0.5, -0.25), frameon=False)
        ax.set_title("Model comparison", loc="left", fontweight="bold")
        style_axes(ax)
    else:
        fig = Figure(figsize=(9, 4))
        a1, a2 = fig.subplots(1, 2)
        a1.bar(lb["Model"], lb["R2"], color=PRIMARY)
        a1.set_title("R2 (higher is better)", loc="left", fontweight="bold")
        a2.bar(lb["Model"], lb["RMSE"], color=ACCENT)
        a2.set_title("RMSE (lower is better)", loc="left", fontweight="bold")
        for a in (a1, a2):
            for lbl in a.get_xticklabels():
                lbl.set_rotation(20)
                lbl.set_ha("right")
            style_axes(a)
    fig.tight_layout()
    return fig


def fig_feature_importance(imp: pd.DataFrame, top: int = 15, title: str = "Feature importance (permutation)") -> Figure:
    d = imp.head(top).iloc[::-1]
    col = "Importance" if "Importance" in d.columns else d.columns[1]
    fig = Figure(figsize=(7, max(3, 0.38 * len(d) + 1.2)))
    ax = fig.subplots()
    ax.barh(d["Feature"].astype(str), d[col].clip(lower=0), color=PRIMARY)
    ax.set_title(title, loc="left", fontweight="bold")
    ax.set_xlabel(col)
    style_axes(ax)
    ax.grid(axis="x", alpha=0.25)
    ax.grid(axis="y", alpha=0)
    fig.tight_layout()
    return fig


def fig_confusion(cm: np.ndarray, labels: list, title: str) -> Figure:
    k = len(labels)
    size = max(4.5, 0.55 * k + 2.5)
    fig = Figure(figsize=(size, size * 0.85))
    ax = fig.subplots()
    short = [str(l)[:14] for l in labels]
    sns.heatmap(cm, annot=k <= 12, fmt="d", cmap="Purples", xticklabels=short, yticklabels=short, ax=ax, cbar=False)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, loc="left", fontweight="bold")
    fig.tight_layout()
    return fig


def fig_actual_vs_pred(y_true, y_pred, title: str = "Actual vs predicted") -> Figure:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) > 2000:
        idx = np.random.RandomState(0).choice(len(y_true), 2000, replace=False)
        y_true, y_pred = y_true[idx], y_pred[idx]
    fig = Figure(figsize=(5.5, 5))
    ax = fig.subplots()
    ax.scatter(y_true, y_pred, s=10, alpha=0.5, color=PRIMARY)
    lo, hi = min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())
    ax.plot([lo, hi], [lo, hi], color=DANGER, linestyle="--", linewidth=1)
    ax.set_xlabel("Actual")
    ax.set_ylabel("Predicted")
    ax.set_title(title, loc="left", fontweight="bold")
    style_axes(ax)
    fig.tight_layout()
    return fig
