"""Business-insight generator. 100% transparent, locally executed Python logic (no LLM / API calls)."""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency

from .eda import default_agg, pick_measure, trend_table
from .ml import MLResult, detect_task
from .profiler import outlier_table


# ------------------------------------------------------------------ association measures
def _corr_ratio(groups: pd.Series, values: pd.Series) -> float:
    d = pd.DataFrame({"g": groups, "v": pd.to_numeric(values, errors="coerce")}).dropna()
    if d.empty or d["g"].nunique() < 2:
        return 0.0
    mean = d["v"].mean()
    ss_tot = float(((d["v"] - mean) ** 2).sum())
    if ss_tot == 0:
        return 0.0
    g = d.groupby("g")["v"].agg(["count", "mean"])
    ss_between = float((g["count"] * (g["mean"] - mean) ** 2).sum())
    return math.sqrt(max(ss_between / ss_tot, 0.0))


def _cramers_v(a: pd.Series, b: pd.Series) -> float:
    ct = pd.crosstab(a, b)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0
    chi2 = chi2_contingency(ct, correction=False)[0]
    n = ct.to_numpy().sum()
    return math.sqrt(max((chi2 / n) / max(min(ct.shape) - 1, 1), 0.0))


def strength_label(score: float) -> str:
    if score >= 0.5:
        return "strong"
    if score >= 0.3:
        return "moderate"
    if score >= 0.1:
        return "weak"
    return "negligible"


def target_associations(df: pd.DataFrame, roles: dict, target: str, task: str, max_rows: int = 50000) -> pd.DataFrame:
    d = df if len(df) <= max_rows else df.sample(max_rows, random_state=0)
    rows = []
    y = d[target]
    for c in roles["numeric"] + roles["categorical"] + roles["boolean"]:
        if c == target:
            continue
        x = d[c]
        is_num = c in roles["numeric"]
        if not is_num and x.nunique() > 50:
            continue
        direction = "-"
        if is_num and task == "regression":
            xs = pd.to_numeric(x, errors="coerce")
            r = xs.corr(pd.to_numeric(y, errors="coerce"))
            if pd.isna(r):
                continue
            score, measure = abs(float(r)), "Pearson |r|"
            direction = "positive" if r > 0 else "negative"
        elif is_num and task == "classification":
            score, measure = _corr_ratio(y.astype(str), x), "Correlation ratio (eta)"
        elif (not is_num) and task == "regression":
            score, measure = _corr_ratio(x.astype(str), y), "Correlation ratio (eta)"
        else:
            score, measure = _cramers_v(x.astype(str), y.astype(str)), "Cramer's V"
        rows.append({"Feature": c, "Type": "numeric" if is_num else "categorical", "Measure": measure,
                     "Score": round(score, 3), "Strength": strength_label(score), "Direction": direction})
    out = pd.DataFrame(rows, columns=["Feature", "Type", "Measure", "Score", "Strength", "Direction"])
    return out.sort_values("Score", ascending=False).reset_index(drop=True)


# ------------------------------------------------------------------ narrative helpers
def _event_class(y: pd.Series):
    """Use the less frequent class as the 'event' for binary targets (e.g. churned, returned)."""
    vc = y.astype(str).value_counts()
    return vc.index[-1] if len(vc) == 2 else None


def _describe_driver(df: pd.DataFrame, feat: str, is_num: bool, target: str, task: str, score: float) -> str:
    n = len(df)
    min_n = max(5, int(0.01 * n))
    if task == "regression":
        if is_num:
            r = pd.to_numeric(df[feat], errors="coerce").corr(pd.to_numeric(df[target], errors="coerce"))
            way = "higher" if r > 0 else "lower"
            return f"Higher `{feat}` goes with {way} `{target}` (r = {r:.2f}, {strength_label(score)} relationship)."
        g = df.groupby(df[feat].astype(str))[target].agg(["mean", "count"])
        g = g[g["count"] >= min_n]
        if len(g) >= 2:
            hi, lo = g["mean"].idxmax(), g["mean"].idxmin()
            gap = (g.loc[hi, "mean"] - g.loc[lo, "mean"])
            return (f"`{feat}`: '{hi}' has the highest average `{target}` ({g.loc[hi, 'mean']:,.2f}) while '{lo}' has the "
                    f"lowest ({g.loc[lo, 'mean']:,.2f}) - a gap of {gap:,.2f}.")
        return f"`{feat}` differs across groups ({strength_label(score)} association)."
    # classification
    event = _event_class(df[target])
    if is_num:
        g = pd.to_numeric(df[feat], errors="coerce").groupby(df[target].astype(str)).mean()
        if event is not None and len(g) == 2:
            other = [k for k in g.index if k != event][0]
            return (f"Average `{feat}` is {g[event]:,.2f} when `{target}` = '{event}' versus {g[other]:,.2f} for '{other}' "
                    f"({strength_label(score)} association).")
        return f"`{feat}` differs across `{target}` classes ({strength_label(score)} association)."
    if event is not None:
        rate = (df[target].astype(str) == event).groupby(df[feat].astype(str)).agg(["mean", "count"])
        rate = rate[rate["count"] >= min_n]
        if len(rate) >= 2:
            hi, lo = rate["mean"].idxmax(), rate["mean"].idxmin()
            return (f"`{feat}`: '{hi}' has the highest rate of `{target}` = '{event}' ({rate.loc[hi, 'mean']:.1%}) versus "
                    f"{rate.loc[lo, 'mean']:.1%} for '{lo}'.")
    return f"The mix of `{target}` classes changes across `{feat}` ({strength_label(score)} association)."


def _score_label(task: str, score: float) -> str:
    if task == "classification":
        if score >= 0.9:
            return "excellent"
        if score >= 0.75:
            return "good"
        if score >= 0.6:
            return "moderate"
        return "weak"
    if score >= 0.8:
        return "strong"
    if score >= 0.5:
        return "moderate"
    if score >= 0.2:
        return "weak"
    return "very weak"


# ------------------------------------------------------------------ main entry
def generate_insights(df: pd.DataFrame, roles: dict, target: Optional[str] = None, ml: Optional[MLResult] = None,
                      importance: Optional[pd.DataFrame] = None, prof: Optional[dict] = None,
                      clean_stats: Optional[dict] = None, clean_log: Optional[list] = None) -> dict:
    findings: list = []
    recs: list = []

    def add(cat, title, detail, level="info"):
        findings.append({"category": cat, "title": title, "detail": detail, "level": level})

    n_rows, n_cols = df.shape
    nums = [c for c in roles["numeric"] if c != target]
    cats = [c for c in roles["categorical"] + roles["boolean"] if c != target]

    # ---- data quality
    if prof is not None:
        if prof["duplicates"]:
            add("Data quality", "Duplicate records found",
                f"{prof['duplicates']:,} duplicate rows ({prof['duplicate_pct']:.1f}%) were present in the uploaded file.", "warn")
            recs.append("Add a uniqueness check at data entry / export time so duplicate records are not created in the first place.")
        if prof["missing_cells"]:
            worst = prof["missing"].head(3)
            add("Data quality", "Missing values detected",
                f"{prof['missing_pct']:.2f}% of all cells were empty. Worst columns: " +
                ", ".join(f"{a} ({b:.1f}%)" for a, b in zip(worst["Column"], worst["Missing %"])) + ".",
                "warn" if prof["missing_pct"] > 5 else "info")
            if prof["missing_pct"] > 5:
                recs.append("Missing data exceeds 5% - make the worst columns mandatory in the source system or investigate why they are not captured.")
        else:
            add("Data quality", "No missing values", "Every cell in the uploaded file was populated.", "good")
    if clean_stats and clean_stats.get("rows_before"):
        add("Data quality", "Cleaning summary",
            f"{clean_stats['rows_before']:,} -> {clean_stats['rows_after']:,} rows and {clean_stats['cols_before']} -> "
            f"{clean_stats['cols_after']} columns; missing cells {clean_stats['missing_before']:,} -> {clean_stats['missing_after']:,}.")

    # ---- distributions & outliers
    skewed = []
    for c in nums:
        s = pd.to_numeric(df[c], errors="coerce").dropna()
        if s.nunique() > 10 and len(s) > 20:
            sk = float(s.skew())
            if abs(sk) > 1:
                skewed.append((c, sk))
    skewed.sort(key=lambda t: -abs(t[1]))
    if skewed:
        add("Distributions", "Skewed numeric features",
            "Strongly skewed: " + ", ".join(f"{c} (skew {sk:+.1f})" for c, sk in skewed[:4]) +
            ". Averages for these columns can be misleading - prefer the median.")
    ot = outlier_table(df, nums)
    if not ot.empty:
        heavy = ot[ot["Outlier %"] >= 3]
        if not heavy.empty:
            add("Distributions", "Notable outliers",
                "Columns with 3%+ outliers: " + ", ".join(f"{a} ({b:.1f}%)" for a, b in zip(heavy["Column"], heavy["Outlier %"])) + ".", "warn")
            recs.append("Review the extreme values in " + ", ".join(heavy["Column"].head(3)) +
                        " - they may be data-entry errors or genuinely important high-value cases.")

    # ---- correlations
    cn = [c for c in nums if df[c].nunique() > 2]
    if len(cn) >= 2:
        corr = df[cn].apply(pd.to_numeric, errors="coerce").corr()
        pairs = []
        for i, a in enumerate(cn):
            for b in cn[i + 1:]:
                v = corr.loc[a, b]
                if pd.notna(v) and abs(v) >= 0.8:
                    pairs.append((a, b, float(v)))
        pairs.sort(key=lambda t: -abs(t[2]))
        if pairs:
            add("Relationships", "Highly correlated features",
                "; ".join(f"{a} & {b} (r = {v:.2f})" for a, b, v in pairs[:3]) +
                ". These carry overlapping information.", "info")
            recs.append("Highly correlated features overlap - consider keeping one of each pair for simpler, more interpretable models.")

    # ---- target analysis
    assoc = pd.DataFrame()
    task = None
    if target and target in df.columns:
        task = ml.task if ml is not None else detect_task(df[target])
        y = df[target]
        if task == "classification":
            vc = y.astype(str).value_counts()
            top_share = vc.iloc[0] / vc.sum()
            add("Target", f"Class balance of '{target}'",
                "; ".join(f"{k}: {v / vc.sum():.1%}" for k, v in vc.head(5).items()) + ".",
                "warn" if (top_share > 0.75 and len(vc) == 2) else "info")
            if len(vc) >= 2 and top_share > 0.75:
                recs.append(f"'{target}' is imbalanced ({top_share:.0%} in the majority class). Judge models by recall/F1 rather than accuracy, "
                            f"and consider class weights, resampling or collecting more minority-class examples.")
        else:
            s = pd.to_numeric(y, errors="coerce").dropna()
            add("Target", f"Profile of '{target}'",
                f"Mean {s.mean():,.2f}, median {s.median():,.2f}, std {s.std():,.2f}, range {s.min():,.2f} to {s.max():,.2f}.")

        assoc = target_associations(df, roles, target, task)
        if not assoc.empty:
            top = assoc.head(3)
            add("Drivers", f"What is most associated with '{target}'",
                "; ".join(f"{r.Feature} ({r.Strength}, {r.Score:.2f})" for r in top.itertuples()) + ".")
            for r in assoc[assoc["Score"] >= 0.1].head(3).itertuples():
                add("Drivers", f"Driver: {r.Feature}",
                    _describe_driver(df, r.Feature, r.Type == "numeric", target, task, r.Score))
            strong = assoc[assoc["Score"] >= 0.1].head(2)
            if len(strong):
                recs.append("Prioritise monitoring and managing " + " and ".join(f"'{f}'" for f in strong["Feature"]) +
                            f" - they show the clearest relationship with '{target}'. (Association is not proof of causation; validate with an experiment.)")
            else:
                add("Drivers", "No strong single driver", f"No individual column has more than a negligible association with '{target}'. "
                    "Any signal is likely to come from combinations of features.", "warn")

    # ---- trends & seasonality
    dts = roles["datetime"]
    measure = pick_measure(df, roles, target)
    if dts and measure:
        dcol = dts[0]
        agg = default_agg(measure)
        tt = trend_table(df, dcol, measure, agg)
        if len(tt) >= 4:
            half = len(tt) // 2
            h1, h2 = tt["value"].iloc[:half].mean(), tt["value"].iloc[half:].mean()
            if h1 != 0:
                chg = (h2 - h1) / abs(h1) * 100
                word = "grew" if chg > 0 else "declined"
                pk, lo = tt.loc[tt["value"].idxmax()], tt.loc[tt["value"].idxmin()]
                add("Trends", f"{measure} over time",
                    f"{agg.capitalize()} of {measure} {word} by {abs(chg):.1f}% from the first to the second half of the period "
                    f"({tt['period'].min():%b %Y} - {tt['period'].max():%b %Y}). Peak period: {pk['period']:%b %Y} "
                    f"({pk['value']:,.0f}); lowest: {lo['period']:%b %Y} ({lo['value']:,.0f}).",
                    "good" if chg > 5 else ("warn" if chg < -5 else "info"))
                if chg < -5:
                    recs.append(f"{measure} is trending down ({chg:.0f}%). Investigate which segments, regions or products drove the decline.")
                elif chg > 5:
                    recs.append(f"{measure} is growing ({chg:+.0f}%). Identify what changed in the second half of the period and double down on it.")
            span_days = (tt["period"].max() - tt["period"].min()).days
            if span_days >= 365:
                m = tt.assign(month=tt["period"].dt.month).groupby("month")["value"].mean()
                if len(m) >= 6 and m.mean() != 0:
                    best, worst = int(m.idxmax()), int(m.idxmin())
                    names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
                    lift = (m.max() / m.mean() - 1) * 100
                    if lift >= 15:
                        add("Trends", "Seasonality",
                            f"{names[best - 1]} is the strongest month ({lift:.0f}% above the monthly average); "
                            f"{names[worst - 1]} is the weakest.")
                        recs.append(f"Plan inventory, staffing and campaigns around seasonality - {names[best - 1]} is the peak and {names[worst - 1]} the low point.")

    # ---- segment concentration
    seg_measure = measure if (measure and df[measure].min() >= 0 and default_agg(measure) == "sum") else None
    if seg_measure:
        done = 0
        for c in cats:
            if done >= 2:
                break
            if not (2 <= df[c].nunique() <= 30):
                continue
            g = df.groupby(df[c].astype(str))[seg_measure].sum().sort_values(ascending=False)
            if g.sum() <= 0:
                continue
            share = g / g.sum()
            if share.iloc[0] < max(0.3, 1.3 / len(g)):
                continue  # roughly even split - nothing worth reporting
            add("Segments", f"{seg_measure} by {c}",
                f"'{g.index[0]}' contributes {share.iloc[0]:.0%} of total {seg_measure}; '{g.index[-1]}' contributes only "
                f"{share.iloc[-1]:.0%}. Top {min(3, len(g))} of {len(g)} segments account for {share.head(3).sum():.0%}.")
            if share.iloc[0] > max(0.4, 1.6 / len(g)):
                recs.append(f"{seg_measure} is concentrated in '{g.index[0]}' ({c}) - protect this segment and look for growth in smaller ones.")
            done += 1

    # ---- models
    if ml is not None:
        lb = ml.leaderboard
        best = lb.iloc[0]
        if ml.task == "classification":
            score = float(best["F1-score"])
            add("Model", f"Best model: {best['Model']}",
                f"Weighted F1 {score:.3f}, accuracy {best['Accuracy']:.3f} (majority-class baseline accuracy {ml.baseline:.3f}); "
                f"performance is {_score_label('classification', score)}. Trained on {ml.n_train:,} rows, tested on {ml.n_test:,}.",
                "good" if score >= 0.75 else "warn")
            if best["Accuracy"] <= ml.baseline + 0.02:
                add("Model", "Barely beats the baseline",
                    "Accuracy is almost the same as always predicting the most common class - the features carry little predictive signal.", "warn")
        else:
            score = float(best["R2"])
            add("Model", f"Best model: {best['Model']}",
                f"R2 {score:.3f} (MAE {best['MAE']:,.2f}, RMSE {best['RMSE']:,.2f}); explanatory power is "
                f"{_score_label('regression', score)}. Trained on {ml.n_train:,} rows, tested on {ml.n_test:,}.",
                "good" if score >= 0.5 else "warn")
        if ml.task == "regression":
            neg = lb[lb["R2"] < 0]["Model"].tolist()
            if neg:
                add("Model", "Models worse than a simple average",
                    ", ".join(neg) + " scored a negative R2 (worse than always predicting the mean). This usually means extreme "
                    "outliers or a strongly non-linear relationship - tree-based models handle both better.", "warn")
        gap = float(best["Overfit gap"])
        if gap > 0.1:
            add("Model", "Overfitting warning",
                f"{best['Model']} scores {gap:.2f} higher on training than on test data - it partly memorises the training set.", "warn")
            recs.append("The best model overfits: use more data, simpler/regularised models or tune depth/estimators with cross-validation.")
        if score < (0.6 if ml.task == "classification" else 0.3):
            recs.append("Model performance is modest. Try adding more informative features (e.g. customer history, time-based features), "
                        "collecting more data, or tuning hyperparameters.")
        else:
            recs.append(f"{best['Model']} performs well enough to pilot as decision support - validate on fresh data before relying on it.")
        if importance is not None and not importance.empty:
            top = importance.head(3)
            add("Model", "Most influential features (permutation importance)",
                "; ".join(f"{f} ({s:.0f}% of total importance)" for f, s in zip(top["Feature"], top["Share %"])) + ".")
            if not assoc.empty and importance.iloc[0]["Feature"] in set(assoc.head(3)["Feature"]):
                add("Model", "Model and statistics agree",
                    f"'{importance.iloc[0]['Feature']}' is both the most important feature for the model and among the strongest statistical associations.", "good")
        for note in ml.notes:
            add("Model", "Note", note)

    # ---- summary
    r = roles
    parts = [f"The dataset contains {n_rows:,} rows and {n_cols} columns "
             f"({len(r['numeric'])} numeric, {len(r['categorical']) + len(r['boolean'])} categorical, {len(r['datetime'])} date)."]
    if target:
        parts.append(f"Target analysed: '{target}' ({task}).")
    if ml is not None:
        b = ml.leaderboard.iloc[0]
        sc = b["F1-score"] if ml.task == "classification" else b["R2"]
        parts.append(f"Best model: {b['Model']} ({'F1' if ml.task == 'classification' else 'R2'} = {sc:.3f}).")
    if not assoc.empty and assoc.iloc[0]["Score"] >= 0.1:
        parts.append(f"Strongest driver: '{assoc.iloc[0]['Feature']}' ({assoc.iloc[0]['Strength']} association).")
    warn_n = sum(1 for f in findings if f["level"] == "warn")
    if warn_n:
        parts.append(f"{warn_n} item(s) need attention.")

    # de-duplicate recommendations, keep order
    seen, uniq = set(), []
    for rec in recs:
        if rec not in seen:
            seen.add(rec)
            uniq.append(rec)
    if not uniq:
        uniq.append("No major issues were detected. Keep monitoring data quality as new records arrive.")

    return {"summary": " ".join(parts), "findings": findings, "recommendations": uniq, "associations": assoc,
            "measure": measure, "task": task}
