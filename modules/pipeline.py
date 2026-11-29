"""End-to-end orchestration used by the one-click 'Run full auto-analysis' button and the smoke test."""
from __future__ import annotations

from typing import Callable, Optional

import pandas as pd

from . import eda, insights as ins, ml as mlmod
from .cleaning import CleanOptions, clean_dataset
from .profiler import column_roles, profile_dataset


def build_report_figures(df: pd.DataFrame, roles: dict, target: Optional[str], ml=None, importance=None,
                         shap_df=None) -> dict:
    """Ordered {name: matplotlib Figure}. Used for the PDF and the PNG export."""
    figs: dict = {}
    task = ml.task if ml is not None else (mlmod.detect_task(df[target]) if target else None)

    if target and target in df.columns:
        figs["Target distribution"] = eda.fig_target_distribution(df, target, task)
    nums = [c for c in roles["numeric"] if c != target and df[c].nunique() > 2]
    f = eda.fig_distributions(df, nums)
    if f is not None:
        figs["Numeric distributions"] = f
    corr_cols = ([target] if target in roles["numeric"] else []) + nums
    f = eda.fig_corr(df, corr_cols)
    if f is not None:
        figs["Correlation heatmap"] = f
    f = eda.fig_outliers(df, nums)
    if f is not None:
        figs["Outlier analysis"] = f

    measure = eda.pick_measure(df, roles, target)
    agg = eda.default_agg(measure) if measure else "mean"
    cats = [c for c in roles["categorical"] + roles["boolean"] if c != target and 2 <= df[c].nunique() <= 30]
    for c in cats[:2]:
        figs[f"{(agg.capitalize() + ' ' + measure) if measure else 'Rows'} by {c}"] = eda.fig_category_bar(df, c, measure, agg)
    if roles["datetime"]:
        dcol = roles["datetime"][0]
        tt = eda.trend_table(df, dcol, measure, agg)
        f = eda.fig_trend(tt, measure, dcol, agg)
        if f is not None:
            figs["Trend over time"] = f

    if ml is not None:
        figs["Model comparison"] = eda.fig_model_comparison(ml.leaderboard, ml.task)
        if importance is not None and not importance.empty:
            figs["Feature importance"] = eda.fig_feature_importance(importance)
        if shap_df is not None and not shap_df.empty:
            figs["SHAP feature impact"] = eda.fig_feature_importance(
                shap_df.rename(columns={"Mean |SHAP|": "Importance"}), title="SHAP feature impact (mean |SHAP|)")
        if ml.task == "classification":
            figs["Confusion matrix"] = eda.fig_confusion(ml.confusion[ml.best_name], ml.class_names,
                                                         f"Confusion matrix - {ml.best_name}")
        else:
            figs["Actual vs predicted"] = eda.fig_actual_vs_pred(ml.y_test, ml.predictions[ml.best_name],
                                                                 f"Actual vs predicted - {ml.best_name}")
    return figs


def run_full_analysis(raw_df: pd.DataFrame, target: Optional[str] = None, clean_opts: Optional[CleanOptions] = None,
                      task: Optional[str] = None, progress: Optional[Callable[[float, str], None]] = None) -> dict:
    """profile -> clean -> (train -> importance) -> insights. Returns a dict of everything produced."""
    def step(frac, msg):
        if progress:
            progress(frac, msg)

    step(0.03, "Understanding the dataset ...")
    prof = profile_dataset(raw_df)

    step(0.12, "Cleaning data ...")
    opts = clean_opts or CleanOptions()
    opts.target = target
    clean_df, log, stats = clean_dataset(raw_df, opts)
    roles = column_roles(clean_df)

    ml_res, importance, ml_error = None, None, None
    if target:
        try:
            ml_res = mlmod.train_and_compare(
                clean_df, target, task=task,
                progress_cb=lambda f, m: step(0.2 + 0.55 * f, m))
            step(0.78, "Explaining the best model ...")
            importance = mlmod.compute_feature_importance(ml_res)
        except ValueError as exc:
            ml_error = str(exc)

    step(0.88, "Generating business insights ...")
    insight = ins.generate_insights(clean_df, roles, target, ml_res, importance, prof, stats, log)
    step(1.0, "Done")
    return {"profile": prof, "clean_df": clean_df, "clean_log": log, "clean_stats": stats, "clean_roles": roles,
            "clean_opts": opts.to_dict(), "ml": ml_res, "importance": importance, "ml_error": ml_error,
            "insights": insight}
