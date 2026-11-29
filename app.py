"""
NOVA AI - Data Intelligence Copilot
Upload any CSV -> automatic profiling, cleaning, EDA, ML model comparison, explainability,
business insights and a PDF report.  100% local: no paid APIs, no LLM downloads.

Run:  streamlit run app.py
"""
from __future__ import annotations

import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from modules import cleaning, database, eda, ml, pipeline, profiler, report, utils  # noqa: E402
from modules import insights as ins  # noqa: E402

st.set_page_config(page_title="NOVA AI - Data Intelligence Copilot", page_icon="🧠", layout="wide",
                   initial_sidebar_state="expanded")

PRIMARY = utils.PRIMARY
PAGES = ["📊 Dataset Analyzer", "🧹 Data Cleaning", "🔍 EDA Studio", "🤖 ML Lab", "💡 AI Insights",
         "📄 Reports & Export", "🕘 History"]
SAMPLES = {"Sales": ("sales_sample.csv", "Profit"), "Churn": ("churn_sample.csv", "Churn")}

CSS = f"""
<style>
.block-container {{padding-top: 1.4rem; padding-bottom: 3rem;}}
.nova-banner {{background: linear-gradient(120deg, {PRIMARY} 0%, #00B8A9 100%); color: white; padding: 22px 28px;
  border-radius: 16px; margin-bottom: 18px;}}
.nova-banner h1 {{color: white; margin: 0; font-size: 1.9rem; letter-spacing: .5px;}}
.nova-banner p {{margin: 4px 0 0 0; opacity: .92; font-size: .95rem;}}
.nova-card {{border: 1px solid #E5E7EB; border-radius: 14px; padding: 16px 18px; background: #FAFAFF; height: 100%;}}
.nova-card h4 {{margin: 0 0 6px 0; color: {PRIMARY};}}
div[data-testid="stMetric"] {{background: #F7F6FF; border: 1px solid #E7E4FF; padding: 10px 14px; border-radius: 12px;}}
.finding {{border-left: 4px solid #CBD5E1; padding: 8px 14px; margin: 8px 0; background: #F8FAFC; border-radius: 0 8px 8px 0;}}
.finding.good {{border-left-color: #10B981; background: #F0FDF8;}}
.finding.warn {{border-left-color: #F59E0B; background: #FFFBEB;}}
.finding b {{color: #1F2937;}}
</style>
"""


# ------------------------------------------------------------------ small UI helpers
def stretch(fn, obj, **kw):
    """Full-width rendering that works on old and new Streamlit versions."""
    try:
        return fn(obj, use_container_width=True, **kw)
    except TypeError:
        return fn(obj, width="stretch", **kw)


def show_df(df, **kw):
    kw.setdefault("hide_index", True)
    return stretch(st.dataframe, df, **kw)


def show_plotly(fig, key=None):
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), template="plotly_white")
    return stretch(st.plotly_chart, fig, key=key)


def show_fig(fig):
    if fig is None:
        return
    st.pyplot(fig)


def csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def sample_df(df: pd.DataFrame, n: int = 30000) -> pd.DataFrame:
    return df if len(df) <= n else df.sample(n, random_state=0)


# ------------------------------------------------------------------ session state
DERIVED = ["clean_df", "clean_log", "clean_stats", "clean_roles", "clean_target", "ml", "importance", "shap_df",
           "shap_msg", "insights", "figures", "pdf_bytes", "ml_ready"]


def init_state():
    defaults = {"raw_df": None, "dataset_name": None, "profile": None, "clean_opts": None, "uploader_key": 0,
                "last_upload_sig": None, "target_choice": "(none)", "last_target": None, "page": PAGES[0]}
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)
    for k in DERIVED:
        st.session_state.setdefault(k, None)


def reset_derived():
    for k in DERIVED:
        st.session_state[k] = None


def load_dataset(df: pd.DataFrame, name: str):
    st.session_state.raw_df = df
    st.session_state.dataset_name = name
    st.session_state.profile = profiler.profile_dataset(df)
    st.session_state.clean_opts = None
    reset_derived()
    guess = ml.guess_target(df)
    st.session_state.target_choice = guess if guess in df.columns else "(none)"
    st.session_state.last_target = guess if guess in df.columns else None


def get_clean(target):
    """Return (clean_df, roles), (re)cleaning with the stored options if needed."""
    ss = st.session_state
    if ss.clean_df is None or ss.clean_target != target:
        opts = cleaning.CleanOptions(**ss.clean_opts) if ss.clean_opts else cleaning.CleanOptions()
        opts.target = target
        df, log, stats = cleaning.clean_dataset(ss.raw_df, opts)
        ss.clean_df, ss.clean_log, ss.clean_stats = df, log, stats
        ss.clean_roles = profiler.column_roles(df)
        ss.clean_target = target
        ss.clean_opts = opts.to_dict()
        ss.ml_ready = None
    return ss.clean_df, ss.clean_roles


def save_history():
    ss = st.session_state
    res = ss.ml
    if res is None:
        return
    best = res.leaderboard.iloc[0]
    score = best["F1-score"] if res.task == "classification" else best["R2"]
    database.save_analysis(ss.dataset_name, len(ss.raw_df), ss.raw_df.shape[1], res.target, res.task, res.best_name,
                           "F1 (weighted)" if res.task == "classification" else "R2", score,
                           (ss.insights or {}).get("summary"))


def refresh_insights(target):
    ss = st.session_state
    df, roles = get_clean(target)
    ss.insights = ins.generate_insights(df, roles, target, ss.ml, ss.importance, ss.profile, ss.clean_stats, ss.clean_log)
    ss.figures, ss.pdf_bytes = None, None


def need_dataset() -> bool:
    if st.session_state.raw_df is None:
        welcome()
        return True
    return False


# ------------------------------------------------------------------ welcome
def banner():
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown("""<div class="nova-banner"><h1>🧠 NOVA AI</h1>
    <p>Data Intelligence Copilot - upload a CSV and get automatic analysis, machine learning and business insights.</p></div>""",
                unsafe_allow_html=True)


def welcome():
    st.markdown("### 👋 Welcome")
    st.info("Upload a CSV in the **sidebar** (or click **Sales** / **Churn** under *Try a sample*) to begin. "
            "Everything runs locally on your computer - your data never leaves it.")
    cards = [("📊 Dataset Analyzer", "Detects column types, missing values, duplicates, outliers and unusual values."),
             ("🧹 Smart Cleaning", "Fixes types, spelling variants, duplicates and missing values. Download clean or ML-ready data."),
             ("🔍 EDA Studio", "Distributions, correlations, outliers, category comparisons, trends and relationships."),
             ("🤖 ML Lab", "Trains and compares models automatically with accuracy / F1 / confusion matrix or MAE / RMSE / R2."),
             ("💡 AI Insights", "Rule-based, transparent business insights and recommendations - no external AI service."),
             ("📄 PDF Report", "One-click report with charts, model comparison, key findings and recommendations.")]
    for row in (cards[:3], cards[3:]):
        cols = st.columns(3)
        for col, (t, d) in zip(cols, row):
            col.markdown(f'<div class="nova-card"><h4>{t}</h4>{d}</div>', unsafe_allow_html=True)
        st.write("")


# ------------------------------------------------------------------ page: Dataset Analyzer
def _run_auto(target):
    ss = st.session_state
    bar = st.progress(0.0, text="Starting ...")

    def cb(frac, msg):
        bar.progress(float(min(max(frac, 0.0), 1.0)), text=msg)

    opts = cleaning.CleanOptions(**ss.clean_opts) if ss.clean_opts else cleaning.CleanOptions()
    out = pipeline.run_full_analysis(ss.raw_df, target, opts, progress=cb)
    ss.clean_df, ss.clean_log, ss.clean_stats = out["clean_df"], out["clean_log"], out["clean_stats"]
    ss.clean_roles, ss.clean_target, ss.clean_opts = out["clean_roles"], target, out["clean_opts"]
    ss.ml, ss.importance, ss.insights = out["ml"], out["importance"], out["insights"]
    ss.shap_df, ss.shap_msg, ss.figures, ss.pdf_bytes, ss.ml_ready = None, None, None, None, None
    bar.empty()
    if out["ml_error"]:
        st.warning(f"Cleaning, EDA and insights are ready, but models could not be trained: {out['ml_error']}")
    save_history()
    st.success("Full analysis complete! Explore **Data Cleaning**, **EDA Studio**, **ML Lab**, **AI Insights**, "
               "or download the PDF from **Reports & Export**.")


def page_analyzer(target):
    ss = st.session_state
    df, prof = ss.raw_df, ss.profile
    c = st.columns(5)
    c[0].metric("Rows", f"{prof['rows']:,}")
    c[1].metric("Columns", prof["cols"])
    c[2].metric("Missing cells", f"{prof['missing_cells']:,}", f"{prof['missing_pct']:.2f}%", delta_color="off")
    c[3].metric("Duplicate rows", f"{prof['duplicates']:,}", f"{prof['duplicate_pct']:.2f}%", delta_color="off")
    c[4].metric("Memory", f"{prof['memory_mb']:.2f} MB")

    st.markdown("### 🚀 One-click automatic analysis")
    a, b = st.columns([4, 1])
    with a:
        st.write("NOVA will understand the dataset, clean it, trace the key drivers, train and compare models, "
                 "explain the best one and write the insights - using the **target column chosen in the sidebar**"
                 + (f" (currently **{target}**)." if target else " (none selected - modelling will be skipped)."))
    with b:
        run = st.button("Run full analysis", type="primary", key="btn_auto")
    if run:
        _run_auto(target)

    st.markdown("### 🔎 What NOVA sees")
    st.markdown(profiler.describe_dataset(df, prof))

    t1, t2, t3, t4, t5 = st.tabs(["Preview", "Column types", "Missing values", "Outliers & unusual values", "Statistics"])
    with t1:
        show_df(df.head(50))
    with t2:
        show_df(prof["columns"])
        r = prof["roles"]
        st.caption(f"Numeric: {len(r['numeric'])} | Categorical: {len(r['categorical']) + len(r['boolean'])} | "
                   f"Datetime: {len(r['datetime'])} | Identifier: {len(r['id'])} | Free text: {len(r['text'])}")
    with t3:
        if prof["missing"].empty:
            st.success("No missing values.")
        else:
            show_df(prof["missing"])
            fig = px.bar(prof["missing"].sort_values("Missing %"), x="Missing %", y="Column", orientation="h",
                         title="Missing values by column (%)", color_discrete_sequence=[PRIMARY])
            show_plotly(fig, key="miss_bar")
        st.markdown(f"**Duplicate rows:** {prof['duplicates']:,} ({prof['duplicate_pct']:.2f}%)")
        if prof["duplicates"]:
            with st.expander("Show duplicated rows"):
                show_df(df[df.duplicated(keep=False)].head(200))
    with t4:
        st.markdown("**Outliers (IQR rule: beyond 1.5 x IQR)**")
        if prof["outliers"].empty:
            st.success("No notable outliers.")
        else:
            show_df(prof["outliers"])
        st.markdown("**Unusual values & data-quality flags**")
        if prof["unusual"]:
            show_df(pd.DataFrame(prof["unusual"]))
        else:
            st.success("No unusual values detected.")
    with t5:
        num = [c for c in prof["roles"]["numeric"] if pd.api.types.is_numeric_dtype(df[c])]
        if num:
            show_df(df[num].describe().T.round(3).reset_index().rename(columns={"index": "Column"}))
        cat = prof["roles"]["categorical"] + prof["roles"]["boolean"]
        if cat:
            col = st.selectbox("Category frequencies for", cat, key="freq_col")
            vc = df[col].astype(str).value_counts().head(20).reset_index()
            vc.columns = [col, "Count"]
            show_df(vc)


# ------------------------------------------------------------------ page: Data Cleaning
def page_cleaning(target):
    ss = st.session_state
    st.markdown("### Cleaning options")
    saved = ss.clean_opts or {}
    d = cleaning.CleanOptions(**{k: v for k, v in saved.items() if k in cleaning.CleanOptions.__dataclass_fields__})
    c1, c2, c3 = st.columns(3)
    with c1:
        placeholders = st.checkbox("Treat 'N/A', '-', 'null' as missing", value=d.placeholders_to_nan)
        standardize = st.checkbox("Standardise text (trim spaces, unify capitalisation)", value=d.standardize_text)
        fix_types = st.checkbox("Repair data types (text -> numbers / dates)", value=d.fix_types)
        dups = st.checkbox("Remove duplicate rows", value=d.drop_duplicates)
        drop_id = st.checkbox("Drop identifier-like columns", value=d.drop_id_columns,
                              help="IDs are always excluded from modelling; this also removes them from the cleaned file.")
    with c2:
        num_opts = ["median", "mean", "zero", "drop_rows"]
        cat_opts = ["mode", "unknown", "drop_rows"]
        num_imp = st.selectbox("Missing numeric values", num_opts, index=num_opts.index(d.numeric_impute))
        cat_imp = st.selectbox("Missing categorical values", cat_opts, index=cat_opts.index(d.categorical_impute))
    with c3:
        out_opts = ["none", "cap", "remove"]
        outlier = st.selectbox("Outliers (IQR rule)", out_opts, index=out_opts.index(d.outlier_method),
                               format_func={"none": "Keep", "cap": "Cap to bounds", "remove": "Remove rows"}.get)
        thr = st.slider("Drop columns with more than X% missing", 10, 100, int(d.missing_col_threshold * 100), 5)

    if st.button("Run cleaning", type="primary", key="btn_clean"):
        ss.clean_opts = cleaning.CleanOptions(
            placeholders_to_nan=placeholders, standardize_text=standardize, fix_types=fix_types, drop_duplicates=dups,
            missing_col_threshold=thr / 100, numeric_impute=num_imp, categorical_impute=cat_imp,
            outlier_method=outlier, drop_id_columns=drop_id, target=target).to_dict()
        for k in ("clean_df", "ml", "importance", "shap_df", "insights", "figures", "pdf_bytes", "ml_ready"):
            ss[k] = None
        st.success("Cleaning applied. Models and insights built on the old data were reset - re-run them.")

    df, roles = get_clean(target)
    stats, log = ss.clean_stats, ss.clean_log
    st.markdown("### Result")
    m = st.columns(4)
    m[0].metric("Rows", f"{stats['rows_after']:,}", f"{stats['rows_after'] - stats['rows_before']:+,}", delta_color="off")
    m[1].metric("Columns", stats["cols_after"], f"{stats['cols_after'] - stats['cols_before']:+d}", delta_color="off")
    m[2].metric("Missing cells", f"{stats['missing_after']:,}", f"{stats['missing_after'] - stats['missing_before']:+,}", delta_color="off")
    m[3].metric("Duplicates removed", f"{stats['duplicates_removed']:,}")
    with st.expander("📝 Cleaning log", expanded=True):
        for line in log:
            st.markdown(f"- {line}")
    show_df(df.head(100))
    st.download_button("⬇️ Download cleaned dataset (CSV)", csv_bytes(df), file_name="nova_cleaned_dataset.csv",
                       mime="text/csv", key="dl_clean")

    st.markdown("### ML-ready dataset (encoded + scaled)")
    e1, e2, e3 = st.columns([1, 1, 1])
    enc = e1.selectbox("Categorical encoding", ["onehot", "label"], format_func={"onehot": "One-hot", "label": "Label codes"}.get)
    sc = e2.selectbox("Numeric scaling", ["standard", "minmax", "none"],
                      format_func={"standard": "Standardise (z-score)", "minmax": "Min-max (0-1)", "none": "None"}.get)
    if e3.button("Prepare ML-ready data", key="btn_mlready"):
        ss.ml_ready = cleaning.make_ml_ready(df, target, encoding=enc, scaling=sc)
    if ss.ml_ready is not None:
        st.caption(f"{ss.ml_ready.shape[0]:,} rows x {ss.ml_ready.shape[1]} numeric columns"
                   + (f" (target '{target}' kept unscaled as the last column)" if target else ""))
        show_df(ss.ml_ready.head(50))
        st.download_button("⬇️ Download ML-ready dataset (CSV)", csv_bytes(ss.ml_ready),
                           file_name="nova_ml_ready_dataset.csv", mime="text/csv", key="dl_mlready")


# ------------------------------------------------------------------ page: EDA Studio
def page_eda(target):
    df, roles = get_clean(target)
    sd = sample_df(df)
    nums = [c for c in roles["numeric"] if df[c].nunique() > 1]
    cats = [c for c in roles["categorical"] + roles["boolean"] if 1 < df[c].nunique() <= 50]
    task = ml.detect_task(df[target]) if target else None
    if len(sd) < len(df):
        st.caption(f"Interactive charts use a random sample of {len(sd):,} rows for speed.")

    tabs = st.tabs(["Distributions", "Correlations", "Outliers", "Categories", "Trends", "Relationships", "Target explorer"])
    with tabs[0]:
        if not nums:
            st.info("No numeric columns.")
        else:
            col = st.selectbox("Numeric column", nums, key="eda_dist")
            fig = px.histogram(sd, x=col, nbins=40, marginal="box", color_discrete_sequence=[PRIMARY],
                               title=f"Distribution of {col}")
            show_plotly(fig, key="eda_hist")
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            k = st.columns(5)
            k[0].metric("Mean", utils.human(s.mean()))
            k[1].metric("Median", utils.human(s.median()))
            k[2].metric("Std dev", utils.human(s.std()))
            k[3].metric("Skewness", f"{s.skew():+.2f}")
            k[4].metric("Missing", f"{df[col].isna().sum():,}")
    with tabs[1]:
        cn = [c for c in nums if df[c].nunique() > 2]
        if len(cn) < 2:
            st.info("Need at least two numeric columns.")
        else:
            corr = df[cn[:25]].apply(pd.to_numeric, errors="coerce").corr().round(2)
            fig = px.imshow(corr, text_auto=".2f" if len(corr) <= 14 else False, color_continuous_scale="RdBu_r",
                            zmin=-1, zmax=1, aspect="auto", title="Correlation heatmap")
            show_plotly(fig, key="eda_corr")
            st.markdown("**Strongest correlations**")
            show_df(eda.top_correlations(df, cn, 12))
    with tabs[2]:
        co = [c for c in nums if df[c].nunique() > 5]
        if not co:
            st.info("No suitable numeric columns.")
        else:
            sel = st.multiselect("Columns", co, default=co[:4], key="eda_out")
            for i, c in enumerate(sel):
                show_plotly(px.box(sd, y=c, points="outliers", color_discrete_sequence=[PRIMARY], title=f"Box plot - {c}"),
                            key=f"box_{i}")
            ot = profiler.outlier_table(df, co)
            if not ot.empty:
                show_df(ot)
    with tabs[3]:
        if not cats:
            st.info("No categorical columns with 2-50 categories.")
        else:
            c1, c2, c3 = st.columns(3)
            cat = c1.selectbox("Category", cats, key="eda_cat")
            measure = c2.selectbox("Measure", ["(row count)"] + nums, key="eda_cat_m")
            measure_agg = c3.selectbox("Aggregation", ["mean", "sum", "median"], key="eda_cat_a",
                                       index=1 if measure != "(row count)" and eda.default_agg(measure) == "sum" else 0)
            if measure == "(row count)":
                g = df[cat].astype(str).value_counts().head(20).reset_index()
                g.columns = [cat, "Rows"]
                y = "Rows"
            else:
                g = df.groupby(df[cat].astype(str))[measure].agg(measure_agg).sort_values(ascending=False).head(20).reset_index()
                g.columns = [cat, f"{measure_agg} of {measure}"]
                y = g.columns[1]
            show_plotly(px.bar(g, x=cat, y=y, color_discrete_sequence=[PRIMARY], title=f"{y} by {cat}"), key="eda_catbar")
    with tabs[4]:
        dts = roles["datetime"]
        if not dts:
            st.info("No date/time column was detected, so trend analysis is unavailable for this dataset.")
        else:
            c1, c2, c3, c4 = st.columns(4)
            dcol = c1.selectbox("Date column", dts, key="eda_dcol")
            meas = c2.selectbox("Measure", ["(row count)"] + nums, key="eda_tm",
                                index=(1 + nums.index(eda.pick_measure(df, roles, target))) if eda.pick_measure(df, roles, target) in nums else 0)
            agg = c3.selectbox("Aggregation", ["sum", "mean", "median"], key="eda_ta",
                               index=0 if meas == "(row count)" or eda.default_agg(meas) == "sum" else 1)
            freq = c4.selectbox("Period", ["auto", "D", "W", "M", "Q", "Y"], key="eda_tf",
                                format_func={"auto": "Auto", "D": "Day", "W": "Week", "M": "Month", "Q": "Quarter", "Y": "Year"}.get)
            tt = eda.trend_table(df, dcol, None if meas == "(row count)" else meas, agg, freq)
            if len(tt) < 2:
                st.warning("Not enough periods to draw a trend.")
            else:
                show_plotly(px.line(tt, x="period", y="value", markers=True, color_discrete_sequence=[PRIMARY],
                                    title=f"{agg} of {meas} over time"), key="eda_trend")
    with tabs[5]:
        if len(nums) < 2:
            st.info("Need at least two numeric columns.")
        else:
            c1, c2, c3 = st.columns(3)
            x = c1.selectbox("X axis", nums, key="eda_x")
            y = c2.selectbox("Y axis", nums, index=1 if len(nums) > 1 else 0, key="eda_y")
            color = c3.selectbox("Colour by", ["(none)"] + cats, key="eda_color")
            d = sd if color == "(none)" else sd.assign(**{color: sd[color].astype(str)})
            show_plotly(px.scatter(d, x=x, y=y, color=None if color == "(none)" else color, opacity=0.6,
                                   title=f"{y} vs {x}", color_discrete_sequence=utils.PALETTE), key="eda_scatter")
    with tabs[6]:
        if not target:
            st.info("Choose a target column in the sidebar to unlock the target explorer.")
        else:
            feats = [c for c in nums + cats if c != target]
            if not feats:
                st.info("No feature columns available.")
            else:
                f = st.selectbox("Feature", feats, key="eda_tf_feat")
                is_num = f in nums
                d = sd.copy()
                if not is_num:
                    top = d[f].astype(str).value_counts().head(15).index
                    d = d[d[f].astype(str).isin(top)]
                    d[f] = d[f].astype(str)
                if task == "regression":
                    fig = (px.scatter(d, x=f, y=target, opacity=0.5, color_discrete_sequence=[PRIMARY]) if is_num
                           else px.box(d, x=f, y=target, color_discrete_sequence=[PRIMARY]))
                else:
                    d["__t"] = d[target].astype(str)
                    fig = (px.box(d, x="__t", y=f, color="__t", labels={"__t": target}, color_discrete_sequence=utils.PALETTE) if is_num
                           else px.histogram(d, x=f, color="__t", barnorm="percent", labels={"__t": target},
                                             color_discrete_sequence=utils.PALETTE))
                fig.update_layout(title=f"{f} vs {target}")
                show_plotly(fig, key="eda_target")
                if target in roles["numeric"] or task == "classification":
                    show_plotly(px.histogram(df, x=target, color_discrete_sequence=[PRIMARY], title=f"Distribution of {target}"),
                                key="eda_target_dist")


# ------------------------------------------------------------------ page: ML Lab
def _show_ml_results(res):
    ss = st.session_state
    lb = res.leaderboard
    best = lb.iloc[0]
    if res.task == "classification":
        k = st.columns(4)
        k[0].metric("🏆 Best model", res.best_name)
        k[1].metric("F1-score", f"{best['F1-score']:.3f}")
        k[2].metric("Accuracy", f"{best['Accuracy']:.3f}", f"{best['Accuracy'] - res.baseline:+.3f} vs baseline", delta_color="off")
        k[3].metric("Train / test rows", f"{res.n_train:,} / {res.n_test:,}")
    else:
        k = st.columns(4)
        k[0].metric("🏆 Best model", res.best_name)
        k[1].metric("R2", f"{best['R2']:.3f}")
        k[2].metric("RMSE", utils.human(best["RMSE"]))
        k[3].metric("Train / test rows", f"{res.n_train:,} / {res.n_test:,}")
    for n in res.notes:
        st.caption("ℹ️ " + n)
    if res.dropped:
        st.caption("Excluded from modelling: " + ", ".join(f"{c} ({why})" for c, why in res.dropped.items()))

    t1, t2, t3, t4 = st.tabs(["Leaderboard", "Detailed evaluation", "Explainability", "Download model"])
    with t1:
        show_df(lb)
        st.caption("Precision / recall / F1 are weighted averages across classes. 'Overfit gap' = training score minus test score." if res.task == "classification"
                   else "'Overfit gap' = training R2 minus test R2. A negative R2 means worse than predicting the average.")
        show_fig(eda.fig_model_comparison(lb, res.task))
    with t2:
        name = st.selectbox("Model", list(lb["Model"]), key="ml_eval_model")
        if res.task == "classification":
            cm = res.confusion[name]
            show_fig(eda.fig_confusion(cm, res.class_names, f"Confusion matrix - {name}"))
            from sklearn.metrics import classification_report
            rep = classification_report(res.y_test, res.predictions[name], labels=list(range(len(res.class_names))),
                                        target_names=res.class_names, output_dict=True, zero_division=0)
            rd = pd.DataFrame(rep).T.round(3).reset_index().rename(columns={"index": "Class"})
            show_df(rd)
        else:
            show_fig(eda.fig_actual_vs_pred(res.y_test, res.predictions[name], f"Actual vs predicted - {name}"))
            resid = res.y_test - res.predictions[name]
            show_plotly(px.histogram(x=resid, nbins=40, labels={"x": "Residual (actual - predicted)"},
                                     color_discrete_sequence=[PRIMARY], title="Residuals"), key="resid")
    with t3:
        if ss.importance is None:
            ss.importance = ml.compute_feature_importance(res)
        st.markdown(f"**Permutation importance - {res.best_name}** (how much the test score drops when a feature is shuffled)")
        c1, c2 = st.columns([3, 2])
        with c1:
            show_fig(eda.fig_feature_importance(ss.importance))
        with c2:
            show_df(ss.importance.head(15).round(4))
        st.markdown("**SHAP explanations** (Random Forest)")
        if st.button("Compute SHAP values", key="btn_shap"):
            with st.spinner("Computing SHAP values ..."):
                ss.shap_df, ss.shap_msg = ml.compute_shap(res)
            ss.figures, ss.pdf_bytes = None, None
        if ss.shap_df is not None:
            show_fig(eda.fig_feature_importance(ss.shap_df.rename(columns={"Mean |SHAP|": "Importance"}),
                                                title="SHAP - mean absolute impact on predictions"))
        elif ss.shap_msg and ss.shap_msg != "ok":
            st.info(ss.shap_msg)
    with t4:
        name = st.selectbox("Model to export", list(lb["Model"]), key="ml_export_model")
        st.download_button("⬇️ Download trained model (.joblib)", ml.export_model_bytes(res, name),
                           file_name=f"nova_{name.lower().replace(' ', '_')}.joblib", key="dl_model")
        st.code("import joblib\nbundle = joblib.load('nova_model.joblib')\nmodel = bundle['pipeline']\n"
                "# predictions = model.predict(new_dataframe[bundle['feature_columns']])", language="python")


def page_ml(target):
    ss = st.session_state
    if not target:
        st.warning("Select a **target column** in the sidebar - the column you want to predict.")
        return
    df, roles = get_clean(target)
    auto_task = ml.detect_task(df[target])
    c1, c2, c3 = st.columns([2, 2, 3])
    choice = c1.radio("Task type", ["Auto-detect", "Classification", "Regression"], horizontal=False, key="ml_task_choice")
    task = auto_task if choice == "Auto-detect" else choice.lower()
    c1.caption(f"Detected: **{auto_task}**" + (" (overridden)" if task != auto_task else ""))
    test_pct = c2.slider("Test set size (%)", 10, 40, 20, 5, key="ml_test")
    models = c3.multiselect("Models to compare", ml.available_models(task), default=ml.available_models(task), key=f"ml_models_{task}")

    clicked = st.button("🚀 Train & compare models", type="primary", key="btn_train")
    if clicked and not models:
        st.error("Select at least one model to compare.")
    elif clicked:
        bar = st.progress(0.0, text="Preparing ...")
        try:
            res = ml.train_and_compare(df, target, task=task, test_size=test_pct / 100, model_names=models,
                                       progress_cb=lambda f, m: bar.progress(float(min(max(f, 0), 1)), text=m))
            bar.progress(1.0, text="Explaining best model ...")
            ss.ml = res
            ss.importance = ml.compute_feature_importance(res)
            ss.shap_df, ss.shap_msg = None, None
            refresh_insights(target)
            save_history()
            bar.empty()
        except ValueError as exc:
            bar.empty()
            st.error(str(exc))
    if ss.ml is not None:
        _show_ml_results(ss.ml)
    else:
        st.info("Press **Train & compare models** to start.")


# ------------------------------------------------------------------ page: AI Insights
def page_insights(target):
    ss = st.session_state
    if ss.insights is None:
        st.info("Generate insights from your (cleaned) data" +
                (" and trained models." if ss.ml is not None else ". Train models in the ML Lab first for model-based insights."))
        if st.button("Generate insights", type="primary", key="btn_insights"):
            refresh_insights(target)
            st.rerun()
        return
    data = ss.insights
    st.markdown(f"#### Executive summary\n{data['summary']}")
    cats = list(dict.fromkeys(f["category"] for f in data["findings"]))
    icons = {"good": "✅", "warn": "⚠️", "info": "ℹ️"}
    st.markdown("#### Key findings")
    for cat in cats:
        with st.expander(f"{cat}", expanded=cat in ("Drivers", "Trends", "Model")):
            for f in [x for x in data["findings"] if x["category"] == cat]:
                st.markdown(f'<div class="finding {f["level"]}">{icons[f["level"]]} <b>{html.escape(f["title"])}</b><br>'
                            f'{utils_md(f["detail"])}</div>', unsafe_allow_html=True)
    if not data["associations"].empty:
        st.markdown(f"#### Association with `{target}`")
        a = data["associations"].head(15).iloc[::-1]
        show_plotly(px.bar(a, x="Score", y="Feature", orientation="h", color="Strength", hover_data=["Measure", "Direction"],
                           color_discrete_map={"strong": "#6C5CE7", "moderate": "#00B8A9", "weak": "#F59E0B", "negligible": "#CBD5E1"},
                           title="Strength of association (0 = none, 1 = perfect)"), key="assoc")
        with st.expander("Table"):
            show_df(data["associations"])
    st.markdown("#### 🎯 Recommendations")
    for i, r in enumerate(data["recommendations"], 1):
        st.markdown(f"**{i}.** {r}")
    st.caption("All insights are produced by transparent, locally executed Python logic (pandas, SciPy, scikit-learn). "
               "They describe associations in your data - not proven causes.")
    if st.button("Regenerate insights", key="btn_regen"):
        refresh_insights(target)
        st.rerun()


def utils_md(text: str) -> str:
    """Backticks -> <code> for the HTML finding cards."""
    parts = html.escape(text).split("`")
    return "".join(f"<code>{p}</code>" if i % 2 else p for i, p in enumerate(parts))


# ------------------------------------------------------------------ page: Reports & Export
def insights_markdown(data, name, target):
    lines = [f"# NOVA AI insights - {name}", "", f"**Target:** {target or 'none'}", "", "## Summary", data["summary"], ""]
    cur = None
    for f in data["findings"]:
        if f["category"] != cur:
            cur = f["category"]
            lines += ["", f"## {cur}"]
        lines.append(f"- **{f['title']}** - {f['detail']}")
    lines += ["", "## Recommendations"] + [f"{i}. {r}" for i, r in enumerate(data["recommendations"], 1)]
    return "\n".join(lines)


def page_reports(target):
    ss = st.session_state
    df, roles = get_clean(target)
    st.markdown("### Downloads")
    c = st.columns(3)
    c[0].download_button("⬇️ Cleaned dataset (CSV)", csv_bytes(df), file_name="nova_cleaned_dataset.csv", mime="text/csv", key="r_clean")
    if ss.insights is not None:
        c[1].download_button("⬇️ Insights (Markdown)", insights_markdown(ss.insights, ss.dataset_name, target).encode("utf-8"),
                             file_name="nova_insights.md", mime="text/markdown", key="r_md")
    if ss.ml is not None:
        c[2].download_button("⬇️ Best model (.joblib)", ml.export_model_bytes(ss.ml), file_name="nova_best_model.joblib", key="r_model")

    st.markdown("### PDF report & chart pack")
    st.write("Builds every chart, assembles the PDF (overview, cleaning log, EDA, findings, model comparison, "
             "feature importance, recommendations) and a ZIP of all charts as PNG images.")
    if ss.ml is None and target:
        st.caption("Tip: train models in the **ML Lab** (or run the full analysis) first to include model results in the report.")
    if st.button("📄 Generate report", type="primary", key="btn_report"):
        with st.spinner("Building charts and PDF ..."):
            if ss.insights is None:
                refresh_insights(target)
            ss.figures = pipeline.build_report_figures(df, roles, target, ss.ml, ss.importance, ss.shap_df)
            ss.pdf_bytes = report.generate_pdf(ss.dataset_name, ss.profile, ss.clean_log, ss.clean_stats, ss.figures,
                                               ss.ml, ss.importance, ss.insights, target)
    if ss.pdf_bytes is not None and ss.figures is not None:
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Download PDF report", ss.pdf_bytes, file_name="NOVA_AI_Report.pdf", mime="application/pdf", key="dl_pdf")
        d2.download_button("⬇️ Download charts (PNG, .zip)", eda.charts_zip(ss.figures), file_name="nova_charts.zip",
                           mime="application/zip", key="dl_zip")
        with st.expander("Preview charts included"):
            for name, fig in ss.figures.items():
                st.markdown(f"**{name}**")
                show_fig(fig)


# ------------------------------------------------------------------ page: History
def page_history():
    h = database.load_history()
    if h.empty:
        st.info("No analyses saved yet. History is recorded whenever models are trained.")
        return
    show_df(h.drop(columns=["id"]))
    if st.button("Clear history", key="btn_clear_hist"):
        database.clear_history()
        st.rerun()


# ------------------------------------------------------------------ main
def sidebar():
    ss = st.session_state
    with st.sidebar:
        st.markdown(f"<h2 style='color:{PRIMARY};margin-bottom:0'>🧠 NOVA AI</h2><small>Data Intelligence Copilot</small>",
                    unsafe_allow_html=True)
        st.write("")
        up = st.file_uploader("Upload a CSV dataset", type=["csv"], key=f"uploader_{ss.uploader_key}")
        if up is not None:
            sig = (up.name, up.size)
            if ss.last_upload_sig != sig:
                try:
                    load_dataset(utils.read_csv_smart(up), up.name)
                    ss.last_upload_sig = sig
                except Exception as exc:
                    st.error(f"Could not read the file: {exc}")
        st.caption("Try a sample")
        sc = st.columns(2)
        for col, (label, (fname, _)) in zip(sc, SAMPLES.items()):
            if col.button(label, key=f"sample_{label}"):
                load_dataset(utils.read_csv_smart(BASE / "sample_data" / fname), fname)
                st.rerun()
        target = None
        if ss.raw_df is not None:
            st.divider()
            options = ["(none)"] + list(ss.raw_df.columns)
            if ss.target_choice not in options:
                ss.target_choice = "(none)"
            choice = st.selectbox("🎯 Target column (what to predict)", options, key="target_choice")
            target = None if choice == "(none)" else choice
            if target:
                st.caption(f"Detected task: **{ml.detect_task(ss.raw_df[target])}**")
            st.caption(f"📁 {ss.dataset_name}  \n{len(ss.raw_df):,} rows x {ss.raw_df.shape[1]} columns")
        st.divider()
        st.radio("Navigate", PAGES, key="page", label_visibility="collapsed")
        if ss.raw_df is not None and st.button("Reset session", key="btn_reset"):
            for k in list(ss.keys()):
                if k not in ("uploader_key",):
                    del ss[k]
            ss.uploader_key += 1
            st.rerun()
    return target


def main():
    init_state()
    target = sidebar()
    ss = st.session_state
    if target != ss.last_target:  # target changed -> models / insights are stale
        for k in ("ml", "importance", "shap_df", "shap_msg", "insights", "figures", "pdf_bytes"):
            ss[k] = None
        ss.last_target = target
    banner()
    page = ss.page
    if page.endswith("History"):
        page_history()
        return
    if need_dataset():
        return
    if page.endswith("Dataset Analyzer"):
        page_analyzer(target)
    elif page.endswith("Data Cleaning"):
        page_cleaning(target)
    elif page.endswith("EDA Studio"):
        page_eda(target)
    elif page.endswith("ML Lab"):
        page_ml(target)
    elif page.endswith("AI Insights"):
        page_insights(target)
    elif page.endswith("Reports & Export"):
        page_reports(target)


main()
