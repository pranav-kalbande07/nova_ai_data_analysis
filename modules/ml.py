"""Machine-learning lab: automatic task detection, training, comparison, explainability."""
from __future__ import annotations

import io
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype, is_integer_dtype
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingClassifier, GradientBoostingRegressor,
                              RandomForestClassifier, RandomForestRegressor)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from .profiler import column_roles, looks_like_id_name

CLASSIFICATION_MODELS = ["Logistic Regression", "Decision Tree", "Random Forest", "KNN", "Gradient Boosting"]
REGRESSION_MODELS = ["Linear Regression", "Decision Tree", "Random Forest", "Gradient Boosting"]


@dataclass
class MLResult:
    task: str
    target: str
    class_names: Optional[list]
    leaderboard: pd.DataFrame
    models: dict
    predictions: dict
    confusion: dict
    best_name: str
    X_test: pd.DataFrame
    y_test: np.ndarray
    feature_cols: list
    numeric_cols: list
    cat_cols: list
    dropped: dict
    n_train: int
    n_test: int
    n_rows_used: int
    baseline: float
    metric_name: str
    notes: list = field(default_factory=list)


def available_models(task: str) -> list:
    return CLASSIFICATION_MODELS if task == "classification" else REGRESSION_MODELS


def guess_target(df: pd.DataFrame) -> Optional[str]:
    """Pick a sensible default target column from its name, falling back to the last usable column."""
    roles = column_roles(df)
    usable = [c for c in df.columns if c not in roles["id"] + roles["text"] + roles["datetime"]]
    hints = ["churn", "target", "label", "outcome", "survived", "default", "profit", "revenue", "sales",
             "price", "score", "returned", "status", "class"]
    low = {c: str(c).lower() for c in usable}
    for h in hints:
        for c in usable:
            if h in low[c]:
                return c
    return usable[-1] if usable else None


def detect_task(y: pd.Series) -> str:
    y = y.dropna()
    if len(y) == 0:
        return "classification"
    if is_bool_dtype(y) or not is_numeric_dtype(y):
        return "classification"
    nun = y.nunique()
    if is_integer_dtype(y):
        return "classification" if nun <= 15 else "regression"
    vals = y.to_numpy(dtype=float)
    if np.all(np.mod(vals, 1) == 0) and nun <= 10:
        return "classification"
    return "regression"


def _make_ohe():
    kw = dict(handle_unknown="infrequent_if_exist", min_frequency=0.01)
    try:
        return OneHotEncoder(sparse_output=False, **kw)
    except TypeError:  # scikit-learn < 1.2
        return OneHotEncoder(sparse=False, **kw)


def prepare_features(df: pd.DataFrame, target: str):
    X = df.drop(columns=[target]).copy()
    roles = column_roles(X)
    dropped = {}
    for c in roles["id"]:
        dropped[c] = "identifier-like column"
    for c in roles["text"]:
        dropped[c] = "free-text column"
    numeric = list(roles["numeric"])
    cats = list(roles["categorical"]) + list(roles["boolean"])

    for c in roles["datetime"]:
        d = pd.to_datetime(X[c], errors="coerce")
        for part, vals in (("year", d.dt.year), ("month", d.dt.month), ("dayofweek", d.dt.dayofweek)):
            X[f"{c}_{part}"] = vals
            numeric.append(f"{c}_{part}")
        X = X.drop(columns=[c])

    for c in numeric:
        X[c] = pd.to_numeric(X[c], errors="coerce").astype(float)

    for c in list(numeric):
        if X[c].nunique(dropna=True) <= 1:
            dropped[c] = "constant column"
            numeric.remove(c)
    for c in list(cats):
        nun = X[c].nunique(dropna=True)
        if nun <= 1:
            dropped[c] = "constant column"
            cats.remove(c)
        elif nun > 100:
            dropped[c] = "too many categories (>100)"
            cats.remove(c)

    for c in cats:
        s = X[c].astype(object)
        s = s.where(s.notna(), np.nan)
        X[c] = s.map(lambda v: v if (isinstance(v, float) and np.isnan(v)) else str(v))

    feature_cols = numeric + cats
    return X[feature_cols], numeric, cats, dropped


def build_preprocessor(numeric_cols, cat_cols) -> ColumnTransformer:
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", _make_ohe())])
    transformers = []
    if numeric_cols:
        transformers.append(("num", num, numeric_cols))
    if cat_cols:
        transformers.append(("cat", cat, cat_cols))
    return ColumnTransformer(transformers, remainder="drop")


def _get_models(task: str, random_state: int) -> dict:
    if task == "classification":
        return {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=random_state),
            "Random Forest": RandomForestClassifier(n_estimators=150, n_jobs=-1, random_state=random_state),
            "KNN": KNeighborsClassifier(n_neighbors=5),
            "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, random_state=random_state),
        }
    return {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=random_state),
        "Random Forest": RandomForestRegressor(n_estimators=150, n_jobs=-1, random_state=random_state),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=100, random_state=random_state),
    }


def train_and_compare(df: pd.DataFrame, target: str, task: Optional[str] = None, test_size: float = 0.2,
                      model_names: Optional[list] = None, random_state: int = 42, max_rows: int = 30000,
                      progress_cb: Optional[Callable[[float, str], None]] = None) -> MLResult:
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' not found.")
    notes = []
    data = df[df[target].notna()].copy()
    task = task or detect_task(data[target])

    X, numeric_cols, cat_cols, dropped = prepare_features(data, target)
    if X.shape[1] == 0:
        raise ValueError("No usable feature columns remain after removing IDs, text and constant columns.")
    y_raw = data[target]

    class_names = None
    if task == "classification":
        if is_numeric_dtype(y_raw) and not is_bool_dtype(y_raw) and np.all(np.mod(y_raw.to_numpy(dtype=float), 1) == 0):
            y_raw = y_raw.astype(int)
        if y_raw.nunique() > 30:
            raise ValueError(f"'{target}' has {y_raw.nunique()} distinct values - too many for classification. "
                             f"Choose Regression or another target.")
        counts = y_raw.value_counts()
        rare = counts[counts < 3].index
        if len(rare):
            keep = ~y_raw.isin(rare)
            X, y_raw = X[keep], y_raw[keep]
            notes.append(f"Removed {int((~keep).sum())} row(s) belonging to classes with fewer than 3 samples.")
        if y_raw.nunique() < 2:
            raise ValueError("The target needs at least two classes with 3+ samples each.")
        le = LabelEncoder()
        y = pd.Series(le.fit_transform(y_raw), index=y_raw.index)
        class_names = [str(c) for c in le.classes_]
    else:
        y = pd.to_numeric(y_raw, errors="coerce")
        keep = y.notna()
        X, y = X[keep], y[keep]
        if y.nunique() < 3:
            raise ValueError("The target has fewer than 3 distinct numeric values - use Classification.")

    if len(X) < 30:
        raise ValueError(f"Only {len(X)} usable rows - at least 30 are needed to train and test models.")
    if len(X) > max_rows:
        idx = np.random.RandomState(random_state).choice(len(X), max_rows, replace=False)
        X, y = X.iloc[idx], y.iloc[idx]
        notes.append(f"Large dataset: a random sample of {max_rows:,} rows was used for speed.")

    stratify = y if task == "classification" else None
    try:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=stratify)
    except ValueError:
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=test_size, random_state=random_state)
        notes.append("Stratified split was not possible; a plain random split was used.")

    all_models = _get_models(task, random_state)
    names = [m for m in (model_names or list(all_models)) if m in all_models]
    if not names:
        raise ValueError("Select at least one model.")

    models, preds, cms, rows = {}, {}, {}, []
    for i, name in enumerate(names):
        if progress_cb:
            progress_cb(i / len(names), f"Training {name} ...")
        pipe = Pipeline([("prep", build_preprocessor(numeric_cols, cat_cols)), ("model", all_models[name])])
        t0 = time.time()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(X_tr, y_tr)
                y_pred = pipe.predict(X_te)
                sample = X_tr.sample(min(3000, len(X_tr)), random_state=0)
                y_tr_pred = pipe.predict(sample)
                y_tr_s = y_tr.loc[sample.index]
        except Exception as exc:  # pragma: no cover - defensive
            notes.append(f"{name} failed and was skipped ({type(exc).__name__}: {exc}).")
            continue
        secs = time.time() - t0
        models[name] = pipe
        preds[name] = y_pred
        if task == "classification":
            auc = np.nan
            if len(class_names) == 2:
                try:
                    auc = roc_auc_score(y_te, pipe.predict_proba(X_te)[:, 1])
                except Exception:
                    pass
            acc = accuracy_score(y_te, y_pred)
            train_acc = accuracy_score(y_tr_s, y_tr_pred)
            cms[name] = confusion_matrix(y_te, y_pred, labels=list(range(len(class_names))))
            row = {"Model": name, "Accuracy": acc,
                   "Precision": precision_score(y_te, y_pred, average="weighted", zero_division=0),
                   "Recall": recall_score(y_te, y_pred, average="weighted", zero_division=0),
                   "F1-score": f1_score(y_te, y_pred, average="weighted", zero_division=0)}
            if len(class_names) == 2:
                row["ROC-AUC"] = auc
            row["Train accuracy"] = train_acc
            row["Overfit gap"] = train_acc - acc
        else:
            r2 = r2_score(y_te, y_pred)
            train_r2 = r2_score(y_tr_s, y_tr_pred)
            row = {"Model": name, "MAE": mean_absolute_error(y_te, y_pred),
                   "RMSE": float(np.sqrt(mean_squared_error(y_te, y_pred))), "R2": r2,
                   "Train R2": train_r2, "Overfit gap": train_r2 - r2}
        row["Time (s)"] = secs
        rows.append(row)

    if not rows:
        raise ValueError("All models failed to train. Please check the data.")
    if progress_cb:
        progress_cb(1.0, "Done")

    lb = pd.DataFrame(rows)
    key = "F1-score" if task == "classification" else "R2"
    lb = lb.sort_values(key, ascending=False).reset_index(drop=True)
    lb = lb.round(4)
    best = lb.loc[0, "Model"]

    if task == "classification":
        baseline = float(np.bincount(np.asarray(y_te)).max() / len(y_te))
        metric_name = "F1-score (weighted)"
    else:
        baseline, metric_name = 0.0, "R2"

    return MLResult(task=task, target=target, class_names=class_names, leaderboard=lb, models=models,
                    predictions=preds, confusion=cms, best_name=best, X_test=X_te,
                    y_test=np.asarray(y_te), feature_cols=list(X.columns), numeric_cols=numeric_cols,
                    cat_cols=cat_cols, dropped=dropped, n_train=len(X_tr), n_test=len(X_te),
                    n_rows_used=len(X), baseline=baseline, metric_name=metric_name, notes=notes)


def compute_feature_importance(res: MLResult, model_name: Optional[str] = None, n_repeats: int = 5,
                               max_samples: int = 1000) -> pd.DataFrame:
    """Model-agnostic permutation importance on the original (human-readable) columns."""
    pipe = res.models[model_name or res.best_name]
    Xs, ys = res.X_test, res.y_test
    if len(Xs) > max_samples:
        idx = np.random.RandomState(0).choice(len(Xs), max_samples, replace=False)
        Xs, ys = Xs.iloc[idx], ys[idx]
    scoring = "f1_weighted" if res.task == "classification" else "r2"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = permutation_importance(pipe, Xs, ys, n_repeats=n_repeats, random_state=0, scoring=scoring, n_jobs=1)
    imp = pd.DataFrame({"Feature": list(Xs.columns), "Importance": r.importances_mean, "Std": r.importances_std})
    pos = imp["Importance"].clip(lower=0)
    imp["Share %"] = (100 * pos / pos.sum()).round(1) if pos.sum() > 0 else 0.0
    return imp.sort_values("Importance", ascending=False).reset_index(drop=True)


def compute_shap(res: MLResult, max_samples: int = 200):
    """SHAP values for the Random Forest (if SHAP is installed). Returns (DataFrame | None, message)."""
    try:
        import shap  # noqa: F401
    except Exception:
        return None, "SHAP is not installed. Run:  pip install shap   (permutation importance is shown instead)."
    if "Random Forest" not in res.models:
        return None, "Train the Random Forest model to enable SHAP explanations."
    try:
        pipe = res.models["Random Forest"]
        Xs = res.X_test.sample(min(max_samples, len(res.X_test)), random_state=0)
        Xt = pipe.named_steps["prep"].transform(Xs)
        names = [n.split("__", 1)[-1] for n in pipe.named_steps["prep"].get_feature_names_out()]
        explainer = shap.TreeExplainer(pipe.named_steps["model"])
        try:
            vals = explainer.shap_values(Xt, check_additivity=False)
        except TypeError:
            vals = explainer.shap_values(Xt)
        if isinstance(vals, list):
            arr = np.mean([np.abs(v) for v in vals], axis=0)
        else:
            vals = np.asarray(vals)
            arr = np.abs(vals).mean(axis=-1) if vals.ndim == 3 else np.abs(vals)
        out = pd.DataFrame({"Feature": names, "Mean |SHAP|": arr.mean(axis=0)})
        return out.sort_values("Mean |SHAP|", ascending=False).reset_index(drop=True), "ok"
    except Exception as exc:
        return None, f"SHAP could not be computed ({type(exc).__name__}: {exc})."


def export_model_bytes(res: MLResult, model_name: Optional[str] = None) -> bytes:
    import joblib
    name = model_name or res.best_name
    buf = io.BytesIO()
    joblib.dump({"pipeline": res.models[name], "model_name": name, "task": res.task, "target": res.target,
                 "class_names": res.class_names, "feature_columns": res.feature_cols}, buf)
    return buf.getvalue()
