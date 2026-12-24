"""
Student Performance Prediction System (Topic No. 2 - ML Project)
----------------------------------------------------------------
A complete end-to-end Machine Learning web application built with
Streamlit, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, and Plotly.

Dataset Connection:
- Automatically connects to `Student.csv` located in the same folder.
- Detects invalid/mismatched files (e.g., a Jupyter notebook JSON saved
  with a .csv extension) and clearly reports the issue.
- Supports uploading any tabular dataset (.csv, .xlsx, .json) or running
  with a built-in synthetic demo dataset (1,000 student records) without
  overwriting your local `Student.csv`.

Run command:
    pip install -r requirements.txt
    streamlit run app.py
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
LOCAL_DATASET_PATH = BASE_DIR / "Student.csv"

LIKELY_TARGETS = [
    "final_score",
    "performance index",
    "exam_score",
    "exam score",
    "total_score",
    "total score",
    "average_score",
    "g3",
    "final_grade",
    "final grade",
    "grade",
    "score",
    "gpa",
    "cgpa",
    "math score",
    "pass",
    "result",
    "status",
    "target",
]

LIKELY_ID_TOKENS = {"id", "student_id", "studentid", "roll", "roll_no", "name", "email", "index"}

st.set_page_config(
    page_title="Student Performance Prediction System",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Theme-safe custom styling
st.markdown(
    """
    <style>
        .hero-banner {
            padding: 1.25rem 1.5rem;
            border-radius: 0.75rem;
            background: linear-gradient(135deg, rgba(59, 130, 246, 0.14), rgba(16, 185, 129, 0.12));
            border: 1px solid rgba(99, 102, 241, 0.25);
            margin-bottom: 1.25rem;
        }
        .hero-banner h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.85rem;
        }
        .hero-banner p {
            margin: 0;
            opacity: 0.88;
        }
        .result-card {
            padding: 1.2rem 1.4rem;
            border-radius: 0.75rem;
            border: 1px solid rgba(99, 102, 241, 0.3);
            background: rgba(99, 102, 241, 0.08);
            margin-bottom: 1rem;
        }
        .result-value {
            font-size: 2.2rem;
            font-weight: 700;
            margin: 0.2rem 0;
        }
        .status-pass {
            color: #10b981;
            font-weight: 700;
        }
        .status-fail {
            color: #ef4444;
            font-weight: 700;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Dataset Generation, Loading & Validation
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def generate_demo_dataset(n_samples: int = 1000, seed: int = 42) -> pd.DataFrame:
    """Create a realistic synthetic Student Performance dataset for demos/testing."""
    rng = np.random.default_rng(seed)

    study_hours = np.round(rng.uniform(2, 35, size=n_samples), 1)
    attendance = np.round(np.clip(rng.normal(82, 11, size=n_samples), 45, 100), 1)
    previous_scores = np.round(np.clip(rng.normal(68, 14, size=n_samples), 30, 98), 1)
    sleep_hours = np.round(np.clip(rng.normal(7.0, 1.2, size=n_samples), 4.0, 10.0), 1)
    assignments_pct = np.round(np.clip(rng.normal(78, 15, size=n_samples), 25, 100), 1)
    tutoring = rng.integers(0, 7, size=n_samples)

    parental_edu = rng.choice(
        ["High School", "Bachelor's", "Master's", "PhD"],
        size=n_samples,
        p=[0.35, 0.38, 0.20, 0.07],
    )
    internet = rng.choice(["Yes", "No"], size=n_samples, p=[0.80, 0.20])
    extracurricular = rng.choice(["Yes", "No"], size=n_samples, p=[0.52, 0.48])
    school_type = rng.choice(["Public", "Private"], size=n_samples, p=[0.65, 0.35])

    edu_bonus = pd.Series(parental_edu).map(
        {"High School": 0.0, "Bachelor's": 2.5, "Master's": 4.5, "PhD": 6.0}
    ).to_numpy()
    internet_bonus = np.where(internet == "Yes", 2.8, 0.0)
    extra_bonus = np.where(extracurricular == "Yes", 1.2, 0.0)
    school_bonus = np.where(school_type == "Private", 1.5, 0.0)
    sleep_effect = -1.2 * np.abs(sleep_hours - 7.5)

    noise = rng.normal(0, 4.8, size=n_samples)
    raw_score = (
        6.0
        + 0.72 * study_hours
        + 0.26 * attendance
        + 0.38 * previous_scores
        + 0.14 * assignments_pct
        + 1.35 * tutoring
        + sleep_effect
        + edu_bonus
        + internet_bonus
        + extra_bonus
        + school_bonus
        + noise
    )
    final_score = np.round(np.clip(raw_score, 0, 100), 1)

    return pd.DataFrame(
        {
            "Study_Hours_Per_Week": study_hours,
            "Attendance_Percent": attendance,
            "Previous_Exam_Score": previous_scores,
            "Sleep_Hours": sleep_hours,
            "Assignments_Completed_Percent": assignments_pct,
            "Tutoring_Sessions_Per_Month": tutoring,
            "Parental_Education": parental_edu,
            "Internet_Access": internet,
            "Extracurricular": extracurricular,
            "School_Type": school_type,
            "Final_Score": final_score,
        }
    )


def _decode_bytes(raw_bytes: bytes) -> str:
    """Decode text bytes using UTF-8 (with BOM support) or latin-1 fallback."""
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _detect_notebook_json(text: str) -> Optional[str]:
    """Return a descriptive message if the file content is a Jupyter notebook JSON."""
    stripped = text.lstrip()
    if not stripped.startswith("{"):
        return None
    try:
        payload = json.loads(stripped)
    except json.JSONDecodeError:
        return None

    if isinstance(payload, dict) and "cells" in payload and "nbformat" in payload:
        title_hint = ""
        cells = payload.get("cells", [])
        if cells and isinstance(cells[0], dict):
            source = "".join(cells[0].get("source", []))
            if "titanic" in source.lower():
                title_hint = " (Kaggle Titanic notebook)"
            elif len(cells) > 2:
                joined = " ".join("".join(c.get("source", [])) for c in cells[:5]).lower()
                if "titanic" in joined:
                    title_hint = " (Kaggle Titanic notebook)"
        return (
            f"The selected file is a **Jupyter Notebook JSON (`.ipynb`)**{title_hint}, "
            "not a tabular Student Performance CSV dataset. "
            "Please replace `Student.csv` with a real tabular dataset "
            "(`.csv`, `.xlsx`, or `.json`), upload a file in the sidebar, "
            "or select the **Built-in Demo Dataset** to test the app immediately."
        )
    return None


def _detect_csv_delimiter(sample_text: str) -> str:
    """Auto-detect delimiter for CSV files (supports ',', ';', tab, '|')."""
    try:
        dialect = csv.Sniffer().sniff(sample_text[:8192], delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        first_line = sample_text.splitlines()[0] if sample_text.splitlines() else ""
        counts = {d: first_line.count(d) for d in (",", ";", "\t", "|")}
        best = max(counts, key=counts.get)
        return best if counts[best] > 0 else ","


def load_tabular_bytes(
    raw_bytes: bytes,
    filename: str,
    min_rows: int = 10,
    min_cols: int = 2,
) -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """
    Validate and load a dataset from raw bytes.
    Returns (DataFrame, error_message).
    """
    if not raw_bytes or len(raw_bytes.strip()) == 0:
        return None, f"`{filename}` is empty."

    suffix = Path(filename).suffix.lower()

    if suffix in (".xlsx", ".xls"):
        try:
            df = pd.read_excel(io.BytesIO(raw_bytes))
        except Exception as exc:
            return None, f"Failed to read Excel file `{filename}`: {exc}"
    else:
        text = _decode_bytes(raw_bytes)
        nb_error = _detect_notebook_json(text)
        if nb_error:
            return None, nb_error

        if suffix == ".json":
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    df = pd.DataFrame(parsed)
                elif isinstance(parsed, dict):
                    df = pd.json_normalize(parsed)
                else:
                    return None, f"Unsupported JSON structure in `{filename}`."
            except json.JSONDecodeError:
                try:
                    df = pd.read_json(io.StringIO(text), lines=True)
                except Exception as exc:
                    return None, f"Failed to parse JSON file `{filename}`: {exc}"
        else:
            delimiter = _detect_csv_delimiter(text)
            try:
                df = pd.read_csv(io.StringIO(text), sep=delimiter)
            except Exception as exc:
                return None, f"Failed to parse CSV file `{filename}`: {exc}"

            if df.shape[1] == 1:
                for alt_sep in (",", ";", "\t", "|"):
                    if alt_sep == delimiter:
                        continue
                    try:
                        alt_df = pd.read_csv(io.StringIO(text), sep=alt_sep)
                        if alt_df.shape[1] > 1:
                            df = alt_df
                            break
                    except Exception:
                        continue

    df.columns = [str(col).strip() for col in df.columns]

    # Convert boolean columns to string for consistent imputation & display
    for col in df.select_dtypes(include=["bool"]).columns:
        df[col] = df[col].astype(str)

    if df.shape[0] < min_rows or df.shape[1] < min_cols:
        return (
            None,
            f"`{filename}` has shape {df.shape}. A valid file needs at least {min_rows} row(s) and {min_cols} column(s).",
        )

    return df, None


def load_local_student_csv() -> Tuple[Optional[pd.DataFrame], Optional[str]]:
    """Read and validate `Student.csv` from the project directory."""
    if not LOCAL_DATASET_PATH.exists():
        return (
            None,
            f"`{LOCAL_DATASET_PATH.name}` was not found in `{BASE_DIR}`. "
            "Place your dataset there, upload one in the sidebar, or choose the **Built-in Demo Dataset**.",
        )
    try:
        raw_bytes = LOCAL_DATASET_PATH.read_bytes()
    except Exception as exc:
        return None, f"Could not read `{LOCAL_DATASET_PATH}`: {exc}"

    return load_tabular_bytes(raw_bytes, LOCAL_DATASET_PATH.name)


# ---------------------------------------------------------------------------
# Column Detection & Scoring Helpers
# ---------------------------------------------------------------------------
def guess_target_column(df: pd.DataFrame) -> str:
    """Pick the most likely student performance target column."""
    lower_map = {col.lower(): col for col in df.columns}
    for candidate in LIKELY_TARGETS:
        if candidate in lower_map:
            return lower_map[candidate]
    for col in df.columns:
        low = col.lower()
        if any(k in low for k in ("score", "grade", "gpa", "cgpa", "performance", "mark", "result")):
            return col
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return numeric_cols[-1] if numeric_cols else df.columns[-1]


def guess_id_columns(df: pd.DataFrame, target_col: str) -> List[str]:
    """Identify columns that look like unique row identifiers."""
    id_cols: List[str] = []
    for col in df.columns:
        if col == target_col:
            continue
        low = col.lower().replace("-", "_").replace(" ", "_")
        tokens = set(low.split("_"))
        if low in LIKELY_ID_TOKENS or (tokens & {"id", "roll", "email"}):
            id_cols.append(col)
    return id_cols


def infer_task_type(series: pd.Series) -> str:
    """Infer whether target is Regression or Classification."""
    if pd.api.types.is_numeric_dtype(series) and series.dropna().nunique() > 10:
        return "Regression"
    return "Classification"


def detect_scale_defaults(series: pd.Series) -> Tuple[float, float, float]:
    """Determine (scale_min, scale_max, default_pass) from numeric target."""
    s = series.dropna()
    t_min = float(s.min())
    t_max = float(s.max())
    if t_max <= 4.5 and t_min >= 0:
        return 0.0, 4.0, 2.0
    if t_max <= 10.5 and t_min >= 0:
        return 0.0, 10.0, 4.0
    if t_max <= 20.5 and t_min >= 0:
        return 0.0, 20.0, 10.0
    if t_max <= 100.5 and t_min >= 0:
        return 0.0, 100.0, 40.0
    return float(np.floor(t_min)), float(np.ceil(t_max)), float(round(t_min + 0.4 * (t_max - t_min), 1))


def get_grade_band(score: float, pass_mark: float, scale_max: float) -> str:
    """Map numeric score to a readable grade band proportional to scale_max."""
    if score < pass_mark:
        return "F (Fail)"
    pct = (score / scale_max) * 100.0 if scale_max > 0 else 0.0
    if pct >= 90:
        return "A+ (Outstanding)"
    if pct >= 80:
        return "A (Excellent)"
    if pct >= 70:
        return "B (Good)"
    if pct >= 60:
        return "C (Average)"
    return "D (Pass)"


def get_feature_names(preprocessor: ColumnTransformer) -> List[str]:
    """Return clean feature names after preprocessing."""
    try:
        raw_names = preprocessor.get_feature_names_out()
        return [n.replace("num__", "").replace("cat__", "") for n in raw_names]
    except Exception:
        return []


def extract_feature_importance(pipeline: Pipeline) -> Optional[pd.DataFrame]:
    """Extract normalized importance or absolute coefficient magnitudes."""
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    names = get_feature_names(preprocessor)
    if not names:
        return None

    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        values = np.abs(coef) if coef.ndim == 1 else np.mean(np.abs(coef), axis=0)
    else:
        return None

    if len(values) != len(names):
        return None

    total = values.sum()
    if total > 0:
        values = values / total * 100.0

    imp_df = (
        pd.DataFrame({"Feature": names, "Importance (%)": values})
        .sort_values("Importance (%)", ascending=False)
        .reset_index(drop=True)
    )
    return imp_df


# ---------------------------------------------------------------------------
# Model Training & Evaluation
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def train_and_evaluate(
    df: pd.DataFrame,
    feature_cols: Tuple[str, ...],
    target_col: str,
    task_type: str,
    test_size: float,
    random_state: int,
) -> Dict[str, Any]:
    """Preprocess features, train multiple Scikit-learn models, and evaluate them."""
    work_df = df.dropna(subset=[target_col]).copy()
    X = work_df[list(feature_cols)].copy()
    y_raw = work_df[target_col].copy()

    # Remove datetime or all-null feature columns
    usable_features: List[str] = []
    dropped_features: List[str] = []
    for col in X.columns:
        if pd.api.types.is_datetime64_any_dtype(X[col]) or X[col].dropna().empty:
            dropped_features.append(col)
        elif X[col].dropna().nunique() <= 1:
            dropped_features.append(col)
        else:
            usable_features.append(col)

    if not usable_features:
        raise ValueError("No usable feature columns remain after removing empty/constant/datetime columns.")

    X = X[usable_features]
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in usable_features if c not in numeric_cols]

    transformers: List[Tuple[str, Pipeline, List[str]]] = []
    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                categorical_cols,
            )
        )

    def make_preprocessor() -> ColumnTransformer:
        return ColumnTransformer(transformers=transformers, remainder="drop")

    label_encoder: Optional[LabelEncoder] = None
    class_names: Optional[List[str]] = None

    if task_type == "Classification":
        label_encoder = LabelEncoder()
        y = label_encoder.fit_transform(y_raw.astype(str))
        class_names = [str(c) for c in label_encoder.classes_]
        if len(y) < 5 or len(class_names) < 2:
            raise ValueError("Classification requires at least 5 valid rows and 2 distinct target classes.")
        class_counts = pd.Series(y).value_counts()
        stratify = y if class_counts.min() >= 2 else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=stratify
        )
        cv_folds = min(5, int(pd.Series(y_train).value_counts().min()))
        min_fold_size = max(1, (len(X_train) * (cv_folds - 1)) // cv_folds) if cv_folds >= 2 else len(X_train)
        n_neighbors = min(5, min_fold_size)
        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=random_state),
            "Decision Tree": DecisionTreeClassifier(max_depth=6, random_state=random_state),
            "Random Forest": RandomForestClassifier(
                n_estimators=150, max_depth=12, random_state=random_state, n_jobs=-1
            ),
            "Gradient Boosting": GradientBoostingClassifier(random_state=random_state),
            "K-Nearest Neighbors": KNeighborsClassifier(n_neighbors=n_neighbors),
        }
        cv_scoring = "accuracy"
        primary_metric = "F1-Score (Weighted)"
    else:
        y = pd.to_numeric(y_raw, errors="coerce")
        valid_mask = y.notna()
        X = X.loc[valid_mask]
        y = y.loc[valid_mask]
        if len(X) < 5:
            raise ValueError("Regression requires at least 5 valid numeric target rows.")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )
        models = {
            "Linear Regression": LinearRegression(),
            "Ridge Regression": Ridge(alpha=1.0),
            "Decision Tree": DecisionTreeRegressor(max_depth=6, random_state=random_state),
            "Random Forest": RandomForestRegressor(
                n_estimators=150, max_depth=12, random_state=random_state, n_jobs=-1
            ),
            "Gradient Boosting": GradientBoostingRegressor(random_state=random_state),
        }
        cv_folds = min(5, max(0, len(X_train) // 5))
        cv_scoring = "r2"
        primary_metric = "R² Score"

    results_rows: List[Dict[str, Any]] = []
    pipelines: Dict[str, Pipeline] = {}
    predictions: Dict[str, np.ndarray] = {}
    probabilities: Dict[str, Optional[np.ndarray]] = {}

    for name, estimator in models.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", make_preprocessor()),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        pipelines[name] = pipe
        predictions[name] = y_pred

        cv_mean = np.nan
        if cv_folds >= 2:
            try:
                cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv_folds, scoring=cv_scoring)
                cv_mean = float(np.mean(cv_scores))
            except Exception:
                cv_mean = np.nan

        if task_type == "Regression":
            mse = mean_squared_error(y_test, y_pred)
            results_rows.append(
                {
                    "Model": name,
                    "R² Score": round(float(r2_score(y_test, y_pred)), 4),
                    "MAE": round(float(mean_absolute_error(y_test, y_pred)), 4),
                    "RMSE": round(float(np.sqrt(mse)), 4),
                    f"CV R² ({cv_folds}-Fold)" if cv_folds >= 2 else "CV R²": (
                        round(cv_mean, 4) if not np.isnan(cv_mean) else None
                    ),
                }
            )
            probabilities[name] = None
        else:
            results_rows.append(
                {
                    "Model": name,
                    "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                    "Precision (Weighted)": round(
                        float(precision_score(y_test, y_pred, average="weighted", zero_division=0)), 4
                    ),
                    "Recall (Weighted)": round(
                        float(recall_score(y_test, y_pred, average="weighted", zero_division=0)), 4
                    ),
                    "F1-Score (Weighted)": round(
                        float(f1_score(y_test, y_pred, average="weighted", zero_division=0)), 4
                    ),
                    f"CV Accuracy ({cv_folds}-Fold)" if cv_folds >= 2 else "CV Accuracy": (
                        round(cv_mean, 4) if not np.isnan(cv_mean) else None
                    ),
                }
            )
            probabilities[name] = pipe.predict_proba(X_test) if hasattr(pipe, "predict_proba") else None

    results_df = (
        pd.DataFrame(results_rows)
        .sort_values(primary_metric, ascending=False)
        .reset_index(drop=True)
    )
    best_model_name = str(results_df.loc[0, "Model"])

    return {
        "results_df": results_df,
        "best_model_name": best_model_name,
        "primary_metric": primary_metric,
        "pipelines": pipelines,
        "predictions": predictions,
        "probabilities": probabilities,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": np.asarray(y_train),
        "y_test": np.asarray(y_test),
        "usable_features": usable_features,
        "dropped_features": dropped_features,
        "numeric_cols": numeric_cols,
        "categorical_cols": categorical_cols,
        "label_encoder": label_encoder,
        "class_names": class_names,
    }


# ---------------------------------------------------------------------------
# Main Application UI
# ---------------------------------------------------------------------------
def main() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <h1>🎓 Student Performance Prediction System</h1>
            <p>Topic No. 2 (Machine Learning) &bull; Exploratory Data Analysis, Multi-Model Benchmarking, Interactive &amp; Batch Prediction</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---- Sidebar: Data Source ----
    st.sidebar.header("⚙️ Configuration")
    source_options = [
        "Local Student.csv",
        "Upload Dataset (.csv / .xlsx / .json)",
        "Built-in Demo Dataset (1,000 Students)",
    ]
    data_source = st.sidebar.radio("Data Source", options=source_options, index=0)

    df: Optional[pd.DataFrame] = None
    source_label = ""
    load_error: Optional[str] = None

    if data_source == "Local Student.csv":
        df, load_error = load_local_student_csv()
        source_label = f"`{LOCAL_DATASET_PATH.name}` (Project Folder)"
    elif data_source == "Upload Dataset (.csv / .xlsx / .json)":
        uploaded = st.sidebar.file_uploader(
            "Upload your dataset", type=["csv", "xlsx", "xls", "json"]
        )
        if uploaded is not None:
            df, load_error = load_tabular_bytes(uploaded.getvalue(), uploaded.name)
            source_label = f"`{uploaded.name}` (Uploaded)"
        else:
            st.info("Upload a `.csv`, `.xlsx`, or `.json` Student Performance dataset in the sidebar to begin.")
            st.stop()
    else:
        df = generate_demo_dataset()
        source_label = "Built-in Synthetic Demo Dataset (1,000 rows)"
        st.sidebar.download_button(
            label="📥 Download Demo as Student.csv",
            data=df.to_csv(index=False).encode("utf-8"),
            file_name="Student.csv",
            mime="text/csv",
            help="Download this valid CSV if you want to save it as Student.csv in your project folder.",
        )

    if load_error:
        st.error(f"**Dataset Validation Failed — {source_label}**\n\n{load_error}")
        st.markdown("### How to fix this quickly")
        st.markdown(
            """
            1. **Switch to Demo Data:** Select **`Built-in Demo Dataset (1,000 Students)`** in the sidebar to explore and screenshot the working app right away (and optionally click **Download Demo as Student.csv**).
            2. **Use a Real Dataset:** Download a Student Performance CSV (e.g., Kaggle `StudentsPerformance.csv`, Kaggle `Student_Performance.csv`, or UCI `student-mat.csv`), save it as `Student.csv` in this folder, and click **Rerun**—or upload it directly via **`Upload Dataset`**.
            """
        )
        demo_preview = generate_demo_dataset()
        st.download_button(
            label="📥 Download Valid Sample Student.csv (1,000 rows)",
            data=demo_preview.to_csv(index=False).encode("utf-8"),
            file_name="Student.csv",
            mime="text/csv",
        )
        st.stop()

    assert df is not None

    # ---- Optional Average_Score helper for Kaggle StudentsPerformance.csv ----
    lower_cols = {c.lower(): c for c in df.columns}
    kaggle_score_keys = ("math score", "reading score", "writing score")
    derived_average_used = False
    if all(k in lower_cols for k in kaggle_score_keys) and "Average_Score" not in df.columns:
        use_avg = st.sidebar.checkbox(
            "Create `Average_Score` target from math/reading/writing",
            value=True,
            help="Combines math, reading, and writing scores into one target and excludes them from input features to avoid data leakage.",
        )
        if use_avg:
            df = df.copy()
            score_cols = [lower_cols[k] for k in kaggle_score_keys]
            df["Average_Score"] = np.round(df[score_cols].mean(axis=1), 2)
            derived_average_used = True

    # ---- Sidebar: Target, Task & Split ----
    default_target = "Average_Score" if derived_average_used else guess_target_column(df)
    target_idx = list(df.columns).index(default_target)
    target_col = st.sidebar.selectbox("Target Column (to predict)", options=df.columns.tolist(), index=target_idx)

    inferred_task = infer_task_type(df[target_col])
    if pd.api.types.is_numeric_dtype(df[target_col]) and df[target_col].dropna().nunique() >= 2:
        task_options = ["Regression", "Classification"]
        task_type = st.sidebar.selectbox(
            "ML Task Type",
            options=task_options,
            index=0 if inferred_task == "Regression" else 1,
        )
    else:
        task_type = "Classification"
        st.sidebar.caption("ML Task Type: **Classification** (categorical target)")

    # Exclude ID columns and leakage columns by default
    default_excluded = set(guess_id_columns(df, target_col))
    if derived_average_used and target_col == "Average_Score":
        default_excluded.update(lower_cols[k] for k in kaggle_score_keys)

    available_features = [c for c in df.columns if c != target_col]
    default_features = [c for c in available_features if c not in default_excluded]

    selected_features = st.sidebar.multiselect(
        "Input Features",
        options=available_features,
        default=default_features,
    )
    if not selected_features:
        st.warning("Please select at least one input feature in the sidebar.")
        st.stop()

    test_size = st.sidebar.slider("Test Split Size (%)", min_value=10, max_value=40, value=20, step=5) / 100.0
    random_state = int(st.sidebar.number_input("Random Seed", min_value=0, max_value=9999, value=42, step=1))

    pass_mark = 40.0
    scale_min, scale_max = 0.0, 100.0
    if task_type == "Regression":
        numeric_target = pd.to_numeric(df[target_col], errors="coerce")
        if numeric_target.dropna().empty:
            st.error(f"Target column `{target_col}` cannot be converted to numeric values for Regression.")
            st.stop()
        scale_min, scale_max, default_pass = detect_scale_defaults(numeric_target)
        if scale_max <= scale_min:
            scale_max = scale_min + 1.0
        default_pass = float(np.clip(default_pass, scale_min, scale_max))
        pass_mark = st.sidebar.slider(
            "Pass Threshold",
            min_value=float(scale_min),
            max_value=float(scale_max),
            value=float(default_pass),
            step=0.5 if scale_max <= 20 else 1.0,
        )

    st.sidebar.markdown("---")
    st.sidebar.caption(f"Connected source: {source_label}")
    if data_source == "Built-in Demo Dataset (1,000 Students)":
        st.info(
            "Running on the **built-in synthetic demo dataset** (1,000 students). "
            "Replace `Student.csv` with your real dataset (or upload it) for actual evaluation."
        )

    # ---- Train & Evaluate Models ----
    try:
        with st.spinner("Training and evaluating Machine Learning models..."):
            artifacts = train_and_evaluate(
                df=df,
                feature_cols=tuple(selected_features),
                target_col=target_col,
                task_type=task_type,
                test_size=test_size,
                random_state=random_state,
            )
    except Exception as exc:
        st.error(f"Model training failed: {exc}")
        st.stop()

    results_df: pd.DataFrame = artifacts["results_df"]
    best_model_name: str = artifacts["best_model_name"]
    primary_metric: str = artifacts["primary_metric"]
    pipelines: Dict[str, Pipeline] = artifacts["pipelines"]
    usable_features: List[str] = artifacts["usable_features"]
    numeric_cols: List[str] = artifacts["numeric_cols"]
    categorical_cols: List[str] = artifacts["categorical_cols"]
    class_names: Optional[List[str]] = artifacts["class_names"]

    if artifacts["dropped_features"]:
        st.caption(
            "Skipped empty/constant/datetime columns: "
            + ", ".join(f"`{c}`" for c in artifacts["dropped_features"])
        )

    # ---- Tabs ----
    tab_overview, tab_eda, tab_models, tab_predict, tab_batch = st.tabs(
        [
            "📋 Overview & Dataset",
            "📊 Exploratory Analysis",
            "🤖 Model Evaluation",
            "🎯 Predict Performance",
            "📂 Batch Prediction",
        ]
    )

    # =========================================================================
    # TAB 1: Overview & Dataset
    # =========================================================================
    with tab_overview:
        st.subheader("Dataset Summary")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Records", f"{len(df):,}")
        c2.metric("Input Features Used", f"{len(usable_features)}")
        c3.metric("Missing Cells", f"{int(df.isna().sum().sum()):,}")
        c4.metric("Duplicate Rows", f"{int(df.duplicated().sum()):,}")

        best_score = results_df.loc[0, primary_metric]
        st.success(
            f"**Best Model:** {best_model_name} &nbsp;|&nbsp; **Task:** {task_type} "
            f"&nbsp;|&nbsp; **Target:** `{target_col}` &nbsp;|&nbsp; **{primary_metric}:** `{best_score}`"
        )

        st.markdown("#### First 20 Rows")
        st.dataframe(df.head(20), use_container_width=True)

        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("#### Column Schema")
            schema_rows = [
                {
                    "Column": col,
                    "Data Type": str(df[col].dtype),
                    "Missing": int(df[col].isna().sum()),
                    "Unique Values": int(df[col].nunique(dropna=True)),
                    "Sample Value": str(df[col].dropna().iloc[0]) if df[col].dropna().shape[0] > 0 else "N/A",
                }
                for col in df.columns
            ]
            st.dataframe(pd.DataFrame(schema_rows), use_container_width=True, hide_index=True)

        with col_right:
            st.markdown("#### Statistical Summary (Numeric)")
            num_summary = df.select_dtypes(include=[np.number]).describe().T
            if not num_summary.empty:
                st.dataframe(num_summary.round(2), use_container_width=True)
            else:
                st.write("No numeric columns available.")

    # =========================================================================
    # TAB 2: Exploratory Data Analysis
    # =========================================================================
    with tab_eda:
        st.subheader("Exploratory Data Analysis")
        row1_l, row1_r = st.columns(2)

        with row1_l:
            st.markdown(f"#### Distribution of `{target_col}`")
            if task_type == "Regression":
                dist_df = pd.DataFrame({target_col: pd.to_numeric(df[target_col], errors="coerce")}).dropna()
                fig_dist = px.histogram(
                    dist_df,
                    x=target_col,
                    nbins=30,
                    marginal="box",
                    color_discrete_sequence=["#3b82f6"],
                )
                fig_dist.add_vline(
                    x=pass_mark,
                    line_dash="dash",
                    line_color="#ef4444",
                    annotation_text=f"Pass ({pass_mark:g})",
                )
                fig_dist.update_layout(height=380, margin=dict(l=20, r=20, t=30, b=20))
                st.plotly_chart(fig_dist, use_container_width=True)
            else:
                counts = df[target_col].astype(str).value_counts().reset_index()
                counts.columns = [target_col, "Count"]
                fig_dist = px.bar(
                    counts,
                    x=target_col,
                    y="Count",
                    color=target_col,
                    text="Count",
                )
                fig_dist.update_layout(height=380, showlegend=False, margin=dict(l=20, r=20, t=30, b=20))
                st.plotly_chart(fig_dist, use_container_width=True)

        with row1_r:
            st.markdown("#### Correlation Heatmap (Numeric Features)")
            corr_df = df.select_dtypes(include=[np.number])
            if corr_df.shape[1] >= 2:
                corr = corr_df.corr(numeric_only=True)
                fig_corr, ax_corr = plt.subplots(figsize=(7, 4.8))
                sns.heatmap(
                    corr,
                    annot=corr.shape[1] <= 12,
                    fmt=".2f",
                    cmap="coolwarm",
                    center=0,
                    square=False,
                    linewidths=0.4,
                    ax=ax_corr,
                )
                ax_corr.set_title("Feature Correlation Matrix", fontsize=11, pad=10)
                plt.tight_layout()
                st.pyplot(fig_corr)
                plt.close(fig_corr)
            else:
                st.info("Need at least 2 numeric columns to plot a correlation heatmap.")

        st.markdown("---")
        row2_l, row2_r = st.columns(2)

        with row2_l:
            st.markdown("#### Numeric Feature vs. Target")
            if numeric_cols:
                feat_x = st.selectbox("Select Numeric Feature", options=numeric_cols, key="eda_num")
                plot_df = df[[feat_x, target_col]].copy()
                if task_type == "Regression":
                    plot_df[target_col] = pd.to_numeric(plot_df[target_col], errors="coerce")
                    plot_df = plot_df.dropna()
                    fig_scat = px.scatter(
                        plot_df,
                        x=feat_x,
                        y=target_col,
                        opacity=0.6,
                        color_discrete_sequence=["#6366f1"],
                    )
                    if len(plot_df) >= 2 and plot_df[feat_x].nunique() >= 2:
                        slope, intercept = np.polyfit(
                            plot_df[feat_x].astype(float),
                            plot_df[target_col].astype(float),
                            1,
                        )
                        x_line = np.linspace(plot_df[feat_x].min(), plot_df[feat_x].max(), 100)
                        y_line = slope * x_line + intercept
                        fig_scat.add_trace(
                            go.Scatter(
                                x=x_line,
                                y=y_line,
                                mode="lines",
                                name="Trend Line",
                                line=dict(color="#ef4444", width=2),
                            )
                        )
                else:
                    fig_scat = px.box(
                        plot_df,
                        x=target_col,
                        y=feat_x,
                        color=target_col,
                    )
                fig_scat.update_layout(height=360, margin=dict(l=20, r=20, t=30, b=20))
                st.plotly_chart(fig_scat, use_container_width=True)
            else:
                st.info("No numeric input features selected.")

        with row2_r:
            st.markdown("#### Target by Categorical Feature")
            if categorical_cols:
                feat_c = st.selectbox("Select Categorical Feature", options=categorical_cols, key="eda_cat")
                plot_cdf = df[[feat_c, target_col]].dropna().copy()
                if task_type == "Regression":
                    fig_box = px.box(
                        plot_cdf,
                        x=feat_c,
                        y=target_col,
                        color=feat_c,
                    )
                else:
                    grouped = plot_cdf.groupby([feat_c, target_col]).size().reset_index(name="Count")
                    fig_box = px.bar(
                        grouped,
                        x=feat_c,
                        y="Count",
                        color=target_col,
                        barmode="group",
                    )
                fig_box.update_layout(height=360, showlegend=(task_type == "Classification"), margin=dict(l=20, r=20, t=30, b=20))
                st.plotly_chart(fig_box, use_container_width=True)
            else:
                st.info("No categorical input features selected.")

    # =========================================================================
    # TAB 3: Model Evaluation
    # =========================================================================
    with tab_models:
        st.subheader("Model Comparison")
        st.dataframe(results_df, use_container_width=True, hide_index=True)

        fig_cmp = px.bar(
            results_df.sort_values(primary_metric, ascending=True),
            x=primary_metric,
            y="Model",
            orientation="h",
            text=primary_metric,
            color=primary_metric,
            color_continuous_scale="Tealgrn",
        )
        fig_cmp.update_layout(height=340, coloraxis_showscale=False, margin=dict(l=20, r=20, t=20, b=20))
        st.plotly_chart(fig_cmp, use_container_width=True)

        st.markdown("---")
        eval_model_name = st.selectbox(
            "Inspect Model Diagnostics",
            options=results_df["Model"].tolist(),
            index=0,
        )
        y_test = artifacts["y_test"]
        y_pred = artifacts["predictions"][eval_model_name]
        selected_pipe = pipelines[eval_model_name]

        diag_l, diag_r = st.columns(2)
        if task_type == "Regression":
            with diag_l:
                st.markdown("#### Actual vs. Predicted")
                pred_df = pd.DataFrame({"Actual": y_test, "Predicted": y_pred})
                fig_avp = px.scatter(
                    pred_df,
                    x="Actual",
                    y="Predicted",
                    opacity=0.65,
                    color_discrete_sequence=["#3b82f6"],
                )
                lo = float(min(y_test.min(), y_pred.min()))
                hi = float(max(y_test.max(), y_pred.max()))
                fig_avp.add_trace(
                    go.Scatter(
                        x=[lo, hi],
                        y=[lo, hi],
                        mode="lines",
                        name="Ideal Fit",
                        line=dict(color="#ef4444", dash="dash"),
                    )
                )
                fig_avp.update_layout(height=380, margin=dict(l=20, r=20, t=30, b=20))
                st.plotly_chart(fig_avp, use_container_width=True)

            with diag_r:
                st.markdown("#### Residuals Distribution")
                residuals = y_test - y_pred
                fig_res, ax_res = plt.subplots(figsize=(6.5, 4.2))
                sns.histplot(residuals, kde=True, bins=25, color="#10b981", ax=ax_res)
                ax_res.axvline(0, color="#ef4444", linestyle="--", linewidth=1.5)
                ax_res.set_xlabel("Residual (Actual - Predicted)")
                ax_res.set_ylabel("Count")
                ax_res.set_title(f"Residuals — {eval_model_name}", fontsize=11)
                plt.tight_layout()
                st.pyplot(fig_res)
                plt.close(fig_res)
        else:
            with diag_l:
                st.markdown("#### Confusion Matrix")
                labels_idx = list(range(len(class_names or [])))
                cm = confusion_matrix(y_test, y_pred, labels=labels_idx)
                fig_cm, ax_cm = plt.subplots(figsize=(6, 4.2))
                sns.heatmap(
                    cm,
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    xticklabels=class_names,
                    yticklabels=class_names,
                    ax=ax_cm,
                )
                ax_cm.set_xlabel("Predicted Label")
                ax_cm.set_ylabel("Actual Label")
                ax_cm.set_title(f"Confusion Matrix — {eval_model_name}", fontsize=11)
                plt.tight_layout()
                st.pyplot(fig_cm)
                plt.close(fig_cm)

            with diag_r:
                st.markdown("#### Classification Report")
                report = classification_report(
                    y_test,
                    y_pred,
                    labels=list(range(len(class_names or []))),
                    target_names=class_names,
                    output_dict=True,
                    zero_division=0,
                )
                report_df = pd.DataFrame(report).T.round(3)
                st.dataframe(report_df, use_container_width=True)

        # Feature Importance
        imp_df = extract_feature_importance(selected_pipe)
        if imp_df is not None and not imp_df.empty:
            st.markdown(f"#### Top Feature Importances — {eval_model_name}")
            top_imp = imp_df.head(15).sort_values("Importance (%)", ascending=True)
            fig_imp = px.bar(
                top_imp,
                x="Importance (%)",
                y="Feature",
                orientation="h",
                text=top_imp["Importance (%)"].round(1).astype(str) + "%",
                color="Importance (%)",
                color_continuous_scale="Purples",
            )
            fig_imp.update_layout(height=380, coloraxis_showscale=False, margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(fig_imp, use_container_width=True)

        # Export Trained Model
        model_buffer = io.BytesIO()
        joblib.dump(
            {
                "pipeline": selected_pipe,
                "model_name": eval_model_name,
                "task_type": task_type,
                "target_col": target_col,
                "feature_cols": usable_features,
                "class_names": class_names,
            },
            model_buffer,
        )
        model_buffer.seek(0)
        st.download_button(
            label=f"💾 Download Trained Model ({eval_model_name}.joblib)",
            data=model_buffer.getvalue(),
            file_name=f"student_performance_{eval_model_name.lower().replace(' ', '_')}.joblib",
            mime="application/octet-stream",
        )

    # =========================================================================
    # TAB 4: Interactive Single-Student Prediction
    # =========================================================================
    with tab_predict:
        st.subheader("Predict Individual Student Performance")
        pred_model_name = st.selectbox(
            "Model to Use for Prediction",
            options=results_df["Model"].tolist(),
            index=0,
            key="single_pred_model",
        )
        active_pipe = pipelines[pred_model_name]

        with st.form("prediction_form"):
            st.markdown("Enter the student's details below:")
            form_cols = st.columns(3)
            user_inputs: Dict[str, Any] = {}

            for idx, col in enumerate(usable_features):
                with form_cols[idx % 3]:
                    series = df[col].dropna()
                    if col in numeric_cols:
                        col_min = float(series.min())
                        col_max = float(series.max())
                        col_med = float(series.median())
                        if col_min == col_max:
                            col_min -= 1.0
                            col_max += 1.0
                        if pd.api.types.is_integer_dtype(series):
                            pad = max(1, int(round((col_max - col_min) * 0.2)))
                            lo_i = int(round(col_min)) - (pad if col_min > 0 else 0)
                            if col_min >= 0:
                                lo_i = max(0, lo_i)
                            hi_i = int(round(col_max)) + pad
                            val_i = int(round(col_med))
                            user_inputs[col] = st.number_input(
                                col,
                                min_value=lo_i,
                                max_value=hi_i,
                                value=val_i,
                                step=1,
                            )
                        else:
                            pad = (col_max - col_min) * 0.15
                            lo_f = float(col_min - pad)
                            if col_min >= 0:
                                lo_f = max(0.0, lo_f)
                            hi_f = float(col_max + pad)
                            user_inputs[col] = st.number_input(
                                col,
                                min_value=round(lo_f, 2),
                                max_value=round(hi_f, 2),
                                value=round(col_med, 2),
                                step=0.5,
                            )
                    else:
                        options = sorted(series.astype(str).unique().tolist())
                        user_inputs[col] = st.selectbox(col, options=options)

            submitted = st.form_submit_button("🔮 Predict Performance", use_container_width=True)

        if submitted:
            input_df = pd.DataFrame([user_inputs])
            raw_pred = active_pipe.predict(input_df)[0]

            if task_type == "Regression":
                pred_val = float(np.clip(raw_pred, scale_min, scale_max))
                passed = pred_val >= pass_mark
                grade_band = get_grade_band(pred_val, pass_mark, scale_max)
                target_series = pd.to_numeric(df[target_col], errors="coerce").dropna()
                percentile = float((target_series <= pred_val).mean() * 100.0)

                res_l, res_r = st.columns([1.1, 1.2])
                with res_l:
                    status_cls = "status-pass" if passed else "status-fail"
                    status_txt = "PASS" if passed else "AT RISK / FAIL"
                    st.markdown(
                        f"""
                        <div class="result-card">
                            <div>Predicted <strong>{target_col}</strong> ({pred_model_name})</div>
                            <div class="result-value">{pred_val:.2f} / {scale_max:g}</div>
                            <div>Status: <span class="{status_cls}">{status_txt}</span> &nbsp;|&nbsp; Grade: <strong>{grade_band}</strong></div>
                            <div>Estimated Percentile: <strong>{percentile:.1f}th</strong> (among dataset students)</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # Compare numeric inputs against top-quartile performers
                    q75 = target_series.quantile(0.75)
                    top_students = df.loc[pd.to_numeric(df[target_col], errors="coerce") >= q75]
                    if not top_students.empty and numeric_cols:
                        tips: List[str] = []
                        for col in numeric_cols:
                            col_series = pd.to_numeric(df[col], errors="coerce")
                            top_col = pd.to_numeric(top_students[col], errors="coerce").dropna()
                            if top_col.empty or col_series.dropna().std() == 0:
                                continue
                            val = float(user_inputs[col])
                            top_med = float(top_col.median())
                            corr_val = col_series.corr(pd.to_numeric(df[target_col], errors="coerce"))
                            if pd.notna(corr_val) and corr_val > 0.15 and val < top_med:
                                tips.append(
                                    f"Increase **`{col}`** (current: `{val:g}`, top-25% median: `{top_med:.1f}`)"
                                )
                            elif pd.notna(corr_val) and corr_val < -0.15 and val > top_med:
                                tips.append(
                                    f"Reduce **`{col}`** (current: `{val:g}`, top-25% median: `{top_med:.1f}`)"
                                )
                        if tips:
                            st.markdown("#### Personalized Improvement Suggestions")
                            for tip in tips[:5]:
                                st.markdown(f"- {tip}")
                        else:
                            st.success("All key numeric habits match or exceed the top-25% student cohort!")

                with res_r:
                    fig_gauge = go.Figure(
                        go.Indicator(
                            mode="gauge+number",
                            value=pred_val,
                            title={"text": f"Predicted {target_col}"},
                            gauge={
                                "axis": {"range": [scale_min, scale_max]},
                                "bar": {"color": "#10b981" if passed else "#ef4444"},
                                "steps": [
                                    {"range": [scale_min, pass_mark], "color": "rgba(239, 68, 68, 0.2)"},
                                    {"range": [pass_mark, scale_min + 0.75 * (scale_max - scale_min)], "color": "rgba(245, 158, 11, 0.2)"},
                                    {"range": [scale_min + 0.75 * (scale_max - scale_min), scale_max], "color": "rgba(16, 185, 129, 0.22)"},
                                ],
                                "threshold": {
                                    "line": {"color": "#ef4444", "width": 3},
                                    "thickness": 0.75,
                                    "value": pass_mark,
                                },
                            },
                        )
                    )
                    fig_gauge.update_layout(height=320, margin=dict(l=20, r=20, t=50, b=20))
                    st.plotly_chart(fig_gauge, use_container_width=True)
            else:
                pred_label = class_names[int(raw_pred)] if class_names else str(raw_pred)
                st.markdown(
                    f"""
                    <div class="result-card">
                        <div>Predicted <strong>{target_col}</strong> ({pred_model_name})</div>
                        <div class="result-value">{pred_label}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if hasattr(active_pipe, "predict_proba") and class_names:
                    probs = active_pipe.predict_proba(input_df)[0]
                    model_classes = active_pipe.named_steps["model"].classes_
                    prob_labels = [
                        class_names[int(c)] if int(c) < len(class_names) else str(c)
                        for c in model_classes
                    ]
                    prob_df = pd.DataFrame({"Class": prob_labels, "Probability (%)": np.round(probs * 100.0, 2)})
                    fig_prob = px.bar(
                        prob_df,
                        x="Class",
                        y="Probability (%)",
                        text="Probability (%)",
                        color="Class",
                    )
                    fig_prob.update_layout(height=320, showlegend=False, yaxis_range=[0, 100])
                    st.plotly_chart(fig_prob, use_container_width=True)

    # =========================================================================
    # TAB 5: Batch Prediction
    # =========================================================================
    with tab_batch:
        st.subheader("Batch Prediction for Multiple Students")
        st.markdown("Upload a CSV or Excel file containing the required input feature columns to generate predictions in bulk.")

        template_csv = df[usable_features].head(5).to_csv(index=False).encode("utf-8")
        st.download_button(
            label="📥 Download Sample Input Template (.csv)",
            data=template_csv,
            file_name="student_batch_template.csv",
            mime="text/csv",
        )

        batch_file = st.file_uploader("Upload batch file", type=["csv", "xlsx", "xls"], key="batch_uploader")
        if batch_file is not None:
            batch_df, batch_err = load_tabular_bytes(
                batch_file.getvalue(), batch_file.name, min_rows=1, min_cols=1
            )
            if batch_err or batch_df is None:
                st.error(f"Could not read batch file: {batch_err}")
            else:
                missing_cols = [c for c in usable_features if c not in batch_df.columns]
                if missing_cols:
                    st.error(f"Missing required feature columns: {', '.join(f'`{c}`' for c in missing_cols)}")
                else:
                    best_pipe = pipelines[best_model_name]
                    X_batch = batch_df[usable_features].copy()
                    for col in numeric_cols:
                        X_batch[col] = pd.to_numeric(X_batch[col], errors="coerce")
                    preds = best_pipe.predict(X_batch)
                    out_df = batch_df.copy()
                    if task_type == "Regression":
                        clipped = np.round(np.clip(preds, scale_min, scale_max), 2)
                        out_df[f"Predicted_{target_col}"] = clipped
                        out_df["Status"] = np.where(clipped >= pass_mark, "PASS", "AT RISK")
                        out_df["Grade_Band"] = [get_grade_band(float(v), pass_mark, scale_max) for v in clipped]
                    else:
                        out_df[f"Predicted_{target_col}"] = [
                            class_names[int(p)] if class_names else str(p) for p in preds
                        ]

                    st.success(f"Generated predictions for **{len(out_df):,}** students using **{best_model_name}**.")
                    st.dataframe(out_df.head(50), use_container_width=True)
                    st.download_button(
                        label="📥 Download Predictions (.csv)",
                        data=out_df.to_csv(index=False).encode("utf-8"),
                        file_name="student_predictions.csv",
                        mime="text/csv",
                    )


if __name__ == "__main__":
    main()
