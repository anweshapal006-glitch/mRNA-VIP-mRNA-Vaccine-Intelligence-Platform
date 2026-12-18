"""Leakage-free ML risk classifier training, 5-fold CV selection, and evaluation.

Note: This module trains on 500 synthetic patient records for educational
demonstration only. Reported metrics reflect synthetic-data patterns and do not
represent real-world clinical predictive validity.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import seaborn as sns  # noqa: E402

# Support running both as `python -m src.risk_model` and `python src/risk_model.py`.
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_pipeline import (  # noqa: E402
    CATEGORICAL_COL,
    COUNT_COLS,
    FEATURE_COLS,
    NUMERIC_COLS,
    PRIOR_REACTION_CATEGORIES,
    TARGET_COL,
    clean_for_eda,
    load_patient_data,
)

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5

SYNTHETIC_SCOPE_NOTE = (
    "Synthetic-data educational benchmark only (500 synthetic records). "
    "Metrics do not represent real-world clinical performance or medical validity."
)


def build_preprocessor(encoding: str) -> ColumnTransformer:
    """Build a leakage-free ColumnTransformer for numeric, count, and categorical features."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    count_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    if encoding == "ordinal":
        cat_encoder = OrdinalEncoder(categories=[PRIOR_REACTION_CATEGORIES])
    elif encoding == "onehot":
        cat_encoder = OneHotEncoder(
            categories=[PRIOR_REACTION_CATEGORIES],
            handle_unknown="ignore",
            sparse_output=False,
        )
    else:
        raise ValueError(f"Unsupported encoding '{encoding}'. Choose 'ordinal' or 'onehot'.")

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", cat_encoder),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_COLS),
            ("cnt", count_transformer, COUNT_COLS),
            ("cat", categorical_transformer, [CATEGORICAL_COL]),
        ],
        remainder="drop",
    )


def build_candidate_pipelines(random_state: int = RANDOM_STATE) -> dict[str, Pipeline]:
    """Create the four candidate (classifier x categorical encoding) pipelines."""
    specs = [
        (
            "logistic_regression_ordinal",
            "ordinal",
            LogisticRegression(max_iter=1000, random_state=random_state),
        ),
        (
            "logistic_regression_onehot",
            "onehot",
            LogisticRegression(max_iter=1000, random_state=random_state),
        ),
        (
            "random_forest_ordinal",
            "ordinal",
            RandomForestClassifier(n_estimators=200, random_state=random_state),
        ),
        (
            "random_forest_onehot",
            "onehot",
            RandomForestClassifier(n_estimators=200, random_state=random_state),
        ),
    ]
    return {
        name: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(encoding)),
                ("classifier", estimator),
            ]
        )
        for name, encoding, estimator in specs
    }


def split_features_target(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Drop Patient_ID and perform a stratified train/test split on raw data."""
    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].astype(int).copy()
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def select_best_model_via_cv(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    cv_folds: int = CV_FOLDS,
    random_state: int = RANDOM_STATE,
) -> tuple[str, Pipeline, dict[str, dict[str, float]]]:
    """Evaluate all candidate pipelines via stratified CV on X_train and select by mean F1."""
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {
        "f1": "f1",
        "roc_auc": "roc_auc",
        "precision": "precision",
        "recall": "recall",
        "accuracy": "accuracy",
    }

    candidates = build_candidate_pipelines(random_state=random_state)
    cv_summary: dict[str, dict[str, float]] = {}

    for name, pipeline in candidates.items():
        scores = cross_validate(pipeline, X_train, y_train, cv=cv, scoring=scoring)
        cv_summary[name] = {
            "f1_mean": round(float(np.mean(scores["test_f1"])), 4),
            "f1_std": round(float(np.std(scores["test_f1"])), 4),
            "roc_auc_mean": round(float(np.mean(scores["test_roc_auc"])), 4),
            "roc_auc_std": round(float(np.std(scores["test_roc_auc"])), 4),
            "precision_mean": round(float(np.mean(scores["test_precision"])), 4),
            "recall_mean": round(float(np.mean(scores["test_recall"])), 4),
            "accuracy_mean": round(float(np.mean(scores["test_accuracy"])), 4),
        }

    # Select solely using training CV F1-score (ROC-AUC breaks exact ties).
    best_name = max(
        cv_summary.keys(),
        key=lambda k: (cv_summary[k]["f1_mean"], cv_summary[k]["roc_auc_mean"]),
    )
    best_pipeline = candidates[best_name]
    best_pipeline.fit(X_train, y_train)
    return best_name, best_pipeline, cv_summary


def evaluate_once_on_test(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Run single-pass evaluation on the held-out test set."""
    y_pred = pipeline.predict(X_test)
    y_scores = pipeline.predict_proba(X_test)[:, 1]

    fpr, tpr, thresholds = roc_curve(y_test, y_scores)
    roc_auc_val = auc(fpr, tpr)
    cm = confusion_matrix(y_test, y_pred)
    report_str = classification_report(y_test, y_pred, digits=4)
    report_dict = classification_report(y_test, y_pred, output_dict=True)

    return {
        "test_metrics": {
            "f1": round(float(f1_score(y_test, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_scores)), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall": round(float(recall_score(y_test, y_pred)), 4),
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        },
        "confusion_matrix": cm.tolist(),
        "classification_report_text": report_str,
        "classification_report_dict": report_dict,
        "roc_curve": {
            "fpr": [round(float(v), 6) for v in fpr],
            "tpr": [round(float(v), 6) for v in tpr],
            "thresholds": [
                None if np.isinf(v) else round(float(v), 6) for v in thresholds
            ],
            "auc": round(float(roc_auc_val), 4),
        },
        "y_test": [int(v) for v in y_test.tolist()],
        "y_pred": [int(v) for v in y_pred.tolist()],
        "y_scores": [round(float(v), 6) for v in y_scores.tolist()],
    }


def save_confusion_matrix_figure(
    cm: list[list[int]],
    model_name: str,
    save_path: str | Path,
) -> None:
    """Save a labeled confusion matrix heatmap for the selected model."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        np.array(cm),
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Low Risk (0)", "High Risk (1)"],
        yticklabels=["Low Risk (0)", "High Risk (1)"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Held-Out Test Confusion Matrix\n({model_name}, Synthetic Data)")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def save_roc_curve_figure(
    fpr: list[float],
    tpr: list[float],
    roc_auc_val: float,
    model_name: str,
    save_path: str | Path,
) -> None:
    """Save the held-out test ROC curve figure for Week 1 verification."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"{model_name} (AUC = {roc_auc_val:.3f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Baseline")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("Held-Out Test ROC Curve (Synthetic Data)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def run_week1_pipeline(
    raw_csv_path: str | Path = "data/patient_records.csv",
    clean_csv_path: str | Path = "data/patient_records_clean.csv",
    model_out_path: str | Path = "outputs/risk_model.joblib",
    eval_json_path: str | Path = "outputs/reports/ml_evaluation.json",
    report_txt_path: str | Path = "outputs/reports/ml_classification_report.txt",
    cm_fig_path: str | Path = "outputs/figures/confusion_matrix.png",
    roc_fig_path: str | Path = "outputs/figures/roc_curve_week1.png",
) -> dict[str, Any]:
    """Execute the complete leakage-free Week 1 data cleaning, CV selection, and evaluation."""
    raw_df = load_patient_data(raw_csv_path)
    clean_for_eda(raw_df, output_path=clean_csv_path)

    X_train, X_test, y_train, y_test = split_features_target(raw_df)
    best_name, best_pipeline, cv_summary = select_best_model_via_cv(X_train, y_train)
    test_eval = evaluate_once_on_test(best_pipeline, X_test, y_test)

    model_path = Path(model_out_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, model_path)

    payload: dict[str, Any] = {
        "scope_note": SYNTHETIC_SCOPE_NOTE,
        "split_config": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "features_used": FEATURE_COLS,
            "excluded_columns": ["Patient_ID"],
        },
        "cv_config": {
            "folds": CV_FOLDS,
            "selection_metric": "f1",
            "secondary_metrics": ["roc_auc", "precision", "recall", "accuracy"],
        },
        "cv_results": cv_summary,
        "selected_model": best_name,
        "test_metrics": test_eval["test_metrics"],
        "confusion_matrix": test_eval["confusion_matrix"],
        "classification_report": test_eval["classification_report_dict"],
        "roc_curve": test_eval["roc_curve"],
        "y_test": test_eval["y_test"],
        "y_pred": test_eval["y_pred"],
        "y_scores": test_eval["y_scores"],
    }

    eval_path = Path(eval_json_path)
    eval_path.parent.mkdir(parents=True, exist_ok=True)
    with open(eval_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    txt_lines = [
        "mRNA-VIP Module 1 — Synthetic ML Risk Classifier Evaluation",
        f"Scope: {SYNTHETIC_SCOPE_NOTE}",
        "",
        "5-Fold Stratified Cross-Validation Results (Training Set Only, n=400):",
    ]
    for cand, metrics in cv_summary.items():
        marker = " [SELECTED]" if cand == best_name else ""
        txt_lines.append(
            f"  - {cand}{marker}: "
            f"F1={metrics['f1_mean']:.4f} (+/- {metrics['f1_std']:.4f}), "
            f"ROC-AUC={metrics['roc_auc_mean']:.4f}, "
            f"Prec={metrics['precision_mean']:.4f}, "
            f"Rec={metrics['recall_mean']:.4f}, "
            f"Acc={metrics['accuracy_mean']:.4f}"
        )
    txt_lines.extend(
        [
            "",
            f"Single-Pass Held-Out Test Evaluation (n=100) — Selected: {best_name}",
            test_eval["classification_report_text"],
            f"Test ROC-AUC: {test_eval['test_metrics']['roc_auc']:.4f}",
            f"Confusion Matrix:\n{np.array(test_eval['confusion_matrix'])}",
        ]
    )
    txt_path = Path(report_txt_path)
    txt_path.parent.mkdir(parents=True, exist_ok=True)
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(txt_lines) + "\n")

    save_confusion_matrix_figure(test_eval["confusion_matrix"], best_name, cm_fig_path)
    save_roc_curve_figure(
        test_eval["roc_curve"]["fpr"],
        test_eval["roc_curve"]["tpr"],
        test_eval["roc_curve"]["auc"],
        best_name,
        roc_fig_path,
    )

    return payload


if __name__ == "__main__":
    results = run_week1_pipeline()
    print(f"Selected model (5-fold CV F1): {results['selected_model']}")
    print("CV results:", json.dumps(results["cv_results"], indent=2))
    print("Held-out test metrics:", json.dumps(results["test_metrics"], indent=2))
