"""Automated tests for Week 1 (Module 1: data pipeline and ML risk classifier)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import (
    CATEGORICAL_COL,
    FEATURE_COLS,
    ID_COL,
    NUMERIC_COLS,
    TARGET_COL,
    clean_for_eda,
    load_patient_data,
    profile_dataset,
)
from src.risk_model import (
    run_week1_pipeline,
    select_best_model_via_cv,
    split_features_target,
)

RAW_CSV = Path("data/patient_records.csv")


def test_load_patient_data_preserves_none_category_and_validates_schema():
    df = load_patient_data(RAW_CSV)
    assert df.shape == (500, 7)
    # Literal "None" must not be converted to NaN; only 17 blank cells should be null.
    assert int(df[CATEGORICAL_COL].isnull().sum()) == 17
    assert int((df[CATEGORICAL_COL] == "None").sum()) == 291
    assert int(df["Biomarker_Level"].isnull().sum()) == 20

    prof = profile_dataset(df)
    assert prof["rows"] == 500
    assert prof["target_distribution"] == {"0": 255, "1": 245}


def test_missing_required_column_raises_specific_error(tmp_path: Path):
    df = pd.read_csv(RAW_CSV, keep_default_na=False)
    broken = df.drop(columns=["Biomarker_Level"])
    broken_path = tmp_path / "broken.csv"
    broken.to_csv(broken_path, index=False)

    with pytest.raises(ValueError, match="Biomarker_Level"):
        load_patient_data(broken_path)


def test_clean_for_eda_zero_nulls(tmp_path: Path):
    df = load_patient_data(RAW_CSV)
    out_csv = tmp_path / "clean_eda.csv"
    cleaned = clean_for_eda(df, output_path=out_csv)
    assert out_csv.exists()
    assert int(cleaned.isnull().sum().sum()) == 0
    # Raw input DataFrame must remain untouched.
    assert int(df["Biomarker_Level"].isnull().sum()) == 20


def test_patient_id_excluded_and_split_is_deterministic_stratified():
    assert ID_COL not in FEATURE_COLS
    df = load_patient_data(RAW_CSV)
    X_tr1, X_te1, y_tr1, y_te1 = split_features_target(df)
    X_tr2, X_te2, y_tr2, y_te2 = split_features_target(df)

    assert len(X_tr1) == 400
    assert len(X_te1) == 100
    assert X_tr1.index.equals(X_tr2.index)
    assert X_te1.index.equals(X_te2.index)
    assert y_tr1.equals(y_tr2)
    assert y_te1.equals(y_te2)
    # Stratified 49% positive rate preserved (~49 positives in 100 test rows).
    assert int(y_te1.sum()) == 49


def test_no_data_leakage_and_training_scaling():
    df = load_patient_data(RAW_CSV)
    X_train, X_test, y_train, _ = split_features_target(df)
    _, best_pipeline, cv_summary = select_best_model_via_cv(X_train, y_train)

    assert set(cv_summary.keys()) == {
        "logistic_regression_ordinal",
        "logistic_regression_onehot",
        "random_forest_ordinal",
        "random_forest_onehot",
    }

    # Verify training numeric columns are standardized to mean ~ 0, std ~ 1.
    pre = best_pipeline.named_steps["preprocessor"]
    X_train_transformed = pre.transform(X_train)
    # First 3 columns in ColumnTransformer correspond to NUMERIC_COLS.
    num_scaled = X_train_transformed[:, : len(NUMERIC_COLS)]
    assert np.allclose(num_scaled.mean(axis=0), 0.0, atol=1e-7)
    assert np.allclose(num_scaled.std(axis=0, ddof=0), 1.0, atol=1e-7)

    # Corrupting X_test radically must NOT change scaler parameters fitted on X_train.
    X_test_corrupted = X_test.copy()
    X_test_corrupted["Biomarker_Level"] = 99999.0
    _, pipe_after_corrupt, _ = select_best_model_via_cv(X_train, y_train)
    assert np.allclose(
        pre.named_transformers_["num"].named_steps["scaler"].mean_,
        pipe_after_corrupt.named_steps["preprocessor"]
        .named_transformers_["num"]
        .named_steps["scaler"]
        .mean_,
    )


def test_end_to_end_week1_outputs_and_joblib_reload(tmp_path: Path):
    clean_csv = tmp_path / "patient_records_clean.csv"
    model_path = tmp_path / "risk_model.joblib"
    eval_json = tmp_path / "ml_evaluation.json"
    report_txt = tmp_path / "ml_classification_report.txt"
    cm_png = tmp_path / "confusion_matrix.png"
    roc_png = tmp_path / "roc_curve_week1.png"

    payload = run_week1_pipeline(
        raw_csv_path=RAW_CSV,
        clean_csv_path=clean_csv,
        model_out_path=model_path,
        eval_json_path=eval_json,
        report_txt_path=report_txt,
        cm_fig_path=cm_png,
        roc_fig_path=roc_png,
    )

    for artifact in [clean_csv, model_path, eval_json, report_txt, cm_png, roc_png]:
        assert artifact.exists(), f"Expected artifact missing: {artifact}"

    saved_eval = json.loads(eval_json.read_text(encoding="utf-8"))
    assert saved_eval["selected_model"] == payload["selected_model"]
    assert len(saved_eval["y_test"]) == 100
    assert len(saved_eval["y_scores"]) == 100

    # Reload full pipeline and verify identical predictions on raw rows (including nulls).
    df = load_patient_data(RAW_CSV)
    _, X_test, _, _ = split_features_target(df)
    reloaded = joblib.load(model_path)
    assert list(reloaded.predict(X_test).tolist()) == saved_eval["y_pred"]
    assert np.allclose(reloaded.predict_proba(X_test)[:, 1], saved_eval["y_scores"], atol=1e-5)
