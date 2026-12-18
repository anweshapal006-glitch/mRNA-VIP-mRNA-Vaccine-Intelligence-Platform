"""Data loading, schema validation, profiling, and EDA cleaning for Module 1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

ID_COL = "Patient_ID"
NUMERIC_COLS = ["Age", "Biomarker_Level", "Vaccine_Dose_mcg"]
COUNT_COLS = ["Pre_Existing_Conditions"]
CATEGORICAL_COL = "Prior_Reaction_History"
PRIOR_REACTION_CATEGORIES = ["None", "Mild", "Moderate"]
TARGET_COL = "Reaction_Score"

FEATURE_COLS = NUMERIC_COLS + COUNT_COLS + [CATEGORICAL_COL]
REQUIRED_COLUMNS = [ID_COL] + FEATURE_COLS + [TARGET_COL]

# Preserve literal "None" in Prior_Reaction_History while still treating blanks as missing.
CSV_NA_VALUES = ["", "NA", "N/A", "na", "n/a", "NaN", "nan", "NULL", "null"]


def load_patient_data(csv_path: str | Path) -> pd.DataFrame:
    """Load patient CSV, preserve literal 'None' categories, and validate schema."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Patient dataset not found: {path}")

    df = pd.read_csv(path, keep_default_na=False, na_values=CSV_NA_VALUES)

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing required column(s) in {path.name}: {', '.join(missing_cols)}"
        )

    if df.empty:
        raise ValueError(f"Dataset {path.name} contains no rows.")

    for col in NUMERIC_COLS + COUNT_COLS + [TARGET_COL]:
        df[col] = pd.to_numeric(df[col], errors="raise")

    invalid_targets = set(df[TARGET_COL].dropna().unique()) - {0, 1}
    if invalid_targets:
        raise ValueError(
            f"Unexpected values in {TARGET_COL}: {sorted(invalid_targets)}. Expected {{0, 1}}."
        )

    observed_cats = set(df[CATEGORICAL_COL].dropna().unique())
    invalid_cats = observed_cats - set(PRIOR_REACTION_CATEGORIES)
    if invalid_cats:
        raise ValueError(
            f"Unexpected values in {CATEGORICAL_COL}: {sorted(invalid_cats)}. "
            f"Expected subset of {PRIOR_REACTION_CATEGORIES}."
        )

    return df


def profile_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Return structured profiling statistics for the raw patient dataset."""
    missing_counts = df.isnull().sum().to_dict()
    missing_pct = {
        col: round((cnt / len(df)) * 100.0, 2) for col, cnt in missing_counts.items()
    }
    class_counts = {
        str(int(k)): int(v) for k, v in df[TARGET_COL].value_counts().sort_index().items()
    }
    prior_counts = {
        str(k): int(v)
        for k, v in df[CATEGORICAL_COL].value_counts(dropna=False).items()
    }
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_counts": {k: int(v) for k, v in missing_counts.items()},
        "missing_pct": missing_pct,
        "target_distribution": class_counts,
        "prior_reaction_distribution": prior_counts,
        "numeric_summary": df[NUMERIC_COLS + COUNT_COLS].describe().round(4).to_dict(),
    }


def clean_for_eda(
    df: pd.DataFrame, output_path: str | Path | None = None
) -> pd.DataFrame:
    """Impute missing values on a copy strictly for EDA export (NOT for ML fitting).

    Note: Model training in src/risk_model.py fits imputers inside a Scikit-learn
    Pipeline on X_train only to prevent test-set data leakage.
    """
    cleaned = df.copy()
    for col in NUMERIC_COLS + COUNT_COLS:
        if cleaned[col].isnull().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    if cleaned[CATEGORICAL_COL].isnull().any():
        mode_series = cleaned[CATEGORICAL_COL].mode(dropna=True)
        if mode_series.empty:
            raise ValueError(f"Cannot compute mode for empty column {CATEGORICAL_COL}.")
        cleaned[CATEGORICAL_COL] = cleaned[CATEGORICAL_COL].fillna(mode_series.iloc[0])

    remaining_nulls = int(cleaned.isnull().sum().sum())
    if remaining_nulls != 0:
        raise RuntimeError(f"EDA cleaning left {remaining_nulls} null values.")

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        cleaned.to_csv(out, index=False)

    return cleaned
