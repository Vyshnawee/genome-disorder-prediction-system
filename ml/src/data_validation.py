"""Data validation and exploratory summary module for AGDPM."""

from typing import Any, Dict, Set
import pandas as pd

from .config import (
    DISEASE_TARGET_COLUMN,
    EXPECTED_CLASSES,
    EXPECTED_SINGLE_GENE_DISEASES,
    LEAKAGE_COLUMNS,
    SINGLE_GENE_CLASS,
    TARGET_COLUMN,
)
from .data_ingestion import FEATURE_COLUMNS
from .preprocessing import BINARY_FEATURES, CONTINUOUS_FEATURES


def _validate_feature_dataframe(df: pd.DataFrame, stage_label: str) -> pd.DataFrame:
    """Validate required features, numeric coercion, finite continuous values, and binary encodings."""
    missing_features = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_features:
        raise ValueError(f"Missing required input feature columns ({stage_label}): {missing_features}")

    X = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    non_numeric_nulls = {
        col: int(X[col].isna().sum() - df[col].isna().sum())
        for col in FEATURE_COLUMNS
        if (X[col].isna().sum() - df[col].isna().sum()) > 0
    }
    if non_numeric_nulls:
        raise ValueError(f"Non-numeric values found in {stage_label} numeric columns: {non_numeric_nulls}")

    for col in BINARY_FEATURES:
        non_null = X[col].dropna()
        invalid_vals = set(non_null.unique().tolist()) - {0, 1, 0.0, 1.0}
        if invalid_vals:
            raise ValueError(
                f"Invalid categorical encoding in {stage_label} binary feature '{col}': {sorted(invalid_vals)}"
            )

    for col in CONTINUOUS_FEATURES:
        if X[col].dropna().isin([float("inf"), float("-inf")]).any():
            raise ValueError(f"Non-finite values found in {stage_label} continuous feature '{col}'.")

    return X


def _validate_target_labels(
    df: pd.DataFrame,
    target_column: str,
    expected_labels: Set[str],
    context_label: str,
) -> pd.Series:
    """Validate that a target column exists and contains exactly the expected labels."""
    if target_column not in df.columns:
        raise ValueError(f"Missing target column: {target_column}")

    y_clean = df[target_column].astype(str).str.strip()
    observed = set(y_clean.unique())
    unexpected = observed - expected_labels
    if unexpected:
        raise ValueError(f"Unexpected {context_label} labels found: {unexpected}")
    if observed != expected_labels:
        raise ValueError(
            f"{context_label} subset missing expected labels. Expected: {expected_labels}, Found: {observed}"
        )
    return y_clean


def validate_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate Stage 1 dataset integrity, schema, target labels, and leakage exclusion."""
    X = _validate_feature_dataframe(df, "Stage 1")
    y_clean = _validate_target_labels(df, TARGET_COLUMN, EXPECTED_CLASSES, "Stage 1 target")
    present_leakage_cols = [c for c in LEAKAGE_COLUMNS if c in df.columns]

    feature_stats: Dict[str, Dict[str, Any]] = {}
    for col in FEATURE_COLUMNS:
        series = X[col]
        feature_stats[col] = {
            "dtype": str(df[col].dtype),
            "null_count": int(series.isna().sum()),
            "min": round(float(series.min()), 4),
            "max": round(float(series.max()), 4),
            "mean": round(float(series.mean()), 4),
            "median": round(float(series.median()), 4),
            "std": round(float(series.std()), 4),
            "unique_count": int(series.nunique()),
        }

    class_counts = {str(k): int(v) for k, v in y_clean.value_counts().items()}

    return {
        "total_records": int(len(df)),
        "duplicate_rows": int(df.duplicated().sum()),
        "feature_count": len(FEATURE_COLUMNS),
        "features": FEATURE_COLUMNS,
        "excluded_leakage_columns": present_leakage_cols,
        "target_column": TARGET_COLUMN,
        "class_distribution": class_counts,
        "feature_statistics": feature_stats,
    }


def validate_disease_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate Stage 2 single-gene subset schema, 4 disease subclass labels, and class balance."""
    for col in (TARGET_COLUMN, DISEASE_TARGET_COLUMN):
        if col not in df.columns:
            raise ValueError(f"Missing required column: {col}")

    sg_df = df[df[TARGET_COLUMN].astype(str).str.strip() == SINGLE_GENE_CLASS].copy()
    if sg_df.empty:
        raise ValueError("No single-gene records found for Stage 2 disease validation.")

    _validate_feature_dataframe(sg_df, "Stage 2")
    y_clean = _validate_target_labels(
        sg_df, DISEASE_TARGET_COLUMN, EXPECTED_SINGLE_GENE_DISEASES, "Single-gene disease"
    )

    counts = {str(k): int(v) for k, v in y_clean.value_counts().items()}
    min_c, max_c = min(counts.values()), max(counts.values())
    imbalance_ratio = round(max_c / max(min_c, 1), 4)

    return {
        "total_single_gene_records": int(len(sg_df)),
        "duplicate_rows": int(sg_df.duplicated().sum()),
        "feature_count": len(FEATURE_COLUMNS),
        "features": FEATURE_COLUMNS,
        "excluded_leakage_columns": [c for c in LEAKAGE_COLUMNS if c in sg_df.columns],
        "target_column": DISEASE_TARGET_COLUMN,
        "class_distribution": counts,
        "imbalance_ratio": imbalance_ratio,
        "is_balanced": imbalance_ratio <= 1.5,
    }
