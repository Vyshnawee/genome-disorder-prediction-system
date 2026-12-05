"""Data validation and exploratory summary module for AGDPM."""

from typing import Any, Dict
import pandas as pd

from .data_ingestion import FEATURE_COLUMNS, LEAKAGE_COLUMNS, TARGET_COLUMN


EXPECTED_CLASSES = {
    "Single gene inherited disease",
    "Multifactorial genetic disorder",
}


def validate_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """Validate dataset integrity, schema, target labels, and leakage exclusion."""
    missing_features = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing_features:
        raise ValueError(f"Missing required input feature columns: {missing_features}")

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column: {TARGET_COLUMN}")

    # Verify all 12 features can be parsed as numeric values
    X = df[FEATURE_COLUMNS].apply(pd.to_numeric, errors="coerce")
    non_numeric_nulls = {
        col: int(X[col].isna().sum() - df[col].isna().sum())
        for col in FEATURE_COLUMNS
        if (X[col].isna().sum() - df[col].isna().sum()) > 0
    }
    if non_numeric_nulls:
        raise ValueError(f"Non-numeric values found in numeric columns: {non_numeric_nulls}")

    y_clean = df[TARGET_COLUMN].astype(str).str.strip()
    observed_classes = set(y_clean.unique())
    unexpected = observed_classes - EXPECTED_CLASSES
    if unexpected:
        raise ValueError(f"Unexpected target classes found: {unexpected}")
    if observed_classes != EXPECTED_CLASSES:
        raise ValueError(f"Dataset does not contain both expected classes. Found: {observed_classes}")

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
