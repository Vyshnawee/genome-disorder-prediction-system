"""Data ingestion module for the AGDPM ML pipeline."""

from pathlib import Path
from typing import Tuple
import pandas as pd

from .config import (
    DISEASE_CODE_COLUMN,
    DISEASE_CODE_TO_LABEL,
    DISEASE_TARGET_COLUMN,
    LEAKAGE_COLUMNS,
    MULTIFACTORIAL_CLASS,
    MULTIFACTORIAL_DISEASE_LABEL,
    SINGLE_GENE_CLASS,
    TARGET_COLUMN,
)

FEATURE_COLUMNS = [
    "Age",
    "Gender",
    "Family_History",
    "Hemoglobin",
    "Fetal_Hemoglobin",
    "RDW_CV",
    "Serum_Ferritin",
    "BRCA1_Expression",
    "p53_Mutation",
    "Sweat_Chloride",
    "Sickled_RBC_Percent",
    "IL6_Level",
]


def load_raw_dataset(data_path: Path | str) -> pd.DataFrame:
    """Load the raw CSV dataset from disk."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path}")
    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Dataset file at {path} is empty.")
    return df


def _extract_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Select strictly the 12 authorized input features, ensuring target-derived columns never enter X."""
    missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required feature columns: {missing}")
    feature_set = set(FEATURE_COLUMNS)
    overlap = feature_set.intersection(LEAKAGE_COLUMNS)
    if overlap:
        raise ValueError(f"Leakage columns detected in feature list: {sorted(overlap)}")
    return df[FEATURE_COLUMNS].copy()


def split_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Extract the 12 authorized input features and Stage 1 target column, excluding leakage columns."""
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Dataset is missing required target column: {[TARGET_COLUMN]}")

    X = _extract_feature_matrix(df)
    y = df[TARGET_COLUMN].astype(str).str.strip().copy()
    return X, y


def split_single_gene_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Filter to single-gene records and extract the 12 input features and Disease_Subclass target."""
    missing = [col for col in (TARGET_COLUMN, DISEASE_TARGET_COLUMN) if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    sg_mask = df[TARGET_COLUMN].astype(str).str.strip() == SINGLE_GENE_CLASS
    df_sg = df.loc[sg_mask].copy()
    if df_sg.empty:
        raise ValueError(f"No records found for classification '{SINGLE_GENE_CLASS}'.")

    X = _extract_feature_matrix(df_sg)
    y = df_sg[DISEASE_TARGET_COLUMN].astype(str).str.strip().copy()
    return X, y
