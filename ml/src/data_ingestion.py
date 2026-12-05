"""Data ingestion module for the AGDPM ML pipeline."""

from pathlib import Path
from typing import Tuple
import pandas as pd


TARGET_COLUMN = "Genetic_Disorder_Classification"
LEAKAGE_COLUMNS = ["Disease", "Disease_Subclass", "Disorder Subclass", "Combined_class"]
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


def split_features_and_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    """Extract the 12 authorized input features and target column, excluding leakage columns."""
    missing = [col for col in FEATURE_COLUMNS + [TARGET_COLUMN] if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    # Explicitly select only the 12 authorized input features to prevent target leakage
    X = df[FEATURE_COLUMNS].copy()
    y = df[TARGET_COLUMN].astype(str).str.strip().copy()
    return X, y
