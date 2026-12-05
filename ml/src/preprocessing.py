"""Preprocessing pipeline definitions for AGDPM (leakage-free)."""

from typing import Dict, List
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BINARY_FEATURES: List[str] = ["Gender", "Family_History", "p53_Mutation"]
CONTINUOUS_FEATURES: List[str] = [
    "Age",
    "Hemoglobin",
    "Fetal_Hemoglobin",
    "RDW_CV",
    "Serum_Ferritin",
    "BRCA1_Expression",
    "Sweat_Chloride",
    "Sickled_RBC_Percent",
    "IL6_Level",
]

# Alphabetical ordering matches LabelEncoder: 0 -> Multifactorial, 1 -> Single gene
CLASS_NAMES: List[str] = [
    "Multifactorial genetic disorder",
    "Single gene inherited disease",
]
LABEL_TO_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
INDEX_TO_LABEL: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}


def build_preprocessor(scale_continuous: bool = True) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer for continuous and binary features.

    When fitted inside a Pipeline on training folds only, this prevents data leakage.
    """
    continuous_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_continuous:
        continuous_steps.append(("scaler", StandardScaler()))

    continuous_pipeline = Pipeline(steps=continuous_steps)
    binary_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("continuous", continuous_pipeline, CONTINUOUS_FEATURES),
            ("binary", binary_pipeline, BINARY_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
