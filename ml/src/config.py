"""Centralized dataset-specific targets, labels, and index mappings for AGDPM."""

from typing import Dict, List, Set

# Target columns in genetic_disorders.csv
TARGET_COLUMN = "Genetic_Disorder_Classification"
DISEASE_TARGET_COLUMN = "Disease_Subclass"
DISEASE_CODE_COLUMN = "Disease"

# Stage 1 genetic disorder class labels
MULTIFACTORIAL_CLASS = "Multifactorial genetic disorder"
SINGLE_GENE_CLASS = "Single gene inherited disease"

# Alphabetical ordering matching LabelEncoder: 0 -> Multifactorial, 1 -> Single gene
CLASS_NAMES: List[str] = [
    MULTIFACTORIAL_CLASS,
    SINGLE_GENE_CLASS,
]
LABEL_TO_INDEX: Dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
INDEX_TO_LABEL: Dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}
CLASS_SHORT_LABELS: List[str] = ["Multifactorial", "Single Gene"]
EXPECTED_CLASSES: Set[str] = set(CLASS_NAMES)

# Stage 2 disease labels and dataset disease code mapping
MULTIFACTORIAL_DISEASE_LABEL = "Breast Cancer"
SINGLE_GENE_DISEASES: List[str] = [
    "Cystic Fibrosis",
    "Hemophilia",
    "Sickle Cell Anemia",
    "Thalassemia",
]
EXPECTED_SINGLE_GENE_DISEASES: Set[str] = set(SINGLE_GENE_DISEASES)

DISEASE_CODE_TO_LABEL: Dict[int, str] = {
    0: "Thalassemia",
    1: "Hemophilia",
    2: "Breast Cancer",
    3: "Sickle Cell Anemia",
    4: "Cystic Fibrosis",
}

# Columns that must never enter the model input feature matrix
LEAKAGE_COLUMNS: List[str] = [
    "Disease",
    "Disease_Subclass",
    "Genetic_Disorder_Classification",
    "Disorder Subclass",
    "Combined_class",
]

# Disease prediction provenance identifiers
DISEASE_PREDICTION_BASIS_CLASSIFIER = "stage2_classifier"
DISEASE_PREDICTION_BASIS_DATASET_SUBCLASS = "dataset_single_subclass"
