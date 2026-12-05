"""Model metadata, evaluation metrics, and feature schema definitions."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class ModelInfoResponse(BaseModel):
    project: str
    best_model_name: str
    framework: str
    model_version: str
    training_date: str
    dataset_size: int
    train_size: int
    test_size: int
    confidence_threshold: float
    target_classes: List[str]
    class_distribution: Dict[str, int]
    excluded_leakage_columns: List[str]


class SingleModelMetric(BaseModel):
    model_name: str
    framework: str
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    roc_auc: float
    cv_macro_f1: float
    confusion_matrix: List[List[int]]
    classification_report: Dict[str, Any]
    best_params: Dict[str, str]


class ModelMetricsResponse(BaseModel):
    best_model: SingleModelMetric
    models: List[SingleModelMetric]
    training_date: str
    dataset_size: int
    model_version: str


class FeatureSchemaItem(BaseModel):
    name: str
    label: str
    section: str
    input_type: str
    description: str
    dataset_min: float
    dataset_max: float
    dataset_mean: float
    dataset_median: float
    allowed_values: Optional[List[int]] = None


class ModelFeaturesResponse(BaseModel):
    feature_count: int
    features: List[FeatureSchemaItem]
