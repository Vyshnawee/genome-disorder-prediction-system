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
    # Stage 2 specific disease classification info
    disease_best_model_name: Optional[str] = None
    disease_framework: Optional[str] = None
    disease_model_version: Optional[str] = None
    disease_classes: Optional[List[str]] = None
    disease_dataset_size: Optional[int] = None
    multifactorial_disease_label: Optional[str] = None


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
    roc_auc: Optional[float] = None
    cv_macro_f1: float
    confusion_matrix: List[List[int]]
    classification_report: Dict[str, Any]
    best_params: Dict[str, str]
    train_accuracy: Optional[float] = None
    train_macro_f1: Optional[float] = None
    overfitting_gap: Optional[float] = None


class HierarchicalEvaluationSummary(BaseModel):
    held_out_test_size: int
    labels: List[str]
    end_to_end_accuracy: float
    end_to_end_macro_f1: float
    end_to_end_weighted_f1: float
    confusion_matrix: List[List[int]]
    classification_report: Dict[str, Any]


class GlobalShapFeatureItem(BaseModel):
    feature: str
    label: str
    mean_abs_shap: float
    importance_percent: float


class StageGlobalShapSummary(BaseModel):
    explainer_type: str
    unit: str
    sample_size: int
    feature_order: List[str]
    features: List[GlobalShapFeatureItem]


class GlobalShapImportanceResponse(BaseModel):
    stage1: StageGlobalShapSummary
    stage2: StageGlobalShapSummary


class ModelMetricsResponse(BaseModel):
    best_model: SingleModelMetric
    models: List[SingleModelMetric]
    training_date: str
    dataset_size: int
    model_version: str
    # Stage 2 & hierarchical evaluation metrics
    disease_best_model: Optional[SingleModelMetric] = None
    disease_models: Optional[List[SingleModelMetric]] = None
    disease_training_date: Optional[str] = None
    disease_dataset_size: Optional[int] = None
    disease_train_size: Optional[int] = None
    disease_test_size: Optional[int] = None
    disease_classes: Optional[List[str]] = None
    disease_imbalance_ratio: Optional[float] = None
    hierarchical_evaluation: Optional[HierarchicalEvaluationSummary] = None
    global_shap_importance: Optional[GlobalShapImportanceResponse] = None


class FeatureOption(BaseModel):
    label: str
    value: int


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
    options: Optional[List[FeatureOption]] = None


class ModelFeaturesResponse(BaseModel):
    feature_count: int
    features: List[FeatureSchemaItem]
