"""Machine learning model info, evaluation metrics, and feature schema endpoints."""

from fastapi import APIRouter, Depends

from ..models.user import User
from ..schemas.model_info import (
    FeatureSchemaItem,
    GlobalShapImportanceResponse,
    HierarchicalEvaluationSummary,
    ModelFeaturesResponse,
    ModelInfoResponse,
    ModelMetricsResponse,
    SingleModelMetric,
)
from ..services.ml_service import MLService, get_ml_service
from .deps import get_current_user


router = APIRouter(prefix="/model", tags=["Machine Learning"])


@router.get("/info", response_model=ModelInfoResponse)
def get_model_info(ml_service: MLService = Depends(get_ml_service)):
    meta = ml_service.metadata
    best = meta["best_model"]
    d_meta = ml_service.disease_metadata
    d_best = d_meta["best_model"]
    return ModelInfoResponse(
        project=meta["project"],
        best_model_name=best["model_name"],
        framework=best["framework"],
        model_version=meta["model_version"],
        training_date=meta["training_date"],
        dataset_size=meta["dataset_size"],
        train_size=meta["train_size"],
        test_size=meta["test_size"],
        confidence_threshold=meta["confidence_threshold"],
        target_classes=meta["class_names"],
        class_distribution=meta["class_distribution"],
        excluded_leakage_columns=meta["excluded_leakage_columns"],
        disease_best_model_name=d_best["model_name"],
        disease_framework=d_best["framework"],
        disease_model_version=d_meta["model_version"],
        disease_classes=d_meta["class_names"],
        disease_dataset_size=d_meta["dataset_size"],
        multifactorial_disease_label=d_meta["multifactorial_fallback_label"],
    )


@router.get("/metrics", response_model=ModelMetricsResponse)
def get_model_metrics(
    _current_user: User = Depends(get_current_user),
    ml_service: MLService = Depends(get_ml_service),
):
    meta = ml_service.metadata
    d_meta = ml_service.disease_metadata
    h_eval = d_meta.get("hierarchical_evaluation")
    return ModelMetricsResponse(
        best_model=SingleModelMetric(**meta["best_model"]),
        models=[SingleModelMetric(**m) for m in meta["models"]],
        training_date=meta["training_date"],
        dataset_size=meta["dataset_size"],
        model_version=meta["model_version"],
        disease_best_model=SingleModelMetric(**d_meta["best_model"]),
        disease_models=[SingleModelMetric(**m) for m in d_meta["models"]],
        disease_training_date=d_meta["training_date"],
        disease_dataset_size=d_meta["dataset_size"],
        disease_train_size=d_meta["train_size"],
        disease_test_size=d_meta["test_size"],
        disease_classes=d_meta["class_names"],
        disease_imbalance_ratio=d_meta.get("imbalance_ratio"),
        hierarchical_evaluation=HierarchicalEvaluationSummary(**h_eval) if h_eval else None,
        global_shap_importance=GlobalShapImportanceResponse(**ml_service.global_shap_importance),
    )


@router.get("/features", response_model=ModelFeaturesResponse)
def get_model_features(ml_service: MLService = Depends(get_ml_service)):
    schema = ml_service.get_feature_schema()
    return ModelFeaturesResponse(
        feature_count=len(schema),
        features=[FeatureSchemaItem(**item) for item in schema],
    )
