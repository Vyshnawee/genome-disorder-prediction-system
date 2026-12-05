"""Machine learning model info, evaluation metrics, and feature schema endpoints."""

from fastapi import APIRouter, Depends

from ..models.user import User
from ..schemas.model_info import (
    FeatureSchemaItem,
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
    )


@router.get("/metrics", response_model=ModelMetricsResponse)
def get_model_metrics(
    _current_user: User = Depends(get_current_user),
    ml_service: MLService = Depends(get_ml_service),
):
    meta = ml_service.metadata
    return ModelMetricsResponse(
        best_model=SingleModelMetric(**meta["best_model"]),
        models=[SingleModelMetric(**m) for m in meta["models"]],
        training_date=meta["training_date"],
        dataset_size=meta["dataset_size"],
        model_version=meta["model_version"],
    )


@router.get("/features", response_model=ModelFeaturesResponse)
def get_model_features(ml_service: MLService = Depends(get_ml_service)):
    schema = ml_service.get_feature_schema()
    return ModelFeaturesResponse(
        feature_count=len(schema),
        features=[FeatureSchemaItem(**item) for item in schema],
    )
