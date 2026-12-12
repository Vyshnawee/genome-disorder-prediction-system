"""Dashboard statistics and charts endpoints backed by SQLAlchemy & model metadata."""

from collections import defaultdict
from fastapi import APIRouter, Depends
from sqlalchemy import func
from sqlalchemy.orm import Session

from ..database.session import get_db
from ..models.patient import Patient
from ..models.prediction import Prediction
from ..models.user import User
from ..schemas.dashboard import (
    CategoryCount,
    DashboardChartsResponse,
    DashboardStatsResponse,
    MonthlyCount,
)
from ..services.ml_service import MLService, get_ml_service
from .deps import get_current_user
from .predictions import _to_prediction_response


router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


@router.get("/stats", response_model=DashboardStatsResponse)
def get_dashboard_stats(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    ml_service: MLService = Depends(get_ml_service),
):
    total_patients = (
        db.query(func.count(Patient.id))
        .filter(Patient.user_id == current_user.id)
        .scalar()
        or 0
    )
    total_predictions = (
        db.query(func.count(Prediction.id))
        .filter(Prediction.user_id == current_user.id)
        .scalar()
        or 0
    )

    category_rows = (
        db.query(Prediction.predicted_disorder, func.count(Prediction.id))
        .filter(Prediction.user_id == current_user.id)
        .group_by(Prediction.predicted_disorder)
        .all()
    )
    meta = ml_service.metadata
    d_meta = ml_service.disease_metadata
    predictions_by_category = {cls_name: 0 for cls_name in meta["class_names"]}
    for category, count in category_rows:
        predictions_by_category[category] = int(count)

    disease_rows = (
        db.query(Prediction.predicted_disease, func.count(Prediction.id))
        .filter(Prediction.user_id == current_user.id, Prediction.predicted_disease.isnot(None))
        .group_by(Prediction.predicted_disease)
        .all()
    )
    all_diseases = list(d_meta["class_names"]) + [d_meta["multifactorial_fallback_label"]]
    predictions_by_disease = {name: 0 for name in all_diseases}
    for disease_name, count in disease_rows:
        if disease_name:
            predictions_by_disease[disease_name] = int(count)

    recent_rows = (
        db.query(Prediction, Patient.patient_reference)
        .join(Patient, Prediction.patient_id == Patient.id)
        .filter(Prediction.user_id == current_user.id)
        .order_by(Prediction.created_at.desc())
        .limit(5)
        .all()
    )

    best = meta["best_model"]
    d_best = d_meta["best_model"]
    threshold = float(meta.get("confidence_threshold", 0.80))
    recent_predictions = [
        _to_prediction_response(
            pred,
            patient_ref,
            best["model_name"],
            threshold,
            disease_model_name=d_best["model_name"],
        )
        for pred, patient_ref in recent_rows
    ]

    return DashboardStatsResponse(
        total_patients=int(total_patients),
        total_predictions=int(total_predictions),
        predictions_by_category=predictions_by_category,
        predictions_by_disease=predictions_by_disease,
        best_model_name=best["model_name"],
        best_model_accuracy=float(best["accuracy"]),
        best_model_macro_f1=float(best["macro_f1"]),
        model_version=meta["model_version"],
        recent_predictions=recent_predictions,
    )


@router.get("/charts", response_model=DashboardChartsResponse)
def get_dashboard_charts(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    ml_service: MLService = Depends(get_ml_service),
):
    meta = ml_service.metadata
    counts_by_cat = {cls_name: 0 for cls_name in meta["class_names"]}
    user_preds = (
        db.query(Prediction.predicted_disorder, Prediction.created_at)
        .filter(Prediction.user_id == current_user.id)
        .order_by(Prediction.created_at.asc())
        .all()
    )

    monthly_map = defaultdict(int)
    for disorder, created_at in user_preds:
        counts_by_cat[disorder] = counts_by_cat.get(disorder, 0) + 1
        month_key = created_at.strftime("%Y-%m")
        monthly_map[month_key] += 1

    category_distribution = [
        CategoryCount(category=cat, count=cnt) for cat, cnt in counts_by_cat.items()
    ]
    monthly_activity = [
        MonthlyCount(month=month, count=cnt) for month, cnt in sorted(monthly_map.items())
    ]
    return DashboardChartsResponse(
        category_distribution=category_distribution,
        monthly_activity=monthly_activity,
    )
