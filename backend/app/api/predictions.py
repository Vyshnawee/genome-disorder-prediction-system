"""Prediction endpoints: single prediction, batch CSV/XLSX inference, history, and PDF reports."""

from datetime import date, datetime, time, timezone
import math
from typing import Optional
import uuid
from fastapi import APIRouter, Depends, File, HTTPException, Query, Response, UploadFile, status
from sqlalchemy.orm import Session

from ..core.config import get_settings
from ..core.logging import get_logger
from ..database.session import get_db
from ..models.patient import Patient
from ..models.prediction import Prediction
from ..models.user import User
from ..schemas.prediction import (
    BatchPredictionItem,
    BatchPredictionResponse,
    PaginatedPredictionsResponse,
    PredictionInput,
    PredictionResponse,
)
from ..services.ml_service import (
    LOW_CONFIDENCE_WARNING,
    STATISTICAL_DISCLAIMER,
    MLService,
    get_ml_service,
)
from ..services.pdf_service import generate_prediction_pdf
from ..utils.file_parser import parse_batch_upload
from .deps import get_current_user


router = APIRouter(tags=["Predictions"])
logger = get_logger(__name__)


def _to_prediction_response(
    prediction: Prediction,
    patient_reference: str,
    model_name: str,
    confidence_threshold: float,
    disease_model_name: Optional[str] = None,
) -> PredictionResponse:
    disease_low = (
        prediction.disease_prediction_basis == "stage2_classifier"
        and prediction.disease_confidence is not None
        and prediction.disease_confidence < confidence_threshold
    )
    low_conf = prediction.confidence_score < confidence_threshold or disease_low
    return PredictionResponse(
        id=prediction.id,
        patient_id=prediction.patient_id,
        patient_reference=patient_reference,
        input_features=prediction.input_features,
        predicted_disorder=prediction.predicted_disorder,
        genetic_disorder_classification=prediction.predicted_disorder,
        confidence_score=prediction.confidence_score,
        classification_confidence=prediction.confidence_score,
        confidence_threshold=confidence_threshold,
        low_confidence=low_conf,
        warning_message=LOW_CONFIDENCE_WARNING if low_conf else None,
        disclaimer=STATISTICAL_DISCLAIMER,
        class_probabilities=prediction.class_probabilities,
        classification_probabilities=prediction.class_probabilities,
        model_name=model_name,
        model_version=prediction.model_version,
        predicted_disease=prediction.predicted_disease,
        disease_confidence=prediction.disease_confidence,
        disease_probabilities=prediction.disease_probabilities,
        disease_model_name=disease_model_name,
        disease_model_version=prediction.disease_model_version,
        disease_prediction_basis=prediction.disease_prediction_basis,
        shap_explanations=prediction.shap_explanations,
        created_at=prediction.created_at,
    )


def _generate_patient_ref(provided: Optional[str]) -> str:
    if provided and provided.strip():
        return provided.strip()[:64]
    return f"PT-{uuid.uuid4().hex[:8].upper()}"


@router.post("/predict", response_model=PredictionResponse, status_code=status.HTTP_201_CREATED)
def predict_single(
    payload: PredictionInput,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    ml_service: MLService = Depends(get_ml_service),
):
    features = payload.to_feature_dict()
    try:
        result = ml_service.predict_single(features)
    except Exception as exc:
        logger.exception("Single prediction failed for user_id=%s", current_user.id)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction pipeline error: {exc}",
        ) from exc

    patient_ref = _generate_patient_ref(payload.patient_reference)
    patient = Patient(
        user_id=current_user.id,
        patient_reference=patient_ref,
        age=payload.Age,
        gender=payload.Gender,
        family_history=payload.Family_History,
    )
    db.add(patient)
    db.flush()

    prediction = Prediction(
        user_id=current_user.id,
        patient_id=patient.id,
        input_features=features,
        predicted_disorder=result["genetic_disorder_classification"],
        confidence_score=result["classification_confidence"],
        class_probabilities=result["classification_probabilities"],
        model_version=result["model_version"],
        predicted_disease=result["predicted_disease"],
        disease_confidence=result["disease_confidence"],
        disease_probabilities=result["disease_probabilities"],
        disease_model_version=result["disease_model_version"],
        disease_prediction_basis=result["disease_prediction_basis"],
        shap_explanations=result.get("shap_explanations"),
    )
    db.add(prediction)
    db.commit()
    db.refresh(prediction)

    logger.info(
        "Prediction created id=%s user_id=%s category=%s disease=%s cls_conf=%.4f dis_conf=%.4f",
        prediction.id,
        current_user.id,
        prediction.predicted_disorder,
        prediction.predicted_disease,
        prediction.confidence_score,
        prediction.disease_confidence or 0.0,
    )
    return _to_prediction_response(
        prediction,
        patient_reference=patient.patient_reference,
        model_name=result["model_name"],
        confidence_threshold=result["confidence_threshold"],
        disease_model_name=result["disease_model_name"],
    )


@router.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(
    file: UploadFile = File(...),
    save_records: bool = Query(default=True),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    ml_service: MLService = Depends(get_ml_service),
):
    settings = get_settings()
    content = await file.read()

    try:
        valid_rows, errors, total_rows = parse_batch_upload(
            filename=file.filename or "",
            content=content,
            max_bytes=settings.max_upload_bytes,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc

    feature_dicts = [item.to_feature_dict() for _, item in valid_rows]
    inferences = ml_service.predict_batch(feature_dicts) if feature_dicts else []

    batch_items = []
    for (row_num, validated_input), inf in zip(valid_rows, inferences):
        patient_ref = _generate_patient_ref(validated_input.patient_reference)
        prediction_id: Optional[int] = None

        if save_records:
            patient = Patient(
                user_id=current_user.id,
                patient_reference=patient_ref,
                age=validated_input.Age,
                gender=validated_input.Gender,
                family_history=validated_input.Family_History,
            )
            db.add(patient)
            db.flush()

            pred = Prediction(
                user_id=current_user.id,
                patient_id=patient.id,
                input_features=validated_input.to_feature_dict(),
                predicted_disorder=inf["genetic_disorder_classification"],
                confidence_score=inf["classification_confidence"],
                class_probabilities=inf["classification_probabilities"],
                model_version=inf["model_version"],
                predicted_disease=inf["predicted_disease"],
                disease_confidence=inf["disease_confidence"],
                disease_probabilities=inf["disease_probabilities"],
                disease_model_version=inf["disease_model_version"],
                disease_prediction_basis=inf["disease_prediction_basis"],
                shap_explanations=inf.get("shap_explanations"),
            )
            db.add(pred)
            db.flush()
            prediction_id = pred.id

        batch_items.append(
            BatchPredictionItem(
                row_number=row_num,
                patient_reference=patient_ref,
                prediction_id=prediction_id,
                predicted_disorder=inf["genetic_disorder_classification"],
                genetic_disorder_classification=inf["genetic_disorder_classification"],
                predicted_disease=inf["predicted_disease"],
                confidence_score=inf["classification_confidence"],
                classification_confidence=inf["classification_confidence"],
                disease_confidence=inf["disease_confidence"],
                low_confidence=inf["low_confidence"],
                class_probabilities=inf["classification_probabilities"],
                classification_probabilities=inf["classification_probabilities"],
                disease_probabilities=inf["disease_probabilities"],
                disease_prediction_basis=inf["disease_prediction_basis"],
                shap_explanations=inf.get("shap_explanations"),
                input_features=validated_input.to_feature_dict(),
            )
        )

    if save_records and batch_items:
        db.commit()

    meta = ml_service.metadata
    d_meta = ml_service.disease_metadata
    logger.info(
        "Batch inference completed user_id=%s total=%d valid=%d invalid=%d",
        current_user.id,
        total_rows,
        len(valid_rows),
        len(errors),
    )

    return BatchPredictionResponse(
        total_rows=total_rows,
        valid_rows=len(valid_rows),
        invalid_rows=len(errors),
        model_name=meta["best_model"]["model_name"],
        model_version=meta["model_version"],
        disease_model_name=d_meta["best_model"]["model_name"],
        disease_model_version=d_meta["model_version"],
        confidence_threshold=float(meta.get("confidence_threshold", 0.80)),
        predictions=batch_items,
        errors=errors,
    )


@router.get("/predictions", response_model=PaginatedPredictionsResponse)
def list_predictions(
    search: Optional[str] = Query(default=None, max_length=100),
    category: Optional[str] = Query(default=None, max_length=120),
    disease: Optional[str] = Query(default=None, max_length=120),
    start_date: Optional[date] = Query(default=None),
    end_date: Optional[date] = Query(default=None),
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=10, ge=1, le=100),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    ml_service: MLService = Depends(get_ml_service),
):
    query = (
        db.query(Prediction, Patient.patient_reference)
        .join(Patient, Prediction.patient_id == Patient.id)
        .filter(Prediction.user_id == current_user.id)
    )

    if search and search.strip():
        term = f"%{search.strip()}%"
        query = query.filter(
            (Patient.patient_reference.ilike(term))
            | (Prediction.predicted_disorder.ilike(term))
            | (Prediction.predicted_disease.ilike(term))
        )

    if category and category.strip() and category != "all":
        query = query.filter(Prediction.predicted_disorder == category.strip())

    if disease and disease.strip() and disease != "all":
        query = query.filter(Prediction.predicted_disease == disease.strip())

    if start_date:
        start_dt = datetime.combine(start_date, time.min, tzinfo=timezone.utc)
        query = query.filter(Prediction.created_at >= start_dt)

    if end_date:
        end_dt = datetime.combine(end_date, time.max, tzinfo=timezone.utc)
        query = query.filter(Prediction.created_at <= end_dt)

    total = query.count()
    total_pages = max(1, math.ceil(total / page_size))
    offset = (page - 1) * page_size
    rows = query.order_by(Prediction.created_at.desc()).offset(offset).limit(page_size).all()

    meta = ml_service.metadata
    d_meta = ml_service.disease_metadata
    model_name = meta["best_model"]["model_name"]
    disease_model_name = d_meta["best_model"]["model_name"]
    threshold = float(meta.get("confidence_threshold", 0.80))

    items = [
        _to_prediction_response(
            pred,
            patient_ref,
            model_name,
            threshold,
            disease_model_name=disease_model_name,
        )
        for pred, patient_ref in rows
    ]
    return PaginatedPredictionsResponse(
        items=items,
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
    )


@router.get("/predictions/{prediction_id}", response_model=PredictionResponse)
def get_prediction_detail(
    prediction_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    ml_service: MLService = Depends(get_ml_service),
):
    row = (
        db.query(Prediction, Patient.patient_reference)
        .join(Patient, Prediction.patient_id == Patient.id)
        .filter(Prediction.id == prediction_id, Prediction.user_id == current_user.id)
        .first()
    )
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Prediction record not found.",
        )

    pred, patient_ref = row
    if pred.shap_explanations is None and pred.predicted_disease is not None:
        # Lazily backfill legacy rows once and persist to avoid future recalculation
        pred_summary = {
            "genetic_disorder_classification": pred.predicted_disorder,
            "predicted_disease": pred.predicted_disease,
            "disease_prediction_basis": pred.disease_prediction_basis,
        }
        pred.shap_explanations = ml_service.shap_service.explain_single(
            pred.input_features, pred_summary
        )
        db.commit()
        db.refresh(pred)

    meta = ml_service.metadata
    d_meta = ml_service.disease_metadata
    return _to_prediction_response(
        pred,
        patient_reference=patient_ref,
        model_name=meta["best_model"]["model_name"],
        confidence_threshold=float(meta.get("confidence_threshold", 0.80)),
        disease_model_name=d_meta["best_model"]["model_name"],
    )


@router.get("/predictions/{prediction_id}/report")
def download_prediction_report(
    prediction_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
    ml_service: MLService = Depends(get_ml_service),
):
    row = (
        db.query(Prediction, Patient.patient_reference)
        .join(Patient, Prediction.patient_id == Patient.id)
        .filter(Prediction.id == prediction_id, Prediction.user_id == current_user.id)
        .first()
    )
    if row is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Prediction record not found.",
        )

    pred, patient_ref = row
    model_name = ml_service.metadata["best_model"]["model_name"]
    disease_model_name = ml_service.disease_metadata["best_model"]["model_name"]
    pdf_bytes = generate_prediction_pdf(
        pred,
        patient_ref,
        model_name,
        disease_model_name=disease_model_name,
    )

    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="AGDPM_Report_{patient_ref}_{pred.id}.pdf"'
        },
    )
