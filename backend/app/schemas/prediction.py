"""Prediction request, response, history, and batch schemas."""

from datetime import datetime
import math
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class PredictionInput(BaseModel):
    patient_reference: Optional[str] = Field(
        default=None,
        max_length=64,
        description="Optional non-identifying reference code for the patient record.",
    )
    Age: int = Field(..., ge=0, le=120)
    Gender: Literal[0, 1]
    Family_History: Literal[0, 1]
    Hemoglobin: float = Field(..., ge=0.0, le=30.0)
    Fetal_Hemoglobin: float = Field(..., ge=-10.0, le=100.0)
    RDW_CV: float = Field(..., ge=0.0, le=50.0)
    Serum_Ferritin: float = Field(..., ge=-50.0, le=2000.0)
    BRCA1_Expression: float = Field(..., ge=-5.0, le=20.0)
    p53_Mutation: Literal[0, 1]
    Sweat_Chloride: float = Field(..., ge=0.0, le=200.0)
    Sickled_RBC_Percent: float = Field(..., ge=-10.0, le=100.0)
    IL6_Level: float = Field(..., ge=-10.0, le=500.0)

    @field_validator(
        "Hemoglobin",
        "Fetal_Hemoglobin",
        "RDW_CV",
        "Serum_Ferritin",
        "BRCA1_Expression",
        "Sweat_Chloride",
        "Sickled_RBC_Percent",
        "IL6_Level",
    )
    @classmethod
    def check_finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("Value must be a finite number.")
        return float(value)

    def to_feature_dict(self) -> Dict[str, Any]:
        return {
            "Age": self.Age,
            "Gender": self.Gender,
            "Family_History": self.Family_History,
            "Hemoglobin": self.Hemoglobin,
            "Fetal_Hemoglobin": self.Fetal_Hemoglobin,
            "RDW_CV": self.RDW_CV,
            "Serum_Ferritin": self.Serum_Ferritin,
            "BRCA1_Expression": self.BRCA1_Expression,
            "p53_Mutation": self.p53_Mutation,
            "Sweat_Chloride": self.Sweat_Chloride,
            "Sickled_RBC_Percent": self.Sickled_RBC_Percent,
            "IL6_Level": self.IL6_Level,
        }


class ShapFeatureContribution(BaseModel):
    feature: str
    label: str
    raw_value: Any
    shap_value: float
    abs_shap: float
    direction: Literal["positive", "negative"]


class StageShapExplanation(BaseModel):
    stage: str
    explainer_type: str
    model_name: str
    explained_class: str
    base_value: float
    unit: str
    features: List[ShapFeatureContribution]


class ShapExplanationBundle(BaseModel):
    stage1: Optional[StageShapExplanation] = None
    stage2: Optional[StageShapExplanation] = None


class PredictionResponse(BaseModel):
    id: int
    patient_id: int
    patient_reference: str
    input_features: Dict[str, Any]
    # Stage 1 fields (backward compatible + canonical hierarchical names)
    predicted_disorder: str
    genetic_disorder_classification: str
    confidence_score: float
    classification_confidence: float
    confidence_threshold: float
    low_confidence: bool
    warning_message: Optional[str] = None
    disclaimer: str
    class_probabilities: Dict[str, float]
    classification_probabilities: Dict[str, float]
    model_name: str
    model_version: str
    # Stage 2 specific disease fields
    predicted_disease: Optional[str] = None
    disease_confidence: Optional[float] = None
    disease_probabilities: Optional[Dict[str, float]] = None
    disease_model_name: Optional[str] = None
    disease_model_version: Optional[str] = None
    disease_prediction_basis: Optional[str] = None
    shap_explanations: Optional[ShapExplanationBundle] = None
    created_at: datetime


class PaginatedPredictionsResponse(BaseModel):
    items: List[PredictionResponse]
    total: int
    page: int
    page_size: int
    total_pages: int


class BatchRowError(BaseModel):
    row_number: int
    error: str


class BatchPredictionItem(BaseModel):
    row_number: int
    patient_reference: str
    prediction_id: Optional[int] = None
    predicted_disorder: str
    genetic_disorder_classification: str
    predicted_disease: Optional[str] = None
    confidence_score: float
    classification_confidence: float
    disease_confidence: Optional[float] = None
    low_confidence: bool
    class_probabilities: Dict[str, float]
    classification_probabilities: Dict[str, float]
    disease_probabilities: Optional[Dict[str, float]] = None
    disease_prediction_basis: Optional[str] = None
    shap_explanations: Optional[ShapExplanationBundle] = None
    input_features: Dict[str, Any]


class BatchPredictionResponse(BaseModel):
    total_rows: int
    valid_rows: int
    invalid_rows: int
    model_name: str
    model_version: str
    disease_model_name: Optional[str] = None
    disease_model_version: Optional[str] = None
    confidence_threshold: float
    predictions: List[BatchPredictionItem]
    errors: List[BatchRowError]
