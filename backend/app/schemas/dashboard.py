"""Dashboard statistics and visualization schemas."""

from typing import Dict, List
from pydantic import BaseModel

from .prediction import PredictionResponse


class CategoryCount(BaseModel):
    category: str
    count: int


class MonthlyCount(BaseModel):
    month: str
    count: int


class DashboardStatsResponse(BaseModel):
    total_patients: int
    total_predictions: int
    predictions_by_category: Dict[str, int]
    predictions_by_disease: Dict[str, int] = {}
    best_model_name: str
    best_model_accuracy: float
    best_model_macro_f1: float
    model_version: str
    recent_predictions: List[PredictionResponse]


class DashboardChartsResponse(BaseModel):
    category_distribution: List[CategoryCount]
    monthly_activity: List[MonthlyCount]
