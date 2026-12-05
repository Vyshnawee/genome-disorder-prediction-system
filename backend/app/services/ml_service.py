"""ML inference service that loads saved artifacts once during startup."""

from datetime import datetime
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from ..core.config import get_settings
from ..core.logging import get_logger
from ..models.model_metadata import ModelMetadata

# Add project root to sys.path so `ml.src.predict_pipeline` can be imported cleanly
PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.src.predict_pipeline import PredictPipeline  # noqa: E402


logger = get_logger(__name__)

STATISTICAL_DISCLAIMER = (
    "This output is a statistical machine learning prediction, not a confirmed medical diagnosis."
)
LOW_CONFIDENCE_WARNING = (
    "Low-confidence prediction. Further clinical evaluation is recommended."
)

FEATURE_DESCRIPTIONS: Dict[str, Dict[str, Any]] = {
    "Age": {
        "label": "Age",
        "section": "Patient Information",
        "input_type": "integer",
        "description": "Patient age recorded in the dataset schema.",
    },
    "Gender": {
        "label": "Gender",
        "section": "Patient Information",
        "input_type": "binary",
        "description": "Binary gender encoding (0 or 1) matching the training dataset.",
        "allowed_values": [0, 1],
    },
    "Family_History": {
        "label": "Family History",
        "section": "Patient Information",
        "input_type": "binary",
        "description": "Family history indicator encoded as 0 (absent) or 1 (present).",
        "allowed_values": [0, 1],
    },
    "Hemoglobin": {
        "label": "Hemoglobin",
        "section": "Blood Test Results",
        "input_type": "float",
        "description": "Hemoglobin measurement on the dataset numeric scale.",
    },
    "Fetal_Hemoglobin": {
        "label": "Fetal Hemoglobin",
        "section": "Blood Test Results",
        "input_type": "float",
        "description": "Fetal hemoglobin measurement on the dataset numeric scale.",
    },
    "RDW_CV": {
        "label": "RDW-CV",
        "section": "Blood Test Results",
        "input_type": "float",
        "description": "Red cell distribution width (RDW-CV) measurement.",
    },
    "Serum_Ferritin": {
        "label": "Serum Ferritin",
        "section": "Blood Test Results",
        "input_type": "float",
        "description": "Serum ferritin level recorded in the dataset.",
    },
    "BRCA1_Expression": {
        "label": "BRCA1 Expression",
        "section": "Genetic Markers",
        "input_type": "float",
        "description": "BRCA1 expression value on the dataset numeric scale.",
    },
    "p53_Mutation": {
        "label": "p53 Mutation",
        "section": "Genetic Markers",
        "input_type": "binary",
        "description": "p53 mutation status encoded as 0 (not detected) or 1 (detected).",
        "allowed_values": [0, 1],
    },
    "IL6_Level": {
        "label": "IL-6 Level",
        "section": "Genetic Markers",
        "input_type": "float",
        "description": "Interleukin-6 (IL-6) marker measurement.",
    },
    "Sweat_Chloride": {
        "label": "Sweat Chloride",
        "section": "Other Tests",
        "input_type": "float",
        "description": "Sweat chloride test value recorded in the dataset.",
    },
    "Sickled_RBC_Percent": {
        "label": "Sickled RBC Percentage",
        "section": "Other Tests",
        "input_type": "float",
        "description": "Sickled red blood cell percentage value recorded in the dataset.",
    },
}


class MLService:
    """Singleton wrapper around the loaded PredictPipeline."""

    def __init__(self, artifacts_dir: Path | str):
        self.artifacts_dir = Path(artifacts_dir)
        self.pipeline = PredictPipeline(self.artifacts_dir)
        logger.info(
            "Loaded ML pipeline: model=%s version=%s threshold=%.2f",
            self.pipeline.best_model_name,
            self.pipeline.model_version,
            self.pipeline.confidence_threshold,
        )

    @property
    def metadata(self) -> Dict[str, Any]:
        return self.pipeline.metadata

    def predict_single(self, features: Dict[str, Any]) -> Dict[str, Any]:
        result = self.pipeline.predict_single(features)
        result["warning_message"] = (
            LOW_CONFIDENCE_WARNING if result["low_confidence"] else None
        )
        result["disclaimer"] = STATISTICAL_DISCLAIMER
        return result

    def predict_batch(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        results = self.pipeline.predict_batch(records)
        for item in results:
            item["warning_message"] = (
                LOW_CONFIDENCE_WARNING if item["low_confidence"] else None
            )
            item["disclaimer"] = STATISTICAL_DISCLAIMER
        return results

    def get_feature_schema(self) -> List[Dict[str, Any]]:
        stats = self.metadata["feature_statistics"]
        ordered_names = [
            "Age",
            "Gender",
            "Family_History",
            "Hemoglobin",
            "Fetal_Hemoglobin",
            "RDW_CV",
            "Serum_Ferritin",
            "BRCA1_Expression",
            "p53_Mutation",
            "IL6_Level",
            "Sweat_Chloride",
            "Sickled_RBC_Percent",
        ]
        schema = []
        for name in ordered_names:
            meta = FEATURE_DESCRIPTIONS[name]
            col_stats = stats[name]
            schema.append(
                {
                    "name": name,
                    "label": meta["label"],
                    "section": meta["section"],
                    "input_type": meta["input_type"],
                    "description": meta["description"],
                    "dataset_min": col_stats["min"],
                    "dataset_max": col_stats["max"],
                    "dataset_mean": col_stats["mean"],
                    "dataset_median": col_stats["median"],
                    "allowed_values": meta.get("allowed_values"),
                }
            )
        return schema


_ml_service: Optional[MLService] = None


def init_ml_service() -> MLService:
    global _ml_service
    settings = get_settings()
    _ml_service = MLService(settings.ML_ARTIFACTS_DIR)
    return _ml_service


def get_ml_service() -> MLService:
    if _ml_service is None:
        return init_ml_service()
    return _ml_service


def sync_model_metadata_to_db(db: Session, service: MLService) -> None:
    """Persist the loaded model metadata into the model_metadata table if not yet present."""
    meta = service.metadata
    best = meta["best_model"]
    parsed_date = datetime.fromisoformat(meta["training_date"])

    existing = (
        db.query(ModelMetadata)
        .filter(
            ModelMetadata.model_name == best["model_name"],
            ModelMetadata.model_version == meta["model_version"],
            ModelMetadata.training_date == parsed_date,
        )
        .first()
    )
    if existing is None:
        record = ModelMetadata(
            model_name=best["model_name"],
            model_version=meta["model_version"],
            accuracy=best["accuracy"],
            precision=best["precision"],
            recall=best["recall"],
            f1_score=best["f1_score"],
            training_date=parsed_date,
            metrics_json=meta,
        )
        db.add(record)
        db.commit()
