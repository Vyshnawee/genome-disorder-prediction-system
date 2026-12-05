"""Prediction pipeline module for AGDPM inference (single and batch)."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List
import joblib
import numpy as np
import pandas as pd

os.environ.setdefault("KERAS_HOME", str(Path(__file__).resolve().parents[1] / ".keras"))

from .data_ingestion import FEATURE_COLUMNS
from .preprocessing import CLASS_NAMES, INDEX_TO_LABEL


class PredictPipeline:
    """Loads serialized model & preprocessing artifacts once and serves predictions."""

    def __init__(self, artifacts_dir: Path | str):
        self.artifacts_dir = Path(artifacts_dir)
        metadata_path = self.artifacts_dir / "model_metadata.json"
        if not metadata_path.exists():
            raise FileNotFoundError(
                f"Model metadata not found at {metadata_path}. Run ml/train.py first."
            )

        with open(metadata_path, "r", encoding="utf-8") as f:
            self.metadata: Dict[str, Any] = json.load(f)

        self.best_model_name: str = self.metadata["best_model"]["model_name"]
        self.model_version: str = self.metadata["model_version"]
        self.confidence_threshold: float = float(self.metadata.get("confidence_threshold", 0.80))
        self.best_framework: str = self.metadata["best_model"]["framework"]

        if self.best_framework == "tensorflow-keras":
            import tensorflow as tf

            keras_path = self.artifacts_dir / "ann_model.keras"
            prep_path = self.artifacts_dir / "ann_preprocessor.joblib"
            if not keras_path.exists() or not prep_path.exists():
                raise FileNotFoundError("ANN model or preprocessor artifact is missing.")
            self._keras_model = tf.keras.models.load_model(keras_path)
            self._ann_preprocessor = joblib.load(prep_path)
            self._sklearn_pipeline = None
        else:
            model_path = self.artifacts_dir / "best_model.joblib"
            if not model_path.exists():
                raise FileNotFoundError(f"Serialized model not found at {model_path}.")
            self._sklearn_pipeline = joblib.load(model_path)
            self._keras_model = None
            self._ann_preprocessor = None

    def _prepare_dataframe(self, records: List[Dict[str, Any]]) -> pd.DataFrame:
        df = pd.DataFrame(records)
        missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required input features: {missing}")
        df = df[FEATURE_COLUMNS].copy()
        for col in FEATURE_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="raise")
        return df

    def predict_batch(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Run model inference for a list of feature dicts using saved preprocessing."""
        if not records:
            return []

        df = self._prepare_dataframe(records)

        if self._sklearn_pipeline is not None:
            probs = self._sklearn_pipeline.predict_proba(df)
        else:
            transformed = self._ann_preprocessor.transform(df)
            pos_probs = self._keras_model.predict(transformed, verbose=0).ravel()
            probs = np.column_stack([1.0 - pos_probs, pos_probs])

        results: List[Dict[str, Any]] = []
        for row_probs in probs:
            p0 = float(row_probs[0])
            p1 = float(row_probs[1])
            pred_idx = int(np.argmax(row_probs))
            confidence = float(max(p0, p1))
            results.append(
                {
                    "predicted_disorder": INDEX_TO_LABEL[pred_idx],
                    "confidence_score": round(confidence, 4),
                    "low_confidence": confidence < self.confidence_threshold,
                    "confidence_threshold": self.confidence_threshold,
                    "class_probabilities": {
                        CLASS_NAMES[0]: round(p0, 4),
                        CLASS_NAMES[1]: round(p1, 4),
                    },
                    "model_name": self.best_model_name,
                    "model_version": self.model_version,
                }
            )
        return results

    def predict_single(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Run model inference for a single patient record."""
        return self.predict_batch([features])[0]
