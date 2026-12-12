"""Hierarchical prediction pipeline module for AGDPM inference (Stage 1 + Stage 2)."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd

os.environ.setdefault("KERAS_HOME", str(Path(__file__).resolve().parents[1] / ".keras"))

from .config import (
    CLASS_NAMES,
    DISEASE_PREDICTION_BASIS_CLASSIFIER,
    DISEASE_PREDICTION_BASIS_DATASET_SUBCLASS,
    INDEX_TO_LABEL,
    MULTIFACTORIAL_DISEASE_LABEL,
    SINGLE_GENE_CLASS,
    SINGLE_GENE_DISEASES,
)
from .data_ingestion import FEATURE_COLUMNS


class PredictPipeline:
    """Loads serialized Stage 1 & Stage 2 model/preprocessing artifacts once and serves hierarchical predictions."""

    def __init__(self, artifacts_dir: Path | str):
        self.artifacts_dir = Path(artifacts_dir)

        # ---- Stage 1: Genetic Disorder Classification ----
        self.metadata = self._load_metadata("model_metadata.json", "Run ml/train.py first.")
        self.best_model_name: str = self.metadata["best_model"]["model_name"]
        self.model_version: str = self.metadata["model_version"]
        self.confidence_threshold: float = float(self.metadata.get("confidence_threshold", 0.80))
        self.best_framework: str = self.metadata["best_model"]["framework"]

        self._sklearn_pipeline, self._keras_model, self._ann_preprocessor = self._load_stage_models(
            prefix="",
            framework=self.best_framework,
            stage_label="Stage 1",
        )

        # ---- Stage 2: Single-Gene Specific Disease Classification ----
        self.disease_metadata = self._load_metadata(
            "disease_model_metadata.json", "Run ml/train_disease.py first."
        )
        self.disease_best_model_name: str = self.disease_metadata["best_model"]["model_name"]
        self.disease_model_version: str = self.disease_metadata["model_version"]
        self.disease_framework: str = self.disease_metadata["best_model"]["framework"]
        self.disease_classes: List[str] = list(
            self.disease_metadata.get("class_names", SINGLE_GENE_DISEASES)
        )

        encoder_path = self.artifacts_dir / "disease_label_encoder.joblib"
        if not encoder_path.exists():
            raise FileNotFoundError(f"Stage 2 label encoder not found at {encoder_path}.")
        self._disease_label_encoder = joblib.load(encoder_path)

        (
            self._disease_sklearn_pipeline,
            self._disease_keras_model,
            self._disease_ann_preprocessor,
        ) = self._load_stage_models(
            prefix="disease_",
            framework=self.disease_framework,
            stage_label="Stage 2",
        )

    def _load_metadata(self, filename: str, hint: str) -> Dict[str, Any]:
        meta_path = self.artifacts_dir / filename
        if not meta_path.exists():
            raise FileNotFoundError(f"Model metadata not found at {meta_path}. {hint}")
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _load_stage_models(
        self,
        prefix: str,
        framework: str,
        stage_label: str,
    ) -> Tuple[Optional[Any], Optional[Any], Optional[Any]]:
        if framework == "tensorflow-keras":
            import tensorflow as tf

            keras_path = self.artifacts_dir / f"{prefix}ann_model.keras"
            prep_path = self.artifacts_dir / f"{prefix}ann_preprocessor.joblib"
            if not keras_path.exists() or not prep_path.exists():
                raise FileNotFoundError(f"{stage_label} ANN model or preprocessor artifact is missing.")
            return None, tf.keras.models.load_model(keras_path), joblib.load(prep_path)

        model_path = self.artifacts_dir / f"{prefix}best_model.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"{stage_label} serialized model not found at {model_path}.")
        return joblib.load(model_path), None, None

    def _prepare_dataframe(self, records: List[Dict[str, Any]]) -> pd.DataFrame:
        df = pd.DataFrame(records)
        missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required input features: {missing}")
        df = df[FEATURE_COLUMNS].copy()
        for col in FEATURE_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="raise")
        return df

    def predict_stage1(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Run Stage 1 genetic disorder classification independently."""
        if not records:
            return []
        df = self._prepare_dataframe(records)
        if self._sklearn_pipeline is not None:
            probs = self._sklearn_pipeline.predict_proba(df)
            raw_classes = getattr(self._sklearn_pipeline, "classes_", [0, 1])
            ordered_labels = [INDEX_TO_LABEL[int(c)] for c in raw_classes]
        else:
            transformed = self._ann_preprocessor.transform(df)
            pos_probs = self._keras_model.predict(transformed, verbose=0).ravel()
            probs = np.column_stack([1.0 - pos_probs, pos_probs])
            ordered_labels = list(CLASS_NAMES)

        stage1_results: List[Dict[str, Any]] = []
        for row_probs in probs:
            prob_map = {
                label: round(float(row_probs[i]), 4)
                for i, label in enumerate(ordered_labels)
            }
            best_idx = int(np.argmax(row_probs))
            pred_label = ordered_labels[best_idx]
            confidence = float(row_probs[best_idx])
            stage1_results.append(
                {
                    "genetic_disorder_classification": pred_label,
                    "classification_confidence": round(confidence, 4),
                    "classification_probabilities": prob_map,
                }
            )
        return stage1_results

    def predict_stage2(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Run Stage 2 single-gene specific disease classification independently."""
        if not records:
            return []
        df = self._prepare_dataframe(records)
        if self._disease_sklearn_pipeline is not None:
            d_probs = self._disease_sklearn_pipeline.predict_proba(df)
            raw_classes = getattr(
                self._disease_sklearn_pipeline,
                "classes_",
                np.arange(len(self._disease_label_encoder.classes_)),
            )
            class_labels = [
                str(lbl) for lbl in self._disease_label_encoder.inverse_transform(raw_classes)
            ]
        else:
            transformed = self._disease_ann_preprocessor.transform(df)
            d_probs = self._disease_keras_model.predict(transformed, verbose=0)
            class_labels = [str(c) for c in self._disease_label_encoder.classes_]

        stage2_results: List[Dict[str, Any]] = []
        for row_probs in d_probs:
            pred_idx = int(np.argmax(row_probs))
            pred_disease = class_labels[pred_idx]
            disease_conf = float(row_probs[pred_idx])
            prob_map = {
                cls_name: round(float(row_probs[i]), 4)
                for i, cls_name in enumerate(class_labels)
            }
            stage2_results.append(
                {
                    "predicted_disease": pred_disease,
                    "disease_confidence": round(disease_conf, 4),
                    "disease_probabilities": prob_map,
                }
            )
        return stage2_results

    def predict_batch(self, records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Run hierarchical Stage 1 + Stage 2 inference using saved pipelines."""
        if not records:
            return []

        stage1_outputs = self.predict_stage1(records)
        sg_indices = [
            i
            for i, s1 in enumerate(stage1_outputs)
            if s1["genetic_disorder_classification"] == SINGLE_GENE_CLASS
        ]
        sg_records = [records[i] for i in sg_indices]
        stage2_outputs = self.predict_stage2(sg_records) if sg_records else []
        stage2_by_idx = dict(zip(sg_indices, stage2_outputs))

        results: List[Dict[str, Any]] = []
        for idx, s1 in enumerate(stage1_outputs):
            classification = s1["genetic_disorder_classification"]
            cls_conf = s1["classification_confidence"]
            cls_probs = s1["classification_probabilities"]

            if classification == SINGLE_GENE_CLASS:
                s2 = stage2_by_idx[idx]
                pred_disease = s2["predicted_disease"]
                disease_conf = s2["disease_confidence"]
                disease_probs = s2["disease_probabilities"]
                basis = DISEASE_PREDICTION_BASIS_CLASSIFIER
                disease_low_conf = disease_conf < self.confidence_threshold
            else:
                # Dataset-based mapping: Breast Cancer is the sole multifactorial subclass in genetic_disorders.csv
                pred_disease = MULTIFACTORIAL_DISEASE_LABEL
                disease_conf = 1.0
                disease_probs = {MULTIFACTORIAL_DISEASE_LABEL: 1.0}
                basis = DISEASE_PREDICTION_BASIS_DATASET_SUBCLASS
                disease_low_conf = False

            cls_low_conf = cls_conf < self.confidence_threshold
            overall_low_conf = cls_low_conf or disease_low_conf

            results.append(
                {
                    # Existing Stage 1 fields (backward compatible)
                    "predicted_disorder": classification,
                    "confidence_score": cls_conf,
                    "low_confidence": overall_low_conf,
                    "confidence_threshold": self.confidence_threshold,
                    "class_probabilities": cls_probs,
                    "model_name": self.best_model_name,
                    "model_version": self.model_version,
                    # Hierarchical fields
                    "genetic_disorder_classification": classification,
                    "predicted_disease": pred_disease,
                    "classification_confidence": cls_conf,
                    "disease_confidence": disease_conf,
                    "classification_probabilities": cls_probs,
                    "disease_probabilities": disease_probs,
                    "disease_model_name": self.disease_best_model_name,
                    "disease_model_version": self.disease_model_version,
                    "disease_prediction_basis": basis,
                }
            )
        return results

    def predict_single(self, features: Dict[str, Any]) -> Dict[str, Any]:
        """Run hierarchical model inference for a single patient record."""
        return self.predict_batch([features])[0]
