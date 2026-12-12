"""SHAP-only explainability module for AGDPM two-stage hierarchical models.

Supports:
- LogisticRegression / linear models -> shap.LinearExplainer
- RandomForest / DecisionTree / XGBoost / binary GradientBoosting -> shap.TreeExplainer
- TensorFlow / Keras ANN -> shap.GradientExplainer
- Fallback for unsupported estimators (e.g. multiclass GradientBoosting) -> shap.KernelExplainer
"""

from collections import OrderedDict
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .config import (
    CLASS_NAMES,
    DISEASE_PREDICTION_BASIS_CLASSIFIER,
    INDEX_TO_LABEL,
    LABEL_TO_INDEX,
    SINGLE_GENE_CLASS,
)
from .data_ingestion import FEATURE_COLUMNS


FEATURE_DISPLAY_LABELS: Dict[str, str] = {
    "Age": "Age",
    "Gender": "Gender",
    "Family_History": "Family History",
    "Hemoglobin": "Hemoglobin",
    "Fetal_Hemoglobin": "Fetal Hemoglobin",
    "RDW_CV": "RDW-CV",
    "Serum_Ferritin": "Serum Ferritin",
    "BRCA1_Expression": "BRCA1 Expression",
    "p53_Mutation": "p53 Mutation",
    "Sweat_Chloride": "Sweat Chloride",
    "Sickled_RBC_Percent": "Sickled RBC %",
    "IL6_Level": "IL-6 Level",
}


def get_transformed_feature_names(preprocessor: Any) -> List[str]:
    """Return exact feature names in the transformed order expected by the trained estimator."""
    if hasattr(preprocessor, "get_feature_names_out"):
        return [str(name) for name in preprocessor.get_feature_names_out()]
    return list(FEATURE_COLUMNS)


def build_shap_explainer(
    estimator: Any,
    background_transformed: np.ndarray,
    framework: str = "scikit-learn",
) -> Tuple[Any, str, str]:
    """Select and construct the most appropriate SHAP explainer for the given trained estimator.

    Returns (explainer, explainer_name, unit_label).
    """
    if framework == "tensorflow-keras":
        bg = background_transformed[: min(len(background_transformed), 100)]
        return shap.GradientExplainer(estimator, bg), "GradientExplainer", "probability"

    if isinstance(estimator, LogisticRegression):
        bg = background_transformed[: min(len(background_transformed), 100)]
        masker = shap.maskers.Independent(bg, max_samples=len(bg))
        return shap.LinearExplainer(estimator, masker), "LinearExplainer", "log_odds"

    if isinstance(estimator, (RandomForestClassifier, DecisionTreeClassifier, XGBClassifier)):
        return shap.TreeExplainer(estimator), "TreeExplainer", "probability"

    if isinstance(estimator, GradientBoostingClassifier):
        n_classes = getattr(estimator, "n_classes_", 2)
        if n_classes == 2:
            return shap.TreeExplainer(estimator), "TreeExplainer", "log_odds"
        # Multiclass GradientBoostingClassifier is not supported by TreeExplainer in SHAP
        bg = shap.kmeans(background_transformed, min(25, len(background_transformed)))
        return shap.KernelExplainer(estimator.predict_proba, bg), "KernelExplainer", "probability"

    bg = shap.kmeans(background_transformed, min(25, len(background_transformed)))
    predict_fn = estimator.predict_proba if hasattr(estimator, "predict_proba") else estimator.predict
    return shap.KernelExplainer(predict_fn, bg), "KernelExplainer", "probability"


def _normalize_shap_array(raw_shap: Any, n_samples: int, n_features: int) -> np.ndarray:
    """Normalize SHAP output across SHAP versions into shape (n_samples, n_features, n_outputs)."""
    if isinstance(raw_shap, list):
        stacked = np.stack([np.asarray(arr) for arr in raw_shap], axis=-1)
        return stacked
    arr = np.asarray(raw_shap)
    if arr.ndim == 2:
        return arr[:, :, np.newaxis]
    if arr.ndim == 3 and arr.shape == (n_samples, n_features, arr.shape[2]):
        return arr
    raise ValueError(f"Unexpected SHAP values shape {arr.shape} for ({n_samples}, {n_features}).")


def _extract_expected_value_scalar(expected_value: Any, class_pos: int, flip_binary: bool = False) -> float:
    if expected_value is None:
        return 0.0
    if isinstance(expected_value, (list, tuple, np.ndarray)):
        flat = np.asarray(expected_value).ravel()
        if len(flat) == 1:
            val = float(flat[0])
            return -val if flip_binary else val
        return float(flat[class_pos])
    val = float(expected_value)
    return -val if flip_binary else val


def compute_global_shap_importance(
    estimator: Any,
    preprocessor: Any,
    background_df: pd.DataFrame,
    framework: str = "scikit-learn",
) -> Dict[str, Any]:
    """Compute global mean(|SHAP|) feature importance using the exact preprocessor and feature order."""
    X_trans = preprocessor.transform(background_df[FEATURE_COLUMNS])
    feature_names = get_transformed_feature_names(preprocessor)
    explainer, explainer_name, unit = build_shap_explainer(estimator, X_trans, framework=framework)

    raw_vals = explainer.shap_values(X_trans)
    norm_vals = _normalize_shap_array(raw_vals, len(X_trans), len(feature_names))
    # Mean absolute SHAP across samples and outputs gives global magnitude per feature
    mean_abs = np.mean(np.abs(norm_vals), axis=(0, 2))
    total = float(np.sum(mean_abs)) or 1.0

    ranked = []
    for idx, feat in enumerate(feature_names):
        score = float(mean_abs[idx])
        ranked.append(
            {
                "feature": feat,
                "label": FEATURE_DISPLAY_LABELS.get(feat, feat),
                "mean_abs_shap": round(score, 6),
                "importance_percent": round((score / total) * 100.0, 2),
            }
        )
    ranked.sort(key=lambda item: item["mean_abs_shap"], reverse=True)

    return {
        "explainer_type": explainer_name,
        "unit": unit,
        "sample_size": int(len(X_trans)),
        "feature_order": feature_names,
        "features": ranked,
    }


def _format_single_explanation(
    stage_label: str,
    explainer_name: str,
    model_name: str,
    explained_class: str,
    base_value: float,
    unit: str,
    feature_names: List[str],
    raw_row: Dict[str, Any],
    shap_vector: np.ndarray,
) -> Dict[str, Any]:
    contributions = []
    for idx, feat in enumerate(feature_names):
        s_val = float(shap_vector[idx])
        raw_v = raw_row[feat]
        contributions.append(
            {
                "feature": feat,
                "label": FEATURE_DISPLAY_LABELS.get(feat, feat),
                "raw_value": float(raw_v) if isinstance(raw_v, (np.floating, float)) else int(raw_v)
                if isinstance(raw_v, (np.integer, int))
                else raw_v,
                "shap_value": round(s_val, 6),
                "abs_shap": round(abs(s_val), 6),
                "direction": "positive" if s_val >= 0 else "negative",
            }
        )
    contributions.sort(key=lambda item: item["abs_shap"], reverse=True)

    return {
        "stage": stage_label,
        "explainer_type": explainer_name,
        "model_name": model_name,
        "explained_class": explained_class,
        "base_value": round(float(base_value), 6),
        "unit": unit,
        "features": contributions,
    }


class ShapExplainerService:
    """Loads saved stage explainers & background sets once and explains Stage 1 & Stage 2 predictions."""

    def __init__(
        self,
        artifacts_dir: Path | str,
        pipeline: Any,
        cache_size: int = 256,
    ):
        self.artifacts_dir = Path(artifacts_dir)
        self.pipeline = pipeline
        self._cache: OrderedDict[str, Dict[str, Any]] = OrderedDict()
        self._cache_size = cache_size

        # Extract Stage 1 estimator & preprocessor
        if pipeline._sklearn_pipeline is not None:
            self._s1_preprocessor = pipeline._sklearn_pipeline.named_steps["preprocessor"]
            self._s1_estimator = pipeline._sklearn_pipeline.named_steps["classifier"]
        else:
            self._s1_preprocessor = pipeline._ann_preprocessor
            self._s1_estimator = pipeline._keras_model

        # Extract Stage 2 estimator & preprocessor
        if pipeline._disease_sklearn_pipeline is not None:
            self._s2_preprocessor = pipeline._disease_sklearn_pipeline.named_steps["preprocessor"]
            self._s2_estimator = pipeline._disease_sklearn_pipeline.named_steps["classifier"]
        else:
            self._s2_preprocessor = pipeline._disease_ann_preprocessor
            self._s2_estimator = pipeline._disease_keras_model

        self._s1_feature_names = get_transformed_feature_names(self._s1_preprocessor)
        self._s2_feature_names = get_transformed_feature_names(self._s2_preprocessor)

        s1_bg_df = self._load_background("shap_background.joblib", stage="Stage 1")
        s2_bg_df = self._load_background("disease_shap_background.joblib", stage="Stage 2")

        s1_bg_trans = self._s1_preprocessor.transform(s1_bg_df[FEATURE_COLUMNS])
        s2_bg_trans = self._s2_preprocessor.transform(s2_bg_df[FEATURE_COLUMNS])

        self._s1_explainer, self._s1_explainer_name, self._s1_unit = build_shap_explainer(
            self._s1_estimator, s1_bg_trans, framework=pipeline.best_framework
        )
        self._s2_explainer, self._s2_explainer_name, self._s2_unit = build_shap_explainer(
            self._s2_estimator, s2_bg_trans, framework=pipeline.disease_framework
        )

        # Load precomputed global feature importance if saved; otherwise compute once and persist
        global_path = self.artifacts_dir / "shap_global_importance.json"
        if global_path.exists():
            with open(global_path, "r", encoding="utf-8") as f:
                self.global_importance: Dict[str, Any] = json.load(f)
        else:
            self.global_importance = {
                "stage1": compute_global_shap_importance(
                    self._s1_estimator,
                    self._s1_preprocessor,
                    s1_bg_df,
                    framework=pipeline.best_framework,
                ),
                "stage2": compute_global_shap_importance(
                    self._s2_estimator,
                    self._s2_preprocessor,
                    s2_bg_df,
                    framework=pipeline.disease_framework,
                ),
            }

    def _load_background(self, filename: str, stage: str) -> pd.DataFrame:
        bg_path = self.artifacts_dir / filename
        if bg_path.exists():
            loaded = joblib.load(bg_path)
            if isinstance(loaded, pd.DataFrame):
                return loaded[FEATURE_COLUMNS].copy()
            return pd.DataFrame(loaded, columns=FEATURE_COLUMNS)
        raise FileNotFoundError(
            f"{stage} SHAP background dataset not found at {bg_path}. Generate SHAP artifacts first."
        )

    def _cache_key(self, features: Dict[str, Any]) -> str:
        canonical = tuple((col, features[col]) for col in FEATURE_COLUMNS)
        return f"{self.pipeline.model_version}:{self.pipeline.disease_model_version}:{canonical}"

    def explain_batch(
        self,
        records: List[Dict[str, Any]],
        predictions: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Explain Stage 1 (always) and Stage 2 (only when Stage 2 classifier executed)."""
        if not records:
            return []

        results: List[Optional[Dict[str, Any]]] = [None] * len(records)
        uncached_indices: List[int] = []

        for idx, rec in enumerate(records):
            key = self._cache_key(rec)
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                results[idx] = cached
            else:
                uncached_indices.append(idx)

        if not uncached_indices:
            return [r for r in results if r is not None]

        df_uncached = self.pipeline._prepare_dataframe([records[i] for i in uncached_indices])
        X1_trans = self._s1_preprocessor.transform(df_uncached)
        raw_s1 = self._s1_explainer.shap_values(X1_trans)
        s1_arr = _normalize_shap_array(raw_s1, len(uncached_indices), len(self._s1_feature_names))
        s1_expected = getattr(self._s1_explainer, "expected_value", None)

        # Stage 2 runs ONLY for records where Stage 2 classifier actually ran
        s2_local_positions = [
            pos
            for pos, orig_idx in enumerate(uncached_indices)
            if predictions[orig_idx]["genetic_disorder_classification"] == SINGLE_GENE_CLASS
            and predictions[orig_idx].get("disease_prediction_basis") == DISEASE_PREDICTION_BASIS_CLASSIFIER
        ]

        s2_arr = None
        s2_expected = None
        s2_class_labels: List[str] = []
        if s2_local_positions:
            df_s2 = df_uncached.iloc[s2_local_positions]
            X2_trans = self._s2_preprocessor.transform(df_s2)
            raw_s2 = self._s2_explainer.shap_values(X2_trans)
            s2_arr = _normalize_shap_array(raw_s2, len(s2_local_positions), len(self._s2_feature_names))
            s2_expected = getattr(self._s2_explainer, "expected_value", None)
            if self.pipeline._disease_sklearn_pipeline is not None:
                raw_cls = getattr(
                    self.pipeline._disease_sklearn_pipeline,
                    "classes_",
                    np.arange(len(self.pipeline._disease_label_encoder.classes_)),
                )
                s2_class_labels = [
                    str(c) for c in self.pipeline._disease_label_encoder.inverse_transform(raw_cls)
                ]
            else:
                s2_class_labels = [str(c) for c in self.pipeline._disease_label_encoder.classes_]

        s2_pos_lookup = {local_pos: s2_idx for s2_idx, local_pos in enumerate(s2_local_positions)}

        for local_pos, orig_idx in enumerate(uncached_indices):
            pred = predictions[orig_idx]
            raw_row = records[orig_idx]
            s1_label = pred["genetic_disorder_classification"]
            s1_idx = LABEL_TO_INDEX[s1_label]

            if s1_arr.shape[2] == 1:
                # Single-output binary log-odds / sigmoid explanation (positive = class 1 Single gene)
                flip = s1_idx == 0
                s1_vec = -s1_arr[local_pos, :, 0] if flip else s1_arr[local_pos, :, 0]
                s1_base = _extract_expected_value_scalar(s1_expected, 0, flip_binary=flip)
            else:
                # Multi-output binary explanation (column 0 = class 0, column 1 = class 1)
                raw_cls = getattr(self._s1_estimator, "classes_", [0, 1])
                cls_pos = list(raw_cls).index(s1_idx)
                s1_vec = s1_arr[local_pos, :, cls_pos]
                s1_base = _extract_expected_value_scalar(s1_expected, cls_pos)

            stage1_exp = _format_single_explanation(
                stage_label="Stage 1 - Genetic Disorder Classification",
                explainer_name=self._s1_explainer_name,
                model_name=self.pipeline.best_model_name,
                explained_class=s1_label,
                base_value=s1_base,
                unit=self._s1_unit,
                feature_names=self._s1_feature_names,
                raw_row=raw_row,
                shap_vector=s1_vec,
            )

            stage2_exp = None
            if local_pos in s2_pos_lookup and s2_arr is not None:
                s2_i = s2_pos_lookup[local_pos]
                pred_disease = pred["predicted_disease"]
                cls_pos = s2_class_labels.index(pred_disease)
                s2_vec = s2_arr[s2_i, :, cls_pos]
                s2_base = _extract_expected_value_scalar(s2_expected, cls_pos)
                stage2_exp = _format_single_explanation(
                    stage_label="Stage 2 - Specific Disease Classification",
                    explainer_name=self._s2_explainer_name,
                    model_name=self.pipeline.disease_best_model_name,
                    explained_class=pred_disease,
                    base_value=s2_base,
                    unit=self._s2_unit,
                    feature_names=self._s2_feature_names,
                    raw_row=raw_row,
                    shap_vector=s2_vec,
                )

            bundle = {
                "stage1": stage1_exp,
                "stage2": stage2_exp,
            }
            key = self._cache_key(raw_row)
            self._cache[key] = bundle
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            results[orig_idx] = bundle

        return [r for r in results if r is not None]

    def explain_single(self, features: Dict[str, Any], prediction: Dict[str, Any]) -> Dict[str, Any]:
        return self.explain_batch([features], [prediction])[0]


def save_stage_shap_artifacts(
    artifacts_dir: Path,
    stage_key: str,
    background_filename: str,
    X_train_df: pd.DataFrame,
    y_train: np.ndarray,
    estimator: Any,
    preprocessor: Any,
    framework: str = "scikit-learn",
    max_background: int = 100,
) -> Dict[str, Any]:
    """Save a stratified training background sample and update global SHAP importance JSON."""
    from sklearn.model_selection import train_test_split

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    if len(X_train_df) > max_background:
        bg_df, _, _, _ = train_test_split(
            X_train_df[FEATURE_COLUMNS],
            y_train,
            train_size=max_background,
            stratify=y_train,
            random_state=42,
        )
    else:
        bg_df = X_train_df[FEATURE_COLUMNS].copy()

    bg_df = bg_df.reset_index(drop=True)
    joblib.dump(bg_df, artifacts_dir / background_filename)

    global_summary = compute_global_shap_importance(
        estimator=estimator,
        preprocessor=preprocessor,
        background_df=bg_df,
        framework=framework,
    )

    global_path = artifacts_dir / "shap_global_importance.json"
    existing: Dict[str, Any] = {}
    if global_path.exists():
        with open(global_path, "r", encoding="utf-8") as f:
            existing = json.load(f)
    existing[stage_key] = global_summary
    with open(global_path, "w", encoding="utf-8") as f:
        json.dump(existing, f, indent=2)
    return global_summary
