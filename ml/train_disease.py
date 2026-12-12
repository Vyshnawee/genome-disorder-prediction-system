"""Stage 2 AGDPM training script: single-gene disease subclass classification + hierarchical evaluation."""

from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, List
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

ML_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(ML_ROOT / ".keras"))
(ML_ROOT / ".keras").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ML_ROOT))

from src.config import (  # noqa: E402
    DISEASE_CODE_TO_LABEL,
    DISEASE_TARGET_COLUMN,
    INDEX_TO_LABEL,
    LABEL_TO_INDEX,
    MULTIFACTORIAL_CLASS,
    MULTIFACTORIAL_DISEASE_LABEL,
    SINGLE_GENE_CLASS,
    TARGET_COLUMN,
)
from src.data_ingestion import FEATURE_COLUMNS, load_raw_dataset  # noqa: E402
from src.data_validation import validate_disease_dataset  # noqa: E402
from src.model_evaluation import (  # noqa: E402
    evaluate_ann_bundle,
    evaluate_classical_models_loop,
    save_disease_evaluation_plots,
    save_stage_artifacts,
    select_best_model,
    write_stage_metadata_and_reports,
)
from src.model_trainer import (  # noqa: E402
    RANDOM_STATE,
    train_disease_ann_model,
    train_disease_classical_models,
)
from src.shap_explainer import save_stage_shap_artifacts  # noqa: E402


MODEL_VERSION = "1.0.0"
CONFIDENCE_THRESHOLD = 0.80


def _evaluate_end_to_end_hierarchical(
    artifacts_dir: Path,
    df_test_all: pd.DataFrame,
    best_name: str,
    classical_results: Dict[str, Dict[str, Any]],
    label_encoder: LabelEncoder,
    ann_model: Any,
    ann_preprocessor: Any,
) -> Dict[str, Any]:
    """Evaluate complete Stage 1 -> Stage 2 hierarchical workflow on held-out test records."""
    stage1_path = artifacts_dir / "best_model.joblib"
    if not stage1_path.exists():
        return {}

    stage1_pipe = joblib.load(stage1_path)
    X_test_all = df_test_all[FEATURE_COLUMNS].copy()
    y_test_disease_true = df_test_all[DISEASE_TARGET_COLUMN].astype(str).str.strip().tolist()

    stage1_preds = [INDEX_TO_LABEL[int(i)] for i in stage1_pipe.predict(X_test_all)]
    final_disease_preds: List[str] = []
    for idx_pos, s1_label in enumerate(stage1_preds):
        if s1_label == MULTIFACTORIAL_CLASS:
            final_disease_preds.append(MULTIFACTORIAL_DISEASE_LABEL)
        else:
            row_df = X_test_all.iloc[[idx_pos]]
            if best_name == "Artificial Neural Network (ANN)" and ann_model is not None:
                d_idx = int(np.argmax(ann_model.predict(ann_preprocessor.transform(row_df), verbose=0), axis=1)[0])
            else:
                d_idx = int(classical_results[best_name]["model"].predict(row_df)[0])
            final_disease_preds.append(str(label_encoder.inverse_transform([d_idx])[0]))

    all_disease_labels = sorted(list(set(y_test_disease_true)))
    h_acc = round(float(accuracy_score(y_test_disease_true, final_disease_preds)), 4)
    h_macro_f1 = round(float(f1_score(y_test_disease_true, final_disease_preds, average="macro", zero_division=0)), 4)
    h_weighted_f1 = round(float(f1_score(y_test_disease_true, final_disease_preds, average="weighted", zero_division=0)), 4)
    h_cm = confusion_matrix(y_test_disease_true, final_disease_preds, labels=all_disease_labels).tolist()
    h_report = classification_report(
        y_test_disease_true,
        final_disease_preds,
        labels=all_disease_labels,
        output_dict=True,
        zero_division=0,
    )
    print(
        f"[AGDPM Hierarchical] End-to-End Test (n={len(df_test_all)}): "
        f"Acc={h_acc:.4f} | Macro-F1={h_macro_f1:.4f} | Weighted-F1={h_weighted_f1:.4f}"
    )
    return {
        "held_out_test_size": int(len(df_test_all)),
        "labels": all_disease_labels,
        "end_to_end_accuracy": h_acc,
        "end_to_end_macro_f1": h_macro_f1,
        "end_to_end_weighted_f1": h_weighted_f1,
        "confusion_matrix": h_cm,
        "classification_report": h_report,
    }


def main() -> None:
    data_path = ML_ROOT / "data" / "genetic_disorders.csv"
    artifacts_dir = ML_ROOT / "artifacts"
    reports_dir = ML_ROOT / "reports"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print(f"[AGDPM Stage 2] Loading dataset from {data_path}...")
    df = load_raw_dataset(data_path)

    print("[AGDPM Stage 2] Validating single-gene disease subset & leakage exclusions...")
    disease_eda = validate_disease_dataset(df)
    with open(reports_dir / "disease_eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(disease_eda, f, indent=2)

    # Align with Stage 1's stratified 80/20 split so Stage 2 never sees Stage 1's test records.
    y_stage1 = df[TARGET_COLUMN].astype(str).str.strip().map(LABEL_TO_INDEX)
    idx_train_all, idx_test_all = train_test_split(
        df.index,
        test_size=0.20,
        stratify=y_stage1,
        random_state=RANDOM_STATE,
    )

    df_train_all = df.loc[idx_train_all].copy()
    df_test_all = df.loc[idx_test_all].copy()

    train_sg = df_train_all[df_train_all[TARGET_COLUMN].astype(str).str.strip() == SINGLE_GENE_CLASS].copy()
    test_sg = df_test_all[df_test_all[TARGET_COLUMN].astype(str).str.strip() == SINGLE_GENE_CLASS].copy()

    X_train_sg = train_sg[FEATURE_COLUMNS].copy()
    y_train_sg_str = train_sg[DISEASE_TARGET_COLUMN].astype(str).str.strip()
    X_test_sg = test_sg[FEATURE_COLUMNS].copy()
    y_test_sg_str = test_sg[DISEASE_TARGET_COLUMN].astype(str).str.strip()

    # Fit LabelEncoder strictly on Stage 2 training labels
    label_encoder = LabelEncoder()
    y_train_sg = label_encoder.fit_transform(y_train_sg_str)
    y_test_sg = label_encoder.transform(y_test_sg_str)
    disease_classes = [str(c) for c in label_encoder.classes_]

    print(
        f"[AGDPM Stage 2] Training subset={len(X_train_sg)} | Held-out test subset={len(X_test_sg)} | "
        f"Classes={disease_classes}"
    )

    print("[AGDPM Stage 2] Training & tuning 5 classical ML models (5-fold Stratified CV)...")
    classical_results = train_disease_classical_models(X_train_sg, y_train_sg, cv_splits=5)
    all_metrics = evaluate_classical_models_loop(
        classical_results=classical_results,
        X_train=X_train_sg,
        y_train=y_train_sg,
        X_test=X_test_sg,
        y_test=y_test_sg,
        class_names=disease_classes,
    )

    ann_model = None
    ann_preprocessor = None
    if importlib.util.find_spec("tensorflow") is not None:
        print("[AGDPM Stage 2] Training & cross-validating multi-class TensorFlow/Keras ANN...")
        ann_model, ann_preprocessor, ann_info = train_disease_ann_model(
            X_train_sg, y_train_sg, num_classes=len(disease_classes), cv_splits=5
        )
        ann_metrics = evaluate_ann_bundle(
            ann_model=ann_model,
            ann_preprocessor=ann_preprocessor,
            ann_info=ann_info,
            X_train=X_train_sg,
            y_train=y_train_sg,
            X_test=X_test_sg,
            y_test=y_test_sg,
            class_names=disease_classes,
        )
        all_metrics.append(ann_metrics)
    else:
        print("[AGDPM Stage 2] TensorFlow not found in this Python env; skipping Keras ANN training.")

    best_metrics = select_best_model(all_metrics)
    best_name = best_metrics["model_name"]
    print(
        f"\n[AGDPM Stage 2] Selected Best Disease Model (by CV Macro-F1): {best_name} "
        f"(CV-F1={best_metrics['cv_macro_f1']:.4f}, Test Macro-F1={best_metrics['macro_f1']:.4f})"
    )

    # Save separate Stage 2 artifacts (never overwrite Stage 1's best_model.joblib or preprocessor.joblib)
    joblib.dump(label_encoder, artifacts_dir / "disease_label_encoder.joblib")
    best_classical = save_stage_artifacts(
        artifacts_dir=artifacts_dir,
        prefix="disease_",
        best_name=best_name,
        all_metrics=all_metrics,
        classical_results=classical_results,
        ann_model=ann_model,
        ann_preprocessor=ann_preprocessor,
    )
    if best_name == "Artificial Neural Network (ANN)" and ann_model is not None:
        s2_est, s2_prep = ann_model, ann_preprocessor
    else:
        s2_pipe = classical_results[best_name]["model"]
        s2_est, s2_prep = s2_pipe.named_steps["classifier"], s2_pipe.named_steps["preprocessor"]
    save_stage_shap_artifacts(
        artifacts_dir=artifacts_dir,
        stage_key="stage2",
        background_filename="disease_shap_background.joblib",
        X_train_df=X_train_sg,
        y_train=y_train_sg,
        estimator=s2_est,
        preprocessor=s2_prep,
        framework=best_metrics["framework"],
    )

    hierarchical_eval = _evaluate_end_to_end_hierarchical(
        artifacts_dir=artifacts_dir,
        df_test_all=df_test_all,
        best_name=best_name,
        classical_results=classical_results,
        label_encoder=label_encoder,
        ann_model=ann_model,
        ann_preprocessor=ann_preprocessor,
    )

    training_date = datetime.now(timezone.utc).isoformat()
    metadata = {
        "project": "Advanced Genetic Disorder Prediction Model Empowered with Deep Learning (AGDPM)",
        "stage": "Stage 2 - Single-Gene Disease Subclass Classification",
        "model_version": MODEL_VERSION,
        "training_date": training_date,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "parent_classification": SINGLE_GENE_CLASS,
        "multifactorial_fallback_label": MULTIFACTORIAL_DISEASE_LABEL,
        "dataset_size": disease_eda["total_single_gene_records"],
        "full_dataset_size": int(len(df)),
        "train_size": int(len(X_train_sg)),
        "test_size": int(len(X_test_sg)),
        "target_column": DISEASE_TARGET_COLUMN,
        "disease_code_mapping": {str(k): v for k, v in DISEASE_CODE_TO_LABEL.items()},
        "class_names": disease_classes,
        "class_distribution": disease_eda["class_distribution"],
        "imbalance_ratio": disease_eda["imbalance_ratio"],
        "is_balanced": disease_eda["is_balanced"],
        "excluded_leakage_columns": disease_eda["excluded_leakage_columns"],
        "feature_columns": FEATURE_COLUMNS,
        "best_model": best_metrics,
        "best_classical_model": best_classical,
        "models": all_metrics,
        "hierarchical_evaluation": hierarchical_eval,
    }

    extra_footer = []
    if hierarchical_eval:
        extra_footer = [
            f"=== Complete End-to-End Hierarchical Evaluation (n={hierarchical_eval['held_out_test_size']} held-out test records) ===",
            f"End-to-End Accuracy: {hierarchical_eval['end_to_end_accuracy']:.4f} | "
            f"Macro-F1: {hierarchical_eval['end_to_end_macro_f1']:.4f} | "
            f"Weighted-F1: {hierarchical_eval['end_to_end_weighted_f1']:.4f}",
        ]

    write_stage_metadata_and_reports(
        artifacts_dir=artifacts_dir,
        reports_dir=reports_dir,
        metadata=metadata,
        all_metrics=all_metrics,
        metadata_filename="disease_model_metadata.json",
        comparison_filename="disease_model_comparison.json",
        report_filename="disease_evaluation_report.txt",
        report_header=f"AGDPM Stage 2 Disease Classification Report ({training_date})",
        extra_header_lines=[
            f"Train Subset: {len(X_train_sg)} single-gene records | Test Subset: {len(X_test_sg)}",
            f"Class Balance Ratio: {disease_eda['imbalance_ratio']} (Balanced={disease_eda['is_balanced']})",
        ],
        extra_footer_lines=extra_footer,
    )
    save_disease_evaluation_plots(all_metrics, best_metrics, disease_classes, reports_dir)
    print(f"[AGDPM Stage 2] Artifacts saved to {artifacts_dir}")
    print(f"[AGDPM Stage 2] Reports saved to {reports_dir}")


if __name__ == "__main__":
    main()
