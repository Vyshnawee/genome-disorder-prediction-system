"""End-to-end Stage 1 AGDPM training script: ingestion, validation, CV tuning, evaluation, serialization."""

from datetime import datetime, timezone
import importlib.util
import json
import os
from pathlib import Path
import sys
from sklearn.model_selection import train_test_split

# Ensure ml/ is importable and Keras uses a workspace-local cache directory
ML_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(ML_ROOT / ".keras"))
(ML_ROOT / ".keras").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ML_ROOT))

from src.config import CLASS_NAMES, LABEL_TO_INDEX, TARGET_COLUMN  # noqa: E402
from src.data_ingestion import FEATURE_COLUMNS, load_raw_dataset, split_features_and_target  # noqa: E402
from src.data_validation import validate_dataset  # noqa: E402
from src.model_evaluation import (  # noqa: E402
    evaluate_ann_bundle,
    evaluate_classical_models_loop,
    save_evaluation_plots,
    save_stage_artifacts,
    select_best_model,
    write_stage_metadata_and_reports,
)
from src.model_trainer import RANDOM_STATE, train_ann_model, train_classical_models  # noqa: E402
from src.shap_explainer import save_stage_shap_artifacts  # noqa: E402


MODEL_VERSION = "1.0.0"
CONFIDENCE_THRESHOLD = 0.80


def main() -> None:
    data_path = ML_ROOT / "data" / "genetic_disorders.csv"
    artifacts_dir = ML_ROOT / "artifacts"
    reports_dir = ML_ROOT / "reports"
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    print(f"[AGDPM ML] Loading dataset from {data_path}...")
    df = load_raw_dataset(data_path)

    print("[AGDPM ML] Validating dataset schema and leakage exclusions...")
    eda_summary = validate_dataset(df)
    with open(reports_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(eda_summary, f, indent=2)

    X, y_str = split_features_and_target(df)
    y = y_str.map(LABEL_TO_INDEX).to_numpy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(f"[AGDPM ML] Stratified split complete: train={len(X_train)}, test={len(X_test)}")

    print("[AGDPM ML] Training & tuning 5 classical ML models (5-fold Stratified CV)...")
    classical_results = train_classical_models(X_train, y_train, cv_splits=5)
    all_metrics = evaluate_classical_models_loop(
        classical_results=classical_results,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
    )

    ann_model = None
    ann_preprocessor = None
    if importlib.util.find_spec("tensorflow") is not None:
        print("[AGDPM ML] Training & cross-validating TensorFlow/Keras ANN...")
        ann_model, ann_preprocessor, ann_info = train_ann_model(X_train, y_train, cv_splits=5)
        ann_metrics = evaluate_ann_bundle(
            ann_model=ann_model,
            ann_preprocessor=ann_preprocessor,
            ann_info=ann_info,
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
        )
        all_metrics.append(ann_metrics)
    else:
        print("[AGDPM ML] TensorFlow not found in this Python env; skipping Keras ANN training.")

    best_metrics = select_best_model(all_metrics)
    best_name = best_metrics["model_name"]
    print(
        f"\n[AGDPM ML] Selected Best Model (by CV Macro-F1): {best_name} "
        f"(CV-F1={best_metrics['cv_macro_f1']:.4f}, Test Macro-F1={best_metrics['macro_f1']:.4f})"
    )

    save_stage_artifacts(
        artifacts_dir=artifacts_dir,
        prefix="",
        best_name=best_name,
        all_metrics=all_metrics,
        classical_results=classical_results,
        ann_model=ann_model,
        ann_preprocessor=ann_preprocessor,
    )
    if best_name == "Artificial Neural Network (ANN)" and ann_model is not None:
        s1_est, s1_prep = ann_model, ann_preprocessor
    else:
        s1_pipe = classical_results[best_name]["model"]
        s1_est, s1_prep = s1_pipe.named_steps["classifier"], s1_pipe.named_steps["preprocessor"]
    save_stage_shap_artifacts(
        artifacts_dir=artifacts_dir,
        stage_key="stage1",
        background_filename="shap_background.joblib",
        X_train_df=X_train,
        y_train=y_train,
        estimator=s1_est,
        preprocessor=s1_prep,
        framework=best_metrics["framework"],
    )

    training_date = datetime.now(timezone.utc).isoformat()
    metadata = {
        "project": "Advanced Genetic Disorder Prediction Model Empowered with Deep Learning (AGDPM)",
        "model_version": MODEL_VERSION,
        "training_date": training_date,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "dataset_size": eda_summary["total_records"],
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "target_column": TARGET_COLUMN,
        "class_names": CLASS_NAMES,
        "class_distribution": eda_summary["class_distribution"],
        "excluded_leakage_columns": eda_summary["excluded_leakage_columns"],
        "feature_columns": FEATURE_COLUMNS,
        "feature_statistics": eda_summary["feature_statistics"],
        "best_model": best_metrics,
        "models": all_metrics,
    }

    write_stage_metadata_and_reports(
        artifacts_dir=artifacts_dir,
        reports_dir=reports_dir,
        metadata=metadata,
        all_metrics=all_metrics,
        metadata_filename="model_metadata.json",
        comparison_filename="model_comparison.json",
        report_filename="evaluation_report.txt",
        report_header=f"AGDPM Model Evaluation Report ({training_date})",
    )
    save_evaluation_plots(all_metrics, best_metrics, reports_dir)
    print(f"[AGDPM ML] Artifacts saved to {artifacts_dir}")
    print(f"[AGDPM ML] Reports saved to {reports_dir}")


if __name__ == "__main__":
    main()
