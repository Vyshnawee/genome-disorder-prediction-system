"""End-to-end AGDPM training script: ingestion, validation, CV tuning, evaluation, serialization."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import joblib
import numpy as np
from sklearn.model_selection import train_test_split

# Ensure ml/ is importable and Keras uses a workspace-local cache directory
ML_ROOT = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_HOME", str(ML_ROOT / ".keras"))
(ML_ROOT / ".keras").mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ML_ROOT))

from src.data_ingestion import FEATURE_COLUMNS, TARGET_COLUMN, load_raw_dataset, split_features_and_target
from src.data_validation import validate_dataset
from src.model_evaluation import evaluate_predictions, save_evaluation_plots, select_best_model
from src.model_trainer import RANDOM_STATE, train_ann_model, train_classical_models
from src.preprocessing import CLASS_NAMES, LABEL_TO_INDEX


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

    all_metrics = []
    for name, bundle in classical_results.items():
        pipe = bundle["model"]
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = pipe.predict(X_test)
        metrics = evaluate_predictions(
            model_name=name,
            y_true=y_test,
            y_pred=y_pred,
            y_prob_pos=y_prob,
            cv_macro_f1=bundle["cv_macro_f1"],
            best_params=bundle["best_params"],
            framework=bundle["framework"],
        )
        all_metrics.append(metrics)
        print(
            f"  - {name:20s} | Acc={metrics['accuracy']:.4f} | "
            f"Macro-F1={metrics['macro_f1']:.4f} | ROC-AUC={metrics['roc_auc']:.4f}"
        )

    print("[AGDPM ML] Training & cross-validating TensorFlow/Keras ANN...")
    ann_model, ann_preprocessor, ann_info = train_ann_model(X_train, y_train, cv_splits=5)
    X_test_ann = ann_preprocessor.transform(X_test)
    ann_prob = ann_model.predict(X_test_ann, verbose=0).ravel()
    ann_pred = (ann_prob >= 0.5).astype(int)
    ann_metrics = evaluate_predictions(
        model_name="Artificial Neural Network (ANN)",
        y_true=y_test,
        y_pred=ann_pred,
        y_prob_pos=ann_prob,
        cv_macro_f1=ann_info["cv_macro_f1"],
        best_params=ann_info["best_params"],
        framework=ann_info["framework"],
    )
    all_metrics.append(ann_metrics)
    print(
        f"  - {'ANN (Keras)':20s} | Acc={ann_metrics['accuracy']:.4f} | "
        f"Macro-F1={ann_metrics['macro_f1']:.4f} | ROC-AUC={ann_metrics['roc_auc']:.4f}"
    )

    best_metrics = select_best_model(all_metrics)
    best_name = best_metrics["model_name"]
    print(f"\n[AGDPM ML] Selected Best Model: {best_name} (Macro-F1={best_metrics['macro_f1']:.4f})")

    # Always serialize the ANN + its preprocessor, and serialize best classical/overall pipeline
    ann_model.save(artifacts_dir / "ann_model.keras")
    joblib.dump(ann_preprocessor, artifacts_dir / "ann_preprocessor.joblib")

    if best_name == "Artificial Neural Network (ANN)":
        # Also save best classical model for reference
        best_classical = select_best_model([m for m in all_metrics if m["framework"] != "tensorflow-keras"])
        joblib.dump(
            classical_results[best_classical["model_name"]]["model"],
            artifacts_dir / "best_classical_model.joblib",
        )
        joblib.dump(ann_preprocessor, artifacts_dir / "preprocessor.joblib")
    else:
        best_pipeline = classical_results[best_name]["model"]
        joblib.dump(best_pipeline, artifacts_dir / "best_model.joblib")
        joblib.dump(best_pipeline.named_steps["preprocessor"], artifacts_dir / "preprocessor.joblib")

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

    with open(artifacts_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with open(reports_dir / "model_comparison.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    with open(reports_dir / "evaluation_report.txt", "w", encoding="utf-8") as f:
        f.write(f"AGDPM Model Evaluation Report ({training_date})\n")
        f.write("=" * 64 + "\n")
        f.write(f"Best Model: {best_name}\n\n")
        for m in all_metrics:
            f.write(f"--- {m['model_name']} ({m['framework']}) ---\n")
            f.write(
                f"Accuracy: {m['accuracy']:.4f} | Precision(W): {m['precision']:.4f} | "
                f"Recall(W): {m['recall']:.4f} | F1(W): {m['weighted_f1']:.4f} | "
                f"Macro-F1: {m['macro_f1']:.4f} | ROC-AUC: {m['roc_auc']:.4f} | "
                f"CV Macro-F1: {m['cv_macro_f1']:.4f}\n"
            )
            f.write(m["classification_report_text"] + "\n")

    save_evaluation_plots(all_metrics, best_metrics, reports_dir)
    print(f"[AGDPM ML] Artifacts saved to {artifacts_dir}")
    print(f"[AGDPM ML] Reports saved to {reports_dir}")


if __name__ == "__main__":
    main()
