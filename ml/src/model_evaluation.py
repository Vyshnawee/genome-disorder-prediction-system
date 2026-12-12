"""Model evaluation, plot generation, artifact persistence, and model selection for AGDPM."""

from pathlib import Path
from typing import Any, Dict, List, Optional
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .config import CLASS_NAMES, CLASS_SHORT_LABELS


def _compute_roc_auc(
    y_true: np.ndarray,
    y_scores: Optional[np.ndarray],
    multiclass: bool = False,
) -> Optional[float]:
    """Compute ROC-AUC when valid; return None if unavailable instead of silently defaulting to 0."""
    if y_scores is None:
        return None
    try:
        if multiclass:
            score = roc_auc_score(y_true, y_scores, multi_class="ovr", average="weighted")
        else:
            score = roc_auc_score(y_true, y_scores)
        if np.isnan(score):
            return None
        return round(float(score), 4)
    except ValueError:
        return None


def _compute_classification_metrics(
    model_name: str,
    class_names: List[str],
    labels: List[int],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    roc_auc: Optional[float],
    cv_macro_f1: float,
    best_params: Dict[str, Any],
    framework: str,
    y_train_true: Optional[np.ndarray] = None,
    y_train_pred: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute common binary or multi-class classification metrics and overfitting checks."""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        zero_division=0,
    )

    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    result: Dict[str, Any] = {
        "model_name": model_name,
        "framework": framework,
        "accuracy": round(acc, 4),
        "precision": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "f1_score": round(weighted_f1, 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "roc_auc": roc_auc,
        "cv_macro_f1": round(float(cv_macro_f1), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "best_params": {str(k): str(v) for k, v in best_params.items()},
    }
    if y_train_true is not None and y_train_pred is not None:
        train_acc = float(accuracy_score(y_train_true, y_train_pred))
        train_macro_f1 = float(f1_score(y_train_true, y_train_pred, average="macro", zero_division=0))
        result["train_accuracy"] = round(train_acc, 4)
        result["train_macro_f1"] = round(train_macro_f1, 4)
        result["overfitting_gap"] = round(train_macro_f1 - macro_f1, 4)
    return result


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob_pos: Optional[np.ndarray],
    cv_macro_f1: float,
    best_params: Dict[str, Any],
    framework: str,
    y_train_true: Optional[np.ndarray] = None,
    y_train_pred: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute comprehensive Stage 1 binary classification metrics for one model."""
    roc_auc = _compute_roc_auc(y_true, y_prob_pos, multiclass=False)
    return _compute_classification_metrics(
        model_name=model_name,
        class_names=CLASS_NAMES,
        labels=[0, 1],
        y_true=y_true,
        y_pred=y_pred,
        roc_auc=roc_auc,
        cv_macro_f1=cv_macro_f1,
        best_params=best_params,
        framework=framework,
        y_train_true=y_train_true,
        y_train_pred=y_train_pred,
    )


def evaluate_multiclass_predictions(
    model_name: str,
    class_names: List[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: Optional[np.ndarray],
    cv_macro_f1: float,
    best_params: Dict[str, Any],
    framework: str,
    y_train_true: Optional[np.ndarray] = None,
    y_train_pred: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Compute comprehensive multi-class metrics and overfitting checks for Stage 2 disease models."""
    labels = list(range(len(class_names)))
    roc_auc = _compute_roc_auc(y_true, y_prob, multiclass=True)
    return _compute_classification_metrics(
        model_name=model_name,
        class_names=class_names,
        labels=labels,
        y_true=y_true,
        y_pred=y_pred,
        roc_auc=roc_auc,
        cv_macro_f1=cv_macro_f1,
        best_params=best_params,
        framework=framework,
        y_train_true=y_train_true,
        y_train_pred=y_train_pred,
    )


def select_best_model(metrics_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Select best model prioritizing cross-validation Macro-F1 to avoid test-set selection leakage."""
    return max(
        metrics_list,
        key=lambda m: (
            m["cv_macro_f1"],
            m["macro_f1"],
            m["roc_auc"] if m["roc_auc"] is not None else -1.0,
            m["accuracy"],
        ),
    )


def _save_comparison_and_cm_plots(
    metrics_list: List[Dict[str, Any]],
    best_model_metrics: Dict[str, Any],
    reports_dir: Path,
    comparison_filename: str,
    cm_filename: str,
    comparison_title: str,
    roc_label: str,
    cm_labels: List[str],
    cm_xlabel: str,
    cm_ylabel: str,
    cm_title: str,
    cm_figsize: tuple[float, float],
    rotate_cm_xticks: bool = False,
) -> None:
    """Shared helper to render model comparison bar charts and best-model confusion matrix heatmap."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    reports_dir.mkdir(parents=True, exist_ok=True)

    names = [m["model_name"] for m in metrics_list]
    acc = [m["accuracy"] for m in metrics_list]
    f1_macro = [m["macro_f1"] for m in metrics_list]
    roc = [m["roc_auc"] if m["roc_auc"] is not None else 0.0 for m in metrics_list]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - width, acc, width, label="Accuracy", color="#102A43")
    ax.bar(x, f1_macro, width, label="Macro F1", color="#0D9488")
    ax.bar(x + width, roc, width, label=roc_label, color="#38BDF8")
    ax.set_ylabel("Score")
    ax.set_title(comparison_title)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1.08)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(reports_dir / comparison_filename, dpi=150)
    plt.close(fig)

    cm = np.array(best_model_metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=cm_figsize)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=cm_labels,
        yticklabels=cm_labels,
        ax=ax,
    )
    ax.set_xlabel(cm_xlabel)
    ax.set_ylabel(cm_ylabel)
    ax.set_title(cm_title)
    if rotate_cm_xticks:
        plt.xticks(rotation=20, ha="right")
        plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(reports_dir / cm_filename, dpi=150)
    plt.close(fig)


def save_evaluation_plots(
    metrics_list: List[Dict[str, Any]],
    best_model_metrics: Dict[str, Any],
    reports_dir: Path,
) -> None:
    """Save Stage 1 model comparison bar chart and best model confusion matrix plot."""
    _save_comparison_and_cm_plots(
        metrics_list=metrics_list,
        best_model_metrics=best_model_metrics,
        reports_dir=reports_dir,
        comparison_filename="model_comparison.png",
        cm_filename="best_model_confusion_matrix.png",
        comparison_title="AGDPM Model Comparison (Held-Out Test Set)",
        roc_label="ROC-AUC",
        cm_labels=CLASS_SHORT_LABELS,
        cm_xlabel="Predicted Label",
        cm_ylabel="True Label",
        cm_title=f"Confusion Matrix - {best_model_metrics['model_name']}",
        cm_figsize=(6.5, 5.5),
        rotate_cm_xticks=False,
    )


def save_disease_evaluation_plots(
    metrics_list: List[Dict[str, Any]],
    best_model_metrics: Dict[str, Any],
    class_names: List[str],
    reports_dir: Path,
) -> None:
    """Save Stage 2 model comparison chart and 4x4 confusion matrix heatmap."""
    _save_comparison_and_cm_plots(
        metrics_list=metrics_list,
        best_model_metrics=best_model_metrics,
        reports_dir=reports_dir,
        comparison_filename="disease_model_comparison.png",
        cm_filename="disease_best_model_confusion_matrix.png",
        comparison_title="AGDPM Stage 2 Disease Classification Comparison (Held-Out Single-Gene Test Set)",
        roc_label="ROC-AUC (OvR)",
        cm_labels=class_names,
        cm_xlabel="Predicted Disease Subclass",
        cm_ylabel="True Disease Subclass",
        cm_title=f"Stage 2 Confusion Matrix - {best_model_metrics['model_name']}",
        cm_figsize=(7.5, 6.0),
        rotate_cm_xticks=True,
    )


def evaluate_classical_models_loop(
    classical_results: Dict[str, Dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Shared evaluation loop for classical binary (Stage 1) or multiclass (Stage 2) models."""
    all_metrics: List[Dict[str, Any]] = []
    is_multiclass = class_names is not None
    for name, bundle in classical_results.items():
        pipe = bundle["model"]
        y_pred = pipe.predict(X_test)
        y_train_pred = pipe.predict(X_train)
        if is_multiclass:
            y_prob = pipe.predict_proba(X_test)
            metrics = evaluate_multiclass_predictions(
                model_name=name,
                class_names=class_names,
                y_true=y_test,
                y_pred=y_pred,
                y_prob=y_prob,
                cv_macro_f1=bundle["cv_macro_f1"],
                best_params=bundle["best_params"],
                framework=bundle["framework"],
                y_train_true=y_train,
                y_train_pred=y_train_pred,
            )
        else:
            y_prob_pos = pipe.predict_proba(X_test)[:, 1]
            metrics = evaluate_predictions(
                model_name=name,
                y_true=y_test,
                y_pred=y_pred,
                y_prob_pos=y_prob_pos,
                cv_macro_f1=bundle["cv_macro_f1"],
                best_params=bundle["best_params"],
                framework=bundle["framework"],
                y_train_true=y_train,
                y_train_pred=y_train_pred,
            )
        all_metrics.append(metrics)
        roc_str = f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "N/A"
        print(
            f"  - {name:20s} | Acc={metrics['accuracy']:.4f} | "
            f"Macro-F1={metrics['macro_f1']:.4f} | CV-F1={metrics['cv_macro_f1']:.4f} | "
            f"ROC-AUC={roc_str}"
        )
    return all_metrics


def evaluate_ann_bundle(
    ann_model: Any,
    ann_preprocessor: Any,
    ann_info: Dict[str, Any],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    class_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Shared evaluation helper for trained Stage 1 or Stage 2 Keras ANN models."""
    X_test_ann = ann_preprocessor.transform(X_test)
    X_train_ann = ann_preprocessor.transform(X_train)

    if class_names is not None:
        ann_prob = ann_model.predict(X_test_ann, verbose=0)
        ann_pred = np.argmax(ann_prob, axis=1)
        ann_train_pred = np.argmax(ann_model.predict(X_train_ann, verbose=0), axis=1)
        metrics = evaluate_multiclass_predictions(
            model_name="Artificial Neural Network (ANN)",
            class_names=class_names,
            y_true=y_test,
            y_pred=ann_pred,
            y_prob=ann_prob,
            cv_macro_f1=ann_info["cv_macro_f1"],
            best_params=ann_info["best_params"],
            framework=ann_info["framework"],
            y_train_true=y_train,
            y_train_pred=ann_train_pred,
        )
    else:
        ann_prob = ann_model.predict(X_test_ann, verbose=0).ravel()
        ann_pred = (ann_prob >= 0.5).astype(int)
        ann_train_pred = (ann_model.predict(X_train_ann, verbose=0).ravel() >= 0.5).astype(int)
        metrics = evaluate_predictions(
            model_name="Artificial Neural Network (ANN)",
            y_true=y_test,
            y_pred=ann_pred,
            y_prob_pos=ann_prob,
            cv_macro_f1=ann_info["cv_macro_f1"],
            best_params=ann_info["best_params"],
            framework=ann_info["framework"],
            y_train_true=y_train,
            y_train_pred=ann_train_pred,
        )

    roc_str = f"{metrics['roc_auc']:.4f}" if metrics["roc_auc"] is not None else "N/A"
    print(
        f"  - {'ANN (Keras)':20s} | Acc={metrics['accuracy']:.4f} | "
        f"Macro-F1={metrics['macro_f1']:.4f} | CV-F1={metrics['cv_macro_f1']:.4f} | "
        f"ROC-AUC={roc_str}"
    )
    return metrics


def save_stage_artifacts(
    artifacts_dir: Path,
    prefix: str,
    best_name: str,
    all_metrics: List[Dict[str, Any]],
    classical_results: Dict[str, Dict[str, Any]],
    ann_model: Any,
    ann_preprocessor: Any,
) -> Dict[str, Any]:
    """Serialize ANN (if trained), best classical pipeline, and overall best stage artifacts."""
    if ann_model is not None and ann_preprocessor is not None:
        ann_model.save(artifacts_dir / f"{prefix}ann_model.keras")
        joblib.dump(ann_preprocessor, artifacts_dir / f"{prefix}ann_preprocessor.joblib")

    best_classical = select_best_model([m for m in all_metrics if m["framework"] != "tensorflow-keras"])
    best_classical_pipe = classical_results[best_classical["model_name"]]["model"]
    joblib.dump(best_classical_pipe, artifacts_dir / f"{prefix}best_classical_model.joblib")

    if best_name == "Artificial Neural Network (ANN)":
        joblib.dump(ann_preprocessor, artifacts_dir / f"{prefix}preprocessor.joblib")
    else:
        best_pipeline = classical_results[best_name]["model"]
        joblib.dump(best_pipeline, artifacts_dir / f"{prefix}best_model.joblib")
        joblib.dump(best_pipeline.named_steps["preprocessor"], artifacts_dir / f"{prefix}preprocessor.joblib")
    return best_classical


def write_stage_metadata_and_reports(
    artifacts_dir: Path,
    reports_dir: Path,
    metadata: Dict[str, Any],
    all_metrics: List[Dict[str, Any]],
    metadata_filename: str,
    comparison_filename: str,
    report_filename: str,
    report_header: str,
    extra_header_lines: Optional[List[str]] = None,
    extra_footer_lines: Optional[List[str]] = None,
) -> None:
    """Persist stage metadata JSON, comparison JSON, and formatted evaluation text report."""
    with open(artifacts_dir / metadata_filename, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with open(reports_dir / comparison_filename, "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2)

    with open(reports_dir / report_filename, "w", encoding="utf-8") as f:
        f.write(f"{report_header}\n")
        f.write("=" * 68 + "\n")
        f.write(f"Best Model: {metadata['best_model']['model_name']}\n")
        for line in extra_header_lines or []:
            f.write(f"{line}\n")
        f.write("\n")
        for m in all_metrics:
            roc_str = f"{m['roc_auc']:.4f}" if m["roc_auc"] is not None else "N/A"
            f.write(f"--- {m['model_name']} ({m['framework']}) ---\n")
            line = (
                f"Accuracy: {m['accuracy']:.4f} | Precision(W): {m['precision']:.4f} | "
                f"Recall(W): {m['recall']:.4f} | F1(W): {m['weighted_f1']:.4f} | "
                f"Macro-F1: {m['macro_f1']:.4f} | ROC-AUC: {roc_str} | "
                f"CV Macro-F1: {m['cv_macro_f1']:.4f}"
            )
            if "train_macro_f1" in m:
                line += f" | Train Macro-F1: {m['train_macro_f1']:.4f} | Overfit Gap: {m.get('overfitting_gap', 0.0):+.4f}"
            f.write(line + "\n")
            f.write(m["classification_report_text"] + "\n")
        for line in extra_footer_lines or []:
            f.write(f"{line}\n")
