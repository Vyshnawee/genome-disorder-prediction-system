"""Model evaluation, plot generation, and model selection for AGDPM."""

from pathlib import Path
from typing import Any, Dict, List
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .preprocessing import CLASS_NAMES


def evaluate_predictions(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob_pos: np.ndarray,
    cv_macro_f1: float,
    best_params: Dict[str, Any],
    framework: str,
) -> Dict[str, Any]:
    """Compute comprehensive classification metrics for one model."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        zero_division=0,
    )

    return {
        "model_name": model_name,
        "framework": framework,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "macro_precision": round(float(precision_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_recall": round(float(recall_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob_pos)), 4),
        "cv_macro_f1": round(float(cv_macro_f1), 4),
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "classification_report_text": report_text,
        "best_params": {str(k): str(v) for k, v in best_params.items()},
    }


def select_best_model(metrics_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Select best validated model prioritizing macro_f1, then roc_auc, then accuracy."""
    return max(
        metrics_list,
        key=lambda m: (m["macro_f1"], m["roc_auc"], m["accuracy"], m["cv_macro_f1"]),
    )


def save_evaluation_plots(
    metrics_list: List[Dict[str, Any]],
    best_model_metrics: Dict[str, Any],
    reports_dir: Path,
) -> None:
    """Save model comparison bar chart and best model confusion matrix plot."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    names = [m["model_name"] for m in metrics_list]
    acc = [m["accuracy"] for m in metrics_list]
    f1_macro = [m["macro_f1"] for m in metrics_list]
    roc = [m["roc_auc"] for m in metrics_list]

    x = np.arange(len(names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.bar(x - width, acc, width, label="Accuracy", color="#102A43")
    ax.bar(x, f1_macro, width, label="Macro F1", color="#0D9488")
    ax.bar(x + width, roc, width, label="ROC-AUC", color="#38BDF8")
    ax.set_ylabel("Score")
    ax.set_title("AGDPM Model Comparison (Held-Out Test Set)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylim(0, 1.08)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(reports_dir / "model_comparison.png", dpi=150)
    plt.close(fig)

    cm = np.array(best_model_metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Multifactorial", "Single Gene"],
        yticklabels=["Multifactorial", "Single Gene"],
        ax=ax,
    )
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    ax.set_title(f"Confusion Matrix - {best_model_metrics['model_name']}")
    fig.tight_layout()
    fig.savefig(reports_dir / "best_model_confusion_matrix.png", dpi=150)
    plt.close(fig)
