"""Model training module with Stratified CV and hyperparameter tuning for Stage 1 & Stage 2."""

from typing import Any, Dict
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from .preprocessing import build_preprocessor


RANDOM_STATE = 42


def _make_pipeline(classifier: Any, scale_continuous: bool) -> Pipeline:
    """Create a leakage-free sklearn Pipeline wrapping build_preprocessor and classifier."""
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_continuous=scale_continuous)),
            ("classifier", classifier),
        ]
    )


def _build_base_classical_specs(
    lr_max_iter: int,
    rf_max_depth: list[Any],
    xgb_classifier: XGBClassifier,
    xgb_param_grid: Dict[str, Any],
) -> Dict[str, Dict[str, Any]]:
    """Build shared classical model specification dictionary with stage-specific XGBoost settings."""
    return {
        "Logistic Regression": {
            "estimator": _make_pipeline(
                LogisticRegression(max_iter=lr_max_iter, random_state=RANDOM_STATE),
                scale_continuous=True,
            ),
            "param_grid": {
                "classifier__C": [0.1, 1.0, 10.0],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "Decision Tree": {
            "estimator": _make_pipeline(
                DecisionTreeClassifier(random_state=RANDOM_STATE),
                scale_continuous=False,
            ),
            "param_grid": {
                "classifier__max_depth": [3, 5, 8, None],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "Random Forest": {
            "estimator": _make_pipeline(
                RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
                scale_continuous=False,
            ),
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": rf_max_depth,
                "classifier__min_samples_split": [2, 5],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "Gradient Boosting": {
            "estimator": _make_pipeline(
                GradientBoostingClassifier(random_state=RANDOM_STATE),
                scale_continuous=False,
            ),
            "param_grid": {
                "classifier__n_estimators": [100, 150],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [3, 4],
            },
        },
        "XGBoost": {
            "estimator": _make_pipeline(xgb_classifier, scale_continuous=False),
            "param_grid": xgb_param_grid,
        },
    }


def _run_grid_search_models(
    model_specs: Dict[str, Dict[str, Any]],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: int = 5,
) -> Dict[str, Dict[str, Any]]:
    """Run StratifiedKFold GridSearchCV across all model specs and collect best estimators."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    trained: Dict[str, Dict[str, Any]] = {}
    for name, spec in model_specs.items():
        search = GridSearchCV(
            estimator=spec["estimator"],
            param_grid=spec["param_grid"],
            scoring="f1_macro",
            cv=cv,
            n_jobs=-1,
            refit=True,
        )
        search.fit(X_train, y_train)
        trained[name] = {
            "model": search.best_estimator_,
            "best_params": search.best_params_,
            "cv_macro_f1": float(search.best_score_),
            "framework": "xgboost" if name == "XGBoost" else "scikit-learn",
        }
    return trained


def train_classical_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: int = 5,
) -> Dict[str, Dict[str, Any]]:
    """Train and tune 5 scikit-learn / XGBoost models for Stage 1 binary classification."""
    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    model_specs = _build_base_classical_specs(
        lr_max_iter=1000,
        rf_max_depth=[5, 10, None],
        xgb_classifier=XGBClassifier(
            random_state=RANDOM_STATE,
            eval_metric="logloss",
            n_jobs=-1,
        ),
        xgb_param_grid={
            "classifier__n_estimators": [100, 150],
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__max_depth": [3, 5],
            "classifier__scale_pos_weight": [1.0, round(scale_pos_weight, 4)],
        },
    )
    return _run_grid_search_models(model_specs, X_train, y_train, cv_splits=cv_splits)


def train_disease_classical_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: int = 5,
) -> Dict[str, Dict[str, Any]]:
    """Train and tune 5 multi-class scikit-learn / XGBoost models for Stage 2 disease prediction."""
    num_classes = int(len(np.unique(y_train)))
    model_specs = _build_base_classical_specs(
        lr_max_iter=1500,
        rf_max_depth=[5, 8, 12],
        xgb_classifier=XGBClassifier(
            objective="multi:softprob",
            num_class=num_classes,
            random_state=RANDOM_STATE,
            eval_metric="mlogloss",
            n_jobs=-1,
        ),
        xgb_param_grid={
            "classifier__n_estimators": [100, 150],
            "classifier__learning_rate": [0.05, 0.1],
            "classifier__max_depth": [3, 5],
        },
    )
    return _run_grid_search_models(model_specs, X_train, y_train, cv_splits=cv_splits)
