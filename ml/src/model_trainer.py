"""Model training module with Stratified CV, hyperparameter tuning, and optional Keras ANN."""

from typing import Any, Callable, Dict, Tuple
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


def _build_mlp_network(
    input_dim: int,
    output_units: int,
    output_activation: str,
    loss: str,
):
    """Build a compiled Keras MLP with shared hidden layers and stage-specific output/loss."""
    import tensorflow as tf
    from tensorflow import keras

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    model = keras.Sequential(
        [
            keras.layers.Input(shape=(input_dim,)),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.25),
            keras.layers.Dense(32, activation="relu"),
            keras.layers.BatchNormalization(),
            keras.layers.Dropout(0.20),
            keras.layers.Dense(16, activation="relu"),
            keras.layers.Dense(output_units, activation=output_activation),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=loss,
        metrics=["accuracy"],
    )
    return model


def _build_ann_model(input_dim: int):
    """Build a compact Keras MLP for tabular binary classification."""
    return _build_mlp_network(
        input_dim=input_dim,
        output_units=1,
        output_activation="sigmoid",
        loss="binary_crossentropy",
    )


def _build_disease_ann_model(input_dim: int, num_classes: int):
    """Build a compact Keras MLP for Stage 2 multi-class disease classification."""
    return _build_mlp_network(
        input_dim=input_dim,
        output_units=num_classes,
        output_activation="softmax",
        loss="sparse_categorical_crossentropy",
    )


def _train_and_cv_ann(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    classes_arr: np.ndarray,
    build_fn: Callable[[int], Any],
    predict_labels_fn: Callable[[Any, np.ndarray], np.ndarray],
    architecture_label: str,
    cv_splits: int = 5,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Shared leakage-free Stratified CV and final training workflow for Stage 1 & Stage 2 ANNs."""
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split
    from sklearn.utils.class_weight import compute_class_weight
    from tensorflow import keras

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)
    cv_f1_scores = []

    for fold_train_idx, fold_val_idx in cv.split(X_train, y_train):
        X_f_tr = X_train.iloc[fold_train_idx]
        y_f_tr = y_train[fold_train_idx]
        X_f_val = X_train.iloc[fold_val_idx]
        y_f_val = y_train[fold_val_idx]

        fold_prep = build_preprocessor(scale_continuous=True)
        X_f_tr_t = fold_prep.fit_transform(X_f_tr)
        X_f_val_t = fold_prep.transform(X_f_val)

        weights = compute_class_weight("balanced", classes=classes_arr, y=y_f_tr)
        cw = {int(c): float(w) for c, w in zip(classes_arr, weights)}

        fold_model = build_fn(X_f_tr_t.shape[1])
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True
        )
        fold_model.fit(
            X_f_tr_t,
            y_f_tr,
            validation_data=(X_f_val_t, y_f_val),
            epochs=60,
            batch_size=32,
            class_weight=cw,
            callbacks=[early_stop],
            verbose=0,
        )
        val_preds = predict_labels_fn(fold_model, X_f_val_t)
        cv_f1_scores.append(float(f1_score(y_f_val, val_preds, average="macro")))

    # Fit final preprocessor and ANN strictly on training subset using internal stratified val split
    final_preprocessor = build_preprocessor(scale_continuous=True)
    X_tr_sub, X_val_sub, y_tr_sub, y_val_sub = train_test_split(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=RANDOM_STATE
    )
    final_preprocessor.fit(X_tr_sub)
    X_tr_t = final_preprocessor.transform(X_tr_sub)
    X_val_t = final_preprocessor.transform(X_val_sub)

    weights = compute_class_weight("balanced", classes=classes_arr, y=y_tr_sub)
    class_weight_dict = {int(c): float(w) for c, w in zip(classes_arr, weights)}

    ann_model = build_fn(X_tr_t.shape[1])
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=10, restore_best_weights=True
    )
    history = ann_model.fit(
        X_tr_t,
        y_tr_sub,
        validation_data=(X_val_t, y_val_sub),
        epochs=80,
        batch_size=32,
        class_weight=class_weight_dict,
        callbacks=[early_stop],
        verbose=0,
    )

    info = {
        "framework": "tensorflow-keras",
        "cv_macro_f1": float(np.mean(cv_f1_scores)),
        "best_params": {
            "architecture": architecture_label,
            "epochs_trained": len(history.history["loss"]),
            "batch_size": 32,
            "class_weight": "balanced",
        },
    }
    return ann_model, final_preprocessor, info


def train_ann_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: int = 5,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Train and cross-validate a binary TensorFlow/Keras ANN without data leakage."""
    return _train_and_cv_ann(
        X_train=X_train,
        y_train=y_train,
        classes_arr=np.array([0, 1]),
        build_fn=_build_ann_model,
        predict_labels_fn=lambda model, X: (model.predict(X, verbose=0).ravel() >= 0.5).astype(int),
        architecture_label="64-32-16-1 MLP",
        cv_splits=cv_splits,
    )


def train_disease_ann_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    num_classes: int,
    cv_splits: int = 5,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Train and cross-validate a multi-class Keras ANN for Stage 2 without data leakage."""
    return _train_and_cv_ann(
        X_train=X_train,
        y_train=y_train,
        classes_arr=np.arange(num_classes),
        build_fn=lambda dim: _build_disease_ann_model(dim, num_classes),
        predict_labels_fn=lambda model, X: np.argmax(model.predict(X, verbose=0), axis=1),
        architecture_label=f"64-32-16-{num_classes} MLP (softmax)",
        cv_splits=cv_splits,
    )
