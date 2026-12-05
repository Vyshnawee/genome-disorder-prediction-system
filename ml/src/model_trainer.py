"""Model training module with Stratified CV, hyperparameter tuning, and optional Keras ANN."""

from typing import Any, Dict, Tuple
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


def train_classical_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: int = 5,
) -> Dict[str, Dict[str, Any]]:
    """Train and tune 5 scikit-learn / XGBoost models using stratified cross-validation."""
    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=RANDOM_STATE)

    pos_count = int((y_train == 1).sum())
    neg_count = int((y_train == 0).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)

    model_specs = {
        "Logistic Regression": {
            "estimator": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_continuous=True)),
                    (
                        "classifier",
                        LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                    ),
                ]
            ),
            "param_grid": {
                "classifier__C": [0.1, 1.0, 10.0],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "Decision Tree": {
            "estimator": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_continuous=False)),
                    ("classifier", DecisionTreeClassifier(random_state=RANDOM_STATE)),
                ]
            ),
            "param_grid": {
                "classifier__max_depth": [3, 5, 8, None],
                "classifier__min_samples_split": [2, 5, 10],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "Random Forest": {
            "estimator": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_continuous=False)),
                    (
                        "classifier",
                        RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1),
                    ),
                ]
            ),
            "param_grid": {
                "classifier__n_estimators": [100, 200],
                "classifier__max_depth": [5, 10, None],
                "classifier__min_samples_split": [2, 5],
                "classifier__class_weight": [None, "balanced"],
            },
        },
        "Gradient Boosting": {
            "estimator": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_continuous=False)),
                    ("classifier", GradientBoostingClassifier(random_state=RANDOM_STATE)),
                ]
            ),
            "param_grid": {
                "classifier__n_estimators": [100, 150],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [3, 4],
            },
        },
        "XGBoost": {
            "estimator": Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_continuous=False)),
                    (
                        "classifier",
                        XGBClassifier(
                            random_state=RANDOM_STATE,
                            eval_metric="logloss",
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "param_grid": {
                "classifier__n_estimators": [100, 150],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [3, 5],
                "classifier__scale_pos_weight": [1.0, round(scale_pos_weight, 4)],
            },
        },
    }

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


def _build_ann_model(input_dim: int):
    """Build a compact Keras MLP for tabular binary classification."""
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
            keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_ann_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv_splits: int = 5,
) -> Tuple[Any, Any, Dict[str, Any]]:
    """Train and cross-validate a TensorFlow/Keras ANN without data leakage."""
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

        weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_f_tr)
        cw = {0: float(weights[0]), 1: float(weights[1])}

        fold_model = _build_ann_model(X_f_tr_t.shape[1])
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
        val_preds = (fold_model.predict(X_f_val_t, verbose=0).ravel() >= 0.5).astype(int)
        cv_f1_scores.append(float(f1_score(y_f_val, val_preds, average="macro")))

    # Fit final preprocessor and ANN on full training set (using stratified internal val split)
    final_preprocessor = build_preprocessor(scale_continuous=True)
    X_tr_sub, X_val_sub, y_tr_sub, y_val_sub = train_test_split(
        X_train, y_train, test_size=0.15, stratify=y_train, random_state=RANDOM_STATE
    )
    final_preprocessor.fit(X_tr_sub)
    X_tr_t = final_preprocessor.transform(X_tr_sub)
    X_val_t = final_preprocessor.transform(X_val_sub)

    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_tr_sub)
    class_weight_dict = {0: float(weights[0]), 1: float(weights[1])}

    ann_model = _build_ann_model(X_tr_t.shape[1])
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
            "architecture": "64-32-16-1 MLP",
            "epochs_trained": len(history.history["loss"]),
            "batch_size": 32,
            "class_weight": "balanced",
        },
    }
    return ann_model, final_preprocessor, info
