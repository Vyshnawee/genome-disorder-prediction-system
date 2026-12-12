"""Tests for SHAP-only explainability across Stage 1, Stage 2, caching, and API endpoints."""

from pathlib import Path
import sys
from unittest.mock import patch
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.src.predict_pipeline import PredictPipeline  # noqa: E402
from ml.src.shap_explainer import (  # noqa: E402
    ShapExplainerService,
    build_shap_explainer,
    get_transformed_feature_names,
)


SAMPLE_THALASSEMIA = {
    "patient_reference": "PT-SHAP-THAL",
    "Age": 48,
    "Gender": 1,
    "Family_History": 1,
    "Hemoglobin": 7.44,
    "Fetal_Hemoglobin": 13.14,
    "RDW_CV": 13.67,
    "Serum_Ferritin": 53.63,
    "BRCA1_Expression": 0.36,
    "p53_Mutation": 0,
    "Sweat_Chloride": 45.37,
    "Sickled_RBC_Percent": 0.62,
    "IL6_Level": 6.09,
}

SAMPLE_BREAST_CANCER = {
    "patient_reference": "PT-SHAP-BC",
    "Age": 41,
    "Gender": 0,
    "Family_History": 1,
    "Hemoglobin": 12.02,
    "Fetal_Hemoglobin": 1.76,
    "RDW_CV": 14.28,
    "Serum_Ferritin": 134.63,
    "BRCA1_Expression": 0.79,
    "p53_Mutation": 1,
    "Sweat_Chloride": 40.51,
    "Sickled_RBC_Percent": 1.24,
    "IL6_Level": 18.62,
}


def _register_and_login(client, email: str):
    reg = client.post(
        "/api/auth/register",
        json={"full_name": "Dr. SHAP Tester", "email": email, "password": "StrongPassword123!"},
    )
    assert reg.status_code == 201, reg.text
    return {"Authorization": f"Bearer {reg.json()['access_token']}"}


def test_explainer_selection_and_feature_ordering():
    rng = np.random.default_rng(42)
    X_bg = rng.normal(size=(30, 12))
    y_bin = (X_bg[:, 0] > 0).astype(int)

    lr = LogisticRegression().fit(X_bg, y_bin)
    rf = RandomForestClassifier(n_estimators=5, random_state=42).fit(X_bg, y_bin)
    dt = DecisionTreeClassifier(random_state=42).fit(X_bg, y_bin)
    xgb = XGBClassifier(n_estimators=5, random_state=42, eval_metric="logloss").fit(X_bg, y_bin)

    assert build_shap_explainer(lr, X_bg)[1] == "LinearExplainer"
    assert build_shap_explainer(rf, X_bg)[1] == "TreeExplainer"
    assert build_shap_explainer(dt, X_bg)[1] == "TreeExplainer"
    assert build_shap_explainer(xgb, X_bg)[1] == "TreeExplainer"

    artifacts_dir = PROJECT_ROOT / "ml" / "artifacts"
    pipeline = PredictPipeline(artifacts_dir)
    shap_svc = ShapExplainerService(artifacts_dir, pipeline)

    expected_order = get_transformed_feature_names(pipeline._sklearn_pipeline.named_steps["preprocessor"])
    assert shap_svc._s1_feature_names == expected_order
    assert shap_svc.global_importance["stage1"]["feature_order"] == expected_order
    assert len(shap_svc.global_importance["stage1"]["features"]) == 12
    assert len(shap_svc.global_importance["stage2"]["features"]) == 12


def test_shap_does_not_alter_predictions_and_skips_breast_cancer_stage2():
    artifacts_dir = PROJECT_ROOT / "ml" / "artifacts"
    pipeline = PredictPipeline(artifacts_dir)
    shap_svc = ShapExplainerService(artifacts_dir, pipeline)

    feat_sg = {k: SAMPLE_THALASSEMIA[k] for k in SAMPLE_THALASSEMIA if k != "patient_reference"}
    feat_mf = {k: SAMPLE_BREAST_CANCER[k] for k in SAMPLE_BREAST_CANCER if k != "patient_reference"}

    base_preds = pipeline.predict_batch([feat_sg, feat_mf])
    explanations = shap_svc.explain_batch([feat_sg, feat_mf], base_preds)

    # Original predictions & probabilities remain identical
    assert base_preds[0]["predicted_disease"] == "Thalassemia"
    assert base_preds[1]["predicted_disease"] == "Breast Cancer"

    # Stage 1 has both positive and negative feature attributions
    s1_dirs = {f["direction"] for f in explanations[0]["stage1"]["features"]}
    assert "positive" in s1_dirs
    assert "negative" in s1_dirs

    # Stage 2 explanation exists for Single gene -> Thalassemia
    assert explanations[0]["stage2"] is not None
    assert explanations[0]["stage2"]["explained_class"] == "Thalassemia"
    assert explanations[0]["stage2"]["explainer_type"] == "TreeExplainer"

    # Stage 2 explanation MUST NOT be generated for dataset-based Breast Cancer mapping
    assert explanations[1]["stage2"] is None

    # Repeat call uses cache cleanly without recomputing Stage 1 explainer
    with patch.object(shap_svc._s1_explainer, "shap_values", side_effect=AssertionError("Should use cache")):
        cached_exps = shap_svc.explain_batch([feat_sg, feat_mf], base_preds)
    assert cached_exps == explanations


def test_api_shap_persistence_no_recalculation_and_global_metrics(client):
    headers = _register_and_login(client, "shap_api@agdpm.org")

    resp_sg = client.post("/api/predict", json=SAMPLE_THALASSEMIA, headers=headers)
    assert resp_sg.status_code == 201, resp_sg.text
    body_sg = resp_sg.json()
    assert body_sg["shap_explanations"]["stage1"]["explainer_type"] == "LinearExplainer"
    assert body_sg["shap_explanations"]["stage2"]["explainer_type"] == "TreeExplainer"
    assert body_sg["shap_explanations"]["stage2"]["explained_class"] == "Thalassemia"

    resp_mf = client.post("/api/predict", json=SAMPLE_BREAST_CANCER, headers=headers)
    assert resp_mf.status_code == 201, resp_mf.text
    body_mf = resp_mf.json()
    assert body_mf["shap_explanations"]["stage1"] is not None
    assert body_mf["shap_explanations"]["stage2"] is None

    # Subsequent GET /api/predictions/{id} reads stored SHAP without invoking ShapExplainerService
    from app.services.ml_service import get_ml_service

    ml_svc = get_ml_service()
    with patch.object(ml_svc.shap_service, "explain_single", side_effect=AssertionError("Should not recalculate")):
        fetched = client.get(f"/api/predictions/{body_sg['id']}", headers=headers)
    assert fetched.status_code == 200
    assert fetched.json()["shap_explanations"] == body_sg["shap_explanations"]

    # Global SHAP importance exposed via /api/model/metrics
    metrics_resp = client.get("/api/model/metrics", headers=headers)
    assert metrics_resp.status_code == 200
    global_shap = metrics_resp.json()["global_shap_importance"]
    assert global_shap["stage1"]["explainer_type"] == "LinearExplainer"
    assert global_shap["stage2"]["explainer_type"] == "TreeExplainer"
    assert len(global_shap["stage1"]["features"]) == 12
    assert len(global_shap["stage2"]["features"]) == 12
