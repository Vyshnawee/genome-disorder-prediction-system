"""Tests for two-stage hierarchical genetic disorder and specific disease prediction."""

import io
from pathlib import Path
import sys
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from ml.src.config import CLASS_NAMES, SINGLE_GENE_DISEASES  # noqa: E402
from ml.src.data_ingestion import FEATURE_COLUMNS, LEAKAGE_COLUMNS  # noqa: E402
from ml.src.model_evaluation import evaluate_multiclass_predictions, select_best_model  # noqa: E402
from ml.src.predict_pipeline import PredictPipeline  # noqa: E402


SAMPLE_THALASSEMIA = {
    "patient_reference": "PT-HIER-THAL",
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
    "patient_reference": "PT-HIER-BC",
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


def _register_and_login(client, email: str, full_name: str = "Dr. Priya Nair"):
    reg = client.post(
        "/api/auth/register",
        json={"full_name": full_name, "email": email, "password": "StrongPassword123!"},
    )
    assert reg.status_code == 201, reg.text
    return {"Authorization": f"Bearer {reg.json()['access_token']}"}


def test_ml_pipeline_stages_and_leakage_exclusion():
    artifacts_dir = PROJECT_ROOT / "ml" / "artifacts"
    pipeline = PredictPipeline(artifacts_dir)

    assert len(FEATURE_COLUMNS) == 12
    for leak_col in ("Disease", "Disease_Subclass", "Genetic_Disorder_Classification"):
        assert leak_col in LEAKAGE_COLUMNS
        assert leak_col not in FEATURE_COLUMNS
        assert leak_col in pipeline.disease_metadata["excluded_leakage_columns"]

    # Stage 1 independently
    s1 = pipeline.predict_stage1([SAMPLE_THALASSEMIA, SAMPLE_BREAST_CANCER])
    assert s1[0]["genetic_disorder_classification"] == "Single gene inherited disease"
    assert s1[1]["genetic_disorder_classification"] == "Multifactorial genetic disorder"

    # Stage 2 independently
    s2 = pipeline.predict_stage2([SAMPLE_THALASSEMIA])
    assert s2[0]["predicted_disease"] == "Thalassemia"
    assert set(s2[0]["disease_probabilities"].keys()) == {
        "Thalassemia",
        "Hemophilia",
        "Sickle Cell Anemia",
        "Cystic Fibrosis",
    }
    assert abs(sum(s2[0]["disease_probabilities"].values()) - 1.0) < 0.01

    # Complete hierarchical inference across real samples from all 5 diseases
    df = pd.read_csv(PROJECT_ROOT / "ml" / "data" / "genetic_disorders.csv")
    sample_rows = []
    for label in ["Thalassemia", "Hemophilia", "Sickle Cell Anemia", "Cystic Fibrosis"]:
        row = df[df["Disease_Subclass"] == label].iloc[0][FEATURE_COLUMNS].to_dict()
        sample_rows.append(row)
    sample_rows.append({k: SAMPLE_BREAST_CANCER[k] for k in FEATURE_COLUMNS})

    hier = pipeline.predict_batch(sample_rows)
    assert len(hier) == 5
    for item in hier[:4]:
        assert item["genetic_disorder_classification"] == "Single gene inherited disease"
        assert item["disease_prediction_basis"] == "stage2_classifier"
        assert item["predicted_disease"] in {
            "Thalassemia",
            "Hemophilia",
            "Sickle Cell Anemia",
            "Cystic Fibrosis",
        }
        assert abs(sum(item["disease_probabilities"].values()) - 1.0) < 0.01
    assert hier[4]["genetic_disorder_classification"] == "Multifactorial genetic disorder"
    assert hier[4]["predicted_disease"] == "Breast Cancer"
    assert hier[4]["disease_prediction_basis"] == "dataset_single_subclass"
    assert hier[4]["disease_probabilities"] == {"Breast Cancer": 1.0}


def test_hierarchical_single_batch_history_pdf_and_metrics(client):
    headers = _register_and_login(client, "hier@agdpm.org")

    # Single-gene -> Stage 2 disease classifier
    resp_sg = client.post("/api/predict", json=SAMPLE_THALASSEMIA, headers=headers)
    assert resp_sg.status_code == 201, resp_sg.text
    data_sg = resp_sg.json()
    assert data_sg["genetic_disorder_classification"] == "Single gene inherited disease"
    assert data_sg["predicted_disorder"] == "Single gene inherited disease"
    assert data_sg["predicted_disease"] == "Thalassemia"
    assert 0.0 <= data_sg["classification_confidence"] <= 1.0
    assert 0.0 <= data_sg["disease_confidence"] <= 1.0
    assert data_sg["disease_prediction_basis"] == "stage2_classifier"
    assert len(data_sg["disease_probabilities"]) == 4

    # Multifactorial -> Breast Cancer dataset label
    resp_mf = client.post("/api/predict", json=SAMPLE_BREAST_CANCER, headers=headers)
    assert resp_mf.status_code == 201, resp_mf.text
    data_mf = resp_mf.json()
    assert data_mf["genetic_disorder_classification"] == "Multifactorial genetic disorder"
    assert data_mf["predicted_disease"] == "Breast Cancer"
    assert data_mf["disease_prediction_basis"] == "dataset_single_subclass"
    assert data_mf["disease_probabilities"] == {"Breast Cancer": 1.0}

    # History search by predicted disease name
    hist = client.get("/api/predictions?search=Thalassemia", headers=headers)
    assert hist.status_code == 200
    assert hist.json()["total"] == 1
    assert hist.json()["items"][0]["predicted_disease"] == "Thalassemia"

    # Batch prediction includes hierarchical disease output
    csv_content = (
        "Age,Gender,Family_History,Hemoglobin,Fetal_Hemoglobin,RDW_CV,Serum_Ferritin,"
        "BRCA1_Expression,p53_Mutation,Sweat_Chloride,Sickled_RBC_Percent,IL6_Level\n"
        "48,1,1,7.44,13.14,13.67,53.63,0.36,0,45.37,0.62,6.09\n"
        "41,0,1,12.02,1.76,14.28,134.63,0.79,1,40.51,1.24,18.62\n"
    )
    files = {"file": ("hier_batch.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    batch_resp = client.post("/api/predict/batch", files=files, headers=headers)
    assert batch_resp.status_code == 200, batch_resp.text
    batch_body = batch_resp.json()
    assert batch_body["valid_rows"] == 2
    assert batch_body["predictions"][0]["predicted_disease"] == "Thalassemia"
    assert batch_body["predictions"][1]["predicted_disease"] == "Breast Cancer"

    # PDF generation for single-gene and multifactorial
    for pred_id in (data_sg["id"], data_mf["id"]):
        pdf = client.get(f"/api/predictions/{pred_id}/report", headers=headers)
        assert pdf.status_code == 200
        assert pdf.headers["content-type"] == "application/pdf"
        assert pdf.content[:4] == b"%PDF"

    # Model info & metrics expose Stage 2 metadata
    info = client.get("/api/model/info").json()
    assert info["disease_dataset_size"] == 795
    assert info["multifactorial_disease_label"] == "Breast Cancer"

    metrics = client.get("/api/model/metrics", headers=headers).json()
    assert len(metrics["disease_models"]) == 5
    assert metrics["hierarchical_evaluation"]["held_out_test_size"] == 200


def test_centralized_config_and_evaluation_helpers():
    import numpy as np

    assert len(CLASS_NAMES) == 2
    assert len(SINGLE_GENE_DISEASES) == 4

    # Unavailable ROC-AUC returns None instead of 0.0
    m = evaluate_multiclass_predictions(
        model_name="Dummy",
        class_names=["A", "B", "C"],
        y_true=np.array([0, 1, 0, 1]),
        y_pred=np.array([0, 1, 0, 1]),
        y_prob=None,
        cv_macro_f1=0.91,
        best_params={},
        framework="scikit-learn",
    )
    assert m["roc_auc"] is None

    # Model selection prioritizes cv_macro_f1 rather than test macro_f1
    chosen = select_best_model(
        [
            {"model_name": "TestOverfit", "cv_macro_f1": 0.90, "macro_f1": 0.99, "roc_auc": 0.99, "accuracy": 0.99},
            {"model_name": "CVBest", "cv_macro_f1": 0.95, "macro_f1": 0.93, "roc_auc": 0.94, "accuracy": 0.93},
        ]
    )
    assert chosen["model_name"] == "CVBest"
