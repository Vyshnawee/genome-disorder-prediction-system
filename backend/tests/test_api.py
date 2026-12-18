"""End-to-end API tests covering auth, ownership, single/batch ML predictions, PDF report, and metrics."""

import io


SAMPLE_SINGLE_GENE = {
    "patient_reference": "PT-TEST-001",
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

SAMPLE_MULTIFACTORIAL = {
    "patient_reference": "PT-TEST-002",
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


def _register_and_login(client, email: str, full_name: str = "Dr. Alice Morgan"):
    reg = client.post(
        "/api/auth/register",
        json={"full_name": full_name, "email": email, "password": "StrongPassword123!"},
    )
    assert reg.status_code == 201, reg.text
    token = reg.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_health_and_public_model_info(client):
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["status"] == "healthy"

    info = client.get("/api/model/info")
    assert info.status_code == 200
    data = info.json()
    assert data["dataset_size"] == 1000
    assert "Single gene inherited disease" in data["target_classes"]
    assert "Multifactorial genetic disorder" in data["target_classes"]

    features = client.get("/api/model/features")
    assert features.status_code == 200
    feat_body = features.json()
    assert feat_body["feature_count"] == 12
    by_name = {f["name"]: f for f in feat_body["features"]}
    assert [o["label"] for o in by_name["Gender"]["options"]] == ["Female", "Male"]
    assert [o["label"] for o in by_name["Family_History"]["options"]] == ["No", "Yes"]
    assert [o["label"] for o in by_name["p53_Mutation"]["options"]] == ["Absent", "Present"]


def test_auth_flow_and_profile_update(client):
    headers = _register_and_login(client, "clinician@agdpm.org")

    me = client.get("/api/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["email"] == "clinician@agdpm.org"

    upd = client.put(
        "/api/users/me",
        headers=headers,
        json={"full_name": "Dr. Alice Updated", "email": "clinician@agdpm.org"},
    )
    assert upd.status_code == 200
    assert upd.json()["full_name"] == "Dr. Alice Updated"

    pwd = client.put(
        "/api/users/me/password",
        headers=headers,
        json={"current_password": "StrongPassword123!", "new_password": "NewPassword456!"},
    )
    assert pwd.status_code == 200

    login = client.post(
        "/api/auth/login",
        json={"email": "clinician@agdpm.org", "password": "NewPassword456!"},
    )
    assert login.status_code == 200


def test_single_prediction_ownership_history_and_pdf(client):
    user1_headers = _register_and_login(client, "user1@agdpm.org", "User One")
    user2_headers = _register_and_login(client, "user2@agdpm.org", "User Two")

    pred1 = client.post("/api/predict", json=SAMPLE_SINGLE_GENE, headers=user1_headers)
    assert pred1.status_code == 201, pred1.text
    res1 = pred1.json()
    assert res1["predicted_disorder"] == "Single gene inherited disease"
    assert 0.0 <= res1["confidence_score"] <= 1.0
    assert abs(sum(res1["class_probabilities"].values()) - 1.0) < 0.01

    pred2 = client.post("/api/predict", json=SAMPLE_MULTIFACTORIAL, headers=user1_headers)
    assert pred2.status_code == 201, pred2.text
    assert pred2.json()["predicted_disorder"] == "Multifactorial genetic disorder"

    # Ownership check: user2 cannot read user1's prediction or report
    forbidden_detail = client.get(f"/api/predictions/{res1['id']}", headers=user2_headers)
    assert forbidden_detail.status_code == 404
    forbidden_pdf = client.get(f"/api/predictions/{res1['id']}/report", headers=user2_headers)
    assert forbidden_pdf.status_code == 404

    # History search & pagination for user1
    hist = client.get("/api/predictions?search=PT-TEST-001", headers=user1_headers)
    assert hist.status_code == 200
    assert hist.json()["total"] == 1

    # PDF report download
    pdf_resp = client.get(f"/api/predictions/{res1['id']}/report", headers=user1_headers)
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content[:4] == b"%PDF"

    # Dashboard stats & charts reflect user1's 2 predictions
    stats = client.get("/api/dashboard/stats", headers=user1_headers)
    assert stats.status_code == 200
    assert stats.json()["total_predictions"] == 2
    assert stats.json()["total_patients"] == 2

    charts = client.get("/api/dashboard/charts", headers=user1_headers)
    assert charts.status_code == 200
    assert len(charts.json()["category_distribution"]) == 2


def test_batch_prediction_csv_and_invalid_rows(client):
    headers = _register_and_login(client, "batch@agdpm.org")

    csv_content = (
        "Age,Gender,Family_History,Hemoglobin,Fetal_Hemoglobin,RDW_CV,Serum_Ferritin,"
        "BRCA1_Expression,p53_Mutation,Sweat_Chloride,Sickled_RBC_Percent,IL6_Level\n"
        "48,1,1,7.44,13.14,13.67,53.63,0.36,0,45.37,0.62,6.09\n"
        "41,9,1,12.02,1.76,14.28,134.63,0.79,1,40.51,1.24,18.62\n"
    )
    files = {"file": ("patients.csv", io.BytesIO(csv_content.encode("utf-8")), "text/csv")}
    resp = client.post("/api/predict/batch", files=files, headers=headers)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["total_rows"] == 2
    assert body["valid_rows"] == 1
    assert body["invalid_rows"] == 1
    assert body["predictions"][0]["predicted_disorder"] == "Single gene inherited disease"
    assert body["errors"][0]["row_number"] == 3


def test_model_metrics_endpoint_protected(client):
    unauth = client.get("/api/model/metrics")
    assert unauth.status_code == 401

    headers = _register_and_login(client, "metrics@agdpm.org")
    resp = client.get("/api/model/metrics", headers=headers)
    assert resp.status_code == 200
    data = resp.json()
    assert len(data["models"]) == 5
