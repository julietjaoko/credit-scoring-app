"""End-to-end API tests for the Credit Scoring FastAPI backend."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from backend.main import app

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health_and_model_info(client: TestClient):
    res = client.get("/health")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True

    info = client.get("/model-info")
    assert info.status_code == 200
    meta = info.json()
    assert 267278 in meta["active_lenders"]
    assert "Type_7" in meta["keep_loan_types"]
    assert meta["thresholds"]["approve_max_pd"] == 0.085


def test_predict_sample_applicants_ordering(client: TestClient):
    samples = client.get("/sample-applicants").json()
    assert len(samples) == 3

    pds = []
    decisions = []
    for s in samples:
        res = client.post("/predict", json=s["payload"])
        assert res.status_code == 200, res.text
        data = res.json()
        assert 0.0 < data["default_probability"] < 1.0
        assert 300 <= data["credit_score"] <= 850
        assert data["out_of_domain"] is False
        assert data["warnings"] == []
        assert len(data["top_reasons"]) >= 1
        pds.append(data["default_probability"])
        decisions.append(data["decision"])

    # Low-risk < Medium-risk < High-risk
    assert pds[0] < pds[1] < pds[2]
    assert decisions == ["Approve", "Manual Review", "Decline"]


def test_guardrail_rejects_zero_funded_and_invalid_history(client: TestClient):
    zero_funded = {
        "total_amount": 5000,
        "amount_funded_by_lender": 0,
        "duration": 7,
        "loan_type": "Type_7",
        "lender_id": 267278,
        "new_versus_repeat": "Repeat Loan",
    }
    res = client.post("/predict", json=zero_funded)
    assert res.status_code == 422

    bad_history = {
        "total_amount": 5000,
        "amount_funded_by_lender": 5000,
        "duration": 7,
        "loan_type": "Type_7",
        "lender_id": 267278,
        "new_versus_repeat": "Repeat Loan",
        "cust_prev_loans": 2,
        "cust_settled_loans": 5,  # impossible: settled > prev_loans
    }
    res2 = client.post("/predict", json=bad_history)
    assert res2.status_code == 422


def test_out_of_domain_warning_for_ghana_unseen_lender(client: TestClient):
    ghana_payload = {
        "total_amount": 3000,
        "amount_funded_by_lender": 3000,
        "duration": 14,
        "loan_type": "Type_8",
        "lender_id": 296542,
        "new_versus_repeat": "Repeat Loan",
        "country_id": "Ghana",
    }
    res = client.post("/predict", json=ghana_payload)
    assert res.status_code == 200
    data = res.json()
    assert data["out_of_domain"] is True
    assert len(data["warnings"]) == 3  # country + unseen lender + unseen loan_type


def test_predict_batch_on_real_test_csv_slice(client: TestClient):
    test_df = pd.read_csv(ROOT / "data" / "Test.csv")
    # Build a 30-row mixed slice: 10 modern Kenya + 10 Ghana + 10 zero-funded
    kenya = test_df[(test_df["country_id"] == "Kenya") & (test_df["Amount_Funded_By_Lender"] > 0)].head(10)
    ghana = test_df[test_df["country_id"] == "Ghana"].head(10)
    zero_f = test_df[test_df["Amount_Funded_By_Lender"] == 0].head(10)
    mixed = pd.concat([kenya, ghana, zero_f], ignore_index=True)

    csv_bytes = mixed.to_csv(index=False).encode("utf-8")

    # 1. JSON mode
    res = client.post(
        "/predict-batch?response_format=json&preview_limit=30",
        files={"file": ("test_slice.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert res.status_code == 200, res.text
    body = res.json()
    assert body["total_rows"] == 30
    assert body["scored_rows"] == 20
    assert body["zero_funded_rows"] == 10
    assert body["out_of_domain_rows"] >= 10
    assert body["decision_counts"]["Skipped (Zero Funded)"] == 10

    # 2. CSV download mode
    res_csv = client.post(
        "/predict-batch?response_format=csv",
        files={"file": ("test_slice.csv", io.BytesIO(csv_bytes), "text/csv")},
    )
    assert res_csv.status_code == 200
    assert "text/csv" in res_csv.headers["content-type"]
    out_df = pd.read_csv(io.StringIO(res_csv.text))
    assert len(out_df) == 30
    assert (out_df["decision"] == "Skipped (Zero Funded)").sum() == 10
