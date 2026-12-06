"""End-to-end API tests for the Credit Scoring FastAPI backend."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.main import app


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


def test_counterfactual_counter_offers_for_declined_loan(client: TestClient):
    samples = client.get("/sample-applicants").json()
    # Approved loan needs no counter-offers
    low = client.post("/predict", json=samples[0]["payload"]).json()
    assert low["decision"] == "Approve"
    assert low["counter_offers"] == []

    # High-risk / declined loan gets strictly lower-PD counter-offers
    high = client.post("/predict", json=samples[2]["payload"]).json()
    assert high["decision"] == "Decline"
    assert len(high["counter_offers"]) >= 1
    for offer in high["counter_offers"]:
        assert offer["new_default_probability"] < high["default_probability"]
        assert offer["pd_reduction"] > 0
        assert offer["new_credit_score"] >= high["credit_score"]
        assert len(offer["changes"]) >= 1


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


def test_out_of_domain_warning_for_unseen_country_or_lender(client: TestClient):
    ood_payload = {
        "total_amount": 3000,
        "amount_funded_by_lender": 3000,
        "duration": 14,
        "loan_type": "Type_8",
        "lender_id": 296542,
        "new_versus_repeat": "Repeat Loan",
        "country_id": "Ghana",
    }
    res = client.post("/predict", json=ood_payload)
    assert res.status_code == 200
    data = res.json()
    assert data["out_of_domain"] is True
    assert len(data["warnings"]) == 3
