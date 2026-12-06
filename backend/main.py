"""FastAPI backend for the Credit Scoring App.

Run locally from project root:
    .\\backend\\venv\\Scripts\\uvicorn.exe backend.main:app --reload --port 8000
"""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.db import (
    delete_decision,
    get_customer,
    init_db,
    list_decisions,
    save_decision,
    search_customers,
)
from backend.ml.predictor import CreditScorer
from backend.schemas import (
    CustomerProfile,
    DecisionRecord,
    LoanApplicationRequest,
    PolicySimulationResponse,
    PolicyTierStat,
    PredictionResponse,
    SaveDecisionRequest,
)

MODEL_PATH = ROOT / "models" / "credit_model.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"
HOLDOUT_PATH = ROOT / "models" / "holdout_eval.json"

SAMPLE_APPLICANTS: list[dict[str, Any]] = [
    {
        "name": "Low-Risk Repeat Borrower",
        "description": "12 settled loans with 0 prior defaults requesting a modest 5,000 KES weekly Type_7 loan.",
        "payload": {
            "total_amount": 5000,
            "amount_funded_by_lender": 5000,
            "duration": 7,
            "loan_type": "Type_7",
            "lender_id": 267278,
            "new_versus_repeat": "Repeat Loan",
            "country_id": "Kenya",
            "cust_prev_loans": 12,
            "cust_open_loans": 0,
            "cust_settled_loans": 12,
            "cust_prev_defaults": 0,
            "cust_days_since_last_loan": 10,
            "cust_tenure_days": 180,
            "cust_loans_last_30d": 2,
            "cust_prev_max_amount": 8000,
            "cust_prev_mean_amount": 5500,
            "cust_prev_loan_type": "Type_7",
        },
    },
    {
        "name": "Medium-Risk Repeat (Prior Defaults)",
        "description": "Returning borrower with 2 prior defaults out of 4 settled loans asking for 2x past max.",
        "payload": {
            "total_amount": 20000,
            "amount_funded_by_lender": 20000,
            "duration": 7,
            "loan_type": "Type_7",
            "lender_id": 267278,
            "new_versus_repeat": "Repeat Loan",
            "country_id": "Kenya",
            "cust_prev_loans": 4,
            "cust_open_loans": 1,
            "cust_settled_loans": 4,
            "cust_prev_defaults": 2,
            "cust_days_since_last_loan": 45,
            "cust_tenure_days": 90,
            "cust_loans_last_30d": 0,
            "cust_prev_max_amount": 10000,
            "cust_prev_mean_amount": 7500,
            "cust_prev_loan_type": "Type_7",
        },
    },
    {
        "name": "High-Risk First-Time Applicant",
        "description": "New borrower with no repayment history requesting a 25,000 KES 30-day Type_4 loan.",
        "payload": {
            "total_amount": 25000,
            "amount_funded_by_lender": 25000,
            "duration": 30,
            "loan_type": "Type_4",
            "lender_id": 251804,
            "new_versus_repeat": "New Loan",
            "country_id": "Kenya",
        },
    },
]


class AppState:
    scorer: CreditScorer | None = None
    metadata: dict[str, Any] = {}
    holdout: dict[str, Any] | None = None


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Initialize SQLite DB and load the exported model & holdout cohort once at startup."""
    init_db()
    state.scorer = CreditScorer(MODEL_PATH)
    if METADATA_PATH.exists():
        state.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    if HOLDOUT_PATH.exists():
        state.holdout = json.loads(HOLDOUT_PATH.read_text(encoding="utf-8"))
    yield
    state.scorer = None
    state.holdout = None


app = FastAPI(
    title="Credit Scoring API",
    version="1.1.0",
    description="Calibrated loan default risk scoring with SHAP explanations, counter-offers, customer lookup, and audit logging.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _get_scorer() -> CreditScorer:
    if state.scorer is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    return state.scorer


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": state.scorer is not None,
        "model_version": state.metadata.get("version", "1.0.0"),
    }


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    """Return business-safe model governance metrics, dropdown values, and policy thresholds."""
    scorer = _get_scorer()
    eval_data = state.metadata.get("evaluation", {})
    prod = state.metadata.get("production_fit", {})
    return {
        "version": scorer.bundle.get("version", "1.0.0"),
        "active_lenders": scorer.bundle.get("active_lenders", []),
        "keep_loan_types": scorer.keep_loan_types,
        "thresholds": scorer.thresholds,
        "governance": {
            "last_calibrated_through": "2024-11-14",
            "calibration_sample_size": prod.get("cal_rows"),
            "portfolio_base_default_rate": prod.get("cal_observed_rate"),
            "validation_cohort": "Sep 25 – Nov 14, 2024 (matured loans)",
        },
        "evaluation": {
            "eval_metrics_sep25_nov14": eval_data.get("eval_metrics_sep25_nov14", {}),
            "regime_comparison_aug_nov": eval_data.get("regime_comparison_aug_nov", {}),
            "calibration_bands": eval_data.get("calibration_bands", []),
            "top_shap_features": eval_data.get("top_shap_features", []),
        },
    }


@app.get("/sample-applicants")
def sample_applicants() -> list[dict[str, Any]]:
    return SAMPLE_APPLICANTS


@app.post("/predict", response_model=PredictionResponse)
def predict_single(application: LoanApplicationRequest) -> dict[str, Any]:
    scorer = _get_scorer()
    return scorer.predict(application.model_dump())


@app.get("/customers/search", response_model=list[CustomerProfile])
def customers_search(
    q: str = Query(default="", max_length=32),
    limit: int = Query(default=8, ge=1, le=25),
):
    return search_customers(q, limit=limit)


@app.get("/customers/{customer_id}", response_model=CustomerProfile)
def customer_detail(customer_id: int):
    row = get_customer(customer_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"Customer {customer_id} not found")
    return row


@app.get("/decisions", response_model=list[DecisionRecord])
def decisions_list(limit: int = Query(default=50, ge=1, le=200)):
    return list_decisions(limit=limit)


@app.post("/decisions", response_model=DecisionRecord, status_code=201)
def decisions_create(payload: SaveDecisionRequest):
    return save_decision(payload.model_dump())


@app.delete("/decisions/{decision_id}")
def decisions_remove(decision_id: int):
    if not delete_decision(decision_id):
        raise HTTPException(status_code=404, detail=f"Decision {decision_id} not found")
    return {"deleted": decision_id}


@app.get("/policy-simulation", response_model=PolicySimulationResponse)
def policy_simulation(
    approve_max: float = Query(default=0.085, ge=0.02, le=0.25),
    review_max: float = Query(default=0.14, ge=0.04, le=0.35),
):
    """Evaluate custom Approve/Decline PD cutoffs live on the out-of-time holdout cohort."""
    if approve_max >= review_max:
        raise HTTPException(
            status_code=422, detail="approve_max must be strictly less than review_max"
        )
    if state.holdout is None:
        raise HTTPException(status_code=503, detail="Holdout cohort data not available")

    y = np.asarray(state.holdout["y_true"], dtype=int)
    p = np.asarray(state.holdout["pd_cal"], dtype=float)
    n = len(y)
    total_def = int(y.sum())

    masks = {
        "Approve": p < approve_max,
        "Manual Review": (p >= approve_max) & (p < review_max),
        "Decline": p >= review_max,
    }
    tiers: list[PolicyTierStat] = []
    for name in ("Approve", "Manual Review", "Decline"):
        m = masks[name]
        cnt = int(m.sum())
        defs = int(y[m].sum()) if cnt > 0 else 0
        tiers.append(
            PolicyTierStat(
                tier=name,
                loans=cnt,
                share=round(cnt / n, 4) if n > 0 else 0.0,
                defaults=defs,
                observed_default_rate=round(defs / cnt, 4) if cnt > 0 else 0.0,
            )
        )

    app_mask = masks["Approve"]
    app_cnt = int(app_mask.sum())
    app_defs = int(y[app_mask].sum()) if app_cnt > 0 else 0
    caught = total_def - app_defs

    return PolicySimulationResponse(
        cohort=state.holdout["cohort"],
        total_loans=n,
        total_defaults=total_def,
        portfolio_default_rate=round(total_def / n, 4) if n > 0 else 0.0,
        approve_max_pd=round(approve_max, 4),
        review_max_pd=round(review_max, 4),
        approval_rate=round(app_cnt / n, 4) if n > 0 else 0.0,
        approved_default_rate=round(app_defs / app_cnt, 4) if app_cnt > 0 else 0.0,
        defaults_caught_rate=round(caught / total_def, 4) if total_def > 0 else 0.0,
        tiers=tiers,
    )
