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

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.ml.predictor import CreditScorer
from backend.schemas import LoanApplicationRequest, PredictionResponse

MODEL_PATH = ROOT / "models" / "credit_model.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"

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


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the exported model bundle and metadata once at API startup."""
    state.scorer = CreditScorer(MODEL_PATH)
    if METADATA_PATH.exists():
        state.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    yield
    state.scorer = None


app = FastAPI(
    title="Credit Scoring API",
    version="1.0.0",
    description="Calibrated loan default risk scoring with per-applicant SHAP reason codes.",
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
    scorer = _get_scorer()
    return {
        "version": scorer.bundle.get("version", "1.0.0"),
        "active_lenders": scorer.bundle.get("active_lenders", []),
        "keep_loan_types": scorer.keep_loan_types,
        "thresholds": scorer.thresholds,
        "production_fit": state.metadata.get("production_fit", {}),
        "evaluation": state.metadata.get("evaluation", {}),
    }


@app.get("/sample-applicants")
def sample_applicants() -> list[dict[str, Any]]:
    return SAMPLE_APPLICANTS


@app.post("/predict", response_model=PredictionResponse)
def predict_single(application: LoanApplicationRequest) -> dict[str, Any]:
    scorer = _get_scorer()
    return scorer.predict(application.model_dump())
