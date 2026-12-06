"""FastAPI backend for the Credit Scoring App.

Run locally from project root:
    .\\backend\\venv\\Scripts\\uvicorn.exe backend.main:app --reload --port 8000
"""

from __future__ import annotations

import io
import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.ml.features import (
    add_customer_history_dedup,
    add_origination_features,
    parse_dates,
)
from backend.ml.predictor import CreditScorer
from backend.schemas import (
    BatchPredictionResponse,
    BatchRowPreview,
    LoanApplicationRequest,
    PredictionResponse,
)

MODEL_PATH = ROOT / "models" / "credit_model.joblib"
METADATA_PATH = ROOT / "models" / "model_metadata.json"
TRAIN_CSV_PATH = ROOT / "data" / "Train.csv"

REQUIRED_BATCH_COLS = {
    "Total_Amount",
    "Amount_Funded_By_Lender",
    "duration",
    "loan_type",
    "lender_id",
    "New_versus_Repeat",
}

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
    train_history_raw: pd.DataFrame | None = None


state = AppState()


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Load the exported model bundle and metadata once at API startup."""
    state.scorer = CreditScorer(MODEL_PATH)
    if METADATA_PATH.exists():
        state.metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    yield
    state.scorer = None
    state.train_history_raw = None


app = FastAPI(
    title="Credit Scoring API",
    version="1.0.0",
    description="Calibrated loan default risk scoring with SHAP reason codes and batch CSV support.",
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


def _get_train_history_raw() -> pd.DataFrame | None:
    """Lazy-load Train.csv history columns for enriching uploaded Test.csv batches."""
    if state.train_history_raw is None and TRAIN_CSV_PATH.exists():
        cols = [
            "customer_id",
            "tbl_loan_id",
            "disbursement_date",
            "due_date",
            "Total_Amount",
            "loan_type",
            "target",
        ]
        state.train_history_raw = parse_dates(pd.read_csv(TRAIN_CSV_PATH, usecols=cols))
    return state.train_history_raw


def _prepare_batch_features(upload_df: pd.DataFrame) -> pd.DataFrame:
    """Build point-in-time features for an uploaded CSV (supports Test.csv format or standalone CSVs)."""
    df = upload_df.copy()

    # If the CSV already includes precomputed history columns, only add origination features
    has_dates_and_ids = {"customer_id", "tbl_loan_id", "disbursement_date", "due_date"}.issubset(
        df.columns
    )
    if has_dates_and_ids:
        df = parse_dates(df)
        train_hist = _get_train_history_raw()
        if train_hist is not None:
            tr_part = train_hist.assign(_is_upload=0)
            up_part = df.assign(_is_upload=1, target=np.nan)
            combined = pd.concat([tr_part, up_part], ignore_index=True)
            combined = add_customer_history_dedup(combined, target_col="target", grace_days=0)
            df = combined[combined["_is_upload"] == 1].drop(columns=["_is_upload", "target"]).reset_index(drop=True)
        else:
            df = add_customer_history_dedup(df.assign(target=np.nan), target_col="target", grace_days=0)
    else:
        # Standalone CSV without dates/IDs: fill missing history columns with safe cold-start defaults
        zero_cols = ["cust_prev_loans", "cust_open_loans", "cust_settled_loans", "cust_prev_defaults", "cust_loans_last_30d"]
        nan_cols = [
            "cust_prev_default_rate",
            "cust_days_since_last_loan",
            "cust_tenure_days",
            "cust_amount_vs_prev_max",
            "cust_amount_vs_prev_mean",
            "cust_prev_type_changed",
        ]
        for c in zero_cols:
            if c not in df.columns:
                df[c] = 0.0
        for c in nan_cols:
            if c not in df.columns:
                df[c] = np.nan

    df = add_origination_features(df)
    return df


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


@app.post("/predict-batch")
async def predict_batch(
    file: UploadFile = File(...),
    response_format: Literal["json", "csv"] = Query(default="json"),
    preview_limit: int = Query(default=50, ge=1, le=500),
):
    scorer = _get_scorer()
    raw_bytes = await file.read()
    try:
        upload_df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not parse CSV file: {exc}") from exc

    missing = REQUIRED_BATCH_COLS - set(upload_df.columns)
    if missing:
        raise HTTPException(
            status_code=422,
            detail=f"CSV is missing required columns: {sorted(missing)}",
        )
    if len(upload_df) == 0:
        raise HTTPException(status_code=422, detail="Uploaded CSV contains 0 rows")

    feat_df = _prepare_batch_features(upload_df)

    # Identify zero-funded rows (not scored; zero lender exposure) and out-of-domain rows
    is_funded = pd.to_numeric(upload_df["Amount_Funded_By_Lender"], errors="coerce").fillna(0) > 0
    known_lenders = set(scorer.bundle.get("active_lenders", [])) | {245684}
    known_types = set(scorer.keep_loan_types)
    countries = (
        upload_df["country_id"].astype(str)
        if "country_id" in upload_df.columns
        else pd.Series(["Kenya"] * len(upload_df))
    )
    out_of_domain = (
        (countries.str.lower() != "kenya")
        | (~upload_df["lender_id"].isin(known_lenders))
        | (~upload_df["loan_type"].astype(str).isin(known_types))
    )

    preds = scorer.predict_batch(feat_df)

    # Mask zero-funded rows cleanly as "Skipped (Zero Funded)"
    result_df = pd.DataFrame(
        {
            "ID": upload_df["ID"].astype(str) if "ID" in upload_df.columns else [f"ROW_{i}" for i in range(len(upload_df))],
            "country_id": countries,
            "lender_id": upload_df["lender_id"].astype(int),
            "loan_type": upload_df["loan_type"].astype(str),
            "Total_Amount": pd.to_numeric(upload_df["Total_Amount"], errors="coerce"),
            "duration": pd.to_numeric(upload_df["duration"], errors="coerce"),
            "is_funded": is_funded.values,
            "out_of_domain": out_of_domain.values,
            "default_probability": np.where(is_funded, preds["default_probability"], np.nan),
            "credit_score": np.where(is_funded, preds["credit_score"], np.nan),
            "risk_band": np.where(is_funded, preds["risk_band"], None),
            "decision": np.where(is_funded, preds["decision"], "Skipped (Zero Funded)"),
        }
    )

    if response_format == "csv":
        buf = io.StringIO()
        result_df.to_csv(buf, index=False)
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=scored_loans.csv"},
        )

    scored_mask = result_df["is_funded"]
    decision_counts = result_df["decision"].value_counts().to_dict()
    mean_pd = (
        round(float(result_df.loc[scored_mask, "default_probability"].mean()), 4)
        if scored_mask.any()
        else None
    )

    preview_rows = [
        BatchRowPreview(
            id=str(r["ID"]),
            country_id=str(r["country_id"]),
            lender_id=int(r["lender_id"]),
            loan_type=str(r["loan_type"]),
            total_amount=float(r["Total_Amount"]),
            duration=float(r["duration"]),
            is_funded=bool(r["is_funded"]),
            out_of_domain=bool(r["out_of_domain"]),
            default_probability=(
                round(float(r["default_probability"]), 4) if pd.notna(r["default_probability"]) else None
            ),
            credit_score=int(r["credit_score"]) if pd.notna(r["credit_score"]) else None,
            risk_band=str(r["risk_band"]) if pd.notna(r["risk_band"]) else None,
            decision=str(r["decision"]),
        )
        for _, r in result_df.head(preview_limit).iterrows()
    ]

    return BatchPredictionResponse(
        total_rows=int(len(result_df)),
        scored_rows=int(scored_mask.sum()),
        zero_funded_rows=int((~scored_mask).sum()),
        out_of_domain_rows=int(result_df["out_of_domain"].sum()),
        decision_counts={str(k): int(v) for k, v in decision_counts.items()},
        mean_default_probability=mean_pd,
        preview=preview_rows,
        model_version=scorer.bundle.get("version", "1.0.0"),
    )
