"""Pydantic request and response schemas for the Credit Scoring API."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class LoanApplicationRequest(BaseModel):
    """Input payload for scoring a single loan application."""

    # Required origination fields
    total_amount: float = Field(..., gt=0, description="Total loan principal requested (KES)")
    amount_funded_by_lender: float = Field(
        ..., gt=0, description="Amount funded directly by lender (must be > 0)"
    )
    duration: int = Field(..., ge=1, le=730, description="Loan duration in days")
    loan_type: str = Field(..., min_length=1, examples=["Type_7"])
    lender_id: int = Field(..., examples=[267278])
    new_versus_repeat: Literal["New Loan", "Repeat Loan"] = "New Loan"
    country_id: str = Field(
        default="Kenya",
        description="Country of origination (model trained on Kenya KES loans)",
    )

    # Optional point-in-time borrower history (defaults represent a first-time applicant)
    cust_prev_loans: int = Field(default=0, ge=0)
    cust_open_loans: int = Field(default=0, ge=0)
    cust_settled_loans: int = Field(default=0, ge=0)
    cust_prev_defaults: int = Field(default=0, ge=0)
    cust_days_since_last_loan: Optional[float] = Field(default=None, ge=0)
    cust_tenure_days: Optional[float] = Field(default=None, ge=0)
    cust_loans_last_30d: int = Field(default=0, ge=0)
    cust_prev_max_amount: Optional[float] = Field(default=None, gt=0)
    cust_prev_mean_amount: Optional[float] = Field(default=None, gt=0)
    cust_prev_loan_type: Optional[str] = None

    @model_validator(mode="after")
    def validate_business_rules(self) -> "LoanApplicationRequest":
        if self.amount_funded_by_lender > self.total_amount:
            raise ValueError("amount_funded_by_lender cannot exceed total_amount")
        if self.cust_settled_loans > self.cust_prev_loans:
            raise ValueError("cust_settled_loans cannot exceed cust_prev_loans")
        if self.cust_prev_defaults > self.cust_settled_loans:
            raise ValueError("cust_prev_defaults cannot exceed cust_settled_loans")
        if self.cust_open_loans > self.cust_prev_loans:
            raise ValueError("cust_open_loans cannot exceed cust_prev_loans")
        return self


class ShapReason(BaseModel):
    feature: str
    label: str
    impact_log_odds: float
    direction: Literal["increases_risk", "decreases_risk"]


class PredictionResponse(BaseModel):
    default_probability: float
    raw_model_probability: float
    credit_score: int
    risk_band: Literal["Low", "Medium", "High"]
    decision: Literal["Approve", "Manual Review", "Decline"]
    top_reasons: list[ShapReason]
    out_of_domain: bool
    warnings: list[str]
    model_version: str


class BatchRowPreview(BaseModel):
    id: str
    country_id: str
    lender_id: int
    loan_type: str
    total_amount: float
    duration: float
    is_funded: bool
    out_of_domain: bool
    default_probability: Optional[float]
    credit_score: Optional[int]
    risk_band: Optional[str]
    decision: str


class BatchPredictionResponse(BaseModel):
    total_rows: int
    scored_rows: int
    zero_funded_rows: int
    out_of_domain_rows: int
    decision_counts: dict[str, int]
    mean_default_probability: Optional[float]
    preview: list[BatchRowPreview]
    model_version: str
