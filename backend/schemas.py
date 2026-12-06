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


class CounterOffer(BaseModel):
    title: str
    new_total_amount: float
    new_amount_funded_by_lender: float
    new_duration: int
    new_default_probability: float
    new_credit_score: int
    new_decision: Literal["Approve", "Manual Review", "Decline"]
    pd_reduction: float
    changes: list[str]


class PredictionResponse(BaseModel):
    default_probability: float
    raw_model_probability: float
    credit_score: int
    risk_band: Literal["Low", "Medium", "High"]
    decision: Literal["Approve", "Manual Review", "Decline"]
    top_reasons: list[ShapReason]
    counter_offers: list[CounterOffer]
    out_of_domain: bool
    warnings: list[str]
    model_version: str
