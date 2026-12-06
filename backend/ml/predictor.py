"""Production inference & per-applicant SHAP explanation wrapper for the credit scoring app."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import shap

from backend.ml.features import (
    FEATURE_COLS,
    apply_loan_type_bucket,
    build_single_loan_features,
)
from backend.ml.train import apply_platt_calibrator

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "credit_model.joblib"

# Human-readable labels for SHAP reason codes shown in the app UI
FEATURE_LABELS = {
    "is_repeat": "Repeat borrower status",
    "log_total_amount": "Loan amount",
    "log_amount_funded": "Lender funded amount",
    "log_amount_per_day": "Daily repayment burden (amount / duration)",
    "duration": "Loan duration (days)",
    "lender_share_clipped": "Lender funded share",
    "cust_prev_loans": "Prior loan count",
    "cust_open_loans": "Currently open loans",
    "cust_settled_loans": "Previously settled loans",
    "cust_prev_defaults": "Prior defaults",
    "cust_prev_default_rate": "Historical default rate",
    "cust_days_since_last_loan": "Days since last loan",
    "cust_tenure_days": "Customer tenure (days)",
    "cust_loans_last_30d": "Loans taken in last 30 days",
    "cust_amount_vs_prev_max": "Loan size vs past maximum",
    "cust_amount_vs_prev_mean": "Loan size vs past average",
    "cust_prev_type_changed": "Changed loan product type",
    "lender_id": "Lender",
    "duration_bucket": "Loan term bucket",
    "loan_type_bucketed": "Loan product type",
}


def _aggregate_shap_by_original_feature(
    feature_names: list[str],
    shap_values: np.ndarray,
    cat_cols: list[str],
    row_df: Any,
) -> list[dict[str, Any]]:
    """Sum one-hot SHAP values back to each original feature (exact by SHAP additivity).

    Prevents confusing UI reasons like 'loan_type_Type_1 = 0' when scoring a Type_7 loan.
    """
    grouped: dict[str, float] = {}
    for fname, val in zip(feature_names, shap_values):
        v = float(val)
        if fname.startswith("num__"):
            base = fname[len("num__") :]
        elif fname.startswith("cat__"):
            rest = fname[len("cat__") :]
            base = next((c for c in cat_cols if rest.startswith(f"{c}_")), rest)
        else:
            base = fname
        grouped[base] = grouped.get(base, 0.0) + v

    items = []
    for base, total_impact in grouped.items():
        if abs(total_impact) <= 1e-4:
            continue
        label = FEATURE_LABELS.get(base, base.replace("_", " "))
        if base in cat_cols:
            actual_val = row_df[base].iloc[0]
            label = f"{label} ({actual_val})"
        items.append(
            {
                "feature": base,
                "label": label,
                "impact_log_odds": round(total_impact, 4),
                "direction": "increases_risk" if total_impact > 0 else "decreases_risk",
            }
        )
    items.sort(key=lambda d: abs(d["impact_log_odds"]), reverse=True)
    return items


def _probability_to_credit_score(pd_prob: float) -> int:
    """Map calibrated probability of default to a familiar 300-850 credit score scale.

    Uses standard log-odds scaling anchored so PD=10% -> ~620, with ~50 points per doubling of odds.
    """
    p = float(np.clip(pd_prob, 1e-4, 1.0 - 1e-4))
    odds_good = (1.0 - p) / p
    score = 460.0 + (50.0 / np.log(2.0)) * np.log(odds_good)
    return int(np.clip(round(score), 300, 850))


class CreditScorer:
    """Loads the exported model bundle and scores individual loan applications with SHAP reasons."""

    def __init__(self, model_path: Path | str = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        self.bundle: dict[str, Any] = joblib.load(self.model_path)
        self.pipeline = self.bundle["pipeline"]
        self.calibrator = self.bundle["calibrator"]
        self.keep_loan_types: list[str] = self.bundle["keep_loan_types"]
        self.thresholds: dict[str, float] = self.bundle["thresholds"]
        self.pre = self.pipeline.named_steps["pre"]
        self.clf = self.pipeline.named_steps["clf"]
        self.feature_names = list(self.pre.get_feature_names_out())
        self.explainer = shap.TreeExplainer(self.clf)

    def predict(self, payload: dict[str, Any], top_k_reasons: int = 5) -> dict[str, Any]:
        """Score a single loan application dict and return PD, credit score, decision, and SHAP reasons."""
        X_df = build_single_loan_features(payload, self.keep_loan_types)
        raw_pd = float(self.pipeline.predict_proba(X_df)[:, 1][0])
        cal_pd = float(apply_platt_calibrator(self.calibrator, np.array([raw_pd]))[0])

        approve_max = self.thresholds["approve_max_pd"]
        review_max = self.thresholds["review_max_pd"]
        if cal_pd < approve_max:
            decision = "Approve"
            risk_band = "Low"
        elif cal_pd < review_max:
            decision = "Manual Review"
            risk_band = "Medium"
        else:
            decision = "Decline"
            risk_band = "High"

        # Per-applicant SHAP log-odds contributions, aggregated back to original features
        X_t = self.pre.transform(X_df)
        shap_vals = np.asarray(self.explainer.shap_values(X_t)).reshape(-1)
        reasons = _aggregate_shap_by_original_feature(
            self.feature_names,
            shap_vals,
            self.bundle["cat_cols"],
            X_df,
        )[:top_k_reasons]

        # Out-of-domain & business-rule warnings
        warnings: list[str] = []
        known_lenders = set(self.bundle.get("active_lenders", [])) | {245684}
        known_types = set(self.keep_loan_types)

        country = str(payload.get("country_id", "Kenya"))
        if country.lower() != "kenya":
            warnings.append(
                f"Country '{country}' is outside the Kenya (KES) training domain; treat score as directional only."
            )
        if int(payload["lender_id"]) not in known_lenders:
            warnings.append(
                f"Lender ID {payload['lender_id']} was not seen during training; lender effect defaults to neutral."
            )
        if str(payload["loan_type"]) not in known_types:
            warnings.append(
                f"Loan type '{payload['loan_type']}' is rare or unseen and was bucketed into 'Other'."
            )
        out_of_domain = len(warnings) > 0

        return {
            "default_probability": round(cal_pd, 4),
            "raw_model_probability": round(raw_pd, 4),
            "credit_score": _probability_to_credit_score(cal_pd),
            "risk_band": risk_band,
            "decision": decision,
            "top_reasons": reasons,
            "out_of_domain": out_of_domain,
            "warnings": warnings,
            "model_version": self.bundle.get("version", "1.0.0"),
        }

    def predict_batch(self, feat_df: Any) -> Any:
        """Vectorized batch scoring for a feature DataFrame (e.g. from build_test_dataset).

        Returns a DataFrame with raw_model_probability, default_probability, credit_score,
        risk_band, and decision aligned row-for-row with `feat_df`.
        """
        import pandas as pd

        X = feat_df.copy()
        if "loan_type_bucketed" not in X.columns:
            X["loan_type_bucketed"] = apply_loan_type_bucket(X["loan_type"], self.keep_loan_types)

        raw_pd = self.pipeline.predict_proba(X[FEATURE_COLS])[:, 1]
        cal_pd = apply_platt_calibrator(self.calibrator, raw_pd)

        approve_max = self.thresholds["approve_max_pd"]
        review_max = self.thresholds["review_max_pd"]
        decision = np.where(
            cal_pd < approve_max,
            "Approve",
            np.where(cal_pd < review_max, "Manual Review", "Decline"),
        )
        risk_band = np.where(
            cal_pd < approve_max,
            "Low",
            np.where(cal_pd < review_max, "Medium", "High"),
        )
        scores = np.array([_probability_to_credit_score(p) for p in cal_pd], dtype=int)

        return pd.DataFrame(
            {
                "raw_model_probability": np.round(raw_pd, 6),
                "default_probability": np.round(cal_pd, 6),
                "credit_score": scores,
                "risk_band": risk_band,
                "decision": decision,
            },
            index=feat_df.index,
        )
