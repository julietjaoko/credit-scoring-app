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


def _build_plain_english_summary(
    payload: dict[str, Any],
    reasons: list[dict[str, Any]],
    decision: str,
) -> list[str]:
    """Translate top SHAP factors into concise, underwriter- & customer-friendly sentences."""
    lines: list[str] = []
    total_amt = float(payload["total_amount"])
    prev_max = payload.get("cust_prev_max_amount")
    settled = int(payload.get("cust_settled_loans", 0) or 0)
    defaults = int(payload.get("cust_prev_defaults", 0) or 0)
    dur = int(round(float(payload["duration"])))
    is_new = "repeat" not in str(payload.get("new_versus_repeat", "")).lower()

    # Prioritize risk-increasing drivers on Review/Decline, and strongest protective drivers on Approve
    ordered = sorted(
        reasons,
        key=lambda r: (
            (0 if r["direction"] == "increases_risk" else 1)
            if decision != "Approve"
            else (0 if r["direction"] == "decreases_risk" else 1),
            -abs(r["impact_log_odds"]),
        ),
    )

    for r in ordered[:3]:
        feat = r["feature"]
        up = r["direction"] == "increases_risk"
        if feat == "is_repeat":
            lines.append(
                "First-time borrower with no established repayment track record on file."
                if is_new
                else "Verified repeat borrower status lowers baseline default risk."
            )
        elif feat in ("cust_prev_defaults", "cust_prev_default_rate"):
            if defaults > 0 and settled > 0:
                lines.append(
                    f"Prior repayment history includes {defaults} default(s) across {settled} settled loans ({defaults / settled:.0%})."
                )
            else:
                lines.append("Clean historical repayment record with zero prior defaults.")
        elif feat in ("cust_amount_vs_prev_max", "cust_amount_vs_prev_mean") and prev_max:
            ratio = total_amt / float(prev_max)
            lines.append(
                f"Requested principal is {ratio:.1f}× the borrower's highest previous loan."
                if up
                else f"Requested principal stays within the borrower's proven borrowing limit ({ratio:.1f}× past max)."
            )
        elif feat == "duration":
            lines.append(
                f"Loan term of {dur} days carries elevated repayment uncertainty."
                if up
                else f"Short {dur}-day repayment term supports lower default risk."
            )
        elif feat == "cust_days_since_last_loan":
            days = payload.get("cust_days_since_last_loan")
            if days is not None:
                lines.append(
                    f"Gap of {int(round(float(days)))} days since the last loan increases risk."
                    if up
                    else f"Recent borrowing activity ({int(round(float(days)))} days ago) signals active engagement."
                )
            else:
                lines.append("No recent borrowing cadence recorded on file.")
        elif feat == "loan_type_bucketed":
            lt = payload.get("loan_type", "selected product")
            lines.append(
                f"Selected product ({lt}) carries higher historical portfolio risk."
                if up
                else f"Selected product ({lt}) has lower historical portfolio default risk."
            )
        elif feat in ("cust_settled_loans", "cust_prev_loans"):
            lines.append(
                f"Limited completed loan history ({settled} settled) raises underwriting uncertainty."
                if up
                else f"Established track record ({settled} settled loans) strengthens creditworthiness."
            )
        else:
            lines.append(
                f"{r['label']} contributes upward default risk."
                if up
                else f"{r['label']} helps reduce overall default risk."
            )
    return lines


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

        counter_offers = (
            self.suggest_counter_offers(payload, cal_pd, decision)
            if decision != "Approve"
            else []
        )

        funded_amt = float(payload.get("amount_funded_by_lender", payload["total_amount"]))
        expected_loss = round(funded_amt * cal_pd, 2)
        repayment_prob = round(1.0 - cal_pd, 4)
        plain_summary = _build_plain_english_summary(payload, reasons, decision)

        return {
            "default_probability": round(cal_pd, 4),
            "repayment_probability": repayment_prob,
            "expected_loss": expected_loss,
            "raw_model_probability": round(raw_pd, 4),
            "credit_score": _probability_to_credit_score(cal_pd),
            "risk_band": risk_band,
            "decision": decision,
            "top_reasons": reasons,
            "plain_english_summary": plain_summary,
            "counter_offers": counter_offers,
            "out_of_domain": out_of_domain,
            "warnings": warnings,
            "model_version": self.bundle.get("version", "1.0.0"),
        }

    def suggest_counter_offers(
        self,
        payload: dict[str, Any],
        current_pd: float,
        current_decision: str,
        max_offers: int = 3,
    ) -> list[dict[str, Any]]:
        """Search realistic loan amount & duration adjustments in one vectorized batch call.

        Returns up to `max_offers` distinct counter-offers that meaningfully reduce default risk
        (prioritizing offers that upgrade the underwriting decision with minimal size reduction).
        """
        import pandas as pd

        orig_amt = float(payload["total_amount"])
        orig_funded = float(payload.get("amount_funded_by_lender", orig_amt))
        fund_ratio = np.clip(orig_funded / orig_amt, 0.05, 1.0) if orig_amt > 0 else 1.0
        orig_dur = int(round(float(payload["duration"])))

        # Build candidate (amount, duration) pairs: amount-only, duration-only, and combined
        amt_multipliers = [0.85, 0.70, 0.55, 0.40, 0.25]
        dur_options = [7, 14, 30, 60, 90]

        def _round_amt(val: float) -> float:
            step = 500.0 if val >= 5000 else 100.0
            return max(500.0, round(val / step) * step)

        seen_pairs: set[tuple[float, int]] = {(round(orig_amt, 2), orig_dur)}
        candidates: list[dict[str, Any]] = []

        def _add_candidate(new_amt: float, new_dur: int, kind: str) -> None:
            a = _round_amt(new_amt) if kind != "duration" else orig_amt
            key = (round(a, 2), int(new_dur))
            if key in seen_pairs or a <= 0 or new_dur < 1:
                return
            seen_pairs.add(key)
            new_funded = round(min(a, max(100.0, a * fund_ratio)), 2)
            cand_payload = {
                **payload,
                "total_amount": a,
                "amount_funded_by_lender": new_funded,
                "duration": int(new_dur),
            }
            candidates.append(
                {
                    "kind": kind,
                    "new_amt": a,
                    "new_funded": new_funded,
                    "new_dur": int(new_dur),
                    "payload": cand_payload,
                }
            )

        for mult in amt_multipliers:
            _add_candidate(orig_amt * mult, orig_dur, "amount")
        for d in dur_options:
            if d != orig_dur:
                _add_candidate(orig_amt, d, "duration")
        for mult in (0.75, 0.50, 0.35):
            for d in (7, 14, 30, 60):
                if d != orig_dur:
                    _add_candidate(orig_amt * mult, d, "combined")

        if not candidates:
            return []

        X_batch = pd.concat(
            [build_single_loan_features(c["payload"], self.keep_loan_types) for c in candidates],
            ignore_index=True,
        )
        raw_pds = self.pipeline.predict_proba(X_batch)[:, 1]
        cal_pds = apply_platt_calibrator(self.calibrator, raw_pds)

        approve_max = self.thresholds["approve_max_pd"]
        review_max = self.thresholds["review_max_pd"]
        tier_rank = {"Decline": 0, "Manual Review": 1, "Approve": 2}
        curr_rank = tier_rank.get(current_decision, 0)

        scored: list[dict[str, Any]] = []
        for c, new_pd in zip(candidates, cal_pds):
            new_pd_f = float(new_pd)
            pd_drop = current_pd - new_pd_f
            if pd_drop < 0.004:
                continue  # Ignore negligible noise (<0.4 percentage point improvement)

            new_dec = (
                "Approve"
                if new_pd_f < approve_max
                else ("Manual Review" if new_pd_f < review_max else "Decline")
            )
            changes = []
            if abs(c["new_amt"] - orig_amt) >= 1.0:
                changes.append(f"Loan amount: {orig_amt:,.0f} → {c['new_amt']:,.0f} KES")
            if c["new_dur"] != orig_dur:
                changes.append(f"Duration: {orig_dur}d → {c['new_dur']}d")

            if c["kind"] == "amount":
                title = f"Reduce principal to {c['new_amt']:,.0f} KES"
            elif c["kind"] == "duration":
                title = f"Adjust term to {c['new_dur']} days"
            else:
                title = f"{c['new_amt']:,.0f} KES over {c['new_dur']} days"

            scored.append(
                {
                    "kind": c["kind"],
                    "rank_gain": tier_rank[new_dec] - curr_rank,
                    "amt_keep_ratio": c["new_amt"] / max(orig_amt, 1.0),
                    "offer": {
                        "title": title,
                        "new_total_amount": round(c["new_amt"], 2),
                        "new_amount_funded_by_lender": round(c["new_funded"], 2),
                        "new_duration": c["new_dur"],
                        "new_default_probability": round(new_pd_f, 4),
                        "new_credit_score": _probability_to_credit_score(new_pd_f),
                        "new_decision": new_dec,
                        "pd_reduction": round(pd_drop, 4),
                        "changes": changes,
                    },
                }
            )

        if not scored:
            return []

        # Prefer: 1) decision tier upgrade, 2) highest PD reduction, 3) keeping larger loan amount
        scored.sort(
            key=lambda x: (
                x["rank_gain"],
                round(x["offer"]["pd_reduction"], 3),
                x["amt_keep_ratio"],
            ),
            reverse=True,
        )

        # Pick diverse best offers (at most one best per strategy kind first, then fill up to max_offers)
        chosen: list[dict[str, Any]] = []
        used_kinds: set[str] = set()
        used_keys: set[tuple[float, int]] = set()

        for item in scored:
            k = (item["offer"]["new_total_amount"], item["offer"]["new_duration"])
            if item["kind"] not in used_kinds and k not in used_keys:
                chosen.append(item["offer"])
                used_kinds.add(item["kind"])
                used_keys.add(k)
                if len(chosen) >= max_offers:
                    break

        if len(chosen) < max_offers:
            for item in scored:
                k = (item["offer"]["new_total_amount"], item["offer"]["new_duration"])
                if k not in used_keys:
                    chosen.append(item["offer"])
                    used_keys.add(k)
                    if len(chosen) >= max_offers:
                        break

        return chosen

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
