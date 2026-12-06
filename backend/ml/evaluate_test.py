"""Batch stress-testing, sanity checks, and scoring on unlabeled data/Test.csv."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.ml.features import build_test_dataset
from backend.ml.predictor import CreditScorer


def run_test_csv_audit() -> pd.DataFrame:
    t0 = time.perf_counter()
    train_raw = pd.read_csv(ROOT / "data" / "Train.csv")
    test_raw = pd.read_csv(ROOT / "data" / "Test.csv")

    print(f"Loaded Train ({len(train_raw):,}) and Test ({len(test_raw):,})")
    test_feat = build_test_dataset(train_raw, test_raw, grace_days=0)
    t_feat = time.perf_counter()

    scorer = CreditScorer(ROOT / "models" / "credit_model.joblib")
    preds = scorer.predict_batch(test_feat)
    t_pred = time.perf_counter()

    scored = pd.concat([test_feat, preds], axis=1)

    # 1. Integrity assertions
    assert len(scored) == len(test_raw), "Row count mismatch!"
    assert (scored["ID"].values == test_raw["ID"].values).all(), "ID alignment mismatch!"
    assert scored["default_probability"].notna().all(), "Found NaN probabilities!"
    assert np.isfinite(scored["default_probability"]).all(), "Found non-finite probabilities!"
    assert ((scored["default_probability"] > 0) & (scored["default_probability"] < 1)).all()
    assert ((scored["credit_score"] >= 300) & (scored["credit_score"] <= 850)).all()

    # 2. Training-serving parity check: verify single-row predict() == predict_batch()
    # Pick a funded 2024 Kenya returning borrower from Test.csv
    sample_candidates = scored[
        (scored["country_id"] == "Kenya")
        & (scored["disbursement_date"] >= "2024-01-01")
        & (scored["is_funded"] == 1)
        & (scored["cust_prev_loans"] > 0)
    ]
    sample_row = sample_candidates.iloc[0]
    # Reconstruct prev_max / prev_mean from the ratios for single-loan API payload check
    prev_max = (
        float(sample_row["Total_Amount"] / sample_row["cust_amount_vs_prev_max"])
        if pd.notna(sample_row["cust_amount_vs_prev_max"]) and sample_row["cust_amount_vs_prev_max"] > 0
        else None
    )
    prev_mean = (
        float(sample_row["Total_Amount"] / sample_row["cust_amount_vs_prev_mean"])
        if pd.notna(sample_row["cust_amount_vs_prev_mean"]) and sample_row["cust_amount_vs_prev_mean"] > 0
        else None
    )
    prev_loan_type = (
        str(sample_row["loan_type"])
        if sample_row["cust_prev_type_changed"] == 0
        else "__different__"
    )
    single_payload = {
        "total_amount": float(sample_row["Total_Amount"]),
        "amount_funded_by_lender": float(sample_row["Amount_Funded_By_Lender"]),
        "duration": float(sample_row["duration"]),
        "loan_type": str(sample_row["loan_type"]),
        "lender_id": int(sample_row["lender_id"]),
        "new_versus_repeat": str(sample_row["New_versus_Repeat"]),
        "cust_prev_loans": float(sample_row["cust_prev_loans"]),
        "cust_open_loans": float(sample_row["cust_open_loans"]),
        "cust_settled_loans": float(sample_row["cust_settled_loans"]),
        "cust_prev_defaults": float(sample_row["cust_prev_defaults"]),
        "cust_days_since_last_loan": (
            float(sample_row["cust_days_since_last_loan"])
            if pd.notna(sample_row["cust_days_since_last_loan"])
            else None
        ),
        "cust_tenure_days": (
            float(sample_row["cust_tenure_days"])
            if pd.notna(sample_row["cust_tenure_days"])
            else None
        ),
        "cust_loans_last_30d": float(sample_row["cust_loans_last_30d"]),
        "cust_prev_max_amount": prev_max,
        "cust_prev_mean_amount": prev_mean,
        "cust_prev_loan_type": prev_loan_type,
    }
    single_res = scorer.predict(single_payload)
    diff = abs(single_res["default_probability"] - float(sample_row["default_probability"]))
    assert diff < 1e-3, f"Single vs batch mismatch: {single_res['default_probability']} vs {sample_row['default_probability']}"

    print(
        f"\n[PASS] Scored all {len(scored):,} Test.csv rows cleanly "
        f"(features: {t_feat - t0:.2f}s, inference: {t_pred - t_feat:.2f}s)"
    )
    print(
        f"[PASS] Single-loan API vs Batch parity verified on {sample_row['ID']}: "
        f"single={single_res['default_probability']:.4f}, batch={sample_row['default_probability']:.4f}"
    )

    # 3. Domain & behavioral sanity checks on Test.csv
    scored["year"] = scored["disbursement_date"].dt.year
    scored["regime"] = np.where(scored["disbursement_date"] >= "2023-01-01", "2023-2024 (modern)", "2021-2022 (legacy)")

    print("\n--- 1. Overall Decision Distribution (All Test.csv) ---")
    print(
        scored.groupby("decision")
        .agg(
            loans=("ID", "size"),
            share=("ID", lambda s: len(s) / len(scored)),
            mean_pd=("default_probability", "mean"),
            mean_score=("credit_score", "mean"),
        )
        .reindex(["Approve", "Manual Review", "Decline"])
        .round(4)
    )

    print("\n--- 2. Breakdown by Country & Regime ---")
    print(
        scored.groupby(["country_id", "regime"])
        .agg(
            loans=("ID", "size"),
            mean_pd=("default_probability", "mean"),
            median_pd=("default_probability", "median"),
            approve_rate=("decision", lambda s: (s == "Approve").mean()),
            decline_rate=("decision", lambda s: (s == "Decline").mean()),
        )
        .round(4)
    )

    # Focus behavioral sanity checks on Kenya funded loans (the app's training domain)
    ke_funded = scored[(scored["country_id"] == "Kenya") & (scored["is_funded"] == 1)]
    ke_modern = ke_funded[ke_funded["disbursement_date"] >= "2023-01-01"]

    print("\n--- 3. Behavioral Sanity Check: New Loan vs Repeat Loan (Kenya Funded, 2023-2024) ---")
    nvr_tbl = (
        ke_modern.groupby("New_versus_Repeat")
        .agg(
            loans=("ID", "size"),
            mean_pd=("default_probability", "mean"),
            mean_score=("credit_score", "mean"),
            decline_rate=("decision", lambda s: (s == "Decline").mean()),
        )
        .round(4)
    )
    print(nvr_tbl)

    print("\n--- 4. Behavioral Sanity Check: Prior Defaults in Train.csv (Kenya Funded, 2023-2024) ---")
    ke_modern = ke_modern.copy()
    ke_modern["history_group"] = np.where(
        ke_modern["cust_settled_loans"] == 0,
        "No settled history",
        np.where(ke_modern["cust_prev_defaults"] > 0, "Has prior default(s)", "Clean repayment history"),
    )
    hist_tbl = (
        ke_modern.groupby("history_group")
        .agg(
            loans=("ID", "size"),
            mean_pd=("default_probability", "mean"),
            mean_score=("credit_score", "mean"),
            approve_rate=("decision", lambda s: (s == "Approve").mean()),
            decline_rate=("decision", lambda s: (s == "Decline").mean()),
        )
        .reindex(["Clean repayment history", "No settled history", "Has prior default(s)"])
        .round(4)
    )
    print(hist_tbl)

    print("\n--- 5. Unseen Categories & Zero-Funded Edge Cases in Test.csv ---")
    print("Zero-funded rows:", int((scored["is_funded"] == 0).sum()),
          "| mean PD:", round(float(scored.loc[scored["is_funded"] == 0, "default_probability"].mean()), 4))
    unseen_lenders = ~scored["lender_id"].isin(scorer.bundle["active_lenders"] + [245684])
    print("Unseen lender_id rows (Ghana):", int(unseen_lenders.sum()),
          "| mean PD:", round(float(scored.loc[unseen_lenders, "default_probability"].mean()), 4))

    # 4. Save scored predictions
    out_cols = [
        "ID",
        "customer_id",
        "country_id",
        "disbursement_date",
        "lender_id",
        "loan_type",
        "Total_Amount",
        "duration",
        "New_versus_Repeat",
        "is_funded",
        "raw_model_probability",
        "default_probability",
        "credit_score",
        "risk_band",
        "decision",
    ]
    out_path = ROOT / "data" / "processed" / "test_predictions.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scored[out_cols].to_csv(out_path, index=False)
    print(f"\nSaved scored Test.csv predictions to: {out_path}")
    return scored


if __name__ == "__main__":
    run_test_csv_audit()
