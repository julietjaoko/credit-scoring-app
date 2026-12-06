"""Origination-safe and point-in-time feature engineering for the credit scoring app.

Used identically during:
1. Batch training (from Train.csv -> model_df.parquet)
2. Single-loan live inference in the backend API (from a loan application dict)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CAT_COLS = ["lender_id", "duration_bucket", "loan_type_bucketed"]

ORIGINATION_NUM = [
    "duration",
    "lender_share_clipped",
    "log_total_amount",
    "log_amount_funded",
    "log_amount_per_day",
    "is_repeat",
]

HISTORY_NUM = [
    "cust_prev_loans",
    "cust_open_loans",
    "cust_settled_loans",
    "cust_prev_defaults",
    "cust_prev_default_rate",
    "cust_days_since_last_loan",
    "cust_tenure_days",
    "cust_loans_last_30d",
    "cust_amount_vs_prev_max",
    "cust_amount_vs_prev_mean",
    "cust_prev_type_changed",
]

NUM_COLS = ORIGINATION_NUM + HISTORY_NUM
FEATURE_COLS = CAT_COLS + NUM_COLS


def parse_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Convert disbursement_date and due_date columns to pandas datetime."""
    out = df.copy()
    out["disbursement_date"] = pd.to_datetime(out["disbursement_date"])
    out["due_date"] = pd.to_datetime(out["due_date"])
    return out


def fit_loan_type_levels(train_df: pd.DataFrame, min_count: int = 30) -> list[str]:
    """Learn loan_type categories with enough training support to keep separately.

    Must be fitted on the training window only to avoid leaking future product mixes.
    """
    counts = train_df["loan_type"].value_counts()
    return counts[counts >= min_count].index.tolist()


def apply_loan_type_bucket(series: pd.Series, keep_loan_types: list[str]) -> pd.Series:
    """Map rare or unseen loan types to 'Other'."""
    return series.where(series.isin(keep_loan_types), "Other")


def add_origination_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build features known strictly at loan origination (no post-disbursement leakage)."""
    out = df.copy()

    total_amt = pd.to_numeric(out["Total_Amount"], errors="coerce").clip(lower=0)
    funded_amt = pd.to_numeric(out["Amount_Funded_By_Lender"], errors="coerce").clip(lower=0)
    duration = pd.to_numeric(out["duration"], errors="coerce").clip(lower=1)

    # Derive lender share if omitted at inference time, and clip the single >1.0 anomaly
    if "Lender_portion_Funded" in out.columns and out["Lender_portion_Funded"].notna().all():
        lender_share = pd.to_numeric(out["Lender_portion_Funded"], errors="coerce")
    else:
        lender_share = np.where(total_amt > 0, funded_amt / total_amt, 0.0)

    out["log_total_amount"] = np.log1p(total_amt)
    out["log_amount_funded"] = np.log1p(funded_amt)
    out["lender_share_clipped"] = np.clip(lender_share, 0.0, 1.0)
    out["log_amount_per_day"] = np.log1p(total_amt / duration)

    out["duration_bucket"] = pd.cut(
        duration,
        bins=[-np.inf, 7, 14, 31, np.inf],
        labels=["weekly", "biweekly", "monthly", "other"],
    ).astype(str)

    # FIX: raw values are 'Repeat Loan' / 'New Loan' (previously .eq('repeat') produced all 0s)
    out["is_repeat"] = (
        out["New_versus_Repeat"]
        .astype(str)
        .str.lower()
        .str.contains("repeat", na=False)
        .astype(int)
    )
    return out


def add_customer_history_dedup(
    df: pd.DataFrame,
    target_col: str = "target",
    grace_days: int = 0,
) -> pd.DataFrame:
    """Compute point-in-time customer history at the unique tbl_loan_id level.

    Why deduplicate by tbl_loan_id first?
      Co-funded loans appear once per lender row (2,134 duplicate loan IDs in Train.csv).
      Aggregating to one row per loan prevents double-counting past loans and defaults.

    Point-in-time rules (strictly leak-free):
      - A past loan counts toward volume/tenure/max-amount only if disbursed strictly earlier.
      - Its default outcome counts only if due_date (+ grace_days) < this loan's disbursement_date
        AND its label is visible (not NaN).
    """
    agg_spec = {
        "customer_id": ("customer_id", "first"),
        "disbursement_date": ("disbursement_date", "first"),
        "due_date": ("due_date", "first"),
        "Total_Amount": ("Total_Amount", "first"),
        "loan_type": ("loan_type", "first"),
    }
    if target_col in df.columns:
        agg_spec["target_vis"] = (target_col, "max")

    loans = df.groupby("tbl_loan_id", as_index=False).agg(**agg_spec)
    if "target_vis" not in loans.columns:
        loans["target_vis"] = np.nan

    ns_per_day = 24 * 3600 * 10**9
    disb = loans["disbursement_date"].values.astype("datetime64[ns]").astype("int64")
    due = (
        (loans["due_date"] + pd.Timedelta(days=grace_days))
        .values.astype("datetime64[ns]")
        .astype("int64")
    )
    tgt = loans["target_vis"].to_numpy(dtype=float)
    amt = loans["Total_Amount"].to_numpy(dtype=float)
    ltype = loans["loan_type"].to_numpy()

    n = len(loans)
    prev_loans = np.zeros(n)
    open_loans = np.zeros(n)
    settled = np.zeros(n)
    defaults = np.zeros(n)
    days_since = np.full(n, np.nan)
    tenure = np.full(n, np.nan)
    last30 = np.zeros(n)
    prev_max = np.full(n, np.nan)
    prev_mean = np.full(n, np.nan)
    type_changed = np.full(n, np.nan)

    for _, idx in loans.groupby("customer_id").indices.items():
        d, u, t = disb[idx], due[idx], tgt[idx]

        order_d = np.argsort(d, kind="stable")
        d_s = d[order_d]
        a_s = amt[idx][order_d]
        lt_s = ltype[idx][order_d]

        # Count loans disbursed strictly before each loan
        k_disb = np.searchsorted(d_s, d, side="left")

        # Count loans whose due date passed strictly before each loan's disbursement
        order_u = np.argsort(u)
        u_s = u[order_u]
        known = ~np.isnan(t)
        cum_known = np.concatenate([[0], np.cumsum(known[order_u])])
        cum_def = np.concatenate([[0], np.cumsum(np.nan_to_num(t[order_u]))])
        k_due = np.searchsorted(u_s, d, side="left")

        prev_loans[idx] = k_disb
        open_loans[idx] = np.maximum(k_disb - k_due, 0)
        settled[idx] = cum_known[k_due]
        defaults[idx] = cum_def[k_due]

        has_prev = k_disb > 0
        km1 = np.maximum(k_disb - 1, 0)
        run_max = np.maximum.accumulate(a_s)
        cum_amt = np.concatenate([[0.0], np.cumsum(a_s)])

        days_since[idx] = np.where(has_prev, (d - d_s[km1]) / ns_per_day, np.nan)
        tenure[idx] = np.where(has_prev, (d - d_s[0]) / ns_per_day, np.nan)
        last30[idx] = k_disb - np.searchsorted(d_s, d - 30 * ns_per_day, side="left")
        prev_max[idx] = np.where(has_prev, run_max[km1], np.nan)
        prev_mean[idx] = np.where(has_prev, cum_amt[k_disb] / np.maximum(k_disb, 1), np.nan)
        type_changed[idx] = np.where(has_prev, (lt_s[km1] != ltype[idx]).astype(float), np.nan)

    hist = pd.DataFrame(
        {
            "tbl_loan_id": loans["tbl_loan_id"].values,
            "cust_prev_loans": prev_loans,
            "cust_open_loans": open_loans,
            "cust_settled_loans": settled,
            "cust_prev_defaults": defaults,
            "cust_prev_default_rate": np.where(
                settled > 0, defaults / np.maximum(settled, 1), np.nan
            ),
            "cust_days_since_last_loan": days_since,
            "cust_tenure_days": tenure,
            "cust_loans_last_30d": last30,
            "cust_amount_vs_prev_max": np.where(prev_max > 0, amt / prev_max, np.nan),
            "cust_amount_vs_prev_mean": np.where(prev_mean > 0, amt / prev_mean, np.nan),
            "cust_prev_type_changed": type_changed,
        }
    )
    return df.merge(hist, on="tbl_loan_id", how="left")


def build_training_dataset(raw_df: pd.DataFrame, grace_days: int = 0) -> pd.DataFrame:
    """End-to-end leak-free batch dataset builder for Train.csv -> model_df.parquet.

    Keeps disbursement_date, due_date, loan_type (raw), is_funded, and is_matured
    so modeling notebooks can create leak-free chronological splits without reloading Train.csv.
    """
    df = parse_dates(raw_df)
    df = add_customer_history_dedup(df, target_col="target", grace_days=grace_days)
    df = add_origination_features(df)

    data_end = df["disbursement_date"].max()
    df["is_funded"] = (df["Amount_Funded_By_Lender"] > 0).astype(int)
    df["is_matured"] = (df["due_date"] <= data_end).astype(int)

    keep_cols = [
        "tbl_loan_id",
        "disbursement_date",
        "due_date",
        "lender_id",
        "loan_type",
        "duration_bucket",
        *NUM_COLS,
        "is_funded",
        "is_matured",
        "target",
    ]
    return df[keep_cols].copy()


def build_test_dataset(
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    grace_days: int = 0,
) -> pd.DataFrame:
    """Build point-in-time features for unlabeled Test.csv using Train.csv + Test.csv history.

    Why concatenate Train + Test before computing history?
      - 98.4% of Kenya test loans belong to customers with earlier loans in Train.csv.
      - Ghana customers have multiple loans within Test.csv itself (label-free history).
      - Test rows have target = NaN automatically, so settled/default counts only come
        from earlier Train.csv loans whose due_date < test disbursement_date.
    """
    tr = parse_dates(train_raw).assign(_is_test=0)
    te = parse_dates(test_raw).assign(_is_test=1, target=np.nan)
    combined = pd.concat([tr, te], ignore_index=True)

    combined = add_customer_history_dedup(combined, target_col="target", grace_days=grace_days)
    combined = add_origination_features(combined)

    test_feat = combined[combined["_is_test"] == 1].copy()
    test_feat["is_funded"] = (test_feat["Amount_Funded_By_Lender"] > 0).astype(int)

    keep_cols = [
        "ID",
        "customer_id",
        "country_id",
        "tbl_loan_id",
        "disbursement_date",
        "due_date",
        "lender_id",
        "loan_type",
        "New_versus_Repeat",
        "Total_Amount",
        "Amount_Funded_By_Lender",
        "duration_bucket",
        *NUM_COLS,
        "is_funded",
    ]
    return test_feat[keep_cols].reset_index(drop=True)


def build_single_loan_features(
    payload: dict,
    keep_loan_types: list[str],
) -> pd.DataFrame:
    """Convert a single live loan application JSON/dict into a 1-row feature DataFrame.

    Missing history fields (for new applicants) become NaN, which XGBoost handles natively.
    """
    total_amount = float(payload["total_amount"])
    amount_funded = float(payload.get("amount_funded_by_lender", total_amount))
    duration = max(float(payload["duration"]), 1.0)
    loan_type = str(payload["loan_type"])
    lender_id = int(payload["lender_id"])
    new_vs_repeat = str(payload.get("new_versus_repeat", "New Loan"))

    prev_loans = float(payload.get("cust_prev_loans", 0))
    open_loans = float(payload.get("cust_open_loans", 0))
    settled_loans = float(payload.get("cust_settled_loans", 0))
    prev_defaults = float(payload.get("cust_prev_defaults", 0))
    prev_default_rate = (
        prev_defaults / settled_loans if settled_loans > 0 else np.nan
    )

    prev_max = payload.get("cust_prev_max_amount")
    prev_mean = payload.get("cust_prev_mean_amount")
    prev_loan_type = payload.get("cust_prev_loan_type")

    amt_vs_max = (
        total_amount / float(prev_max)
        if prev_loans > 0 and prev_max is not None and float(prev_max) > 0
        else np.nan
    )
    amt_vs_mean = (
        total_amount / float(prev_mean)
        if prev_loans > 0 and prev_mean is not None and float(prev_mean) > 0
        else np.nan
    )
    type_changed = (
        float(str(prev_loan_type) != loan_type)
        if prev_loans > 0 and prev_loan_type is not None
        else np.nan
    )

    row = pd.DataFrame(
        [
            {
                "lender_id": lender_id,
                "Total_Amount": total_amount,
                "Amount_Funded_By_Lender": amount_funded,
                "Lender_portion_Funded": (
                    amount_funded / total_amount if total_amount > 0 else 0.0
                ),
                "duration": duration,
                "loan_type": loan_type,
                "New_versus_Repeat": new_vs_repeat,
                "cust_prev_loans": prev_loans,
                "cust_open_loans": open_loans,
                "cust_settled_loans": settled_loans,
                "cust_prev_defaults": prev_defaults,
                "cust_prev_default_rate": prev_default_rate,
                "cust_days_since_last_loan": (
                    float(payload["cust_days_since_last_loan"])
                    if prev_loans > 0 and payload.get("cust_days_since_last_loan") is not None
                    else np.nan
                ),
                "cust_tenure_days": (
                    float(payload["cust_tenure_days"])
                    if prev_loans > 0 and payload.get("cust_tenure_days") is not None
                    else np.nan
                ),
                "cust_loans_last_30d": float(payload.get("cust_loans_last_30d", 0)),
                "cust_amount_vs_prev_max": amt_vs_max,
                "cust_amount_vs_prev_mean": amt_vs_mean,
                "cust_prev_type_changed": type_changed,
            }
        ]
    )

    row = add_origination_features(row)
    row["loan_type_bucketed"] = apply_loan_type_bucket(row["loan_type"], keep_loan_types)
    return row[FEATURE_COLS]
