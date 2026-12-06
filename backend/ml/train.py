"""Training, chronological evaluation, calibration, and model export for the credit scoring app."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from scipy.optimize import brentq
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.ml.features import (
    CAT_COLS,
    FEATURE_COLS,
    NUM_COLS,
    apply_loan_type_bucket,
    build_training_dataset,
    fit_loan_type_levels,
)

# Regime & modeling configuration
BURST_END = pd.Timestamp("2023-01-01")
BURST_WEIGHT = 0.05  # Downweight the extinct 2022 Type_1 burst relative to 2023-2024 loans

# Honest out-of-time evaluation splits (all strictly matured)
EVAL_TRAIN_CUTOFF = pd.Timestamp("2024-08-01")
EVAL_CAL_CUTOFF = pd.Timestamp("2024-09-25")

# Production deployment split: base XGBoost trains up to Sep 1, Platt calibrates on Sep 1 -> Nov 14 matured loans
PROD_BASE_CUTOFF = pd.Timestamp("2024-09-01")

# Risk decision thresholds (calibrated probability of default, tuned to the ~10.6% modern portfolio base rate)
APPROVE_MAX_PD = 0.085
REVIEW_MAX_PD = 0.14


def make_xgb_pipeline() -> Pipeline:
    """Create the regularized XGBoost pipeline used for both evaluation and production."""
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT_COLS),
            ("num", "passthrough", NUM_COLS),
        ]
    )
    clf = XGBClassifier(
        n_estimators=250,
        learning_rate=0.03,
        max_depth=3,
        min_child_weight=12,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        reg_alpha=1.0,
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=4,
    )
    return Pipeline([("pre", pre), ("clf", clf)])


def to_log_odds(probs: np.ndarray) -> np.ndarray:
    """Convert probabilities in (0, 1) to clipped log-odds for Platt scaling."""
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def fit_platt_calibrator(raw_probs: np.ndarray, y_true: np.ndarray) -> LogisticRegression:
    """Fit Platt scaling (2-parameter logistic recalibration on log-odds)."""
    z = to_log_odds(raw_probs).reshape(-1, 1)
    cal = LogisticRegression(C=1e6, solver="lbfgs")
    cal.fit(z, np.asarray(y_true, dtype=int))
    return cal


def apply_platt_calibrator(calibrator: LogisticRegression, raw_probs: np.ndarray) -> np.ndarray:
    """Map raw XGBoost probabilities to calibrated default probabilities."""
    z = to_log_odds(raw_probs).reshape(-1, 1)
    return calibrator.predict_proba(z)[:, 1]


def regime_sample_weights(disbursement_dates: pd.Series, burst_weight: float = BURST_WEIGHT) -> np.ndarray:
    """Assign weight 1.0 to the 2023+ regime and `burst_weight` to the 2022 Type_1 burst."""
    return np.where(disbursement_dates >= BURST_END, 1.0, burst_weight)


def calibration_table(y: np.ndarray, p: np.ndarray, bins: int = 5) -> pd.DataFrame:
    """Group loans into equal-sized risk bands (1 = lowest risk) and compare predicted vs observed default rates."""
    t = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    t["risk_band"] = pd.qcut(t["p"].rank(method="first"), bins, labels=False) + 1
    return (
        t.groupby("risk_band")
        .agg(
            loans=("y", "size"),
            mean_predicted=("p", "mean"),
            observed_default_rate=("y", "mean"),
            min_pd=("p", "min"),
            max_pd=("p", "max"),
        )
        .round(4)
    )


def decision_band_summary(y: np.ndarray, p: np.ndarray) -> pd.DataFrame:
    """Evaluate business decision tiers (Approve / Review / Decline) on an out-of-time sample."""
    tier = np.where(p < APPROVE_MAX_PD, "Approve", np.where(p < REVIEW_MAX_PD, "Manual Review", "Decline"))
    t = pd.DataFrame({"tier": tier, "y": np.asarray(y), "p": np.asarray(p)})
    order = ["Approve", "Manual Review", "Decline"]
    out = (
        t.groupby("tier")
        .agg(
            loans=("y", "size"),
            share=("y", lambda s: len(s) / len(t)),
            defaults=("y", "sum"),
            observed_default_rate=("y", "mean"),
            mean_predicted_pd=("p", "mean"),
        )
        .reindex(order)
        .fillna(0)
        .round(4)
    )
    return out


def run_evaluation(df: pd.DataFrame) -> dict:
    """Run strictly chronological, matured-only evaluation comparing unweighted vs regime-weighted + Platt."""
    funded = df["is_funded"] == 1
    matured = df["is_matured"] == 1

    tr = df[(df["disbursement_date"] < EVAL_TRAIN_CUTOFF) & (df["due_date"] <= EVAL_TRAIN_CUTOFF) & funded].copy()
    cal = df[
        (df["disbursement_date"] >= EVAL_TRAIN_CUTOFF)
        & (df["disbursement_date"] < EVAL_CAL_CUTOFF)
        & (df["due_date"] <= EVAL_CAL_CUTOFF)
        & funded
    ].copy()
    ev = df[(df["disbursement_date"] >= EVAL_CAL_CUTOFF) & funded & matured].copy()

    keep_types = fit_loan_type_levels(tr, min_count=30)
    for part in (tr, cal, ev):
        part["loan_type_bucketed"] = apply_loan_type_bucket(part["loan_type"], keep_types)

    # Compare unweighted vs burst-downweighted (w=0.05) on the combined Aug-Nov matured test set
    te_full = pd.concat([cal, ev], ignore_index=True)

    comparison = {}
    for label, bw in [("unweighted_all_history", 1.0), ("regime_weighted_0.05", BURST_WEIGHT)]:
        pipe = make_xgb_pipeline()
        w = regime_sample_weights(tr["disbursement_date"], burst_weight=bw)
        pipe.fit(tr[FEATURE_COLS], tr["target"], clf__sample_weight=w)
        p_full = pipe.predict_proba(te_full[FEATURE_COLS])[:, 1]
        comparison[label] = {
            "roc_auc": round(float(roc_auc_score(te_full["target"], p_full)), 4),
            "pr_auc": round(float(average_precision_score(te_full["target"], p_full)), 4),
            "brier_raw": round(float(brier_score_loss(te_full["target"], p_full)), 4),
            "mean_pred_raw": round(float(p_full.mean()), 4),
        }

    # Detailed evaluation of the chosen regime-weighted model + matured Platt calibration
    pipe = make_xgb_pipeline()
    w = regime_sample_weights(tr["disbursement_date"], burst_weight=BURST_WEIGHT)
    pipe.fit(tr[FEATURE_COLS], tr["target"], clf__sample_weight=w)

    p_cal_raw = pipe.predict_proba(cal[FEATURE_COLS])[:, 1]
    p_ev_raw = pipe.predict_proba(ev[FEATURE_COLS])[:, 1]

    platt = fit_platt_calibrator(p_cal_raw, cal["target"].values)
    p_ev_cal = apply_platt_calibrator(platt, p_ev_raw)

    # Intercept-only shift for comparison
    z_cal = to_log_odds(p_cal_raw)
    z_ev = to_log_odds(p_ev_raw)
    b_shift = brentq(
        lambda b: (1.0 / (1.0 + np.exp(-(z_cal + b)))).mean() - cal["target"].mean(),
        -10.0,
        10.0,
    )
    p_ev_shift = 1.0 / (1.0 + np.exp(-(z_ev + b_shift)))

    const_brier = float(brier_score_loss(ev["target"], np.full(len(ev), cal["target"].mean())))

    # Compute top SHAP features on the out-of-time evaluation set
    pre = pipe.named_steps["pre"]
    X_ev_t = pre.transform(ev[FEATURE_COLS])
    feat_names = list(pre.get_feature_names_out())
    explainer = shap.TreeExplainer(pipe.named_steps["clf"])
    shap_vals = explainer.shap_values(X_ev_t)
    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    top_idx = np.argsort(-mean_abs_shap)[:10]
    top_shap = [
        {"feature": feat_names[i], "mean_abs_shap": round(float(mean_abs_shap[i]), 4)}
        for i in top_idx
    ]

    cal_tbl = calibration_table(ev["target"].values, p_ev_cal)
    tier_tbl = decision_band_summary(ev["target"].values, p_ev_cal)

    return {
        "split_sizes": {
            "train_rows": int(len(tr)),
            "train_defaults": int(tr["target"].sum()),
            "cal_rows": int(len(cal)),
            "cal_defaults": int(cal["target"].sum()),
            "cal_default_rate": round(float(cal["target"].mean()), 4),
            "eval_rows": int(len(ev)),
            "eval_defaults": int(ev["target"].sum()),
            "eval_default_rate": round(float(ev["target"].mean()), 4),
        },
        "regime_comparison_aug_nov": comparison,
        "eval_metrics_sep25_nov14": {
            "roc_auc": round(float(roc_auc_score(ev["target"], p_ev_cal)), 4),
            "pr_auc": round(float(average_precision_score(ev["target"], p_ev_cal)), 4),
            "brier_raw": round(float(brier_score_loss(ev["target"], p_ev_raw)), 4),
            "brier_platt": round(float(brier_score_loss(ev["target"], p_ev_cal)), 4),
            "brier_intercept_shift": round(float(brier_score_loss(ev["target"], p_ev_shift)), 4),
            "brier_constant_cal_rate": round(const_brier, 4),
            "platt_slope_a": round(float(platt.coef_[0][0]), 4),
            "platt_intercept_b": round(float(platt.intercept_[0]), 4),
            "mean_pred_raw": round(float(p_ev_raw.mean()), 4),
            "mean_pred_platt": round(float(p_ev_cal.mean()), 4),
            "observed_default_rate": round(float(ev["target"].mean()), 4),
        },
        "calibration_bands": cal_tbl.reset_index().to_dict(orient="records"),
        "decision_tiers": tier_tbl.reset_index().to_dict(orient="records"),
        "top_shap_features": top_shap,
    }


def train_and_export_production_bundle(df: pd.DataFrame, models_dir: Path, eval_report: dict) -> dict:
    """Fit the final deployment model + out-of-time Platt calibrator and save to models/."""
    funded = df["is_funded"] == 1
    matured = df["is_matured"] == 1

    tr_prod = df[(df["disbursement_date"] < PROD_BASE_CUTOFF) & (df["due_date"] <= PROD_BASE_CUTOFF) & funded].copy()
    cal_prod = df[(df["disbursement_date"] >= PROD_BASE_CUTOFF) & funded & matured].copy()

    keep_types = fit_loan_type_levels(tr_prod, min_count=30)
    tr_prod["loan_type_bucketed"] = apply_loan_type_bucket(tr_prod["loan_type"], keep_types)
    cal_prod["loan_type_bucketed"] = apply_loan_type_bucket(cal_prod["loan_type"], keep_types)

    pipe = make_xgb_pipeline()
    w = regime_sample_weights(tr_prod["disbursement_date"], burst_weight=BURST_WEIGHT)
    pipe.fit(tr_prod[FEATURE_COLS], tr_prod["target"], clf__sample_weight=w)

    cal_raw = pipe.predict_proba(cal_prod[FEATURE_COLS])[:, 1]
    platt = fit_platt_calibrator(cal_raw, cal_prod["target"].values)
    cal_adj = apply_platt_calibrator(platt, cal_raw)

    active_lenders = sorted(int(x) for x in df[df["disbursement_date"] >= BURST_END]["lender_id"].unique())
    active_loan_types = sorted(str(x) for x in keep_types)

    bundle = {
        "pipeline": pipe,
        "calibrator": platt,
        "keep_loan_types": keep_types,
        "feature_cols": FEATURE_COLS,
        "cat_cols": CAT_COLS,
        "num_cols": NUM_COLS,
        "thresholds": {
            "approve_max_pd": APPROVE_MAX_PD,
            "review_max_pd": REVIEW_MAX_PD,
        },
        "active_lenders": active_lenders,
        "active_loan_types": active_loan_types,
        "version": "1.0.0",
    }

    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "credit_model.joblib"
    joblib.dump(bundle, model_path)

    metadata = {
        "version": bundle["version"],
        "model_path": str(model_path.relative_to(ROOT)).replace("\\", "/"),
        "feature_cols": FEATURE_COLS,
        "keep_loan_types": keep_types,
        "active_lenders": active_lenders,
        "thresholds": bundle["thresholds"],
        "production_fit": {
            "base_cutoff": str(PROD_BASE_CUTOFF.date()),
            "base_train_rows": int(len(tr_prod)),
            "base_train_defaults": int(tr_prod["target"].sum()),
            "burst_weight": BURST_WEIGHT,
            "cal_rows": int(len(cal_prod)),
            "cal_defaults": int(cal_prod["target"].sum()),
            "cal_observed_rate": round(float(cal_prod["target"].mean()), 4),
            "cal_mean_pred_after_platt": round(float(cal_adj.mean()), 4),
            "platt_slope_a": round(float(platt.coef_[0][0]), 4),
            "platt_intercept_b": round(float(platt.intercept_[0]), 4),
        },
        "evaluation": eval_report,
    }

    meta_path = models_dir / "model_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def main() -> None:
    parquet_path = ROOT / "data" / "processed" / "model_df.parquet"
    if not parquet_path.exists():
        raw = pd.read_csv(ROOT / "data" / "Train.csv")
        df = build_training_dataset(raw)
        parquet_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(parquet_path, index=False)
    else:
        df = pd.read_parquet(parquet_path)

    eval_report = run_evaluation(df)
    metadata = train_and_export_production_bundle(df, ROOT / "models", eval_report)

    print("=== Evaluation Summary (Out-of-Time, Funded & Matured Only) ===")
    print(json.dumps(eval_report, indent=2))
    print("\n=== Production Bundle Exported ===")
    print(json.dumps(metadata["production_fit"], indent=2))


if __name__ == "__main__":
    main()
