# KrediDesk — Credit Underwriting & Risk Console

KrediDesk is an end-to-end credit risk scoring application combining a leak-free, calibrated XGBoost default model, a FastAPI backend with SQLite persistence, and a React underwriting console.

## Overview

The system evaluates micro- and SME-loan applications at origination, outputting a calibrated Probability of Default (PD), a 300–850 credit score, expected loss exposure in KES, an underwriting recommendation (`Approve`, `Manual Review`, or `Decline`), per-applicant SHAP risk drivers, and actionable counter-offers.

### Core Features

- **Single-Loan Underwriting:** Progressive loan origination form with instant derived ratios (daily repayment burden, lender funding share, historical default rate, loan size vs. past maximum) and strict Pydantic business-rule validation.
- **Customer ID Auto-Fill:** SQLite-backed lookup (`data/processed/credit_app.db`) seeded from historical loans so underwriters can populate a returning borrower's deduplicated point-in-time history by ID.
- **Counterfactual Counter-Offers:** For `Manual Review` and `Decline` outcomes, a vectorized search proposes lower-risk principal and duration adjustments with one-click apply and baseline delta comparison.
- **Explainability:** Aggregated per-applicant SHAP values (summing one-hot category dummies back to each original feature) paired with plain-English rationale bullets.
- **Decision Audit Log:** Persistent underwriting log supporting final decision recording, officer override tracking, notes, filtering, and printable memos.
- **Interactive Risk Policy Simulator:** Live holdout stress-testing of `Auto-Approve` and `Auto-Decline` PD thresholds across 955 matured out-of-time loans, alongside calibration quintiles and portfolio-wide SHAP importance.

## Model Design & Validation

All feature engineering lives in `backend/ml/features.py` and is shared identically between batch training and live inference to eliminate training-serving skew.

### Pipeline Safeguards

- **Origination-Only Features:** Post-origination columns (`Total_Amount_to_Repay`, `Lender_portion_to_be_repaid`) are excluded to prevent target leakage from late penalties.
- **Deduplicated Point-in-Time History:** Co-funded loans sharing a `tbl_loan_id` are collapsed to the unique loan level before computing prior counts, open loans, settled loans, defaults, tenure, and loan-size ratios strictly before each loan's `disbursement_date`.
- **Regime Weighting:** Historical loans from the 2022 `Type_1` volume burst are downweighted (`0.05`) relative to the modern 2023–2024 lending regime (`1.0`) using a regularized `XGBClassifier` (`max_depth=3`).
- **Matured-Only Chronological Evaluation & Calibration:** Unmatured (right-censored) loans whose `due_date` falls after the data snapshot are excluded from evaluation and calibration. Raw scores are recalibrated out-of-time with Platt scaling.

### Out-of-Time Holdout Metrics

Evaluated strictly out-of-time on funded, matured loans disbursed between `2024-09-25` and `2024-11-14` (955 loans, 117 defaults / 12.25% observed rate):

| Metric | Value | Benchmark |
| :--- | :---: | :--- |
| ROC-AUC | 0.648 | 0.500 random |
| PR-AUC | 0.193 | 0.123 random |
| Brier Score (Platt-calibrated) | 0.1077 | 0.1087 constant baseline |
| Quintile Risk Spread (Band 1 vs. Band 5) | 4.7% to 21.5% | 4.6x separation |

## Repository Structure

```text
credit-scoring-app/
├── backend/
│   ├── main.py                # FastAPI app and HTTP endpoints
│   ├── schemas.py             # Pydantic v2 request/response schemas and guardrails
│   ├── db.py                  # SQLite customer lookup and decision audit log
│   ├── requirements.txt       # Python dependencies
│   ├── ml/
│   │   ├── features.py        # Shared origination + point-in-time feature pipeline
│   │   ├── train.py           # Chronological evaluation, calibration, and model export
│   │   ├── predictor.py       # Live scorer, aggregated SHAP, and counter-offer engine
│   │   └── evaluate_test.py   # Offline batch validation against data/Test.csv
│   └── tests/
│       └── test_api.py        # End-to-end FastAPI test suite
├── frontend/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.js         # Dev proxy (/api -> http://127.0.0.1:8000)
│   └── src/
│       ├── App.jsx
│       ├── api.js
│       ├── styles.css
│       └── components/
│           ├── SingleLoanTab.jsx
│           ├── ScoreGauge.jsx
│           ├── CounterOfferCard.jsx
│           ├── ShapChart.jsx
│           ├── DecisionLogTab.jsx
│           └── ModelMetricsTab.jsx
├── models/
│   ├── credit_model.joblib    # Exported XGBoost pipeline, Platt calibrator, thresholds
│   ├── model_metadata.json    # Evaluation metrics and governance metadata
│   └── holdout_eval.json      # Holdout cohort scores powering the policy simulator
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_modeling.ipynb
└── data/
    ├── Train.csv
    ├── Test.csv
    └── processed/
        ├── model_df.parquet
        └── credit_app.db
```

## Getting Started

### Prerequisites

- Python 3.12+
- Node.js 20+ and npm

### 1. Backend Setup

```powershell
# Create and activate a virtual environment (if not already present)
python -m venv backend\venv
.\backend\venv\Scripts\Activate.ps1

# Install Python dependencies
pip install -r backend\requirements.txt
```

### 2. Frontend Setup

```powershell
cd frontend
npm install
cd ..
```

### 3. Run the Application Locally

Start the FastAPI backend in one terminal (from the project root):

```powershell
.\backend\venv\Scripts\uvicorn.exe backend.main:app --reload --port 8000
```

Start the Vite frontend in a second terminal:

```powershell
cd frontend
npm run dev
```

Open `http://localhost:5173` in your browser. Interactive API docs are available at `http://127.0.0.1:8000/docs`.

## Model Training, Testing & Validation

```powershell
# Retrain model, run chronological evaluation, and export models/credit_model.joblib
.\backend\venv\Scripts\python.exe backend\ml\train.py

# Run offline batch validation and sanity checks against data/Test.csv
.\backend\venv\Scripts\python.exe backend\ml\evaluate_test.py

# Run backend API test suite
$env:PYTHONPATH="."; .\backend\venv\Scripts\python.exe -m pytest -v backend\tests\test_api.py

# Build production frontend bundle
cd frontend; npm run build
```

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health and loaded model version |
| `GET` | `/model-info` | Governance metadata, active lenders, loan types, and holdout charts |
| `GET` | `/sample-applicants` | Preset borrower profiles for quick evaluation |
| `POST` | `/predict` | Score a loan application; returns PD, credit score, expected loss, SHAP drivers, and counter-offers |
| `GET` | `/customers/search` | Search historical borrowers by `customer_id` prefix |
| `GET` | `/customers/{customer_id}` | Fetch deduplicated history for a specific customer |
| `GET` | `/decisions` | List saved underwriting decisions from SQLite |
| `POST` | `/decisions` | Persist a scored decision with final disposition and officer notes |
| `DELETE` | `/decisions/{decision_id}` | Remove an entry from the decision log |
| `GET` | `/policy-simulation` | Simulate custom `approve_max` and `review_max` cutoffs on the holdout cohort |
