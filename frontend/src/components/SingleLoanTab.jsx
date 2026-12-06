import React, { useEffect, useState } from "react";
import { predictSingleLoan } from "../api";
import ScoreGauge from "./ScoreGauge";
import ShapChart from "./ShapChart";

const DEFAULT_FORM = {
  total_amount: 6000,
  amount_funded_by_lender: 6000,
  duration: 7,
  loan_type: "Type_7",
  lender_id: 267278,
  new_versus_repeat: "Repeat Loan",
  country_id: "Kenya",
  cust_prev_loans: 5,
  cust_open_loans: 0,
  cust_settled_loans: 5,
  cust_prev_defaults: 0,
  cust_days_since_last_loan: 14,
  cust_tenure_days: 120,
  cust_loans_last_30d: 1,
  cust_prev_max_amount: 8000,
  cust_prev_mean_amount: 5500,
  cust_prev_loan_type: "Type_7",
};

function toPayload(f) {
  const isRepeat = f.new_versus_repeat === "Repeat Loan";
  const prevLoans = isRepeat ? Number(f.cust_prev_loans || 0) : 0;
  const optNum = (v) => (v === "" || v === null || v === undefined ? null : Number(v));

  return {
    total_amount: Number(f.total_amount),
    amount_funded_by_lender: Number(f.amount_funded_by_lender),
    duration: Number(f.duration),
    loan_type: f.loan_type,
    lender_id: Number(f.lender_id),
    new_versus_repeat: f.new_versus_repeat,
    country_id: f.country_id,
    cust_prev_loans: prevLoans,
    cust_open_loans: prevLoans > 0 ? Number(f.cust_open_loans || 0) : 0,
    cust_settled_loans: prevLoans > 0 ? Number(f.cust_settled_loans || 0) : 0,
    cust_prev_defaults: prevLoans > 0 ? Number(f.cust_prev_defaults || 0) : 0,
    cust_days_since_last_loan: prevLoans > 0 ? optNum(f.cust_days_since_last_loan) : null,
    cust_tenure_days: prevLoans > 0 ? optNum(f.cust_tenure_days) : null,
    cust_loans_last_30d: prevLoans > 0 ? Number(f.cust_loans_last_30d || 0) : 0,
    cust_prev_max_amount: prevLoans > 0 ? optNum(f.cust_prev_max_amount) : null,
    cust_prev_mean_amount: prevLoans > 0 ? optNum(f.cust_prev_mean_amount) : null,
    cust_prev_loan_type: prevLoans > 0 && f.cust_prev_loan_type ? f.cust_prev_loan_type : null,
  };
}

export default function SingleLoanTab({ samples, modelInfo }) {
  const [form, setForm] = useState(DEFAULT_FORM);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [activeSample, setActiveSample] = useState(null);

  const lenders = modelInfo?.active_lenders?.length
    ? modelInfo.active_lenders
    : [267278, 251804, 267277];
  const loanTypes = modelInfo?.keep_loan_types?.length
    ? modelInfo.keep_loan_types
    : ["Type_7", "Type_4", "Type_5", "Type_10", "Type_9", "Type_1"];

  const runScore = async (formState) => {
    setLoading(true);
    setError("");
    try {
      const data = await predictSingleLoan(toPayload(formState));
      setResult(data);
    } catch (err) {
      setError(err.message || "Failed to score application");
    } finally {
      setLoading(false);
    }
  };

  // Auto-score the first sample on mount so the user sees an immediate live result
  useEffect(() => {
    if (samples.length > 0 && !result) {
      const first = samples[0];
      const merged = { ...DEFAULT_FORM, ...first.payload };
      setForm(merged);
      setActiveSample(first.name);
      runScore(merged);
    }
  }, [samples]);

  const updateField = (key, value) => {
    setActiveSample(null);
    setForm((prev) => ({ ...prev, [key]: value }));
  };

  const applySample = (sample) => {
    const merged = {
      ...DEFAULT_FORM,
      cust_prev_loans: 0,
      cust_open_loans: 0,
      cust_settled_loans: 0,
      cust_prev_defaults: 0,
      cust_days_since_last_loan: "",
      cust_tenure_days: "",
      cust_loans_last_30d: 0,
      cust_prev_max_amount: "",
      cust_prev_mean_amount: "",
      cust_prev_loan_type: "",
      ...sample.payload,
    };
    setForm(merged);
    setActiveSample(sample.name);
    runScore(merged);
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    runScore(form);
  };

  const isRepeat = form.new_versus_repeat === "Repeat Loan";

  return (
    <div className="two-col">
      <section className="card">
        <div className="card-head">
          <div>
            <h2>Loan Application</h2>
            <p className="muted">Enter origination details or load a preset borrower profile.</p>
          </div>
        </div>

        {samples.length > 0 && (
          <div className="sample-strip">
            <span className="strip-label">Quick Presets:</span>
            {samples.map((s) => (
              <button
                key={s.name}
                type="button"
                className={`pill-btn ${activeSample === s.name ? "active" : ""}`}
                onClick={() => applySample(s)}
                title={s.description}
              >
                {s.name}
              </button>
            ))}
          </div>
        )}

        <form onSubmit={handleSubmit} className="loan-form">
          <div className="section-label">1. Loan Origination</div>
          <div className="field-grid">
            <label>
              Total Loan Amount (KES)
              <input
                type="number"
                min="1"
                step="any"
                required
                value={form.total_amount}
                onChange={(e) => updateField("total_amount", e.target.value)}
              />
            </label>
            <label>
              Amount Funded by Lender (KES)
              <input
                type="number"
                min="0"
                step="any"
                required
                value={form.amount_funded_by_lender}
                onChange={(e) => updateField("amount_funded_by_lender", e.target.value)}
              />
            </label>
            <label>
              Duration (Days)
              <input
                type="number"
                min="1"
                max="730"
                required
                value={form.duration}
                onChange={(e) => updateField("duration", e.target.value)}
              />
            </label>
            <label>
              Borrower Type
              <select
                value={form.new_versus_repeat}
                onChange={(e) => updateField("new_versus_repeat", e.target.value)}
              >
                <option value="Repeat Loan">Repeat Loan</option>
                <option value="New Loan">New Loan</option>
              </select>
            </label>
            <label>
              Loan Product Type
              <select
                value={form.loan_type}
                onChange={(e) => updateField("loan_type", e.target.value)}
              >
                {loanTypes.map((lt) => (
                  <option key={lt} value={lt}>
                    {lt}
                  </option>
                ))}
                <option value="Type_8">Type_8 (Unseen / OOD test)</option>
              </select>
            </label>
            <label>
              Lender ID
              <select
                value={form.lender_id}
                onChange={(e) => updateField("lender_id", Number(e.target.value))}
              >
                {lenders.map((lid) => (
                  <option key={lid} value={lid}>
                    {lid}
                  </option>
                ))}
                <option value={296542}>296542 (Ghana / OOD test)</option>
              </select>
            </label>
            <label>
              Country
              <select
                value={form.country_id}
                onChange={(e) => updateField("country_id", e.target.value)}
              >
                <option value="Kenya">Kenya (Training domain)</option>
                <option value="Ghana">Ghana (Out-of-domain)</option>
              </select>
            </label>
          </div>

          <div className="section-label">
            2. Point-in-Time Customer History{" "}
            {!isRepeat && <span className="tag">Disabled for New Loan</span>}
          </div>
          <div className={`field-grid ${!isRepeat ? "disabled-grid" : ""}`}>
            <label>
              Prior Loans
              <input
                type="number"
                min="0"
                disabled={!isRepeat}
                value={form.cust_prev_loans}
                onChange={(e) => updateField("cust_prev_loans", e.target.value)}
              />
            </label>
            <label>
              Settled Loans
              <input
                type="number"
                min="0"
                disabled={!isRepeat}
                value={form.cust_settled_loans}
                onChange={(e) => updateField("cust_settled_loans", e.target.value)}
              />
            </label>
            <label>
              Prior Defaults
              <input
                type="number"
                min="0"
                disabled={!isRepeat}
                value={form.cust_prev_defaults}
                onChange={(e) => updateField("cust_prev_defaults", e.target.value)}
              />
            </label>
            <label>
              Currently Open Loans
              <input
                type="number"
                min="0"
                disabled={!isRepeat}
                value={form.cust_open_loans}
                onChange={(e) => updateField("cust_open_loans", e.target.value)}
              />
            </label>
            <label>
              Days Since Last Loan
              <input
                type="number"
                min="0"
                step="any"
                disabled={!isRepeat}
                value={form.cust_days_since_last_loan ?? ""}
                onChange={(e) => updateField("cust_days_since_last_loan", e.target.value)}
              />
            </label>
            <label>
              Customer Tenure (Days)
              <input
                type="number"
                min="0"
                step="any"
                disabled={!isRepeat}
                value={form.cust_tenure_days ?? ""}
                onChange={(e) => updateField("cust_tenure_days", e.target.value)}
              />
            </label>
            <label>
              Loans in Last 30 Days
              <input
                type="number"
                min="0"
                disabled={!isRepeat}
                value={form.cust_loans_last_30d}
                onChange={(e) => updateField("cust_loans_last_30d", e.target.value)}
              />
            </label>
            <label>
              Past Max Loan Amount
              <input
                type="number"
                min="1"
                step="any"
                disabled={!isRepeat}
                value={form.cust_prev_max_amount ?? ""}
                onChange={(e) => updateField("cust_prev_max_amount", e.target.value)}
              />
            </label>
            <label>
              Past Average Loan Amount
              <input
                type="number"
                min="1"
                step="any"
                disabled={!isRepeat}
                value={form.cust_prev_mean_amount ?? ""}
                onChange={(e) => updateField("cust_prev_mean_amount", e.target.value)}
              />
            </label>
            <label>
              Previous Loan Type
              <select
                disabled={!isRepeat}
                value={form.cust_prev_loan_type || ""}
                onChange={(e) => updateField("cust_prev_loan_type", e.target.value)}
              >
                <option value="">None / Same</option>
                {loanTypes.map((lt) => (
                  <option key={lt} value={lt}>
                    {lt}
                  </option>
                ))}
              </select>
            </label>
          </div>

          {error && <div className="alert error">{error}</div>}

          <button type="submit" className="primary-btn" disabled={loading}>
            {loading ? "Scoring Applicant..." : "Calculate Credit Score"}
          </button>
        </form>
      </section>

      <section className="stack">
        {result ? (
          <>
            {result.out_of_domain && (
              <div className="alert warning">
                <strong>Out-of-Domain Guardrail Triggered</strong>
                <ul>
                  {result.warnings.map((w, i) => (
                    <li key={i}>{w}</li>
                  ))}
                </ul>
              </div>
            )}

            <div className="card">
              <ScoreGauge result={result} thresholds={modelInfo?.thresholds} />
            </div>

            <div className="card">
              <div className="card-head">
                <div>
                  <h3>Top Risk Drivers (SHAP)</h3>
                  <p className="muted">
                    Exact per-applicant feature contributions (one-hot categories aggregated).
                  </p>
                </div>
              </div>
              <ShapChart reasons={result.top_reasons} />
            </div>
          </>
        ) : (
          <div className="card empty-state">
            <p className="muted">Submit the application form to generate a calibrated credit score.</p>
          </div>
        )}
      </section>
    </div>
  );
}
