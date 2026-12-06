import React, { useEffect, useMemo, useState } from "react";
import { predictSingleLoan, saveDecision, searchCustomers } from "../api";
import ScoreGauge from "./ScoreGauge";
import ShapChart from "./ShapChart";
import CounterOfferCard from "./CounterOfferCard";

const DURATION_CHIPS = [7, 14, 30, 60, 90];

const LOAN_TYPE_LABELS = {
  Type_7: "Type_7 — Weekly Micro-Loan",
  Type_4: "Type_4 — Short-Term Working Capital",
  Type_5: "Type_5 — Biweekly Business Loan",
  Type_10: "Type_10 — SME Installment",
  Type_9: "Type_9 — Extended Term Loan",
  Type_1: "Type_1 — Legacy Micro-Loan",
  Type_6: "Type_6 — Bridge Facility",
  Type_2: "Type_2 — Specialty Facility",
  Other: "Other / Custom Product",
};

const LENDER_LABELS = {
  267278: "267278 — Primary Lender",
  251804: "251804 — Partner Lender B",
  267277: "267277 — Partner Lender C",
};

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

export default function SingleLoanTab({ samples, modelInfo, onDecisionSaved }) {
  const [form, setForm] = useState(DEFAULT_FORM);
  const [fullyFunded, setFullyFunded] = useState(true);
  const [result, setResult] = useState(null);
  const [baseline, setBaseline] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [activeSample, setActiveSample] = useState(null);

  // Customer ID Lookup state
  const [custQuery, setCustQuery] = useState("");
  const [custMatches, setCustMatches] = useState([]);
  const [lookupOpen, setLookupOpen] = useState(false);
  const [selectedCustomerId, setSelectedCustomerId] = useState(null);

  // Save Decision Audit state
  const [finalDecision, setFinalDecision] = useState("Approve");
  const [officerNote, setOfficerNote] = useState("");
  const [savingDecision, setSavingDecision] = useState(false);
  const [savedToast, setSavedToast] = useState("");

  const lenders = modelInfo?.active_lenders?.length
    ? modelInfo.active_lenders
    : [267278, 251804, 267277];
  const loanTypes = modelInfo?.keep_loan_types?.length
    ? modelInfo.keep_loan_types
    : ["Type_7", "Type_4", "Type_5", "Type_10", "Type_9", "Type_1"];

  const isRepeat = form.new_versus_repeat === "Repeat Loan";

  // Debounced Customer ID lookup
  useEffect(() => {
    const timer = setTimeout(() => {
      searchCustomers(custQuery, 6)
        .then(setCustMatches)
        .catch(() => setCustMatches([]));
    }, 180);
    return () => clearTimeout(timer);
  }, [custQuery]);

  const validationErrors = useMemo(() => {
    const errs = [];
    const total = Number(form.total_amount);
    const funded = Number(form.amount_funded_by_lender);
    const dur = Number(form.duration);
    if (!total || total <= 0) errs.push("Total loan amount must be greater than 0.");
    if (!funded || funded <= 0) errs.push("Amount funded by lender must be greater than 0.");
    if (total > 0 && funded > total) errs.push("Funded amount cannot exceed total loan amount.");
    if (!dur || dur < 1 || dur > 730) errs.push("Duration must be between 1 and 730 days.");
    if (isRepeat) {
      const prev = Number(form.cust_prev_loans || 0);
      const settled = Number(form.cust_settled_loans || 0);
      const defaults = Number(form.cust_prev_defaults || 0);
      const open = Number(form.cust_open_loans || 0);
      if (settled > prev) errs.push("Settled loans cannot exceed prior loans.");
      if (defaults > settled) errs.push("Prior defaults cannot exceed settled loans.");
      if (open > prev) errs.push("Open loans cannot exceed prior loans.");
    }
    return errs;
  }, [form, isRepeat]);

  const derived = useMemo(() => {
    const total = Math.max(Number(form.total_amount) || 0, 0);
    const funded = Math.max(Number(form.amount_funded_by_lender) || 0, 0);
    const dur = Math.max(Number(form.duration) || 1, 1);
    const dailyBurden = total / dur;
    const fundedPct = total > 0 ? Math.min(100, (funded / total) * 100) : 0;

    const settled = Number(form.cust_settled_loans || 0);
    const defaults = Number(form.cust_prev_defaults || 0);
    const defaultRate = isRepeat && settled > 0 ? (defaults / settled) * 100 : null;

    const prevMax = Number(form.cust_prev_max_amount || 0);
    const vsMax = isRepeat && prevMax > 0 && total > 0 ? total / prevMax : null;

    return { dailyBurden, fundedPct, defaultRate, vsMax };
  }, [form, isRepeat]);

  const runScore = async (formState) => {
    setLoading(true);
    setError("");
    setSavedToast("");
    try {
      const data = await predictSingleLoan(toPayload(formState));
      setResult(data);
      setFinalDecision(data.decision);
    } catch (err) {
      setError(err.message || "Failed to score application");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    if (samples.length > 0 && !result) {
      const first = samples[0];
      const merged = { ...DEFAULT_FORM, ...first.payload };
      setForm(merged);
      setFullyFunded(
        Number(merged.amount_funded_by_lender) === Number(merged.total_amount)
      );
      setActiveSample(first.name);
      runScore(merged);
    }
  }, [samples]);

  const updateField = (key, value) => {
    setActiveSample(null);
    setForm((prev) => {
      const next = { ...prev, [key]: value };
      if (key === "total_amount" && fullyFunded) {
        next.amount_funded_by_lender = value;
      }
      return next;
    });
  };

  const handleToggleFullyFunded = (checked) => {
    setFullyFunded(checked);
    if (checked) {
      setForm((prev) => ({ ...prev, amount_funded_by_lender: prev.total_amount }));
    }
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
    setFullyFunded(
      Number(merged.amount_funded_by_lender) === Number(merged.total_amount)
    );
    setActiveSample(sample.name);
    setSelectedCustomerId(null);
    setBaseline(null);
    setOfficerNote("");
    runScore(merged);
  };

  const handleSelectCustomer = (cust) => {
    const suggestedAmt = Math.max(1000, Math.round(cust.cust_prev_mean_amount / 500) * 500);
    const next = {
      ...form,
      total_amount: suggestedAmt,
      amount_funded_by_lender: suggestedAmt,
      duration: 7,
      loan_type: loanTypes.includes(cust.cust_prev_loan_type)
        ? cust.cust_prev_loan_type
        : "Type_7",
      lender_id: lenders.includes(cust.lender_id) ? cust.lender_id : lenders[0],
      new_versus_repeat: "Repeat Loan",
      country_id: "Kenya",
      cust_prev_loans: cust.cust_prev_loans,
      cust_open_loans: cust.cust_open_loans,
      cust_settled_loans: cust.cust_settled_loans,
      cust_prev_defaults: cust.cust_prev_defaults,
      cust_days_since_last_loan: cust.cust_days_since_last_loan,
      cust_tenure_days: cust.cust_tenure_days,
      cust_loans_last_30d: cust.cust_loans_last_30d,
      cust_prev_max_amount: cust.cust_prev_max_amount,
      cust_prev_mean_amount: Math.round(cust.cust_prev_mean_amount),
      cust_prev_loan_type: cust.cust_prev_loan_type,
    };
    setForm(next);
    setFullyFunded(true);
    setSelectedCustomerId(cust.customer_id);
    setCustQuery(String(cust.customer_id));
    setLookupOpen(false);
    setActiveSample(null);
    setBaseline(null);
    setOfficerNote("");
    runScore(next);
  };

  const handleApplyOffer = (offer) => {
    if (result && !baseline) {
      setBaseline(result);
    }
    const next = {
      ...form,
      total_amount: offer.new_total_amount,
      amount_funded_by_lender: offer.new_amount_funded_by_lender,
      duration: offer.new_duration,
    };
    setForm(next);
    setFullyFunded(
      Math.abs(offer.new_amount_funded_by_lender - offer.new_total_amount) < 1
    );
    setActiveSample(null);
    runScore(next);
  };

  const handleSaveDecision = async () => {
    if (!result) return;
    setSavingDecision(true);
    setSavedToast("");
    try {
      const label = selectedCustomerId
        ? `Customer #${selectedCustomerId}`
        : activeSample || `${form.new_versus_repeat} (${Number(form.total_amount).toLocaleString()} KES)`;

      await saveDecision({
        customer_id: selectedCustomerId,
        applicant_label: label,
        total_amount: Number(form.total_amount),
        amount_funded_by_lender: Number(form.amount_funded_by_lender),
        duration: Number(form.duration),
        loan_type: form.loan_type,
        lender_id: Number(form.lender_id),
        new_versus_repeat: form.new_versus_repeat,
        default_probability: result.default_probability,
        expected_loss: result.expected_loss,
        credit_score: result.credit_score,
        risk_band: result.risk_band,
        model_decision: result.decision,
        final_decision: finalDecision,
        officer_note: officerNote.trim(),
        top_reasons: result.top_reasons,
      });
      setSavedToast("Saved to Decision Log.");
      setOfficerNote("");
      if (onDecisionSaved) onDecisionSaved();
    } catch (err) {
      setError(err.message || "Failed to save decision");
    } finally {
      setSavingDecision(false);
    }
  };

  const handleSubmit = (e) => {
    e.preventDefault();
    if (validationErrors.length > 0) return;
    runScore(form);
  };

  return (
    <div className="two-col">
      <section className="card">
        <div className="card-head">
          <div>
            <h2>Loan Application</h2>
            <p className="muted">
              Look up an existing borrower by ID, load a preset, or enter origination terms manually.
            </p>
          </div>
        </div>

        {/* Existing Customer ID Auto-Fill Lookup */}
        <div className="lookup-box">
          <div className="lookup-head">
            <span className="strip-label">Existing Customer Lookup</span>
            {selectedCustomerId && (
              <span className="loaded-cust-pill mono">
                Loaded #{selectedCustomerId}
                <button
                  type="button"
                  onClick={() => {
                    setSelectedCustomerId(null);
                    setCustQuery("");
                  }}
                >
                  &times;
                </button>
              </span>
            )}
          </div>
          <div className="lookup-input-wrap">
            <input
              type="text"
              placeholder="Search Customer ID (e.g. 308977) to auto-fill history..."
              value={custQuery}
              onFocus={() => setLookupOpen(true)}
              onBlur={() => setTimeout(() => setLookupOpen(false), 180)}
              onChange={(e) => {
                setCustQuery(e.target.value);
                setLookupOpen(true);
              }}
            />
            {lookupOpen && custMatches.length > 0 && (
              <div className="lookup-dropdown">
                {custMatches.map((c) => (
                  <button
                    key={c.customer_id}
                    type="button"
                    className="lookup-option"
                    onMouseDown={() => handleSelectCustomer(c)}
                  >
                    <div>
                      <strong className="mono">#{c.customer_id}</strong>
                      <span className="muted small">
                        {" "}
                        &bull; {c.cust_settled_loans} settled &bull; max{" "}
                        {Math.round(c.cust_prev_max_amount).toLocaleString()} KES
                      </span>
                    </div>
                    <span
                      className={`badge ${c.cust_prev_defaults > 0 ? "decline" : "approve"}`}
                    >
                      {c.cust_prev_defaults > 0
                        ? `${c.cust_prev_defaults} default${c.cust_prev_defaults > 1 ? "s" : ""}`
                        : "Clean"}
                    </span>
                  </button>
                ))}
              </div>
            )}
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

        <div className="derived-strip">
          <div className="derived-item">
            <span>Daily Burden</span>
            <strong className="mono">
              {Math.round(derived.dailyBurden).toLocaleString()} KES/d
            </strong>
          </div>
          <div className="derived-item">
            <span>Lender Share</span>
            <strong className="mono">{derived.fundedPct.toFixed(0)}%</strong>
          </div>
          {isRepeat && derived.defaultRate !== null && (
            <div className="derived-item">
              <span>Past Default Rate</span>
              <strong
                className={`mono ${derived.defaultRate > 0 ? "warn-text" : "good-text"}`}
              >
                {derived.defaultRate.toFixed(1)}%
              </strong>
            </div>
          )}
          {isRepeat && derived.vsMax !== null && (
            <div className="derived-item">
              <span>Size vs Past Max</span>
              <strong className={`mono ${derived.vsMax > 1.25 ? "warn-text" : ""}`}>
                {derived.vsMax.toFixed(2)}&times;
              </strong>
            </div>
          )}
        </div>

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
              <div className="label-row">
                <span>Amount Funded by Lender (KES)</span>
                <span className="inline-check">
                  <input
                    type="checkbox"
                    checked={fullyFunded}
                    onChange={(e) => handleToggleFullyFunded(e.target.checked)}
                  />
                  100%
                </span>
              </div>
              <input
                type="number"
                min="1"
                step="any"
                required
                disabled={fullyFunded}
                value={form.amount_funded_by_lender}
                onChange={(e) => updateField("amount_funded_by_lender", e.target.value)}
              />
            </label>

            <div className="duration-field">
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
              <div className="chip-row">
                {DURATION_CHIPS.map((d) => (
                  <button
                    key={d}
                    type="button"
                    className={`mini-chip ${Number(form.duration) === d ? "active" : ""}`}
                    onClick={() => updateField("duration", d)}
                  >
                    {d}d
                  </button>
                ))}
              </div>
            </div>

            <label>
              Borrower Type
              <select
                value={form.new_versus_repeat}
                onChange={(e) => updateField("new_versus_repeat", e.target.value)}
              >
                <option value="Repeat Loan">Repeat Loan</option>
                <option value="New Loan">New Loan (First-Time)</option>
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
                    {LOAN_TYPE_LABELS[lt] || lt}
                  </option>
                ))}
                <option value="Other">{LOAN_TYPE_LABELS.Other}</option>
              </select>
            </label>

            <label>
              Lender
              <select
                value={form.lender_id}
                onChange={(e) => updateField("lender_id", Number(e.target.value))}
              >
                {lenders.map((lid) => (
                  <option key={lid} value={lid}>
                    {LENDER_LABELS[lid] || `Lender ${lid}`}
                  </option>
                ))}
              </select>
            </label>

            <label>
              Country
              <select
                value={form.country_id}
                onChange={(e) => updateField("country_id", e.target.value)}
              >
                <option value="Kenya">Kenya (KES)</option>
                <option value="Other">Other</option>
              </select>
            </label>
          </div>

          <div className="section-label">2. Point-in-Time Customer History</div>
          {!isRepeat ? (
            <div className="cold-start-note">
              First-time borrower selected — historical repayment fields are hidden and evaluated as
              a new-to-credit application.
            </div>
          ) : (
            <div className="field-grid">
              <label>
                Prior Loans
                <input
                  type="number"
                  min="0"
                  value={form.cust_prev_loans}
                  onChange={(e) => updateField("cust_prev_loans", e.target.value)}
                />
              </label>
              <label>
                Settled Loans
                <input
                  type="number"
                  min="0"
                  value={form.cust_settled_loans}
                  onChange={(e) => updateField("cust_settled_loans", e.target.value)}
                />
              </label>
              <label>
                Prior Defaults
                <input
                  type="number"
                  min="0"
                  value={form.cust_prev_defaults}
                  onChange={(e) => updateField("cust_prev_defaults", e.target.value)}
                />
              </label>
              <label>
                Currently Open Loans
                <input
                  type="number"
                  min="0"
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
                  value={form.cust_tenure_days ?? ""}
                  onChange={(e) => updateField("cust_tenure_days", e.target.value)}
                />
              </label>
              <label>
                Loans in Last 30 Days
                <input
                  type="number"
                  min="0"
                  value={form.cust_loans_last_30d}
                  onChange={(e) => updateField("cust_loans_last_30d", e.target.value)}
                />
              </label>
              <label>
                Past Max Loan Amount (KES)
                <input
                  type="number"
                  min="1"
                  step="any"
                  value={form.cust_prev_max_amount ?? ""}
                  onChange={(e) => updateField("cust_prev_max_amount", e.target.value)}
                />
              </label>
              <label>
                Past Average Loan Amount (KES)
                <input
                  type="number"
                  min="1"
                  step="any"
                  value={form.cust_prev_mean_amount ?? ""}
                  onChange={(e) => updateField("cust_prev_mean_amount", e.target.value)}
                />
              </label>
              <label>
                Previous Loan Type
                <select
                  value={form.cust_prev_loan_type || ""}
                  onChange={(e) => updateField("cust_prev_loan_type", e.target.value)}
                >
                  <option value="">None / Same</option>
                  {loanTypes.map((lt) => (
                    <option key={lt} value={lt}>
                      {LOAN_TYPE_LABELS[lt] || lt}
                    </option>
                  ))}
                </select>
              </label>
            </div>
          )}

          {validationErrors.length > 0 && (
            <div className="alert error" style={{ marginTop: 14 }}>
              <strong>Please fix input rules:</strong>
              <ul>
                {validationErrors.map((e, i) => (
                  <li key={i}>{e}</li>
                ))}
              </ul>
            </div>
          )}

          {error && (
            <div className="alert error" style={{ marginTop: 14 }}>
              {error}
            </div>
          )}

          <button
            type="submit"
            className="primary-btn"
            disabled={loading || validationErrors.length > 0}
          >
            {loading ? "Scoring Applicant..." : "Calculate Credit Score"}
          </button>
        </form>
      </section>

      <section className="stack sticky-col">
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
              <ScoreGauge
                result={result}
                thresholds={modelInfo?.thresholds}
                baseline={baseline}
                loading={loading}
                onToggleBaseline={() =>
                  setBaseline((prev) => (prev ? null : result))
                }
              />
            </div>

            <CounterOfferCard
              offers={result.counter_offers}
              currentDecision={result.decision}
              onApplyOffer={handleApplyOffer}
            />

            <div className="card">
              <div className="card-head">
                <div>
                  <h3>Key Underwriting Factors</h3>
                  <p className="muted">
                    Plain-English rationale and per-applicant risk drivers.
                  </p>
                </div>
              </div>

              {result.plain_english_summary?.length > 0 && (
                <ul className="plain-summary">
                  {result.plain_english_summary.map((line, idx) => (
                    <li key={idx}>{line}</li>
                  ))}
                </ul>
              )}

              <ShapChart reasons={result.top_reasons} />
            </div>

            {/* Record Underwriting Decision to Audit Log */}
            <div className="card save-card">
              <div className="card-head">
                <div>
                  <h3>Record Underwriting Decision</h3>
                  <p className="muted">
                    Log final disposition and optional underwriter notes to the audit trail.
                  </p>
                </div>
              </div>
              <div className="save-row">
                <select
                  value={finalDecision}
                  onChange={(e) => setFinalDecision(e.target.value)}
                  aria-label="Final underwriting decision"
                >
                  <option value="Approve">Final: Approve</option>
                  <option value="Manual Review">Final: Manual Review</option>
                  <option value="Decline">Final: Decline</option>
                </select>
                <input
                  type="text"
                  placeholder="Optional officer note (e.g. Verified M-Pesa statement)"
                  value={officerNote}
                  onChange={(e) => setOfficerNote(e.target.value)}
                />
                <button
                  type="button"
                  className="save-btn"
                  disabled={savingDecision}
                  onClick={handleSaveDecision}
                >
                  {savingDecision ? "Saving..." : "Save Decision"}
                </button>
              </div>
              {savedToast && <div className="saved-toast">{savedToast}</div>}
            </div>
          </>
        ) : (
          <div className="card empty-state">
            <p className="muted">Submit the application form to generate a credit score.</p>
          </div>
        )}
      </section>
    </div>
  );
}
