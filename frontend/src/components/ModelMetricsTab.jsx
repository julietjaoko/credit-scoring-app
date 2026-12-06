import React, { useEffect, useState } from "react";
import { simulatePolicy } from "../api";

const GLOBAL_FEATURE_LABELS = {
  num__duration: "Loan duration (days)",
  num__cust_days_since_last_loan: "Days since last loan",
  num__cust_prev_default_rate: "Historical default rate",
  num__lender_share_clipped: "Lender funded share",
  num__cust_amount_vs_prev_max: "Loan size vs past max",
  num__cust_amount_vs_prev_mean: "Loan size vs past average",
  num__cust_tenure_days: "Customer tenure (days)",
  num__log_amount_funded: "Lender funded amount",
  num__log_total_amount: "Total loan amount",
  num__log_amount_per_day: "Daily repayment burden",
  num__is_repeat: "Repeat borrower status",
  num__cust_prev_loans: "Prior loan count",
  num__cust_settled_loans: "Settled loans",
  cat__loan_type_bucketed_Type_1: "Loan product: Type_1",
  cat__loan_type_bucketed_Type_4: "Loan product: Type_4",
  cat__loan_type_bucketed_Type_7: "Loan product: Type_7",
};

const BADGE_CLASS = {
  Approve: "badge approve",
  "Manual Review": "badge review",
  Decline: "badge decline",
};

function formatGlobalFeature(raw) {
  if (GLOBAL_FEATURE_LABELS[raw]) return GLOBAL_FEATURE_LABELS[raw];
  return raw
    .replace("num__", "")
    .replace("cat__loan_type_bucketed_", "Loan product: ")
    .replace("cat__lender_id_", "Lender: ")
    .replace("cat__duration_bucket_", "Term bucket: ")
    .replaceAll("_", " ");
}

export default function ModelMetricsTab({ modelInfo }) {
  const [approveCutoff, setApproveCutoff] = useState(8.5);
  const [reviewCutoff, setReviewCutoff] = useState(14.0);
  const [sim, setSim] = useState(null);

  useEffect(() => {
    if (approveCutoff >= reviewCutoff) return;
    const timer = setTimeout(() => {
      simulatePolicy(approveCutoff / 100, reviewCutoff / 100)
        .then(setSim)
        .catch(() => {});
    }, 100);
    return () => clearTimeout(timer);
  }, [approveCutoff, reviewCutoff]);

  if (!modelInfo) {
    return (
      <div className="card">
        <p className="muted">Loading portfolio validation metrics...</p>
      </div>
    );
  }

  const evalData = modelInfo.evaluation || {};
  const metrics = evalData.eval_metrics_sep25_nov14 || {};
  const bands = evalData.calibration_bands || [];
  const topShap = evalData.top_shap_features || [];
  const gov = modelInfo.governance || {};

  const maxBandRate = Math.max(
    ...bands.map((b) => Math.max(b.mean_predicted, b.observed_default_rate)),
    0.25
  );
  const maxShap = Math.max(...topShap.map((f) => f.mean_abs_shap), 0.1);

  return (
    <div className="stack">
      {/* Governance Summary Strip (business-facing, zero internal hyperparameters) */}
      <div className="kpi-grid">
        <div className="kpi-card">
          <span>Out-of-Time ROC-AUC</span>
          <strong className="mono">{metrics.roc_auc?.toFixed(3) ?? "—"}</strong>
          <small className="muted">{gov.validation_cohort || "Holdout cohort"}</small>
        </div>
        <div className="kpi-card">
          <span>Precision-Recall AUC</span>
          <strong className="mono">{metrics.pr_auc?.toFixed(3) ?? "—"}</strong>
          <small className="muted">
            vs {((metrics.observed_default_rate ?? 0) * 100).toFixed(1)}% baseline rate
          </small>
        </div>
        <div className="kpi-card">
          <span>Calibration Brier Score</span>
          <strong className="mono good-text">{metrics.brier_platt?.toFixed(4) ?? "—"}</strong>
          <small className="muted">
            Outperforms base-rate benchmark ({metrics.brier_constant_cal_rate?.toFixed(4)})
          </small>
        </div>
        <div className="kpi-card">
          <span>Active Model Governance</span>
          <strong className="mono">v{modelInfo.version}</strong>
          <small className="muted">
            Calibrated through {gov.last_calibrated_through || "2024-11-14"}
          </small>
        </div>
      </div>

      {/* Interactive Risk Policy & Cutoff Simulator */}
      <section className="card">
        <div className="card-head">
          <div>
            <div className="counter-title-row">
              <h3>Interactive Underwriting Policy Simulator</h3>
              <span className="counter-chip">Live Holdout Stress-Test</span>
            </div>
            <p className="muted">
              Adjust Auto-Approve and Decline risk thresholds to see the real approval-volume vs.
              default-rate tradeoff across {sim?.total_loans?.toLocaleString() || "955"} matured
              holdout loans.
            </p>
          </div>
        </div>

        <div className="slider-grid">
          <div className="slider-box">
            <div className="slider-head">
              <span>Auto-Approve Below</span>
              <strong className="mono good-text">{approveCutoff.toFixed(1)}% PD</strong>
            </div>
            <input
              type="range"
              min="4"
              max="15"
              step="0.5"
              value={approveCutoff}
              onChange={(e) => {
                const v = Number(e.target.value);
                setApproveCutoff(v);
                if (v >= reviewCutoff) setReviewCutoff(Math.min(25, v + 1));
              }}
            />
          </div>

          <div className="slider-box">
            <div className="slider-head">
              <span>Auto-Decline Above</span>
              <strong className="mono" style={{ color: "#dc2626" }}>
                {reviewCutoff.toFixed(1)}% PD
              </strong>
            </div>
            <input
              type="range"
              min="7"
              max="25"
              step="0.5"
              value={reviewCutoff}
              onChange={(e) => {
                const v = Number(e.target.value);
                setReviewCutoff(v);
                if (v <= approveCutoff) setApproveCutoff(Math.max(4, v - 1));
              }}
            />
          </div>
        </div>

        {sim && (
          <>
            <div className="sim-summary-strip">
              <div className="sim-stat">
                <span>Auto-Approval Rate</span>
                <strong className="mono">{(sim.approval_rate * 100).toFixed(1)}%</strong>
              </div>
              <div className="sim-stat">
                <span>Default Rate in Approved Book</span>
                <strong className="mono good-text">
                  {(sim.approved_default_rate * 100).toFixed(2)}%
                </strong>
                <small className="muted">
                  vs {(sim.portfolio_default_rate * 100).toFixed(2)}% unfiltered
                </small>
              </div>
              <div className="sim-stat">
                <span>Defaults Flagged (Review + Decline)</span>
                <strong className="mono">{(sim.defaults_caught_rate * 100).toFixed(1)}%</strong>
              </div>
            </div>

            <div className="table-wrap" style={{ marginTop: 14 }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Decision Tier</th>
                    <th className="num">Loans</th>
                    <th className="num">Portfolio Share</th>
                    <th className="num">Observed Defaults</th>
                    <th className="num">Observed Default Rate</th>
                  </tr>
                </thead>
                <tbody>
                  {sim.tiers.map((t) => (
                    <tr key={t.tier}>
                      <td>
                        <span className={BADGE_CLASS[t.tier] || "badge"}>{t.tier}</span>
                      </td>
                      <td className="num mono">{t.loans.toLocaleString()}</td>
                      <td className="num mono">{(t.share * 100).toFixed(1)}%</td>
                      <td className="num mono">{t.defaults}</td>
                      <td className="num mono">
                        <strong>{(t.observed_default_rate * 100).toFixed(2)}%</strong>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </>
        )}
      </section>

      <div className="two-col">
        <section className="card">
          <div className="card-head">
            <div>
              <h3>Calibration Quintiles (Holdout)</h3>
              <p className="muted">
                Predicted PD vs Observed Default Rate across 5 equal-sized risk bands.
              </p>
            </div>
          </div>

          <div className="cal-legend">
            <span className="legend-item pred-dot">
              <i /> Mean Predicted PD
            </span>
            <span className="legend-item obs-dot">
              <i /> Observed Default Rate
            </span>
          </div>

          <div className="cal-chart">
            {bands.map((b) => (
              <div className="cal-row" key={b.risk_band}>
                <div className="cal-label">
                  <strong>Band {b.risk_band}</strong>
                  <span className="muted small">{b.loans} loans</span>
                </div>
                <div className="cal-bars">
                  <div className="cal-bar-line">
                    <span className="bar-tag">Pred</span>
                    <div className="bar-bg">
                      <div
                        className="bar-fill pred"
                        style={{ width: `${(b.mean_predicted / maxBandRate) * 100}%` }}
                      />
                    </div>
                    <span className="mono small">
                      {(b.mean_predicted * 100).toFixed(1)}%
                    </span>
                  </div>
                  <div className="cal-bar-line">
                    <span className="bar-tag">Obs</span>
                    <div className="bar-bg">
                      <div
                        className="bar-fill obs"
                        style={{
                          width: `${(b.observed_default_rate / maxBandRate) * 100}%`,
                        }}
                      />
                    </div>
                    <span className="mono small">
                      {(b.observed_default_rate * 100).toFixed(1)}%
                    </span>
                  </div>
                </div>
              </div>
            ))}
          </div>
        </section>

        <section className="card">
          <div className="card-head">
            <div>
              <h3>Global Risk Drivers (SHAP)</h3>
              <p className="muted">
                Top portfolio-wide signals ranked by average impact on default risk.
              </p>
            </div>
          </div>

          <div className="global-shap-list">
            {topShap.map((item, idx) => (
              <div className="global-shap-row" key={item.feature}>
                <div className="global-shap-head">
                  <span className="global-shap-rank mono">{idx + 1}</span>
                  <span className="global-shap-name">{formatGlobalFeature(item.feature)}</span>
                  <span className="global-shap-val mono">{item.mean_abs_shap.toFixed(3)}</span>
                </div>
                <div className="bar-bg">
                  <div
                    className="bar-fill shap-global"
                    style={{ width: `${(item.mean_abs_shap / maxShap) * 100}%` }}
                  />
                </div>
              </div>
            ))}
          </div>
        </section>
      </div>
    </div>
  );
}
