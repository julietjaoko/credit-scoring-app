import React from "react";

const GLOBAL_FEATURE_LABELS = {
  num__duration: "Loan duration (days)",
  num__cust_days_since_last_loan: "Days since last loan",
  num__cust_prev_default_rate: "Historical default rate",
  num__lender_share_clipped: "Lender funded share",
  num__cust_amount_vs_prev_max: "Loan size vs past max",
  num__cust_amount_vs_prev_mean: "Loan size vs past average",
  num__cust_tenure_days: "Customer tenure (days)",
  num__log_amount_funded: "Lender funded amount (log)",
  num__log_total_amount: "Total loan amount (log)",
  num__log_amount_per_day: "Daily repayment burden",
  num__is_repeat: "Repeat borrower status",
  num__cust_prev_loans: "Prior loan count",
  num__cust_settled_loans: "Settled loans",
  cat__loan_type_bucketed_Type_1: "Loan product: Type_1 (legacy burst)",
  cat__loan_type_bucketed_Type_4: "Loan product: Type_4",
  cat__loan_type_bucketed_Type_7: "Loan product: Type_7 (weekly)",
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
  if (!modelInfo) {
    return (
      <div className="card">
        <p className="muted">Loading model metadata from backend...</p>
      </div>
    );
  }

  const evalData = modelInfo.evaluation || {};
  const metrics = evalData.eval_metrics_sep25_nov14 || {};
  const regimeCmp = evalData.regime_comparison_aug_nov || {};
  const bands = evalData.calibration_bands || [];
  const topShap = evalData.top_shap_features || [];
  const prod = modelInfo.production_fit || {};

  const maxBandRate = Math.max(
    ...bands.map((b) => Math.max(b.mean_predicted, b.observed_default_rate)),
    0.25
  );
  const maxShap = Math.max(...topShap.map((f) => f.mean_abs_shap), 0.1);

  return (
    <div className="stack">
      <div className="kpi-grid">
        <div className="kpi-card">
          <span>Out-of-Time ROC-AUC</span>
          <strong className="mono">{metrics.roc_auc?.toFixed(4) ?? "—"}</strong>
          <small className="muted">Sep 25 – Nov 14, 2024 matured</small>
        </div>
        <div className="kpi-card">
          <span>Out-of-Time PR-AUC</span>
          <strong className="mono">{metrics.pr_auc?.toFixed(4) ?? "—"}</strong>
          <small className="muted">
            vs {((metrics.observed_default_rate ?? 0) * 100).toFixed(1)}% random
          </small>
        </div>
        <div className="kpi-card">
          <span>Platt Brier Score</span>
          <strong className="mono good-text">{metrics.brier_platt?.toFixed(4) ?? "—"}</strong>
          <small className="muted">
            Beats constant baseline ({metrics.brier_constant_cal_rate?.toFixed(4)})
          </small>
        </div>
        <div className="kpi-card">
          <span>Aug–Nov Regime Gain</span>
          <strong className="mono">
            {regimeCmp.unweighted_all_history?.roc_auc?.toFixed(3)} &rarr;{" "}
            {regimeCmp["regime_weighted_0.05"]?.roc_auc?.toFixed(3)}
          </strong>
          <small className="muted">Downweighting 2022 burst to 0.05</small>
        </div>
      </div>

      <div className="two-col">
        <section className="card">
          <div className="card-head">
            <div>
              <h3>Calibration Quintiles (Holdout)</h3>
              <p className="muted">
                Predicted PD vs Observed Default Rate across 5 equal-sized risk bands (Sep–Nov
                2024).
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
              <h3>Global Feature Importance (SHAP)</h3>
              <p className="muted">
                Mean |SHAP| impact across the Sep–Nov 2024 out-of-time evaluation cohort.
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

      <section className="card">
        <div className="card-head">
          <div>
            <h3>Production Model Specification</h3>
            <p className="muted">
              Loaded live from <code>models/model_metadata.json</code>.
            </p>
          </div>
        </div>

        <dl className="spec-list spec-grid">
          <div>
            <dt>Model Version</dt>
            <dd className="mono">{modelInfo.version}</dd>
          </div>
          <div>
            <dt>Base Training Cutoff</dt>
            <dd className="mono">
              {prod.base_cutoff} ({prod.base_train_rows?.toLocaleString()} funded matured loans)
            </dd>
          </div>
          <div>
            <dt>2022 Burst Weight</dt>
            <dd className="mono">{prod.burst_weight} (vs 1.0 for 2023–2024)</dd>
          </div>
          <div>
            <dt>Out-of-Time Calibration Window</dt>
            <dd className="mono">
              {prod.cal_rows?.toLocaleString()} matured loans ({prod.cal_defaults} defaults,{" "}
              {((prod.cal_observed_rate ?? 0) * 100).toFixed(2)}%)
            </dd>
          </div>
          <div>
            <dt>Platt Parameters</dt>
            <dd className="mono">
              a = {prod.platt_slope_a}, b = {prod.platt_intercept_b}
            </dd>
          </div>
          <div>
            <dt>Decision Thresholds</dt>
            <dd className="mono">
              Approve &lt; {((modelInfo.thresholds?.approve_max_pd ?? 0.085) * 100).toFixed(1)}%
              &nbsp;|&nbsp; Decline &ge;{" "}
              {((modelInfo.thresholds?.review_max_pd ?? 0.14) * 100).toFixed(1)}%
            </dd>
          </div>
          <div>
            <dt>Active Kenya Lenders</dt>
            <dd className="mono">{(modelInfo.active_lenders || []).join(", ")}</dd>
          </div>
        </dl>
      </section>
    </div>
  );
}
