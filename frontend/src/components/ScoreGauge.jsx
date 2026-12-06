import React from "react";

const DECISION_META = {
  Approve: { cls: "approve", label: "Auto-Approve" },
  "Manual Review": { cls: "review", label: "Manual Review" },
  Decline: { cls: "decline", label: "Decline" },
};

export default function ScoreGauge({
  result,
  thresholds,
  baseline,
  onToggleBaseline,
  loading,
}) {
  const score = result.credit_score;
  const pct = Math.max(2, Math.min(98, ((score - 300) / 550) * 100));
  const meta = DECISION_META[result.decision] || DECISION_META["Manual Review"];

  const approveMax = ((thresholds?.approve_max_pd ?? 0.085) * 100).toFixed(1);
  const reviewMax = ((thresholds?.review_max_pd ?? 0.14) * 100).toFixed(1);

  const scoreDelta = baseline ? score - baseline.credit_score : null;
  const pdDelta = baseline
    ? (result.default_probability - baseline.default_probability) * 100
    : null;

  const repaymentPct = (
    (result.repayment_probability ?? 1 - result.default_probability) * 100
  ).toFixed(1);
  const expectedLoss = result.expected_loss ?? 0;

  return (
    <div className={`scorecard ${loading ? "is-updating" : ""}`}>
      <div className="scorecard-top">
        <div>
          <div className="kicker">Underwriting Recommendation</div>
          <div className="decision-line">
            <span className={`decision-tag ${meta.cls}`}>{meta.label}</span>
            <span className="risk-label">{result.risk_band} Risk</span>
          </div>
        </div>

        {onToggleBaseline && (
          <button
            type="button"
            className={`ghost-btn ${baseline ? "active" : ""}`}
            onClick={onToggleBaseline}
          >
            {baseline ? "Clear baseline" : "Pin baseline"}
          </button>
        )}
      </div>

      {baseline && (
        <div className="baseline-note">
          <span>
            vs. pinned <strong className="mono">{baseline.credit_score}</strong> (
            <span className="mono">{(baseline.default_probability * 100).toFixed(2)}%</span>)
          </span>
          <div className="baseline-deltas mono">
            <span
              className={
                scoreDelta > 0 ? "delta-good" : scoreDelta < 0 ? "delta-bad" : "muted"
              }
            >
              {scoreDelta > 0 ? `+${scoreDelta}` : scoreDelta} pts
            </span>
            <span
              className={
                pdDelta < -0.005 ? "delta-good" : pdDelta > 0.005 ? "delta-bad" : "muted"
              }
            >
              {pdDelta > 0 ? "+" : ""}
              {pdDelta.toFixed(2)} pp
            </span>
          </div>
        </div>
      )}

      <div className="score-hero">
        <div className="score-figure">
          <span className="score-number">{score}</span>
          <span className="score-denom mono">/ 850</span>
        </div>
        <div className="score-caption">
          Credit Score
          <span className="muted"> &middot; {repaymentPct}% repayment likelihood</span>
        </div>
      </div>

      {/* Crisp horizontal risk spectrum bar */}
      <div className="spectrum-wrap" aria-label={`Credit score ${score} out of 850`}>
        <div className="spectrum-track">
          <div className="spectrum-zone decline" style={{ width: "42%" }} />
          <div className="spectrum-zone review" style={{ width: "20%" }} />
          <div className="spectrum-zone approve" style={{ width: "38%" }} />
          <div className="spectrum-marker" style={{ left: `${pct}%` }} />
        </div>
        <div className="spectrum-scale mono">
          <span>300 · Decline &ge;{reviewMax}%</span>
          <span>Review</span>
          <span>Approve &lt;{approveMax}% · 850</span>
        </div>
      </div>

      <div className="score-metrics">
        <div className="score-metric">
          <span className="metric-label">Default Probability (PD)</span>
          <strong className={`metric-num mono text-${meta.cls}`}>
            {(result.default_probability * 100).toFixed(2)}%
          </strong>
        </div>
        <div className="score-metric">
          <span className="metric-label">Expected Loss Exposure</span>
          <strong className="metric-num mono">
            {Math.round(expectedLoss).toLocaleString()} KES
          </strong>
        </div>
      </div>
    </div>
  );
}
