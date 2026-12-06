import React from "react";

const DECISION_STYLE = {
  Approve: { color: "#059669", bg: "#ecfdf5", border: "#a7f3d0", label: "Auto-Approve" },
  "Manual Review": { color: "#d97706", bg: "#fffbeb", border: "#fde68a", label: "Manual Review" },
  Decline: { color: "#dc2626", bg: "#fef2f2", border: "#fecaca", label: "Decline" },
};

export default function ScoreGauge({ result, thresholds }) {
  const score = result.credit_score;
  const pct = Math.max(0, Math.min(1, (score - 300) / 550));
  const radius = 84;
  const arcLen = Math.PI * radius;
  const dashOffset = arcLen * (1 - pct);
  const style = DECISION_STYLE[result.decision] || DECISION_STYLE["Manual Review"];

  const approveMax = ((thresholds?.approve_max_pd ?? 0.085) * 100).toFixed(1);
  const reviewMax = ((thresholds?.review_max_pd ?? 0.14) * 100).toFixed(1);

  return (
    <div className="score-panel">
      <div className="score-header">
        <div>
          <span className="eyebrow">Underwriting Decision</span>
          <div
            className="decision-pill"
            style={{
              color: style.color,
              backgroundColor: style.bg,
              borderColor: style.border,
            }}
          >
            <span className="dot" style={{ backgroundColor: style.color }} />
            {style.label}
          </div>
        </div>
        <div className="risk-chip">
          <span>Risk Band</span>
          <strong style={{ color: style.color }}>{result.risk_band}</strong>
        </div>
      </div>

      <div className="gauge-wrap">
        <svg viewBox="0 0 220 128" className="gauge-svg" aria-label={`Credit score ${score}`}>
          <path
            d="M 26 110 A 84 84 0 0 1 194 110"
            fill="none"
            stroke="#e2e8f0"
            strokeWidth="16"
            strokeLinecap="round"
          />
          <path
            d="M 26 110 A 84 84 0 0 1 194 110"
            fill="none"
            stroke={style.color}
            strokeWidth="16"
            strokeLinecap="round"
            strokeDasharray={arcLen}
            strokeDashoffset={dashOffset}
            style={{ transition: "stroke-dashoffset 0.55s ease, stroke 0.3s ease" }}
          />
          <text x="110" y="84" textAnchor="middle" className="gauge-score">
            {score}
          </text>
          <text x="110" y="106" textAnchor="middle" className="gauge-sub">
            CREDIT SCORE (300–850)
          </text>
          <text x="26" y="124" textAnchor="middle" className="gauge-bound">
            300
          </text>
          <text x="194" y="124" textAnchor="middle" className="gauge-bound">
            850
          </text>
        </svg>
      </div>

      <div className="pd-grid">
        <div className="pd-box">
          <span className="pd-label">Calibrated Default Prob. (PD)</span>
          <strong className="pd-value mono" style={{ color: style.color }}>
            {(result.default_probability * 100).toFixed(2)}%
          </strong>
          <span className="pd-hint">Platt-calibrated to modern portfolio</span>
        </div>
        <div className="pd-box">
          <span className="pd-label">Raw XGBoost Probability</span>
          <strong className="pd-value mono">
            {(result.raw_model_probability * 100).toFixed(2)}%
          </strong>
          <span className="pd-hint">Pre-calibration model score</span>
        </div>
      </div>

      <div className="policy-bar">
        <div className="policy-seg approve">Approve &lt; {approveMax}%</div>
        <div className="policy-seg review">
          Review {approveMax}–{reviewMax}%
        </div>
        <div className="policy-seg decline">Decline &ge; {reviewMax}%</div>
      </div>
    </div>
  );
}
