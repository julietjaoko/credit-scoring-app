import React from "react";

export default function ShapChart({ reasons }) {
  if (!reasons || reasons.length === 0) {
    return <p className="muted">No material risk drivers returned.</p>;
  }

  const maxAbs = Math.max(...reasons.map((r) => Math.abs(r.impact_log_odds)), 0.05);

  return (
    <div className="shap-list">
      <div className="shap-legend">
        <span className="legend-key">
          <i className="swatch down" /> Lowers risk
        </span>
        <span className="legend-key">
          <i className="swatch up" /> Raises risk
        </span>
      </div>

      {reasons.map((item) => {
        const isRiskUp = item.direction === "increases_risk";
        const widthPct = Math.max(8, (Math.abs(item.impact_log_odds) / maxAbs) * 100);

        return (
          <div className="shap-row" key={item.feature}>
            <div className="shap-meta">
              <span className="shap-label">{item.label}</span>
              <span className={`shap-val mono ${isRiskUp ? "up" : "down"}`}>
                {item.impact_log_odds > 0 ? "+" : ""}
                {item.impact_log_odds.toFixed(3)}
              </span>
            </div>
            <div className="shap-track">
              <div className="shap-half left">
                {!isRiskUp && (
                  <div className="shap-bar down" style={{ width: `${widthPct}%` }} />
                )}
              </div>
              <div className="shap-axis" />
              <div className="shap-half right">
                {isRiskUp && (
                  <div className="shap-bar up" style={{ width: `${widthPct}%` }} />
                )}
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
}
