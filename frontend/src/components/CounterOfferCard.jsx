import React from "react";

const BADGE_CLASS = {
  Approve: "badge approve",
  "Manual Review": "badge review",
  Decline: "badge decline",
};

export default function CounterOfferCard({ offers, currentDecision, onApplyOffer }) {
  if (!offers || offers.length === 0) return null;

  return (
    <div className="panel">
      <div className="panel-head">
        <h3>Suggested Counter-Offers</h3>
        <p className="muted">
          Alternative terms that lower risk from <strong>{currentDecision}</strong>.
        </p>
      </div>

      <div className="offer-rows">
        {offers.map((offer, idx) => (
          <div
            className="offer-row"
            key={`${offer.new_total_amount}-${offer.new_duration}-${idx}`}
          >
            <div className="offer-info">
              <div className="offer-line">
                <span className="offer-title">{offer.title}</span>
                <span className={BADGE_CLASS[offer.new_decision] || "badge"}>
                  {offer.new_decision}
                </span>
              </div>
              <div className="offer-meta mono">
                <span>PD {(offer.new_default_probability * 100).toFixed(2)}%</span>
                <span className="delta-good">
                  &minus;{(offer.pd_reduction * 100).toFixed(2)} pp
                </span>
                <span>Score {offer.new_credit_score}</span>
              </div>
            </div>

            <button
              type="button"
              className="outline-btn"
              onClick={() => onApplyOffer(offer)}
            >
              Apply
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}
