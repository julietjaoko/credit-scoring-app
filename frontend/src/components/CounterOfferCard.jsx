import React from "react";

const BADGE_CLASS = {
  Approve: "badge approve",
  "Manual Review": "badge review",
  Decline: "badge decline",
};

export default function CounterOfferCard({ offers, currentDecision, onApplyOffer }) {
  if (!offers || offers.length === 0) return null;

  return (
    <div className="card counter-card">
      <div className="card-head">
        <div>
          <div className="counter-title-row">
            <h3>Recommended Counter-Offers</h3>
            <span className="counter-chip">What-If Optimizer</span>
          </div>
          <p className="muted">
            Structured alternatives to reduce default risk from{" "}
            <strong>{currentDecision}</strong> without changing borrower history.
          </p>
        </div>
      </div>

      <div className="offer-list">
        {offers.map((offer, idx) => (
          <div className="offer-item" key={`${offer.new_total_amount}-${offer.new_duration}-${idx}`}>
            <div className="offer-main">
              <div className="offer-top">
                <strong className="offer-name">{offer.title}</strong>
                <span className={BADGE_CLASS[offer.new_decision] || "badge"}>
                  {offer.new_decision}
                </span>
              </div>
              <div className="offer-changes">
                {offer.changes.map((ch, i) => (
                  <span key={i} className="change-pill">
                    {ch}
                  </span>
                ))}
              </div>
              <div className="offer-stats mono">
                <span>
                  New PD: <strong>{(offer.new_default_probability * 100).toFixed(2)}%</strong>
                </span>
                <span className="delta-good">
                  &minus;{(offer.pd_reduction * 100).toFixed(2)} pp
                </span>
                <span>
                  Score: <strong>{offer.new_credit_score}</strong>
                </span>
              </div>
            </div>

            <button
              type="button"
              className="apply-offer-btn"
              onClick={() => onApplyOffer(offer)}
            >
              Apply Offer
            </button>
          </div>
        ))}
      </div>
    </div>
  );
}
