import React, { useState } from "react";
import { deleteDecision } from "../api";

const BADGE_CLASS = {
  Approve: "badge approve",
  "Manual Review": "badge review",
  Decline: "badge decline",
};

export default function DecisionLogTab({ decisions, onRefresh }) {
  const [filter, setFilter] = useState("ALL");
  const [search, setSearch] = useState("");
  const [deletingId, setDeletingId] = useState(null);

  const filtered = decisions.filter((d) => {
    const matchTier = filter === "ALL" || d.final_decision === filter;
    const q = search.trim().toLowerCase();
    const matchText =
      !q ||
      d.applicant_label.toLowerCase().includes(q) ||
      (d.officer_note || "").toLowerCase().includes(q) ||
      String(d.customer_id || "").includes(q);
    return matchTier && matchText;
  });

  const totalExposure = filtered
    .filter((d) => d.final_decision === "Approve")
    .reduce((acc, d) => acc + d.amount_funded_by_lender, 0);
  const totalExpectedLoss = filtered
    .filter((d) => d.final_decision === "Approve")
    .reduce((acc, d) => acc + d.expected_loss, 0);
  const overrideCount = filtered.filter((d) => d.final_decision !== d.model_decision).length;

  const handleDelete = async (id) => {
    setDeletingId(id);
    try {
      await deleteDecision(id);
      if (onRefresh) onRefresh();
    } finally {
      setDeletingId(null);
    }
  };

  return (
    <div className="stack">
      <div className="kpi-grid">
        <div className="kpi-card">
          <span>Logged Applications</span>
          <strong className="mono">{filtered.length}</strong>
        </div>
        <div className="kpi-card">
          <span>Approved Volume</span>
          <strong className="mono">{Math.round(totalExposure).toLocaleString()} KES</strong>
        </div>
        <div className="kpi-card">
          <span>Approved Expected Loss</span>
          <strong className="mono">{Math.round(totalExpectedLoss).toLocaleString()} KES</strong>
        </div>
        <div className="kpi-card">
          <span>Officer Overrides</span>
          <strong className="mono">{overrideCount}</strong>
        </div>
      </div>

      <section className="card">
        <div className="card-head log-toolbar">
          <div>
            <h2>Underwriting Decision Audit Log</h2>
            <p className="muted">
              Persistent history of scored applications, officer notes, and policy overrides.
            </p>
          </div>
          <div className="log-actions no-print">
            <input
              type="text"
              className="log-search"
              placeholder="Filter by customer ID or note..."
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            <button
              type="button"
              className="secondary-btn"
              onClick={() => window.print()}
              disabled={filtered.length === 0}
            >
              Print Memo
            </button>
          </div>
        </div>

        <div className="tier-pills no-print" style={{ marginBottom: 14 }}>
          {["ALL", "Approve", "Manual Review", "Decline"].map((t) => (
            <button
              key={t}
              type="button"
              className={`pill-btn ${filter === t ? "active" : ""}`}
              onClick={() => setFilter(t)}
            >
              {t === "ALL" ? "All Decisions" : t}
            </button>
          ))}
        </div>

        {filtered.length === 0 ? (
          <div className="cold-start-note">
            No decisions recorded yet. Score an applicant on the{" "}
            <strong>Loan Underwriting</strong> tab and click <strong>Save Decision</strong> to
            build your audit log.
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Date (UTC)</th>
                  <th>Applicant</th>
                  <th className="num">Amount (KES)</th>
                  <th className="num">Term</th>
                  <th className="num">PD</th>
                  <th className="num">Exp. Loss</th>
                  <th className="num">Score</th>
                  <th>Model Rec.</th>
                  <th>Final Decision</th>
                  <th>Officer Note</th>
                  <th className="no-print" />
                </tr>
              </thead>
              <tbody>
                {filtered.map((d) => {
                  const isOverride = d.final_decision !== d.model_decision;
                  return (
                    <tr key={d.id}>
                      <td className="mono small">{d.created_at.replace("T", " ").slice(0, 16)}</td>
                      <td>
                        <strong>{d.applicant_label}</strong>
                        <div className="muted small">
                          {d.loan_type} &bull; {d.new_versus_repeat}
                        </div>
                      </td>
                      <td className="num mono">{Math.round(d.total_amount).toLocaleString()}</td>
                      <td className="num mono">{d.duration}d</td>
                      <td className="num mono">{(d.default_probability * 100).toFixed(2)}%</td>
                      <td className="num mono">{Math.round(d.expected_loss).toLocaleString()}</td>
                      <td className="num mono">
                        <strong>{d.credit_score}</strong>
                      </td>
                      <td>
                        <span className={BADGE_CLASS[d.model_decision] || "badge"}>
                          {d.model_decision}
                        </span>
                      </td>
                      <td>
                        <span className={BADGE_CLASS[d.final_decision] || "badge"}>
                          {d.final_decision}
                        </span>
                        {isOverride && <span className="override-tag">Override</span>}
                      </td>
                      <td className="small">{d.officer_note || <span className="muted">—</span>}</td>
                      <td className="no-print">
                        <button
                          type="button"
                          className="icon-del-btn"
                          disabled={deletingId === d.id}
                          onClick={() => handleDelete(d.id)}
                          title="Delete entry"
                        >
                          &times;
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
}
