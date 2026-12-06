import React, { useState } from "react";
import { downloadBatchCsv, predictBatchJson } from "../api";

const BADGE_CLASS = {
  Approve: "badge approve",
  "Manual Review": "badge review",
  Decline: "badge decline",
  "Skipped (Zero Funded)": "badge skipped",
};

export default function BatchUploadTab() {
  const [file, setFile] = useState(null);
  const [report, setReport] = useState(null);
  const [loading, setLoading] = useState(false);
  const [downloading, setDownloading] = useState(false);
  const [error, setError] = useState("");
  const [filterDecision, setFilterDecision] = useState("ALL");

  const handleScore = async () => {
    if (!file) return;
    setLoading(true);
    setError("");
    try {
      const data = await predictBatchJson(file, 100);
      setReport(data);
      setFilterDecision("ALL");
    } catch (err) {
      setError(err.message || "Batch scoring failed");
    } finally {
      setLoading(false);
    }
  };

  const handleDownload = async () => {
    if (!file) return;
    setDownloading(true);
    setError("");
    try {
      await downloadBatchCsv(file);
    } catch (err) {
      setError(err.message || "Download failed");
    } finally {
      setDownloading(false);
    }
  };

  const filteredPreview = report
    ? report.preview.filter(
        (r) => filterDecision === "ALL" || r.decision === filterDecision
      )
    : [];

  return (
    <div className="stack">
      <section className="card">
        <div className="card-head">
          <div>
            <h2>Batch CSV Scoring (Test.csv Compatible)</h2>
            <p className="muted">
              Upload any loan CSV (including <code>data/Test.csv</code>). Returning borrowers are
              automatically enriched with point-in-time history, zero-funded rows are skipped, and
              out-of-domain rows are flagged.
            </p>
          </div>
        </div>

        <div className="upload-row">
          <label className="file-drop">
            <input
              type="file"
              accept=".csv"
              onChange={(e) => {
                setFile(e.target.files?.[0] || null);
                setError("");
              }}
            />
            <span className="file-title">
              {file ? file.name : "Choose a CSV file (e.g. data/Test.csv)"}
            </span>
            <span className="muted">
              {file
                ? `${(file.size / 1024).toFixed(1)} KB selected`
                : "Required columns: Total_Amount, Amount_Funded_By_Lender, duration, loan_type, lender_id, New_versus_Repeat"}
            </span>
          </label>

          <div className="upload-actions">
            <button
              type="button"
              className="primary-btn"
              disabled={!file || loading}
              onClick={handleScore}
            >
              {loading ? "Scoring Batch..." : "Run Batch Scoring"}
            </button>
            <button
              type="button"
              className="secondary-btn"
              disabled={!file || downloading}
              onClick={handleDownload}
            >
              {downloading ? "Preparing CSV..." : "Download Full Scored CSV"}
            </button>
          </div>
        </div>

        {error && <div className="alert error" style={{ marginTop: 12 }}>{error}</div>}
      </section>

      {report && (
        <>
          <div className="kpi-grid">
            <div className="kpi-card">
              <span>Total Uploaded</span>
              <strong className="mono">{report.total_rows.toLocaleString()}</strong>
            </div>
            <div className="kpi-card">
              <span>Scored Funded Loans</span>
              <strong className="mono">{report.scored_rows.toLocaleString()}</strong>
            </div>
            <div className="kpi-card">
              <span>Skipped (Zero Funded)</span>
              <strong className="mono">{report.zero_funded_rows.toLocaleString()}</strong>
            </div>
            <div className="kpi-card">
              <span>Out-of-Domain Flagged</span>
              <strong className="mono warn-text">
                {report.out_of_domain_rows.toLocaleString()}
              </strong>
            </div>
            <div className="kpi-card">
              <span>Mean Calibrated PD</span>
              <strong className="mono">
                {report.mean_default_probability !== null
                  ? `${(report.mean_default_probability * 100).toFixed(2)}%`
                  : "—"}
              </strong>
            </div>
          </div>

          <section className="card">
            <div className="card-head row-between">
              <div>
                <h3>Decision Breakdown & Preview (First {report.preview.length} Rows)</h3>
                <div className="tier-pills">
                  {Object.entries(report.decision_counts).map(([k, v]) => (
                    <button
                      key={k}
                      type="button"
                      className={`pill-btn ${filterDecision === k ? "active" : ""}`}
                      onClick={() =>
                        setFilterDecision(filterDecision === k ? "ALL" : k)
                      }
                    >
                      {k}: <strong className="mono">{v.toLocaleString()}</strong>
                    </button>
                  ))}
                  {filterDecision !== "ALL" && (
                    <button
                      type="button"
                      className="pill-btn"
                      onClick={() => setFilterDecision("ALL")}
                    >
                      Show All
                    </button>
                  )}
                </div>
              </div>
            </div>

            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>ID</th>
                    <th>Country</th>
                    <th>Lender</th>
                    <th>Loan Type</th>
                    <th className="num">Amount</th>
                    <th className="num">Days</th>
                    <th className="num">Calibrated PD</th>
                    <th className="num">Score</th>
                    <th>Decision</th>
                    <th>Domain</th>
                  </tr>
                </thead>
                <tbody>
                  {filteredPreview.map((row) => (
                    <tr key={row.id}>
                      <td className="mono small">{row.id}</td>
                      <td>{row.country_id}</td>
                      <td className="mono">{row.lender_id}</td>
                      <td>{row.loan_type}</td>
                      <td className="num mono">{row.total_amount.toLocaleString()}</td>
                      <td className="num mono">{row.duration}</td>
                      <td className="num mono">
                        {row.default_probability !== null
                          ? `${(row.default_probability * 100).toFixed(2)}%`
                          : "—"}
                      </td>
                      <td className="num mono">{row.credit_score ?? "—"}</td>
                      <td>
                        <span className={BADGE_CLASS[row.decision] || "badge"}>
                          {row.decision}
                        </span>
                      </td>
                      <td>
                        {row.out_of_domain ? (
                          <span className="badge ood">OOD</span>
                        ) : (
                          <span className="muted small">In-domain</span>
                        )}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </section>
        </>
      )}
    </div>
  );
}
