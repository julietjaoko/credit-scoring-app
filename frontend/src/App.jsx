import React, { useEffect, useState } from "react";
import { fetchHealth, fetchModelInfo, fetchSampleApplicants } from "./api";
import SingleLoanTab from "./components/SingleLoanTab";
import BatchUploadTab from "./components/BatchUploadTab";
import ModelMetricsTab from "./components/ModelMetricsTab";

const TABS = [
  { id: "single", label: "Single Loan Underwriting" },
  { id: "batch", label: "Batch CSV Scoring" },
  { id: "metrics", label: "Model Performance & Calibration" },
];

export default function App() {
  const [activeTab, setActiveTab] = useState("single");
  const [health, setHealth] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [samples, setSamples] = useState([]);
  const [apiOffline, setApiOffline] = useState(false);

  useEffect(() => {
    Promise.all([fetchHealth(), fetchModelInfo(), fetchSampleApplicants()])
      .then(([h, info, samp]) => {
        setHealth(h);
        setModelInfo(info);
        setSamples(samp);
        setApiOffline(false);
      })
      .catch(() => {
        setApiOffline(true);
      });
  }, []);

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark">CS</div>
            <div>
              <h1>Credit Scoring Studio</h1>
              <p>Calibrated Default Probability &amp; SHAP Risk Underwriting</p>
            </div>
          </div>

          <div className={`status-pill ${apiOffline ? "offline" : "online"}`}>
            <span className="dot" />
            {apiOffline
              ? "Backend Offline (start uvicorn on :8000)"
              : `API Live • Model v${health?.model_version || "1.0.0"}`}
          </div>
        </div>
      </header>

      <nav className="tab-bar">
        <div className="tab-inner">
          {TABS.map((t) => (
            <button
              key={t.id}
              type="button"
              className={`tab-btn ${activeTab === t.id ? "active" : ""}`}
              onClick={() => setActiveTab(t.id)}
            >
              {t.label}
            </button>
          ))}
        </div>
      </nav>

      <main className="content">
        {apiOffline && (
          <div className="alert error" style={{ marginBottom: 16 }}>
            Cannot reach FastAPI backend at <code>http://127.0.0.1:8000</code>. Start it with:{" "}
            <code>.\backend\venv\Scripts\uvicorn.exe backend.main:app --reload --port 8000</code>
          </div>
        )}

        {activeTab === "single" && (
          <SingleLoanTab samples={samples} modelInfo={modelInfo} />
        )}
        {activeTab === "batch" && <BatchUploadTab />}
        {activeTab === "metrics" && <ModelMetricsTab modelInfo={modelInfo} />}
      </main>
    </div>
  );
}
