import React, { useCallback, useEffect, useState } from "react";
import {
  fetchHealth,
  fetchModelInfo,
  fetchSampleApplicants,
  listDecisions,
} from "./api";
import SingleLoanTab from "./components/SingleLoanTab";
import DecisionLogTab from "./components/DecisionLogTab";
import ModelMetricsTab from "./components/ModelMetricsTab";

export default function App() {
  const [activeTab, setActiveTab] = useState("single");
  const [health, setHealth] = useState(null);
  const [modelInfo, setModelInfo] = useState(null);
  const [samples, setSamples] = useState([]);
  const [decisions, setDecisions] = useState([]);
  const [apiOffline, setApiOffline] = useState(false);

  const refreshDecisions = useCallback(() => {
    listDecisions(50)
      .then(setDecisions)
      .catch(() => {});
  }, []);

  useEffect(() => {
    Promise.all([
      fetchHealth(),
      fetchModelInfo(),
      fetchSampleApplicants(),
      listDecisions(50),
    ])
      .then(([h, info, samp, decs]) => {
        setHealth(h);
        setModelInfo(info);
        setSamples(samp);
        setDecisions(decs);
        setApiOffline(false);
      })
      .catch(() => {
        setApiOffline(true);
      });
  }, []);

  const tabs = [
    { id: "single", label: "Underwriting" },
    { id: "decisions", label: "Decision Log", count: decisions.length },
    { id: "metrics", label: "Risk Policy" },
  ];

  return (
    <div className="app-shell">
      <header className="topbar no-print">
        <div className="topbar-inner">
          <div className="topbar-left">
            <div className="brand">
              <svg
                className="brand-emblem"
                viewBox="0 0 24 24"
                fill="none"
                aria-hidden="true"
              >
                <rect x="2" y="13" width="4" height="9" rx="1" fill="currentColor" />
                <rect x="10" y="8" width="4" height="14" rx="1" fill="currentColor" />
                <rect x="18" y="3" width="4" height="19" rx="1" fill="#166534" />
              </svg>
              <span className="brand-wordmark">KrediDesk</span>
            </div>

            <nav className="inline-nav" aria-label="Main navigation">
              {tabs.map((t) => (
                <button
                  key={t.id}
                  type="button"
                  className={`nav-link ${activeTab === t.id ? "active" : ""}`}
                  onClick={() => setActiveTab(t.id)}
                >
                  {t.label}
                  {typeof t.count === "number" && t.count > 0 && (
                    <span className="nav-count mono">{t.count}</span>
                  )}
                </button>
              ))}
            </nav>
          </div>

          <div className={`status-indicator ${apiOffline ? "offline" : "online"}`}>
            <span className="status-dot" />
            <span>
              {apiOffline ? "API offline" : `Live · v${health?.model_version || "1.0.0"}`}
            </span>
          </div>
        </div>
      </header>

      <main className="content">
        {apiOffline && (
          <div className="alert error" style={{ marginBottom: 20 }}>
            Cannot reach FastAPI backend at <code>http://127.0.0.1:8000</code>. Start it with:{" "}
            <code>.\backend\venv\Scripts\uvicorn.exe backend.main:app --reload --port 8000</code>
          </div>
        )}

        {activeTab === "single" && (
          <SingleLoanTab
            samples={samples}
            modelInfo={modelInfo}
            onDecisionSaved={refreshDecisions}
          />
        )}
        {activeTab === "decisions" && (
          <DecisionLogTab decisions={decisions} onRefresh={refreshDecisions} />
        )}
        {activeTab === "metrics" && <ModelMetricsTab modelInfo={modelInfo} />}
      </main>
    </div>
  );
}
