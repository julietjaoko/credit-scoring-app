const API_BASE = import.meta.env.VITE_API_URL || "/api";

async function parseError(res) {
  try {
    const body = await res.json();
    if (typeof body.detail === "string") return body.detail;
    if (Array.isArray(body.detail)) {
      return body.detail
        .map((err) => {
          const loc = Array.isArray(err.loc) ? err.loc.slice(1).join(".") : "";
          return loc ? `${loc}: ${err.msg}` : err.msg;
        })
        .join(" • ");
    }
    return `Request failed (${res.status})`;
  } catch {
    return `Request failed (${res.status})`;
  }
}

export async function fetchHealth() {
  const res = await fetch(`${API_BASE}/health`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchModelInfo() {
  const res = await fetch(`${API_BASE}/model-info`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchSampleApplicants() {
  const res = await fetch(`${API_BASE}/sample-applicants`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function predictSingleLoan(payload) {
  const res = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function searchCustomers(query = "", limit = 8) {
  const params = new URLSearchParams({ q: query, limit: String(limit) });
  const res = await fetch(`${API_BASE}/customers/search?${params}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function listDecisions(limit = 50) {
  const res = await fetch(`${API_BASE}/decisions?limit=${limit}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function saveDecision(payload) {
  const res = await fetch(`${API_BASE}/decisions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteDecision(id) {
  const res = await fetch(`${API_BASE}/decisions/${id}`, { method: "DELETE" });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function simulatePolicy(approveMax, reviewMax) {
  const params = new URLSearchParams({
    approve_max: String(approveMax),
    review_max: String(reviewMax),
  });
  const res = await fetch(`${API_BASE}/policy-simulation?${params}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}
