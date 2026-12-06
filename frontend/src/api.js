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

export async function predictBatchJson(file, previewLimit = 100) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(
    `${API_BASE}/predict-batch?response_format=json&preview_limit=${previewLimit}`,
    { method: "POST", body: form }
  );
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function downloadBatchCsv(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/predict-batch?response_format=csv`, {
    method: "POST",
    body: form,
  });
  if (!res.ok) throw new Error(await parseError(res));
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = "scored_loans.csv";
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}
