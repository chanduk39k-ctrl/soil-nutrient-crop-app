const API_BASE = (import.meta.env.VITE_API_BASE || "/api").replace(/\/+$/, "");

async function parseJsonResponse(res) {
  const contentType = res.headers.get("content-type") || "";
  if (!contentType.includes("application/json")) {
    if (!res.ok) {
      throw new Error(`Request failed with status ${res.status}`);
    }
    throw new Error(
      "Backend API returned non-JSON response. Set VITE_API_BASE to your live FastAPI backend URL."
    );
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    const detail = data?.detail || `Request failed with status ${res.status}`;
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return data;
}

export async function fetchSchema() {
  const res = await fetch(`${API_BASE}/schema`);
  return parseJsonResponse(res);
}

export async function fetchEvaluation() {
  const res = await fetch(`${API_BASE}/models/evaluation`);
  return parseJsonResponse(res);
}

export async function trainModels(datasetName = null, randomState = 42) {
  const res = await fetch(`${API_BASE}/models/train`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ dataset_name: datasetName, random_state: randomState }),
  });
  return parseJsonResponse(res);
}

export async function uploadDataset(file, trainImmediately = true) {
  const form = new FormData();
  form.append("file", file);
  form.append("train_immediately", String(trainImmediately));
  const res = await fetch(`${API_BASE}/datasets/upload`, {
    method: "POST",
    body: form,
  });
  return parseJsonResponse(res);
}

export async function extractSoilReport(file) {
  const form = new FormData();
  form.append("file", file);
  const res = await fetch(`${API_BASE}/reports/extract`, {
    method: "POST",
    body: form,
  });
  return parseJsonResponse(res);
}

export async function extractSampleReport(sampleName) {
  const res = await fetch(`${API_BASE}/reports/samples/${encodeURIComponent(sampleName)}/extract`, {
    method: "POST",
  });
  return parseJsonResponse(res);
}

export async function predictCrop(payload) {
  const res = await fetch(`${API_BASE}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return parseJsonResponse(res);
}
