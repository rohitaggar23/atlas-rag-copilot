async function api(path, method = "GET", body = null) {
  const response = await fetch(path, {
    method,
    headers: body ? { "Content-Type": "application/json" } : {},
    body: body ? JSON.stringify(body) : null,
  });

  if (!response.ok) {
    const text = await response.text();
    throw new Error(text || `Request failed: ${response.status}`);
  }

  return response.json();
}

function $(id) {
  return document.getElementById(id);
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatJson(payload) {
  return JSON.stringify(payload, null, 2);
}

function asNumber(value, fallback = 0) {
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

function setBusy(button, busy, label) {
  if (!button) return;
  if (busy) {
    button.dataset.originalText = button.textContent;
    button.textContent = label;
    button.disabled = true;
  } else {
    button.textContent = button.dataset.originalText || button.textContent;
    button.disabled = false;
  }
}

async function refreshHealth() {
  const status = $("health-status");
  try {
    const health = await api("/api/v1/health");
    status.textContent = health.status || "ok";
    status.className = "status-pill is-ok";
    $("health-documents").textContent = health.documents ?? 0;
    $("health-chunks").textContent = health.chunks ?? 0;
  } catch {
    status.textContent = "offline";
    status.className = "status-pill is-error";
  }
}

function renderDocuments(documents) {
  const container = $("documents");
  $("document-count").textContent = documents.length;

  if (!documents.length) {
    container.innerHTML = '<div class="empty-state">No documents indexed yet.</div>';
    return;
  }

  container.innerHTML = documents
    .map(
      (doc) => `
        <article class="document-row">
          <strong>${escapeHtml(doc.title)}</strong>
          <p>${escapeHtml(doc.document_id)}</p>
          <p>${escapeHtml(doc.chunk_count)} indexable chunks</p>
          <p>${escapeHtml(doc.source_uri)}</p>
        </article>
      `,
    )
    .join("");
}

async function refreshDocuments() {
  const data = await api("/api/v1/documents");
  renderDocuments(data.documents || []);
  await refreshHealth();
}

async function ingestSample() {
  const button = $("ingest-sample-btn");
  const status = $("ingest-status");
  setBusy(button, true, "Indexing");
  status.textContent = "Indexing sample corpus.";

  try {
    const data = await api("/api/v1/ingest", "POST", { paths: ["data/sample_corpus"] });
    status.textContent = `Indexed ${data.documents_ingested} documents and ${data.indexable_chunks} searchable chunks.`;
    await refreshDocuments();
  } catch (error) {
    status.textContent = error.message;
  } finally {
    setBusy(button, false);
  }
}

function requestPayload() {
  return {
    query: $("query").value.trim(),
    top_k: asNumber($("top-k").value, 8),
    use_multi_query: $("use-multi-query").checked,
    use_hyde: $("use-hyde").checked,
  };
}

function renderAnswer(result) {
  const answerPanel = $("answer-panel");
  const confidence = asNumber(result.confidence);
  const groundedness = asNumber(result.groundedness_score);
  $("answer-confidence").textContent = confidence.toFixed(2);

  const citations = (result.citations || [])
    .map(
      (citation) => `
        <article class="citation-row">
          <strong>${escapeHtml(citation.label)} - ${escapeHtml(citation.title)}</strong>
          <p>${escapeHtml(citation.document_id)} / ${escapeHtml(citation.chunk_id)}</p>
          <p>${escapeHtml(citation.quote)}</p>
        </article>
      `,
    )
    .join("");

  answerPanel.className = "";
  answerPanel.innerHTML = `
    <div class="answer-text">${escapeHtml(result.answer || "No answer generated.")}</div>
    <div class="score-row">
      <span class="score-badge">confidence ${confidence.toFixed(2)}</span>
      <span class="score-badge">groundedness ${groundedness.toFixed(2)}</span>
      <span class="score-badge">${(result.citations || []).length} citations</span>
    </div>
    <h3 class="section-title">Citations</h3>
    <div class="citation-list">${citations || '<div class="empty-state">No citations returned.</div>'}</div>
    <h3 class="section-title">Diagnostics</h3>
    <pre>${escapeHtml(formatJson(result.diagnostics || {}))}</pre>
  `;
}

function scoreWidth(value) {
  const n = Math.max(0, Math.min(1, asNumber(value)));
  return `${Math.round(n * 100)}%`;
}

function renderRetrieval(result) {
  const retrievalPanel = $("retrieval-panel");
  const rows = result.results || [];
  $("retrieval-count").textContent = rows.length;

  const rowHtml = rows
    .map((row, index) => {
      const chunk = row.chunk || {};
      const finalScore = asNumber(row.final_score);
      const fusedScore = asNumber(row.fused_score);
      const rerankScore = asNumber(row.rerank_score);

      return `
        <article class="retrieval-row">
          <strong>#${index + 1} ${escapeHtml(chunk.title)}</strong>
          <p>${escapeHtml(chunk.document_id)} / ${escapeHtml(chunk.chunk_id)}</p>
          <div class="rank-line">
            <span class="rank-label">final</span>
            <span class="rank-meter"><i style="width: ${scoreWidth(finalScore)}"></i></span>
          </div>
          <div class="rank-line">
            <span class="rank-label">fused</span>
            <span class="rank-meter"><i style="width: ${scoreWidth(fusedScore)}"></i></span>
          </div>
          <div class="rank-line">
            <span class="rank-label">rerank</span>
            <span class="rank-meter"><i style="width: ${scoreWidth(rerankScore)}"></i></span>
          </div>
          <p>${escapeHtml(chunk.text)}</p>
        </article>
      `;
    })
    .join("");

  retrievalPanel.className = "";
  retrievalPanel.innerHTML = `
    <h3 class="section-title">Query variants</h3>
    <pre>${escapeHtml(formatJson(result.query_variants || []))}</pre>
    <h3 class="section-title">Ranked chunks</h3>
    <div class="retrieval-list">${rowHtml || '<div class="empty-state">No retrieval results.</div>'}</div>
  `;
}

async function askQuestion() {
  const payload = requestPayload();
  if (!payload.query) return;

  const button = $("ask-btn");
  setBusy(button, true, "Generating");
  try {
    const result = await api("/api/v1/ask", "POST", payload);
    renderAnswer(result);
  } catch (error) {
    $("answer-panel").className = "empty-state";
    $("answer-panel").textContent = error.message;
  } finally {
    setBusy(button, false);
  }
}

async function inspectRetrieval() {
  const payload = requestPayload();
  if (!payload.query) return;

  const button = $("retrieve-btn");
  setBusy(button, true, "Inspecting");
  try {
    const result = await api("/api/v1/retrieve", "POST", payload);
    renderRetrieval(result);
  } catch (error) {
    $("retrieval-panel").className = "empty-state";
    $("retrieval-panel").textContent = error.message;
  } finally {
    setBusy(button, false);
  }
}

async function runEvaluation() {
  const button = $("eval-btn");
  const target = $("eval-output");
  setBusy(button, true, "Running");
  target.textContent = "Running evaluation.";

  try {
    const result = await api("/api/v1/evaluate", "POST", {});
    target.textContent = formatJson(result);
  } catch (error) {
    target.textContent = error.message;
  } finally {
    setBusy(button, false);
  }
}

$("query-form").addEventListener("submit", (event) => {
  event.preventDefault();
  askQuestion();
});
$("refresh-docs-btn").addEventListener("click", refreshDocuments);
$("ingest-sample-btn").addEventListener("click", ingestSample);
$("retrieve-btn").addEventListener("click", inspectRetrieval);
$("eval-btn").addEventListener("click", runEvaluation);

refreshHealth();
refreshDocuments().catch(() => {});
