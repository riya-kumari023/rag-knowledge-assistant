"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const state = { info: null, controller: null, docOffset: 0, docQuery: "" };
const CITATION = /\[(\d{1,3}(?:\s*[,;]\s*\d{1,3})*)\]/g;

// ---- helpers ---------------------------------------------------------------------------------

function escapeHtml(text) {
  return text.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);
}

function formatNumber(n) {
  return new Intl.NumberFormat().format(n);
}

function formatMs(ms) {
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${Math.round(ms)} ms`;
}

async function errorMessage(response) {
  try {
    const body = await response.json();
    if (typeof body.detail === "string") return body.detail;
    if (body.detail?.message) return [body.detail.message, ...(body.detail.errors || [])].join(" ");
    if (Array.isArray(body.detail)) return body.detail.map((d) => d.msg).join("; ");
  } catch { /* not JSON */ }
  return `The server answered ${response.status} ${response.statusText}.`;
}

/** Escaped text with **bold**, lists and paragraphs, and [n] turned into source buttons. */
function renderAnswer(text, sourceCount) {
  const inline = (line) =>
    escapeHtml(line)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(CITATION, (match, group) => {
        const numbers = group.split(/[,;]/).map((n) => parseInt(n, 10));
        if (!numbers.every((n) => n >= 1 && n <= sourceCount)) return match;
        return numbers
          .map((n) => `<button type="button" class="cite" data-n="${n}" aria-label="Source ${n}">${n}</button>`)
          .join("");
      });

  const blocks = text.trim().split(/\n\s*\n/);
  return blocks
    .map((block) => {
      const lines = block.split("\n").filter((l) => l.trim());
      if (lines.length && lines.every((l) => /^\s*([-*•]|\d+[.)])\s+/.test(l))) {
        const ordered = /^\s*\d/.test(lines[0]);
        const items = lines.map((l) => `<li>${inline(l.replace(/^\s*([-*•]|\d+[.)])\s+/, ""))}</li>`).join("");
        return ordered ? `<ol>${items}</ol>` : `<ul>${items}</ul>`;
      }
      return `<p>${lines.map(inline).join("<br>")}</p>`;
    })
    .join("");
}

/** Read a server-sent-events body, calling onEvent(type, data) for each event. */
async function readEvents(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let boundary;
    while ((boundary = buffer.indexOf("\n\n")) !== -1) {
      const raw = buffer.slice(0, boundary);
      buffer = buffer.slice(boundary + 2);
      let type = "message";
      const data = [];
      for (const line of raw.split("\n")) {
        if (line.startsWith("event:")) type = line.slice(6).trim();
        else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
      }
      if (data.length) onEvent(type, JSON.parse(data.join("\n")));
    }
  }
}

// ---- server info -----------------------------------------------------------------------------

async function loadInfo() {
  const status = $("#status");
  try {
    const response = await fetch("/api/info");
    if (!response.ok) throw new Error(await errorMessage(response));
    const info = await response.json();
    state.info = info;
    $("#corpus-name").textContent = info.corpus;
    document.title = `Ask ${info.corpus} · Knowledge Assistant`;
    const how = info.answers.method === "llm" ? `answers by ${info.answers.model}` : "extractive answers";
    status.textContent = `${formatNumber(info.index.documents)} documents · ${how}`;
    status.title = `${formatNumber(info.index.chunks)} passages, embedded with ${info.index.dense_model}`;
    status.className = "status ok";
    $("#manage-open").hidden = !info.uploads_enabled;
    $("#upload-limits").textContent =
      `.txt, .md and .pdf files, up to ${info.limits.upload_mb} MB each and ${info.limits.files_per_upload} at a time.`;
    renderExamples(info.examples);
  } catch (error) {
    status.textContent = "Server unreachable";
    status.className = "status down";
    console.error(error);
  }
}

function renderExamples(examples) {
  const box = $("#examples");
  box.querySelectorAll(".example").forEach((el) => el.remove());
  if (!examples?.length) { box.hidden = true; return; }
  for (const question of examples) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "example";
    button.textContent = question;
    button.addEventListener("click", () => {
      $("#question").value = question;
      ask();
    });
    box.append(button);
  }
  box.hidden = false;
}

// ---- asking ----------------------------------------------------------------------------------

function newTurn(question) {
  const turn = $("#turn-template").content.firstElementChild.cloneNode(true);
  $(".turn-question", turn).textContent = question;
  const text = $(".answer-text", turn);
  text.innerHTML = '<p class="thinking">Searching the documents…</p>';
  text.classList.add("pending");
  $("#turns").prepend(turn);
  return turn;
}

function renderSources(turn, sources, cited = new Set()) {
  const list = $(".source-list", turn);
  list.replaceChildren();
  for (const source of sources) {
    const item = document.createElement("li");
    item.className = "source";
    item.dataset.n = source.number;
    if (cited.size) item.classList.add(cited.has(source.number) ? "cited" : "uncited");

    const number = document.createElement("span");
    number.className = "source-number";
    number.textContent = source.number;

    const title = document.createElement("div");
    title.className = "source-title";
    title.textContent = source.title || source.doc_id;

    const meta = document.createElement("div");
    meta.className = "source-meta";
    const passage = source.position > 0 ? ` · passage ${source.position + 1}` : "";
    meta.textContent = `${source.source || source.doc_id}${passage}`;
    meta.title = `Retrieval score ${source.score.toFixed(4)}`;

    const text = document.createElement("div");
    text.className = "source-text";
    text.textContent = source.text;

    const toggle = document.createElement("button");
    toggle.type = "button";
    toggle.className = "source-toggle";
    toggle.textContent = "Show full passage";
    toggle.addEventListener("click", () => {
      const open = item.classList.toggle("open");
      toggle.textContent = open ? "Show less" : "Show full passage";
    });

    item.append(number, title, meta, text, toggle);
    list.append(item);
  }
  $(".sources", turn).hidden = sources.length === 0;
}

function showWarnings(turn, warnings, kind = "warning") {
  const box = $(".warnings", turn);
  for (const message of warnings) {
    const p = document.createElement("p");
    p.className = kind;
    p.textContent = message;
    box.append(p);
  }
}

function setBusy(busy) {
  const button = $("#ask-button");
  button.textContent = busy ? "Stop" : "Ask";
  button.classList.toggle("stop", busy);
}

async function ask() {
  if (state.controller) { state.controller.abort(); return; }
  const question = $("#question").value.trim();
  if (!question) { $("#question").focus(); return; }

  // Keep the question in the address bar, so an answer can be shared or reloaded.
  history.replaceState(null, "", `?q=${encodeURIComponent(question)}`);
  const turn = newTurn(question);
  const textBox = $(".answer-text", turn);
  let text = "";
  let sourceCount = 0;
  let frame = 0;
  const paint = () => {
    frame = 0;
    textBox.innerHTML = renderAnswer(text, sourceCount);
  };

  state.controller = new AbortController();
  setBusy(true);
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "text/event-stream" },
      body: JSON.stringify({ question, k: Number($("#k").value), mode: $("#mode").value, stream: true }),
      signal: state.controller.signal,
    });
    if (!response.ok) throw new Error(await errorMessage(response));

    await readEvents(response, (type, data) => {
      if (type === "sources") {
        sourceCount = data.sources.length;
        renderSources(turn, data.sources);
        textBox.innerHTML = sourceCount ? '<p class="thinking">Writing the answer…</p>' : "";
      } else if (type === "token") {
        text += data.text;
        if (!frame) frame = requestAnimationFrame(paint);
      } else if (type === "done") {
        if (frame) cancelAnimationFrame(frame);
        text = data.answer;
        paint();
        textBox.classList.remove("pending");
        renderSources(turn, data.sources, new Set(data.citations));
        showWarnings(turn, data.warnings);
        const label = data.method === "llm" ? data.model : data.method === "extractive" ? "extractive" : "no results";
        const timings = [];
        if (data.timings_ms.retrieval != null) timings.push(`search ${formatMs(data.timings_ms.retrieval)}`);
        if (data.timings_ms.generation != null) timings.push(`answer ${formatMs(data.timings_ms.generation)}`);
        $(".answer-meta", turn).innerHTML =
          `<span class="badge">${escapeHtml(label)}</span>${escapeHtml(timings.join(" · "))}`;
      } else if (type === "error") {
        throw new Error(data.detail);
      }
    });
  } catch (error) {
    textBox.classList.remove("pending");
    if (error.name === "AbortError") {
      showWarnings(turn, ["Stopped."], "notice");
    } else {
      if (!text) textBox.replaceChildren();
      showWarnings(turn, [error.message || "Something went wrong."], "error");
    }
  } finally {
    textBox.classList.remove("pending");
    state.controller = null;
    setBusy(false);
  }
}

// Citations: hover links a citation to its source; click scrolls to it and opens it.
document.addEventListener("click", (event) => {
  const cite = event.target.closest(".cite");
  if (!cite) return;
  const source = cite.closest(".turn")?.querySelector(`.source[data-n="${cite.dataset.n}"]`);
  if (!source) return;
  source.classList.add("open", "flash");
  source.querySelector(".source-toggle").textContent = "Show less";
  source.scrollIntoView({ behavior: "smooth", block: "nearest" });
  setTimeout(() => source.classList.remove("flash"), 1400);
});

for (const kind of ["mouseover", "mouseout"]) {
  document.addEventListener(kind, (event) => {
    const cite = event.target.closest?.(".cite");
    if (!cite) return;
    const source = cite.closest(".turn")?.querySelector(`.source[data-n="${cite.dataset.n}"]`);
    source?.classList.toggle("linked", kind === "mouseover");
  });
}

// ---- document management ----------------------------------------------------------------------

function authHeaders() {
  const token = $("#token").value.trim();
  sessionStorage.setItem("rag-admin-token", token);
  return token ? { Authorization: `Bearer ${token}` } : {};
}

async function loadDocuments(reset = true) {
  if (reset) state.docOffset = 0;
  const params = new URLSearchParams({ offset: state.docOffset, limit: 50 });
  if (state.docQuery) params.set("q", state.docQuery);
  const list = $("#doc-list");
  try {
    const response = await fetch(`/api/documents?${params}`);
    if (!response.ok) throw new Error(await errorMessage(response));
    const page = await response.json();
    if (reset) list.replaceChildren();
    for (const doc of page.documents) {
      const item = document.createElement("li");
      const name = document.createElement("div");
      name.className = "doc-name";
      const title = document.createElement("strong");
      title.textContent = doc.title || doc.doc_id;
      const meta = document.createElement("span");
      meta.textContent = `${doc.doc_id} · ${doc.chunks} passage${doc.chunks === 1 ? "" : "s"}`;
      name.append(title, meta);
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "ghost";
      remove.textContent = "Delete";
      remove.addEventListener("click", () => deleteDocument(doc.doc_id, item));
      item.append(name, remove);
      list.append(item);
    }
    state.docOffset += page.documents.length;
    $("#doc-total").textContent = `(${formatNumber(page.total)})`;
    $("#doc-more").hidden = state.docOffset >= page.total;
  } catch (error) {
    list.innerHTML = `<li class="error">${escapeHtml(error.message)}</li>`;
  }
}

async function deleteDocument(docId, item) {
  if (!confirm(`Remove “${docId}” from the index?`)) return;
  const response = await fetch(`/api/documents/${encodeURIComponent(docId).replace(/%2F/g, "/")}`, {
    method: "DELETE",
    headers: authHeaders(),
  });
  if (!response.ok) { alert(await errorMessage(response)); return; }
  item.remove();
  loadInfo();
}

async function uploadFiles(event) {
  event.preventDefault();
  const files = $("#files").files;
  const result = $("#upload-result");
  if (!files.length) return;
  const form = new FormData();
  for (const file of files) form.append("files", file);
  const button = $("#upload-form button");
  button.disabled = true;
  result.hidden = false;
  result.className = "notice";
  result.textContent = `Indexing ${files.length} file${files.length === 1 ? "" : "s"}…`;
  try {
    const response = await fetch("/api/documents", { method: "POST", headers: authHeaders(), body: form });
    if (!response.ok) throw new Error(await errorMessage(response));
    const body = await response.json();
    const added = body.added.map((d) => `${d.title || d.doc_id} (${d.chunks} passages)`).join(", ");
    result.textContent = `Indexed: ${added}.` + (body.errors.length ? ` Skipped: ${body.errors.join("; ")}` : "");
    $("#files").value = "";
    loadDocuments();
    loadInfo();
  } catch (error) {
    result.className = "error";
    result.textContent = error.message;
  } finally {
    button.disabled = false;
  }
}

// ---- wiring ----------------------------------------------------------------------------------

document.addEventListener("DOMContentLoaded", () => {
  $("#ask-form").addEventListener("submit", (event) => { event.preventDefault(); ask(); });
  $("#question").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!state.controller) ask();
    }
  });

  const dialog = $("#manage");
  $("#token").value = sessionStorage.getItem("rag-admin-token") || "";
  $("#manage-open").addEventListener("click", () => { dialog.showModal(); loadDocuments(); });
  $("#upload-form").addEventListener("submit", uploadFiles);
  $("#doc-more").addEventListener("click", () => loadDocuments(false));
  let filterTimer = 0;
  $("#doc-filter").addEventListener("input", (event) => {
    clearTimeout(filterTimer);
    filterTimer = setTimeout(() => { state.docQuery = event.target.value.trim(); loadDocuments(); }, 250);
  });

  loadInfo();
  const shared = new URLSearchParams(location.search).get("q");
  if (shared) {
    $("#question").value = shared.slice(0, 1000);
    ask();
  } else {
    $("#question").focus();
  }
});
