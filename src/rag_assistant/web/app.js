"use strict";

const $ = (selector, root = document) => root.querySelector(selector);
const state = { info: null, controller: null, docOffset: 0, docQuery: "" };
// A citation such as "[2]" or "[1, 3]", the space before it and the punctuation after it.
const CITED = /(\s?)\[(\d{1,3}(?:\s*[,;]\s*\d{1,3})*)\]([.,;:!?)]*)/g;
const ARROW = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M5 12h13M13 6l6 6-6 6"/></svg>';
const STOPWORDS = new Set(
  ("about above after again also among and any are been before being between both but can could " +
    "did does doing down during each few for from further had has have having her here hers him his " +
    "how into its itself just more most much not now off once only other our out over own same she " +
    "should some such than that the their theirs them then there these they this those through too " +
    "under until very was were what when where which while who whom why will with would you your")
    .split(" "),
);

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

let toastTimer = 0;
function toast(message) {
  const box = $("#toast");
  box.textContent = message;
  box.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { box.hidden = true; }, 2200);
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    return true;
  } catch {
    // No clipboard API (an insecure page or an old browser): copy through a hidden text area.
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.className = "visually-hidden";
    document.body.append(area);
    area.select();
    const ok = document.execCommand("copy");
    area.remove();
    return ok;
  }
}

const SUFFIXES = ["ations", "ation", "ments", "ment", "ings", "ing", "ies", "es", "ed", "ly", "s"];

/** A word without a common English ending, so "fractures" also marks "fracture". */
function stem(word) {
  for (const suffix of SUFFIXES) {
    if (word.endsWith(suffix) && word.length - suffix.length >= 4) return word.slice(0, -suffix.length);
  }
  return word;
}

/** A regular expression for the meaningful words of a question, to mark them in passages. */
function termPattern(question) {
  const words = (question.toLowerCase().match(/[\p{L}\p{N}][\p{L}\p{N}-]{2,}/gu) || [])
    .filter((w) => !STOPWORDS.has(w))
    .map(stem)
    .map((w) => w.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  const unique = [...new Set(words)].sort((a, b) => b.length - a.length);
  return unique.length ? new RegExp(`(?<![\\p{L}\\p{N}])((?:${unique.join("|")})[\\p{L}\\p{N}]*)`, "giu") : null;
}

/** Escaped text with the words that match `pattern` wrapped in <mark>. */
function highlight(text, pattern) {
  if (!pattern) return escapeHtml(text);
  return text
    .split(pattern)
    .map((part, i) => (i % 2 ? `<mark>${escapeHtml(part)}</mark>` : escapeHtml(part)))
    .join("");
}

/** Escaped text with **bold**, lists and paragraphs, and [n] turned into source buttons. */
function renderAnswer(text, sourceCount) {
  const inline = (line) =>
    escapeHtml(line)
      .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
      .replace(CITED, (match, space, group, punctuation) => {
        const numbers = group.split(/[,;]/).map((n) => parseInt(n, 10));
        if (!numbers.every((n) => n >= 1 && n <= sourceCount)) return match;
        const chips = numbers
          .map((n) => `<button type="button" class="cite" data-n="${n}" aria-label="Source ${n}">${n}</button>`)
          .join("");
        // Keep the chips on the line of the word before them, with the punctuation after them.
        return `<span class="cite-group">${space ? "&nbsp;" : ""}${chips}${punctuation}</span>`;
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

// ---- theme -----------------------------------------------------------------------------------

function currentTheme() {
  const chosen = document.documentElement.dataset.theme;
  if (chosen) return chosen;
  return matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}

function updateThemeButton() {
  const next = currentTheme() === "dark" ? "light" : "dark";
  $("#theme-toggle").setAttribute("aria-label", `Switch to ${next} theme`);
}

function toggleTheme() {
  const next = currentTheme() === "dark" ? "light" : "dark";
  document.documentElement.dataset.theme = next;
  try { localStorage.setItem("rag-theme", next); } catch { /* storage blocked */ }
  updateThemeButton();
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
    const how = info.answers.method === "llm" ? info.answers.model : "extractive answers";
    status.textContent = `${formatNumber(info.index.documents)} documents · ${how}`;
    status.title = `${formatNumber(info.index.chunks)} passages, embedded with ${info.index.dense_model}`;
    status.className = "status ok";
    $("#how-embedder").textContent = info.index.dense_model;
    $("#how-answer").innerHTML =
      info.answers.method === "llm"
        ? `<code>${escapeHtml(info.answers.model)}</code> writes the answer from the top ${info.answers.passages} passages only.`
        : "The answer is made of the passage sentences that best match the question.";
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
  const grid = $(".example-grid", box);
  grid.replaceChildren();
  if (!examples?.length) { box.hidden = true; return; }
  for (const question of examples) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "example";
    button.innerHTML = `<span>${escapeHtml(question)}</span>${ARROW}`;
    button.addEventListener("click", () => {
      $("#question").value = question;
      ask();
    });
    grid.append(button);
  }
  box.hidden = false;
}

// ---- asking ----------------------------------------------------------------------------------

function newTurn(question) {
  const turn = $("#turn-template").content.firstElementChild.cloneNode(true);
  turn.dataset.question = question;
  turn.classList.add("busy");
  $(".turn-question", turn).textContent = question;
  setStep(turn, "search", "active");
  const text = $(".answer-text", turn);
  text.innerHTML = '<div class="skeleton" aria-label="Loading"><span></span><span></span><span></span></div>';
  $("#turns").prepend(turn);
  document.body.classList.add("has-turns");
  return turn;
}

function setStep(turn, name, status, detail = "") {
  const step = $(`.step[data-step="${name}"]`, turn);
  step.className = `step ${status}`;
  const label = name === "search" ? "Searching the passages" : "Writing the answer";
  const doneLabel = name === "search" ? "Found the passages" : "Answer written";
  step.textContent = status === "done" ? `${doneLabel}${detail ? ` · ${detail}` : ""}` : label;
}

function renderSources(turn, sources, cited = null) {
  turn.sources = sources;
  const pattern = termPattern(turn.dataset.question);
  const list = $(".source-list", turn);
  list.replaceChildren();
  for (const source of sources) {
    const item = document.createElement("li");
    item.className = "source";
    item.dataset.n = source.number;
    if (cited) item.classList.add(cited.has(source.number) ? "cited" : "uncited");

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
    text.innerHTML = highlight(source.text, pattern);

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

  const section = $(".sources", turn);
  section.hidden = sources.length === 0;
  const citedCount = cited ? sources.filter((s) => cited.has(s.number)).length : 0;
  const hiddenCount = sources.length - citedCount;
  $(".source-count", turn).textContent = cited && citedCount
    ? `· ${citedCount} cited of ${sources.length}`
    : `· ${sources.length}`;
  // Once the answer is in, passages it did not cite fold away behind a button.
  const more = $(".more-sources", turn);
  const fold = Boolean(cited && citedCount && hiddenCount);
  section.classList.toggle("collapsed", fold);
  more.hidden = !fold;
  more.textContent = `Show ${hiddenCount} more passage${hiddenCount === 1 ? "" : "s"} (not cited)`;
  more.onclick = () => { section.classList.remove("collapsed"); more.hidden = true; };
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

function renderMeta(turn, data) {
  const parts = [];
  if (data.method === "llm") parts.push(`<span class="badge"><code>${escapeHtml(data.model)}</code></span>`);
  else if (data.method === "extractive") parts.push('<span class="badge">Extracted from the passages</span>');
  else parts.push('<span class="badge">No results</span>');

  const total = data.sources.length;
  if (total) {
    parts.push(
      data.citations.length
        ? `<span class="badge ok">Cites ${data.citations.length} of ${total} passages</span>`
        : '<span class="badge warn">Cites no passage</span>',
    );
  }
  if (data.cached) {
    parts.push('<span class="badge fast">Answered from cache</span>');
  } else {
    const t = data.timings_ms;
    const timings = [];
    if (t.retrieval != null) timings.push(`search ${formatMs(t.retrieval)}`);
    if (t.first_token != null) timings.push(`first words ${formatMs(t.first_token)}`);
    if (t.total != null) timings.push(`total ${formatMs(t.total)}`);
    if (timings.length) parts.push(`<span>${escapeHtml(timings.join(" · "))}</span>`);
  }
  $(".answer-meta", turn).innerHTML = parts.join("");
}

function setBusy(busy) {
  const button = $("#ask-button");
  $(".label", button).textContent = busy ? "Stop" : "Ask";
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
  const started = performance.now();
  let text = "";
  let sourceCount = 0;
  let frame = 0;
  let waitTimer = 0;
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
        setStep(turn, "search", "done", `${sourceCount} in ${formatMs(performance.now() - started)}`);
        if (sourceCount && data.method !== "none") {
          setStep(turn, "write", "active");
          // Free hosted models can be slow to start: show how long the wait has been.
          const writeStart = performance.now();
          waitTimer = setInterval(() => {
            const seconds = Math.round((performance.now() - writeStart) / 1000);
            if (seconds >= 3) $('.step[data-step="write"]', turn).textContent = `Writing the answer · ${seconds} s`;
          }, 1000);
        }
      } else if (type === "token") {
        clearInterval(waitTimer);
        if (!text) textBox.classList.add("pending");
        text += data.text;
        if (!frame) frame = requestAnimationFrame(paint);
      } else if (type === "done") {
        if (frame) cancelAnimationFrame(frame);
        text = data.answer;
        paint();
        turn.answer = data;
        $(".progress", turn).hidden = true;
        renderSources(turn, data.sources, new Set(data.citations));
        showWarnings(turn, data.warnings);
        renderMeta(turn, data);
        $(".feedback", turn).hidden = data.method === "none";
      } else if (type === "error") {
        throw new Error(data.detail);
      }
    });
  } catch (error) {
    $(".progress", turn).hidden = true;
    if (error.name === "AbortError") {
      showWarnings(turn, ["Stopped."], "notice");
    } else {
      showWarnings(turn, [error.message || "Something went wrong."], "error");
    }
    if (!text) textBox.replaceChildren();
  } finally {
    clearInterval(waitTimer);
    textBox.classList.remove("pending");
    turn.classList.remove("busy");
    state.controller = null;
    setBusy(false);
  }
}

// ---- answer actions --------------------------------------------------------------------------

function answerAsText(turn) {
  const data = turn.answer;
  const lines = [turn.dataset.question, "", data.answer];
  const cited = data.sources.filter((s) => data.citations.includes(s.number));
  if (cited.length) {
    lines.push("", "Sources:");
    for (const s of cited) lines.push(`[${s.number}] ${s.title || s.doc_id} (${s.source || s.doc_id})`);
  }
  return lines.join("\n");
}

async function sendFeedback(turn, vote) {
  const box = $(".feedback", turn);
  box.querySelectorAll("button").forEach((b) => { b.disabled = true; });
  try {
    const response = await fetch("/api/feedback", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        question: turn.dataset.question,
        vote,
        method: turn.answer?.method,
        model: turn.answer?.model ?? null,
      }),
    });
    if (!response.ok) throw new Error(await errorMessage(response));
    box.innerHTML = '<span class="feedback-label">Thanks for the feedback.</span>';
  } catch (error) {
    box.querySelectorAll("button").forEach((b) => { b.disabled = false; });
    toast(error.message || "Could not send the feedback.");
  }
}

document.addEventListener("click", async (event) => {
  const turn = event.target.closest(".turn");
  if (!turn) return;

  const action = event.target.closest("[data-action]")?.dataset.action;
  if (action === "copy" && turn.answer) {
    toast((await copyText(answerAsText(turn))) ? "Answer copied." : "Could not copy the answer.");
  } else if (action === "share") {
    const url = `${location.origin}/?q=${encodeURIComponent(turn.dataset.question)}`;
    toast((await copyText(url)) ? "Link copied." : "Could not copy the link.");
  } else if (action === "retry" && !state.controller) {
    $("#question").value = turn.dataset.question;
    ask();
  }

  const vote = event.target.closest("[data-vote]")?.dataset.vote;
  if (vote) sendFeedback(turn, vote);

  // A citation scrolls to its source and opens it.
  const cite = event.target.closest("button.cite");
  if (cite) {
    hidePreview();
    const source = turn.querySelector(`.source[data-n="${cite.dataset.n}"]`);
    if (!source) return;
    $(".sources", turn).classList.remove("collapsed");
    $(".more-sources", turn).hidden = true;
    source.classList.add("open", "flash");
    source.querySelector(".source-toggle").textContent = "Show less";
    source.scrollIntoView({ behavior: "smooth", block: "nearest" });
    setTimeout(() => source.classList.remove("flash"), 1400);
  }
});

// ---- citation preview ------------------------------------------------------------------------

function showPreview(cite) {
  const turn = cite.closest(".turn");
  const source = turn?.sources?.find((s) => String(s.number) === cite.dataset.n);
  if (!source) return;
  turn.querySelector(`.source[data-n="${source.number}"]`)?.classList.add("linked");
  const pop = $("#cite-pop");
  const snippet = source.text.length > 280 ? `${source.text.slice(0, 280).trimEnd()}…` : source.text;
  pop.innerHTML =
    `<strong>[${source.number}] ${escapeHtml(source.title || source.doc_id)}</strong>` +
    `<span class="pop-meta">${escapeHtml(source.source || source.doc_id)}</span>` +
    `<span class="pop-text">${highlight(snippet, termPattern(turn.dataset.question))}</span>`;
  pop.hidden = false;
  const rect = cite.getBoundingClientRect();
  const width = pop.offsetWidth;
  const left = Math.min(Math.max(8, rect.left + rect.width / 2 - width / 2), innerWidth - width - 8);
  const below = rect.bottom + 8 + pop.offsetHeight < innerHeight;
  const top = below ? rect.bottom + 8 : rect.top - pop.offsetHeight - 8;
  pop.style.left = `${left + scrollX}px`;
  pop.style.top = `${top + scrollY}px`;
}

function hidePreview() {
  $("#cite-pop").hidden = true;
  document.querySelectorAll(".source.linked").forEach((s) => s.classList.remove("linked"));
}

document.addEventListener("mouseover", (event) => {
  const cite = event.target.closest?.("button.cite");
  if (cite) showPreview(cite);
});
document.addEventListener("mouseout", (event) => {
  if (event.target.closest?.("button.cite")) hidePreview();
});
document.addEventListener("focusin", (event) => {
  if (event.target.matches?.("button.cite")) showPreview(event.target);
});
document.addEventListener("focusout", (event) => {
  if (event.target.matches?.("button.cite")) hidePreview();
});
addEventListener("scroll", hidePreview, { passive: true });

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

function growQuestionBox() {
  const box = $("#question");
  box.style.height = "auto";
  box.style.height = `${Math.min(box.scrollHeight + 2, 224)}px`;
}

document.addEventListener("DOMContentLoaded", () => {
  $("#ask-form").addEventListener("submit", (event) => { event.preventDefault(); ask(); });
  const question = $("#question");
  question.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!state.controller) ask();
    }
  });
  question.addEventListener("input", growQuestionBox);

  // "/" jumps to the question box from anywhere on the page.
  document.addEventListener("keydown", (event) => {
    if (event.key !== "/" || event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.target.closest("input, textarea, select, [contenteditable]")) return;
    event.preventDefault();
    question.focus();
  });

  updateThemeButton();
  $("#theme-toggle").addEventListener("click", toggleTheme);
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", updateThemeButton);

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
    question.value = shared.slice(0, 1000);
    growQuestionBox();
    ask();
  } else {
    question.focus();
  }
});
