// UI logic: send questions to /api/ask, render answers with citations, show PDFs on the side.
// All server text is inserted via textContent or escaped before any HTML is built.

const $ = (id) => document.getElementById(id);
const layout = $("layout");
const messages = $("messages");
const form = $("composer");
const input = $("question");
const sendButton = $("send");
const panel = $("pdf-panel");
const frame = $("pdf-frame");
const panelToggle = $("panel-toggle");

const PANEL_WIDTH_KEY = "pdfPanelWidth";
const HISTORY_SENT = 6;  // the server uses only the most recent turns (see config)
let activeSourceButton = null;
let busy = false;

// Conversation memory lives in the page only: a reload starts a new conversation.
const history = [];

const MAX_QUOTE_LENGTH = 1000;  // same limit as the API
let pendingQuote = null;

// --- helpers -------------------------------------------------------------------------------

function escapeHtml(text) {
  return text.replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

function sourceLocation(s) {
  const section = s.section ? ` · §${s.section}` : "";
  return `s.${s.page}${section}`;
}

function storageGet(key) {
  try { return localStorage.getItem(key); } catch { return null; }
}

function storageSet(key, value) {
  try { localStorage.setItem(key, value); } catch { /* storage may be blocked */ }
}

// Minimal Markdown for LLM output: paragraphs, "* " / "- " lists, **bold**, [n] citations.
function renderAnswer(text, validNumbers) {
  const inline = (line) => escapeHtml(line)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (_, group) => group.split(",").map((n) => {
      const num = Number(n.trim());
      return validNumbers.has(num)
        ? `<button type="button" class="cite" data-n="${num}">${num}</button>`
        : `<span class="cite invalid" title="Bu numarada kaynak yok">${num}</span>`;
    }).join(""));

  const html = [];
  let list = null;
  for (const raw of text.split("\n")) {
    const line = raw.trim();
    const item = line.match(/^[*-]\s+(.*)$/);
    if (item) {
      list = list || [];
      list.push(`<li>${inline(item[1])}</li>`);
      continue;
    }
    if (list) { html.push(`<ul>${list.join("")}</ul>`); list = null; }
    if (line) html.push(`<p>${inline(line)}</p>`);
  }
  if (list) html.push(`<ul>${list.join("")}</ul>`);
  return html.join("");
}

// --- PDF panel -----------------------------------------------------------------------------

function setPanelOpen(open) {
  layout.classList.toggle("panel-open", open);
  panelToggle.setAttribute("aria-expanded", String(open));
}

function showSource(source, button) {
  // A changing query string forces the viewer to reload; a new #page alone is often ignored.
  const [path, hash] = source.pdf_url.split("#");
  frame.src = `${path}?v=${Date.now()}#${hash}`;
  $("pdf-doc").textContent = source.title;
  $("pdf-meta").textContent = sourceLocation(source) + (source.section_title ? ` ${source.section_title}` : "");
  $("pdf-open").href = source.pdf_url;
  panel.classList.add("has-pdf");
  setPanelOpen(true);

  if (activeSourceButton) activeSourceButton.classList.remove("active");
  activeSourceButton = button || null;
  if (activeSourceButton) activeSourceButton.classList.add("active");
}

panelToggle.addEventListener("click", () => setPanelOpen(!layout.classList.contains("panel-open")));
$("pdf-close").addEventListener("click", () => setPanelOpen(false));

// Drag the separator to resize the panel; the width is remembered per browser.
(function setupResizer() {
  const resizer = $("resizer");
  const saved = storageGet(PANEL_WIDTH_KEY);
  if (saved) document.documentElement.style.setProperty("--panel-width", saved);

  resizer.addEventListener("pointerdown", (event) => {
    event.preventDefault();
    resizer.classList.add("dragging");
    document.body.classList.add("resizing");
    const move = (e) => {
      const width = Math.min(Math.max(window.innerWidth - e.clientX, 320), window.innerWidth - 360);
      document.documentElement.style.setProperty("--panel-width", `${width}px`);
    };
    const up = () => {
      resizer.classList.remove("dragging");
      document.body.classList.remove("resizing");
      storageSet(PANEL_WIDTH_KEY, getComputedStyle(document.documentElement).getPropertyValue("--panel-width").trim());
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  });
})();

// --- conversation --------------------------------------------------------------------------

function newTurn(question, quote) {
  $("empty")?.remove();
  const turn = $("tpl-turn").content.firstElementChild.cloneNode(true);
  turn.querySelector(".turn-question").textContent = question;
  if (quote) {
    const block = turn.querySelector(".turn-quote");
    block.textContent = quote;
    block.hidden = false;
  }
  turn.querySelector(".turn-answer").innerHTML =
    '<span class="thinking" aria-label="Cevap hazırlanıyor"><span></span><span></span><span></span></span>';
  messages.appendChild(turn);
  turn.scrollIntoView({ block: "end" });
  return turn;
}

function renderSources(container, sources) {
  container.innerHTML = "";
  if (!sources.length) return;
  const label = document.createElement("p");
  label.className = "sources-label";
  label.textContent = "KAYNAKLAR";
  container.appendChild(label);

  for (const s of sources) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "source";
    button.dataset.n = s.number;
    button.innerHTML = `
      <span class="source-num">[${s.number}]</span>
      <span class="source-label">${escapeHtml(s.title)} <span class="loc">· ${escapeHtml(sourceLocation(s))}</span></span>
      <span class="source-score" title="Sıralama puanı (kosinüs, BM25 veya RRF; yönteme göre)">${s.score.toFixed(3)}</span>`;
    button.addEventListener("click", () => showSource(s, button));
    container.appendChild(button);
  }
}

function renderResult(turn, data) {
  const answer = turn.querySelector(".turn-answer");
  const byNumber = new Map(data.sources.map((s) => [s.number, s]));

  if (data.rewritten_question) {
    const rewrite = turn.querySelector(".turn-rewrite");
    rewrite.textContent = data.rewritten_question;
    rewrite.hidden = false;
  }

  if (data.abstained) {
    answer.classList.add("abstained");
    answer.textContent = data.answer;
  } else {
    answer.innerHTML = renderAnswer(data.answer, new Set(byNumber.keys()));
    answer.querySelectorAll(".cite[data-n]").forEach((chip) => {
      chip.addEventListener("click", () => {
        const n = Number(chip.dataset.n);
        showSource(byNumber.get(n), turn.querySelector(`.source[data-n="${n}"]`));
      });
    });
  }
  renderSources(turn.querySelector(".turn-sources"), data.sources);

  const t = data.timings;
  const parts = [`${t.total.toFixed(2)} sn`];
  if (t.rewrite !== undefined) parts.push(`yeniden yazma ${t.rewrite.toFixed(2)}`);
  parts.push(`arama ${t.retrieval.toFixed(2)}`);
  if (t.generation !== undefined) parts.push(`üretim ${t.generation.toFixed(2)}`);
  if (data.truncated) parts.push("cevap kesildi");
  turn.querySelector(".turn-meta").textContent = parts.join(" · ");
}

function renderError(turn, message) {
  const answer = turn.querySelector(".turn-answer");
  answer.classList.add("error");
  answer.textContent = message;
}

async function ask(question) {
  if (busy) return;
  busy = true;
  sendButton.disabled = true;
  const quote = pendingQuote;
  clearQuote();
  const turn = newTurn(question, quote);
  try {
    const response = await fetch("/api/ask", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, quote, history: history.slice(-HISTORY_SENT) }),
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      const detail = typeof data.detail === "string" ? data.detail : "İstek geçersiz.";
      // 503 + Retry-After: the models are still loading (the detail says so); other 503s: Ollama.
      const llmDown = response.status === 503 && !response.headers.has("Retry-After");
      renderError(turn, llmDown ? `Dil modeline ulaşılamadı. ${detail}` : detail);
    } else {
      renderResult(turn, data);
      history.push(historyEntry(question, quote, data.answer));
      saveTurn(question, quote, data);
    }
  } catch {
    renderError(turn, "Sunucuya ulaşılamadı. Uygulamanın çalıştığından emin ol.");
  } finally {
    busy = false;
    sendButton.disabled = false;
    turn.scrollIntoView({ block: "end" });
    input.focus();
  }
}

// --- quoting: select text in an answer, click "Alıntıla", ask about it ----------------------

const quoteButton = $("quote-button");

function selectedAnswerText() {
  const selection = window.getSelection();
  if (!selection || selection.isCollapsed || !selection.rangeCount) return null;
  const range = selection.getRangeAt(0);
  const node = range.commonAncestorContainer;
  const element = node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement;
  if (!element?.closest(".turn-answer, .turn-question")) return null;
  const text = selection.toString().replace(/\s+/g, " ").trim();
  return text ? { text, rect: range.getBoundingClientRect() } : null;
}

function hideQuoteButton() {
  quoteButton.hidden = true;
}

function setQuote(text) {
  pendingQuote = text.length > MAX_QUOTE_LENGTH ? `${text.slice(0, MAX_QUOTE_LENGTH - 1)}…` : text;
  $("composer-quote-text").textContent = pendingQuote;
  $("composer-quote").hidden = false;
  form.classList.add("has-quote");
}

function clearQuote() {
  pendingQuote = null;
  $("composer-quote").hidden = true;
  form.classList.remove("has-quote");
}

messages.addEventListener("mouseup", () => {
  // Wait one tick so the browser has finished updating the selection.
  setTimeout(() => {
    const selected = selectedAnswerText();
    if (!selected) return hideQuoteButton();
    quoteButton.style.left = `${selected.rect.left + selected.rect.width / 2}px`;
    quoteButton.style.top = `${Math.max(selected.rect.top - 8, 40)}px`;
    quoteButton.hidden = false;
  }, 0);
});

// mousedown would clear the selection before the click; keep it.
quoteButton.addEventListener("mousedown", (event) => event.preventDefault());
quoteButton.addEventListener("click", () => {
  const selected = selectedAnswerText();
  if (selected) setQuote(selected.text);
  window.getSelection()?.removeAllRanges();
  hideQuoteButton();
  input.focus();
});

$("quote-remove").addEventListener("click", () => {
  clearQuote();
  input.focus();
});

messages.addEventListener("scroll", hideQuoteButton);
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") {
    hideQuoteButton();
    if (document.activeElement === input && pendingQuote) clearQuote();
  }
});
document.addEventListener("mousedown", (event) => {
  if (!quoteButton.contains(event.target) && !messages.contains(event.target)) hideQuoteButton();
});

// --- input ---------------------------------------------------------------------------------

function autoGrow() {
  input.style.height = "auto";
  input.style.height = `${input.scrollHeight}px`;
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const question = input.value.trim();
  if (!question || busy) return;
  input.value = "";
  autoGrow();
  ask(question);
});

input.addEventListener("input", autoGrow);
input.addEventListener("keydown", (event) => {
  // Enter sends, Shift+Enter adds a new line.
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    form.requestSubmit();
  }
});

$("new-chat").addEventListener("click", () => {
  if (!busy) startNewConversation();
});

// Delegated: the example buttons are re-created with the empty state of every new chat.
messages.addEventListener("click", (event) => {
  const example = event.target.closest(".example");
  if (example) ask(example.textContent);
});

// --- saved conversations (localStorage, like a chat app's history) -------------------------

// Conversations live in this browser only. A saved turn keeps the answer and its cited sources
// (enough to show it again), not the full text of every retrieved chunk.
// One list per config: an ÖSYM and a textbook server on the same address keep separate chats.
const CONVERSATIONS_KEY = `conversations.v1:${document.body.dataset.config || "default"}`;
const CONV_OPEN_KEY = "conversationListOpen";
const MAX_CONVERSATIONS = 50;
const emptyState = $("empty").cloneNode(true);
let conversations = loadConversations();
let current = null;  // the open conversation; null until its first answer is saved

function historyEntry(question, quote, answer) {
  // Keep the quote in the history so later follow-ups still know what was meant.
  const asked = quote ? `(Alıntı: ${quote}) ${question}` : question;
  return { question: asked.slice(0, 500), answer: answer.slice(0, 4000) };
}

function loadConversations() {
  try {
    const list = JSON.parse(storageGet(CONVERSATIONS_KEY) || "[]");
    return Array.isArray(list) ? list.filter((c) => c && c.id && Array.isArray(c.turns)) : [];
  } catch {
    return [];
  }
}

function persistConversations() {
  // Storage is limited (~5 MB): drop the oldest conversations until the list fits.
  while (conversations.length) {
    try {
      localStorage.setItem(CONVERSATIONS_KEY, JSON.stringify(conversations));
      return;
    } catch {
      if (conversations.length === 1) return;
      conversations.pop();
    }
  }
  storageSet(CONVERSATIONS_KEY, "[]");
}

function saveTurn(question, quote, data) {
  const { retrieved, ...saved } = data;  // retrieved chunks are not shown again
  if (!current) {
    current = {
      id: `${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`,
      title: (quote ? `"${quote}" ${question}` : question).slice(0, 80),
      turns: [],
    };
  }
  current.turns.push({ question, quote, data: saved });
  current.updated = Date.now();
  conversations = [current, ...conversations.filter((c) => c.id !== current.id)].slice(0, MAX_CONVERSATIONS);
  persistConversations();
  renderConversationList();
}

function formatDate(ms) {
  const date = new Date(ms);
  const today = new Date().toDateString() === date.toDateString();
  return today
    ? date.toLocaleTimeString("tr-TR", { hour: "2-digit", minute: "2-digit" })
    : date.toLocaleDateString("tr-TR", { day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit" });
}

function renderConversationList() {
  const list = $("conv-list");
  list.replaceChildren(...conversations.map((conversation) => {
    const item = document.createElement("li");
    item.className = `conv-item${current && current.id === conversation.id ? " active" : ""}`;
    const open = document.createElement("button");
    open.type = "button";
    open.className = "conv-open-button";
    open.title = conversation.title;
    const title = document.createElement("span");
    title.className = "conv-title";
    title.textContent = conversation.title;
    const date = document.createElement("span");
    date.className = "conv-date";
    date.textContent = `${formatDate(conversation.updated)} · ${conversation.turns.length} soru`;
    open.append(title, date);
    open.addEventListener("click", () => openConversation(conversation.id));
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "conv-delete";
    remove.title = "Sohbeti sil";
    remove.setAttribute("aria-label", "Sohbeti sil");
    remove.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>';
    remove.addEventListener("click", () => deleteConversation(conversation.id));
    item.append(open, remove);
    return item;
  }));
  $("conv-empty").hidden = conversations.length > 0;
}

function resetChat() {
  clearQuote();
  hideQuoteButton();
  history.length = 0;
  messages.replaceChildren();
  setPanelOpen(false);
}

function startNewConversation() {
  current = null;
  resetChat();
  messages.append(emptyState.cloneNode(true));
  renderConversationList();
  input.focus();
}

function openConversation(id) {
  if (busy) return;
  const conversation = conversations.find((c) => c.id === id);
  if (!conversation) return;
  current = conversation;
  resetChat();
  for (const saved of conversation.turns) {
    const turn = newTurn(saved.question, saved.quote);
    renderResult(turn, saved.data);
    history.push(historyEntry(saved.question, saved.quote, saved.data.answer));
  }
  messages.scrollTop = messages.scrollHeight;
  renderConversationList();
  if (narrowScreen.matches) setConversationListOpen(false);
  input.focus();
}

function deleteConversation(id) {
  if (busy) return;
  const conversation = conversations.find((c) => c.id === id);
  if (!conversation || !window.confirm(`"${conversation.title}" sohbeti silinsin mi?`)) return;
  conversations = conversations.filter((c) => c.id !== id);
  persistConversations();
  if (current && current.id === id) startNewConversation();
  else renderConversationList();
}

function setConversationListOpen(open) {
  layout.classList.toggle("conv-open", open);
  $("conv-toggle").setAttribute("aria-expanded", String(open));
  storageSet(CONV_OPEN_KEY, open ? "1" : "0");
}

$("conv-toggle").addEventListener("click", () => setConversationListOpen(!layout.classList.contains("conv-open")));

// On narrow screens the list is an overlay that hides the toggle: close it on Esc or an outside tap.
const narrowScreen = window.matchMedia("(max-width: 900px)");
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && narrowScreen.matches && layout.classList.contains("conv-open")) {
    setConversationListOpen(false);
  }
});
document.addEventListener("click", (event) => {
  if (narrowScreen.matches && layout.classList.contains("conv-open")
      && !event.target.closest("#conv, #conv-toggle")) {
    setConversationListOpen(false);
  }
});
setConversationListOpen(storageGet(CONV_OPEN_KEY) === "1");
renderConversationList();

// --- health indicator ----------------------------------------------------------------------

// The server starts before the models are loaded: poll every 2 s until they are, then every 30 s.
const HEALTH_TEXT = {
  loading: () => "model yükleniyor",
  error: () => "model yüklenemedi",
  ok: (data) => data.llm_model,
  degraded: (data) => `${data.llm_model} kapalı`,
};

async function checkHealth() {
  const status = $("status");
  let next = 30000;
  try {
    const data = await (await fetch("/api/health")).json();
    const state = data.status in HEALTH_TEXT ? data.status : "degraded";
    status.className = `status ${state}`;
    status.querySelector(".status-text").textContent = HEALTH_TEXT[state](data);
    status.title = data.detail || "Sistem durumu";
    if (state === "loading") next = 2000;
  } catch {
    status.className = "status down";
    status.querySelector(".status-text").textContent = "sunucu yok";
    next = 5000;
  }
  setTimeout(checkHealth, next);
}

// --- system status panel (setup checks, /api/diagnostics) ----------------------------------

const diag = $("diag");
const DIAG_ICON = { ok: "✓", warn: "!", fail: "✕" };
const DIAG_SUMMARY = {
  ok: "Her şey hazır.",
  warn: "Sistem çalışır; uyarılara bakın.",
  fail: "Eksikler var: önerilen komutları sırayla çalıştırın, sonra yeniden kontrol edin.",
};

function renderCheck(check) {
  const item = document.createElement("li");
  item.className = `diag-item ${check.status}`;
  const icon = document.createElement("span");
  icon.className = "diag-icon";
  icon.textContent = DIAG_ICON[check.status] || "?";
  const body = document.createElement("div");
  body.className = "diag-body";
  const title = document.createElement("p");
  title.className = "diag-title";
  title.textContent = check.title;
  const detail = document.createElement("p");
  detail.className = "diag-detail";
  detail.textContent = check.detail;
  body.append(title, detail);
  if (check.fix && check.status !== "ok") {
    const fix = document.createElement("div");
    fix.className = "diag-fix";
    const code = document.createElement("code");
    code.textContent = check.fix;
    const copy = document.createElement("button");
    copy.type = "button";
    copy.className = "diag-copy";
    copy.textContent = "kopyala";
    copy.addEventListener("click", async () => {
      try {
        await navigator.clipboard.writeText(check.fix);
        copy.textContent = "kopyalandı";
      } catch {
        copy.textContent = "kopyalanamadı";
      }
      setTimeout(() => { copy.textContent = "kopyala"; }, 1500);
    });
    fix.append(code, copy);
    body.append(fix);
  }
  item.append(icon, body);
  return item;
}

async function loadDiagnostics() {
  const list = $("diag-list");
  const sub = $("diag-sub");
  sub.textContent = "Kurulum kontrol ediliyor…";
  try {
    const response = await fetch("/api/diagnostics");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const data = await response.json();
    list.replaceChildren(...data.checks.map(renderCheck));
    sub.textContent = `${DIAG_SUMMARY[data.status] || ""} Yapılandırma: ${data.config}`;
    return data;
  } catch (error) {
    list.replaceChildren();
    sub.textContent = `Kontroller alınamadı (${error.message}). Sunucu çalışıyor mu?`;
    return null;
  }
}

function openDiagnostics() {
  if (!diag.open) diag.showModal();
  loadDiagnostics();
}

$("status").addEventListener("click", openDiagnostics);
$("diag-refresh").addEventListener("click", loadDiagnostics);
$("diag-close").addEventListener("click", () => diag.close());
diag.addEventListener("click", (event) => {
  if (event.target === diag) diag.close();  // click on the backdrop
});

// On a new machine something is usually missing: open the panel by itself if a check fails.
(async () => {
  const data = await loadDiagnostics();
  if (data && data.status === "fail" && !diag.open) diag.showModal();
})();

checkHealth();
input.focus();
