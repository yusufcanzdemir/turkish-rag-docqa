// UI logic: stream answers from /api/ask/stream, render citations, show PDFs on the side.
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
let controller = null;  // AbortController of the answer being streamed (the stop button)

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
// validNumbers null: the answer is still streaming and its sources are not known yet.
function renderAnswer(text, validNumbers) {
  const inline = (line) => escapeHtml(line)
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\[(\d+(?:\s*,\s*\d+)*)\]/g, (_, group) => group.split(",").map((n) => {
      const num = Number(n.trim());
      if (validNumbers === null) return `<span class="cite pending">${num}</span>`;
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
  // Cited sources come with "?hl=..." (the chunk is marked on its page).
  const [path, hash] = source.pdf_url.split("#");
  frame.src = `${path}${path.includes("?") ? "&" : "?"}v=${Date.now()}#${hash}`;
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
    '<span class="stage"><span class="thinking" aria-hidden="true"><span></span><span></span><span></span></span>' +
    '<span class="stage-text">Cevap hazırlanıyor…</span></span>';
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

// Source-support indicator (D-036): how well the best source matches the question, from the
// reranker score. A weak signal, so the wording never promises that the answer is right.
const SUPPORT = {
  high: {
    label: "Kaynak desteği: yüksek",
    hint: "En iyi kaynak parçası soruyla güçlü biçimde eşleşiyor. Bu, cevabın doğru olduğunu garanti etmez; önemli bilgileri kaynaktan kontrol et.",
  },
  medium: {
    label: "Kaynak desteği: orta",
    hint: "Kaynaklar soruyla yalnızca kısmen eşleşiyor. Cevap eksik ya da hatalı olabilir; kaynakları kontrol et.",
  },
  low: {
    label: "Kaynak desteği: düşük — cevabı kaynaklardan doğrula",
    hint: "Soruyla güçlü eşleşen bir kaynak parçası bulunamadı. Bu cevaplar değerlendirmede çoğunlukla eksik ya da hatalıydı.",
  },
};

function renderSupport(turn, level) {
  const info = SUPPORT[level];
  const el = turn.querySelector(".turn-support");
  if (!info || !el) return;
  el.className = `turn-support support-${level}`;
  el.title = info.hint;
  el.querySelector(".support-text").textContent = info.label;
  el.hidden = false;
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
  if (!data.abstained && data.support) renderSupport(turn, data.support);
  renderSources(turn.querySelector(".turn-sources"), data.sources);

  const t = data.timings;
  const parts = [`${t.total.toFixed(2)} sn`];
  if (t.rewrite !== undefined) parts.push(`yeniden yazma ${t.rewrite.toFixed(2)}`);
  parts.push(`arama ${t.retrieval.toFixed(2)}`);
  if (t.generation !== undefined) parts.push(`üretim ${t.generation.toFixed(2)}`);
  if (data.truncated) parts.push("cevap kesildi");
  if (data.model) parts.push(data.model);
  turn.querySelector(".turn-meta").textContent = parts.join(" · ");

  const copy = turn.querySelector(".turn-copy");
  if (copy) {
    copy.hidden = false;
    copy.onclick = () => copyText(copy, answerAsText(data));
  }
}

function answerAsText(data) {
  const lines = [data.answer.trim()];
  if (data.sources.length) {
    lines.push("", "Kaynaklar:");
    for (const s of data.sources) lines.push(`[${s.number}] ${s.title}, ${sourceLocation(s)}`);
  }
  return lines.join("\n");
}

async function copyText(button, text) {
  const label = button.textContent;
  try {
    await navigator.clipboard.writeText(text);
    button.textContent = "kopyalandı";
  } catch {
    button.textContent = "kopyalanamadı";
  }
  setTimeout(() => { button.textContent = label; }, 1500);
}

function renderError(turn, message) {
  const answer = turn.querySelector(".turn-answer");
  answer.classList.add("error");
  answer.textContent = message;
}

// Stage labels of the streamed answer (see RAGPipeline.answer_events).
const STAGE_LABEL = {
  rewrite: "Soru yeniden yazılıyor…",
  retrieval: "Belgelerde aranıyor…",
  generation: "Cevap yazılıyor…",
};

function setBusy(on) {
  busy = on;
  sendButton.classList.toggle("stop", on);
  sendButton.title = on ? "Durdur (Esc)" : "Gönder (Enter)";
  sendButton.setAttribute("aria-label", on ? "Durdur" : "Gönder");
}

function nearBottom() {
  return messages.scrollHeight - messages.scrollTop - messages.clientHeight < 160;
}

// Shows the text written so far: citation numbers are neutral until the sources arrive.
function renderPartial(turn, text, stopped = false) {
  const answer = turn.querySelector(".turn-answer");
  const follow = nearBottom();
  answer.innerHTML = renderAnswer(text, null);
  let last = answer.lastElementChild;
  if (last && last.tagName === "UL") last = last.lastElementChild;
  const tail = document.createElement("span");
  tail.className = stopped ? "stopped-note" : "stream-cursor";
  if (stopped) tail.textContent = text ? " — durduruldu" : "Durduruldu.";
  (last || answer).appendChild(tail);
  if (follow) messages.scrollTop = messages.scrollHeight;
}

// Reads the NDJSON event stream of /api/ask/stream and calls onEvent for every line.
async function readEvents(response, onEvent) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop();
    for (const line of lines) if (line.trim()) onEvent(JSON.parse(line));
  }
  if (buffer.trim()) onEvent(JSON.parse(buffer));
}

async function ask(question) {
  if (busy) return;
  setBusy(true);
  controller = new AbortController();
  const quote = pendingQuote;
  clearQuote();
  const turn = newTurn(question, quote);
  let text = "";
  let finished = false;
  let redraw = 0;  // pending animation frame of the partial answer
  try {
    const response = await fetch("/api/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: controller.signal,
      body: JSON.stringify({
        question, quote, history: history.slice(-HISTORY_SENT), document: currentDoc.id,
        model: selectedModel(),
      }),
    });
    if (!response.ok) {
      // Checked before streaming: models loading, unknown model, invalid request, ...
      const data = await response.json().catch(() => ({}));
      renderError(turn, typeof data.detail === "string" ? data.detail : "İstek geçersiz.");
      finished = true;
      return;
    }
    await readEvents(response, (event) => {
      if (event.type === "stage") {
        const label = turn.querySelector(".stage-text");
        if (label) label.textContent = STAGE_LABEL[event.text] || "Çalışıyor…";
      } else if (event.type === "rewritten") {
        const rewrite = turn.querySelector(".turn-rewrite");
        rewrite.textContent = event.text;
        rewrite.hidden = false;
      } else if (event.type === "token") {
        text += event.text;
        // At most one redraw per frame: tokens arrive faster than the screen refreshes.
        if (!redraw) redraw = requestAnimationFrame(() => { redraw = 0; if (!finished) renderPartial(turn, text); });
      } else if (event.type === "done") {
        finished = true;
        const data = event.response;
        renderResult(turn, data);
        history.push(historyEntry(question, quote, data.answer));
        saveTurn(question, quote, data);
      } else if (event.type === "error") {
        finished = true;
        renderError(turn, event.detail || "Cevap üretilemedi.");
      }
    });
    if (!finished) renderError(turn, "Bağlantı yarıda kesildi; soruyu yeniden gönder.");
  } catch (error) {
    if (error.name === "AbortError") {
      // A stopped answer is not saved and not sent as history: it is incomplete.
      finished = true;
      turn.classList.add("stopped");
      renderPartial(turn, text, true);
    } else if (!finished) {
      renderError(turn, "Sunucuya ulaşılamadı. Uygulamanın çalıştığından emin ol.");
    }
  } finally {
    finished = true;
    controller = null;
    setBusy(false);
    if (nearBottom()) turn.scrollIntoView({ block: "end" });
    input.focus();
  }
}

function stopAnswer() {
  if (controller) controller.abort();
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
    if (busy && !document.querySelector("dialog[open]")) {
      event.preventDefault();
      stopAnswer();
      return;
    }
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

// While an answer streams the send button stops it (and does not submit the form).
sendButton.addEventListener("click", (event) => {
  if (!busy) return;
  event.preventDefault();
  stopAnswer();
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

$("export-chat").addEventListener("click", exportConversation);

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
      document: { id: currentDoc.id, title: currentDoc.title },
      turns: [],
    };
  }
  current.turns.push({ question, quote, data: saved });
  current.updated = Date.now();
  conversations = [current, ...conversations.filter((c) => c.id !== current.id)].slice(0, MAX_CONVERSATIONS);
  persistConversations();
  renderConversationList();
}

// The open conversation as a Markdown file (questions, answers, sources, model and time).
function conversationMarkdown(conversation) {
  const out = [`# ${conversation.document?.title || MAIN_DOC.title}`, ""];
  out.push(`_${new Date(conversation.updated || Date.now()).toLocaleString("tr-TR")}_`, "");
  conversation.turns.forEach((t, i) => {
    out.push(`## ${i + 1}. ${t.question}`, "");
    if (t.quote) out.push(`> ${t.quote}`, "");
    if (t.data.rewritten_question) out.push(`_Şöyle anlaşıldı: ${t.data.rewritten_question}_`, "");
    out.push(t.data.answer.trim(), "");
    if (t.data.sources?.length) {
      out.push("**Kaynaklar**", "");
      for (const s of t.data.sources) out.push(`- [${s.number}] ${s.title}, ${sourceLocation(s)}`);
      out.push("");
    }
    const meta = [`${t.data.timings.total.toFixed(1)} sn`];
    if (t.data.model) meta.push(t.data.model);
    out.push(`_${meta.join(" · ")}_`, "");
  });
  return out.join("\n");
}

function exportConversation() {
  if (!current || !current.turns.length) {
    window.alert("Dışa aktarılacak bir cevap yok: önce bir soru sor.");
    return;
  }
  const blob = new Blob([conversationMarkdown(current)], { type: "text/markdown;charset=utf-8" });
  const link = document.createElement("a");
  const day = new Date().toISOString().slice(0, 10);
  const slug = current.title.toLocaleLowerCase("tr-TR").replace(/[^a-z0-9çğıöşü]+/g, "-").slice(0, 40);
  link.href = URL.createObjectURL(blob);
  link.download = `sohbet-${day}-${slug.replace(/^-|-$/g, "") || "kayit"}.md`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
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
    open.append(title);
    if (conversation.document && conversation.document.id !== "main") {
      const doc = document.createElement("span");
      doc.className = "conv-doc";
      doc.textContent = conversation.document.title;
      open.append(doc);
    }
    open.append(date);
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
  messages.append(emptyFor(currentDoc));
  renderConversationList();
  input.focus();
}

function openConversation(id) {
  if (busy) return;
  const conversation = conversations.find((c) => c.id === id);
  if (!conversation) return;
  // A conversation belongs to a document: switch to it before showing the turns.
  const doc = conversation.document || MAIN_DOC;
  if (doc.id !== currentDoc.id) selectDocument(doc, { newChat: false });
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

// --- documents: the server's collection or an uploaded PDF ---------------------------------

const MAIN_DOC = { id: "main", title: $("brand").textContent };
const DOC_KEY = `selectedDocument:${document.body.dataset.config || "default"}`;
const STAGE_TEXT = {
  queued: "Sırada",
  extracting: "Metin çıkarılıyor",
  chunking: "Parçalara bölünüyor",
  indexing: "İndeksleniyor",
  ready: "Hazır",
  error: "Hata",
};
const STAGE_PROGRESS = { queued: 5, extracting: 30, chunking: 60, indexing: 85, ready: 100 };
const docsDialog = $("docs");
const drop = $("drop");
let currentDoc = MAIN_DOC;
let documentsInfo = { uploads: [], max_mb: 50, max_pages: 300, enabled: true };
let autoSelect = null;  // id of the upload to switch to once it is ready
let pollTimer = null;

function emptyFor(doc) {
  const node = emptyState.cloneNode(true);
  if (doc.id !== "main") {
    node.querySelector("h1").textContent = `“${doc.title}” belgesine soru sor`;
    node.querySelector("p").textContent =
      "Cevaplar yalnızca yüklediğin belgeden üretilir ve her bilgi kaynak sayfasına bağlanır. " +
      "Cevap belgede yoksa bunu açıkça söyler.";
    node.querySelector(".examples")?.remove();
  }
  return node;
}

function selectDocument(doc, { newChat = true } = {}) {
  currentDoc = { id: doc.id, title: doc.title };
  $("brand").textContent = doc.title;
  storageSet(DOC_KEY, JSON.stringify(currentDoc));
  if (newChat) startNewConversation();
  renderDocuments();
}

function documentMeta(doc) {
  if (doc.status === "error") return doc.detail || "İşlenemedi.";
  if (doc.status !== "ready") return `${STAGE_TEXT[doc.status] || doc.status}… (${doc.pages} sayfa)`;
  const seconds = Object.values(doc.seconds || {}).reduce((a, b) => a + b, 0);
  return `${doc.pages} sayfa · ${doc.chunks} parça · ${seconds.toFixed(0)} sn'de hazırlandı`;
}

function documentItem(doc, { main = false } = {}) {
  const item = document.createElement("li");
  const selectable = main || doc.status === "ready";
  item.className = `doc-item ${doc.status || "ready"}${selectable ? " selectable" : ""}` +
    `${currentDoc.id === doc.id ? " active" : ""}`;
  const body = document.createElement("div");
  body.className = "doc-body";
  const title = document.createElement("p");
  title.className = "doc-title";
  title.textContent = doc.title;
  const meta = document.createElement("p");
  meta.className = "doc-meta";
  meta.textContent = main ? "Sunucunun belge koleksiyonu" : documentMeta(doc);
  body.append(title, meta);
  if (!main && doc.status !== "ready" && doc.status !== "error") {
    const bar = document.createElement("div");
    bar.className = "doc-progress";
    const fill = document.createElement("span");
    fill.style.width = `${STAGE_PROGRESS[doc.status] || 5}%`;
    bar.append(fill);
    body.append(bar);
  }
  item.append(body);
  if (selectable) {
    item.tabIndex = 0;
    const choose = () => { selectDocument(main ? MAIN_DOC : doc); docsDialog.close(); };
    item.addEventListener("click", choose);
    item.addEventListener("keydown", (event) => { if (event.key === "Enter") choose(); });
  }
  if (!main && (doc.status === "ready" || doc.status === "error")) {
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "doc-delete";
    remove.title = "Belgeyi sil";
    remove.setAttribute("aria-label", "Belgeyi sil");
    remove.innerHTML = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6L6 18"/></svg>';
    remove.addEventListener("click", (event) => { event.stopPropagation(); deleteDocument(doc); });
    item.append(remove);
  }
  return item;
}

function renderDocuments() {
  const uploads = documentsInfo.uploads || [];
  $("docs-list").replaceChildren(
    documentItem(MAIN_DOC, { main: true }),
    ...uploads.map((doc) => documentItem(doc)),
  );
  drop.hidden = !documentsInfo.enabled;
}

async function loadDocuments() {
  clearTimeout(pollTimer);
  try {
    const response = await fetch("/api/documents");
    if (!response.ok) return;
    documentsInfo = await response.json();
  } catch {
    return;
  }
  const uploads = documentsInfo.uploads || [];
  const waiting = uploads.find((d) => d.id === autoSelect);
  if (waiting && waiting.status === "ready") {
    autoSelect = null;
    selectDocument(waiting);
    docsDialog.close();
  } else if (waiting && waiting.status === "error") {
    autoSelect = null;
  }
  // The selected upload was deleted elsewhere: back to the server's collection.
  if (currentDoc.id !== "main" && !uploads.some((d) => d.id === currentDoc.id && d.status === "ready")) {
    selectDocument(MAIN_DOC, { newChat: !current });
  }
  renderDocuments();
  if (uploads.some((d) => d.status !== "ready" && d.status !== "error")) {
    pollTimer = setTimeout(loadDocuments, 1000);
  }
}

function setDropHint(text, isError = false) {
  $("drop-hint").textContent = text;
  drop.classList.toggle("error", isError);
}

async function uploadFile(file) {
  if (!file) return;
  const limit = documentsInfo.max_mb || 50;
  if (!/\.pdf$/i.test(file.name) && file.type !== "application/pdf") {
    setDropHint("Yalnızca PDF dosyaları yüklenebilir.", true);
    return;
  }
  if (file.size > limit * 1024 * 1024) {
    setDropHint(`Dosya çok büyük (en fazla ${limit} MB).`, true);
    return;
  }
  setDropHint(`Yükleniyor: ${file.name}…`);
  try {
    const response = await fetch(`/api/documents?filename=${encodeURIComponent(file.name)}`, {
      method: "POST",
      headers: { "Content-Type": "application/pdf" },
      body: file,
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      setDropHint(typeof data.detail === "string" ? data.detail : "Yükleme başarısız.", true);
      return;
    }
    setDropHint("Dosyayı buraya sürükle ya da tıkla");
    autoSelect = data.id;
    await loadDocuments();
  } catch {
    setDropHint("Sunucuya ulaşılamadı.", true);
  }
}

async function deleteDocument(doc) {
  if (!window.confirm(`"${doc.title}" belgesi ve indeksi silinsin mi?`)) return;
  const response = await fetch(`/api/documents/${doc.id}`, { method: "DELETE" }).catch(() => null);
  if (!response || !response.ok) {
    const data = response ? await response.json().catch(() => ({})) : {};
    window.alert(typeof data.detail === "string" ? data.detail : "Belge silinemedi.");
    return;
  }
  if (currentDoc.id === doc.id) selectDocument(MAIN_DOC);
  await loadDocuments();
}

$("doc-button").addEventListener("click", () => {
  if (!docsDialog.open) docsDialog.showModal();
  loadDocuments();
});
$("docs-close").addEventListener("click", () => docsDialog.close());
docsDialog.addEventListener("click", (event) => {
  if (event.target === docsDialog) docsDialog.close();
});
$("file-input").addEventListener("change", (event) => {
  uploadFile(event.target.files[0]);
  event.target.value = "";
});
drop.addEventListener("dragover", (event) => { event.preventDefault(); drop.classList.add("over"); });
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("over");
  uploadFile(event.dataTransfer.files[0]);
});

// Restore the document chosen last time (checked against the server's list).
try {
  const stored = JSON.parse(storageGet(DOC_KEY) || "null");
  if (stored && stored.id && stored.id !== "main") {
    selectDocument(stored);
  }
} catch { /* ignore a broken value */ }
loadDocuments();

// --- model picker: which installed Ollama model writes the answers (/api/models) -----------

// Only the answer-writing model changes; retrieval, reranking and the question rewrite stay the
// same. The default is the evaluated model (D-037); others are marked experimental.
const MODEL_KEY = "llmModel";
const LARGE_MODEL_GB = 6;  // above this an answer is noticeably slower on an 8 GB GPU
const modelPicker = $("model-picker");
const modelSelect = $("model-select");
let defaultModel = null;

function selectedModel() {
  return modelPicker.hidden ? null : modelSelect.value || null;
}

function modelLabel(m) {
  const size = m.parameters || (m.size_gb ? `${m.size_gb} GB` : "");
  const tag = m.default ? "varsayılan" : "deneysel";
  const slow = !m.default && m.size_gb >= LARGE_MODEL_GB ? " · yavaş" : "";
  return `${m.name}${size ? ` (${size})` : ""} · ${tag}${slow}`;
}

function modelHint(m) {
  if (m.default) return "Değerlendirmede en iyi sonucu veren model (D-037).";
  const parts = [m.note || "Değerlendirme setinde ölçülmedi; deneysel."];
  if (m.size_gb >= LARGE_MODEL_GB) parts.push(`Büyük model (${m.size_gb} GB): cevaplar yavaşlar.`);
  return parts.join(" ");
}

function updateModelPicker() {
  const option = modelSelect.selectedOptions[0];
  modelPicker.classList.toggle("experimental", Boolean(option) && option.value !== defaultModel);
  modelSelect.title = option ? option.dataset.hint : "";
}

async function loadModels() {
  let data;
  try {
    const response = await fetch("/api/models");
    if (!response.ok) return;
    data = await response.json();
  } catch {
    return;
  }
  defaultModel = data.default;
  modelSelect.replaceChildren(...data.models.map((m) => {
    const option = document.createElement("option");
    option.value = m.name;
    option.textContent = modelLabel(m);
    option.dataset.hint = modelHint(m);
    return option;
  }));
  const stored = storageGet(MODEL_KEY);
  modelSelect.value = data.models.some((m) => m.name === stored) ? stored : data.default;
  modelPicker.hidden = !data.selectable || data.models.length < 2;
  updateModelPicker();
}

modelSelect.addEventListener("change", () => {
  storageSet(MODEL_KEY, modelSelect.value);
  updateModelPicker();
  input.focus();
});
loadModels();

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
